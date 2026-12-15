"""FAR-Trans 聯合模型：學習式 OTHER 閘的保護機制（事先登錄）。
設計與判定規則：docs/far-gate.md。只 import 階段 1 到 6 的程式、調參研究與訓練做法研究（far_joint、far_joint_tune、far_train 及其依賴），不修改它們。

候選四個、沒有任何要調的參數：
    P-learned 學習式閘（預設參數、model 層、**正確呼叫**：校準列在 pred_rows 內）。正確呼叫的學習式閘從沒在滾動折上評估過（docs/far-gate.md 第 5 節），所以是候選
    P-roll    P-learned 加上「滾動的截距校正」：原點週 t 用已實現的最近 13 個原點週（s ≤ t − 1，非 DH、有買進）的**平滑後**類別比例（同 P-const 的平滑）當目標，解位移 b 使視窗內平均機率等於目標，套到第 t 週
    P-const   不用 GBM：閘 = 最近 13 個已實現原點週的 OTHER 比例與類別份額（每類加 0.5 平滑）
    P-mix     P-const 與 P-learned（未做滾動校正）各 0.5 的線性混合
對照：常數閘（= BASE）、規則式閘；描述用：learned_seen（錯誤呼叫，逐列重現 G 快取）。

指令（uv run --with lightgbm --with scikit-learn --with pyarrow --with psutil --with scipy）：
    far_gate2.py --part smoke --quick      # 10% 面板，2020Q4 與 2021Q4 兩折，輸出在 outputs/far_gate2/quick/，不是證據
    far_gate2.py --part run --registered   # 完整資料，八折（2020Q1–2021Q4），結果 docs/experiments/far_gate2.json
    far_gate2.py --part figures            # 只讀結果 JSON → docs/far-gate/tracking.svg

不打 LLM、不連網、不碰 git。2022 年與 DH 的列不得進任何擬合、滾動視窗或評估（程式用 AssertionError 擋）。
"""

from __future__ import annotations

import os

THREADS = 5
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # 必須在 import numpy 之前
    os.environ[_v] = str(THREADS)

import argparse  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import far_joint as fj  # noqa: E402
import far_joint_tune as ft  # noqa: E402
import far_models as fm  # noqa: E402
import far_train as ftr  # noqa: E402  （import 時把執行緒設成 5）

ROOT = fj.ROOT
OUT_DIR = ROOT / "outputs" / "far_gate2"
OUT_JSON = ROOT / "docs" / "experiments" / "far_gate2.json"
FIG_DIR = ROOT / "docs" / "far-gate"
FOLDS: tuple[str, ...] = ft.TUNE_FOLDS  # 2020Q1 到 2021Q4 共 8 折
LAST_END = ft.STEP1_END  # 2021-12-31：任何列的目標週結束日不得晚於這一天
N_WIN = 13  # 滾動視窗長度（週）：和 S1 的 R-iso13 同一個長度，也是 gate_market 的視窗
MIN_ROWS = 50  # 視窗內有買進的列少於這個數就不做滾動校正
K = 4  # 閘的類別數：0 = 在候選集內、1 到 3 = OTHER_stock／fund／bond
CANDS = ("P-learned", "P-roll", "P-const", "P-mix")  # 候選（PINNED，四個；P-learned = 正確呼叫的學習式閘）
REFS = ("constant", "rule", "learned_seen")  # 對照；learned_seen（錯誤呼叫，重現快取）只是描述用，不進判定
TIER_KEY = {"P-learned": "learned", "P-roll": "p_roll", "P-const": "p_const", "P-mix": "p_mix"}  # 候選名 → 內部鍵（lp_with_gate 的 tier 名稱）
ARMS = (*REFS, *TIER_KEY.values())  # 內部鍵
SAFE_MIN = -0.005  # 判定規則 1：最差的一折相對常數閘的點估計 ≥ −0.5%
REPS, QUICK_REPS = 2000, 200
ANCHOR_TOL = 1e-4  # 重現檢查：rule 與 constant 的 S3 逐列對數機率與 G 快取的差上限；learned_seen 同
BASE_CONST_TOL = 5e-4  # 常數閘臂與 BASE 的 S3 逐列差上限（差只在地板，G 的冒煙最大差 1.2e-4）
QUICK_FOLDS = ("2020Q4", "2021Q4")  # 10% 面板的快取只有這兩折


def log(msg: str) -> None:
    fj.log(msg)


# ---------------------------------------------------------------------------------------------
# 純函式：滾動視窗、P-const、P-roll、P-mix、判定規則（不依賴面板，可用合成資料測試）
# ---------------------------------------------------------------------------------------------


def window_slices(week_sorted: np.ndarray, t_arr: np.ndarray, n_win: int = N_WIN) -> tuple[np.ndarray, np.ndarray]:
    """week_sorted 遞增。原點週 t 的視窗 = 原點週 s ∈ [t − n_win, t − 1]（s ≤ t − 1：目標週 s + 1 ≤ t，在第 t 週的目標週開始之前已經結束）。回傳每個 t 的 [lo, hi)。"""
    t_arr = np.asarray(t_arr, np.int64)
    lo = np.searchsorted(week_sorted, t_arr - n_win, side="left")
    hi = np.searchsorted(week_sorted, t_arr, side="left")
    return lo.astype(np.int64), hi.astype(np.int64)


class Pool:
    """滾動視窗可以用的列：已排序的（原點週、類別 y、對數機率、目標週結束日）。呼叫端負責只放非 DH、有買進（y ≥ 0）的列。"""

    def __init__(self, week: np.ndarray, y: np.ndarray, logp: np.ndarray | None = None, t_end: np.ndarray | None = None):
        week = np.asarray(week, np.int64)
        order = np.argsort(week, kind="stable")
        self.week = week[order]
        self.y = np.asarray(y, np.int64)[order]
        if len(self.y) and (self.y.min() < 0 or self.y.max() >= K):
            raise AssertionError("視窗的列必須是有買進的列（y 在 0 到 3）")
        self.logp = None if logp is None else np.asarray(logp, np.float64)[order]
        self.t_end = None if t_end is None else np.asarray(t_end)[order]

    def window(self, t: int, n_win: int = N_WIN, t_start_t: Any = None) -> slice:
        """第 t 週的視窗；斷言：所有列的原點週 ≤ t − 1，且（給了日期的話）目標週結束日早於第 t 週目標週的開始日。"""
        lo, hi = window_slices(self.week, np.array([t]), n_win)
        sl = slice(int(lo[0]), int(hi[0]))
        if hi[0] > lo[0]:
            if self.week[sl].max() > t - 1:
                raise AssertionError("滾動視窗含尚未實現的週")
            if t_start_t is not None and self.t_end is not None and not bool(self.t_end[sl].max() < t_start_t):
                raise AssertionError("滾動視窗含目標週結束日不早於第 t 週目標週開始日的列（未實現）")
        return sl

    def counts(self, t_arr: np.ndarray, n_win: int = N_WIN, t_start: dict[int, Any] | None = None) -> np.ndarray:
        """(len(t_arr), K)：視窗內各類的列數。"""
        out = np.zeros((len(t_arr), K), np.int64)
        for i, t in enumerate(t_arr):
            sl = self.window(int(t), n_win, None if t_start is None else t_start.get(int(t)))
            out[i] = np.bincount(self.y[sl], minlength=K)[:K]
        return out


def smoothed_target(counts: np.ndarray) -> np.ndarray:
    """視窗內平滑後的四類比例（同 fj.other_gate 的平滑：q = (OTHER 列數 + 0.5) ÷ (列數 + 1)、份額 = (類別列數 + 0.5) ÷ (OTHER 列數 + 1.5)），回傳 (len, 4)：[1 − q, q·份額]，每格 > 0、總和 1。
    P-const 的閘 = 這個比例過 floor_mix；P-roll 的位移目標也是它（A2：缺類別時位移有限）。"""
    c = np.asarray(counts, np.float64)
    n = c.sum(1)
    n_oth = c[:, 1:].sum(1)
    q = (n_oth + 0.5) / (n + 1.0)
    sh = (c[:, 1:] + 0.5) / (n_oth[:, None] + 0.5 * (K - 1))
    return np.column_stack([1.0 - q, q[:, None] * sh])


def const_probs(counts: np.ndarray) -> np.ndarray:
    """P-const：smoothed_target 過 fj.floor_mix。"""
    return fj.floor_mix(smoothed_target(counts))


def shift_fit_target(logp: np.ndarray, target: np.ndarray) -> np.ndarray:
    """多類的先驗位移：找 b（第 0 類固定為 0）使 mean_i softmax(logp_i + b) = target。
    等價於最小化 mean_i logsumexp(logp_i + b) − Σ_k target_k·b_k（凸；梯度 = 平均機率 − 目標）。target = 視窗內的經驗比例時，就是 fj.shift_fit 的最小值（測試核對）；
    target 每格 > 0 時解有限（缺類別不會把位移推到負無限）。"""
    from scipy.optimize import minimize

    logp = np.asarray(logp, np.float64)
    target = np.asarray(target, np.float64)

    def f(b3: np.ndarray) -> tuple[float, np.ndarray]:
        z = logp + np.r_[0.0, b3]
        m = z.max(1, keepdims=True)
        e = np.exp(z - m)
        se = e.sum(1, keepdims=True)
        lse = (m[:, 0] + np.log(se[:, 0])).mean()
        grad = (e / se).mean(0) - target
        return float(lse - target[1:] @ b3), grad[1:]

    res = minimize(f, np.zeros(logp.shape[1] - 1), jac=True, method="BFGS", options={"gtol": 1e-10, "maxiter": 500})
    return np.r_[0.0, res.x]


def roll_shifts(pool: Pool, t_arr: np.ndarray, n_win: int = N_WIN, min_rows: int = MIN_ROWS, t_start: dict[int, Any] | None = None) -> dict[str, np.ndarray]:
    """P-roll 的截距位移：每個原點週 t 的目標 = 視窗內平滑後的類別比例（smoothed_target，同 P-const 的平滑），解 b 使視窗內平均機率等於目標（shift_fit_target）。視窗列數 < min_rows，或擬合結果不是有限數，就不校正（b = 0）。
    回傳 b（len, 4）、n（視窗列數）、counts（各類列數）、corrected、failed、absent（視窗內沒出現的類別數）。"""
    if pool.logp is None:
        raise ValueError("P-roll 需要視窗列的對數機率")
    T = len(t_arr)
    b = np.zeros((T, K))
    n = np.zeros(T, np.int64)
    cnt = np.zeros((T, K), np.int64)
    corrected = np.zeros(T, bool)
    failed = np.zeros(T, bool)
    for i, t in enumerate(t_arr):
        sl = pool.window(int(t), n_win, None if t_start is None else t_start.get(int(t)))
        n[i] = sl.stop - sl.start
        cnt[i] = np.bincount(pool.y[sl], minlength=K)[:K]
        if n[i] < min_rows:
            continue
        bi = shift_fit_target(pool.logp[sl], smoothed_target(cnt[i:i + 1])[0])
        if not np.isfinite(bi).all():
            failed[i] = True
            continue
        b[i], corrected[i] = bi, True
    return {"b": b, "n": n, "counts": cnt, "corrected": corrected, "failed": failed, "absent": (cnt == 0).sum(1)}


def apply_roll(logp_rows: np.ndarray, week_rows: np.ndarray, t_arr: np.ndarray, b: np.ndarray) -> np.ndarray:
    """把每個原點週的位移套到該週的列（機率過 fj.floor_mix）。"""
    idx = np.searchsorted(t_arr, week_rows)
    if len(idx) and (idx.max() >= len(t_arr) or not np.array_equal(t_arr[idx], week_rows)):
        raise AssertionError("列的原點週不在位移表裡")
    return fj.floor_mix(fj.shift_apply(logp_rows, b[idx]))


def mix_probs(p_a: np.ndarray, p_b: np.ndarray, w: float = 0.5) -> np.ndarray:
    """P-mix：兩個機率的線性混合（兩者都已有地板，混合後每格仍 ≥ ε、總和 1）。"""
    return w * np.asarray(p_a, np.float64) + (1.0 - w) * np.asarray(p_b, np.float64)


def check_gate_probs(P: np.ndarray, tol: float = 1e-9) -> None:
    P = np.asarray(P)
    if P.ndim != 2 or P.shape[1] != K or not np.isfinite(P).all() or (P < fj.EPS_FLOOR * (1 - 1e-9)).any() or np.abs(P.sum(1) - 1.0).max() > tol:
        raise AssertionError("閘的機率不合法（非有限、低於地板或每列總和 ≠ 1）")


def decide(stats: dict[str, dict[str, float]]) -> dict[str, Any]:
    """判定規則（先於結果寫定）。stats[候選] = {worst_fold_rel（八折裡相對常數閘最差一折的相對改善點估計）、pooled_rel（八折合併相對常數閘的相對改善點估計）、vs_rule_lo（八折合併相對規則式閘的 95% 下界）}。
    1 安全：worst_fold_rel ≥ −0.5%；2 有用：vs_rule_lo > 0；3 兩條都過的取 pooled_rel 最大；4 沒有兩條都過 → 建議規則式閘；5 結論上限 = 只看方向。"""
    rows: dict[str, Any] = {}
    for c in CANDS:
        if c not in stats:
            continue
        s = stats[c]
        safe = bool(s["worst_fold_rel"] >= SAFE_MIN)
        useful = bool(s["vs_rule_lo"] is not None and s["vs_rule_lo"] > 0)
        rows[c] = {**s, "safe": safe, "useful": useful, "pass_both": safe and useful}
    both = [c for c in CANDS if c in rows and rows[c]["pass_both"]]
    if both:
        rec = max(both, key=lambda c: (rows[c]["pooled_rel"], -CANDS.index(c)))
        why = f"{'、'.join(both)} 兩條都過；取八折合併相對常數閘改善最大的 {rec}"
    else:
        rec = "rule"
        why = "沒有候選兩條都過；建議規則式閘"
    return {"candidates": rows, "pass_both": both, "recommended": rec, "reason": why, "cap": "只看方向：八折是看過的折，不是盲測", "safe_min": SAFE_MIN}


# ---------------------------------------------------------------------------------------------
# 防護：2022 年與 DH
# ---------------------------------------------------------------------------------------------


def assert_rows_ok(jd: Any, rows: np.ndarray, what: str, allow_dh: bool = False) -> None:
    """任何用到的列：不得含 2022 年（目標週結束日晚於 2021-12-31 或 split = 2）；DH 只有 allow_dh 時（只在評估的 rows_mask）才可以。"""
    rows = np.asarray(rows)
    if len(rows) == 0:
        return
    if np.any(jd.t_end[rows] > LAST_END) or np.any(jd.split1[rows] == 2):
        raise AssertionError(f"{what} 含 2022 年或測試期（目標週結束日晚於 {LAST_END.date()} 或 split = 2）")
    if not allow_dh and np.any(jd.is_dh[rows]):
        raise AssertionError(f"{what} 含 DH：DH 的列不得進擬合、滾動視窗或評估")


def assert_fit_per(jd: Any, per: fj.Period) -> None:
    """擬合用的遮罩（訓練、校準）不得含 DH 與 2022 年；fj.check_period 在 stage = "test" 時不檢查，這裡自己擋。"""
    for nm in ("train", "cal"):
        assert_rows_ok(jd, np.flatnonzero(getattr(per, nm)), f"{per.name}.{nm}")
    ft.assert_step1(per, jd)


# ---------------------------------------------------------------------------------------------
# 一折的各種閘：fold_gates、eval_gate_on
# ---------------------------------------------------------------------------------------------

def gate_y(jd: Any, p1: Any) -> np.ndarray:
    """fj.gate_labels 的類別標籤（有買進的列 0 到 3，其他 −1）；每個 jd 只算一次（快取在 jd 物件上）。"""
    y = getattr(jd, "_far_gate2_y", None)
    if y is None:
        y = fj.gate_labels(jd, p1)[0]
        jd._far_gate2_y = y
    return y


def fold_gates(jd: Any, p1: Any, fold: str, rows_mask: np.ndarray, per: fj.Period | None = None, allow_dh: bool = False, with_seen: bool = True) -> dict[str, Any]:
    """一個折的各種閘在 rows_mask 內有買進的列上的四類機率。
    擬合只用 per.train／per.cal（非 DH）；滾動視窗只用非 DH、有買進、已實現的列；rows_mask 在測試季內，allow_dh = False 時不得含 DH。
    回傳 {rows, y, P: {constant, rule, learned_seen?, learned, p_roll, p_const, p_mix}, diag}。
    learned = gate_stage 的 model 層，pred_rows 含校準列（校準的擬合才用到真的校準列）；learned_seen = 呼叫端只給評估列的舊呼叫方式（docs/far-gate.md 第 5 節）。"""
    per = per or ft.period_fold_tune(jd, fold)
    assert_fit_per(jd, per)
    qs, qe = fj.quarter_bounds(fold)
    y = gate_y(jd, p1)
    rows_mask = np.asarray(rows_mask, bool)
    ev_rows = np.flatnonzero(rows_mask & (y >= 0))
    if len(ev_rows) == 0:
        raise AssertionError("評估列是空的")
    assert_rows_ok(jd, ev_rows, "評估列", allow_dh=allow_dh)
    if np.any(jd.t_start[ev_rows] < qs) or np.any(jd.t_end[ev_rows] > qe):
        raise AssertionError(f"評估列必須在 {fold} 的測試季內")
    t_arr = np.unique(jd.week[ev_rows])
    # 滾動視窗的列：非 DH、有買進、原點週在 [最早的 t − 13, 最晚的 t − 1]
    in_range = (jd.week >= t_arr.min() - N_WIN) & (jd.week <= t_arr.max() - 1)
    pool_rows = np.flatnonzero((y >= 0) & ~jd.is_dh & in_range)
    assert_rows_ok(jd, pool_rows, "滾動視窗", allow_dh=False)
    cal_rows = np.flatnonzero(per.cal & (y >= 0))
    pred_rows = np.union1d(np.union1d(ev_rows, pool_rows), cal_rows)
    gs = fj.gate_stage(jd, p1, per, pred_rows, None)
    loc = np.full(jd.n, -1, np.int64)
    loc[pred_rows] = np.arange(len(pred_rows))
    P: dict[str, np.ndarray] = {t: gs["P"][t][loc[ev_rows]] for t in ("constant", "rule")}
    P["learned"] = gs["P"]["model"][loc[ev_rows]]
    if with_seen:  # 舊呼叫方式：pred_rows 只有評估列，校準列不在其中（gate_stage 裡 loc = −1 → 校準用到 raw[-1]）
        gs_seen = fj.gate_stage(jd, p1, per, ev_rows, None)
        loc_s = np.full(jd.n, -1, np.int64)
        loc_s[ev_rows] = np.arange(len(ev_rows))
        P["learned_seen"] = gs_seen["P"]["model"][loc_s[ev_rows]]
    # 視窗：目標週開始日（每個 t 取該週評估列的最小值）用來斷言已實現
    t_start = {int(t): jd.t_start[ev_rows[jd.week[ev_rows] == t]].min() for t in t_arr}
    pool = Pool(jd.week[pool_rows], y[pool_rows], np.log(gs["P"]["model"][loc[pool_rows]]), jd.t_end[pool_rows])
    cnt = pool.counts(t_arr, N_WIN, t_start)
    roll = roll_shifts(pool, t_arr, N_WIN, MIN_ROWS, t_start)
    pc = const_probs(cnt)
    w_rows = jd.week[ev_rows]
    P["p_const"] = pc[np.searchsorted(t_arr, w_rows)]
    P["p_roll"] = apply_roll(np.log(P["learned"]), w_rows, t_arr, roll["b"])
    P["p_mix"] = mix_probs(P["p_const"], P["learned"])
    for k, v in P.items():
        check_gate_probs(v)
    diag = {"weeks": t_arr, "window_n": roll["n"], "window_counts": roll["counts"], "absent_classes": roll["absent"], "corrected": roll["corrected"], "failed": roll["failed"], "b": roll["b"],
            "learned_gbm_rounds": gs["info"].get("gbm_rounds"), "dropped_model": gs["info"].get("dropped_model"), "cal_nll_by_tier": gs["info"].get("cal_nll_by_tier"),
            "pool_rows": int(len(pool_rows)), "cal_rows": int(len(cal_rows)), "pred_rows": int(len(pred_rows))}
    return {"rows": ev_rows, "y": y[ev_rows], "P": P, "diag": diag}


def eval_gate_on(jd: Any, p1: Any, fold: str, tier: str, rows_mask: np.ndarray, allow_dh: bool = False) -> dict[str, Any]:
    """某個閘（tier ∈ constant、rule、learned、p_roll、p_const、p_mix）在 rows_mask 內有買進的列上的四類機率與閘項負對數似然。
    給 DH 的驗收用：rows_mask 含 DH 的列時要明確傳 allow_dh = True；擬合與滾動視窗仍只用非 DH 的列（fold_gates 內的斷言）。這個程式的任何 CLI 路徑都不會用 allow_dh = True 呼叫。"""
    if tier not in ("constant", "rule", "learned", "p_roll", "p_const", "p_mix"):
        raise ValueError(f"未知的閘：{tier}")
    g = fold_gates(jd, p1, fold, rows_mask, allow_dh=allow_dh, with_seen=False)
    P = g["P"][tier]
    nll = -np.log(P[np.arange(len(P)), g["y"]])
    return {"rows": g["rows"], "y": g["y"], "P": P, "gate_nll": nll, "diag": g["diag"]}


# ---------------------------------------------------------------------------------------------
# 一折的條件聯合：只換 S3 的閘項（lp_with_gate），候選內不變；基準 = far_train 快取的 BASE（唯讀）
# ---------------------------------------------------------------------------------------------


def load_base(paths: ftr.Paths, jd: Any, q: str) -> tuple[ftr.FoldCtx, dict[str, np.ndarray]]:
    """唯讀載入 BASE 快取；缺了就丟錯，不呼叫 run_base（它會寫進 far_train 的快取）。"""
    path = ftr.base_path(paths, q)
    if not path.exists():
        raise FileNotFoundError(f"找不到 BASE 快取 {path}（請先在 far_train 跑 --part base）")
    base, binfo = ftr.load_npz(path)
    fc = ftr.make_fold(jd, q, ftr.selected_models(binfo["selected"]))
    if not np.array_equal(fc.rows, base["rows"]):
        raise AssertionError("BASE 快取的評估列與目前的折不一致")
    return fc, base


def arm_lps(jd: Any, fc: ftr.FoldCtx, base: dict[str, np.ndarray], g: dict[str, Any]) -> dict[str, np.ndarray]:
    """每個臂的 S3 對數機率（與 fc.rows 對齊）。"""
    out = {}
    full_y = np.full(jd.n, -1, np.int64)
    full_y[g["rows"]] = g["y"]
    gs = {"y": full_y, "pred_rows": g["rows"], "P": g["P"]}
    for tier in g["P"]:
        lp3 = ftr.gate_variant(jd, fc, base["lp_S3_model"], base["gate3_model"], base["in_cand"], gs, tier)
        has = ~np.isnan(base["lp_S3_model"])
        if np.isnan(lp3[has]).any():
            raise AssertionError(f"{tier} 的 S3 在 BASE 有值的列出現 NaN（評估列沒涵蓋）")
        out[tier] = lp3
    return out


def joint_with(base: dict[str, np.ndarray], lp3: np.ndarray) -> np.ndarray:
    """條件聯合負對數似然（S2 + 買進項 + 賣出項），S3 換成 lp3。"""
    lps = {s: base[f"lp_{s}_model"] for s in ftr.STAGES}
    lps["S3"] = lp3
    return ftr.joint_nll(lps)


def tracking_rows(fold: str, g: dict[str, Any], jd: Any) -> list[dict[str, Any]]:
    """每個原點週：評估列數、實際 OTHER 比例、各閘預測的平均 OTHER 機率。"""
    w = jd.week[g["rows"]]
    out = []
    for t in np.unique(w):
        m = w == t
        r: dict[str, Any] = {"fold": fold, "week": int(t), "n": int(m.sum()), "actual": float((g["y"][m] > 0).mean())}
        for k, P in g["P"].items():
            r[k] = float(1.0 - P[m, 0].mean())
        out.append(r)
    return out


def run_fold(jd: Any, p1: Any, paths: ftr.Paths, q: str) -> dict[str, Any]:
    t0 = time.time()
    fc, base = load_base(paths, jd, q)
    g = fold_gates(jd, p1, q, fc.per.ev, per=fc.per, allow_dh=False, with_seen=True)
    lp3 = arm_lps(jd, fc, base, g)
    base_nll = ftr.joint_nll({s: base[f"lp_{s}_model"] for s in ftr.STAGES})
    nll = {k: joint_with(base, v) for k, v in lp3.items()}
    # 重現檢查
    anchors: dict[str, Any] = {"constant_vs_base_maxdiff": float(np.nanmax(np.abs(lp3["constant"] - base["lp_S3_model"])))}
    gpath = paths.cache / q / "G__default.npz"
    if gpath.exists():
        gc, _ = ftr.load_npz(gpath)
        for tier, key in (("constant", "lp_constant"), ("rule", "lp_rule"), ("learned_seen", "lp_model")):
            ok = ~np.isnan(gc[key]) & ~np.isnan(lp3[tier])
            anchors[f"{tier}_vs_G_cache_maxdiff"] = float(np.abs(gc[key][ok] - lp3[tier][ok]).max()) if ok.any() else None
        anchors["learned_vs_G_cache_model_maxabs_prob_gap"] = float(np.abs(g["P"]["learned"] - g["P"]["learned_seen"]).max())
    else:
        anchors["G_cache"] = "missing"
    if anchors["constant_vs_base_maxdiff"] > BASE_CONST_TOL:
        raise AssertionError(f"[{q}] 常數閘臂與 BASE 的 S3 差 {anchors['constant_vs_base_maxdiff']:.2e} 超過 {BASE_CONST_TOL}")
    for k in ("constant_vs_G_cache_maxdiff", "rule_vs_G_cache_maxdiff", "learned_seen_vs_G_cache_maxdiff"):
        if anchors.get(k) is not None and anchors[k] > ANCHOR_TOL:
            raise AssertionError(f"[{q}] 重現檢查失敗 {k} = {anchors[k]:.2e} > {ANCHOR_TOL}")
    gate_nll = {k: float(-np.log(P[np.arange(len(P)), g["y"]]).mean()) for k, P in g["P"].items()}
    d = g["diag"]
    wdiag = {"weeks": d["weeks"], "window_n": d["window_n"], "window_counts": d["window_counts"], "absent_classes": d["absent_classes"], "corrected": d["corrected"], "failed": d["failed"], "b": d["b"]}
    info = {"gate_nll": gate_nll, "other_rate_actual": float((g["y"] > 0).mean()), "n_buy_rows": int(len(g["rows"])), "n_joint_rows": int(len(fc.rows)), "anchors": anchors,
            "learned_gbm_rounds": d["learned_gbm_rounds"], "learned_dropped": d["dropped_model"], "cal_nll_by_tier": d["cal_nll_by_tier"],
            "window": {"weeks_corrected": int(d["corrected"].sum()), "weeks_total": int(len(d["weeks"])), "weeks_failed": int(d["failed"].sum()), "weeks_with_absent_class": int((d["absent_classes"] > 0).sum()),
                       "min_window_n": int(d["window_n"].min()), "b_range": [float(d["b"].min()), float(d["b"].max())]},
            "seconds": round(time.time() - t0, 1)}
    log(f"[{q}] 閘項 NLL { {k: round(v, 4) for k, v in gate_nll.items()} }；實際 OTHER {info['other_rate_actual']:.3f}；{info['seconds']} 秒")
    return {"cluster": jd.cluster[fc.rows], "base_nll": base_nll, "nll": nll, "info": info, "tracking": tracking_rows(q, g, jd), "wdiag": wdiag}


# ---------------------------------------------------------------------------------------------
# 彙總：折內、合併、判定
# ---------------------------------------------------------------------------------------------


def cmp_row(cluster: np.ndarray, a: np.ndarray, b: np.ndarray, reps: int, boot: fm.Boot | None = None) -> dict[str, Any]:
    """a = 對照（基準），b = 臂；相對改善 = (a − b) ÷ a；正 = 臂較好。"""
    c = ftr.compare(cluster, a, b, reps, boot)
    return {"rel": fj.J(c.rel), "gain_nats": fj.J(c.gain), "base_nll": round(c.base_mean, 6), "arm_nll": round(c.new_mean, 6), "n": c.n}


def summarize(folds_res: dict[str, dict[str, Any]], reps: int) -> dict[str, Any]:
    folds = list(folds_res)
    groups = {"all": folds, "y2020": [q for q in folds if q.startswith("2020")], "y2021": [q for q in folds if q.startswith("2021")]}
    out: dict[str, Any] = {"per_fold": {}, "pooled": {}}
    for q in folds:
        r = folds_res[q]
        boot = fm.Boot(r["cluster"], reps)
        out["per_fold"][q] = {"info": r["info"], "vs_constant": {k: cmp_row(r["cluster"], r["base_nll"], r["nll"][k], reps, boot) for k in ARMS if k != "constant"},
                              "vs_rule": {k: cmp_row(r["cluster"], r["nll"]["rule"], r["nll"][k], reps, boot) for k in ARMS if k not in ("constant", "rule")},
                              "correct_vs_seen": cmp_row(r["cluster"], r["nll"]["learned_seen"], r["nll"]["learned"], reps, boot)}  # 正確呼叫 vs 錯誤呼叫（正 = 正確呼叫較好），供勘誤用
    for gname, qs in groups.items():
        if not qs:
            continue
        cl = np.concatenate([folds_res[q]["cluster"] for q in qs])
        bs = np.concatenate([folds_res[q]["base_nll"] for q in qs])
        nl = {k: np.concatenate([folds_res[q]["nll"][k] for q in qs]) for k in ARMS}
        boot = fm.Boot(cl, reps)
        out["pooled"][gname] = {"folds": qs, "rows": int(len(cl)), "base_nll": round(float(bs.mean()), 6),
                                "vs_constant": {k: cmp_row(cl, bs, nl[k], reps, boot) for k in ARMS if k != "constant"},
                                "vs_rule": {k: cmp_row(cl, nl["rule"], nl[k], reps, boot) for k in ARMS if k not in ("constant", "rule")},
                                "correct_vs_seen": cmp_row(cl, nl["learned_seen"], nl["learned"], reps, boot)}
    stats = {}
    if "all" in out["pooled"]:
        for c in CANDS:
            k = TIER_KEY[c]
            worst = min(out["per_fold"][q]["vs_constant"][k]["rel"]["value"] for q in folds)
            stats[c] = {"worst_fold_rel": worst, "pooled_rel": out["pooled"]["all"]["vs_constant"][k]["rel"]["value"], "vs_rule_lo": out["pooled"]["all"]["vs_rule"][k]["rel"]["lo"],
                        "pooled_rel_ci": [out["pooled"]["all"]["vs_constant"][k]["rel"]["lo"], out["pooled"]["all"]["vs_constant"][k]["rel"]["hi"]],
                        "vs_rule_rel": out["pooled"]["all"]["vs_rule"][k]["rel"]["value"], "worst_fold": min(folds, key=lambda q: out["per_fold"][q]["vs_constant"][k]["rel"]["value"])}
        out["decision"] = decide(stats)
    return out


def part_run(jd: Any, p1: Any, quick: bool, folds: tuple[str, ...], reps: int, t_start: float) -> dict[str, Any]:
    paths = ftr.Paths(quick)
    res_folds: dict[str, dict[str, Any]] = {}
    tracking: list[dict[str, Any]] = []
    wdiag: dict[str, Any] = {}
    for q in folds:
        r = run_fold(jd, p1, paths, q)
        res_folds[q] = r
        tracking += r["tracking"]
        wdiag[q] = r["wdiag"]
    summ = summarize(res_folds, reps)
    res = {"design": {"doc": "docs/far-gate.md", "window_weeks": N_WIN, "min_rows": MIN_ROWS, "candidates": list(CANDS), "references": list(REFS), "safe_min": SAFE_MIN,
                      "baseline": "far_train 快取的 BASE（單一原始種子；常數閘）", "eval": "非 DH（main）、有交易的列的條件聯合負對數似然；只換 S3 的閘項", "reps": reps, "quick": quick},
           "folds": list(folds), **summ, "tracking": tracking, "window_diag": wdiag}
    res["runtime_seconds"] = round(time.time() - t_start)
    res["peak_memory_gb"] = fj.peak_memory_gb()
    return res


# ---------------------------------------------------------------------------------------------
# 圖：每週實際與各閘預測的平均 OTHER 機率（八折接起來；只讀結果 JSON）
# ---------------------------------------------------------------------------------------------

SVG_SERIES = (  # (鍵, 標籤, 顏色, 線寬, 虛線, 是否畫)
    ("actual", "實際", "#0b0b0b", 2.5, "", True),
    ("constant", "常數閘", "#898781", 2.0, "", True),
    ("learned", "學習式（正確呼叫）", "#d1741b", 2.0, "", True),
    ("p_roll", "P-roll", "#2a78d6", 2.5, "", True),
    ("learned_seen", "學習式（錯誤呼叫，快取）", "#e9b98a", 1.5, "5 3", True),
)


def tracking_svg(res: dict[str, Any]) -> str:
    """八折接起來的每週序列。橫軸 = 評估週（依折接起來），縱軸 = OTHER（不在候選集內）的比例或預測的平均機率。寬 ≤ 950 px。"""
    tr = res["tracking"]
    W, H = 940, 400
    px0, px1, py0, py1 = 56, W - 24, 112, H - 70
    n = len(tr)
    vals = [r[k] for r in tr for k, *_ in SVG_SERIES if k in r]
    vmax = max(0.05, math.ceil(max(vals) * 20) / 20) if vals else 0.4
    ink, ink2, surface, grid = ft.INK, ft.INK2, ft.SURFACE, ft.GRID

    def xp(i: int) -> float:
        return px0 + (px1 - px0) * (i + 0.5) / max(n, 1)

    def yp(v: float) -> float:
        return py1 - (py1 - py0) * v / vmax
    esc = ft.svg_escape
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="每週實際的 OTHER 比例與各種閘預測的平均 OTHER 機率" font-family="system-ui, -apple-system, \'Noto Sans TC\', \'Microsoft JhengHei\', sans-serif" font-size="13">',
         f'<rect width="{W}" height="{H}" fill="{surface}"/>',
         f'<text x="16" y="26" font-size="17" font-weight="600" fill="{ink}">閘跟得上 OTHER 比例的變動嗎？</text>',
         f'<text x="16" y="48" fill="{ink2}" font-size="12">縱軸 = 買進列中「主要買進的資產不在候選集內」的比例（實際），或各種閘預測的平均 OTHER 機率。八折（2020Q1 到 2021Q4）的評估週接起來。</text>',
         f'<text x="16" y="66" fill="{ink2}" font-size="12">P-roll 用已實現的最近 13 週重新校正截距；學習式閘的校準用一季前的比例。</text>']
    lx = 16
    for k, lab, col, lw, dash, show in SVG_SERIES:
        if not show:
            continue
        o.append(f'<line x1="{lx}" y1="83" x2="{lx + 26}" y2="83" stroke="{col}" stroke-width="{lw}"' + (f' stroke-dasharray="{dash}"' if dash else "") + "/>")
        o.append(f'<text x="{lx + 32}" y="87" fill="{ink2}" font-size="12">{esc(lab)}</text>')
        lx += 32 + 13 * len(lab) + 26
    for k in range(int(round(vmax * 20)) + 1):
        v = k / 20
        if abs(v * 10 - round(v * 10)) > 1e-9 and vmax > 0.3:
            continue
        o.append(f'<line x1="{px0}" y1="{yp(v):.1f}" x2="{px1}" y2="{yp(v):.1f}" stroke="{grid}" stroke-width="0.5"/>')
        o.append(f'<text x="{px0 - 6}" y="{yp(v) + 4:.1f}" text-anchor="end" fill="{ink2}" font-size="11">{v * 100:.0f}%</text>')
    last_fold, start_i = None, 0
    for i, r in enumerate(tr + [{"fold": None}]):
        if r["fold"] != last_fold:
            if last_fold is not None:
                o.append(f'<text x="{(xp(start_i) + xp(i - 1)) / 2:.1f}" y="{py1 + 18}" text-anchor="middle" fill="{ink2}" font-size="12">{last_fold}</text>')
                if r["fold"] is not None:
                    xb = (xp(i - 1) + xp(i)) / 2
                    o.append(f'<line x1="{xb:.1f}" y1="{py0}" x2="{xb:.1f}" y2="{py1 + 4}" stroke="{ink2}" stroke-width="0.8" stroke-dasharray="2 3"/>')
            last_fold, start_i = r["fold"], i
    for k, lab, col, lw, dash, show in SVG_SERIES:
        if not show or not all(k in r for r in tr) or not tr:
            continue
        pts = " ".join(f"{xp(i):.1f},{yp(r[k]):.1f}" for i, r in enumerate(tr))
        o.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{lw}" stroke-linejoin="round"' + (f' stroke-dasharray="{dash}"' if dash else "") + f'><title>{esc(lab)}</title></polyline>')
    o.append(f'<text x="{(px0 + px1) / 2:.1f}" y="{py1 + 40}" text-anchor="middle" fill="{ink2}" font-size="12">評估週（依折接起來）</text>')
    o.append(f'<text x="16" y="{H - 10}" fill="{ink2}" font-size="11">逐項細節見 docs/far-gate.md。圖只讀 docs/experiments/far_gate2.json。八折是看過的折，結論只看方向。</text>')
    o.append("</svg>")
    return "\n".join(o)


def part_figures(quick: bool) -> None:
    src = (OUT_DIR / "quick" / "far_gate2_smoke.json") if quick else OUT_JSON
    res = json_load(src)
    dst = (OUT_DIR / "quick" / "tracking.svg") if quick else (FIG_DIR / "tracking.svg")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(tracking_svg(res), encoding="utf-8")
    log(f"圖：{dst}")


def json_load(path: Path) -> dict[str, Any]:
    import json

    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------------
# 主程式
# ---------------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="FAR-Trans 學習式 OTHER 閘的保護機制（docs/far-gate.md）")
    ap.add_argument("--part", required=True, choices=("smoke", "run", "figures"))
    ap.add_argument("--quick", action="store_true", help="10%% 面板、bootstrap 200 次；輸出在 outputs/far_gate2/quick/，不是證據")
    ap.add_argument("--registered", action="store_true", help="完整資料的正式執行：登錄文件 commit 之後才加")
    ap.add_argument("--folds", default=None, help="逗號分隔的測試季（必須在 2020Q1–2021Q4）")
    ap.add_argument("--reps", type=int, default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows 管線預設不是 UTF-8
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.part == "smoke" and not args.quick:
        ap.error("--part smoke 只能搭配 --quick")
    if args.part == "run" and not args.quick and not args.registered:
        ap.error("--part run 在完整資料上需要 --registered（登錄文件 commit 之後才加）")
    folds = tuple(f for f in args.folds.split(",") if f) if args.folds else (QUICK_FOLDS if args.quick else FOLDS)
    for q in folds:
        if q not in FOLDS:
            raise AssertionError(f"{ft.STEP2_FORBIDDEN_MSG}：{q} 不在 {FOLDS[0]}–{FOLDS[-1]}")
    reps = args.reps or (QUICK_REPS if args.quick else REPS)
    if args.part == "figures":  # 只讀結果 JSON，不載入資料
        part_figures(args.quick)
        return 0
    t_start = time.time()
    jd, p1 = ft.load_data(args.quick)
    log(f"資料就緒（{time.time() - t_start:.0f} 秒）")
    res = part_run(jd, p1, args.quick, folds, reps, t_start)
    if args.quick:
        dst = OUT_DIR / "quick" / ("far_gate2_smoke.json" if args.part == "smoke" else "far_gate2_quick.json")
        fj.write(dst, res)
    else:
        tmp = OUT_DIR / "far_gate2.tmp.json"
        fj.write(tmp, res)  # 先寫暫存檔，成功才搬到 docs/experiments/
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(tmp), str(OUT_JSON))
        dst = OUT_JSON
    d = res.get("decision")
    if d:
        log(f"判定：建議的閘 = {d['recommended']}（{d['reason']}）")
        for c, s in d["candidates"].items():
            log(f"  {c}: 最差折 {s['worst_fold_rel'] * 100:+.2f}%（{'過' if s['safe'] else '未過'}）；合併 {s['pooled_rel'] * 100:+.2f}%；對規則式下界 {s['vs_rule_lo'] * 100:+.2f}%（{'過' if s['useful'] else '未過'}）")
    log(f"完成：{dst}（{time.time() - t_start:.0f} 秒；峰值記憶體 {res['peak_memory_gb']} GB）")
    return 0


if __name__ == "__main__":
    sys.exit(main())

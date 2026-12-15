"""FAR-Trans 階段 6 延伸：滾動折上重算「從聯合模型導出的銀行指標」（D1–D5），比較階段 6 的原模型與第一輪訓練做法的配方。
設計與事先登錄的規則：docs/far-derived.md。只 import 既有的 far_joint、far_joint_tune、far_ladder、far_models、far_next、far_panel、far_train，不修改它們。

    uv run --with lightgbm --with scikit-learn --with pyarrow --with psutil python scripts/experiments/far_derived2.py --part smoke --quick
    uv run --with lightgbm --with scikit-learn --with pyarrow --with psutil python scripts/experiments/far_derived2.py --part run --registered   # 完整八折，可續跑
    uv run --with lightgbm --with scikit-learn --with pyarrow --with psutil python scripts/experiments/far_derived2.py --part tables           # 讀 JSON → 文件的表與 docs/far-derived/indicators.svg

範圍：2020Q1–2021Q4 八個滾動折（ft.period_fold_tune：訓練 < 前一季開始、校準 = 前一季、評估 = 測試季、**不含 DH**）。**不碰 2022 年、不碰 DH**（擬合、校準、評估都擋）。
兩個臂（共用同一個 S1）：原模型 = 階段 6 的折程序（fj.run_conditional(need_all=True)，常數閘）；配方 = S2 用 R+F+E、S3 用 R+E、S4 用 R+F+E 且不帶 C1（導出邊際量時 S4 不能看到 S2、S3 的實際結果）。
不打 LLM、不連網。LightGBM 與 BLAS 執行緒上限 5。
"""

from __future__ import annotations

import os

THREADS = 5
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # 必須在 import numpy 之前
    os.environ[_v] = str(THREADS)

import argparse  # noqa: E402
import contextlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Callable, Iterator  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import far_joint as fj  # noqa: E402
import far_joint_tune as ft  # noqa: E402
import far_ladder as fl  # noqa: E402
import far_models as fm  # noqa: E402
import far_next as fn  # noqa: E402
import far_panel as fp  # noqa: E402
import far_train as tr  # noqa: E402  （import 時把執行緒全域設成 5）

ROOT = fj.ROOT
OUT_DIR = ROOT / "outputs" / "far_derived2"
OUT_JSON = ROOT / "docs" / "experiments" / "far_derived2.json"
DOC_PATH = ROOT / "docs" / "far-derived.md"
FIG_DIR = ROOT / "docs" / "far-derived"
PHASE6_JSON = ft.PHASE6_JSON

# ---- 事先登錄的設定（docs/far-derived.md）-----------------------------------------------------
FOLDS: tuple[str, ...] = tr.FOLDS  # 2020Q1 到 2021Q4 共 8 折
QUICK_FOLDS: tuple[str, ...] = ("2020Q4", "2021Q4")  # 冒煙：10% 面板
SEEDS: tuple[int, ...] = tr.SEED_OFFSETS  # E：五個種子
REPS, QUICK_REPS = 2000, 200
LAST_ALLOWED = ft.STEP1_END  # 2021-12-31
ANCHOR_REL_TOL = 5e-4  # 原模型在每折「模型 vs 規則」的相對改善，和 far_joint.json 的差上限（0.05 個百分點）
ANCHOR_LP_TOL = 1e-4  # 逐列對數機率的最大差上限（nats）；快取是同一台機器同一份程式存的，通常是 0
PHASE6_FOLD_REF = {"2020Q1": 0.0405, "2020Q2": 0.0795, "2020Q3": 0.0930, "2020Q4": 0.0906, "2021Q1": 0.0916, "2021Q2": 0.0875, "2021Q3": 0.0790, "2021Q4": 0.1109}  # 任務給的數字（四捨五入到 0.01 個百分點）
IND = ("D5", "D1", "D2")  # 個人層級指標（報告順序：D5 事件最多，是唯一判定的）
THIN_EVENTS, THIN_CLUSTERS = fj.DROP_MIN_EVENTS, fj.DROP_MIN_CLUSTERS  # 專用模型的訓練事件 < 300 或群 < 100 → 只描述（階段 6 修訂 A3）
MIN_JUDGED_FOLDS = 2  # 專用模型夠格（不薄）的折至少這麼多個才下判定
GATE_ARMS = ("orig", "recipe")
SERIES3 = ("last_week", "mean_4w", "constant_train_rate")  # D3、D4 的三個基線
FIG_ORIG, FIG_RECIPE, FIG_REF = "#898781", "#104281", "#c4700b"
AUDIT_TEXT = {
    "D1": "S1 · S2 · S3（P(交易)·P(含買進)·P(S3 是基金)；S3 含 OTHER_fund 與常數閘）",
    "D2": "S1 · S2 · S3（同 D1，債券；最依賴 OTHER_bond 的閘）",
    "D5": "S1 · S2（P(交易)·P(含賣出)）；**不用 S3、S4、S5、S6**",
    "D3": "S1 · S2 · S3（桶期望數 = Σ P(交易)·P(含買進)·P(S3 ∈ 桶)）；不用 S4",
    "D4": "S1 · S2 · S4（Σ P(交易)·P(含買進)·E[金額 | S4]）；**不用 S3**；只有 D4 用到 S4",
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------
# 防護：擬合、校準、評估的遮罩都不得含 DH、測試期（split 2）、目標週結束日晚於 2021-12-31 的列（不依賴 fj.check_period）
# ---------------------------------------------------------------------------------------------


def assert_clean_mask(m: np.ndarray, jd: Any, name: str) -> None:
    m = np.asarray(m, bool)
    if np.any(jd.is_dh[m]):
        raise AssertionError(f"{name}：不得含 DH")
    if np.any(jd.split1[m] == 2):
        raise AssertionError(f"{name}：不得含測試期（split 2 = 2022 年）")
    if np.any(jd.t_end[m] > LAST_ALLOWED):
        raise AssertionError(f"{name}：目標週結束日不得晚於 {LAST_ALLOWED.date()}（2022 年）")


def guard_period(per: fj.Period, jd: Any) -> None:
    """三個遮罩（訓練、校準、評估）與 R 的擬合遮罩（訓練 ∪ 校準）都要乾淨；三者互不重疊（評估不得被擬合或校準看到）。"""
    for nm in ("train", "cal", "ev"):
        assert_clean_mask(getattr(per, nm), jd, f"{per.name}.{nm}")
    assert_clean_mask(per.train | per.cal, jd, f"{per.name}.train∪cal")
    if np.any(per.ev & (per.train | per.cal)) or np.any(per.train & per.cal):
        raise AssertionError(f"{per.name}：訓練、校準、評估遮罩不得重疊")


def guard_rows(rows: np.ndarray, jd: Any, name: str) -> None:
    """給定一組面板列（掃描、預測、輸出用）：同樣的三項禁止。"""
    m = np.zeros(jd.n, bool)
    m[np.asarray(rows, np.int64)] = True
    assert_clean_mask(m, jd, name)


def assert_gate_covers_cal(gs: dict[str, Any], per: fj.Period) -> None:
    """far-gate.md 第 5 節：gate_stage 的 pred_rows 必須含校準列（否則 model 層的截距校準取到錯的分數）。pred_rows = 校準列 ∪ 評估列。"""
    pr = np.asarray(gs["pred_rows"])
    need = np.flatnonzero(per.cal | per.ev)
    if not np.all(np.isin(np.flatnonzero(per.cal), pr)) or not np.all(np.isin(need, pr)):
        raise AssertionError("gate_stage 的 pred_rows 必須含校準列與評估列（docs/far-gate.md 第 5 節）")


def make_period(jd: Any, q: str) -> fj.Period:
    per = ft.period_fold_tune(jd, q)  # 不在 2020Q1–2021Q4 的季直接丟 AssertionError；評估列不含 DH
    guard_period(per, jd)
    return per


# ---------------------------------------------------------------------------------------------
# 路徑與快取（每折每臂存快取，中斷後續跑）
# ---------------------------------------------------------------------------------------------


class Paths:
    def __init__(self, quick: bool = False, root: Path | None = None, first_round: Path | None = None):
        self.quick = quick
        self.root = (root or OUT_DIR) / ("quick" if quick else "")
        self.cache = self.root / "cache"
        self.own = tr.Paths(quick, root=root or OUT_DIR)  # 自己的成員模型（第一輪沒有時才訓練）；root / models
        self.first = tr.Paths(quick, root=first_round)  # 第一輪（outputs/far_train）：只讀
        self.second = tr.Paths(quick, root=ROOT / "outputs" / "far_train2")  # 第二輪的快取（錨點用，只讀）

    def fold(self, q: str, name: str) -> Path:
        return self.cache / q / name


def save_npz(path: Path, arrays: dict[str, np.ndarray], info: dict[str, Any]) -> None:
    tr.save_npz(path, arrays, info)


def load_npz(path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    return tr.load_npz(path)


# ---------------------------------------------------------------------------------------------
# 臂的資料：每臂對校準期與評估期的全部列給出的導出量
# ---------------------------------------------------------------------------------------------

ARM_FIELDS = ("p_buy", "p_sell", "pfund", "pbond", "cf_fund", "cf_bond", "e_amt", "e_amt_mean")


def expand(rows: np.ndarray, v: np.ndarray, n: int) -> np.ndarray:
    out = np.full(n, np.nan)
    out[rows] = v
    return out


def arm_full(arrays: dict[str, np.ndarray], n: int) -> dict[str, np.ndarray]:
    """npz → 長度 n 的陣列（校準期與評估期的列有值，其餘 NaN）。"""
    rows = arrays["rows"]
    return {k: expand(rows, arrays[k], n) for k in ARM_FIELDS}


def check_arm(arm: dict[str, np.ndarray], rows: np.ndarray, w: np.ndarray | None = None, tol: float = 1e-9) -> dict[str, float]:
    """機率合法：p_buy、p_sell 在 [0, 1]、pfund + pbond ≤ 1、cf_fund + cf_bond ≤ 1、金額期望值為正且有限；全部列都有值。回傳幾個摘要（供記錄）。"""
    for k in ARM_FIELDS:
        if not np.isfinite(arm[k][rows]).all():
            raise AssertionError(f"臂的 {k} 在校準期或評估期的列有缺值或非有限")
    for k in ("p_buy", "p_sell", "pfund", "pbond", "cf_fund", "cf_bond"):
        v = arm[k][rows]
        if v.min() < -tol or v.max() > 1 + tol:
            raise AssertionError(f"{k} 不在 [0, 1]")
    if (arm["pfund"][rows] + arm["pbond"][rows]).max() > 1 + tol:
        raise AssertionError("pfund + pbond 超過 1")
    if (arm["cf_fund"][rows] + arm["cf_bond"][rows]).max() > 1 + tol:
        raise AssertionError("cf_fund + cf_bond 超過 1")
    if (arm["e_amt_mean"][rows] <= 0).any() or (arm["e_amt"][rows] <= 0).any():
        raise AssertionError("買進金額期望值必須為正")
    return {"max_pfund_plus_pbond": float((arm["pfund"][rows] + arm["pbond"][rows]).max()), "max_p_buy": float(arm["p_buy"][rows].max()), "max_p_sell": float(arm["p_sell"][rows].max())}


def bucket_expected(bsum: np.ndarray, j: int, q: float, shares: np.ndarray, w_ev: np.ndarray, g_ev: np.ndarray, n_groups: int, top: int = fj.TOP_ASSETS) -> np.ndarray:
    """D3 的桶期望數（與 fj.s3_stage 的 need_all 區塊同一個公式；校準量 j、q、shares 在一折內是常數）：
    (1 − q) × 候選內 softmax 質量依桶加總（bsum[:, j, :]，已含列權重 w = P(交易)·P(含買進)）；OTHER 質量 q × 類別份額 × 該週權重和，加到「其餘」桶 top + 類別。"""
    exp_b = (1.0 - q) * np.array(bsum[:, j, :], dtype=np.float64)
    wsum = np.bincount(g_ev, weights=w_ev, minlength=n_groups)
    for c in range(3):
        exp_b[:, top + c] += q * float(shares[c]) * wsum
    return exp_b


def check_bucket_mass(exp_b: np.ndarray, w_ev: np.ndarray, g_ev: np.ndarray, n_groups: int, q: float, nocand: np.ndarray, rtol: float = 1e-6) -> None:
    """桶期望數的每週加總 = 該週權重和（沒有候選的列只貢獻 OTHER 質量 q·w，不貢獻候選內的 (1 − q)·w，所以扣掉）。"""
    wsum = np.bincount(g_ev, weights=w_ev, minlength=n_groups)
    lost = (1.0 - q) * np.bincount(g_ev, weights=w_ev * nocand, minlength=n_groups)
    if not np.allclose(exp_b.sum(1), wsum - lost, rtol=rtol, atol=1e-9):
        raise AssertionError("D3 的桶期望數加總不等於權重和")


# ---------------------------------------------------------------------------------------------
# S1（兩臂共用）：fj.s1_stage；校準列用交叉擬合的機率（s1_stage 內建：per.crossfit = False 時對校準列另做交叉擬合）
# ---------------------------------------------------------------------------------------------


def run_s1(jd: Any, per: fj.Period) -> dict[str, Any]:
    guard_period(per, jd)
    res = fj.s1_stage(jd, per, fl.Stage("val"))
    p = res["P"]["model"]
    rows = np.flatnonzero(per.cal | per.ev)
    if not np.isfinite(p[rows]).all() or p[rows].min() < 0 or p[rows].max() > 1:
        raise AssertionError("S1 的機率在校準期或評估期有缺值或不在 [0, 1]")
    return {"rows": rows, "p": p[rows].astype(np.float64), "info": res["info"]}


# ---------------------------------------------------------------------------------------------
# 原模型臂：階段 6 的折程序，原樣呼叫 fj.run_conditional(need_all=True)（常數閘；不在 ext_grid 範圍內）
# ---------------------------------------------------------------------------------------------


def orig_arm(jd: Any, p1: Any, per: fj.Period, p_trade: np.ndarray) -> dict[str, Any]:
    if tuple(fj.TEMPS) != tuple(tr.TEMPS_BASE):
        raise AssertionError("原模型臂必須用階段 6 的 9 格溫度（不得在 ext_grid 範圍內）")
    guard_period(per, jd)
    t0 = time.time()
    cond = fj.run_conditional(jd, p1, per, True, None, p_trade)
    gs = cond["gate_stage"]
    assert_gate_covers_cal(gs, per)
    rows = np.union1d(np.flatnonzero(per.ev), np.flatnonzero(per.cal))
    if not np.array_equal(np.asarray(gs["pred_rows"]), rows):
        raise AssertionError("gate_stage 的 pred_rows 應等於 校準列 ∪ 評估列")
    arrays: dict[str, np.ndarray] = {"rows": rows}
    for k in ("p_buy", "p_sell", "pfund", "pbond", "cf_fund", "cf_bond", "e_amt", "e_amt_mean"):
        arrays[k] = np.asarray(cond[k], np.float64)[rows]
    arrays["bucket_expected"] = np.asarray(cond["bucket_expected"], np.float64)
    d3 = cond["d3"]
    arrays["d3_weeks"], arrays["d3_boa"], arrays["d3_top"] = np.asarray(d3["weeks"]), np.asarray(d3["bucket_of_asset"]), np.asarray(d3["top_assets"])
    arrays["edges"], arrays["bin_val"], arrays["bin_mean"] = np.asarray(cond["edges"]), np.asarray(cond["bin_val"]), np.asarray(cond["bin_mean"])
    arrays["gate_rule_P"] = np.asarray(gs["P"]["rule"], np.float64)
    trade = np.flatnonzero(per.ev & (jd.y_trade == 1))
    arrays["trade_rows"] = trade
    for s in fj.STAGES[1:]:
        for t in ("L1", "model"):
            arrays[f"lp_{s}_{t}"] = np.asarray(cond["lp"][s][t], np.float64)[trade]
    info = {"selected": cond["selected"], "seconds": round(time.time() - t0, 1), "s3": {k: cond["info"]["S3"].get(k) for k in ("scan_seconds", "scan_rows", "temperature_chosen", "temperature_at_grid_edge", "cal_other_rate", "train_other_rate", "rule")},
            "s3gate": {k: gs["info"].get(k) for k in ("cal_nll_by_tier", "best_selected_this_run", "gbm_rounds")}, "n_ev": int(per.ev.sum()), "n_cal": int(per.cal.sum())}
    return {"arrays": arrays, "info": info}


# ---------------------------------------------------------------------------------------------
# 配方臂：S2 = R + F + E、S4 = R + F + E（不帶 C1）、S3 = R + E；校準列用「未重訓」的集成、評估列用重訓的集成
# ---------------------------------------------------------------------------------------------


@contextlib.contextmanager
def capture_fit(seeds: tuple[int, ...], retrain: bool, cap: dict[str, Any]) -> Iterator[None]:
    """暫時把 fm.fit_gbm 換成「種子集成（+ R 重訓）」的版本（與 tr.patched_tab_fit 在 tau = None 時相同），並把未重訓的集成存進 cap["orig"]（校準列要用）；離開一定還原。"""
    orig_fit = fm.fit_gbm

    def fit(X_tr, y_tr, X_va, y_va, names, objective="binary", num_class=None, w_tr=None, w_va=None):
        if objective != "multiclass":
            raise AssertionError("capture_fit 只處理表格階段的多類 GBM")
        origs, news = [], []
        for k in seeds:
            r = tr.train_one("multi", tr.Data(X_tr, y_tr, X_va, y_va, list(names), None, None, None, num_class), fm.SEED + k, retrain)
            origs.append(r["orig"])
            news.append(r["new"])
        cap["orig"], cap["new"], cap["rounds"], cap["rounds_new"] = tr.Scorer(origs), tr.Scorer(news), [m[1] for m in origs], [m[1] for m in news]
        return tr.Scorer(news), tr.mean_rounds(news)

    fm.fit_gbm = fit
    try:
        yield
    finally:
        fm.fit_gbm = orig_fit


def tab_inputs(stage: str, jd: Any, fc: tr.FoldCtx, fs: tr.FeatureStore, feat_f: bool, c1: bool = False) -> tuple[Callable, list[str], np.ndarray, np.ndarray, int]:
    """S2 或 S4 的 xfn、特徵名、目標、母體、類別數（與 tr.tab_arm 相同；S4 絕不帶 C1）。"""
    if c1:
        raise AssertionError("配方的 S4 不得帶 C1：導出邊際量時 S4 不能看到 S2、S3 的實際結果")
    o = jd.out
    if stage == "S2":
        y, pop, K = jd.y_class.astype(np.int64), jd.y_class >= 0, 3
        names = [*fm.BEH, *fp.OWN_HISTORY]

        def base_x(r):
            return np.hstack([jd.beh[r], jd.own[r]])
    elif stage == "S4":
        y, pop, K = fc.y4, o.has_buy, fj.S4_BINS
        names = [*fm.BEH, *fl.AMT]

        def base_x(r):
            return np.hstack([jd.beh[r], jd.amt_feat[r]])
    else:
        raise KeyError(stage)
    extras: list[tuple[list[str], Callable]] = [(tr.F_NAMES, fs.f_feats)] if feat_f else []
    names = [*names, *[nm for ns, _f in extras for nm in ns]]

    def xfn(r: np.ndarray) -> np.ndarray:
        return np.hstack([base_x(r)] + [f(r) for _ns, f in extras]) if extras else base_x(r)

    return xfn, names, y, pop, K


def tab_all_rows(stage: str, jd: Any, fc: tr.FoldCtx, per: fj.Period, fs: tr.FeatureStore, seeds: tuple[int, ...], retrain: bool, feat_f: bool, ev_rows: np.ndarray, cal_rows: np.ndarray,
                 locked_model: str = "L3", step: int = 400_000) -> dict[str, Any]:
    """表格階段（S2、S4）對指定的評估列（重訓的集成）與校準列（未重訓的集成）給出機率。校準列不用重訓的模型（樣本內），這和 R 的規格一致（校準量沿用未重訓的模型）。"""
    guard_period(per, jd)
    xfn, names, y, pop, K = tab_inputs(stage, jd, fc, fs, feat_f)
    cap: dict[str, Any] = {}
    t0 = time.time()
    with capture_fit(seeds, retrain, cap):
        r = fj.tab_stage(stage, jd, per, xfn, names, y, pop, None, K, np.asarray(ev_rows, np.int64), locked_model=locked_model, want_l2=False)
    if r["info"].get("dropped"):
        raise tr.StageDropped(f"{fc.q} {stage}：訓練列太少")
    P_ev = r["P"]["model"]
    tr.check_probs(P_ev)
    P_cal = np.zeros((len(cal_rows), K))
    for a0 in range(0, len(cal_rows), step):
        P_cal[a0:a0 + step] = cap["orig"].predict(xfn(cal_rows[a0:a0 + step])).reshape(-1, K)
    P_cal = fj.floor_mix(P_cal)
    if len(cal_rows):
        tr.check_probs(P_cal)
    return {"P_ev": P_ev, "P_cal": P_cal, "y": y, "info": {"rounds": cap["rounds"], "rounds_new": cap["rounds_new"], "seconds": round(time.time() - t0, 1), "n_features": len(names)}}


class Timed:
    """包住一個 Scorer，累計 predict 花的秒數（估計耗時用）。"""

    def __init__(self, scorer: Any):
        self.scorer, self.seconds = scorer, 0.0

    def predict(self, X: np.ndarray) -> np.ndarray:
        t0 = time.time()
        out = self.scorer.predict(X)
        self.seconds += time.time() - t0
        return out


def scan_rows(p1: Any, rows: np.ndarray, model: Any, cat_of: np.ndarray, w: np.ndarray | None = None, g: np.ndarray | None = None, n_groups: int = 0, boa: np.ndarray | None = None, nb: int = 0,
              with_cat: bool = True, chunk: int = 2000) -> dict[str, Any]:
    """rows 的選項集統計（沒有規則排名）：n_cand、in_set、s_true、logz（各溫度；fj.TEMPS 在呼叫時讀）、cat_frac、bsum（w ≠ None 時）。"""
    parts = []
    for c0 in range(0, len(rows), chunk):
        sub = rows[c0:c0 + chunk]
        u, a = p1.gen_pairs(sub, fj.N_BACK)
        kw: dict[str, Any] = {}
        if boa is not None and w is not None and g is not None:
            kw = dict(unit_w=w[sub], unit_group=g[sub], n_groups=n_groups, n_buckets=nb)
        if len(u) == 0:
            if kw:
                kw["pair_bucket"] = np.zeros(0, np.int64)
            parts.append(fj.pair_stats(np.zeros(0, np.int64), len(sub), np.zeros(0, bool), np.zeros(0), {}, pair_cat=np.zeros(0) if with_cat else None, **kw))
            continue
        f = p1.features(sub, u, a)
        s = model.predict(p1.matrix(f))
        if kw:
            kw["pair_bucket"] = boa[a]
        parts.append(fj.pair_stats(u, len(sub), p1.truth_flag(sub, u, a), s, {}, pair_cat=cat_of[a] if with_cat else None, **kw))
    return fj.concat_stats(parts)


def merge_stats(st_cal: dict[str, Any], st_ev: dict[str, Any]) -> dict[str, Any]:
    """校準列與評估列的統計串起來；bsum 只有評估列有（校準列的權重是 0），原樣帶過去。"""
    out = {k: np.concatenate([st_cal[k], st_ev[k]]) for k in st_ev if k != "bsum"}
    if "bsum" in st_ev:
        out["bsum"] = st_ev["bsum"]
    return out


def s3_members(jd: Any, p1: Any, fc: tr.FoldCtx, per: fj.Period, paths: Paths, seeds: tuple[int, ...]) -> list[dict[str, Any]]:
    """S3 的 R 成員模型（每個種子一個）：第一輪的 outputs/far_train/models 有就唯讀載入，沒有才訓練並存到 outputs/far_derived2/models（絕不寫進第一輪的目錄）。"""
    o = jd.out
    tr_rows = np.flatnonzero(o.has_buy & per.train)
    va_rows = np.flatnonzero(o.has_buy & per.cal)
    n_cl = int(len(np.unique(jd.cluster[tr_rows]))) if len(tr_rows) else 0
    if len(tr_rows) < fj.DROP_MIN_EVENTS or n_cl < fj.DROP_MIN_CLUSTERS or len(va_rows) == 0:
        raise tr.StageDropped(f"{fc.q} S3：訓練列太少")
    mems = []
    for k in seeds:
        spec1 = tr.Spec(seeds=(k,), retrain=True)
        files = tr._member_files(paths.first, fc.q, "S3", tr.stage_tag("S3", spec1))
        have_first = all(f.exists() for f in files)

        def build(k=k):
            Xtr, ytr, gtr, _u = tr.p1_train_set_x(p1, tr_rows, fj.N_BACK, fj.SEED + k)
            Xva, yva, gva, _ = tr.p1_train_set_x(p1, va_rows, fj.N_BACK, fj.SEED + 1 + k)
            return tr.train_one("lambdarank", tr.Data(Xtr, ytr, Xva, yva, list(fn.P1_FEATURES), None, gtr, gva), fn.SEED + k, True)

        m = tr.get_member(paths.first if have_first else paths.own, fc.q, "S3", spec1, build)  # 第一輪的檔案齊全 → 只載入（不會寫）
        m["from_first_round"] = have_first
        mems.append(m)
    return mems


def s3_pipeline(jd: Any, p1: Any, fs: tr.FeatureStore, fc: tr.FoldCtx, per: fj.Period, paths: Paths, seeds: tuple[int, ...], cal_scan: np.ndarray, ev_scan: np.ndarray,
                w_ev: np.ndarray | None = None, g_ev: np.ndarray | None = None, n_groups: int = 0, boa: np.ndarray | None = None, nb: int = 0, with_cat: bool = True) -> dict[str, Any]:
    """S3（R + E）：校準列用未重訓的集成掃描、評估列用重訓的集成掃描，各溫度（延伸的 17 格）的統計 → fj.choice_calibrate（常數 OTHER 閘）。
    cal_scan 必須包含全部「有買進的校準列」（校準用）；掃描順序 = 校準列、評估列。"""
    guard_period(per, jd)
    guard_rows(cal_scan, jd, "S3 校準掃描")
    guard_rows(ev_scan, jd, "S3 評估掃描")
    o = jd.out
    mems = s3_members(jd, p1, fc, per, paths, seeds)
    orig, new = Timed(tr.Scorer([m["orig"] for m in mems])), Timed(tr.Scorer([m["new"] for m in mems]))
    cm = fs.cm
    cat_prim = np.where(o.has_buy, jd.cat_of[np.maximum(o.buy_prim, 0)], -1).astype(np.int64)
    t0 = time.time()
    with tr.ext_grid():
        st_cal = scan_rows(p1, cal_scan, orig, jd.cat_of, with_cat=with_cat)
        w_full = g_full = None
        if w_ev is not None:
            w_full, g_full = np.zeros(jd.n), np.zeros(jd.n, np.int64)
            w_full[ev_scan], g_full[ev_scan] = w_ev, g_ev
        st_ev = scan_rows(p1, ev_scan, new, jd.cat_of, w_full, g_full, n_groups, boa, nb, with_cat=with_cat)
        scan_seconds = time.time() - t0
        rows_cat = np.concatenate([cal_scan, ev_scan])
        st = merge_stats(st_cal, st_ev)
        has_buy_cal = np.flatnonzero(o.has_buy[cal_scan])
        inc = cm[o.buy_prim[cal_scan[has_buy_cal]], jd.week[cal_scan[has_buy_cal]]]
        if not np.array_equal(st_cal["in_set"][has_buy_cal], inc) or not np.array_equal(st["n_cand"], cm.sum(0)[jd.week[rows_cat]]):
            raise AssertionError("S3：掃描得到的候選集與候選矩陣不一致")
        cal_pos = has_buy_cal  # 只有「有買進的校準列」有結果，可以拿來校準
        ev_pos = len(cal_scan) + np.arange(len(ev_scan))
        all_pos = np.arange(len(rows_cat))
        res = fj.choice_calibrate(st, jd.week[rows_cat], cat_prim[rows_cat], None, 3, fj.RANK_K["S3"], 1, [], cal_pos, all_pos, False)
    tr.check_lp(res["lp_model"][ev_pos][o.has_buy[ev_scan]])
    j, q = int(res["j"][0]), float(res["q"][0])
    out: dict[str, Any] = {"rows_cat": rows_cat, "ev_pos": ev_pos, "res": res, "st": st, "j": j, "q": q, "shares": np.array([float(res[f"share{c}"][0]) for c in range(3)]), "cat_prim": cat_prim,
                           "info": {"scan_seconds": round(scan_seconds, 1), "predict_seconds": round(orig.seconds + new.seconds, 1), "scan_rows": int(len(rows_cat)), "temperature_idx": j, "temperature": float(tr.TEMPS_EXT[j]),
                                    "temperature_at_edge": bool(j in (0, len(tr.TEMPS_EXT) - 1)), "rounds": [m["orig"][1] for m in mems], "rounds_new": [m["new"][1] for m in mems], "from_first_round": [m["from_first_round"] for m in mems],
                                    "cal_other_rate": round(float((~st["in_set"][cal_pos]).mean()), 4) if len(cal_pos) else None}}
    if with_cat:
        out["pfund"] = (1 - q) * st["cat_frac"][:, j, 1] + q * out["shares"][1]
        out["pbond"] = (1 - q) * st["cat_frac"][:, j, 2] + q * out["shares"][2]
        out["cf_fund"], out["cf_bond"] = st["cat_frac"][:, j, 1], st["cat_frac"][:, j, 2]
    return out


def recipe_arm(jd: Any, p1: Any, fs: tr.FeatureStore, fc: tr.FoldCtx, per: fj.Period, paths: Paths, p_trade: np.ndarray, orig: dict[str, np.ndarray], seeds: tuple[int, ...] = SEEDS) -> dict[str, Any]:
    """配方臂。S2 先給 p_buy、p_sell（D3 的權重要用），再掃 S3，S4 的邊界與區間值沿用原模型臂（同一個訓練遮罩的結果；assert 一致）。"""
    t0 = time.time()
    guard_period(per, jd)
    ev_rows, cal_rows = np.flatnonzero(per.ev), np.flatnonzero(per.cal)
    all_rows = np.union1d(ev_rows, cal_rows)
    n = jd.n
    if not np.array_equal(orig["rows"], all_rows):
        raise AssertionError("原模型臂與配方臂的列不一致")
    if not np.array_equal(fc.edges, orig["edges"]):
        raise AssertionError("S4 的邊界與原模型臂不一致（同一個訓練遮罩應該得到同樣的邊界）")
    info: dict[str, Any] = {}
    # S2：R + F + E
    r2 = tab_all_rows("S2", jd, fc, per, fs, seeds, True, True, ev_rows, cal_rows)
    p_buy, p_sell = np.full(n, np.nan), np.full(n, np.nan)
    for rows, P in ((ev_rows, r2["P_ev"]), (cal_rows, r2["P_cal"])):
        p_buy[rows], p_sell[rows] = P[:, 0] + P[:, 2], P[:, 1] + P[:, 2]
    info["S2"] = r2["info"]
    y2 = r2["y"]
    trade = np.flatnonzero(per.ev & (jd.y_trade == 1))
    lp_s2 = np.full(n, np.nan)
    lp_s2[ev_rows] = fj.stage_lp(r2["P_ev"], np.where(y2[ev_rows] >= 0, y2[ev_rows], -1))
    # S4：R + F + E，不帶 C1
    r4 = tab_all_rows("S4", jd, fc, per, fs, seeds, True, True, ev_rows, cal_rows)
    e_amt, e_amt_mean = np.full(n, np.nan), np.full(n, np.nan)
    for rows, P in ((ev_rows, r4["P_ev"]), (cal_rows, r4["P_cal"])):
        e_amt[rows], e_amt_mean[rows] = P @ np.nan_to_num(orig["bin_val"]), P @ np.nan_to_num(orig["bin_mean"])
    info["S4"] = r4["info"]
    # S3：R + E，全部列；D3 的權重 = P(交易)·P(含買進)（評估期）
    wk_ev = orig["d3_weeks"]
    g_ev = np.clip(np.searchsorted(wk_ev, jd.week[ev_rows]), 0, len(wk_ev) - 1).astype(np.int64)
    w_ev = p_trade[ev_rows] * p_buy[ev_rows]
    nb = fj.TOP_ASSETS + 3
    r3 = s3_pipeline(jd, p1, fs, fc, per, paths, seeds, cal_rows, ev_rows, w_ev, g_ev, len(wk_ev), orig["d3_boa"], nb)
    cat_rows = r3["rows_cat"]  # = [校準列, 評估列]（各自遞增）
    pfund, pbond, cf_fund, cf_bond = (np.full(n, np.nan) for _ in range(4))
    pfund[cat_rows], pbond[cat_rows], cf_fund[cat_rows], cf_bond[cat_rows] = r3["pfund"], r3["pbond"], r3["cf_fund"], r3["cf_bond"]
    exp_b = bucket_expected(r3["st"]["bsum"], r3["j"], r3["q"], r3["shares"], w_ev, g_ev, len(wk_ev))
    nocand = (r3["st"]["n_cand"][r3["ev_pos"]] == 0).astype(float)
    check_bucket_mass(exp_b, w_ev, g_ev, len(wk_ev), r3["q"], nocand)
    info["S3"] = r3["info"]
    lp_s3 = np.full(n, np.nan)
    hb = jd.out.has_buy[ev_rows]
    lp_s3[ev_rows[hb]] = r3["res"]["lp_model"][r3["ev_pos"]][hb]
    arrays: dict[str, np.ndarray] = {"rows": all_rows, "bucket_expected": exp_b, "trade_rows": trade, "lp_S2_model": lp_s2[trade], "lp_S3_model": lp_s3[trade]}
    for k, v in (("p_buy", p_buy), ("p_sell", p_sell), ("pfund", pfund), ("pbond", pbond), ("cf_fund", cf_fund), ("cf_bond", cf_bond), ("e_amt", e_amt), ("e_amt_mean", e_amt_mean)):
        arrays[k] = v[all_rows]
    info["seconds"] = round(time.time() - t0, 1)
    info["n_ev"], info["n_cal"] = int(len(ev_rows)), int(len(cal_rows))
    return {"arrays": arrays, "info": info}


# ---------------------------------------------------------------------------------------------
# 錨點
# ---------------------------------------------------------------------------------------------


def joint_rel_point(lp: dict[str, np.ndarray]) -> float:
    """各階段（S2–S6）在有交易的列上的條件聯合對數似然：模型 vs 規則（L1）的相對改善（點估計）；lp[(stage, tier)] 與有交易的列對齊。"""
    nll = {}
    for t in ("L1", "model"):
        nll[t] = -fj.total_from_terms({s: lp[f"{s}_{t}"] for s in fj.STAGES[1:]})[0]
    return float((nll["L1"].mean() - nll["model"].mean()) / nll["L1"].mean())


def anchor_phase6(q: str, rel: float, ref_json: dict[str, float] | None) -> dict[str, Any]:
    """原模型臂的條件聯合「模型 vs 規則」要重現 far_joint.json 的折結果（容差 0.05 個百分點）。ref_json = 檔案裡的值；PHASE6_FOLD_REF = 任務給的四捨五入值，兩者都核對。"""
    out: dict[str, Any] = {"rel": round(rel, 6)}
    ref = (ref_json or {}).get(q)
    if ref is not None:
        out["far_joint_json"] = ref
        out["diff_pp_vs_json"] = round((rel - ref) * 100, 4)
        out["ok_vs_json"] = bool(abs(rel - ref) <= ANCHOR_REL_TOL)
    out["task_value"] = PHASE6_FOLD_REF.get(q)
    if q in PHASE6_FOLD_REF:
        out["diff_pp_vs_task"] = round((rel - PHASE6_FOLD_REF[q]) * 100, 4)
        out["ok_vs_task"] = bool(abs(rel - PHASE6_FOLD_REF[q]) <= ANCHOR_REL_TOL + 5e-5 + 1e-12)  # 任務的值四捨五入到 0.01 個百分點，多給半個單位
    out["ok"] = bool(out.get("ok_vs_json", True) and out.get("ok_vs_task", True))
    return out


def max_abs_diff(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape:
        return {"ok": False, "reason": f"形狀不同 {a.shape} vs {b.shape}"}
    if not np.array_equal(np.isnan(a), np.isnan(b)):
        return {"ok": False, "reason": "NaN 的位置不同", "n": int(len(a))}
    m = ~np.isnan(a)
    d = float(np.abs(a[m] - b[m]).max()) if m.any() else 0.0
    return {"ok": bool(d <= ANCHOR_LP_TOL), "max_abs_diff": d, "n": int(m.sum())}


def read_phase6_rel() -> dict[str, float]:
    p = PHASE6_JSON
    if not p.exists():
        return {}
    d = json.loads(p.read_text(encoding="utf-8"))
    return {f["quarter"]: f["joint"]["model_vs_rule"]["rel"]["value"] for f in d.get("rolling_folds", {}).get("folds", []) if "joint" in f}


def align_to(trade: np.ndarray, rows: np.ndarray, v: np.ndarray, n: int) -> np.ndarray:
    return expand(rows, v, n)[trade]


def anchor_recipe(jd: Any, p1: Any, fs: tr.FeatureStore, fc: tr.FoldCtx, per: fj.Period, paths: Paths, recipe_arrays: dict[str, np.ndarray], prefer_ensemble: bool = True) -> dict[str, Any]:
    """配方臂的 S2、S3 在有交易的列上的逐列對數機率，對第一輪（outputs/far_train）與第二輪（outputs/far_train2）快取裡對應設定的結果。
    五個種子的集成 + R（+ F）的快取找得到（2021 年四折）→ 直接核對本次的結果；找不到（2020 年四折沒有跑過這個配方）→ 用單一種子（種子 0）R（+ F）的快取，並用同樣的程式重算單一種子版本來核對；
    S4（沒有 C1 的 R+F+E 沒有快取）→ 說明並改用「同設定重算兩次一致」。"""
    out: dict[str, Any] = {}
    trade = fc.rows
    # 配方臂的 S2、S3 逐列對數機率（有交易的列）
    mine2, mine3 = recipe_arrays["lp_S2_model"], recipe_arrays["lp_S3_model"]
    ens2 = paths.first.cache / fc.q / "S2__seeds-0+1+2+3+4_retrain-True_F-True.npz"
    ens3 = paths.first.cache / fc.q / "S3__seeds-0+1+2+3+4_retrain-True.npz"
    if prefer_ensemble and ens2.exists():
        out["S2"] = {"source": str(ens2.relative_to(ROOT)), "kind": "ensemble(E+R+F)", **max_abs_diff(mine2, load_npz(ens2)[0]["lp"])}
    if prefer_ensemble and ens3.exists():
        out["S3"] = {"source": str(ens3.relative_to(ROOT)), "kind": "ensemble(E+R)", **max_abs_diff(mine3, load_npz(ens3)[0]["lp"])}
    ev_all = np.flatnonzero(per.ev)
    cal_all = np.flatnonzero(per.cal)
    if "S2" not in out:  # 單一種子 R + F：第二輪的快取（outputs/far_train2）
        src = paths.second.cache / fc.q / "S2__retrain-True_F-True.npz"
        if src.exists():
            r = tab_all_rows("S2", jd, fc, per, fs, (0,), True, True, trade, cal_all[:0])
            lp = fj.stage_lp(r["P_ev"], np.where(r["y"][trade] >= 0, r["y"][trade], -1))
            out["S2"] = {"source": str(src.relative_to(ROOT)), "kind": "single_seed(R+F) 重算", **max_abs_diff(lp, load_npz(src)[0]["lp"])}
    if "S3" not in out:  # 單一種子 R：第一輪的快取
        src = paths.first.cache / fc.q / "S3__retrain-True.npz"
        if src.exists():
            hb_cal = cal_all[jd.out.has_buy[cal_all]]
            hb_ev = ev_all[jd.out.has_buy[ev_all]]
            r = s3_pipeline(jd, p1, fs, fc, per, paths, (0,), hb_cal, hb_ev, with_cat=False)
            lp = np.full(jd.n, np.nan)
            lp[hb_ev] = r["res"]["lp_model"][r["ev_pos"]]
            out["S3"] = {"source": str(src.relative_to(ROOT)), "kind": "single_seed(R) 重算", **max_abs_diff(lp[trade], load_npz(src)[0]["lp"])}
    for s in ("S2", "S3"):
        out.setdefault(s, {"ok": None, "reason": "找不到對應的快取"})
    # S4：沒有快取 → 重算兩次（兩次的評估列機率逐位一致）；另外用「元件」的快取核對 S4 的接線：F 單獨（種子 0）、R 單獨（種子 0）各對第一輪的快取
    ev_trade_buy = ev_all[jd.out.has_buy[ev_all]]
    for key, fname, retrain, feat_f in (("S4_F", "S4__F-True.npz", False, True), ("S4_R", "S4__retrain-True.npz", True, False)):
        src = paths.first.cache / fc.q / fname
        if not src.exists():
            out[key] = {"ok": None, "reason": "找不到對應的快取"}
            continue
        r = tab_all_rows("S4", jd, fc, per, fs, (0,), retrain, feat_f, ev_trade_buy, cal_all[:0])
        lp = np.full(jd.n, np.nan)
        lp[ev_trade_buy] = fj.stage_lp(r["P_ev"], r["y"][ev_trade_buy])
        out[key] = {"source": str(src.relative_to(ROOT)), "kind": f"單一種子元件（{'F' if feat_f else 'R'}）重算", **max_abs_diff(lp[trade], load_npz(src)[0]["lp"])}
    a = tab_all_rows("S4", jd, fc, per, fs, SEEDS, True, True, ev_trade_buy, cal_all[:0])["P_ev"]
    b = tab_all_rows("S4", jd, fc, per, fs, SEEDS, True, True, ev_trade_buy, cal_all[:0])["P_ev"]
    out["S4"] = {"source": "沒有對應快取（沒有 C1 的 R+F+E 的 S4 沒存過）", "kind": "同設定重算兩次", **max_abs_diff(a.ravel(), b.ravel())}
    return out


# ---------------------------------------------------------------------------------------------
# 個人層級指標（每折）：D5 下週有賣出、D1 首次買基金、D2 首次買債券；專用 GBM；規則式閘版本；等滲再校準版本
# ---------------------------------------------------------------------------------------------


def indicator_defs(jd: Any) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{指標: (母體遮罩, 結果)}（和 fj.run_main 的 defs 完全相同）。"""
    o = jd.out
    return {"D5": (np.ones(jd.n, bool), o.has_sell), "D1": (jd.touch_first[jd.cid, 1] > jd.week, o.buy_cat[:, 1]), "D2": (jd.touch_first[jd.cid, 2] > jd.week, o.buy_cat[:, 2])}


def derive_arm(pt: np.ndarray, arm: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """原始乘積（和 fj.derive_indicators 同一個公式）。"""
    return fj.derive_indicators(pt, arm["p_buy"], arm["p_sell"], arm["pfund"], arm["pbond"])


def derive_rule_gate(pt: np.ndarray, arm: dict[str, np.ndarray], P_rule: np.ndarray, pred_rows: np.ndarray, n: int) -> dict[str, np.ndarray]:
    """規則式閘（gate_stage 的 rule 層）的 D1、D2：P(基金) = P_gate(IN)·P(S3 為基金 | 候選內) + P_gate(OTHER_fund)；債券同理（和 fj.gate_derived_arms 同一個公式）。"""
    out = {}
    for key, cf, k in (("D1", "cf_fund", 2), ("D2", "cf_bond", 3)):
        a = np.full(n, np.nan)
        a[pred_rows] = pt[pred_rows] * arm["p_buy"][pred_rows] * (P_rule[:, 0] * arm[cf][pred_rows] + P_rule[:, k])
        out[key] = a
    return out


def fold_indicators(jd: Any, per: fj.Period, pt: np.ndarray, arms: dict[str, dict[str, np.ndarray]], gate_P: np.ndarray, gate_rows: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """每個指標在評估列（非 DH、母體內）的：結果、群、週、兩臂的導出機率、規則式閘版本、等滲再校準版本、專用 GBM 的機率與原始分數。專用模型每折各訓練一個。"""
    guard_period(per, jd)
    arrays: dict[str, np.ndarray] = {}
    info: dict[str, Any] = {"ded": {}}
    derived = {a: derive_arm(pt, arm) for a, arm in arms.items()}
    rule = {a: derive_rule_gate(pt, arm, gate_P, gate_rows, jd.n) for a, arm in arms.items()}
    for D, (pop, yv) in indicator_defs(jd).items():
        y = yv.astype(np.int8)
        m_ev, m_cal = pop & per.ev, pop & per.cal
        rows = np.flatnonzero(m_ev)
        arrays[f"{D}_rows"], arrays[f"{D}_y"], arrays[f"{D}_cluster"], arrays[f"{D}_week"] = rows, y[rows], jd.cluster[rows], jd.week[rows]
        for a in arms:
            d = derived[a][D]
            if not np.isfinite(d[rows]).all() or not np.isfinite(d[np.flatnonzero(m_cal)]).all():
                raise AssertionError(f"{D} 的導出機率在校準期或評估期的母體列有缺值")
            arrays[f"{D}_{a}"] = d[rows]
            if D in rule[a]:
                arrays[f"{D}_{a}_rule"] = rule[a][D][rows]
            rc = np.full(len(rows), np.nan)
            if y[m_cal].sum() > 0 and len(rows):
                rc = fl.calibrate_eval(d, y, jd.week, m_cal, m_ev, False)  # 次要：衍生機率用校準期等滲再校準（校準列的 d 來自未重訓的臂）
            arrays[f"{D}_{a}_rc"] = rc
        ded = fj.dedicated_gbm(jd, per, pop, y)
        if ded is None:
            arrays[f"{D}_ded_p"] = arrays[f"{D}_ded_raw"] = np.full(len(rows), np.nan)
            info["ded"][D] = None
        else:
            arrays[f"{D}_ded_p"], arrays[f"{D}_ded_raw"] = ded["p"][rows], ded["raw"][rows]
            info["ded"][D] = ded["info"]
    return arrays, info


# ---------------------------------------------------------------------------------------------
# 彙總指標（每折）：D3 每桶每週的主要買進人數、D4 每週買進總額；基線與選擇和 fj.aggregate_report 一致，改成存每週的絕對誤差，好讓八折併起來做 4 週區塊 bootstrap
# ---------------------------------------------------------------------------------------------


def agg_context(jd: Any, per: fj.Period, boa: np.ndarray) -> dict[str, Any]:
    """評估週、基線預測、基線的選擇（校準期的週；各折自己選）。照 fj.aggregate_report 的前半段。"""
    o = jd.out
    main = ~jd.is_dh
    ev_rows = np.flatnonzero(per.ev & main)
    weeks = np.unique(jd.week[ev_rows])
    cal_weeks = np.unique(jd.week[per.cal])
    W_ = int(jd.week.max()) + 2
    N_all = np.bincount(jd.week[main], minlength=W_).astype(float)
    NB = fj.TOP_ASSETS + 3
    hb = o.has_buy & main
    bk = boa[o.buy_prim[hb]]
    cnt_hist = np.bincount(jd.week[hb] * NB + bk, minlength=W_ * NB).reshape(W_, NB).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        rate_hist = np.where(N_all[:, None] > 0, cnt_hist / N_all[:, None], 0.0)
    trm = per.train & main
    ctr = np.bincount(boa[o.buy_prim[trm & o.has_buy]], minlength=NB).astype(float) / trm.sum()
    n_t, n_cal = N_all[weeks], N_all[cal_weeks]
    ev_buy = ev_rows[o.has_buy[ev_rows]]
    act3 = np.bincount(np.searchsorted(weeks, jd.week[ev_buy]) * NB + boa[o.buy_prim[ev_buy]], minlength=len(weeks) * NB).reshape(len(weeks), NB).astype(float)
    act3_cal = np.bincount(np.searchsorted(cal_weeks, jd.week[hb & per.cal]) * NB + bk[per.cal[hb]], minlength=len(cal_weeks) * NB).reshape(len(cal_weeks), NB).astype(float)
    base3, base3_cal = fj.baseline_forecasts(rate_hist, weeks, n_t, ctr), fj.baseline_forecasts(rate_hist, cal_weeks, n_cal, ctr)
    amt_hist_w = np.bincount(jd.week[main], weights=o.buy_amt[main], minlength=W_)
    amt_rate = np.where(N_all > 0, amt_hist_w / np.maximum(N_all, 1), 0.0)
    const4 = np.array(float(o.buy_amt[trm].sum() / trm.sum()))
    act4 = np.bincount(jd.week[ev_rows], weights=o.buy_amt[ev_rows], minlength=W_)[weeks]
    act4_cal = np.bincount(jd.week[per.cal & main], weights=o.buy_amt[per.cal & main], minlength=W_)[cal_weeks]
    base4, base4_cal = fj.baseline_forecasts(amt_rate, weeks, n_t, const4), fj.baseline_forecasts(amt_rate, cal_weeks, n_cal, const4)
    wape = lambda p, a: float(np.abs(p - a).sum() / a.sum())  # noqa: E731
    sel3 = {k: wape(v, act3_cal) for k, v in base3_cal.items()}
    sel4 = {k: wape(v, act4_cal) for k, v in base4_cal.items()}
    return {"weeks": weeks, "ev_rows": ev_rows, "W_": W_, "act3": act3, "act4": act4, "base3": base3, "base4": base4, "best3": min(sel3, key=sel3.get), "best4": min(sel4, key=sel4.get), "sel3": sel3, "sel4": sel4}


def agg_arm(ctx: dict[str, Any], jd: Any, pt: np.ndarray, arm: dict[str, np.ndarray], bucket_exp: np.ndarray, d3_weeks: np.ndarray) -> dict[str, np.ndarray]:
    """一個臂的每週：D3 的 Σ|預期 − 實際|（跨桶）與預測總人數；D4（平均臂與 v1 中位數臂）的 |預測 − 實際| 與預測總額。"""
    weeks, ev_rows, W_ = ctx["weeks"], ctx["ev_rows"], ctx["W_"]
    pred3 = bucket_exp[np.searchsorted(d3_weeks, weeks)]
    out = {"D3_ae": np.abs(pred3 - ctx["act3"]).sum(1), "D3_pred": pred3.sum(1)}
    w = pt[ev_rows] * arm["p_buy"][ev_rows]
    for tag, key in (("D4mean", "e_amt_mean"), ("D4med", "e_amt")):
        pred4 = np.bincount(jd.week[ev_rows], weights=w * arm[key][ev_rows], minlength=W_)[weeks]
        out[f"{tag}_ae"], out[f"{tag}_pred"] = np.abs(pred4 - ctx["act4"]), pred4
    return out


def fold_aggregates(jd: Any, per: fj.Period, pt: np.ndarray, arms: dict[str, dict[str, np.ndarray]], buckets: dict[str, np.ndarray], orig: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    ctx = agg_context(jd, per, orig["d3_boa"])
    arrays: dict[str, np.ndarray] = {"weeks": ctx["weeks"], "D3_act": ctx["act3"].sum(1), "D4_act": ctx["act4"]}
    for a, arm in arms.items():
        for k, v in agg_arm(ctx, jd, pt, arm, buckets[a], orig["d3_weeks"]).items():
            arrays[f"{a}_{k}"] = v
    for s in SERIES3:
        arrays[f"D3_ae_{s}"] = np.abs(ctx["base3"][s] - ctx["act3"]).sum(1)
        arrays[f"D4_ae_{s}"] = np.abs(ctx["base4"][s] - ctx["act4"])
    arrays["D3_ae_best_by_cal"], arrays["D4_ae_best_by_cal"] = arrays[f"D3_ae_{ctx['best3']}"], arrays[f"D4_ae_{ctx['best4']}"]
    return arrays, {"best3": ctx["best3"], "best4": ctx["best4"], "sel3": ctx["sel3"], "sel4": ctx["sel4"], "n_weeks": int(len(ctx["weeks"]))}


def wape_pt(arrays: dict[str, np.ndarray], arm: str, key: str, act_key: str) -> float:
    return float(arrays[f"{arm}_{key}_ae"].sum() / arrays[act_key].sum())


def aggregate_crosscheck(jd: Any, per: fj.Period, pt: np.ndarray, arm: dict[str, np.ndarray], bucket_exp: np.ndarray, orig: dict[str, np.ndarray], arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    """原模型臂：我的每週陣列算出的 WAPE 點估計，要和 fj.aggregate_report 在這一折的結果相等（D3、D4 平均臂、D4 中位數臂）。"""
    cond = {"d3": {"weeks": orig["d3_weeks"], "bucket_of_asset": orig["d3_boa"], "top_assets": orig["d3_top"], "n_buckets": fj.TOP_ASSETS + 3}, "bucket_expected": bucket_exp, "e_amt": arm["e_amt"], "e_amt_mean": arm["e_amt_mean"], "p_buy": arm["p_buy"]}
    rep = fj.aggregate_report(jd, per, cond, {"P": {"model": pt}}, 20)
    pairs = {"D3": (rep["D3_per_asset_demand"]["wape"]["derived"]["value"], wape_pt(arrays, "orig", "D3", "D3_act")), "D4_mean": (rep["D4_weekly_buy_amount"]["wape"]["derived"]["value"], wape_pt(arrays, "orig", "D4mean", "D4_act")),
             "D4_median": (rep["D4_median_v1"]["wape"]["derived"]["value"], wape_pt(arrays, "orig", "D4med", "D4_act"))}
    out = {k: {"fj": a, "mine": b, "diff": abs(a - b)} for k, (a, b) in pairs.items()}
    out["ok"] = bool(all(v["diff"] <= 1e-5 for v in out.values()))  # fj 的 J() 把數字四捨五入到 6 位，所以容差 1e-5
    return out


# ---------------------------------------------------------------------------------------------
# 判定（先寫定）。判定詞只用「成功／未達門檻／無法判定／較差」與階段 6 的三種非劣性標籤；區間含 0 不寫輸贏
# ---------------------------------------------------------------------------------------------


def gain_word(est: dict[str, float]) -> str:
    """「較好／較差／無法判定」：區間排除 0 才寫較好或較差（est 的方向：正 = 配方較好；用在 WAPE 或 log loss 的差）。"""
    lo, hi = est.get("lo"), est.get("hi")
    if lo is None or hi is None:
        return "無法判定"
    if lo > 0:
        return "較好"
    if hi < 0:
        return "較差"
    return "無法判定"


PRIMARY_MIN_REL = 0.005  # 主要判定（D5 log loss 相對改善）的幅度門檻：0.5%


def primary_verdict(rel: dict[str, float]) -> dict[str, Any]:
    """主要判定：D5 的 log loss（配方 vs 原模型）相對改善的 95% 下界 > 0 → 衍生指標跟著變好（成功）；上界 < 0 → 較差；其餘無法判定。
    修訂（指揮者，2026-11-21，完整資料執行之前）：加幅度門檻 PRIMARY_MIN_REL = 0.5%。下界 > 0 且點估計 ≥ 0.5% → 成功；下界 > 0 但點估計 < 0.5% → 未達門檻。
    理由：八折約 4 萬個賣出事件，區間會很窄，只看下界 > 0 會把很小的改善也寫成成功。"""
    lo, hi, pt = rel.get("lo"), rel.get("hi"), rel.get("value")
    if lo is None or hi is None:
        return {"word": "無法判定", "follows": False, "point": pt, "min_rel": PRIMARY_MIN_REL}
    word = ("成功" if pt is not None and pt >= PRIMARY_MIN_REL else "未達門檻") if lo > 0 else ("較差" if hi < 0 else "無法判定")
    return {"word": word, "follows": bool(lo > 0), "point": pt, "lo": lo, "hi": hi, "min_rel": PRIMARY_MIN_REL}


def agg_registered_word(rel_best: dict[str, float], gain_best: dict[str, float], beats_const: bool, threshold: float = fj.THRESH["agg_rel"]) -> dict[str, Any]:
    """階段 6 對 D3、D4 的成功規則（相對最佳基線改善 ≥ 10%、區間下界 > 0、贏過常數基線）→ 成功／未達門檻／無法判定／較差。"""
    meets = bool(rel_best["value"] >= threshold)
    lo_gt0 = bool(gain_best["lo"] > 0)
    success = bool(meets and lo_gt0 and beats_const)
    if success:
        word = "成功"
    elif lo_gt0:
        word = "未達門檻"
    elif gain_best["hi"] < 0:
        word = "較差"
    else:
        word = "無法判定"
    return {"word": word, "meets_10pct": meets, "ci_lower_gt0": lo_gt0, "beats_constant": bool(beats_const), "success": success}


def judged_thin(info: dict[str, Any] | None) -> bool:
    """專用模型的訓練事件 < 300 或群 < 100（或沒有專用模型）→ 偏薄，不夠格當判定的對手。"""
    if not info:
        return True
    return bool(info.get("train_events", 0) < THIN_EVENTS or info.get("train_clusters", 0) < THIN_CLUSTERS)


# ---------------------------------------------------------------------------------------------
# 八折併起來的統計（群 bootstrap 2,000 次；D3、D4 用 4 週區塊）
# ---------------------------------------------------------------------------------------------


def _clip(a: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(a, np.float64), fj.EPS_FLOOR, 1 - fj.EPS_FLOOR)


def concat_parts(parts: list[dict[str, np.ndarray]], key: str) -> np.ndarray:
    return np.concatenate([p[key] for p in parts]) if parts else np.zeros(0)


def vs_dedicated(D: str, parts: list[dict[str, Any]], reps: int, arm_cols: dict[str, tuple[str, str]]) -> dict[str, Any]:
    """parts 裡的折都有專用模型。arm_cols：{臂名: (機率欄, 分數欄)}。三種標籤照 fj.ni_label。"""
    y, cl, wk = (concat_parts(parts, f"{D}_{k}") for k in ("y", "cluster", "week"))
    boot = fm.Boot(cl, reps)
    m_ded = fl.bin_metrics(boot, y, _clip(concat_parts(parts, f"{D}_ded_p")), concat_parts(parts, f"{D}_ded_raw"), wk)
    out: dict[str, Any] = {"rows": int(len(y)), "events": int(y.sum()), "clusters": int(len(np.unique(cl))), "dedicated": fl.summarize_bin(m_ded), "mean_pred_over_obs_dedicated": round(float(concat_parts(parts, f"{D}_ded_p").mean() / max(y.mean(), 1e-12)), 3), "arms": {}}
    for arm, (pcol, scol) in arm_cols.items():
        p, s = concat_parts(parts, f"{D}_{pcol}"), concat_parts(parts, f"{D}_{scol}")
        ok = np.isfinite(p)
        if not ok.all():
            out["arms"][arm] = {"status": "沒有值（校準期沒有事件，等滲再校準做不了）"}
            continue
        m = fl.bin_metrics(boot, y, _clip(p), s, wk)
        cmp = fj.J(fl.compare_bin(m_ded, m))
        ni = fj.ni_label(cmp)
        out["arms"][arm] = {"summary": fl.summarize_bin(m), "minus_dedicated": cmp, "ni": ni, "label_if_judged": ni["label"], "mean_pred_over_obs": round(float(np.clip(p, 0, 1).mean() / max(y.mean(), 1e-12)), 3)}
    return out


def indicator_stats(D: str, parts: list[dict[str, Any]], infos: dict[str, dict[str, Any]], reps: int) -> dict[str, Any]:
    """一個指標：（1）配方 vs 原模型（配對，全部八折的列）；（2）各自對專用 GBM（專用模型有訓練起來的折；夠格（不薄）的折另算並下判定）。"""
    y, cl, wk = (concat_parts(parts, f"{D}_{k}") for k in ("y", "cluster", "week"))
    boot = fm.Boot(cl, reps)
    rule = D in ("D1", "D2")
    names = ["orig", "recipe"] + (["orig_rule", "recipe_rule"] if rule else [])
    M = {a: fl.bin_metrics(boot, y, _clip(concat_parts(parts, f"{D}_{a}")), concat_parts(parts, f"{D}_{a}"), wk) for a in names}
    out: dict[str, Any] = {"rows": int(len(y)), "events": int(y.sum()), "clusters": int(len(np.unique(cl))), "arms": {a: fl.summarize_bin(M[a]) for a in names},
                           "mean_pred_over_obs": {a: round(float(np.clip(concat_parts(parts, f"{D}_{a}"), 0, 1).mean() / max(y.mean(), 1e-12)), 3) for a in names}}
    cmp = fj.J(fl.compare_bin(M["orig"], M["recipe"]))
    out["recipe_minus_orig"] = cmp  # 正 = 配方較好
    if rule:
        out["recipe_minus_orig_rule_gate"] = fj.J(fl.compare_bin(M["orig_rule"], M["recipe_rule"]))
    # 專用模型：每折各一個；訓練事件偏薄的折不下判定
    ded_info = {q: infos[q]["ded"].get(D) for q in infos}
    have = [q for q in infos if ded_info[q] is not None]
    thin = {q: judged_thin(ded_info[q]) for q in infos}
    out["dedicated_training"] = {q: {**(ded_info[q] or {}), "thin_training": thin[q], "available": ded_info[q] is not None} for q in infos}
    qs = list(infos)
    sets = {"all_with_dedicated": [parts[i] for i, q in enumerate(qs) if q in have], "judged_folds": [parts[i] for i, q in enumerate(qs) if q in have and not thin[q]]}
    out["dedicated_folds"] = {"with_dedicated": [q for q in qs if q in have], "judged": [q for q in qs if q in have and not thin[q]], "missing": [q for q in qs if q not in have]}
    cols = {a: (a, a) for a in names}
    cols.update({f"{a}_recalibrated": (f"{a}_rc", a) for a in ("orig", "recipe")})
    out["judged"] = bool(len(sets["judged_folds"]) >= MIN_JUDGED_FOLDS)
    for tag, sub in sets.items():
        if len(sub) == 0 or sum(int(p[f"{D}_y"].sum()) for p in sub) == 0:
            out[f"vs_dedicated_{tag}"] = None
            continue
        if tag == "judged_folds" and out["dedicated_folds"]["judged"] == out["dedicated_folds"]["with_dedicated"]:
            out["vs_dedicated_judged_folds"] = {"same_as": "vs_dedicated_all_with_dedicated"}
            continue
        out[f"vs_dedicated_{tag}"] = vs_dedicated(D, sub, reps, cols)
    block = out.get("vs_dedicated_judged_folds") if out["judged"] else None
    if block and "same_as" in block:
        block = out["vs_dedicated_all_with_dedicated"]
    out["verdict_vs_dedicated"] = ({a: block["arms"][a]["ni"]["label"] for a in names if "ni" in block["arms"].get(a, {})} if block else "descriptive_not_judged")
    return out


def per_fold_primary(D: str, parts: list[dict[str, Any]], infos: dict[str, dict[str, Any]], reps: int) -> dict[str, Any]:
    """每折的配方 vs 原模型（log loss 相對改善、前 10% 捕捉率差），看有沒有單一折主導。"""
    out = {}
    for q, p in zip(infos, parts):
        y, cl, wk = p[f"{D}_y"], p[f"{D}_cluster"], p[f"{D}_week"]
        if len(y) == 0 or y.sum() == 0:
            out[q] = {"status": "沒有事件"}
            continue
        boot = fm.Boot(cl, reps)
        m0 = fl.bin_metrics(boot, y, _clip(p[f"{D}_orig"]), p[f"{D}_orig"], wk)
        m1 = fl.bin_metrics(boot, y, _clip(p[f"{D}_recipe"]), p[f"{D}_recipe"], wk)
        c = fj.J(fl.compare_bin(m0, m1))
        out[q] = {"events": int(y.sum()), "logloss_gain_rel": c["logloss_gain_rel"], "capture10_gain_pp": c["capture10_gain_pp"]}
    return out


def agg_pool(parts: list[dict[str, np.ndarray]], reps: int) -> dict[str, Any]:
    """D3、D4：八折的週併起來（連續的 104 週左右），4 週區塊 bootstrap；兩臂與基線的 WAPE、對基線的相對改善、配方 vs 原模型的配對差。基線的選擇在各折自己的校準期的週。"""
    weeks = concat_parts(parts, "weeks")
    order = np.argsort(weeks, kind="stable")
    if len(np.unique(weeks)) != len(weeks):
        raise AssertionError("八折的評估週不應重疊")
    cat = lambda k: concat_parts(parts, k)[order]  # noqa: E731
    bb = fl.BlockBoot(weeks[order], fj.D3_BLOCK, reps, seed=fj.SEED + 21)
    out: dict[str, Any] = {"weeks": int(len(weeks)), "block_weeks": fj.D3_BLOCK}
    for tag, act_key, ae_key, pred_key, base_prefix in (("D3", "D3_act", "D3_ae", "D3_pred", "D3_ae_"), ("D4_mean", "D4_act", "D4mean_ae", "D4mean_pred", "D4_ae_"), ("D4_median_v1", "D4_act", "D4med_ae", "D4med_pred", "D4_ae_")):
        act = cat(act_key)
        den = bb.sums(act)
        wp = lambda ae: bb.ratio(bb.sums(ae), den)  # noqa: E731
        est = {"orig": wp(cat(f"orig_{ae_key}")), "recipe": wp(cat(f"recipe_{ae_key}"))}
        for s in (*SERIES3, "best_by_cal"):
            est[s] = wp(cat(f"{base_prefix}{s}"))
        block: dict[str, Any] = {"wape": {k: fj.J(e) for k, e in est.items()}, "mean_pred_over_actual": {a: round(float(cat(f"{a}_{pred_key}").sum() / act.sum()), 4) for a in ("orig", "recipe")}}
        gain = est["orig"] - est["recipe"]  # 正 = 配方的 WAPE 較小
        block["recipe_minus_orig"] = {"gain_wape": fj.J(gain), "rel": fj.J(fl.rel_est(est["orig"], est["recipe"])), "word": gain_word(fj.J(gain))}
        vs: dict[str, Any] = {}
        for a in ("orig", "recipe"):
            vs[a] = {}
            for s in (*SERIES3, "best_by_cal"):
                g = est[s] - est[a]
                vs[a][s] = {"gain_wape": fj.J(g), "rel": fj.J(fl.rel_est(est[s], est[a]))}
            g_best, g_const = est["best_by_cal"] - est[a], est["constant_train_rate"] - est[a]
            vs[a]["registered_rule"] = agg_registered_word(fj.J(fl.rel_est(est["best_by_cal"], est[a])), fj.J(g_best), bool(g_const.ci()[0] > 0))
        block["vs_baselines"] = vs
        out[tag] = block
    return out


# ---------------------------------------------------------------------------------------------
# 一折的流程（每折每臂存快取）
# ---------------------------------------------------------------------------------------------


class Env:
    def __init__(self, jd: Any, p1: Any, fs: tr.FeatureStore, paths: Paths, reps: int):
        self.jd, self.p1, self.fs, self.paths, self.reps = jd, p1, fs, paths, reps


def _need(path: Path, force: bool) -> bool:
    return force or not path.exists()


def run_fold(env: Env, q: str, force: bool = False, check_agg: bool = False) -> dict[str, Any]:
    """一折：S1 → 原模型臂 → 配方臂 → 指標陣列與專用模型 → 彙總陣列 → 錨點。任何一步的快取在就沿用。回傳這一折的記錄（秒數、錨點）。"""
    jd, p1, fs, paths = env.jd, env.p1, env.fs, env.paths
    t0 = time.time()
    per = make_period(jd, q)
    n = jd.n
    rec: dict[str, Any] = {"quarter": q, "rows": {"train": int(per.train.sum()), "cal": int(per.cal.sum()), "ev": int(per.ev.sum()), "ev_trade": int((per.ev & (jd.y_trade == 1)).sum())}}
    # S1（兩臂共用）
    f_s1 = paths.fold(q, "s1.npz")
    if _need(f_s1, force):
        t1 = time.time()
        s1 = run_s1(jd, per)
        save_npz(f_s1, {"rows": s1["rows"], "p": s1["p"]}, {**s1["info"], "seconds": round(time.time() - t1, 1)})
        log(f"[{q}] S1：{time.time() - t1:.0f} 秒")
    a1, i1 = load_npz(f_s1)
    pt = expand(a1["rows"], a1["p"], n)
    rec["s1_seconds"] = i1.get("seconds")
    # 原模型臂
    f_or = paths.fold(q, "orig.npz")
    if _need(f_or, force):
        t1 = time.time()
        r = orig_arm(jd, p1, per, pt)
        save_npz(f_or, r["arrays"], r["info"])
        log(f"[{q}] 原模型臂：{time.time() - t1:.0f} 秒（S3 掃描 {r['info']['s3'].get('scan_seconds')} 秒）")
    orig, orig_info = load_npz(f_or)
    sel = {s: orig_info["selected"][s]["model"] for s in ("S2", "S4")}
    if any(v != "L3" for v in sel.values()):
        raise AssertionError(f"{q}：原模型臂在 S2 或 S4 選到的不是 L3（{sel}）；配方臂沿用 L3 的設計不成立，請回報")
    fc = tr.make_ctx(jd, per, q, {"S2": "L3", "S4": "L3", "S6": "L3"}, lambda p: guard_period(p, jd))
    if not np.array_equal(fc.rows, orig["trade_rows"]):
        raise AssertionError("有交易的評估列與原模型臂不一致")
    # 配方臂
    f_rc = paths.fold(q, "recipe.npz")
    if _need(f_rc, force):
        t1 = time.time()
        r = recipe_arm(jd, p1, fs, fc, per, paths, pt, orig)
        arm_chk = check_arm(arm_full(r["arrays"], n), r["arrays"]["rows"])
        save_npz(f_rc, r["arrays"], {**r["info"], "arm_check": arm_chk})
        log(f"[{q}] 配方臂：{time.time() - t1:.0f} 秒（S3 掃描 {r['info']['S3']['scan_seconds']} 秒，其中 predict {r['info']['S3']['predict_seconds']} 秒）")
    recipe, recipe_info = load_npz(f_rc)
    arms = {"orig": arm_full(orig, n), "recipe": arm_full(recipe, n)}
    rows_all = orig["rows"]
    chk = {a: check_arm(arms[a], rows_all) for a in arms}
    # 指標陣列、專用模型
    f_ind = paths.fold(q, "ind.npz")
    if _need(f_ind, force):
        t1 = time.time()
        arrays, info = fold_indicators(jd, per, pt, arms, orig["gate_rule_P"], rows_all)
        save_npz(f_ind, arrays, info)
        log(f"[{q}] 指標陣列與專用模型：{time.time() - t1:.0f} 秒")
    ind_info = load_npz(f_ind)[1]
    # 彙總陣列
    f_ag = paths.fold(q, "agg.npz")
    if _need(f_ag, force):
        arrays, info = fold_aggregates(jd, per, pt, arms, {"orig": orig["bucket_expected"], "recipe": recipe["bucket_expected"]}, orig)
        save_npz(f_ag, arrays, info)
    ag, ag_info = load_npz(f_ag)
    # 錨點
    f_an = paths.fold(q, "anchors.json")
    if _need(f_an, force) or check_agg:
        base_path = tr.base_path(paths.first, q)
        anchors: dict[str, Any] = {}
        lp = {f"{s}_{t}": orig[f"lp_{s}_{t}"] for s in fj.STAGES[1:] for t in ("L1", "model")}
        anchors["orig_vs_phase6_json"] = anchor_phase6(q, joint_rel_point(lp), None if paths.quick else read_phase6_rel())
        if paths.quick:
            anchors["orig_vs_phase6_json"].pop("task_value", None)
            anchors["orig_vs_phase6_json"].pop("diff_pp_vs_task", None)
            anchors["orig_vs_phase6_json"].pop("ok_vs_task", None)
            anchors["orig_vs_phase6_json"]["ok"] = True
            anchors["orig_vs_phase6_json"]["note"] = "10% 面板：沒有對應的階段 6 數字，不核對"
        if base_path.exists():
            base = load_npz(base_path)[0]
            if not np.array_equal(base["rows"], orig["trade_rows"]):
                anchors["orig_vs_base_cache"] = {"ok": False, "reason": "BASE 快取的評估列不同"}
            else:
                anchors["orig_vs_base_cache"] = {f"{s}_{t}": max_abs_diff(orig[f"lp_{s}_{t}"], base[f"lp_{s}_{t}"]) for s in fj.STAGES[1:] for t in ("L1", "model")}
                anchors["orig_vs_base_cache"]["ok"] = bool(all(v["ok"] for v in anchors["orig_vs_base_cache"].values()))
        else:
            anchors["orig_vs_base_cache"] = {"ok": None, "reason": "找不到 BASE 快取"}
        anchors["recipe"] = anchor_recipe(jd, p1, fs, fc, per, paths, recipe)
        anchors["aggregate_crosscheck"] = aggregate_crosscheck(jd, per, pt, arms["orig"], orig["bucket_expected"], orig, ag)
        f_an.parent.mkdir(parents=True, exist_ok=True)
        f_an.write_text(json.dumps(fj.J(anchors), ensure_ascii=False, indent=1), encoding="utf-8")
        summ = {k: v.get("ok") for k, v in anchors.items() if k != "recipe"}
        summ.update({f"recipe_{k}": v.get("ok") for k, v in anchors["recipe"].items()})
        log(f"[{q}] 錨點：{summ}")
    anchors = json.loads(f_an.read_text(encoding="utf-8"))
    rec.update({"orig": orig_info, "recipe": recipe_info, "arm_check": chk, "ded_info": ind_info.get("ded"), "agg": ag_info, "anchors": anchors, "seconds_this_call": round(time.time() - t0, 1)})
    return rec


def anchors_ok(rec: dict[str, Any]) -> list[str]:
    """哪些錨點沒過（回傳說明；空 = 全過）。ok = None（找不到快取）不算失敗，另外揭露。"""
    bad = []
    a = rec["anchors"]
    if not a["orig_vs_phase6_json"].get("ok", False):
        bad.append("原模型臂的條件聯合模型 vs 規則與 far_joint.json 不一致")
    if a["orig_vs_base_cache"].get("ok") is False:
        bad.append("原模型臂的逐列對數機率與 BASE 快取不一致")
    for s in ("S2", "S3", "S4", "S4_F", "S4_R"):
        if a["recipe"].get(s, {}).get("ok") is False:
            bad.append(f"配方臂的 {s} 與快取（或重算）不一致")
    if not a["aggregate_crosscheck"].get("ok", False):
        bad.append("D3／D4 的每週陣列與 fj.aggregate_report 不一致")
    return bad


# ---------------------------------------------------------------------------------------------
# 組裝結果（只讀快取；不載入面板）
# ---------------------------------------------------------------------------------------------


def honest_list() -> list[str]:
    return [
        "這八季（2020Q1–2021Q4）的時期是看過的：階段 6 的折結果、訓練做法研究的篩選與確認都用過；2021Q3、Q4 是階段 6 選 LOCKED 的驗證期。",
        "這些導出指標（D1–D5、D3、D4）在折上從來沒算過，也沒有拿來選任何東西；可信度寫「時期看過、指標未用於選擇」。",
        "配方（E + R + F + C1 + O3）是用這八折的條件聯合對數似然（有交易的列）選出來的：S2 的 R+F+E 與 S3 的 R+E 在這八折上本來就被選為較好，所以 D5（只用 S1、S2）與 D3 的比較帶有「選擇後的樂觀」；真正的樣本外只有 2022 年，本研究不碰。",
        "配方的 S4 不帶 C1，是為了導出邊際量；它不是第一輪採用的 S4（那個帶 C1）。沒有 C1 的 R+F+E 的 S4 在第一輪沒有存快取，錨點只能用重算兩次。",
        "冒煙（10% 面板、2020Q4 與 2021Q4 兩折）看過各指標的點估計，不是證據，沒有拿來改任何規則、判定或設計；規則與判定在冒煙之前就寫定。",
        "D1 的專用模型訓練事件在每一折都偏薄（階段 6 驗證期只有 190 個）；D2 在早期折可能也偏薄。偏薄的折不下判定（階段 6 修訂 A3 的延伸，見設計文件 4.9）。",
    ]


def load_fold_parts(paths: Paths, folds: tuple[str, ...]) -> tuple[list[dict[str, np.ndarray]], list[dict[str, np.ndarray]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    ind, agg, ind_info, ag_info = [], [], {}, {}
    for q in folds:
        a, i = load_npz(paths.fold(q, "ind.npz"))
        ind.append(a)
        ind_info[q] = i
        b, j = load_npz(paths.fold(q, "agg.npz"))
        agg.append(b)
        ag_info[q] = j
    return ind, agg, ind_info, ag_info


def assemble(paths: Paths, folds: tuple[str, ...], reps: int, recs: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    t0 = time.time()
    ind, agg, ind_info, ag_info = load_fold_parts(paths, folds)
    res: dict[str, Any] = {"config": {"folds": list(folds), "reps": reps, "seeds": list(SEEDS), "quick": paths.quick, "recipe": {"S2": "R+F+E", "S3": "R+E", "S4": "R+F+E（不帶 C1）"}, "orig": "fj.run_conditional(need_all=True)，常數閘",
                                      "anchor_rel_tol": ANCHOR_REL_TOL, "anchor_lp_tol": ANCHOR_LP_TOL, "thin": {"events": THIN_EVENTS, "clusters": THIN_CLUSTERS, "min_judged_folds": MIN_JUDGED_FOLDS}, "ni_margins": {"capture_pp": fj.THRESH["ni_capture_pp"], "logloss_rel": fj.THRESH["ni_logloss_rel"]}},
                           "audit": AUDIT_TEXT, "honest_list": honest_list()}
    ind_out = {}
    for D in IND:
        ind_out[D] = indicator_stats(D, ind, ind_info, reps)
        ind_out[D]["per_fold"] = per_fold_primary(D, ind, ind_info, reps)
        log(f"  {D} 完成：事件 {ind_out[D]['events']:,}")
    agg_out = agg_pool(agg, reps)
    res["pooled"] = {"indicators": ind_out, "aggregates": agg_out}
    d5 = ind_out["D5"]["recipe_minus_orig"]
    res["verdicts"] = {"derived_follows_D5": primary_verdict(d5["logloss_gain_rel"]),
                       "D1_D2_descriptive": {D: {"logloss_gain_rel": ind_out[D]["recipe_minus_orig"]["logloss_gain_rel"], "capture10_gain_pp": ind_out[D]["recipe_minus_orig"]["capture10_gain_pp"], "verdict": "descriptive_not_judged"} for D in ("D1", "D2")},
                       "D3_recipe_vs_orig": agg_out["D3"]["recipe_minus_orig"]["word"], "D4_recipe_vs_orig": agg_out["D4_mean"]["recipe_minus_orig"]["word"], "D4_median_v1_recipe_vs_orig": agg_out["D4_median_v1"]["recipe_minus_orig"]["word"],
                       "vs_dedicated": {D: ind_out[D]["verdict_vs_dedicated"] for D in IND}}
    if recs:
        res["folds"] = {q: {k: recs[q][k] for k in ("rows", "s1_seconds", "orig", "recipe", "ded_info", "agg", "anchors")} for q in folds if q in recs}
        res["anchors_failed"] = {q: anchors_ok(recs[q]) for q in folds if q in recs and anchors_ok(recs[q])}
    res["config"]["assemble_seconds"] = round(time.time() - t0)
    return res


# ---------------------------------------------------------------------------------------------
# 文件的表（由 JSON 產生；不載入面板）
# ---------------------------------------------------------------------------------------------

BEGIN_MARK, END_MARK = "<!-- BEGIN:results -->", "<!-- END:results -->"


def _f(x: Any, d: int = 2, pct: bool = False, sign: bool = True) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "—"
    v = x * 100 if pct else x
    return f"{v:+.{d}f}{'%' if pct else ''}" if sign else f"{v:.{d}f}{'%' if pct else ''}"


def fmt_est(e: dict[str, Any] | None, d: int = 2, pct: bool = False, sign: bool = True) -> str:
    """{"value", "lo", "hi"} → `v [lo, hi]`。"""
    if not e:
        return "—"
    return f"{_f(e.get('value'), d, pct, sign)} [{_f(e.get('lo'), d, pct, sign)}, {_f(e.get('hi'), d, pct, sign)}]"


def md_table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def best_vs_ded(ind: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    """判定用的對專用模型的區塊（夠格的折）；沒有夠格的折就用全部有專用模型的折（只描述）。"""
    if ind["judged"]:
        b = ind.get("vs_dedicated_judged_folds")
        return (ind["vs_dedicated_all_with_dedicated"] if b and "same_as" in b else b), "judged"
    return ind.get("vs_dedicated_all_with_dedicated"), "descriptive"


def build_tables(res: dict[str, Any]) -> str:
    """結果的所有表（繁體中文、短句）。"""
    pooled = res["pooled"]
    ind, agg = pooled["indicators"], pooled["aggregates"]
    out: list[str] = []
    cfg = res["config"]
    out.append(f"### R.0 範圍與錨點\n\n折：{', '.join(cfg['folds'])}；bootstrap {cfg['reps']:,} 次；{'10% 面板冒煙（不是證據）' if cfg.get('quick') else '完整資料'}。\n")
    if res.get("folds"):
        rows = []
        for q, f in res["folds"].items():
            a = f["anchors"]
            p6 = a["orig_vs_phase6_json"]
            rc = a["recipe"]
            rows.append([q, f"{f['rows']['ev']:,}／{f['rows']['ev_trade']:,}", _f(p6["rel"], 2, True, False), _f(p6.get("far_joint_json"), 2, True, False), _f(p6.get("diff_pp_vs_json"), 3), str(a["orig_vs_base_cache"].get("ok")),
                         f"{rc['S2'].get('kind', '—')}：{rc['S2'].get('max_abs_diff', '—') if rc['S2'].get('ok') is not None else '無快取'}", f"{rc['S3'].get('kind', '—')}：{rc['S3'].get('max_abs_diff', '—') if rc['S3'].get('ok') is not None else '無快取'}",
                         f"{rc['S4'].get('max_abs_diff', '—')}", str(a["aggregate_crosscheck"].get("ok"))])
        out.append(md_table(["折", "評估列／有交易", "原模型 模型 vs 規則", "階段 6 JSON", "差（個百分點）", "原模型 vs BASE 快取", "配方 S2 最大差", "配方 S3 最大差", "S4 重算兩次最大差", "D3／D4 對 fj.aggregate_report"], rows))
        out.append("\n")
        if res.get("anchors_failed"):
            out.append(f"**錨點未過：{res['anchors_failed']}**\n")
    # 主要
    out.append("### R.1 主要：配方導出 vs 原模型導出（配對；正 = 配方較好）\n")
    rows = []
    for D, name in (("D5", "D5 下週有賣出"), ("D1", "D1 首次買基金"), ("D2", "D2 首次買債券")):
        d = ind[D]
        c = d["recipe_minus_orig"]
        v = res["verdicts"]["derived_follows_D5"]["word"] if D == "D5" else "只描述（不判定）"
        rows.append([name, f"{d['events']:,}", f"{d['arms']['orig']['logloss']['value']:.5f}", f"{d['arms']['recipe']['logloss']['value']:.5f}", fmt_est(c["logloss_gain_rel"], 2, True), fmt_est(c["capture10_gain_pp"], 2), v])
    out.append(md_table(["指標", "事件數", "原模型 log loss", "配方 log loss", "log loss 相對改善 [95%]", "前 10% 捕捉率差（個百分點）[95%]", "判定"], rows))
    out.append("\n")
    out.append("規則式閘（D1、D2；兩臂共用同一個規則式閘）：\n")
    rows = []
    for D in ("D1", "D2"):
        d = ind[D]
        c = d["recipe_minus_orig_rule_gate"]
        rows.append([D, f"{d['arms']['orig_rule']['logloss']['value']:.5f}", f"{d['arms']['recipe_rule']['logloss']['value']:.5f}", fmt_est(c["logloss_gain_rel"], 2, True), fmt_est(c["capture10_gain_pp"], 2), f"{d['mean_pred_over_obs']['orig']}／{d['mean_pred_over_obs']['recipe']}／{d['mean_pred_over_obs']['orig_rule']}／{d['mean_pred_over_obs']['recipe_rule']}"])
    out.append(md_table(["指標", "原模型（規則閘）log loss", "配方（規則閘）log loss", "相對改善 [95%]", "捕捉率差 [95%]", "平均預測 ÷ 實際（原／配方／原規則閘／配方規則閘）"], rows))
    out.append("\n每折 D5（配方 vs 原模型）：\n")
    rows = [[q, f"{v.get('events', '—')}", fmt_est(v.get("logloss_gain_rel"), 2, True), fmt_est(v.get("capture10_gain_pp"), 2)] for q, v in ind["D5"]["per_fold"].items()]
    out.append(md_table(["折", "事件數", "log loss 相對改善 [95%]", "捕捉率差（個百分點）[95%]"], rows))
    # 對專用
    out.append("\n### R.2 各自對專用的一週 GBM（非劣性界線：捕捉率 −2 個百分點、log loss −2%）\n")
    rows = []
    for D in IND:
        d = ind[D]
        blk, mode = best_vs_ded(d)
        if not blk:
            rows.append([D, "—", "沒有專用模型", "", "", "", ""])
            continue
        folds_used = d["dedicated_folds"]["judged"] if mode == "judged" else d["dedicated_folds"]["with_dedicated"]
        for arm, lab in (("orig", "原模型"), ("recipe", "配方")) + ((("orig_rule", "原模型（規則閘）"), ("recipe_rule", "配方（規則閘）")) if D in ("D1", "D2") else ()):
            a = blk["arms"][arm]
            lbl = a["ni"]["label"] if mode == "judged" else f"descriptive_not_judged（若判定：{a['label_if_judged']}）"
            rows.append([D, f"{len(folds_used)} 折（{blk['events']:,} 事件）", lab, fmt_est(a["minus_dedicated"]["capture10_gain_pp"], 2), fmt_est(a["minus_dedicated"]["logloss_gain_rel"], 2, True), str(a["mean_pred_over_obs"]), lbl])
    out.append(md_table(["指標", "用到的折", "臂", "捕捉率差（衍生 − 專用，個百分點）", "log loss 相對差", "平均預測 ÷ 實際", "標籤"], rows))
    out.append("\n專用模型的訓練事件（偏薄 = 事件 < 300 或群 < 100）：\n")
    rows = []
    for D in IND:
        t = ind[D]["dedicated_training"]
        rows.append([D] + [(f"{v.get('train_events', '—')}{'＊' if v.get('thin_training') else ''}" if v.get("available") else "無") for v in t.values()])
    out.append(md_table(["指標"] + list(ind["D5"]["dedicated_training"].keys()), rows))
    out.append("\n＊ = 偏薄（不下判定）。\n")
    # 彙總
    out.append("### R.3 D3、D4（週區塊 bootstrap，4 週區塊）\n")
    rows = []
    for tag, name in (("D3", "D3 每檔每週需求（資產週）"), ("D4_mean", "D4 每週買進總額（判定的平均臂）"), ("D4_median_v1", "D4 v1 中位數臂（只報告）")):
        a = agg[tag]
        w = a["wape"]
        rows.append([name, fmt_est(w["orig"], 3, sign=False), fmt_est(w["recipe"], 3, sign=False), fmt_est(w["best_by_cal"], 3, sign=False), fmt_est(a["recipe_minus_orig"]["gain_wape"], 3), fmt_est(a["recipe_minus_orig"]["rel"], 1, True), a["recipe_minus_orig"]["word"]])
    out.append(md_table(["指標", "原模型 WAPE", "配方 WAPE", "最佳基線（各折校準期選）WAPE", "配方 − 原模型 WAPE 差（正 = 配方較好）", "相對改善", "判定"], rows))
    out.append(f"\n週數 {agg['weeks']}（八折的週併起來）。\n")
    rows = []
    for tag in ("D3", "D4_mean", "D4_median_v1"):
        for arm, lab in (("orig", "原模型"), ("recipe", "配方")):
            v = agg[tag]["vs_baselines"][arm]
            rows.append([tag, lab] + [fmt_est(v[s]["rel"], 1, True) for s in (*SERIES3, "best_by_cal")] + [v["registered_rule"]["word"], str(agg[tag]["mean_pred_over_actual"][arm])])
    out.append(md_table(["指標", "臂", "對上週", "對近 4 週平均", "對訓練期常數", "對最佳基線", "階段 6 規則的判定詞", "平均預測 ÷ 實際"], rows))
    # 判定
    v = res["verdicts"]
    out.append("\n### R.4 判定（登錄的規則）\n")
    out.append(md_table(["問題", "判定"], [["衍生指標有沒有跟著變好（D5 log loss 相對改善的 95% 下界 > 0）", f"{v['derived_follows_D5']['word']}（點估計 {_f(v['derived_follows_D5'].get('point'), 3, True)}）"],
                                         ["D3 配方 vs 原模型（WAPE 配對差）", v["D3_recipe_vs_orig"]], ["D4 配方 vs 原模型（平均臂）", v["D4_recipe_vs_orig"]], ["D4 v1 中位數臂（只報告）", v["D4_median_v1_recipe_vs_orig"]]]))
    # 耗時
    if res.get("folds"):
        out.append("\n### R.5 耗時（秒）\n")
        rows = []
        for q, f in res["folds"].items():
            rows.append([q, f"{f.get('s1_seconds', '—')}", f"{f['orig'].get('seconds', '—')}", f"{f['orig']['s3'].get('scan_seconds', '—')}", f"{f['recipe'].get('seconds', '—')}", f"{f['recipe']['S3'].get('scan_seconds', '—')}", f"{f['recipe']['S3'].get('predict_seconds', '—')}", f"{f['recipe']['S3'].get('scan_rows', '—')}"])
        out.append(md_table(["折", "S1", "原模型臂", "（其中 S3 掃描）", "配方臂", "（其中 S3 掃描）", "（其中 predict）", "掃描列數"], rows))
    return "\n".join(out)


def update_doc(tables_md: str, doc: Path = DOC_PATH) -> bool:
    """把表放進文件的 BEGIN／END 標記之間；沒有標記就不動文件（回傳 False）。"""
    if not doc.exists():
        return False
    s = doc.read_text(encoding="utf-8")
    if BEGIN_MARK not in s or END_MARK not in s:
        return False
    a, b = s.index(BEGIN_MARK) + len(BEGIN_MARK), s.index(END_MARK)
    doc.write_text(s[:a] + "\n\n" + tables_md + "\n\n" + s[b:], encoding="utf-8")
    return True


# ---------------------------------------------------------------------------------------------
# 圖：每個指標一列；原模型、配方、專用模型（或最佳基線）的點與 95% 區間（純 SVG，寬 ≤ 950 px）
# ---------------------------------------------------------------------------------------------

SVG_W, SVG_MAX_W = 905, 950


def svg_rows(res: dict[str, Any]) -> list[dict[str, Any]]:
    """[{label, metric, items: [(名稱, {value, lo, hi}, 顏色)]}]：D5、D1、D2 用 log loss（專用模型或沒有就只有兩臂）；D3、D4 用 WAPE（最佳基線）。"""
    pooled = res["pooled"]
    rows: list[dict[str, Any]] = []
    for D, lab in (("D5", "D5 下週有賣出"), ("D1", "D1 首次買基金（只描述）"), ("D2", "D2 首次買債券（只描述）")):
        d = pooled["indicators"][D]
        blk, _mode = best_vs_ded(d)
        if blk:
            items = [("原模型", blk["arms"]["orig"]["summary"]["logloss"], FIG_ORIG), ("配方", blk["arms"]["recipe"]["summary"]["logloss"], FIG_RECIPE), ("專用模型", blk["dedicated"]["logloss"], FIG_REF)]
        else:
            items = [("原模型", d["arms"]["orig"]["logloss"], FIG_ORIG), ("配方", d["arms"]["recipe"]["logloss"], FIG_RECIPE)]
        rows.append({"label": lab, "metric": "log loss（越小越好）", "digits": 5, "items": items})
    for tag, lab in (("D3", "D3 每檔每週需求"), ("D4_mean", "D4 每週買進總額（平均臂）")):
        w = pooled["aggregates"][tag]["wape"]
        rows.append({"label": lab, "metric": "WAPE（越小越好）", "digits": 3, "items": [("原模型", w["orig"], FIG_ORIG), ("配方", w["recipe"], FIG_RECIPE), ("最佳基線", w["best_by_cal"], FIG_REF)]})
    return rows


def indicators_svg(res: dict[str, Any]) -> str:
    """每個指標一列（各自的刻度）；點 = 估計、線 = 95% 區間。文字都在畫布內（測試）。"""
    rows = svg_rows(res)
    esc = ft.svg_escape
    px0, pw, ch, y0 = 230, 360, 74, 120
    H = y0 + ch * len(rows) + 72
    W = SVG_W
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="導出指標：原模型、配方、專用模型或最佳基線" font-family="system-ui, -apple-system, \'Noto Sans TC\', \'Microsoft JhengHei\', sans-serif" font-size="13">',
         f'<rect width="{W}" height="{H}" fill="{ft.SURFACE}"/>',
         f'<text x="16" y="26" font-size="17" font-weight="600" fill="{ft.INK}">聯合模型變好之後，導出的銀行指標有沒有跟著變好？</text>',
         f'<text x="16" y="48" fill="{ft.INK2}" font-size="12">2020Q1–2021Q4 八個滾動折併起來；點 = 估計，線 = 95% 區間；每一列有自己的刻度（越左越好）。</text>',
         f'<text x="16" y="66" fill="{ft.INK2}" font-size="12">個人層級指標用 log loss（群 bootstrap），彙總指標用 WAPE（4 週區塊 bootstrap）。</text>']
    lx = 16
    for name, col in (("原模型（階段 6）", FIG_ORIG), ("配方（第一輪訓練做法）", FIG_RECIPE), ("專用模型或最佳基線", FIG_REF)):
        o.append(f'<circle cx="{lx + 6}" cy="86" r="5" fill="{col}"/><text x="{lx + 17}" y="90" fill="{ft.INK2}" font-size="12">{esc(name)}</text>')
        lx += 17 + 13 * len(name) + 22
    for i, r in enumerate(rows):
        top = y0 + ch * i
        vals = [e for _n, e, _c in r["items"] if e and e.get("lo") is not None and e.get("hi") is not None]
        lo, hi = min(e["lo"] for e in vals), max(e["hi"] for e in vals)
        pad = (hi - lo) * 0.08 or abs(hi) * 0.05 or 1e-6
        a, b = lo - pad, hi + pad
        xp = lambda v: px0 + (min(max(v, a), b) - a) / (b - a) * pw  # noqa: E731
        o.append(f'<line x1="16" y1="{top - 8}" x2="{W - 16}" y2="{top - 8}" stroke="{ft.GRID}" stroke-width="0.5"/>')
        o.append(f'<text x="{px0 - 14}" y="{top + 22}" text-anchor="end" fill="{ft.INK}">{esc(r["label"])}</text>')
        o.append(f'<text x="{px0 - 14}" y="{top + 40}" text-anchor="end" fill="{ft.INK2}" font-size="11">{esc(r["metric"])}</text>')
        o.append(f'<text x="{px0}" y="{top + ch - 14}" fill="{ft.INK2}" font-size="10">{a:.{r["digits"]}f}</text><text x="{px0 + pw}" y="{top + ch - 14}" text-anchor="end" fill="{ft.INK2}" font-size="10">{b:.{r["digits"]}f}</text>')
        for k, (name, e, col) in enumerate(r["items"]):
            y = top + 12 + 18 * k
            if not e or e.get("value") is None:
                continue
            d = r["digits"]
            tip = f'{name}：{e["value"]:.{d}f} [{e["lo"]:.{d}f}, {e["hi"]:.{d}f}]'
            o.append(f'<g><title>{esc(tip)}</title><line x1="{xp(e["lo"]):.1f}" y1="{y}" x2="{xp(e["hi"]):.1f}" y2="{y}" stroke="{col}" stroke-width="2"/><circle cx="{xp(e["value"]):.1f}" cy="{y}" r="4.5" fill="{col}" stroke="{ft.SURFACE}" stroke-width="1.5"/></g>')
            o.append(f'<text x="{px0 + pw + 14}" y="{y + 4}" fill="{col}" font-size="12">{esc(tip)}</text>')
    o.append(f'<text x="16" y="{H - 32}" fill="{ft.INK2}" font-size="11">每個區間是該臂自己的 95% 區間；兩臂的配對差（區間窄很多）見 docs/far-derived.md 第 10 節的表。</text>')
    o.append(f'<text x="16" y="{H - 14}" fill="{ft.INK2}" font-size="11">D1、D2 的專用模型訓練事件偏薄，只描述；八折的時期是看過的，指標未用於選擇。</text>')
    o.append("</svg>")
    return "\n".join(o)


def shell_svg() -> str:
    """還沒有結果時的空殼圖（`--part tables` 在完整資料跑完後會覆寫）。"""
    esc = ft.svg_escape
    lines = ("聯合模型變好之後，導出的銀行指標有沒有跟著變好？", "（結果留殼：完整八折尚未執行。跑完 --part run --registered 之後，", "用 --part tables 由 docs/experiments/far_derived2.json 產生這張圖。）")
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {SVG_W} 110" width="{SVG_W}" height="110" role="img" aria-label="空殼圖：尚未執行" font-family="system-ui, -apple-system, \'Noto Sans TC\', \'Microsoft JhengHei\', sans-serif" font-size="13">',
         f'<rect width="{SVG_W}" height="110" fill="{ft.SURFACE}"/>', f'<text x="16" y="28" font-size="17" font-weight="600" fill="{ft.INK}">{esc(lines[0])}</text>']
    o += [f'<text x="16" y="{54 + 20 * i}" fill="{ft.INK2}" font-size="12">{esc(t)}</text>' for i, t in enumerate(lines[1:])]
    o.append("</svg>")
    return chr(10).join(o)


def svg_text_extents(svg: str, char_px: float = 13.0) -> list[tuple[str, float, float]]:
    """（測試用）每個 <text> 的 x 起點與粗估寬度（全形字 ≈ 字級，半形 ≈ 0.55 字級）；回傳（文字, 左緣, 右緣）。text-anchor = end 時右緣 = x。"""
    import re
    import xml.etree.ElementTree as ET

    root = ET.fromstring(svg)
    out = []
    for el in root.iter("{http://www.w3.org/2000/svg}text"):
        txt = "".join(el.itertext())
        fs = float(el.get("font-size", "13"))
        w = sum(fs if ord(c) > 0x2E7F else fs * 0.58 for c in txt)
        x = float(el.get("x", "0"))
        end = el.get("text-anchor") == "end"
        mid = el.get("text-anchor") == "middle"
        left = x - w if end else (x - w / 2 if mid else x)
        out.append((re.sub(r"\s+", " ", txt), left, left + w))
    return out


def part_tables(quick: bool) -> None:
    src = (OUT_DIR / "quick" / "far_derived2_quick.json") if quick else OUT_JSON
    if not src.exists():
        raise SystemExit(f"找不到 {src}；先跑 --part {'smoke --quick' if quick else 'run --registered'}")
    res = json.loads(src.read_text(encoding="utf-8"))
    md = build_tables(res)
    fig_dir = (OUT_DIR / "quick") if quick else FIG_DIR
    fig_dir.mkdir(parents=True, exist_ok=True)
    svg = indicators_svg(res)
    (fig_dir / "indicators.svg").write_text(svg, encoding="utf-8")
    (fig_dir / "tables.md").write_text(md, encoding="utf-8")
    placed = False if quick else update_doc(md)
    log(f"表：{fig_dir / 'tables.md'}；圖：{fig_dir / 'indicators.svg'}；文件 {'已更新' if placed else '未更新（冒煙，或文件沒有標記）'}")
    print(md)


# ---------------------------------------------------------------------------------------------
# 冒煙與主程式
# ---------------------------------------------------------------------------------------------


def smoke_guard_checks(jd: Any) -> dict[str, bool]:
    """防護本身會丟錯（假的壞遮罩）：DH、測試期、2021-12-31 之後。"""
    out = {}
    per = ft.period_fold_tune(jd, QUICK_FOLDS[0])
    for nm, bad in (("dh", jd.is_dh), ("test_period", jd.split1 == 2), ("after_2021", jd.t_end > LAST_ALLOWED)):
        m = bad & (jd.t_end > pd.Timestamp("2000-01-01"))
        if not m.any():
            out[nm] = None
            continue
        try:
            assert_clean_mask(m, jd, nm)
            out[nm] = False
        except AssertionError:
            out[nm] = True
    try:
        guard_period(fj.Period("bad", per.train, per.cal, per.ev | jd.is_dh, False, LAST_ALLOWED), jd)
        out["period_with_dh_ev"] = False
    except AssertionError:
        out["period_with_dh_ev"] = True
    guard_period(per, jd)
    return out


def derived_crosscheck(env: Env, q: str, reps: int = 30) -> dict[str, Any]:
    """原模型臂、D5：我的每折陣列算出的導出 log loss 與專用 GBM 的 log loss，要和 fj.derived_vs_dedicated 的結果相同。"""
    jd, paths = env.jd, env.paths
    per = make_period(jd, q)
    a1 = load_npz(paths.fold(q, "s1.npz"))[0]
    pt = expand(a1["rows"], a1["p"], jd.n)
    orig = load_npz(paths.fold(q, "orig.npz"))[0]
    arm = arm_full(orig, jd.n)
    pop, yv = indicator_defs(jd)["D5"]
    rep = fj.derived_vs_dedicated(jd, per, "D5", pop, yv.astype(np.int8), derive_arm(pt, arm)["D5"], reps)
    ind = load_npz(paths.fold(q, "ind.npz"))[0]
    y = ind["D5_y"]
    boot = fm.Boot(ind["D5_cluster"], reps)
    m = fl.bin_metrics(boot, y, _clip(ind["D5_orig"]), ind["D5_orig"], ind["D5_week"])
    md = fl.bin_metrics(boot, y, _clip(ind["D5_ded_p"]), ind["D5_ded_raw"], ind["D5_week"])
    got = {"derived_logloss": (rep["main"]["derived_raw"]["logloss"]["value"], float(m["logloss"].point)), "dedicated_logloss": (rep["main"]["dedicated"]["logloss"]["value"], float(md["logloss"].point))}
    out = {k: {"fj": a, "mine": b, "diff": abs(a - b)} for k, (a, b) in got.items()}
    out["ok"] = bool(all(v["diff"] <= 1e-9 for v in out.values()))
    return out


def part_smoke(env: Env, folds: tuple[str, ...], force: bool = False) -> dict[str, Any]:
    """10% 面板、少數折：每個步驟都走一遍（兩個臂、專用模型、彙總、錨點、組裝、表與圖）。輸出在 outputs/far_derived2/quick/，不是證據。"""
    t0 = time.time()
    out: dict[str, Any] = {"folds": list(folds), "guards": smoke_guard_checks(env.jd)}
    recs = {}
    for q in folds:
        recs[q] = run_fold(env, q, force=force, check_agg=True)
    out["anchors_failed"] = {q: anchors_ok(r) for q, r in recs.items() if anchors_ok(r)}
    out["derived_crosscheck"] = {q: derived_crosscheck(env, q) for q in folds[:1]}
    q0 = folds[0]  # 走一遍 2020 年四折會用的「單一種子」錨點路徑（沒有集成快取時的退路）
    per0 = make_period(env.jd, q0)
    fc0 = tr.make_ctx(env.jd, per0, q0, {"S2": "L3", "S4": "L3", "S6": "L3"}, lambda p: guard_period(p, env.jd))
    out["fallback_anchor_single_seed"] = {q0: {k: v for k, v in anchor_recipe(env.jd, env.p1, env.fs, fc0, per0, env.paths, load_npz(env.paths.fold(q0, "recipe.npz"))[0], prefer_ensemble=False).items() if k in ("S2", "S3")}}
    res = assemble(env.paths, folds, env.reps, recs)
    res["config"]["runtime_seconds"] = round(time.time() - t0)
    res["config"]["peak_memory_gb"] = fj.peak_memory_gb()
    path = env.paths.root / "far_derived2_quick.json"
    fj.write(path, res)
    md = build_tables(json.loads(path.read_text(encoding="utf-8")))
    svg = indicators_svg(json.loads(path.read_text(encoding="utf-8")))
    (env.paths.root / "indicators.svg").write_text(svg, encoding="utf-8")
    (env.paths.root / "tables.md").write_text(md, encoding="utf-8")
    out["timing"] = {q: {"orig_seconds": r["orig"].get("seconds"), "recipe_seconds": r["recipe"].get("seconds"), "s3_scan_orig": r["orig"]["s3"].get("scan_seconds"), "s3_scan_recipe": r["recipe"]["S3"].get("scan_seconds"),
                         "s3_predict_recipe": r["recipe"]["S3"].get("predict_seconds"), "s3_scan_rows_recipe": r["recipe"]["S3"].get("scan_rows")} for q, r in recs.items()}
    out["peak_memory_gb"] = fj.peak_memory_gb()
    out["seconds"] = round(time.time() - t0)
    out["verdicts"] = res["verdicts"]
    fj.write(env.paths.root / "smoke.json", out)
    log(f"冒煙完成：{out['seconds']} 秒；錨點未過 {out['anchors_failed'] or '無'}；防護 {out['guards']}；交叉核對 {out['derived_crosscheck']}")
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="FAR-Trans 階段 6 延伸：滾動折上重算導出的銀行指標（docs/far-derived.md）")
    ap.add_argument("--part", required=True, choices=("smoke", "run", "assemble", "tables"))
    ap.add_argument("--quick", action="store_true", help="10%% 面板、bootstrap 200 次；輸出在 outputs/far_derived2/quick/，不是證據")
    ap.add_argument("--folds", default=None, help="逗號分隔的測試季（必須在 2020Q1–2021Q4）")
    ap.add_argument("--registered", action="store_true", help="完整資料：登錄文件已經 commit，才能跑")
    ap.add_argument("--force", action="store_true", help="忽略快取，全部重算")
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--no-anchor-stop", action="store_true", help="錨點沒過時不停（只記錄；預設會停）")
    return ap


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows 管線預設不是 UTF-8
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.part == "smoke" and not args.quick:
        ap.error("--part smoke 只能搭配 --quick")
    if args.part == "run" and not args.quick and not args.registered:
        ap.error("--part run 在完整資料上需要 --registered（登錄文件 commit 之後）")
    folds = tuple(f for f in args.folds.split(",") if f) if args.folds else (QUICK_FOLDS if args.quick else FOLDS)
    for q in folds:
        if q not in FOLDS:
            raise AssertionError(f"{ft.STEP2_FORBIDDEN_MSG}：{q} 不在 {FOLDS[0]}–{FOLDS[-1]}（不碰 2022 年）")
    reps = args.reps or (QUICK_REPS if args.quick else REPS)
    paths = Paths(args.quick)
    t_start = time.time()
    if args.part == "tables":
        part_tables(args.quick)
        return 0
    if args.part == "assemble":
        res = assemble(paths, folds, reps)
        path = paths.root / ("far_derived2_quick.json" if args.quick else "far_derived2_assembled.json")
        fj.write(path, res)
        log(f"組裝完成：{path}")
        return 0
    jd, p1 = ft.load_data(args.quick)
    log(f"資料就緒（{time.time() - t_start:.0f} 秒）")
    env = Env(jd, p1, tr.FeatureStore(jd, p1), paths, reps)
    if args.part == "smoke":
        part_smoke(env, folds, force=args.force)
        return 0
    recs: dict[str, dict[str, Any]] = {}
    for q in folds:
        recs[q] = run_fold(env, q, force=args.force)
        bad = anchors_ok(recs[q])
        log(f"[{q}] 完成（本次 {recs[q]['seconds_this_call']} 秒）；錨點{'全過' if not bad else '未過：' + '；'.join(bad)}")
        if bad and not args.no_anchor_stop:
            raise SystemExit(f"錨點未過，停下來回報：{q}：{bad}")
    if set(folds) != set(QUICK_FOLDS if args.quick else FOLDS):
        log("不是全部的折：不組裝最終結果（快取已存，跑完剩下的折再組裝）")
        return 0
    res = assemble(paths, folds, reps, recs)
    res["config"]["runtime_seconds_this_call"] = round(time.time() - t_start)
    res["config"]["peak_memory_gb"] = fj.peak_memory_gb()
    tmp = OUT_DIR / "far_derived2.tmp.json"
    fj.write(tmp, res)
    if args.quick:
        shutil.move(str(tmp), str(paths.root / "far_derived2_quick.json"))
    else:
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(tmp), str(OUT_JSON))
        log(f"結果：{OUT_JSON}")
    log(f"全部完成（{time.time() - t_start:.0f} 秒）")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""FAR-Trans 階段 5A：把「從交易紀錄能訓練出什麼客戶資訊」放到同一把尺上（階梯式比較）。
設計與事先登錄的規則：docs/far-trans-ladder.md。面板由 far_panel.py 產生，階段 1 到 4 的程式只 import、不修改。

    uv run --with scikit-learn --with lightgbm --with pyarrow python scripts/experiments/far_ladder.py [--quick] [--stage val|test --confirm-final]

每個目標都用同一個階梯：L0 亂猜／全體比例 → L1 不用機器學習的最佳簡單規則（在驗證期選）→ L2 邏輯迴歸（或線性）→ L3 GBM。
標題數字 = 最佳模型 − 最佳簡單規則（群 bootstrap 95% 區間；窗口重疊的目標另附週區塊 bootstrap），並加上營運指標（前 10% 捕捉率）。

--stage val（預設）：只評估驗證期，永遠不碰 2022 的標籤；--stage test 需要 --confirm-final，且不能搭配 --quick。
只用 CPU；LightGBM 與 BLAS 執行緒上限 5（機器上還有別的工作）。不呼叫 LLM、不連網。
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # 必須在 import numpy 之前
    os.environ.setdefault(_v, "5")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import far_events as fe  # noqa: E402
import far_horizon as fh  # noqa: E402
import far_models as fm  # noqa: E402
import far_panel as fp  # noqa: E402

ROOT = fp.ROOT
OUT_JSON = ROOT / "docs" / "experiments" / "far_ladder.json"
VAL_DIR = ROOT / "outputs" / "far_ladder"
SEED = fm.SEED
EPS = fm.EPS
THREADS = 5
fm.GBM_PARAMS["num_threads"] = THREADS  # far_models 預設用全部 CPU；這裡共用機器，上限 5
fe.GBM_SMALL["num_threads"] = THREADS

TOPQ = (0.05, 0.10, 0.20)  # 營運指標：每週依分數排序後取前 5%、10%、20%
HEAD_Q = 0.10
HORIZONS = (4, 13, 26)
TAUS = (0.1, 0.5, 0.9)

# ---- 實務門檻（在看任何測試期結果之前寫定；理由見 docs/far-trans-ladder.md 第 6 節）----
THRESH_BIN = {"rel_logloss": 0.01, "capture_pp": 2.0}  # 二元目標：log loss 相對最佳簡單規則改善 ≥ 1%，前 10% 捕捉率多 ≥ 2 個百分點
THRESH_P3 = {"rel_pinball": 0.02, "cover_lo": 0.75, "cover_hi": 0.85}  # 金額區間：平均 pinball 改善 ≥ 2%，80% 區間涵蓋率落在 75% 到 85%
THRESH_P6 = {"rel_mape": 0.10}  # 總量：MAPE 相對最佳簡單規則改善 ≥ 10%
P4_MIN_ROWS, P4_MIN_CLUSTERS = 300, 100  # 訓練期正例少於這個就放棄 P4
P4_HORIZON = 13
P6_BLOCK = 4
ROLL_WINDOW = 13
AMT = ["amt_n", "amt_mean", "amt_std", "amt_last", "amt_max", "amt_wks_since"]
SHRINK_GRID = (0.5, 1, 2, 5, 10, 20, 50)
GRID_POINTS = 20  # 全體分位點（當作先驗的偽觀測）
EVENT_RULES = ["n_tx_52w", "n_tx_13w", "act_wk_13w", "weeks_since_last", "hold_value_log", "n_pos"]
EVENT_ACTIVITY_RULES = ["n_tx_52w", "n_tx_13w", "act_wk_13w", "weeks_since_last"]  # 「最近活動量」類規則
P4_RULES = ["n_pos", "hold_value_log", "weeks_since_last", "sell_share_13w", "n_tx_13w", "share_gain10"]
EVENT_LABELS = ("E1", "E2")
TEST_FORBIDDEN_MSG = "val 階段不得使用測試期（split = 2）的列"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


@dataclass(frozen=True)
class Stage:
    """val：評估期 = 驗證期（split 1），校準用週奇偶交叉擬合；
    rehearse：只演練 test 階段的程式路徑（整個驗證期校準、事件 2 的窗口計算），評估期仍是驗證期（樣本內），不碰測試期標籤；
    test：評估期 = 測試期（split 2，只有 --confirm-final 才允許）。"""

    name: str

    @property
    def e(self) -> int:
        return 2 if self.name == "test" else 1

    @property
    def crossfit(self) -> bool:
        return self.name == "val"

    @property
    def allowed_splits(self) -> tuple[int, ...]:
        return (0, 1, 2) if self.name == "test" else (0, 1)

    def check(self, split: np.ndarray, mask: np.ndarray) -> None:
        """遮罩 mask 選到的列不能含有這個階段不允許的切分。"""
        if self.name != "test" and np.any(np.asarray(split)[np.asarray(mask)] == 2):
            raise AssertionError(TEST_FORBIDDEN_MSG)


def split_counts(split: np.ndarray, st: Stage, y: np.ndarray | None = None) -> dict[str, Any]:
    """各切分的列數（與正例數）；val 階段不顯示測試期。"""
    out: dict[str, Any] = {}
    for s in st.allowed_splits:
        m = split == s
        out[fp.SPLIT_NAMES[s]] = {"rows": int(m.sum()), **({"positives": int(y[m].sum())} if y is not None else {})}
    return out


# ---------------------------------------------------------------------------------------------
# 統計小工具：捕捉率（含同分處理）、區塊 bootstrap、Est 運算
# ---------------------------------------------------------------------------------------------


def capture_weights(score: np.ndarray, group: np.ndarray, q: float) -> np.ndarray:
    """每個 group（週或窗口）內依分數由高到低取前 q 比例，回傳每列的入選權重（0 到 1）。

    分數嚴格高於門檻的列權重 1；與門檻同分的一群，平均分配剩下的名額（同分時的期望捕捉率，與列的順序無關）。
    常數分數的權重處處等於 q，所以捕捉率 = q（亂猜）。
    """
    score = np.asarray(score, dtype=np.float64)
    group = np.asarray(group)
    if np.isnan(score).any():
        raise ValueError("分數含 NaN，無法排序")
    n = len(score)
    if n == 0:
        return np.zeros(0)
    order = np.lexsort((-score, group))
    g, s = group[order], score[order]
    new_g = np.r_[True, g[1:] != g[:-1]]
    new_t = new_g | np.r_[True, s[1:] != s[:-1]]
    idx = np.arange(n)
    g_start = np.maximum.accumulate(np.where(new_g, idx, 0))
    t_start = np.maximum.accumulate(np.where(new_t, idx, 0))
    gid = np.cumsum(new_g) - 1
    g_size = np.bincount(gid)[gid]
    tid = np.cumsum(new_t) - 1
    t_size = np.bincount(tid)[tid]
    w_sorted = np.clip((q * g_size - (t_start - g_start)) / t_size, 0.0, 1.0)
    out = np.empty(n)
    out[order] = w_sorted
    return out


class BlockBoot(fm.Boot):
    """移動區塊 bootstrap：把單位（週）排序後，抽連續 block 個單位為一塊，有放回地抽 ceil(K / block) 塊。
    與 fm.Boot 相同的介面（sums、ratio、mean），列的 code = 該列的單位序號。"""

    def __init__(self, unit: np.ndarray, block: int, reps: int, seed: int = SEED + 7):
        uniq, self.code = np.unique(unit, return_inverse=True)
        K = len(uniq)
        self.K, self.reps = K, reps
        L = int(max(1, min(block, K)))
        nb = int(np.ceil(K / L))
        starts = np.random.default_rng(seed).integers(0, K - L + 1, size=(reps, nb))
        base = (np.arange(reps) * K)[:, None]
        W = np.zeros(reps * K)
        for j in range(L):
            W += np.bincount((base + starts + j).ravel(), minlength=reps * K)
        self.W = W.reshape(reps, K)
        self.W32 = self.W.astype(np.float32)
        self.block = L


def scale(e: fm.Est, k: float) -> fm.Est:
    return fm.Est(e.point * k, e.draws * k)


def add(a: fm.Est, b: fm.Est) -> fm.Est:
    return fm.Est(a.point + b.point, a.draws + b.draws)


def rel_est(simple: fm.Est, model: fm.Est) -> fm.Est:
    """(簡單 − 模型) ÷ 簡單：相對改善（損失越小越好，正值 = 模型較好）。"""
    with np.errstate(invalid="ignore", divide="ignore"):
        return fm.Est((simple.point - model.point) / simple.point, (simple.draws - model.draws) / simple.draws)


def binary_logloss_rows(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, np.float64), EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def orient_rules(rules: dict[str, np.ndarray], y: np.ndarray, train: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """簡單規則的分數方向由訓練期 AUC 決定（AUC < 0.5 就反向）；缺值補訓練期中位數。回傳（定向後的分數, 診斷）。"""
    out, info = {}, {}
    for name, s in rules.items():
        s = np.asarray(s, np.float64)
        med = np.nanmedian(s[train]) if np.isfinite(s[train]).any() else 0.0
        s = np.where(np.isfinite(s), s, med)
        auc = fe.auc_rank(y[train], s[train])
        flip = bool(auc < 0.5)
        out[name] = -s if flip else s
        info[name] = {"train_auc_oriented": float(max(auc, 1 - auc)), "flipped": flip}
    return out, info


# ---------------------------------------------------------------------------------------------
# 校準（等滲）：val 階段用「週奇偶交叉擬合」，test 階段用整個驗證期
# ---------------------------------------------------------------------------------------------


def calibrate_eval(score: np.ndarray, y: np.ndarray, week: np.ndarray, cal: np.ndarray, evm: np.ndarray, crossfit: bool) -> np.ndarray:
    """等滲迴歸校準。cal = 擬合列遮罩，evm = 要輸出的列遮罩。crossfit = True：奇數週的機率由偶數週擬合的等滲給出，反之亦然
    （val 階段：評估期 = 校準期，不交叉就是樣本內）。回傳 evm 各列的機率（長度 evm.sum()）。"""
    ev_idx = np.flatnonzero(evm)
    if not crossfit:
        return fm.iso_fit(score[cal], y[cal]).predict(score[ev_idx])
    out = np.empty(len(ev_idx))
    par = week[ev_idx] % 2
    for a in (0, 1):
        fit = cal & (week % 2 != a)
        m = par == a
        if m.any():
            out[m] = fm.iso_fit(score[fit], y[fit]).predict(score[ev_idx[m]])
    return out


# ---------------------------------------------------------------------------------------------
# 二元目標的指標、比較與判定
# ---------------------------------------------------------------------------------------------


def bin_metrics(boot: fm.Boot, y: np.ndarray, p: np.ndarray, score: np.ndarray, group: np.ndarray, qs=TOPQ, brier: bool = True) -> dict[str, Any]:
    """log loss、Brier、前 q 捕捉率（含 bootstrap 抽樣值）、AUC（點估計）、平均預測 ÷ 平均實際。group = 排序分組（週或窗口）。"""
    y = y.astype(np.float64)
    p = np.clip(np.asarray(p, np.float64), EPS, 1 - EPS)
    n = boot.sums(np.ones(len(y)))
    out: dict[str, Any] = {"logloss": boot.ratio(boot.sums(binary_logloss_rows(y, p)), n)}
    if brier:
        out["brier"] = boot.ratio(boot.sums((p - y) ** 2), n)
    ysum = boot.sums(y)
    out["capture"] = {q: boot.ratio(boot.sums(capture_weights(score, group, q) * y), ysum) for q in qs}
    out["auc"] = float(fe.auc_rank(y, score))
    out["mean_pred"], out["mean_obs"] = float(p.mean()), float(y.mean())
    return out


def summarize_bin(m: dict[str, Any]) -> dict[str, Any]:
    out = {"logloss": m["logloss"].to_dict(), "capture": {f"top{int(round(q * 100))}": e.to_dict() for q, e in m["capture"].items()},
           "lift": {f"top{int(round(q * 100))}": scale(e, 1.0 / q).to_dict() for q, e in m["capture"].items()},
           "auc": m["auc"], "mean_pred": m["mean_pred"], "mean_obs": m["mean_obs"]}
    if "brier" in m:
        out["brier"] = m["brier"].to_dict()
    return out


def compare_bin(ms: dict[str, Any], mm: dict[str, Any]) -> dict[str, Any]:
    """較簡單 ms vs 較複雜（或較強）mm；正值 = mm 較好。"""
    return {"logloss_gain": (ms["logloss"] - mm["logloss"]).to_dict(), "logloss_gain_rel": rel_est(ms["logloss"], mm["logloss"]).to_dict(),
            "capture10_gain_pp": scale(mm["capture"][HEAD_Q] - ms["capture"][HEAD_Q], 100.0).to_dict(), "auc_gain": mm["auc"] - ms["auc"]}


def verdict_bin(cmp: dict[str, Any], cmp_block: dict[str, Any] | None, thr: dict[str, float] = THRESH_BIN) -> dict[str, Any]:
    """成功 = log loss 差的區間排除 0 且相對改善達門檻，且捕捉率多出的百分點達門檻、區間排除 0。robust = 週區塊 bootstrap 下兩個區間也都排除 0。"""
    ll_ok = bool(cmp["logloss_gain"]["lo"] > 0)
    rel_ok = bool(cmp["logloss_gain_rel"]["value"] >= thr["rel_logloss"])
    cap_ok = bool(cmp["capture10_gain_pp"]["value"] >= thr["capture_pp"] and cmp["capture10_gain_pp"]["lo"] > 0)
    out = {"interval_excludes_0": ll_ok, "meets_rel_logloss": rel_ok, "meets_capture": cap_ok, "success": ll_ok and rel_ok and cap_ok}
    if cmp_block is not None:
        out["block_interval_excludes_0"] = bool(cmp_block["logloss_gain"]["lo"] > 0 and cmp_block["capture10_gain_pp"]["lo"] > 0)
        out["robust"] = bool(out["success"] and out["block_interval_excludes_0"])
    return out


def eval_rungs(y: np.ndarray, cluster: np.ndarray, group: np.ndarray, rungs: dict[str, tuple[np.ndarray, np.ndarray]], pairs: list[tuple[str, str, str]], reps: int,
               block: int | None, judge: bool = True, week_for_block: np.ndarray | None = None) -> dict[str, Any]:
    """rungs：名稱 → (排序分數, 機率)；pairs：[(標籤, 簡單, 較強)]。群 bootstrap 為主；block 給定時另做週區塊 bootstrap（log loss 與前 10% 捕捉率）。"""
    boot = fm.Boot(cluster, reps)
    mets = {n: bin_metrics(boot, y, p, s, group) for n, (s, p) in rungs.items()}
    out: dict[str, Any] = {"rows": int(len(y)), "positives": int(y.sum()), "clusters": int(boot.K), "rungs": {n: summarize_bin(m) for n, m in mets.items()}, "comparisons": {}}
    cmps = {lab: compare_bin(mets[a], mets[b]) for lab, a, b in pairs}
    del boot
    cmps_b: dict[str, Any] = {}
    if block and block > 1:
        bb = BlockBoot(week_for_block if week_for_block is not None else group, block, reps)
        mb = {n: bin_metrics(bb, y, p, s, group, qs=(HEAD_Q,), brier=False) for n, (s, p) in rungs.items()}
        cmps_b = {lab: compare_bin(mb[a], mb[b]) for lab, a, b in pairs}
        out["block_length_weeks"] = bb.block
        out["block_units"] = int(bb.K)
        del bb
    for lab, _, _ in pairs:
        out["comparisons"][lab] = {"cluster_bootstrap": cmps[lab], **({"week_block_bootstrap": cmps_b[lab]} if cmps_b else {}),
                                   **({"verdict": verdict_bin(cmps[lab], cmps_b.get(lab))} if judge else {})}
    return out


def overall_summary(cmps: dict[str, Any], rules: list[str]) -> dict[str, Any]:
    """標題判定 + 兩個更嚴格的條件：（1）最佳模型也要贏過亂猜 L0（區間下界都 > 0）；（2）嚴格版：最佳模型對每一個候選簡單規則都達標。"""
    head = cmps["best_model_vs_best_rule"]["verdict"]["success"]
    ch = cmps["best_model_vs_chance_M1v"]["cluster_bootstrap"]
    beats0 = bool(ch["logloss_gain"]["lo"] > 0 and ch["capture10_gain_pp"]["lo"] > 0)
    per = {r: bool(cmps[f"best_model_vs_rule:{r}"]["verdict"]["success"]) for r in rules}
    return {"headline_success_vs_L1": bool(head), "beats_L0": beats0, "overall_success": bool(head and beats0), "strict_beats_every_candidate_rule": bool(all(per.values())), "per_rule": per}


def run_rungs(*, y: np.ndarray, split: np.ndarray, cluster: np.ndarray, week: np.ndarray, is_dh: np.ndarray, rules: dict[str, np.ndarray], models: dict[str, np.ndarray], st: Stage,
              reps: int, block: int | None, train_rate: float, forced_rule: str | None = None, tag: str = "") -> dict[str, Any]:
    """一個二元目標的完整階梯。所有陣列都與面板列對齊（長度相同），split：0 訓練、1 驗證、2 測試、−1 不用。
    rules：已定向的簡單規則分數；models：L2、L3（與 H）的原始分數（未校準）。
    流程：（1）驗證期（非 DH 的群）週奇偶交叉擬合的 log loss → 選 L1（最佳簡單規則）與最佳模型；（2）校準所有階梯；（3）評估期上主要（非 DH）與 DH 各評一次。"""
    ev, va = split == st.e, split == 1
    st.check(split, ev)
    sel = va & ~is_dh
    for nm, s in {**rules, **models}.items():
        if np.isnan(s[va | ev]).any():
            raise ValueError(f"{tag} {nm}：驗證或評估列含 NaN 分數")
    val_ll = {}
    for nm, s in {**rules, **models}.items():
        pr = calibrate_eval(s, y, week, sel, sel, True)
        val_ll[nm] = float(binary_logloss_rows(y[sel].astype(float), pr).mean())
    chosen_rule = forced_rule or min(rules, key=lambda k: val_ll[k])
    chosen_model = min(models, key=lambda k: val_ll[k]) if models else None
    p_val = float(y[sel].mean())
    out: dict[str, Any] = {"split_counts": split_counts(split, st, y), "train_rate_nonDH": float(train_rate), "val_rate_nonDH": p_val,
                           "selection": {"metric": "驗證期（非 DH）週奇偶交叉擬合的 log loss", "val_logloss": val_ll, "chosen_rule": chosen_rule, "chosen_rule_forced": bool(forced_rule),
                                         "chosen_model": chosen_model}}
    trp = (split == 0) & ~is_dh & (y == 1)
    out["train_positives"] = {"rows": int(trp.sum()), "clusters": int(len(np.unique(cluster[trp]))), "train_rows": int(((split == 0) & ~is_dh).sum())}
    cf = st.crossfit
    probs: dict[str, np.ndarray] = {}
    scores: dict[str, np.ndarray] = {}
    for nm, s in {**rules, **models}.items():
        probs[nm] = calibrate_eval(s, y, week, sel, ev, cf)
        scores[nm] = s[ev]
    n_ev = int(ev.sum())
    probs["L0_M1"], scores["L0_M1"] = np.full(n_ev, train_rate), np.zeros(n_ev)
    probs["L0_M1v"], scores["L0_M1v"] = np.full(n_ev, p_val), np.zeros(n_ev)
    yv, cl, wk, dh = y[ev], cluster[ev], week[ev], is_dh[ev]
    named_model = chosen_model
    pairs = [("best_model_vs_best_rule", chosen_rule, named_model)] if named_model else []
    for nm in models:
        pairs.append((f"{nm}_vs_best_rule", chosen_rule, nm))
    pairs += [("best_rule_vs_chance_M1v", "L0_M1v", chosen_rule)]
    if named_model:
        pairs.append(("best_model_vs_chance_M1v", "L0_M1v", named_model))
        for r in rules:  # 對每一個候選簡單規則都比一次（嚴格版：最佳模型要贏過所有候選規則）
            pairs.append((f"best_model_vs_rule:{r}", r, named_model))
    for pop, mask in (("main", ~dh), ("dh", dh)):
        if mask.sum() == 0:
            continue
        rungs = {nm: (scores[nm][mask], probs[nm][mask]) for nm in scores}
        out[pop] = eval_rungs(yv[mask], cl[mask], wk[mask], rungs, pairs, reps, block)
        if named_model:
            out[pop]["summary"] = overall_summary(out[pop]["comparisons"], list(rules))
        log(f"  {tag} {pop}：{int(mask.sum()):,} 列、正例 {int(yv[mask].sum()):,}")
    return out


# ---------------------------------------------------------------------------------------------
# 面板任務：T1、多週期、P4 共用的零件
# ---------------------------------------------------------------------------------------------


class BehFeatures:
    """fh.Features 的精簡版：只有行為特徵（A0），介面與 fit_direct、fit_hazard 需要的相同。"""

    def __init__(self, panel: pd.DataFrame):
        self.beh = panel[fm.BEH].to_numpy(np.float32)

    def direct(self, rows: np.ndarray, kind: str, h: int) -> tuple[np.ndarray, list[str]]:
        return self.beh[rows], list(fm.BEH)

    def hazard(self, rows: np.ndarray, k: np.ndarray, kind: str) -> tuple[np.ndarray, list[str]]:
        return np.hstack([self.beh[rows], k[:, None].astype(np.float32)]), [*fm.BEH, "k"]


def chunked_predict(fn, idx: np.ndarray, step: int = 500_000) -> np.ndarray:
    out = np.empty(len(idx), np.float32)
    for a in range(0, len(idx), step):
        out[a:a + step] = fn(idx[a:a + step])
    return out


def fit_lr_gbm(X: np.ndarray, y: np.ndarray, split: np.ndarray, fit_ok: np.ndarray, score_idx: np.ndarray, names: list[str], tag: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """訓練列（split 0、非 DH）擬合 L2 邏輯迴歸與 L3 GBM（驗證列早停）；對 score_idx 的列評分，其餘為 NaN。回傳（原始分數, 資訊）。"""
    tr = np.flatnonzero((split == 0) & fit_ok)
    va = np.flatnonzero((split == 1) & fit_ok)
    n = len(y)
    t0 = time.time()
    prep, clf = fm.fit_logistic(X[tr], y[tr], names, tag)
    lr = np.full(n, np.nan, np.float32)
    lr[score_idx] = chunked_predict(lambda ix: clf.predict_proba(prep.transform(X[ix]))[:, 1], score_idx)
    log(f"  {tag} L2 邏輯迴歸：{time.time() - t0:.0f} 秒")
    t0 = time.time()
    bst, bi = fm.fit_gbm(X[tr], y[tr], X[va], y[va], names)
    gb = np.full(n, np.nan, np.float32)
    gb[score_idx] = chunked_predict(lambda ix: bst.predict(X[ix], num_iteration=bi), score_idx)
    gain = bst.feature_importance("gain")
    log(f"  {tag} L3 GBM：{bi} 棵、{time.time() - t0:.0f} 秒")
    info = {"gbm_rounds": int(bi), "train_rows": int(len(tr)), "val_rows": int(len(va)),
            "gbm_gain_share_top": {c: float(v / (gain.sum() or 1)) for c, v in sorted(zip(names, gain), key=lambda kv: -kv[1])[:8]}, "logistic_iters": fm.LOGISTIC_ITERS.get(tag)}
    return {"L2_LR": lr, "L3_GBM": gb}, info


def t1_rules(panel: pd.DataFrame, own_rate: np.ndarray) -> dict[str, np.ndarray]:
    """T1 與多週期的簡單規則（不用機器學習）。同分時以自己的歷史率排先後（分數 = 主鍵 + 0.5 × 歷史率，歷史率 < 1，所以不會跨越主鍵）。"""
    tb = 0.5 * own_rate
    return {"own_rate": own_rate, "act_wk_4w": panel["act_wk_4w"].to_numpy(float) + tb, "act_wk_13w": panel["act_wk_13w"].to_numpy(float) + tb,
            "act_wk_52w": panel["act_wk_52w"].to_numpy(float) + tb, "recency": -panel["weeks_since_last"].to_numpy(float) + tb, "n_tx_52w": panel["n_tx_52w"].to_numpy(float) + tb}


class PanelCtx:
    """面板與共用資料（只載入需要的欄位）。"""

    def __init__(self, pdir: Path, cfg: fp.Config, extra_cols: list[str]):
        cols = list(dict.fromkeys(["cid", "cluster", "week", "split1", "y_trade", *fm.BEH, "own_k", "own_n", "buy_share_13w", "share_gain10", *extra_cols]))
        t0 = time.time()
        self.panel = pd.read_parquet(pdir / "panel.parquet", columns=cols)
        if not (self.panel["cid"].is_monotonic_increasing and (self.panel.groupby("cid")["week"].diff().dropna() == 1).all()):
            self.panel = self.panel.sort_values(["cid", "week"]).reset_index(drop=True)
        p = self.panel
        self.cfg = cfg
        self.n = len(p)
        self.last_full = int(p["week"].max()) + 1
        self.cid = p["cid"].to_numpy()
        self.cluster = p["cluster"].to_numpy()
        self.week = p["week"].to_numpy().astype(np.int64)
        self.split1 = p["split1"].to_numpy()
        self.dh_clusters = fh.double_holdout(self.cluster)
        self.is_dh = np.isin(self.cluster, np.fromiter(self.dh_clusters, np.int64))
        self.fit_ok = ~self.is_dh
        self.T = fh.Targets(p, cfg, self.last_full)
        self.F = BehFeatures(p)
        log(f"面板 {self.n:,} 列、{p['cid'].nunique():,} 位客戶、群 {p['cluster'].nunique():,}；DH {len(self.dh_clusters):,} 群（{int(self.is_dh.sum()):,} 列）；載入 {time.time() - t0:.0f} 秒")


def run_t1_and_horizons(pc: PanelCtx, st: Stage, reps: int, results: dict[str, Any], hs=HORIZONS, with_hazard: bool = True) -> dict[str, Any]:
    """T1（h = 1）與多週期 h ∈ hs。回傳給 P6 用的 h = 1 分數與資訊。"""
    T, p = pc.T, pc.panel
    y1 = T.y[1]
    split1 = T.sp[1]
    tr1 = (split1 == 0) & pc.fit_ok
    va1 = (split1 == 1) & pc.fit_ok
    p0 = float(y1[tr1].mean())
    k_, n_ = p["own_k"].to_numpy(), p["own_n"].to_numpy()
    a_beta, grid = fm.pick_beta(y1[va1], k_[va1], n_[va1], p0)
    own = (k_ + a_beta * p0) / (n_ + a_beta)
    base_rules = t1_rules(p, own)
    results["config"]["own_rate_beta_strength"] = a_beta
    ev_weeks = pc.week[split1 == st.e]
    wmin = int(ev_weeks.min()) - ROLL_WINDOW - 3
    out_p6: dict[str, Any] = {}
    chosen_rule_h13: str | None = None
    hz_scores: dict[int, np.ndarray] = {}
    if with_hazard and any(h in (4, 13) for h in hs):
        eval1 = np.flatnonzero(np.isin(pc.split1, (1, st.e)))
        hz_info: dict[str, Any] = {}
        t0 = time.time()
        r = fh.fit_hazard(pc.F, T, "beh", pc.fit_ok, pc.split1, eval1, SEED, hz_info, "H_beh")
        for h in (4, 13):
            arr = np.full(pc.n, np.nan, np.float32)
            ok = T.maxk[eval1] >= h
            arr[eval1[ok]] = fh.cumulative_from_hazard(r["haz_eval"][ok], h)
            hz_scores[h] = arr
        results["config"]["hazard"] = hz_info
        log(f"  風險模型：{time.time() - t0:.0f} 秒")
        del r
    for h in (1, *hs):
        t0 = time.time()
        yh = T.y[h].astype(np.int8)
        sp = T.sp[h].copy()
        notes = []
        if h == 26:  # 沒有驗證列：最後 13 個訓練原點週當偽驗證（校準、早停、選擇），並剔除窗口與它重疊的訓練原點（避免洩漏）
            last_tr = int(pc.week[sp == 0].max())
            carve = (sp == 0) & (pc.week > last_tr - 13)
            purge = (sp == 0) & (pc.week <= last_tr - 13) & (pc.week > last_tr - 13 - 26)
            sp[carve], sp[purge] = 1, -1
            notes.append(f"h=26 沒有驗證列：最後 13 個訓練原點週（週 {last_tr - 12} 到 {last_tr}）當偽驗證；剔除 {int(purge.sum()):,} 列窗口與其重疊的訓練原點")
        trm = (sp == 0) & pc.fit_ok
        if trm.sum() == 0:
            continue
        rules, rinfo = orient_rules(base_rules, yh, trm)
        score_idx = np.flatnonzero(np.isin(sp, (1, st.e)))
        if h == 1:  # P6 的滾動重校需要評估期前 13 週的列；評估期之後（val 階段 = 測試期）的列不評分
            score_idx = np.union1d(score_idx, np.flatnonzero((pc.week >= wmin) & (pc.week <= int(ev_weeks.max()))))
        models, minfo = fit_lr_gbm(pc.F.beh, yh, sp, pc.fit_ok, score_idx, list(fm.BEH), f"h{h}")
        if h in hz_scores:
            models["H_hazard"] = hz_scores[h]
        block = None if h == 1 else min(h, 13)
        res = run_rungs(y=yh, split=sp, cluster=pc.cluster, week=pc.week, is_dh=pc.is_dh, rules=rules, models=models, st=st, reps=reps, block=block,
                        train_rate=float(yh[trm].mean()), forced_rule=chosen_rule_h13 if h == 26 else None, tag=f"h{h}")
        res["rule_orientation"] = rinfo
        res["models_info"] = minfo
        res["notes"] = notes
        res["target"] = "t+1 週有沒有交易" if h == 1 else f"t+1 到 t+{h} 週內有沒有交易"
        results["T1" if h == 1 else f"H{h}"] = res
        if h == 13:
            chosen_rule_h13 = res["selection"]["chosen_rule"]
        if h == 1:
            out_p6 = {"raw": models["L3_GBM"], "score_idx": score_idx, "wmin": wmin, "y": yh, "split": sp}
        log(f"h={h} 完成：{time.time() - t0:.0f} 秒；L1 = {res['selection']['chosen_rule']}、最佳模型 = {res['selection']['chosen_model']}")
        del models
    return out_p6


# ---------------------------------------------------------------------------------------------
# P4：資產全部賣光
# ---------------------------------------------------------------------------------------------


def holding_matrix(pos: pd.DataFrame, n_cust: int, n_weeks: int) -> np.ndarray:
    """(客戶, 週) 的布林矩陣：該週週末持有任何部位（以單位數 > 0 定義，不看市值）。positions 表只有持有中的週末。"""
    hold = np.zeros((n_cust, n_weeks), bool)
    m = (pos["units"].to_numpy() > fp.UNIT_EPS) & (pos["week"].to_numpy() < n_weeks)
    hold[pos["cid"].to_numpy()[m], pos["week"].to_numpy()[m].astype(int)] = True
    return hold


def p4_labels(hold: np.ndarray, cid: np.ndarray, week: np.ndarray, horizon: int = P4_HORIZON) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """回傳 (in_pop, y_any, y_end, ok)。in_pop：第 t 週週末持有；y_any：第 t+1 到 t+horizon 週內，有任何一個週末持有為零（單位數，不是價格造成）；
    y_end：第 t+horizon 週週末仍是零（持續版本）；ok：窗口完整落在持倉表範圍內。"""
    C, Wn = hold.shape
    zc = np.concatenate([np.zeros((C, 1), np.int32), np.cumsum(~hold, axis=1, dtype=np.int32)], axis=1)  # zc[c, k] = 第 0 到 k−1 週為零的週數
    t = week.astype(np.int64)
    ok = t + horizon <= Wn - 1
    t2 = np.minimum(t + horizon, Wn - 1)
    n_zero = zc[cid, t2 + 1] - zc[cid, np.minimum(t + 1, Wn)]
    in_pop = hold[cid, np.minimum(t, Wn - 1)]
    y_any = ((n_zero > 0) & ok).astype(np.int8)
    y_end = ((~hold[cid, t2]) & ok).astype(np.int8)
    return in_pop, y_any, y_end, ok


def rebuy_stats(hold: np.ndarray, last_week: int, horizons=(4, 13)) -> dict[str, Any]:
    """訓練期（第 last_week 週以前）的清倉事件：週末由持有變成零之後，k 週內又持有的比例。只看窗口完整落在 last_week 以內的事件。"""
    ev_c, ev_s = np.nonzero(hold[:, :-1] & ~hold[:, 1:])
    ev_s = ev_s + 1
    out = {"events_total_through_train": int((ev_s <= last_week).sum())}
    for k in horizons:
        m = ev_s + k <= last_week
        c, s = ev_c[m], ev_s[m]
        back = np.zeros(len(c), bool)
        for j in range(1, k + 1):
            back |= hold[c, s + j]
        out[f"rebuy_within_{k}w"] = {"events": int(m.sum()), "share": float(back.mean()) if len(back) else None}
    return out


def run_p4(pc: PanelCtx, st: Stage, pdir: Path, reps: int, results: dict[str, Any]) -> None:
    cfg = pc.cfg
    pos = pd.read_parquet(pdir / "positions.parquet", columns=["cid", "week", "units"])
    n_cust = int(pc.cid.max()) + 1
    n_weeks = int(pos["week"].max()) + 1
    hold = holding_matrix(pos, n_cust, n_weeks)
    del pos
    in_pop, y_any, y_end, ok = p4_labels(hold, pc.cid, pc.week, P4_HORIZON)
    sp = fp.window_split(pc.week + 1, pc.week + P4_HORIZON, cfg, n_weeks - 1).astype(np.int8)
    sp = np.where(in_pop & ok, sp, -1).astype(np.int8)
    tr = sp == 0
    tr_pos = tr & (y_any == 1)
    info: dict[str, Any] = {"definition": f"單位 = 第 t 週週末持有任何部位（單位數 > 0）的客戶週；目標 = 第 t+1 到 t+{P4_HORIZON} 週內，有任何一個週末的持有為零（持倉只因買賣改變單位數，所以歸零一定是賣出）",
                            "split_counts": split_counts(sp, st, y_any),
                            "train_positive_rows": int(tr_pos.sum()), "train_positive_clusters": int(len(np.unique(pc.cluster[tr_pos]))), "train_positive_customers": int(len(np.unique(pc.cid[tr_pos]))),
                            "train_rate": float(y_any[tr].mean()) if tr.any() else None, "sustained_zero_train_rate": float(y_end[tr].mean()) if tr.any() else None}
    last_tr = int(np.max([w for w in range(n_weeks) if fp.week_end(w, cfg.start)[0] <= cfg.train_end]))
    info["rebuy_after_liquidation_train"] = rebuy_stats(hold, last_tr)
    keep = info["train_positive_rows"] >= P4_MIN_ROWS and info["train_positive_clusters"] >= P4_MIN_CLUSTERS
    info["keep"] = bool(keep)
    info["keep_rule"] = f"訓練期正例列 ≥ {P4_MIN_ROWS} 且不同群 ≥ {P4_MIN_CLUSTERS}"
    log(f"P4：訓練期正例 {info['train_positive_rows']:,} 列、{info['train_positive_clusters']:,} 群、{info['train_positive_customers']:,} 位客戶 → {'保留' if keep else '放棄'}")
    results["P4"] = info
    if not keep:
        return
    p = pc.panel
    rules_raw = {"n_pos": p["n_pos"].to_numpy(float), "hold_value_log": p["hold_value_log"].to_numpy(float), "weeks_since_last": p["weeks_since_last"].to_numpy(float),
                 "sell_share_13w": 1.0 - p["buy_share_13w"].to_numpy(float), "n_tx_13w": p["n_tx_13w"].to_numpy(float), "share_gain10": p["share_gain10"].to_numpy(float)}
    score_idx = np.flatnonzero(np.isin(sp, (1, st.e)))
    for label, y in (("primary", y_any), ("sustained_zero_sensitivity", y_end)):
        trm = (sp == 0) & pc.fit_ok
        rules, rinfo = orient_rules(rules_raw, y, trm)
        models, minfo = fit_lr_gbm(pc.F.beh, y, sp, pc.fit_ok, score_idx, list(fm.BEH), f"P4_{label}")
        res = run_rungs(y=y, split=sp, cluster=pc.cluster, week=pc.week, is_dh=pc.is_dh, rules=rules, models=models, st=st, reps=reps, block=P4_HORIZON, train_rate=float(y[trm].mean()), tag=f"P4_{label}")
        res["rule_orientation"], res["models_info"] = rinfo, minfo
        info[label] = res
        log(f"P4 {label}：L1 = {res['selection']['chosen_rule']}、最佳模型 = {res['selection']['chosen_model']}")
        del models


# ---------------------------------------------------------------------------------------------
# 階段 4：大跌時誰會交易（2020 事件訓練 → 評估窗口）
# ---------------------------------------------------------------------------------------------


def make_window(name: str, role: str, first: int, n: int, cfg: fp.Config) -> dict[str, Any]:
    return {"name": name, "role": role, "first_week": first, "n_weeks": n, "origin_week": first - 1,
            "monday": str(fp.week_start([first], cfg.start)[0].date()), "sunday": str(fp.week_end([first + n - 1], cfg.start)[0].date())}


def val_analog_windows(cfg: fp.Config) -> list[dict[str, Any]]:
    """驗證期內 4 個連續、不重疊的 6 週窗口（2021-07-05 起），只用來在 val 階段檢查流程；不是崩盤。"""
    w0 = int(fp.week_of([pd.Timestamp("2021-07-05")], cfg.start)[0])
    return [make_window(f"val_analog_{k + 1}", "val_analog", w0 + fe.N_WEEKS * k, fe.N_WEEKS, cfg) for k in range(4)]


def level_adjust(p: np.ndarray, target: float) -> np.ndarray:
    return fe.logit_shift(np.asarray(p, float), float(target))


def run_events(pc: PanelCtx, st: Stage, pdir: Path, raw_dir: Path, reps: int, results: dict[str, Any], rounds_cap: int | None = None) -> None:
    cfg = pc.cfg
    last_full = pc.last_full
    tx, ci, ai, cp = fp.load_raw(raw_dir)
    del ci
    windows = [make_window("event1", "event1", int(fp.week_of([pd.Timestamp("2020-02-24")], cfg.start)[0]), fe.N_WEEKS, cfg)]
    if st.name in ("test", "rehearse"):
        lvl = fe.sunday_levels(fp.market_index(cp, set(ai.loc[ai["assetCategory"] == "Stock", "ISIN"])), last_full, cfg)
        by = {w["name"]: w for w in fe.build_windows(cfg, last_full, lvl)}  # rehearse 也執行這段（只看指數，不看標籤），但評估窗口仍用驗證期的
        eval_ws = [by["event2_primary"], by["event2_replicate"]] if st.name == "test" else val_analog_windows(cfg)
    else:
        eval_ws = val_analog_windows(cfg)
    windows += eval_ws
    customers = pd.read_parquet(pdir / "customers.parquet")
    origins = sorted({w["origin_week"] for w in windows})
    panel_w = pd.read_parquet(pdir / "panel.parquet", columns=fe.PANEL_COLS, filters=[("week", "in", origins)])
    txp = fe.prepare_transactions(tx, cp, customers, cfg, last_full)
    del tx, cp
    df = fe.build_dataset(panel_w, txp, windows)
    del panel_w, txp
    df["is_dh"] = np.isin(df["cluster"].to_numpy(), np.fromiter(pc.dh_clusters, np.int64))
    all_clusters = pc.cluster
    folds = fe.fold_map(all_clusters).loc[df["cluster"].to_numpy()].to_numpy()
    rng_cols = {"n_tx_52w": "n_tx_52w", "n_tx_13w": "n_tx_13w", "act_wk_13w": "act_wk_13w", "weeks_since_last": "weeks_since_last", "hold_value_log": "hold_value_log", "n_pos": "n_pos"}
    log(f"事件資料集：{len(df):,} 列、窗口 {[w['name'] for w in windows]}")
    out: dict[str, Any] = {"windows": [{k: v for k, v in w.items()} for w in windows], "eval_windows": [w["name"] for w in eval_ws], "labels": {}}
    ev1_main = (df["win"] == "event1").to_numpy() & ~df["is_dh"].to_numpy()
    X_B = df[fe.B_COLS].to_numpy(np.float32)
    for label in EVENT_LABELS:
        y = df[label].to_numpy().astype(np.int8)
        res: dict[str, Any] = {}
        # --- 簡單規則：方向與選擇都只看事件 1（2020，訓練期內），標準 = AUC（排序，因為水準不會轉移）
        raw_rules = {k: df[c].to_numpy(float) for k, c in rng_cols.items()}
        rules, rinfo = orient_rules(raw_rules, y, ev1_main)
        auc_ev1 = {k: float(fe.auc_rank(y[ev1_main], rules[k][ev1_main])) for k in rules}
        chosen = max(auc_ev1, key=auc_ev1.get)
        chosen_act = max(EVENT_ACTIVITY_RULES, key=auc_ev1.get)  # 「最近活動量」類規則中事件 1 AUC 最高者（命名的比較對象）
        res["rule_selection"] = {"metric": "事件 1（非 DH）AUC", "auc": auc_ev1, "chosen_rule": chosen, "chosen_activity_rule": chosen_act, "activity_candidates": EVENT_ACTIVITY_RULES, "orientation": rinfo}
        # --- L2、L3：事件 1（非 DH）擬合；GBM 棵數取 5 折群交叉驗證各折最佳棵數的中位數
        mats = {"B": X_B}
        valid = ev1_main
        oof, best = fe.cv_predict(mats, y, valid, df["cluster"].to_numpy(), folds, models=("LB", "GB"))
        rounds = int(np.median(best["GB"])) if best["GB"] else 50
        if rounds_cap:
            rounds = min(rounds, rounds_cap)
        lr = fe.fit_model("L", X_B[ev1_main], y[ev1_main], fe.B_COLS, df["cluster"].to_numpy()[ev1_main])
        gb = fe.fit_model("G", X_B[ev1_main], y[ev1_main], fe.B_COLS, df["cluster"].to_numpy()[ev1_main], rounds=rounds)
        p1 = float(y[ev1_main].mean())
        res["event1"] = {"rows": int(ev1_main.sum()), "positives": int(y[ev1_main].sum()), "positive_clusters": int(len(np.unique(df["cluster"].to_numpy()[ev1_main & (y == 1)]))), "positive_rate": p1, "gbm_rounds": rounds}
        # --- 事件 1 交叉驗證（只當參考）：規則用折內擬合的等滲
        grp0 = np.zeros(int(ev1_main.sum()), np.int8)
        cvr = {"L0_M0": (np.zeros(len(grp0)), np.full(len(grp0), p1)), "L2_LR": (oof["LB"][ev1_main], oof["LB"][ev1_main]), "L3_GBM": (oof["GB"][ev1_main], oof["GB"][ev1_main])}
        fo = folds[ev1_main]
        for k in rules:
            pr = np.empty(len(grp0))
            sc = rules[k][ev1_main]
            for f in np.unique(fo):
                pr[fo == f] = fm.iso_fit(sc[fo != f], y[ev1_main][fo != f]).predict(sc[fo == f])
            cvr[f"L1:{k}"] = (sc, pr)
        res["event1_cv"] = eval_rungs(y[ev1_main], df["cluster"].to_numpy()[ev1_main], grp0, cvr, [("L3_vs_chosen_rule", f"L1:{chosen}", "L3_GBM"), ("L2_vs_chosen_rule", f"L1:{chosen}", "L2_LR")], reps, None, judge=False)
        # --- 規則的機率對應：事件 1 的等滲（水準由事件 1 決定）
        iso = fm.iso_fit(rules[chosen][ev1_main], y[ev1_main])
        # --- 評估窗口
        ev_mask = df["win"].isin([w["name"] for w in eval_ws]).to_numpy()
        raw_l2, raw_l3 = lr.predict(X_B[ev_mask]), gb.predict(X_B[ev_mask])
        base = {"L0_M0": np.full(int(ev_mask.sum()), p1), f"L1:{chosen}": iso.predict(rules[chosen][ev_mask]), "L2_LR": raw_l2, "L3_GBM": raw_l3}
        sc = {"L0_M0": np.zeros(int(ev_mask.sum())), f"L1:{chosen}": rules[chosen][ev_mask], "L2_LR": raw_l2, "L3_GBM": raw_l3}
        for k in rules:  # 其餘規則（只報告，不是選定的 L1）
            if k != chosen:
                base[f"L1:{k}"], sc[f"L1:{k}"] = iso_other(rules[k], y, ev1_main, ev_mask), rules[k][ev_mask]
        yv, wv, clv, dhv = y[ev_mask], df["win"].to_numpy()[ev_mask], df["cluster"].to_numpy()[ev_mask], df["is_dh"].to_numpy()[ev_mask]
        # 水準調整：每個窗口各自把平均預測調到該窗口的實際率（診斷；所有階梯一視同仁）
        adj = {}
        for k, pr in base.items():
            pa = pr.copy()
            for w in np.unique(wv):
                m = wv == w
                pa[m] = level_adjust(pr[m], yv[m].mean())
            adj[k] = pa
        lab_chosen, lab_act = f"L1:{chosen}", f"L1:{chosen_act}"
        cv_ll = {m: res["event1_cv"]["rungs"][m]["logloss"]["value"] for m in ("L2_LR", "L3_GBM")}
        head_model = min(cv_ll, key=cv_ll.get)  # 標題模型：事件 1 交叉驗證 log loss 較低者
        res["headline_model"] = {"metric": "事件 1 群交叉驗證 log loss", "cv_logloss": cv_ll, "chosen": head_model}
        pairs = [("L3_vs_best_rule", lab_chosen, "L3_GBM"), ("L2_vs_best_rule", lab_chosen, "L2_LR"), ("L3_vs_activity_rule", lab_act, "L3_GBM"), ("L2_vs_activity_rule", lab_act, "L2_LR"),
                 ("headline_vs_best_rule", lab_chosen, head_model), ("headline_vs_activity_rule", lab_act, head_model), ("headline_vs_chance", "L0_M0", head_model),
                 ("best_rule_vs_chance", "L0_M0", lab_chosen), ("activity_rule_vs_chance", "L0_M0", lab_act)]
        win_sets = {"pooled": np.ones(len(wv), bool), **{w["name"]: wv == w["name"] for w in eval_ws}}
        res["headline_window"] = "event2_primary" if st.name == "test" else "pooled"
        for variant, probs in (("level_adjusted", adj), ("raw_level", base)):
            res.setdefault("eval", {})[variant] = {}
            for wname, wm in win_sets.items():
                res["eval"][variant][wname] = {}
                for pop, mask in (("main", ~dhv), ("dh", dhv)):
                    mk = mask & wm
                    if mk.sum() == 0 or len(np.unique(yv[mk])) < 2:
                        continue
                    rungs = {k: (sc[k][mk], probs[k][mk]) for k in probs}
                    r_ = eval_rungs(yv[mk], clv[mk], wv[mk], rungs, pairs, reps, None)
                    cm = r_["comparisons"]
                    r_["event_verdict"] = {"headline_model": head_model, "beats_activity_rule": bool(cm["headline_vs_activity_rule"]["verdict"]["success"]),
                                           "beats_best_rule": bool(cm["headline_vs_best_rule"]["verdict"]["success"]),
                                           "beats_chance": bool(cm["headline_vs_chance"]["cluster_bootstrap"]["logloss_gain"]["lo"] > 0 and cm["headline_vs_chance"]["cluster_bootstrap"]["capture10_gain_pp"]["lo"] > 0)}
                    r_["event_verdict"]["success"] = bool(all(r_["event_verdict"][k] for k in ("beats_activity_rule", "beats_best_rule", "beats_chance")))
                    res["eval"][variant][wname][pop] = r_
        out["labels"][label] = res
        log(f"事件 {label}：規則 = {chosen}（事件 1 AUC {auc_ev1[chosen]:.3f}）、GBM {rounds} 棵")
    results["EV"] = out


def iso_other(score: np.ndarray, y: np.ndarray, fit_mask: np.ndarray, ev_mask: np.ndarray) -> np.ndarray:
    return fm.iso_fit(score[fit_mask], y[fit_mask]).predict(score[ev_mask])


# ---------------------------------------------------------------------------------------------
# P3：買進金額（條件式目標：已知下週有買進）
# ---------------------------------------------------------------------------------------------


def weekly_buy_matrix(tx: pd.DataFrame, customers: pd.DataFrame, cfg: fp.Config, n_cust: int, n_weeks: int) -> np.ndarray:
    """(客戶, 週) 的買進總金額（totalValue 加總）；排除 2018-01-02 期初載入。"""
    t = tx[(tx["transactionType"] == "Buy") & (pd.to_datetime(tx["date"]).dt.normalize() != cfg.open_date)]
    cmap = pd.Series(customers["cid"].to_numpy(), index=customers["customerID"])
    cid = t["customerID"].map(cmap)
    wk = fp.week_of(t["date"], cfg.start)
    m = cid.notna().to_numpy() & (wk < n_weeks) & (wk >= 0)
    flat = cid.to_numpy()[m].astype(np.int64) * n_weeks + wk[m]
    return np.bincount(flat, weights=t["totalValue"].to_numpy(float)[m], minlength=n_cust * n_weeks).reshape(n_cust, n_weeks)


def amount_features(B: np.ndarray, cid: np.ndarray, t: np.ndarray) -> np.ndarray:
    """(列, 6) 的自己買進金額歷史特徵，只用第 t 週（含）以前的買進週：次數、log 金額的平均與標準差、最近一次、最大、距最近一次的週數。無歷史 = NaN（次數 0）。"""
    C, W = B.shape
    has = B > 0
    Lg = np.where(has, np.log(np.maximum(B, 1e-9)), np.nan)
    z = np.where(has, Lg, 0.0)
    cs_n = np.concatenate([np.zeros((C, 1)), np.cumsum(has, axis=1)], axis=1)
    cs_s = np.concatenate([np.zeros((C, 1)), np.cumsum(z, axis=1)], axis=1)
    cs_q = np.concatenate([np.zeros((C, 1)), np.cumsum(z ** 2, axis=1)], axis=1)
    last_ix = np.maximum.accumulate(np.where(has, np.arange(W)[None, :], -1), axis=1)
    cmax = np.fmax.accumulate(Lg, axis=1)
    n = cs_n[cid, t + 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n > 0, cs_s[cid, t + 1] / n, np.nan)
        var = np.where(n > 1, cs_q[cid, t + 1] / n - mean ** 2, np.nan)
    li = last_ix[cid, t]
    last = np.where(li >= 0, Lg[cid, np.maximum(li, 0)], np.nan)
    since = np.where(li >= 0, t - li, np.nan)
    return np.column_stack([n, mean, np.sqrt(np.maximum(var, 0)), last, cmax[cid, t], since]).astype(np.float32)


def mixture_quantiles(hist: np.ndarray, grid: np.ndarray, a: float, taus=TAUS) -> np.ndarray:
    """自己過去的 log 金額（每筆權重 1）加上 GRID_POINTS 個全體分位點（各權重 a ÷ GRID_POINTS）的混合分布的分位數（反函數法）。
    樣本少時往全體收縮；hist 為空時就是全體分位數。"""
    if len(hist):
        v = np.concatenate([hist, grid])
        w = np.concatenate([np.ones(len(hist)), np.full(len(grid), a / len(grid))])
    else:
        v, w = grid, np.ones(len(grid))
    o = np.argsort(v, kind="stable")
    cw = np.cumsum(w[o])
    idx = np.searchsorted(cw, np.asarray(taus) * cw[-1] - 1e-12, side="left")
    return v[o][np.minimum(idx, len(v) - 1)]


def pinball(y: np.ndarray, q: np.ndarray, tau: float) -> np.ndarray:
    d = y - q
    return np.maximum(tau * d, (tau - 1.0) * d)


def cqr_correction(lo: np.ndarray, hi: np.ndarray, y: np.ndarray, alpha: float = 0.2) -> float:
    """split conformal（CQR）：分數 = max(lo − y, y − hi)，取 ⌈(n+1)(1−α)⌉ ÷ n 分位。"""
    s = np.maximum(lo - y, y - hi)
    n = len(s)
    if n == 0:
        return 0.0
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(s, level, method="higher"))


def fix_cross(q: np.ndarray) -> np.ndarray:
    """分位數不交叉：每列由小到大排序。"""
    return np.sort(q, axis=1)


def p3_adjust(q: np.ndarray, y: np.ndarray, week: np.ndarray, cal: np.ndarray, evm: np.ndarray, crossfit: bool) -> np.ndarray:
    """對評估列的 q10、q90 做 CQR 校正（校準列 cal；crossfit 同 calibrate_eval 的週奇偶）。回傳 (評估列數, 3)。"""
    ev_idx = np.flatnonzero(evm)
    out = q[ev_idx].copy()
    if crossfit:
        par = week[ev_idx] % 2
        for a in (0, 1):
            fit = cal & (week % 2 != a)
            Q = cqr_correction(q[fit, 0], q[fit, 2], y[fit])
            m = par == a
            out[m, 0] -= Q
            out[m, 2] += Q
    else:
        Q = cqr_correction(q[cal, 0], q[cal, 2], y[cal])
        out[:, 0] -= Q
        out[:, 2] += Q
    return fix_cross(out)


def p3_metrics(boot: fm.Boot, y: np.ndarray, q: np.ndarray) -> dict[str, Any]:
    n = boot.sums(np.ones(len(y)))
    pb = [boot.ratio(boot.sums(pinball(y, q[:, j], t)), n) for j, t in enumerate(TAUS)]
    mean_pb = scale(add(add(pb[0], pb[1]), pb[2]), 1.0 / 3.0)
    return {"pinball_q10": pb[0], "pinball_q50": pb[1], "pinball_q90": pb[2], "pinball_mean": mean_pb,
            "coverage80": boot.ratio(boot.sums(((y >= q[:, 0]) & (y <= q[:, 2])).astype(float)), n), "width": boot.ratio(boot.sums(q[:, 2] - q[:, 0]), n),
            "mae_q50": boot.ratio(boot.sums(np.abs(y - q[:, 1])), n)}


def p3_summary(m: dict[str, Any]) -> dict[str, Any]:
    out = {k: v.to_dict() for k, v in m.items()}
    out["width_ratio_geomean"] = float(np.exp(m["width"].point))
    return out


def fit_quantile_gbm(Xtr, ytr, Xva, yva, names, tau: float, params_extra: dict | None = None):
    import lightgbm as lgb

    params = {**fm.GBM_PARAMS, "objective": "quantile", "alpha": tau, "metric": "quantile", "num_threads": THREADS, **(params_extra or {})}
    dtr = lgb.Dataset(Xtr, ytr, feature_name=list(names), free_raw_data=True)
    dva = lgb.Dataset(Xva, yva, reference=dtr)
    b = lgb.train(params, dtr, fm.GBM_ROUNDS, valid_sets=[dva], callbacks=[lgb.early_stopping(fm.GBM_PATIENCE, verbose=False)])
    return b, max(int(b.best_iteration), 1)


def run_p3(pc: PanelCtx, st: Stage, raw_dir: Path, pdir: Path, reps: int, results: dict[str, Any]) -> None:
    cfg = pc.cfg
    tx, ci, ai, cp = fp.load_raw(raw_dir)
    del ci, ai, cp
    customers = pd.read_parquet(pdir / "customers.parquet")
    n_cust = int(pc.cid.max()) + 1
    n_weeks = pc.last_full + 1
    B = weekly_buy_matrix(tx, customers, cfg, n_cust, n_weeks)
    del tx
    t = pc.week
    amt_next = B[pc.cid, np.minimum(t + 1, n_weeks - 1)]
    pop = (amt_next > 0) & (pc.split1 >= 0)
    sp = np.where(pop, pc.split1, -1).astype(np.int8)
    y_all = np.where(amt_next > 0, np.log(np.maximum(amt_next, 1e-9)), np.nan)
    A = amount_features(B, pc.cid, t)
    X_all = np.hstack([pc.F.beh, A])
    names = [*fm.BEH, *AMT]
    tr_m, va_m = (sp == 0), (sp == 1)
    ev_m = sp == st.e
    sel_m = va_m & pc.fit_ok
    trn_m = tr_m & pc.fit_ok
    log(f"P3：訓練 {int(trn_m.sum()):,}、驗證 {int(sel_m.sum()):,} 個有買進的客戶週（非 DH）")
    idx = np.flatnonzero(trn_m | sel_m | ev_m)
    y = y_all[idx]
    week = pc.week[idx]
    cl = pc.cluster[idx]
    dh = pc.is_dh[idx]
    spi = sp[idx]
    cid_i, t_i = pc.cid[idx], t[idx]
    Xi = X_all[idx]
    tr, va, evm = (spi == 0) & ~dh, (spi == 1) & ~dh, spi == st.e
    grid = np.quantile(y[tr], (np.arange(GRID_POINTS) + 0.5) / GRID_POINTS)
    q_glob = np.quantile(y[tr], TAUS)
    cand: dict[str, np.ndarray] = {}
    cand_kind: dict[str, str] = {}
    cand["L0_global"] = np.tile(q_glob, (len(y), 1))
    # L1：自己過去的混合分位數（多個收縮強度）、最近一次 + 全體殘差分位
    hist_arr = []
    Lg = np.where(B > 0, np.log(np.maximum(B, 1e-9)), np.nan)
    for c, tt in zip(cid_i, t_i):
        h = Lg[c, : tt + 1]
        hist_arr.append(h[~np.isnan(h)])
    for a in SHRINK_GRID:
        cand[f"L1_own_a{a}"] = np.array([mixture_quantiles(h, grid, a) for h in hist_arr])
        cand_kind[f"L1_own_a{a}"] = "rule"
    last = Xi[:, names.index("amt_last")].astype(float)
    res_q = np.quantile((y - last)[tr & np.isfinite(last)], TAUS)
    cand["L1_last_resid"] = np.where(np.isfinite(last)[:, None], last[:, None] + res_q[None, :], q_glob[None, :])
    cand_kind["L1_last_resid"] = "rule"
    # L2：線性（Prep + 最小平方）+ 訓練殘差分位
    prep = fm.Prep(names).fit(Xi[tr])
    Z = prep.transform(Xi)
    Z1 = np.hstack([Z, np.ones((len(Z), 1), np.float32)])
    beta, *_ = np.linalg.lstsq(Z1[tr].astype(np.float64), y[tr], rcond=None)
    fit_all = Z1 @ beta
    rq = np.quantile((y - fit_all)[tr], TAUS)
    cand["L2_linear"] = fit_all[:, None] + rq[None, :]
    cand_kind["L2_linear"] = "model"
    # L3：GBM 分位數迴歸（同樣的特徵，含自己金額歷史）
    gb_info = {}
    qg = np.zeros((len(y), 3))
    for j, tau in enumerate(TAUS):
        b, bi = fit_quantile_gbm(Xi[tr], y[tr], Xi[va], y[va], names, tau)
        qg[:, j] = b.predict(Xi, num_iteration=bi)
        gb_info[f"q{int(tau * 100)}"] = int(bi)
    cand["L3_gbm_quantile"] = qg
    cand_kind["L3_gbm_quantile"] = "model"
    for k in cand:
        cand[k] = fix_cross(np.asarray(cand[k], float))
    # 選擇：驗證期（非 DH）週奇偶交叉擬合 CQR 之後的平均 pinball
    val_pb = {}
    for k, q in cand.items():
        qa = p3_adjust(q, y, week, va, va, True)
        val_pb[k] = float(np.mean([pinball(y[va], qa[:, j], tau).mean() for j, tau in enumerate(TAUS)]))
    rules_k = [k for k, v in cand_kind.items() if v == "rule"]
    models_k = [k for k, v in cand_kind.items() if v == "model"]
    chosen_rule = min(rules_k, key=lambda k: val_pb[k])
    chosen_model = min(models_k, key=lambda k: val_pb[k])
    out: dict[str, Any] = {"definition": "單位 = 第 t+1 週有買進的客戶週（條件式目標，不能單獨部署）；目標 = log(該週買進總金額)；分位數 q10、q50、q90",
                           "split_counts": split_counts(spi, st, None), "gbm_rounds": gb_info,
                           "train_rows_nonDH": int(tr.sum()), "train_clusters_nonDH": int(len(np.unique(cl[tr]))),
                           "selection": {"metric": "驗證期（非 DH）週奇偶交叉擬合 CQR 後的平均 pinball", "val_mean_pinball": val_pb, "chosen_rule": chosen_rule, "chosen_model": chosen_model}}
    crossfit = st.crossfit
    for pop_name, pm in (("main", evm & ~dh), ("dh", evm & dh)):
        if pm.sum() == 0:
            continue
        sub = np.flatnonzero(pm)
        boot = fm.Boot(cl[sub], reps)
        yy = y[sub]
        res: dict[str, Any] = {"rows": int(len(sub)), "clusters": int(boot.K), "rungs": {}, "rungs_raw_no_conformal": {}}
        mets, mets_raw = {}, {}
        for k, q in cand.items():
            qa = p3_adjust(q, y, week, va, pm, crossfit)
            mets[k] = p3_metrics(boot, yy, qa)
            mets_raw[k] = p3_metrics(boot, yy, q[sub])
            res["rungs"][k] = p3_summary(mets[k])
            res["rungs_raw_no_conformal"][k] = p3_summary(mets_raw[k])
        res["comparisons"] = {}
        for lab, a, b in (("best_model_vs_best_rule", chosen_rule, chosen_model), ("L3_vs_best_rule", chosen_rule, "L3_gbm_quantile"), ("L2_vs_best_rule", chosen_rule, "L2_linear"),
                          ("best_rule_vs_chance_L0", "L0_global", chosen_rule), ("best_model_vs_chance_L0", "L0_global", chosen_model)):
            ma, mb = mets[a], mets[b]
            d = ma["pinball_mean"] - mb["pinball_mean"]
            rel = rel_est(ma["pinball_mean"], mb["pinball_mean"])
            res["comparisons"][lab] = {"pinball_gain": d.to_dict(), "pinball_gain_rel": rel.to_dict(), "mae_q50_gain": (ma["mae_q50"] - mb["mae_q50"]).to_dict(),
                                       "coverage80_model": mb["coverage80"].to_dict(), "width_gain": (ma["width"] - mb["width"]).to_dict()}
        c = res["comparisons"]["best_model_vs_best_rule"]
        cov = c["coverage80_model"]["value"]
        c0 = res["comparisons"]["best_model_vs_chance_L0"]
        res["verdict"] = {"interval_excludes_0": bool(c["pinball_gain"]["lo"] > 0), "meets_rel_pinball": bool(c["pinball_gain_rel"]["value"] >= THRESH_P3["rel_pinball"]),
                          "coverage_in_range": bool(THRESH_P3["cover_lo"] <= cov <= THRESH_P3["cover_hi"]), "beats_chance_L0": bool(c0["pinball_gain"]["lo"] > 0)}
        res["verdict"]["success"] = bool(all(res["verdict"].values()))
        out[pop_name] = res
        del boot
    out["two_stage_expected_amount"] = two_stage(pc, st, B, X_all, names, reps, prep, beta, y_all, sp)
    results["P3"] = out


def two_stage(pc: PanelCtx, st: Stage, B: np.ndarray, X_all: np.ndarray, names: list[str], reps: int, prep: "fm.Prep", beta: np.ndarray, y_all: np.ndarray, sp_buy: np.ndarray) -> dict[str, Any]:
    """【探索】期望買進金額 = P(下週有買進) × E[金額 | 有買進]，對「自己的平均週買進金額」基準。母體 = 所有客戶週（沒買 = 0）。
    P(下週有買進)：GBM（行為特徵，二元）；E[金額|買進]：L2 線性模型的 exp(預測) × 訓練殘差的平滑係數 mean(exp(殘差))。
    指標：（1）下週實際買進金額的 Spearman 相關；（2）金額捕捉率 = 前 10% 客戶（每週）佔全體下週買進總額的比例。"""
    n_weeks = B.shape[1]
    amt = B[pc.cid, np.minimum(pc.week + 1, n_weeks - 1)]
    split = pc.split1
    ybuy = (amt > 0).astype(np.int8)
    trm, vam = (split == 0) & pc.fit_ok, (split == 1) & pc.fit_ok
    evm = split == st.e
    st.check(split, evm)
    bst, bi = fm.fit_gbm(pc.F.beh[trm], ybuy[trm], pc.F.beh[vam], ybuy[vam], list(fm.BEH))
    idx = np.flatnonzero(evm | vam | trm)
    pb_raw = np.full(pc.n, np.nan)
    pb_raw[idx] = chunked_predict(lambda ix: bst.predict(pc.F.beh[ix], num_iteration=bi), idx)
    cal_fit = vam
    pb = np.full(pc.n, np.nan)
    ev_idx = np.flatnonzero(evm)
    pb[ev_idx] = calibrate_eval(pb_raw, ybuy, pc.week, cal_fit, evm, st.crossfit)
    # 條件金額：L2 係數用於所有客戶週（Prep 已在 run_p3 以訓練列擬合）
    zc = np.hstack([prep.transform(X_all[ev_idx]), np.ones((len(ev_idx), 1), np.float32)]) @ beta
    trb = trm & (amt > 0)
    resid = y_all[trb] - (np.hstack([prep.transform(X_all[trb]), np.ones((int(trb.sum()), 1), np.float32)]) @ beta)
    smear = float(np.mean(np.exp(resid)))
    cond = np.exp(zc) * smear
    exp_amt = pb[ev_idx] * cond
    # 基準：自己的平均週買進金額 = 歷來累計買進金額 ÷（年資週數 + 1）
    cum = pc.panel[["cum_bv_stock", "cum_bv_fund", "cum_bv_bond"]].to_numpy(float).sum(1)
    own_avg = (cum / (pc.panel["tenure_wk"].to_numpy(float) + 1.0))[ev_idx]
    a_ev, wk, cl, dh = amt[ev_idx], pc.week[ev_idx], pc.cluster[ev_idx], pc.is_dh[ev_idx]
    res: dict[str, Any] = {"smearing_factor": smear, "gbm_rounds_buy": int(bi), "note": "探索，不設門檻"}
    for pop, mask in (("main", ~dh), ("dh", dh)):
        if mask.sum() == 0:
            continue
        boot = fm.Boot(cl[mask], reps)
        tot = boot.sums(a_ev[mask])
        r: dict[str, Any] = {}
        for nm, sc in (("own_average", own_avg[mask]), ("two_stage", exp_amt[mask]), ("p_buy_only", pb[ev_idx][mask])):
            w = capture_weights(sc, wk[mask], HEAD_Q)
            r[nm] = {"money_capture_top10": boot.ratio(boot.sums(w * a_ev[mask]), tot).to_dict(),
                     "spearman_with_realized": float(pd.Series(sc).rank().corr(pd.Series(a_ev[mask]).rank()))}
        cs, ce = boot.ratio(boot.sums(capture_weights(own_avg[mask], wk[mask], HEAD_Q) * a_ev[mask]), tot), boot.ratio(boot.sums(capture_weights(exp_amt[mask], wk[mask], HEAD_Q) * a_ev[mask]), tot)
        r["two_stage_minus_own_average_capture_pp"] = scale(ce - cs, 100.0).to_dict()
        res[pop] = r
        del boot
    return res


# ---------------------------------------------------------------------------------------------
# P6：全行每週交易人數
# ---------------------------------------------------------------------------------------------


def weekly_rates(y: np.ndarray, week: np.ndarray, mask: np.ndarray, n_weeks: int) -> tuple[np.ndarray, np.ndarray]:
    """每個原點週 t 的（母體人數 N_t、其中下週有交易的人數 A_t）。母體 = 原點週 t 已在面板的客戶（mask 內）。"""
    w = week[mask]
    N = np.bincount(w, minlength=n_weeks).astype(float)
    A = np.bincount(w, weights=y[mask].astype(float), minlength=n_weeks)
    return N, A


def simple_rate_forecasts(r: np.ndarray, t: np.ndarray) -> dict[str, np.ndarray]:
    """依「已實現比例」r（r[s] = 原點週 s 的下週交易比例，到第 s+1 週結束才實現）預測原點週 t 的比例。
    只用 s ≤ t − 1 的值（第 t 週結束時已知）：上週值 r[t−1]；近 4、13、52 週平均；去年同週 r[t−52]；去年同週 × 近 4 週平均 ÷ 去年同期近 4 週平均（水準調整）。"""
    out: dict[str, np.ndarray] = {}
    out["last_week"] = r[t - 1]
    m4 = np.mean([r[t - j] for j in range(1, 5)], axis=0)
    out["mean_4w"] = m4
    out["mean_13w"] = np.nanmean([r[t - j] for j in range(1, 14)], axis=0)  # 平滑的長期水準，避免簡單規則被單週雜訊拖累
    out["mean_52w"] = np.nanmean([r[t - j] for j in range(1, 53)], axis=0)
    out["yoy_same_week"] = r[t - 52]
    prev4 = np.mean([r[t - 52 - j] for j in range(1, 5)], axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["yoy_scaled"] = r[t - 52] * m4 / prev4
    return out


def run_p6(pc: PanelCtx, st: Stage, base: dict[str, Any], reps: int, results: dict[str, Any]) -> None:
    """base：T1 的 L3 原始分數與資訊。母體 = 面板客戶（已進入面板）；新進客戶（當週第一次交易）不在目標內。"""
    y = base["y"]
    n_weeks = pc.last_full + 1
    week = pc.week
    split1 = pc.split1
    ev_rows = np.flatnonzero(split1 == st.e)
    st.check(split1, split1 == st.e)
    ev_weeks = np.unique(week[ev_rows])
    raw = base["raw"]
    sel = (split1 == 1) & pc.fit_ok
    out: dict[str, Any] = {"definition": "每週（原點週 t 的下一週）有交易的客戶數；母體 = 原點週 t 已在面板的客戶（不含當週首次交易的新進客戶）。基準全部用同一母體、以『比例 × 母體人數』預測",
                           "eval_weeks": int(len(ev_weeks)), "block_weeks": P6_BLOCK}
    # 機率：靜態（驗證期等滲）與滾動（R-iso13，嚴格無偷看）
    static = np.full(pc.n, np.nan)
    idx_all = base["score_idx"]
    evm = np.zeros(pc.n, bool)
    evm[ev_rows] = True
    static[ev_rows] = calibrate_eval(raw, y, week, sel, evm, st.crossfit)
    # 滾動重校：在 score_idx 的子集上做（week、y、raw 取該子集）
    sub = idx_all
    pos_in_sub = np.full(pc.n, -1, np.int64)
    pos_in_sub[sub] = np.arange(len(sub))
    ev_in_sub = pos_in_sub[ev_rows]
    p_static_sub = np.nan_to_num(static[sub], nan=float(np.nanmean(static[ev_rows])))
    roll_sub = fh.rolling_recal(week[sub], y[sub], p_static_sub, raw[sub].astype(np.float64), pc.fit_ok[sub], ev_in_sub, 1, ROLL_WINDOW, "iso")
    rolling = np.full(pc.n, np.nan)
    rolling[ev_rows] = roll_sub
    results_pop: dict[str, Any] = {}
    chosen_main: str | None = None
    for pop, mask in (("main", ~pc.is_dh), ("dh", pc.is_dh), ("all", np.ones(pc.n, bool))):  # all = 全部群的序列（擬合仍只用非 DH）；標題 = main
        if (mask & evm).sum() == 0:
            continue
        N, A = weekly_rates(y, week, mask, n_weeks)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.where(N > 0, A / N, np.nan)
        t = ev_weeks
        truth = A[t]
        fc: dict[str, np.ndarray] = {nm: v * N[t] for nm, v in simple_rate_forecasts(r, t).items()}
        # 隨機基準：訓練期（非 DH）平均比例、驗證期平均比例（常數比例 × 母體）
        trm = (split1 == 0) & mask
        fc["chance_train_rate"] = np.full(len(t), float(y[trm].mean())) * N[t]
        vm = (split1 == 1) & mask
        fc["chance_val_rate"] = np.full(len(t), float(y[vm].mean())) * N[t]
        sm_s = np.bincount(week[mask & evm], weights=static[mask & evm], minlength=n_weeks)
        sm_r = np.bincount(week[mask & evm], weights=rolling[mask & evm], minlength=n_weeks)
        fc["M4_sum_static"] = sm_s[t]
        fc["M4_sum_rolling_iso13"] = sm_r[t]
        simple = ["last_week", "mean_4w", "mean_13w", "mean_52w", "yoy_same_week", "yoy_scaled"]
        # 簡單規則的選擇：驗證期（val 階段 = 評估期本身）的 MAPE。test 階段另在驗證週上算一次
        if st.name == "val":
            sel_t = t
            sel_truth = truth
            sel_fc = {k: fc[k] for k in simple}
        else:
            sel_t = np.unique(week[(split1 == 1) & mask])
            sel_truth = A[sel_t]
            sel_fc = {k: v * N[sel_t] for k, v in simple_rate_forecasts(r, sel_t).items() if k in simple}
        sel_mape = {k: float(np.nanmean(np.abs(v - sel_truth) / sel_truth)) for k, v in sel_fc.items()}
        if chosen_main is None:
            chosen_main = min(sel_mape, key=sel_mape.get)  # 簡單規則只在 main 上選一次，DH 與 all 沿用（不用 DH 的資料選擇）
        chosen_rule = chosen_main
        bb = BlockBoot(t, P6_BLOCK, reps, seed=SEED + 11)
        met = {}
        for nm, v in fc.items():
            ae = np.abs(v - truth)
            met[nm] = {"mae": bb.mean(ae), "mape": bb.mean(ae / truth), "bias_pct": bb.mean((v - truth) / truth)}
        res: dict[str, Any] = {"weeks": [int(x) for x in t], "truth": [float(x) for x in truth], "forecasts": {k: [float(x) for x in v] for k, v in fc.items()},
                               "selection": {"metric": "驗證期 MAPE", "val_mape": sel_mape, "chosen_rule": chosen_rule}, "metrics": {k: {m: e.to_dict() for m, e in v.items()} for k, v in met.items()}, "comparisons": {}}
        for lab, a, b in (("rolling_vs_best_rule", chosen_rule, "M4_sum_rolling_iso13"), ("static_vs_best_rule", chosen_rule, "M4_sum_static"), ("rolling_vs_static", "M4_sum_static", "M4_sum_rolling_iso13"),
                          ("best_rule_vs_chance", "chance_val_rate", chosen_rule), ("rolling_vs_chance", "chance_val_rate", "M4_sum_rolling_iso13")):
            res["comparisons"][lab] = {"mae_gain": (met[a]["mae"] - met[b]["mae"]).to_dict(), "mape_gain": (met[a]["mape"] - met[b]["mape"]).to_dict(), "mape_gain_rel": rel_est(met[a]["mape"], met[b]["mape"]).to_dict()}
        c = res["comparisons"]["rolling_vs_best_rule"]
        c0 = res["comparisons"]["rolling_vs_chance"]
        res["verdict"] = {"interval_excludes_0": bool(c["mae_gain"]["lo"] > 0), "meets_rel_mape": bool(c["mape_gain_rel"]["value"] >= THRESH_P6["rel_mape"]), "beats_chance_constant_rate": bool(c0["mae_gain"]["lo"] > 0)}
        res["verdict"]["success"] = bool(all(res["verdict"].values()))
        if st.name != "test":
            res["note"] = "val 階段：靜態校準用週奇偶交叉擬合；滾動重校的視窗前段含訓練期列（GBM 樣本內）；chance_val_rate 用到評估期自己的比例（樣本內）。數字只用來檢查流程與選簡單規則"
        results_pop[pop] = res
        del bb
    out.update(results_pop)
    results["P6"] = out


# ---------------------------------------------------------------------------------------------
# 主程式
# ---------------------------------------------------------------------------------------------


def write(path: Path, results: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fm.rj(results), ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows 管線預設不是 UTF-8
    ap = argparse.ArgumentParser(description="FAR-Trans 階段 5A：階梯式比較（docs/far-trans-ladder.md）")
    ap.add_argument("--stage", choices=("val", "rehearse", "test"), default="val", help="val：只評估驗證期（預設）；rehearse：演練 test 階段的程式路徑（仍只評估驗證期）；test：評估 2022 測試期，需要 --confirm-final")
    ap.add_argument("--confirm-final", action="store_true", help="確認要跑測試期（事先登錄已 commit 之後才用）")
    ap.add_argument("--quick", action="store_true", help="10%% 面板、bootstrap 200 次；只能搭配 --stage val；輸出放在面板資料夾")
    ap.add_argument("--parts", default="t1,h,p4,ev,p3,p6", help="t1（含 h = 1）、h（多週期）、p4、ev（階段 4）、p3、p6（需要 t1）")
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--panel-dir", default=None)
    ap.add_argument("--raw-dir", default=str(fp.RAW_DIR))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.stage == "test" and (not args.confirm_final or args.quick):
        ap.error("--stage test 需要 --confirm-final，且不能搭配 --quick")
    st = Stage(args.stage)
    cfg = fp.Config()
    pdir = Path(args.panel_dir) if args.panel_dir else fp.OUT_DIR / ("quick" if args.quick else "")
    reps = args.reps or (200 if args.quick else 2000)
    if args.out:
        out_path = Path(args.out)
    elif st.name == "test":
        out_path = OUT_JSON
    else:
        out_path = (pdir / f"far_ladder_{'quick' if st.name == 'val' else st.name}.json") if args.quick else (VAL_DIR / f"far_ladder_{st.name}.json")
    parts = set(args.parts.split(","))
    t_start = time.time()
    extra = ["tenure_wk", "cum_bv_stock", "cum_bv_fund", "cum_bv_bond"]
    pc = PanelCtx(pdir, cfg, extra)
    results: dict[str, Any] = {"config": {"stage": st.name, "quick": args.quick, "bootstrap_reps": reps, "threads": THREADS, "top_q": list(TOPQ), "headline_q": HEAD_Q, "thresholds": {"binary": THRESH_BIN, "p3": THRESH_P3, "p6": THRESH_P6},
                                          "dh_seed": fh.DH_SEED, "dh_clusters": len(pc.dh_clusters), "fit_clusters": int(pc.panel.loc[pc.fit_ok, "cluster"].nunique()), "horizons": list(HORIZONS),
                                          "p4_keep_rule": [P4_MIN_ROWS, P4_MIN_CLUSTERS], "gbm_params": {k: v for k, v in fm.GBM_PARAMS.items() if k != "verbose"}}}
    base = None
    if parts & {"t1", "h", "p6"}:
        hs = HORIZONS if "h" in parts else ()
        base = run_t1_and_horizons(pc, st, reps, results, hs=hs)
        write(out_path, results)
    if "p4" in parts:
        run_p4(pc, st, pdir, reps, results)
        write(out_path, results)
    if "ev" in parts:
        run_events(pc, st, pdir, Path(args.raw_dir), reps, results)
        write(out_path, results)
    if "p3" in parts:
        run_p3(pc, st, Path(args.raw_dir), pdir, reps, results)
        write(out_path, results)
    if "p6" in parts and base:
        run_p6(pc, st, base, reps, results)
    results["config"]["runtime_seconds"] = round(time.time() - t_start)
    write(out_path, results)
    log(f"完成：{out_path}（{time.time() - t_start:.0f} 秒）")
    return 0


if __name__ == "__main__":
    sys.exit(main())

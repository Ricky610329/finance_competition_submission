"""FAR-Trans 階段 6 的延伸：聯合模型的 AutoML 式調參（Optuna TPE + Hyperband 剪枝），與 OTHER 閘的學習式結構候選。
設計與事先登錄：docs/far-joint-tune.md。只 import 階段 1 到 6 的程式（far_joint、far_next、far_ladder、far_models、far_panel），不修改 LOCKED 與既有結果。

第一步（驗證期與 2022 年以前的滾動季折，**不碰 2022 年與 DH**）：
    uv run --with optuna --with scikit-learn --with lightgbm --with pyarrow --with psutil python scripts/experiments/far_joint_tune.py --part anchor|search|bhalf|fullval|folds|figures [--stages S2,S4] [--quick]
第二步（2022 年主要與 DH，一次；要等指揮者的許可，需 --confirm-final，TUNED 不能是空的）：
    ... far_joint_tune.py --part test --confirm-final
    ... far_joint_tune.py --part rehearse [--quick]   # 走第二步的程式路徑，但評估期是驗證期（樣本內，數字無意義），不碰 DH 與 2022

不打 LLM、不連網。LightGBM 與 BLAS 執行緒合計上限 3（機器上還有別的工作）。
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # 必須在 import numpy 與 far_joint 之前；強制 3（far_joint 用 setdefault 5）
    os.environ[_v] = "3"

import argparse  # noqa: E402
import contextlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Callable, Iterator  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import far_joint as fj  # noqa: E402
import far_ladder as fl  # noqa: E402
import far_models as fm  # noqa: E402
import far_next as fn  # noqa: E402
import far_panel as fp  # noqa: E402

THREADS = 3
for _m in (fj, fl, fn):
    _m.THREADS = THREADS
fm.GBM_PARAMS["num_threads"] = THREADS

ROOT = fj.ROOT
TUNE_DIR = ROOT / "outputs" / "far_joint_tune"
OUT_VAL = ROOT / "docs" / "experiments" / "far_joint_tune_val.json"
OUT_TEST = ROOT / "docs" / "experiments" / "far_joint_tune.json"
FIG_DIR = ROOT / "docs" / "far-joint-tune"
PHASE6_JSON = ROOT / "docs" / "experiments" / "far_joint.json"
OPT_SEED = 20261120  # Optuna 取樣器的種子（每個階段 + 階段序號）
SPLIT_SEED = 20261121  # 驗證期分成 A、B 兩半（依群）的種子
REPS = 2000
QUICK_REPS = 200
STEP1_END = pd.Timestamp("2021-12-31")  # 第一步的任何遮罩、任何列的目標週結束日不得晚於這一天
TUNE_FOLDS = tuple(f"{y}Q{q}" for y in (2020, 2021) for q in (1, 2, 3, 4))  # 第一步的折：只到 2021Q4，不含 2022
CLEAN_FOLDS = TUNE_FOLDS[:6]  # 2020Q1 到 2021Q2：測試季不在調參用的驗證期（2021H2）裡
OVERLAP_FOLDS = TUNE_FOLDS[6:]  # 2021Q3、2021Q4：測試季就是調參用的驗證期，只當敏感度

# ---- 事先登錄的設定（文件第 4 到 6 節）-------------------------------------------------------
STAGES_TUNE = ("S1", "S2", "S3", "S4", "S5", "S6", "G")  # G = S3 的 OTHER 閘（結構候選 C2 的 GBM）
BUDGET: dict[str, int] = {"S1": 36, "S2": 100, "S3": 30, "S4": 100, "S5": 80, "S6": 100, "G": 80}  # 每個階段的試驗數（含第 0 號 = 近 LOCKED 的一組；依完整面板上 LOCKED 的單次訓練時間定：S1 34 秒、S3 88 秒、其餘 1 到 6 秒）
FIXED_LR = 0.05  # 固定學習率：學習率與棵數互相替代，放進搜尋會讓 Hyperband 以棵數剪枝時偏袒大學習率
STEP = 25  # 回報給剪枝器的間隔（棵）
PRUNER_MIN, PRUNER_MAX, PRUNER_ETA = 100, 1000, 3
HP_NAMES = ("num_leaves", "min_data_in_leaf", "feature_fraction", "bagging_fraction", "lambda_l2", "lambda_l1", "min_gain_to_split")
_COMMON = {"feature_fraction": (0.4, 1.0, False), "bagging_fraction": (0.5, 1.0, False), "lambda_l2": (0.1, 100.0, True), "lambda_l1": (1e-3, 10.0, True), "min_gain_to_split": (1e-3, 1.0, True)}
SPACE: dict[str, dict[str, tuple[float, float, bool]]] = {
    "S1": {"num_leaves": (15, 255, True), "min_data_in_leaf": (50, 3000, True), **_COMMON},
    "S2": {"num_leaves": (4, 127, True), "min_data_in_leaf": (10, 400, True), **_COMMON},
    "S3": {"num_leaves": (7, 127, True), "min_data_in_leaf": (20, 1000, True), **_COMMON},
    "S4": {"num_leaves": (4, 127, True), "min_data_in_leaf": (10, 400, True), **_COMMON},
    "S5": {"num_leaves": (4, 127, True), "min_data_in_leaf": (10, 600, True), **_COMMON},
    "S6": {"num_leaves": (4, 127, True), "min_data_in_leaf": (10, 400, True), **_COMMON},
    "G": {"num_leaves": (4, 63, True), "min_data_in_leaf": (10, 400, True), **_COMMON},
}
NEAR_LOCKED = {"S1": (63, 200), "S2": (63, 200), "S3": (31, 100), "S4": (63, 200), "S5": (63, 200), "S6": (63, 200), "G": (63, 200)}  # 第 0 號試驗的 (num_leaves, min_data_in_leaf)
INFEASIBLE_FRAC = 0.5  # 葉數 × 每葉最少列數 > 訓練列數 × 0.5 的格子：樹長不出那麼多葉，直接剪掉（不訓練）
THRESH_ADOPT = 0.0  # 採用規則：B 半的相對改善（LOCKED − 調參）區間下界 > 0
THRESH_H1 = 0.005  # 第二步 H1（只換超參數）：相對改善 ≥ 0.5%、區間下界 > 0
THRESH_H2 = 0.010  # 第二步 H2（超參數 + 學習式閘）：相對改善 ≥ 1.0%、區間下界 > 0
ROBUST_MAX_WORSE_FOLDS = 1

# 第一步結束時凍結的結果（採用規則的輸出）；第二步照這份執行，不重選。空 = 第二步拒絕執行。
# 格式：{"params": {階段: {超參數}}（只含採用的階段）, "gate_tier": "constant"|"rule"|"model"}
TUNED: dict[str, Any] = {
    "params": {  # 2026-11-20 凍結：B 半相對改善的區間下界 > 0 的階段（S4、S5、S6、OTHER 閘）；S1、S2、S3 未採用，維持 LOCKED 預設。數值取到小數 6 位（文件第 9 節）
        "S4": {"num_leaves": 28, "min_data_in_leaf": 33, "feature_fraction": 0.908564, "bagging_fraction": 0.935054, "lambda_l2": 0.891352, "lambda_l1": 4.95056, "min_gain_to_split": 0.066757},
        "S5": {"num_leaves": 36, "min_data_in_leaf": 108, "feature_fraction": 0.989599, "bagging_fraction": 0.724659, "lambda_l2": 20.187452, "lambda_l1": 2.021112, "min_gain_to_split": 0.002834},
        "S6": {"num_leaves": 14, "min_data_in_leaf": 43, "feature_fraction": 0.97964, "bagging_fraction": 0.911479, "lambda_l2": 6.094496, "lambda_l1": 0.001945, "min_gain_to_split": 0.821815},
        "G": {"num_leaves": 56, "min_data_in_leaf": 64, "feature_fraction": 0.651439, "bagging_fraction": 0.515464, "lambda_l2": 93.352345, "lambda_l1": 0.862343, "min_gain_to_split": 0.001783},
    },
    "gate_tier": "model",  # OTHER 閘：A 半（交叉擬合）model 0.5158 < rule 0.5322 < constant 0.7021；B 半 model 相對 constant 的區間下界 > 0
}

STEP2_FORBIDDEN_MSG = "第一步（驗證期與 2022 年以前的折）不得選到測試期、DH 或 2021-12-31 之後的列"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------
# 期間遮罩與防護
# ---------------------------------------------------------------------------------------------


def assert_step1(per: fj.Period, jd: Any) -> None:
    """第一步的所有遮罩：不得有測試期（split 2）、DH、或目標週結束日晚於 2021-12-31 的列。"""
    fj.check_period(per, jd, "val")
    for nm in ("train", "cal", "ev"):
        m = getattr(per, nm)
        if np.any(jd.is_dh[m]):
            raise AssertionError(f"{STEP2_FORBIDDEN_MSG}（{per.name}.{nm} 含 DH）")
        if np.any(jd.t_end[m] > STEP1_END):
            raise AssertionError(f"{STEP2_FORBIDDEN_MSG}（{per.name}.{nm} 超過 {STEP1_END.date()}）")


def period_tune(jd: Any) -> fj.Period:
    """驗證期（split 1，非 DH）：訓練 = split 0 非 DH；校準與評估 = split 1 非 DH；交叉擬合（與階段 6 的 val 階段相同）。"""
    base = fj.period_main(jd, "val")
    per = fj.Period("tune_val", base.train & ~jd.is_dh, base.cal & ~jd.is_dh, base.cal & ~jd.is_dh, True, STEP1_END)
    assert_step1(per, jd)
    return per


def period_fold_tune(jd: Any, test_q: str) -> fj.Period:
    """滾動季折（只到 2021Q4）：和 fj.period_fold 相同的規則（測試季 Q_k；校準 = Q_{k-1}；訓練 = 目標週結束日早於 Q_{k-1} 開始日），評估列不含 DH。"""
    if test_q not in TUNE_FOLDS:
        raise AssertionError(f"{STEP2_FORBIDDEN_MSG}：{test_q} 不在第一步的折 {TUNE_FOLDS[0]}–{TUNE_FOLDS[-1]}")
    qs, qe = fj.quarter_bounds(test_q)
    ps, pe = fj.quarter_bounds(fj.prev_quarter(test_q))
    tr = (jd.t_end < ps) & ~jd.is_dh
    ca = (jd.t_start >= ps) & (jd.t_end <= pe) & ~jd.is_dh
    ev = (jd.t_start >= qs) & (jd.t_end <= qe) & ~jd.is_dh
    per = fj.Period(f"tunefold_{test_q}", tr, ca, ev, False, min(qe, STEP1_END))
    assert_step1(per, jd)
    return per


def split_halves(cluster: np.ndarray, rows_mask: np.ndarray, seed: int = SPLIT_SEED) -> np.ndarray:
    """驗證列的群分成兩半：回傳長度 n 的布林（True = A 半，用來調參與早停；False = B 半，只用來檢查）。不在 rows_mask 的列一律 False。"""
    cl = np.unique(cluster[rows_mask])
    perm = np.random.default_rng(seed).permutation(cl)
    a = np.isin(cluster, perm[: len(cl) // 2])
    return a & rows_mask


# ---------------------------------------------------------------------------------------------
# 參數注入（階段 6 的程式讀模組全域變數；用有範圍的暫時替換，離開時一定還原）
# ---------------------------------------------------------------------------------------------


def stage_key(names: list[str], objective: str, num_class: int | None) -> str:
    """fm.fit_gbm 的呼叫對應到哪個階段（用特徵清單與目標區分；認不得就丟錯，不默默用預設值）。"""
    n = tuple(names)
    if num_class is None:
        if n == tuple(fj.S5_NAMES):
            return "S5"
        if n == tuple(fm.BEH):
            return "S1"
    elif num_class == 3 and n == tuple([*fm.BEH, *fp.OWN_HISTORY]):
        return "S2"
    elif num_class == 5 and n == tuple([*fm.BEH, *fl.AMT]):
        return "S4"
    elif num_class == 3 and n == tuple(fj.S5_NAMES):
        return "S6"
    elif num_class == 4 and n == tuple(fj.S3GATE_NAMES):
        return "G"
    raise KeyError(f"認不得的 GBM 呼叫：{objective}、num_class={num_class}、{len(n)} 個特徵")


def lgb_over(params: dict[str, Any]) -> dict[str, Any]:
    """調參結果 → LightGBM 參數（學習率固定、bagging_freq 沿用）。"""
    out = {k: v for k, v in params.items() if k in HP_NAMES}
    if "num_leaves" in out:
        out["num_leaves"] = int(out["num_leaves"])
    if "min_data_in_leaf" in out:
        out["min_data_in_leaf"] = int(out["min_data_in_leaf"])
    return out


@contextlib.contextmanager
def scoped_params(table: dict[str, dict[str, Any]]) -> Iterator[None]:
    """table = {階段: 超參數}。fm.fit_gbm 與 fn.fit_ranker 在這個範圍內依階段套用；空 table = 階段 6 的 LOCKED 預設。離開時還原。"""
    orig_gbm, orig_rank = fm.fit_gbm, fn.fit_ranker
    base_g, base_r = dict(fm.GBM_PARAMS), dict(fn.RANK_PARAMS)

    def gbm(X_tr, y_tr, X_va, y_va, names, objective="binary", num_class=None, w_tr=None, w_va=None):
        key = stage_key(names, objective, num_class)
        fm.GBM_PARAMS.update(lgb_over(table.get(key, {})))
        try:
            return orig_gbm(X_tr, y_tr, X_va, y_va, names, objective, num_class, w_tr, w_va)
        finally:
            fm.GBM_PARAMS.clear()
            fm.GBM_PARAMS.update(base_g)

    def ranker(*a, **k):
        fn.RANK_PARAMS.update(lgb_over(table.get("S3", {})))
        try:
            return orig_rank(*a, **k)
        finally:
            fn.RANK_PARAMS.clear()
            fn.RANK_PARAMS.update(base_r)

    fm.fit_gbm, fn.fit_ranker = gbm, ranker
    try:
        yield
    finally:
        fm.fit_gbm, fn.fit_ranker = orig_gbm, orig_rank
        fm.GBM_PARAMS.clear()
        fm.GBM_PARAMS.update(base_g)
        fn.RANK_PARAMS.clear()
        fn.RANK_PARAMS.update(base_r)


def train_booster(over: dict[str, Any], Xtr, ytr, Xva, yva, names: list[str], objective: str, num_class: int | None = None, group_tr=None, group_va=None,
                  trial: Any = None, ranker: bool = False) -> tuple[Any, int]:
    """與 fm.fit_gbm、fn.fit_ranker 相同的訓練設定（早停看 Xva），多了：超參數覆蓋、每 STEP 棵回報給 Optuna 的剪枝器。over = {} 時預測與原函式逐位相等（測試）。"""
    import lightgbm as lgb

    if ranker:
        params = {**fn.RANK_PARAMS, "objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [10], "verbose": -1, "num_threads": THREADS, "seed": fn.SEED, **over}
        rounds, patience, sign = fn.RANK_ROUNDS, fn.RANK_PATIENCE, -1.0
    else:
        params = {**fm.GBM_PARAMS, "objective": objective, **({"num_class": num_class, "metric": "multi_logloss"} if num_class else {"metric": "binary_logloss"}), **over}
        rounds, patience, sign = fm.GBM_ROUNDS, fm.GBM_PATIENCE, 1.0
    dtr = lgb.Dataset(Xtr, ytr, group=group_tr, feature_name=list(names), free_raw_data=True)
    dva = lgb.Dataset(Xva, yva, group=group_va, reference=dtr)
    cbs = []
    if trial is not None:
        import optuna

        def prune_cb(env):
            it = env.iteration + 1
            if it % STEP == 0 and env.evaluation_result_list:
                trial.report(float(env.evaluation_result_list[0][2]) * sign, it)
                if trial.should_prune():
                    raise optuna.TrialPruned()
        cbs.append(prune_cb)
    cbs.append(lgb.early_stopping(patience, verbose=False))
    b = lgb.train(params, dtr, rounds, valid_sets=[dva], callbacks=cbs)
    return b, b.best_iteration


# ---------------------------------------------------------------------------------------------
# 各階段的任務：訓練（可剪枝）與對驗證期 A、B 兩半的每事件負對數似然（和階段 6 同一把尺）
# ---------------------------------------------------------------------------------------------


class Task:
    stage: str
    n_train: int
    cluster_A: np.ndarray
    cluster_B: np.ndarray

    def fit(self, over: dict[str, Any], trial: Any = None) -> tuple[Any, int]:
        raise NotImplementedError

    def evaluate(self, bst: Any, it: int, halves: tuple[str, ...] = ("A", "B")) -> dict[str, np.ndarray]:
        """回傳 {半: 每事件的負對數似然}。A：校準量用週奇偶交叉擬合（和階段 6 的 val 階段相同）；B：校準量由整個 A 擬合（B 沒有進任何擬合）。"""
        raise NotImplementedError


class TabTask(Task):
    """S2、S4、S6：多類 GBM，每事件負對數似然 = −log floor_mix(P)[y]（沒有校準量，A、B 各自直接算）。"""

    def __init__(self, stage: str, names: list[str], K: int, Xtr, ytr, XA, yA, XB, yB, clA, clB):
        self.stage, self.names, self.K = stage, names, K
        self.Xtr, self.ytr, self.XA, self.yA, self.XB, self.yB = Xtr, ytr, XA, yA, XB, yB
        self.n_train, self.cluster_A, self.cluster_B = len(ytr), clA, clB

    def fit(self, over, trial=None):
        return train_booster(over, self.Xtr, self.ytr, self.XA, self.yA, self.names, "multiclass", self.K, trial=trial)

    def evaluate(self, bst, it, halves=("A", "B")):
        out = {}
        for h in halves:
            X, y = (self.XA, self.yA) if h == "A" else (self.XB, self.yB)
            P = fj.floor_mix(bst.predict(X, num_iteration=it).reshape(len(X), self.K))
            out[h] = fj.nll_rows(P, y)
        return out


def build_tab_tasks(jd: Any, p1: Any, per: fj.Period, isA: np.ndarray) -> dict[str, TabTask]:
    """S2、S4、S6 的資料，建法和 fj.run_conditional 完全相同（母體、特徵、S4 的區間邊界只由訓練期決定）。"""
    o = jd.out
    isB = per.cal & ~isA
    tasks: dict[str, TabTask] = {}

    def make(stage, names, K, pop, y, xfn):
        tr = np.flatnonzero(pop & per.train)
        va, vb = np.flatnonzero(pop & isA), np.flatnonzero(pop & isB)
        fj.feature_names_ok(names)
        tasks[stage] = TabTask(stage, names, K, xfn(tr), y[tr], xfn(va), y[va], xfn(vb), y[vb], jd.cluster[va], jd.cluster[vb])

    y2 = jd.y_class.astype(np.int64)
    make("S2", [*fm.BEH, *fp.OWN_HISTORY], 3, y2 >= 0, y2, lambda r: np.hstack([jd.beh[r], jd.own[r]]))
    tr_buy = o.has_buy & per.train
    edges = fj.amount_edges(np.log(o.buy_amt[tr_buy]))
    y4 = fj.amount_bin(o.buy_amt, edges).astype(np.int64)
    make("S4", [*fm.BEH, *fl.AMT], fj.S4_BINS, o.has_buy, y4, lambda r: np.hstack([jd.beh[r], jd.amt_feat[r]]))
    pop6 = jd.s6_bin >= 0
    y6 = jd.s6_bin.astype(np.int64)
    make("S6", fj.S5_NAMES, 3, pop6, y6, lambda r: np.hstack([jd.beh[r], fj.holding_feats(jd, p1, r, jd.prim_pos[r])]))
    return tasks


class S1Task(Task):
    """S1：二元 GBM（全部列）+ 等滲校準；每列負對數似然 = −s1_lp(校準後機率)。校準：A 週奇偶交叉擬合；B 由整個 A 擬合。"""

    stage = "S1"

    def __init__(self, jd: Any, per: fj.Period, isA: np.ndarray):
        self.jd, self.per, self.isA = jd, per, isA
        self.isB = per.cal & ~isA
        self.tr, self.va, self.vb = np.flatnonzero(per.train), np.flatnonzero(isA), np.flatnonzero(self.isB)
        self.names = list(fm.BEH)
        fj.feature_names_ok(self.names)
        self.n_train = len(self.tr)
        self.cluster_A, self.cluster_B = jd.cluster[self.va], jd.cluster[self.vb]

    def fit(self, over, trial=None):
        jd = self.jd
        return train_booster(over, jd.beh[self.tr], jd.y_trade[self.tr], jd.beh[self.va], jd.y_trade[self.va], self.names, "binary", trial=trial)

    def evaluate(self, bst, it, halves=("A", "B")):
        jd = self.jd
        raw = np.full(jd.n, np.nan)
        rows = np.concatenate([self.va, self.vb]) if "B" in halves else self.va
        raw[rows] = fl.chunked_predict(lambda ix: bst.predict(jd.beh[ix], num_iteration=it), rows)
        y = jd.y_trade
        out = {}
        if "A" in halves:
            p = fl.calibrate_eval(raw, y, jd.week, self.isA, self.isA, True)
            out["A"] = -fj.s1_lp(p, y[self.va])
        if "B" in halves:
            p = fl.calibrate_eval(raw, y, jd.week, self.isA, self.isB, False)
            out["B"] = -fj.s1_lp(p, y[self.vb])
        return out


class ChoiceTask(Task):
    """S3、S5：選項集型。分數 → softmax（溫度）+ 常數 OTHER 閘，用 fj.pair_stats 與 fj.choice_calibrate（階段 6 的函式）。
    scan_rows = A 半與 B 半的事件列（遞增）；cert = 選項集為空的列（S5 的 0 檔持股：機率 1，不參與校準）。"""

    def __init__(self, stage: str, scan_rows: np.ndarray, isA_scan: np.ndarray, week_s: np.ndarray, cat_s: np.ndarray, n_other_cats: int, K: int, cert: np.ndarray | None, cluster_s: np.ndarray):
        self.stage, self.scan_rows, self.isA_s = stage, scan_rows, isA_scan
        self.week_s, self.cat_s, self.n_oc, self.K = week_s, cat_s, n_other_cats, K
        self.cert = np.zeros(len(scan_rows), bool) if cert is None else cert
        self.posA, self.posB = np.flatnonzero(isA_scan), np.flatnonzero(~isA_scan)
        self.cluster_A, self.cluster_B = cluster_s[self.posA], cluster_s[self.posB]
        self.is_cal_nc_A = self.posA[~self.cert[self.posA]]

    def scores(self, bst: Any, it: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """回傳（u 對應單位的位置, truth, 分數）；由子類別提供。"""
        raise NotImplementedError

    def n_units(self) -> int:
        return len(self.scan_rows)

    def pair_stats(self, bst, it) -> dict[str, Any]:
        raise NotImplementedError

    def evaluate(self, bst, it, halves=("A", "B")):
        st = self.pair_stats(bst, it)
        kw = dict(st=st, week=self.week_s, cat_other=self.cat_s, bucket=None, n_other_cats=self.n_oc, K=self.K, n_buckets=1, rules=[], certain_other=self.cert)
        out = {}
        if "A" in halves:
            res = fj.choice_calibrate(cal_idx=self.is_cal_nc_A, ev_idx=self.posA, crossfit=True, **kw)
            out["A"] = -res["lp_model"]
        if "B" in halves:
            res = fj.choice_calibrate(cal_idx=self.is_cal_nc_A, ev_idx=self.posB, crossfit=False, **kw)
            out["B"] = -res["lp_model"]
        return out


class S5Task(ChoiceTask):
    stage = "S5"

    def __init__(self, jd: Any, p1: Any, per: fj.Period, isA: np.ndarray):
        sell = jd.out.has_sell
        isB = per.cal & ~isA
        tr_rows = np.flatnonzero(sell & per.train & (jd.n_hold >= 1))
        self.jd, self.p1 = jd, p1
        fj.feature_names_ok(fj.S5_NAMES)
        self.Xtr, self.ytr = self._pairset(tr_rows)
        rowsA = np.flatnonzero(sell & isA & (jd.n_hold >= 1))
        self.Xes, self.yes = self._pairset(rowsA)
        scan_rows = np.flatnonzero(sell & per.cal)
        cert = jd.n_hold[scan_rows] == 0
        nz = scan_rows[~cert]
        u, p = fj.s5_pairs(jd, nz)
        self.nz, self.u, self.truth = nz, u, p == jd.prim_pos[nz][u]
        self.Xscan = fj.s5_matrix(jd, p1, nz, u, p)
        self.cert_s = cert
        super().__init__("S5", scan_rows, isA[scan_rows], jd.week[scan_rows], np.zeros(len(scan_rows), np.int64), 1, fj.RANK_K["S5"], cert, jd.cluster[scan_rows])
        self.n_train = len(self.ytr)

    def _pairset(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """有結果在持倉裡的事件的（持股列 × 特徵、是不是賣出的那一檔）；和 fj.s5_stage 的 pairset 相同。"""
        jd = self.jd
        u, p = fj.s5_pairs(jd, rows)
        truth = p == jd.prim_pos[rows][u]
        hasp = np.bincount(u[truth], minlength=len(rows)) > 0
        keep = hasp[u]
        u, p, truth = u[keep], p[keep], truth[keep]
        return fj.s5_matrix(jd, self.p1, rows, u, p), truth.astype(np.int8)

    def fit(self, over, trial=None):
        return train_booster(over, self.Xtr, self.ytr, self.Xes, self.yes, fj.S5_NAMES, "binary", trial=trial)

    def pair_stats(self, bst, it):
        score = bst.predict(self.Xscan, num_iteration=it, raw_score=True)
        stn = fj.pair_stats(self.u, len(self.nz), self.truth, score, {})
        full: dict[str, Any] = {}
        for k, v in stn.items():
            arr = np.full((len(self.scan_rows),) + v.shape[1:], -1 if k.startswith("b_") else 0, dtype=v.dtype)
            arr[~self.cert_s] = v
            full[k] = arr
        return full


class S3Task(ChoiceTask):
    stage = "S3"

    def __init__(self, jd: Any, p1: Any, per: fj.Period, isA: np.ndarray, chunk: int = 2000):
        o = jd.out
        self.jd, self.p1 = jd, p1
        tr_rows = np.flatnonzero(o.has_buy & per.train)
        self.Xtr, self.ytr, self.gtr = fn.p1_train_set(p1, tr_rows, fj.N_BACK, "A", fj.SEED)
        rowsA = np.flatnonzero(o.has_buy & isA)
        self.Xes, self.yes, self.ges = fn.p1_train_set(p1, rowsA, fj.N_BACK, "A", fj.SEED + 1)
        scan_rows = np.flatnonzero(o.has_buy & per.cal)
        us, Xs, ts = [], [], []
        for c0 in range(0, len(scan_rows), chunk):
            sub = scan_rows[c0:c0 + chunk]
            u, a = p1.gen_pairs(sub, fj.N_BACK)
            if len(u) == 0:
                continue
            f = p1.features(sub, u, a)
            Xs.append(p1.matrix(f))
            us.append(u + c0)
            ts.append(p1.truth_flag(sub, u, a))
        self.u = np.concatenate(us) if us else np.zeros(0, np.int64)
        self.Xscan = np.concatenate(Xs) if Xs else np.zeros((0, len(fn.P1_FEATURES)), np.float32)
        self.truth = np.concatenate(ts) if ts else np.zeros(0, bool)
        cat_prim = np.where(o.has_buy, jd.cat_of[np.maximum(o.buy_prim, 0)], -1).astype(np.int64)
        super().__init__("S3", scan_rows, isA[scan_rows], jd.week[scan_rows], cat_prim[scan_rows], 3, fj.RANK_K["S3"], None, jd.cluster[scan_rows])
        self.n_train = len(self.ytr)

    def fit(self, over, trial=None):
        return train_booster(over, self.Xtr, self.ytr, self.Xes, self.yes, fn.P1_FEATURES, "lambdarank", group_tr=self.gtr, group_va=self.ges, trial=trial, ranker=True)

    def pair_stats(self, bst, it):
        s = bst.predict(self.Xscan, num_iteration=it)
        return fj.pair_stats(self.u, len(self.scan_rows), self.truth, s, {})


class GateTask(Task):
    """S3-gate 的 model 層：多類 GBM（階段 6 的特徵）+ 先驗位移校準（fj.shift_fit）。A：週奇偶交叉擬合；B：由整個 A 擬合。"""

    stage = "G"

    def __init__(self, jd: Any, p1: Any, per: fj.Period, isA: np.ndarray):
        self.jd = jd
        y, cand = fj.gate_labels(jd, p1)
        market = fj.gate_market(jd, y, jd.W)
        hb = np.flatnonzero(y >= 0)
        bm = np.full(jd.B.shape, -1, np.int8)
        bm[jd.cid[hb], jd.week[hb] + 1] = y[hb]
        counts = fj.own_counts(bm, 4, jd.cid, jd.week)
        self.y = y

        def xfn(r):
            w = jd.week[r]
            return np.hstack([jd.beh[r], counts[r], counts[r].sum(1, keepdims=True), cand[w], market[w]])
        fj.feature_names_ok(fj.S3GATE_NAMES)
        self.names = fj.S3GATE_NAMES
        self.counts = counts
        self.tr = np.flatnonzero((y >= 0) & per.train)
        self.va = np.flatnonzero((y >= 0) & isA)
        self.vb = np.flatnonzero((y >= 0) & per.cal & ~isA)
        self.Xtr, self.XA, self.XB = xfn(self.tr), xfn(self.va), xfn(self.vb)
        self.n_train = len(self.tr)
        self.cluster_A, self.cluster_B = jd.cluster[self.va], jd.cluster[self.vb]

    def fit(self, over, trial=None):
        return train_booster(over, self.Xtr, self.y[self.tr], self.XA, self.y[self.va], self.names, "multiclass", 4, trial=trial)

    def evaluate(self, bst, it, halves=("A", "B")):
        wA, wB = self.jd.week[self.va], self.jd.week[self.vb]
        yA, yB = self.y[self.va], self.y[self.vb]
        lA = np.log(fj.floor_mix(bst.predict(self.XA, num_iteration=it).reshape(-1, 4)))
        out = {}
        if "A" in halves:
            P = np.zeros_like(lA)
            for a in (0, 1):
                ev, cal = wA % 2 == a, wA % 2 != a
                b = fj.shift_fit(lA[cal], yA[cal]) if cal.any() else np.zeros(4)
                if ev.any():
                    P[ev] = fj.shift_apply(lA[ev], b)
            out["A"] = fj.nll_rows(fj.floor_mix(P), yA)
        if "B" in halves:
            lB = np.log(fj.floor_mix(bst.predict(self.XB, num_iteration=it).reshape(-1, 4)))
            b = fj.shift_fit(lA, yA)
            out["B"] = fj.nll_rows(fj.floor_mix(fj.shift_apply(lB, b)), yB)
        return out

    def reference_tiers(self) -> dict[str, dict[str, np.ndarray]]:
        """登錄的常數閘（constant）與規則閘（rule：自己的歷史往 A 的全體比例收縮，強度由 A 選）：A（交叉擬合）與 B（由整個 A 擬合）的每事件負對數似然。"""
        jd = self.jd
        yA, yB = self.y[self.va], self.y[self.vb]
        wA = jd.week[self.va]

        def const_p(y):  # noqa: F811
            q, sh = fj.other_gate(y > 0, y - 1, 3)
            return np.r_[1.0 - q, q * sh]

        def rule_P(cy, cc, ec, p0):
            nl = {a: float(fj.nll_rows(fj.dirichlet(cc, p0, a), cy).mean()) for a in fj.SHRINK_GRID}
            return fj.dirichlet(ec, p0, min(nl, key=nl.get))
        cA, cB = self.counts[self.va], self.counts[self.vb]
        out: dict[str, dict[str, np.ndarray]] = {"constant": {}, "rule": {}}
        Pc, Pr = np.zeros((len(yA), 4)), np.zeros((len(yA), 4))
        for a in (0, 1):
            ev, cal = wA % 2 == a, wA % 2 != a
            if not ev.any():
                continue
            p0 = const_p(yA[cal])
            Pc[ev] = np.tile(p0, (int(ev.sum()), 1))
            Pr[ev] = rule_P(yA[cal], cA[cal], cA[ev], p0)
        p0 = const_p(yA)
        out["constant"]["A"], out["rule"]["A"] = fj.nll_rows(fj.floor_mix(Pc), yA), fj.nll_rows(fj.floor_mix(Pr), yA)
        out["constant"]["B"] = fj.nll_rows(fj.floor_mix(np.tile(p0, (len(yB), 1))), yB)
        out["rule"]["B"] = fj.nll_rows(fj.floor_mix(rule_P(yA, cA, cB, p0)), yB)
        return out


# ---------------------------------------------------------------------------------------------
# Optuna 搜尋
# ---------------------------------------------------------------------------------------------


def sample_params(trial: Any, stage: str) -> dict[str, Any]:
    p: dict[str, Any] = {}
    for name, (lo, hi, lg) in SPACE[stage].items():
        if name in ("num_leaves", "min_data_in_leaf"):
            p[name] = trial.suggest_int(name, int(lo), int(hi), log=lg)
        else:
            p[name] = trial.suggest_float(name, lo, hi, log=lg)
    return p


def infeasible(p: dict[str, Any], n_train: int) -> bool:
    """葉數 × 每葉最少列數 > 訓練列數的一半：樹長不出那麼多葉（登錄的剪枝規則）。"""
    return float(p["num_leaves"]) * float(p["min_data_in_leaf"]) > INFEASIBLE_FRAC * n_train


def near_locked(stage: str) -> dict[str, Any]:
    nl, md = NEAR_LOCKED[stage]
    return {"num_leaves": nl, "min_data_in_leaf": md, "feature_fraction": 0.8, "bagging_fraction": 0.8, "lambda_l2": 10.0, "lambda_l1": SPACE[stage]["lambda_l1"][0], "min_gain_to_split": SPACE[stage]["min_gain_to_split"][0]}


def make_study(stage: str, storage: str | None) -> Any:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
    sampler = optuna.samplers.TPESampler(seed=OPT_SEED + STAGES_TUNE.index(stage), multivariate=True, n_startup_trials=12)
    pruner = optuna.pruners.HyperbandPruner(min_resource=PRUNER_MIN, max_resource=PRUNER_MAX if stage != "S3" else fn.RANK_ROUNDS, reduction_factor=PRUNER_ETA)
    return optuna.create_study(study_name=f"far_joint_tune_{stage}", storage=storage, load_if_exists=True, direction="minimize", sampler=sampler, pruner=pruner)


def sqlite_url(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    return "sqlite:///" + str(path).replace("\\", "/")


def run_study(task: Task, stage: str, n_trials: int, storage: str | None) -> Any:
    """跑到這個階段共 n_trials 個試驗（續跑：已完成的不重跑）。目標 = A 半的平均負對數似然（交叉擬合）。"""
    import optuna

    study = make_study(stage, storage)
    if len(study.trials) == 0:
        study.enqueue_trial(near_locked(stage))

    def objective(trial: Any) -> float:
        t0 = time.time()
        p = sample_params(trial, stage)
        if infeasible(p, task.n_train):
            trial.set_user_attr("infeasible", True)
            raise optuna.TrialPruned()
        bst, it = task.fit(lgb_over(p), trial)
        v = float(task.evaluate(bst, it, ("A",))["A"].mean())
        trial.set_user_attr("rounds", int(it))
        trial.set_user_attr("seconds", round(time.time() - t0, 1))
        return v

    todo = n_trials - len([t for t in study.trials if t.state.is_finished()])
    if todo > 0:
        study.optimize(objective, n_trials=todo, gc_after_trial=True)
    return study


def trials_table(study: Any) -> list[dict[str, Any]]:
    out = []
    for t in study.trials:
        out.append({"number": t.number, "state": t.state.name, "value": None if t.value is None else round(float(t.value), 6), "params": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in t.params.items()},
                    "rounds": t.user_attrs.get("rounds"), "seconds": t.user_attrs.get("seconds"), "infeasible": bool(t.user_attrs.get("infeasible", False)),
                    "last_step": max(t.intermediate_values) if t.intermediate_values else None})
    return out


def importance(study: Any) -> dict[str, Any]:
    """fANOVA 超參數重要性（只用 COMPLETE 的試驗，種子固定）；完成的試驗太少（< 15）就標記不可靠。"""
    import optuna
    from optuna.importance import FanovaImportanceEvaluator, get_param_importances

    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    out: dict[str, Any] = {"n_complete": len(done), "n_total": len(study.trials), "reliable": len(done) >= 15}
    if len(done) < 5:
        out["importance"] = None
        return out
    try:
        imp = get_param_importances(study, evaluator=FanovaImportanceEvaluator(seed=OPT_SEED), params=list(HP_NAMES))
        out["importance"] = {k: round(float(v), 5) for k, v in imp.items()}
    except Exception as e:  # noqa: BLE001
        out["importance"] = None
        out["error"] = repr(e)
    return out


def best_complete(study: Any) -> Any:
    import optuna

    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    return min(done, key=lambda t: t.value) if done else None


# ---------------------------------------------------------------------------------------------
# 比較、判定、採用規則
# ---------------------------------------------------------------------------------------------


def paired_rel(cluster: np.ndarray, base: np.ndarray, new: np.ndarray, reps: int) -> dict[str, Any]:
    """同一批事件的配對比較（群 bootstrap）：base − new（正值 = new 較好）與相對改善 (base − new) ÷ base。"""
    boot = fm.Boot(cluster, reps)
    eb, en = boot.mean(base), boot.mean(new)
    return {"base": fj.J(eb), "new": fj.J(en), "gain": fj.J(eb - en), "rel": fj.J(fl.rel_est(eb, en)), "n": int(len(base)), "clusters": int(len(np.unique(cluster)))}


def verdict_word(rel: dict[str, float], threshold: float) -> str:
    """四個判定詞（文件第 8 節）：區間含 0 一律 無法判定；上界 < 0 = 較差；下界 > 0 且點估計 ≥ 門檻 = 成功；下界 > 0 但點估計 < 門檻 = 未達門檻。"""
    lo, hi, v = rel["lo"], rel["hi"], rel["value"]
    if hi is not None and hi < 0:
        return "較差"
    if lo is not None and lo > 0:
        return "成功" if v >= threshold else "未達門檻"
    return "無法判定"


def adopt_rule(rel_B: dict[str, float]) -> bool:
    """採用規則（事先登錄）：B 半的相對改善（LOCKED − 調參）區間下界 > 0，才把這個階段的調參結果放進 TUNED；否則維持 LOCKED 預設。"""
    return rel_B["lo"] is not None and rel_B["lo"] > THRESH_ADOPT


def pick_gate_tier(nllA: dict[str, float]) -> str:
    """OTHER 閘層級只看 A 半（交叉擬合）的負對數似然，平手取較簡單者（constant < rule < model）。"""
    order = ("constant", "rule", "model")
    return min(order, key=lambda k: (round(nllA[k], 10), order.index(k)))


# ---------------------------------------------------------------------------------------------
# 資料與輸出
# ---------------------------------------------------------------------------------------------


def load_data(quick: bool) -> tuple[Any, Any]:
    pdir = fp.OUT_DIR / ("quick" if quick else "")
    jd = fj.JointData.load(pdir)
    p1 = fj.RowP1(jd.ctx, jd)
    return jd, p1


def out_path(quick: bool) -> Path:
    return (TUNE_DIR / "quick" / "far_joint_tune_val.json") if quick else OUT_VAL


def update_json(path: Path, key: str, value: Any) -> None:
    cur = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    cur[key] = value
    fj.write(path, cur)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def build_task(stage: str, jd: Any, p1: Any, per: fj.Period, isA: np.ndarray, cache: dict[str, Any]) -> Task:
    if stage in ("S2", "S4", "S6"):
        if "tab" not in cache:
            cache["tab"] = build_tab_tasks(jd, p1, per, isA)
        return cache["tab"][stage]
    return {"S1": lambda: S1Task(jd, per, isA), "S3": lambda: S3Task(jd, p1, per, isA), "S5": lambda: S5Task(jd, p1, per, isA), "G": lambda: GateTask(jd, p1, per, isA)}[stage]()


# ---------------------------------------------------------------------------------------------
# 部分 1：錨點（階段 6 的 LOCKED 在完整驗證期、階段 6 的程序重跑，應重現文件第 15 節的數字）
# ---------------------------------------------------------------------------------------------

PHASE6_VAL = {"S1": 0.1017, "S2": 0.763, "S3": 3.030, "S4": 1.306, "S5": 1.097, "S6": 0.681, "cond": 4.379}  # docs/far-joint 第 15.3、15.4 節（驗證期，main）


def part_anchor(jd: Any, p1: Any, quick: bool, reps: int) -> None:
    per = period_tune(jd)
    res: dict[str, Any] = {"phase6_reference": PHASE6_VAL, "note": "階段 6 的程序（早停與校準用整個驗證期、校準交叉擬合），非 DH；應重現 phase6_reference（容差：執行緒數不同）"}
    t1 = S1Task(jd, per, per.cal.copy())  # A = 整個驗證期（非 DH）、B 為空：S1 的訓練、早停、交叉擬合等滲校準與 fj.s1_stage 相同，但完全不碰 DH 的列
    bst, it = t1.fit({}, None)
    res["S1"] = round(float(t1.evaluate(bst, it, ("A",))["A"].mean()), 5)
    res["S1_rounds"] = int(it)
    with scoped_params({}):
        cond = fj.run_conditional(jd, p1, per, False, None)
    rows = np.flatnonzero(per.ev & (jd.y_trade == 1))
    for s in fj.STAGES[1:]:
        r = rows[~np.isnan(cond["lp"][s]["model"][rows])]
        res[s] = round(float(-cond["lp"][s]["model"][r].mean()), 5)
    cnd = fj.total_from_terms({s: cond["lp"][s]["model"][rows] for s in fj.STAGES[1:]})[0]
    res["cond"] = round(float(-cnd.mean()), 5)
    res["selected_this_run"] = cond["selected"]
    update_json(out_path(quick), "anchor", res)
    log(f"錨點：{res}")


# ---------------------------------------------------------------------------------------------
# 部分 2：搜尋（每個階段一個研究；續跑）
# ---------------------------------------------------------------------------------------------


def part_search(jd: Any, p1: Any, quick: bool, stages: tuple[str, ...], budget: dict[str, int], reps: int) -> None:
    per = period_tune(jd)
    isA = split_halves(jd.cluster, per.cal)
    log(f"驗證期分半：A {int(isA.sum()):,} 列、B {int((per.cal & ~isA).sum()):,} 列（依群）")
    cache: dict[str, Any] = {}
    path = out_path(quick)
    for stage in stages:
        t0 = time.time()
        log(f"[{stage}] 建任務")
        task = build_task(stage, jd, p1, per, isA, cache)
        log(f"[{stage}] 任務就緒：訓練列 {task.n_train:,}；{time.time() - t0:.0f} 秒")
        # 參考：LOCKED 預設在同一把尺上（A 半早停，A、B 的負對數似然）
        t1 = time.time()
        bst, it = task.fit({}, None)
        ev = task.evaluate(bst, it)
        ref = {"rounds": int(it), "seconds": round(time.time() - t1, 1), "nll_A": float(ev["A"].mean()), "nll_B": float(ev["B"].mean())}
        log(f"[{stage}] LOCKED 參考：A {ref['nll_A']:.5f}、B {ref['nll_B']:.5f}、{ref['rounds']} 棵、{ref['seconds']} 秒")
        storage = sqlite_url(TUNE_DIR / ("quick" if quick else "") / "optuna.db")
        study = run_study(task, stage, budget[stage], storage)
        best = best_complete(study)
        sec: dict[str, Any] = {"budget": budget[stage], "n_train": int(task.n_train), "locked_reference": ref, "trials": trials_table(study), "importance": importance(study),
                               "states": {s: int(sum(t.state.name == s for t in study.trials)) for s in ("COMPLETE", "PRUNED", "FAIL")},
                               "n_infeasible": int(sum(bool(t.user_attrs.get("infeasible")) for t in study.trials))}
        if best is not None:
            bst2, it2 = task.fit(lgb_over(best.params), None)
            evb = task.evaluate(bst2, it2)
            sec["best"] = {"trial": best.number, "params": best.params, "rounds": int(it2), "nll_A": float(evb["A"].mean()), "nll_B": float(evb["B"].mean()),
                           "B_vs_locked": paired_rel(task.cluster_B, ev["B"], evb["B"], reps), "A_vs_locked": paired_rel(task.cluster_A, ev["A"], evb["A"], reps)}
            sec["best"]["adopt"] = adopt_rule(sec["best"]["B_vs_locked"]["rel"])
            sec["best"]["verdict_B"] = verdict_word(sec["best"]["B_vs_locked"]["rel"], THRESH_ADOPT)
        update_json(path, f"search_{stage}", sec)
        log(f"[{stage}] 完成：{sec['states']}，最佳 A {best.value if best else None}；{time.time() - t0:.0f} 秒")
        del task


def part_gate_tiers(jd: Any, p1: Any, quick: bool, reps: int) -> None:
    """OTHER 閘的三層（登錄的常數、規則、學習式 model）在 A、B 半的負對數似然；層級只由 A 選。model 層用 G 研究的最佳參數（沒有就用預設）。"""
    per = period_tune(jd)
    isA = split_halves(jd.cluster, per.cal)
    task = GateTask(jd, p1, per, isA)
    ref = task.reference_tiers()
    cur = read_json(out_path(quick)).get("search_G", {})
    params = cur.get("best", {}).get("params") if cur.get("best", {}).get("adopt") else None
    bst, it = task.fit(lgb_over(params or {}), None)
    ev = task.evaluate(bst, it)
    tiers = {"constant": ref["constant"], "rule": ref["rule"], "model": ev}
    nllA = {k: float(v["A"].mean()) for k, v in tiers.items()}
    pick = pick_gate_tier(nllA)
    bst0, it0 = task.fit({}, None)
    ev0 = task.evaluate(bst0, it0)
    out: dict[str, Any] = {"rule": "層級只看 A 半（交叉擬合）的負對數似然，平手取較簡單者", "model_params": params or "LOCKED 預設", "picked_tier": pick, "nll_A": nllA, "nll_B": {k: float(v["B"].mean()) for k, v in tiers.items()},
                           "model_locked_default_nll": {"A": float(ev0["A"].mean()), "B": float(ev0["B"].mean())}, "rounds_model": int(it)}
    for k in ("rule", "model"):
        out[f"{k}_vs_constant_B"] = paired_rel(task.cluster_B, tiers["constant"]["B"], tiers[k]["B"], reps)
        out[f"{k}_vs_constant_A"] = paired_rel(task.cluster_A, tiers["constant"]["A"], tiers[k]["A"], reps)
    out["model_vs_rule_B"] = paired_rel(task.cluster_B, tiers["rule"]["B"], tiers["model"]["B"], reps)
    out["adopt_learned_gate"] = bool(pick != "constant" and adopt_rule(out[f"{pick}_vs_constant_B"]["rel"]))
    update_json(out_path(quick), "gate_tiers", out)
    log(f"OTHER 閘：{out['picked_tier']}、A {nllA}、採用 {out['adopt_learned_gate']}")


# ---------------------------------------------------------------------------------------------
# 部分 3：完整驗證期（階段 6 的程序：整個驗證期早停與校準；樣本內、有選擇偏誤；不是證據）
# ---------------------------------------------------------------------------------------------


def joint_nll(cond: dict[str, Any], rows: np.ndarray, tier: str) -> np.ndarray:
    return -fj.total_from_terms({s: cond["lp"][s][tier][rows] for s in fj.STAGES[1:]})[0]


def part_fullval(jd: Any, p1: Any, quick: bool, table: dict[str, dict[str, Any]], reps: int) -> None:
    per = period_tune(jd)
    with scoped_params({}):
        c0 = fj.run_conditional(jd, p1, per, False, None)
    with scoped_params(table):
        c1 = fj.run_conditional(jd, p1, per, False, None)
    rows = np.flatnonzero(per.ev & (jd.y_trade == 1))
    cl = jd.cluster[rows]
    out: dict[str, Any] = {"note": "階段 6 的程序（整個驗證期早停與校準；非 DH）。調參在這段上選，所以有選擇偏誤，數字不是證據", "params": table,
                           "joint_tuned_vs_locked": paired_rel(cl, joint_nll(c0, rows, "model"), joint_nll(c1, rows, "model"), reps),
                           "joint_tuned_vs_rule": paired_rel(cl, joint_nll(c0, rows, "L1"), joint_nll(c1, rows, "model"), reps),
                           "joint_locked_vs_rule": paired_rel(cl, joint_nll(c0, rows, "L1"), joint_nll(c0, rows, "model"), reps), "stages": {}}
    for s in fj.STAGES[1:]:
        r = rows[~np.isnan(c0["lp"][s]["model"][rows])]
        out["stages"][s] = {"tuned_vs_locked": paired_rel(jd.cluster[r], -c0["lp"][s]["model"][r], -c1["lp"][s]["model"][r], reps),
                            "rule_vs_tuned": paired_rel(jd.cluster[r], -c0["lp"][s]["L1"][r], -c1["lp"][s]["model"][r], reps)}
    update_json(out_path(quick), "fullval", out)
    log(f"完整驗證期：聯合 調參 vs LOCKED {out['joint_tuned_vs_locked']['rel']}")


# ---------------------------------------------------------------------------------------------
# 部分 4：2022 年以前的滾動季折
# ---------------------------------------------------------------------------------------------


def fold_arrays(jd: Any, p1: Any, q: str, table: dict[str, dict[str, Any]]) -> dict[str, np.ndarray]:
    per = period_fold_tune(jd, q)
    with scoped_params({}):
        c0 = fj.run_conditional(jd, p1, per, False, None)
    with scoped_params(table):
        c1 = fj.run_conditional(jd, p1, per, False, None)
    rows = np.flatnonzero(per.ev & (jd.y_trade == 1))
    arr: dict[str, np.ndarray] = {"cluster": jd.cluster[rows], "week": jd.week[rows], "locked": joint_nll(c0, rows, "model"), "tuned": joint_nll(c1, rows, "model"), "rule": joint_nll(c0, rows, "L1"), "L0": joint_nll(c0, rows, "L0")}
    for s in fj.STAGES[1:]:
        arr[f"locked_{s}"], arr[f"tuned_{s}"], arr[f"rule_{s}"] = -c0["lp"][s]["model"][rows], -c1["lp"][s]["model"][rows], -c0["lp"][s]["L1"][rows]
    arr["selected_locked"] = np.array([json.dumps(c0["selected"], sort_keys=True)])
    arr["selected_tuned"] = np.array([json.dumps(c1["selected"], sort_keys=True)])
    return arr


def fold_summary_row(a: dict[str, np.ndarray], reps: int) -> dict[str, Any]:
    cl = a["cluster"]
    d = {"rows": int(len(cl)), "clusters": int(len(np.unique(cl))), "tuned_vs_locked": paired_rel(cl, a["locked"], a["tuned"], reps), "tuned_vs_rule": paired_rel(cl, a["rule"], a["tuned"], reps),
         "locked_vs_rule": paired_rel(cl, a["rule"], a["locked"], reps), "stages": {}}
    for s in fj.STAGES[1:]:
        ok = ~np.isnan(a[f"locked_{s}"])
        if ok.any():
            d["stages"][s] = paired_rel(cl[ok], a[f"locked_{s}"][ok], a[f"tuned_{s}"][ok], reps)["rel"]
    d["verdict_tuned_vs_locked"] = verdict_word(d["tuned_vs_locked"]["rel"], THRESH_H1)
    return d


def pool(arrs: list[dict[str, np.ndarray]], reps: int) -> dict[str, Any]:
    cat = {k: np.concatenate([a[k] for a in arrs]) for k in arrs[0] if not k.startswith("selected")}
    row = fold_summary_row(cat, reps)
    row["folds"] = len(arrs)
    return row


def phase6_fold_check(per_fold: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """LOCKED 臂 = 階段 6 的折程序（每折各自選規則與模型、預設超參數）：應重現 docs/experiments/far_joint.json 裡 2020Q1–2021Q4 的相對改善（只讀這八個季）。"""
    if not PHASE6_JSON.exists():
        return {"status": "far_joint.json 不存在，未核對"}
    ref = {f["quarter"]: f["joint"]["model_vs_rule"]["rel"]["value"] for f in read_json(PHASE6_JSON).get("rolling_folds", {}).get("folds", []) if f["quarter"] in TUNE_FOLDS and "joint" in f}
    return {q: {"phase6": ref.get(q), "rerun": per_fold[q]["locked_vs_rule"]["rel"]["value"], "diff": None if ref.get(q) is None else round(per_fold[q]["locked_vs_rule"]["rel"]["value"] - ref[q], 6)} for q in per_fold}


def part_folds(jd: Any, p1: Any, quick: bool, table: dict[str, dict[str, Any]], reps: int, folds: tuple[str, ...]) -> None:
    arrs: dict[str, dict[str, np.ndarray]] = {}
    per_fold: dict[str, Any] = {}
    for q in folds:
        t0 = time.time()
        a = fold_arrays(jd, p1, q, table)
        arrs[q] = a
        per_fold[q] = fold_summary_row(a, reps)
        per_fold[q]["role"] = "clean" if q in CLEAN_FOLDS else "overlap_with_tuning_validation"
        per_fold[q]["seconds"] = round(time.time() - t0, 1)
        log(f"折 {q}：調參 vs LOCKED {per_fold[q]['tuned_vs_locked']['rel']}（{per_fold[q]['seconds']} 秒）")
    out: dict[str, Any] = {"params": table, "locked_arm": "階段 6 的折程序（每折各自選規則與模型、預設超參數）", "tuned_arm": "同一程序，超參數換成 TUNED（不在折內重調）", "per_fold": per_fold,
                           "repro_check_vs_phase6": phase6_fold_check(per_fold)}
    clean = [arrs[q] for q in folds if q in CLEAN_FOLDS]
    allf = [arrs[q] for q in folds]
    if clean:
        out["pooled_clean"] = pool(clean, reps)
    if allf:
        out["pooled_all"] = pool(allf, reps)
    worse = sum(per_fold[q]["verdict_tuned_vs_locked"] == "較差" for q in folds if q in CLEAN_FOLDS)
    better = sum(per_fold[q]["tuned_vs_locked"]["rel"]["lo"] is not None and per_fold[q]["tuned_vs_locked"]["rel"]["lo"] > 0 for q in folds if q in CLEAN_FOLDS)
    out["robust"] = {"rule": f"合併（{len(clean)} 個乾淨折）下界 > 0 且較差的折 ≤ {ROBUST_MAX_WORSE_FOLDS}", "n_clean_folds_worse": int(worse), "n_clean_folds_better": int(better),
                     "pooled_clean_verdict": out["pooled_clean"]["verdict_tuned_vs_locked"] if clean else None,
                     "robust": bool(clean and out["pooled_clean"]["tuned_vs_locked"]["rel"]["lo"] > 0 and worse <= ROBUST_MAX_WORSE_FOLDS)}
    update_json(out_path(quick), "folds", out)
    log(f"折：{out['robust']}")


# ---------------------------------------------------------------------------------------------
# 第二步：2022 年主要與 DH（一次；--confirm-final）。--part rehearse 走同一條路徑但評估期是驗證期、不含 DH、不碰 2022 年。
# ---------------------------------------------------------------------------------------------


def lp_with_gate(cond: dict[str, Any], gs: dict[str, Any], tier: str, n: int) -> dict[str, dict[str, np.ndarray]]:
    """S3 的閘項換成學習式閘（候選內的部分不變）；同 fj.gate_report 的組合方式。"""
    y, pr = gs["y"], gs["pred_rows"]
    loc = np.full(n, -1, np.int64)
    loc[pr] = np.arange(len(pr))
    bs = pr[y[pr] >= 0]
    glog = np.full(n, np.nan)
    glog[bs] = np.log(gs["P"][tier][loc[bs], y[bs]])
    inset = cond["in_cand"]
    lp3 = {"L0": cond["lp"]["S3"]["L0"]}
    for t in ("L1", "model"):
        within = np.minimum(np.where(inset, cond["lp"]["S3"][t] - cond["gate3"][t], 0.0), 0.0)
        lp3[t] = np.maximum(glog + within, math.log(fj.EPS_FLOOR))
    return {**cond["lp"], "S3": lp3}


def eval_joint(jd: Any, p1: Any, per: fj.Period, params: dict[str, Any], tier: str, reps: int, with_dh: bool) -> dict[str, Any]:
    """三條臂：LOCKED（預設超參數、常數閘）、TUNED（調參、常數閘 = H1）、TUNED + 學習式閘（= H2）；規則臂（常數閘與學習式閘）與 L0。main（與 DH）。"""
    table = params
    with scoped_params({}):
        c0 = fj.run_conditional(jd, p1, per, False, fj.LOCKED)
    with scoped_params(table):
        c1 = fj.run_conditional(jd, p1, per, False, fj.LOCKED)
        pr = np.flatnonzero(per.ev & jd.out.has_buy)
        gs = fj.gate_stage(jd, p1, per, pr, tier if tier != "constant" else None)
    lp_g = lp_with_gate(c1, gs, tier, jd.n)
    lp_g0 = lp_with_gate(c0, gs, tier, jd.n)  # 規則臂與 LOCKED 臂也換成同一個學習式閘（只換閘，不換超參數）
    res: dict[str, Any] = {}
    for pn, dh in (("main", False), ("dh", True)):
        if dh and not with_dh:
            continue
        rows = np.flatnonzero(per.ev & (jd.y_trade == 1) & (jd.is_dh == dh))
        cl = jd.cluster[rows]

        def nll(lp: dict[str, dict[str, np.ndarray]], t: str) -> np.ndarray:
            return -fj.total_from_terms({s: lp[s][t][rows] for s in fj.STAGES[1:]})[0]
        arms = {"locked": nll(c0["lp"], "model"), "rule": nll(c0["lp"], "L1"), "L0": nll(c0["lp"], "L0"), "tuned": nll(c1["lp"], "model"), "tuned_gate": nll(lp_g, "model"), "rule_gate": nll(lp_g, "L1"), "locked_gate": nll(lp_g0, "model")}
        boot = fm.Boot(cl, reps)
        est = {k: boot.mean(v) for k, v in arms.items()}

        def rel(a: str, b: str) -> dict[str, Any]:
            return {"gain": fj.J(est[a] - est[b]), "rel": fj.J(fl.rel_est(est[a], est[b]))}
        out = {"rows": int(len(rows)), "clusters": int(len(np.unique(cl))), "mean_nll_nats": {k: fj.J(e) for k, e in est.items()},
               "H1_tuned_vs_locked": rel("locked", "tuned"), "H2_tuned_gate_vs_locked": rel("locked", "tuned_gate"), "gate_only_locked_gate_vs_locked": rel("locked", "locked_gate"),
               "tuned_vs_rule": rel("rule", "tuned"), "tuned_gate_vs_rule_gate": rel("rule_gate", "tuned_gate"), "tuned_vs_L0": rel("L0", "tuned"), "locked_vs_rule_phase6_headline": rel("rule", "locked")}
        out["verdict"] = {"H1": verdict_word(out["H1_tuned_vs_locked"]["rel"], THRESH_H1), "H2": verdict_word(out["H2_tuned_gate_vs_locked"]["rel"], THRESH_H2),
                          "tuned_vs_rule_ge_2pct": verdict_word(out["tuned_vs_rule"]["rel"], fj.THRESH["rel_nll"])}
        out["stages"] = {}
        for s in fj.STAGES[1:]:
            r = rows[~np.isnan(c0["lp"][s]["model"][rows])]
            out["stages"][s] = paired_rel(jd.cluster[r], -c0["lp"][s]["model"][r], -c1["lp"][s]["model"][r], reps)["rel"]
        res[pn] = out
    res["gate_tier"] = tier
    res["selected"] = {"locked_arm": c0["selected"], "tuned_arm": c1["selected"]}
    return res


def part_test_like(jd: Any, p1: Any, quick: bool, reps: int, real_test: bool) -> dict[str, Any]:
    """real_test = True：2022 年（主要與 DH）。False（rehearse）：驗證期、不含 DH，樣本內。"""
    params = TUNED.get("params", {}) if TUNED else {}
    tier = TUNED.get("gate_tier", "constant") if TUNED else "constant"
    if real_test:
        per = fj.period_main(jd, "test")
    else:
        base = period_tune(jd)
        per = fj.Period("rehearse_val", base.train, base.cal, base.cal.copy(), False, STEP1_END)
        assert_step1(per, jd)
    res = eval_joint(jd, p1, per, params, tier, reps, with_dh=real_test)
    res["config"] = {"stage": "test" if real_test else "rehearse", "TUNED": TUNED, "thresholds": {"H1": THRESH_H1, "H2": THRESH_H2, "vs_rule": fj.THRESH["rel_nll"]}, "reps": reps, "quick": quick, "threads": THREADS}
    return res


# ---------------------------------------------------------------------------------------------
# 圖（自包含 SVG）
# ---------------------------------------------------------------------------------------------

STAGE_LABEL = {"S1": "S1 有沒有交易", "S2": "S2 買或賣", "S3": "S3 買哪一檔", "S4": "S4 買多少", "S5": "S5 賣哪一檔", "S6": "S6 賣幾成", "G": "S3 的 OTHER 閘"}
HP_LABEL = {"num_leaves": "葉數", "min_data_in_leaf": "每葉最少列", "feature_fraction": "特徵抽樣", "bagging_fraction": "列抽樣", "lambda_l2": "L2 正則", "lambda_l1": "L1 正則", "min_gain_to_split": "最小分裂增益"}
# 單一色相的循序色階（dataviz 參考調色盤的藍色 100 到 700；淺 = 接近 0）與文字色（照表面的主要文字色，不用序列色）
SEQ_BLUE = ("#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b")
INK, INK2, SURFACE, GRID, BAR = "#0b0b0b", "#52514e", "#fcfcfb", "#d9d8d3", "#2a78d6"


def svg_escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def seq_color(v: float, vmax: float) -> tuple[str, str]:
    """重要性 → （填色, 文字色）；色階依 vmax 線性映射到 13 階，深色底用白字。"""
    k = int(round(max(0.0, min(1.0, v / vmax if vmax > 0 else 0.0)) * (len(SEQ_BLUE) - 1)))
    return SEQ_BLUE[k], ("#ffffff" if k >= 7 else INK)


FOOT_STEP2_PENDING = "試驗預算與剪枝見 docs/far-joint-tune.md；表格版在文件的結果節。步 2（2022 年）尚未執行。"
FOOT_STEP2_DONE = "驗證期與 2022 年以前的折；2022 年的評估見報告表 5-18。"


def step2_done(path: Path | None = None) -> bool:
    """第二步（2022 年）的結果檔存在且有 main 結果，才算已執行；圖的註腳依這個寫，不寫死。"""
    path = OUT_TEST if path is None else path
    try:
        return "main" in json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False


def heatmap_svg(cur: dict[str, Any], stages: tuple[str, ...], hps: tuple[str, ...], labels: dict[str, str],
                step2: bool = False) -> str:
    """兩個面板的自包含 SVG：左 = 階段 × 超參數的 fANOVA 重要性（每列總和 1；列標註完成的試驗數）；右 = 驗證期 B 半相對 LOCKED 的負對數似然改善（點 + 95% 區間）。"""
    rows = []
    for s in stages:
        sec = cur.get(f"search_{s}", {})
        imp = (sec.get("importance") or {})
        best = sec.get("best") or {}
        rel = (best.get("B_vs_locked") or {}).get("rel")
        rows.append({"s": s, "imp": imp.get("importance"), "nc": imp.get("n_complete"), "nt": imp.get("n_total"), "reliable": imp.get("reliable"), "rel": rel, "adopt": best.get("adopt")})
    cw, ch, x0, y0 = 72, 30, 150, 78
    W1 = x0 + cw * len(hps)
    px0 = W1 + 70  # 右面板的繪圖區起點
    pw = 250
    H = y0 + ch * len(rows) + 70
    W = px0 + pw + 150
    vmax = max([v for r in rows if r["imp"] for v in r["imp"].values()] + [0.2])
    rels = [r["rel"] for r in rows if r["rel"] and r["s"] != "G"]  # 刻度只看 S1 到 S6；OTHER 閘的改善大一個量級，超出刻度的用箭頭與文字標示
    lo_all = min([r["lo"] for r in rels] + [0.0]) if rels else -0.01
    hi_all = max([r["hi"] for r in rels] + [0.0]) if rels else 0.01
    span = max(hi_all - lo_all, 1e-6)
    pad = 0.08 * span
    a, b = lo_all - pad, hi_all + pad

    def xp(v: float) -> float:
        return px0 + (v - a) / (b - a) * pw
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="各階段超參數重要性與驗證期相對 LOCKED 的改善" font-family="system-ui, -apple-system, \'Noto Sans TC\', \'Microsoft JhengHei\', sans-serif" font-size="12">',
         f'<rect width="{W}" height="{H}" fill="{SURFACE}"/>',
         f'<text x="16" y="24" font-size="15" font-weight="600" fill="{INK}">哪些超參數有影響？調參比 LOCKED 好多少？</text>',
         f'<text x="16" y="44" fill="{INK2}">左：階段 × 超參數的 fANOVA 重要性（每列總和 1，只用完成的試驗）。右：驗證期 B 半（沒進任何調參）負對數似然的相對改善與 95% 群 bootstrap 區間。</text>']
    # 左面板
    for j, h in enumerate(hps):
        o.append(f'<text x="{x0 + cw * j + cw / 2}" y="{y0 - 10}" text-anchor="middle" fill="{INK2}" font-size="11">{svg_escape(HP_LABEL.get(h, h))}</text>')
    for i, r in enumerate(rows):
        y = y0 + ch * i
        lab = labels.get(r["s"], r["s"])
        sub = f'完成 {r["nc"]}／{r["nt"]}' if r["nc"] is not None else "未跑"
        flag = "" if r["reliable"] or r["nc"] is None else "（少於 15，不可靠）"
        o.append(f'<text x="{x0 - 8}" y="{y + 13}" text-anchor="end" fill="{INK}">{svg_escape(lab)}</text>')
        o.append(f'<text x="{x0 - 8}" y="{y + 26}" text-anchor="end" fill="{INK2}" font-size="10">{svg_escape(sub + flag)}</text>')
        for j, h in enumerate(hps):
            v = (r["imp"] or {}).get(h)
            if v is None:
                o.append(f'<rect x="{x0 + cw * j + 1}" y="{y + 1}" width="{cw - 2}" height="{ch - 2}" rx="2" fill="none" stroke="{GRID}"/>')
                continue
            fill, tx = seq_color(v, vmax)
            o.append(f'<g><title>{svg_escape(lab)}／{svg_escape(HP_LABEL.get(h, h))}：重要性 {v:.3f}</title><rect x="{x0 + cw * j + 1}" y="{y + 1}" width="{cw - 2}" height="{ch - 2}" rx="2" fill="{fill}"/>'
                     f'<text x="{x0 + cw * j + cw / 2}" y="{y + ch / 2 + 4}" text-anchor="middle" fill="{tx}" font-size="11">{v:.2f}</text></g>')
    # 右面板
    o.append(f'<text x="{px0}" y="{y0 - 10}" fill="{INK2}" font-size="11">相對改善（正 = 調參較好）</text>')
    for tck in np.linspace(a, b, 5):
        o.append(f'<line x1="{xp(tck):.1f}" y1="{y0}" x2="{xp(tck):.1f}" y2="{y0 + ch * len(rows)}" stroke="{GRID}" stroke-width="0.5"/>')
        o.append(f'<text x="{xp(tck):.1f}" y="{y0 + ch * len(rows) + 16}" text-anchor="middle" fill="{INK2}" font-size="10">{tck * 100:.1f}%</text>')
    o.append(f'<line x1="{xp(0):.1f}" y1="{y0}" x2="{xp(0):.1f}" y2="{y0 + ch * len(rows)}" stroke="{INK2}" stroke-width="1"/>')
    for i, r in enumerate(rows):
        y = y0 + ch * i + ch / 2
        if not r["rel"]:
            o.append(f'<text x="{px0 + 4}" y="{y + 4}" fill="{INK2}" font-size="11">未跑</text>')
            continue
        v, lo, hi = r["rel"]["value"], r["rel"]["lo"], r["rel"]["hi"]
        clip = lambda z: min(max(z, a), b)  # noqa: E731
        out_of_range = v > b or v < a
        o.append(f'<g><title>{svg_escape(labels.get(r["s"], r["s"]))}：B 半相對改善 {v * 100:.2f}% [{lo * 100:.2f}, {hi * 100:.2f}]；{"採用" if r["adopt"] else "不採用（維持 LOCKED）"}</title>'
                 f'<line x1="{xp(clip(lo)):.1f}" y1="{y:.1f}" x2="{xp(clip(hi)):.1f}" y2="{y:.1f}" stroke="{BAR}" stroke-width="2"/>'
                 + (f'<path d="M{xp(b) - 9:.1f} {y - 5:.1f} L{xp(b):.1f} {y:.1f} L{xp(b) - 9:.1f} {y + 5:.1f} Z" fill="{BAR}"/>' if out_of_range else f'<circle cx="{xp(v):.1f}" cy="{y:.1f}" r="4.5" fill="{BAR}" stroke="{SURFACE}" stroke-width="2"/>')
                 + '</g>')
        o.append(f'<text x="{px0 + pw + 8}" y="{y + 4}" fill="{INK2}" font-size="10">{v * 100:+.2f}%　{"採用" if r["adopt"] else "不採用"}{"（超出刻度）" if out_of_range else ""}</text>')
    o.append(f'<text x="16" y="{H - 12}" fill="{INK2}" font-size="10">{FOOT_STEP2_DONE if step2 else FOOT_STEP2_PENDING}</text>')
    o.append("</svg>")
    return "\n".join(o)


def part_figures(quick: bool) -> None:
    cur = read_json(out_path(quick))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    (FIG_DIR / "importance_heatmap.svg").write_text(heatmap_svg(cur, STAGES_TUNE, HP_NAMES, STAGE_LABEL, step2=step2_done()), encoding="utf-8")
    log(f"圖：{FIG_DIR}")


# ---------------------------------------------------------------------------------------------
# 主程式
# ---------------------------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description="FAR-Trans 階段 6 延伸：AutoML 式調參（docs/far-joint-tune.md）")
    ap.add_argument("--part", required=True, choices=("anchor", "search", "gate", "fullval", "folds", "figures", "rehearse", "test"))
    ap.add_argument("--confirm-final", action="store_true")
    ap.add_argument("--quick", action="store_true", help="10%% 面板、bootstrap 200 次、每階段 4 個試驗；輸出在 outputs/far_joint_tune/quick/")
    ap.add_argument("--stages", default=",".join(STAGES_TUNE))
    ap.add_argument("--folds", default=",".join(TUNE_FOLDS))
    ap.add_argument("--reps", type=int, default=None)
    args = ap.parse_args()
    if args.part == "test":
        if not args.confirm_final or args.quick:
            ap.error("--part test 需要 --confirm-final，且不能搭配 --quick")
        if not TUNED:
            ap.error("--part test 前 TUNED 不能是空的（第一步結束時凍結）")
    if args.quick and args.part == "test":
        ap.error("--quick 不能搭配 --part test")
    reps = args.reps or (QUICK_REPS if args.quick else REPS)
    if args.part == "figures":
        part_figures(args.quick)
        return 0
    t_start = time.time()
    jd, p1 = load_data(args.quick)
    log(f"資料就緒（{time.time() - t_start:.0f} 秒）")
    stages = tuple(s for s in args.stages.split(",") if s)
    budget = {k: (4 if args.quick else v) for k, v in BUDGET.items()}
    table = TUNED.get("params", {}) if TUNED else {}
    if args.part in ("fullval", "folds") and not TUNED:  # 第一步內部（TUNED 尚未凍結）：從搜尋結果讀採用的階段
        table = adopted_from_json(args.quick)
    if args.part == "anchor":
        part_anchor(jd, p1, args.quick, reps)
    elif args.part == "search":
        part_search(jd, p1, args.quick, stages, budget, reps)
    elif args.part == "gate":
        part_gate_tiers(jd, p1, args.quick, reps)
    elif args.part == "fullval":
        part_fullval(jd, p1, args.quick, table, reps)
    elif args.part == "folds":
        folds = tuple(f for f in args.folds.split(",") if f)
        part_folds(jd, p1, args.quick, table, reps, folds)
    elif args.part == "rehearse":
        res = part_test_like(jd, p1, args.quick, reps, real_test=False)
        res["config"]["runtime_seconds"] = round(time.time() - t_start)
        fj.write(TUNE_DIR / ("quick" if args.quick else "") / "far_joint_tune_rehearse.json", res)
    elif args.part == "test":
        res = part_test_like(jd, p1, False, reps, real_test=True)
        res["config"]["runtime_seconds"] = round(time.time() - t_start)
        res["config"]["peak_memory_gb"] = fj.peak_memory_gb()
        tmp = TUNE_DIR / "far_joint_tune_test.tmp.json"
        fj.write(tmp, res)
        OUT_TEST.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(tmp), str(OUT_TEST))
        log(f"完成：{OUT_TEST}")
    log(f"全部完成（{time.time() - t_start:.0f} 秒）")
    return 0


def adopted_from_json(quick: bool) -> dict[str, dict[str, Any]]:
    """第一步：由搜尋結果組出採用的階段（採用規則）。"""
    cur = read_json(out_path(quick))
    out: dict[str, dict[str, Any]] = {}
    for s in STAGES_TUNE:
        b = cur.get(f"search_{s}", {}).get("best")
        if b and b.get("adopt"):
            out[s] = lgb_over(b["params"])
    return out


if __name__ == "__main__":
    sys.exit(main())

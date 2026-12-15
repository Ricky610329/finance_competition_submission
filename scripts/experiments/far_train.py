"""FAR-Trans 階段 6 延伸：訓練做法研究（事先登錄）。不調超參數，問「改訓練做法」能不能讓條件聯合對數似然更好。
設計與事先登錄：docs/far-train.md。只 import 階段 1 到 6 的程式與調參研究（far_joint、far_joint_tune、far_next、far_models、far_ladder、far_panel），不修改它們、LOCKED、計分器與選項集。

階段 A（寫設計、程式、測試；冒煙、基準重現與診斷；**不跑任何槓桿在完整資料上**）：
    uv run --with lightgbm --with scikit-learn --with pyarrow --with psutil python scripts/experiments/far_train.py --part smoke --quick
    ... far_train.py --part base      [--folds ...]   # BASE 八折（階段 6 折程序）+ 重現檢查 + 自己的管線（原始種子）逐列核對
    ... far_train.py --part seeds     [--folds ...]   # 種子 +1 到 +4（BASE 的訓練做法）
    ... far_train.py --part lc        [--folds ...]   # 學習曲線（訓練群抽 25%、50%；只有篩選折）
    ... far_train.py --part assemble                  # 讀快取 → docs/experiments/far_train_dev.json
階段 B（登錄文件 commit 之後才跑）：--part screen、--part confirm、--part recipe。
圖：... far_train.py --part figures                  # 只讀 far_train_dev.json 與 far_train.json → docs/far-train/levers.svg
2022 年（指揮者許可後最多一次）：--part test --confirm-final；--part rehearse（評估期 = 驗證期，只能搭配 --quick 或明確的 --recipe）。

不打 LLM、不連網。LightGBM 與 BLAS 執行緒上限 5。第一步與階段 B 的任何遮罩，目標週結束日都不得晚於 2021-12-31。
"""

from __future__ import annotations

import os

THREADS = 5
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # 必須在 import numpy 之前
    os.environ[_v] = str(THREADS)

import argparse  # noqa: E402
import bisect  # noqa: E402
import contextlib  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Callable, Iterator  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import far_joint as fj  # noqa: E402
import far_joint_tune as ft  # noqa: E402  （import 時把執行緒壓到 3，下面改回 5）
import far_ladder as fl  # noqa: E402
import far_models as fm  # noqa: E402
import far_next as fn  # noqa: E402
import far_panel as fp  # noqa: E402


def apply_threads(n: int = THREADS) -> None:
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = str(n)
    for m in (fj, fl, fn, ft):
        m.THREADS = n
    fm.GBM_PARAMS["num_threads"] = n


apply_threads()

ROOT = fj.ROOT
OUT_DIR = ROOT / "outputs" / "far_train"
OUT_DEV = ROOT / "docs" / "experiments" / "far_train_dev.json"
OUT_FINAL = ROOT / "docs" / "experiments" / "far_train.json"
PHASE6_JSON = ft.PHASE6_JSON

# ---- 事先登錄的設定（docs/far-train.md）-------------------------------------------------------
FOLDS: tuple[str, ...] = ft.TUNE_FOLDS  # 2020Q1 到 2021Q4 共 8 折
SCREEN_FOLDS: tuple[str, ...] = FOLDS[:4]  # 2020Q1–2020Q4
CONFIRM_FOLDS: tuple[str, ...] = FOLDS[4:]  # 2021Q1–2021Q4
SEED_OFFSETS = (0, 1, 2, 3, 4)  # 五個種子 = 原始種子與 +1 到 +4
LAST_ALLOWED = ft.STEP1_END  # 2021-12-31
REPS, QUICK_REPS = 2000, 200
REPRO_TOL = 5e-4  # BASE 在每折的「模型 vs 規則」相對改善，和 far_joint.json 的差上限（0.05 個百分點）
EQ_TOL = 1e-6  # 自己的管線（原始種子）與 BASE 的逐列對數機率差上限
LC_FRACS = (0.25, 0.5)
LC_SEED = 20261122
DIAG_SEED = 20261123
DIAG_TRAIN_UNITS = 6000  # 診斷：訓練列的完整候選集掃描只抽這麼多個單位
RECIPE_MIN_REL = 0.010  # 配方在確認折的合併相對改善門檻
BONF_ALPHA = 0.05
STAGES = fj.STAGES[1:]  # S2..S6
HESS_FLOOR = 1e-12
# M2（步驟 0 之後、槓桿結果之前）：自己的管線（含種子臂與所有槓桿臂）用延伸的溫度格點與棵數上限；fj 本身（BASE 錨點）不動
TEMPS_BASE = tuple(fj.TEMPS)  # 階段 6 的 9 格（0.0625 到 4，公比 64^(1/8)）
TEMPS_EXT = tuple(float(0.0625 * 64.0 ** (j / 8.0)) for j in range(-4, 13))  # 17 格：兩端各加 4 格、同一個公比（0.0078125 到 32）；原 9 格是第 4 到 12 格
ROUNDS_RANK, ROUNDS_GBM = 2000, 3000  # 棵數上限：S3 排名 2,000、其他 GBM 3,000；耐心值不變（fn.RANK_PATIENCE、fm.GBM_PATIENCE）
MAX_WORSE_FOLDS = 1
MIN_SEEDS_POSITIVE = 4  # M1：種子一致性 = 逐種子的合併相對改善至少 4／5 為正

# ---------------------------------------------------------------------------------------------
# 槓桿（Spec）：一個臂 = 一組訓練做法；一次只開一個，配方 = 全部採用的疊在一起
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Spec:
    seeds: tuple[int, ...] = (0,)  # 種子偏移；多個 = 種子平均（E）
    retrain: bool = False  # R：校準期併回訓練重訓（校準量沿用未重訓的模型）
    tau: float | None = None  # W：近期加權 exp(−Δ ÷ τ)
    last_weeks: int | None = None  # T：只用最近 k 個原點週訓練
    train_frac: float = 1.0  # 學習曲線（診斷，不是槓桿）：訓練群抽樣比例
    s3_obj: str = "lambdarank"  # O1：rank_xendcg；O2：softmax
    s5_obj: str = "binary"  # O3：softmax
    c1: bool = False  # C1：S4 以前面階段的實際結果為條件
    c2: bool = False  # C2：S5、S6 以 S2 的實際類別為條件
    feat_f: bool = False  # F：分買賣的近況特徵（S2、S4、S6）


LEVERS: dict[str, dict[str, Any]] = {
    "E": {"seeds": SEED_OFFSETS},
    "R": {"retrain": True},
    "W52": {"tau": 52.0},
    "W104": {"tau": 104.0},
    "T52": {"last_weeks": 52},
    "O1": {"s3_obj": "rank_xendcg"},
    "O2": {"s3_obj": "softmax"},
    "O3": {"s5_obj": "softmax"},
    "C1": {"c1": True},
    "C2": {"c2": True},
    "F": {"feat_f": True},
}
LEVER_ORDER = ("E", "R", "W52", "W104", "T52", "O1", "O2", "O3", "C1", "C2", "F")
FAMILIES = {"W": ("W52", "W104")}  # 同一族多個水準只帶最好的一個進確認
EXCLUSIVE = (("W52", "W104"), ("O1", "O2"))  # 配方裡不能同時出現的
LEVER_STAGES = {  # 改了哪些階段（其餘階段沿用 BASE 的逐列對數機率）
    "E": STAGES, "R": STAGES, "W52": STAGES, "W104": STAGES, "T52": STAGES,
    "O1": ("S3",), "O2": ("S3",), "O3": ("S5",), "C1": ("S4",), "C2": ("S5", "S6"), "F": ("S2", "S4", "S6"),
}


def spec_of(codes: list[str] | tuple[str, ...]) -> Spec:
    """槓桿代號 → Spec。互斥的代號丟錯；不認得的丟錯。"""
    kw: dict[str, Any] = {}
    for c in codes:
        if c not in LEVERS:
            raise KeyError(f"不認得的槓桿：{c}")
        for k, v in LEVERS[c].items():
            if k in kw and kw[k] != v:
                raise ValueError(f"槓桿 {c} 與已選的槓桿衝突（{k}）")
            kw[k] = v
    for a, b in EXCLUSIVE:
        if a in codes and b in codes:
            raise ValueError(f"{a} 與 {b} 互斥")
    return Spec(**kw)


def stage_fields(stage: str, spec: Spec) -> dict[str, Any]:
    """這個階段的結果由 Spec 的哪些欄位決定（其餘欄位不影響這個階段；快取與「沿用 BASE」的依據）。"""
    f: dict[str, Any] = {"seeds": spec.seeds, "retrain": spec.retrain, "tau": spec.tau, "last": spec.last_weeks, "frac": spec.train_frac}
    if stage == "S2":
        f["F"] = spec.feat_f
    elif stage == "S3":
        f["obj"] = spec.s3_obj
    elif stage == "S4":
        f.update({"F": spec.feat_f, "C1": spec.c1})
    elif stage == "S5":
        f.update({"obj": spec.s5_obj, "C2": spec.c2})
    elif stage == "S6":
        f.update({"F": spec.feat_f, "C2": spec.c2})
    else:
        raise KeyError(stage)
    return f


def stage_tag(stage: str, spec: Spec) -> str:
    """快取檔名用的可讀標籤；全部是預設值（= BASE 的訓練做法、原始種子）→ 'default'。"""
    d = stage_fields(stage, Spec())
    parts = []
    for k, v in stage_fields(stage, spec).items():
        if v != d[k]:
            parts.append(f"{k}-" + ("+".join(map(str, v)) if isinstance(v, tuple) else str(v)))
    return "_".join(parts) if parts else "default"


def affected_stages(spec: Spec) -> tuple[str, ...]:
    return tuple(s for s in STAGES if stage_tag(s, spec) != "default")


# ---------------------------------------------------------------------------------------------
# 防護：第一步與階段 B 的任何遮罩，目標週結束日不得晚於 2021-12-31，不含 DH
# ---------------------------------------------------------------------------------------------


def assert_phase_ab(per: fj.Period, jd: Any) -> None:
    ft.assert_step1(per, jd)


def assert_fit_masks(per: fj.Period, jd: Any) -> None:
    """2022 年的路徑：任何擬合用的遮罩（訓練、校準；R 的 訓練 ∪ 校準 也由這兩個組成）不得含測試期（split 2）、DH、或目標週結束日晚於 2021-12-31 的列。
    fj.check_period 在 stage = "test" 時不檢查任何東西，所以這裡另外擋；評估遮罩（ev）不檢查。"""
    for nm in ("train", "cal"):
        m = getattr(per, nm)
        if np.any(jd.split1[m] == 2):
            raise AssertionError(f"擬合遮罩不得含測試期（{per.name}.{nm}）")
        if np.any(jd.is_dh[m]):
            raise AssertionError(f"擬合遮罩不得含 DH（{per.name}.{nm}）")
        if np.any(jd.t_end[m] > LAST_ALLOWED):
            raise AssertionError(f"擬合遮罩不得超過 {LAST_ALLOWED.date()}（{per.name}.{nm}）")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


@contextlib.contextmanager
def ext_grid() -> Iterator[None]:
    """自己的管線在 S3、S5 的校準時用延伸的溫度格點（fj.TEMPS 的函式在呼叫時讀模組全域變數）；離開一定還原。BASE（fj.run_conditional）不在這個範圍內。"""
    orig = fj.TEMPS
    fj.TEMPS = TEMPS_EXT
    try:
        yield
    finally:
        fj.TEMPS = orig


# ---------------------------------------------------------------------------------------------
# 群內 softmax 交叉熵（條件 logit）：自訂 LightGBM 目標（O2、O3）
# ---------------------------------------------------------------------------------------------


def _group_index(sizes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sizes = np.asarray(sizes, np.int64)
    if len(sizes) and sizes.min() <= 0:
        raise ValueError("群的大小必須 ≥ 1")
    starts = np.r_[0, np.cumsum(sizes)[:-1]].astype(np.int64)
    return starts, np.repeat(np.arange(len(sizes)), sizes)


def softmax_group(scores: np.ndarray, sizes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """每群內的 softmax 機率、群的 logZ。回傳（p, logZ, 群編號, 群起點）。"""
    s = np.asarray(scores, np.float64)
    starts, gid = _group_index(sizes)
    m = np.maximum.reduceat(s, starts)
    e = np.exp(s - m[gid])
    Z = np.add.reduceat(e, starts)
    return e / Z[gid], m + np.log(Z), gid, starts


def softmax_ce_grad_hess(scores: np.ndarray, y: np.ndarray, sizes: np.ndarray, w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """群內 softmax 交叉熵 L = −Σ_群 Σ_i t_i log p_i（t = y 在群內正規化成機率）的梯度與 hessian。
    梯度 = p − t（單一正例時 = p − y）、hessian = p(1 − p)（下限 1e-12，避免單一選項的群出現 0）。沒有正例的群、只有一個選項的群梯度為 0。"""
    p, _logz, gid, starts = softmax_group(scores, sizes)
    y = np.asarray(y, np.float64)
    ysum = np.add.reduceat(y, starts)
    has = (ysum > 0)[gid]
    t = y / np.where(ysum > 0, ysum, 1.0)[gid]
    grad = np.where(has, p - t, 0.0)
    hess = np.maximum(np.where(has, p * (1.0 - p), 0.0), HESS_FLOOR)
    if w is not None:
        grad, hess = grad * w, hess * w
    return grad, hess


def softmax_group_nll(scores: np.ndarray, y: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """每群的負對數似然（沒有正例的群 = NaN）。"""
    _p, logz, gid, starts = softmax_group(scores, sizes)
    y = np.asarray(y, np.float64)
    ysum = np.add.reduceat(y, starts)
    t = y / np.where(ysum > 0, ysum, 1.0)[gid]
    nll = -np.add.reduceat(t * (np.asarray(scores, np.float64) - logz[gid]), starts)
    return np.where(ysum > 0, nll, np.nan)


def make_fobj(y: np.ndarray, sizes: np.ndarray, w: np.ndarray | None) -> Callable:
    def fobj(preds: np.ndarray, _ds: Any) -> tuple[np.ndarray, np.ndarray]:
        return softmax_ce_grad_hess(preds, y, sizes, w)
    return fobj


def make_feval(y: np.ndarray, sizes: np.ndarray) -> Callable:
    def feval(preds: np.ndarray, _ds: Any) -> tuple[str, float, bool]:
        return "softmax_nll", float(np.nanmean(softmax_group_nll(preds, y, sizes))), False
    return feval


# ---------------------------------------------------------------------------------------------
# 近期加權、視窗、重訓棵數
# ---------------------------------------------------------------------------------------------


def recency_weights(origin_week: np.ndarray, t_last: int, tau: float) -> np.ndarray:
    """訓練列權重 = exp(−Δ ÷ τ)，Δ = 訓練期最後一個原點週 − 該列的原點週（≥ 0）。"""
    delta = np.maximum(float(t_last) - np.asarray(origin_week, np.float64), 0.0)
    return np.exp(-delta / float(tau))


def last_weeks_mask(origin_week: np.ndarray, t_last: int, k: int) -> np.ndarray:
    """只留最後 k 個原點週（t_last − k + 1 到 t_last）。"""
    w = np.asarray(origin_week)
    return (w > (int(t_last) - int(k))) & (w <= int(t_last))


def retrain_rounds(best_iter: int, n_train: int, n_cal: int) -> int:
    """重訓棵數 = round(r × (n_訓練 + n_校準) ÷ n_訓練)，至少 1。"""
    return max(1, int(round(best_iter * (n_train + n_cal) / max(n_train, 1))))


def subset_clusters(clusters: np.ndarray, frac: float, seed: int = LC_SEED) -> np.ndarray:
    """學習曲線：以群為單位抽 frac 比例（種子固定；較小的比例是較大比例的子集）。回傳被抽中的群編號。"""
    uniq = np.unique(clusters)
    perm = np.random.default_rng(seed).permutation(uniq)
    return np.sort(perm[: max(1, int(round(frac * len(uniq))))])


# ---------------------------------------------------------------------------------------------
# 模型訓練（和 fm.fit_gbm、fn.fit_ranker 相同的設定；多了：權重、種子、目標、重訓）
# ---------------------------------------------------------------------------------------------


@dataclass
class Data:
    Xtr: np.ndarray
    ytr: np.ndarray
    Xva: np.ndarray
    yva: np.ndarray
    names: list[str]
    w_tr: np.ndarray | None = None
    gtr: np.ndarray | None = None  # 群大小（排名與 softmax 用）
    gva: np.ndarray | None = None
    num_class: int | None = None


KINDS = ("multi", "binary", "lambdarank", "rank_xendcg", "softmax_rank", "softmax_gbm")
RANK_KINDS = ("lambdarank", "rank_xendcg", "softmax_rank")
GROUPED_KINDS = ("lambdarank", "rank_xendcg")  # 把群大小交給 LightGBM 的 Dataset（softmax 的群由自訂目標自己管）


def _base_params(kind: str) -> tuple[dict[str, Any], int, int]:
    if kind in RANK_KINDS:
        return {**fn.RANK_PARAMS, "verbose": -1, "num_threads": fn.THREADS}, ROUNDS_RANK, fn.RANK_PATIENCE
    return dict(fm.GBM_PARAMS), ROUNDS_GBM, fm.GBM_PATIENCE


def train_one(kind: str, d: Data, seed: int, retrain: bool = False) -> dict[str, Any]:
    """訓練一個模型（早停看 d.Xva）。retrain = True 時另外用 訓練 ∪ 校準 重訓（棵數 = round(r × (n_訓練 + n_校準) ÷ n_訓練)）。
    回傳 {"orig": (booster, 最佳棵數), "new": (booster, 棵數)（沒有重訓時 = orig）, "n_tr", "n_va"}。預設設定與 fm.fit_gbm、fn.fit_ranker 逐位相等（測試）。"""
    import lightgbm as lgb

    if kind not in KINDS:
        raise KeyError(kind)
    base, rounds, patience = _base_params(kind)
    params = {**base, "seed": int(seed)}
    softmax = kind.startswith("softmax")
    feval = None
    if kind == "multi":
        params.update(objective="multiclass", num_class=d.num_class, metric="multi_logloss")
    elif kind == "binary":
        params.update(objective="binary", metric="binary_logloss")
    elif kind in GROUPED_KINDS:
        params.update(objective=kind, metric="ndcg", ndcg_eval_at=[10])
    else:
        params.update(metric="None")
        feval = make_feval(d.yva, d.gva)
    grouped = kind in GROUPED_KINDS
    p = dict(params)
    if softmax:
        p["objective"] = make_fobj(d.ytr, d.gtr, d.w_tr)
    dtr = lgb.Dataset(d.Xtr, d.ytr, weight=d.w_tr, group=d.gtr if grouped else None, feature_name=list(d.names), free_raw_data=True)
    dva = lgb.Dataset(d.Xva, d.yva, group=d.gva if grouped else None, reference=dtr)
    b = lgb.train(p, dtr, rounds, valid_sets=[dva], feval=feval, callbacks=[lgb.early_stopping(patience, verbose=False)])
    it = int(b.best_iteration)
    out: dict[str, Any] = {"orig": (b, it), "new": (b, it), "n_tr": int(len(d.ytr)), "n_va": int(len(d.yva))}
    if retrain:
        r2 = retrain_rounds(it, len(d.ytr), len(d.yva))
        X2, y2 = np.concatenate([d.Xtr, d.Xva]), np.concatenate([d.ytr, d.yva])
        w2 = None if d.w_tr is None else np.concatenate([d.w_tr, np.ones(len(d.yva))])  # 校準期不加權（權重 1）
        g2 = None if d.gtr is None else np.concatenate([d.gtr, d.gva])
        p2 = dict(params)
        if softmax:
            p2["objective"] = make_fobj(y2, g2, w2)
        dtr2 = lgb.Dataset(X2, y2, weight=w2, group=g2 if grouped else None, feature_name=list(d.names), free_raw_data=True)
        out["new"] = (lgb.train(p2, dtr2, r2), r2)
    return out


class Scorer:
    """一個或多個（booster, 棵數）的平均：表格階段平均機率，S3／S5 平均原始分數。單一成員時與該 booster 的 predict 逐位相等。"""

    def __init__(self, members: list[tuple[Any, int]]):
        if not members:
            raise ValueError("Scorer 至少要有一個成員")
        self.members = members

    def predict(self, X: np.ndarray, num_iteration: int | None = None, raw_score: bool = False) -> np.ndarray:
        outs = [b.predict(X, num_iteration=it, raw_score=raw_score) for b, it in self.members]
        return outs[0] if len(outs) == 1 else np.mean(outs, axis=0)


def mean_rounds(members: list[tuple[Any, int]]) -> int:
    return int(round(float(np.mean([it for _b, it in members]))))


# ---------------------------------------------------------------------------------------------
# 表格階段（S2、S4、S6）：用暫時替換 fm.fit_gbm 的方式套用訓練做法，離開一定還原
# ---------------------------------------------------------------------------------------------


@contextlib.contextmanager
def patched_tab_fit(spec: Spec, cap: dict[str, Any], week_tr: np.ndarray | None, t_last: int | None, diag: bool = False) -> Iterator[None]:
    """fj.tab_stage 內只有 L3 用 fm.fit_gbm。在這個範圍內換成依 spec 訓練的版本（種子平均、重訓、近期加權）；cap 收集棵數與診斷。"""
    orig = fm.fit_gbm

    def fit(X_tr, y_tr, X_va, y_va, names, objective="binary", num_class=None, w_tr=None, w_va=None):
        if objective != "multiclass":
            raise AssertionError("patched_tab_fit 只處理表格階段的多類 GBM")
        w = None
        if spec.tau is not None:
            if week_tr is None or t_last is None or len(week_tr) != len(y_tr):
                raise AssertionError("近期加權需要與訓練列對齊的原點週")
            w = recency_weights(week_tr, t_last, spec.tau)
        origs, news, results = [], [], []
        for k in spec.seeds:
            r = train_one("multi", Data(X_tr, y_tr, X_va, y_va, list(names), w, None, None, num_class), fm.SEED + k, spec.retrain)
            origs.append(r["orig"])
            news.append(r["new"])
            results.append(r)
        cap["rounds"] = [m[1] for m in origs]
        cap["rounds_new"] = [m[1] for m in news]
        if diag:
            b0, it0 = origs[0]
            ytr = np.asarray(y_tr)
            ntr = min(len(ytr), 80_000)
            ix = np.random.default_rng(DIAG_SEED).choice(len(ytr), ntr, replace=False) if ntr < len(ytr) else np.arange(len(ytr))
            Ptr = fj.floor_mix(b0.predict(X_tr[ix], num_iteration=it0).reshape(len(ix), num_class))
            Pva = fj.floor_mix(b0.predict(X_va, num_iteration=it0).reshape(len(X_va), num_class))
            cap["train_nll"] = float(fj.nll_rows(Ptr, ytr[ix]).mean())
            cap["cal_nll"] = float(fj.nll_rows(Pva, np.asarray(y_va)).mean())
        return Scorer(news), mean_rounds(news)

    fm.fit_gbm = fit
    try:
        yield
    finally:
        fm.fit_gbm = orig


# ---------------------------------------------------------------------------------------------
# 特徵：F（分買賣的近況）、C1（S4 的條件特徵）、C2（S5、S6 的條件旗標）
# ---------------------------------------------------------------------------------------------

F_NAMES = ["f_wks_buy", "f_wks_sell", "f_last_type", "f_nbuy13", "f_nsell13", "f_last_buy_amt", "f_last_sell_amt"]
C1_NAMES = ["c1_s2_both", "c1_s3_cat", "c1_in_cand", "c1_nbuy_asset", "c1_cat_median_amt"]
C1_HISTORY = ("c1_nbuy_asset", "c1_cat_median_amt")  # 到第 t 週為止的歷史（防偷看測試的對象）；其餘三個是前面階段的實際結果（目標週）
C2_NAMES = ["c2_s2_both"]


def tx_arrays(tx: pd.DataFrame, customers: pd.DataFrame, isins: list[str], cat_of: np.ndarray, cfg: fp.Config) -> dict[str, np.ndarray]:
    """原始交易（load_raw 格式）→ 與面板對齊的陣列（客戶編號、週、買賣、類別、金額）；排除期初載入（cfg.open_date）。"""
    t = tx[tx["customerID"].isin(customers["customerID"])].copy()
    t["date"] = pd.to_datetime(t["date"]).dt.normalize()
    t = t[t["date"] != cfg.open_date]
    cmap = pd.Series(customers["cid"].to_numpy(), index=customers["customerID"])
    imap = pd.Series(np.arange(len(isins)), index=isins)
    isin = imap[t["ISIN"]].to_numpy().astype(np.int64)
    return {"cid": cmap[t["customerID"]].to_numpy().astype(np.int64), "week": fp.week_of(t["date"], cfg.start).astype(np.int64), "buy": (t["transactionType"] == "Buy").to_numpy(),
            "cat": cat_of[isin].astype(np.int64), "value": t["totalValue"].to_numpy(np.float64)}


def side_matrix(ta: dict[str, np.ndarray], n_cust: int, n_weeks: int, buy: bool) -> np.ndarray:
    """(客戶, 週) 的買進（或賣出）總金額；和 fl.weekly_buy_matrix 同一個規則（排除期初載入，週超出範圍的不算）。"""
    m = (ta["buy"] == buy) & (ta["week"] >= 0) & (ta["week"] < n_weeks)
    flat = ta["cid"][m] * n_weeks + ta["week"][m]
    return np.bincount(flat, weights=ta["value"][m], minlength=n_cust * n_weeks).reshape(n_cust, n_weeks)


class Hist:
    """F 的近況特徵：由（客戶, 週）的買進／賣出金額矩陣建出；第 t 週的特徵只用到第 0 到 t 週的欄（不含目標週 t+1）。"""

    def __init__(self, B: np.ndarray, S: np.ndarray):
        self.B, self.S = B, S
        C, W = B.shape
        ar = np.arange(W)[None, :]
        hb, hs = B > 0, S > 0
        self.last_b = np.maximum.accumulate(np.where(hb, ar, -1), axis=1).astype(np.int16)
        self.last_s = np.maximum.accumulate(np.where(hs, ar, -1), axis=1).astype(np.int16)
        self.cs_b = np.concatenate([np.zeros((C, 1), np.int16), np.cumsum(hb, axis=1, dtype=np.int16)], axis=1)
        self.cs_s = np.concatenate([np.zeros((C, 1), np.int16), np.cumsum(hs, axis=1, dtype=np.int16)], axis=1)

    def features(self, cid: np.ndarray, t: np.ndarray) -> np.ndarray:
        """(n, 7)：距上次買進週數、距上次賣出週數、上次交易的類型（1 買、2 賣、3 同週都有；沒有 = NaN）、近 13 週有買進的週數、有賣出的週數、上次買進金額 log、上次賣出金額 log。"""
        cid, t = np.asarray(cid, np.int64), np.asarray(t, np.int64)
        lb, ls = self.last_b[cid, t].astype(np.int64), self.last_s[cid, t].astype(np.int64)
        lo = np.maximum(t - 12, 0)
        wb = np.where(lb >= 0, t - lb, np.nan)
        ws = np.where(ls >= 0, t - ls, np.nan)
        typ = np.where((lb < 0) & (ls < 0), np.nan, np.where(lb > ls, 1.0, np.where(ls > lb, 2.0, 3.0)))
        nb = (self.cs_b[cid, t + 1] - self.cs_b[cid, lo]).astype(np.float64)
        ns = (self.cs_s[cid, t + 1] - self.cs_s[cid, lo]).astype(np.float64)
        ab = np.where(lb >= 0, np.log(np.maximum(self.B[cid, np.maximum(lb, 0)], 1e-9)), np.nan)
        asell = np.where(ls >= 0, np.log(np.maximum(self.S[cid, np.maximum(ls, 0)], 1e-9)), np.nan)
        return np.column_stack([wb, ws, typ, nb, ns, ab, asell]).astype(np.float32)


class CatMedian:
    """(客戶, 類別) 到第 t 週為止（含）所有買進交易的 log 金額的中位數（沒有 = NaN）。"""

    def __init__(self, cid: np.ndarray, cat: np.ndarray, week: np.ndarray, value: np.ndarray, n_weeks: int):
        self.W = int(n_weeks)
        g = np.asarray(cid, np.int64) * 3 + np.clip(np.asarray(cat, np.int64), 0, 2)
        o = np.lexsort((np.asarray(week), g))
        g, wk, lv = g[o], np.asarray(week, np.int64)[o], np.log(np.maximum(np.asarray(value, np.float64)[o], 1e-9))
        med = np.empty(len(g))
        if len(g):
            starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
            ends = np.r_[starts[1:], len(g)]
            for s, e in zip(starts, ends):
                buf: list[float] = []
                for i in range(s, e):
                    bisect.insort(buf, float(lv[i]))
                    k = len(buf)
                    med[i] = buf[k // 2] if k % 2 else 0.5 * (buf[k // 2 - 1] + buf[k // 2])
        self.key, self.g, self.med = g * self.W + wk, g, med

    def query(self, cid: np.ndarray, cat: np.ndarray, t: np.ndarray) -> np.ndarray:
        gq = np.asarray(cid, np.int64) * 3 + np.clip(np.asarray(cat, np.int64), 0, 2)
        if len(self.key) == 0:
            return np.full(len(gq), np.nan)
        i = np.searchsorted(self.key, gq * self.W + np.asarray(t, np.int64), side="right") - 1
        ic = np.maximum(i, 0)
        ok = (i >= 0) & (self.g[ic] == gq)
        return np.where(ok, self.med[ic], np.nan)


def c1_features(cid: np.ndarray, t: np.ndarray, buy_asset: np.ndarray, y_class: np.ndarray, cat_of: np.ndarray, cand: np.ndarray, n_prior_buys: np.ndarray, catmed: CatMedian) -> np.ndarray:
    """C1：S4（買進金額區間）以前面階段的實際結果為條件。鏈：S2 → S3 → S4。
    c1_s2_both（S2 的實際類別：都有 = 1、只買 = 0）、c1_s3_cat（S3 實際買進資產的類別）、c1_in_cand（是否在候選集內）：目標週的實際結果（前面階段）；
    c1_nbuy_asset（到第 t 週買過這一檔幾次）、c1_cat_median_amt（到第 t 週在這一類的買進 log 金額中位數）：只用第 t 週以前的歷史。
    不含 S4 自己的結果（買進金額）與 S5、S6 的任何東西。"""
    cat = np.clip(cat_of[buy_asset], 0, 2)
    return np.column_stack([(np.asarray(y_class) == 2).astype(np.float64), cat.astype(np.float64), cand[buy_asset, t].astype(np.float64), n_prior_buys.astype(np.float64),
                            catmed.query(cid, cat, t)]).astype(np.float32)


def c2_flag(y_class: np.ndarray) -> np.ndarray:
    """C2：S5、S6 以 S2 的實際類別為條件（只賣 = 0、都有 = 1）。只讀 S2 的結果。"""
    return (np.asarray(y_class) == 2).astype(np.float32)[:, None]


class FeatureStore:
    """F、C1、C2 的特徵來源（只在需要時才建；吃原始交易與 JointData）。"""

    def __init__(self, jd: Any, p1: Any, raw_dir: Path | None = None):
        self.jd, self.p1 = jd, p1
        self._ta: dict[str, np.ndarray] | None = None
        self._hist: Hist | None = None
        self._catmed: CatMedian | None = None
        self._cm: np.ndarray | None = None
        self.raw_dir = raw_dir or fp.RAW_DIR

    @property
    def ta(self) -> dict[str, np.ndarray]:
        if self._ta is None:
            tx, _ci, _ai, _cp = fp.load_raw(self.raw_dir)
            jd = self.jd
            self._ta = tx_arrays(tx, jd.ctx.customers, jd.ctx.isins, jd.ctx.cat_of, jd.cfg)
            del tx
        return self._ta

    @property
    def hist(self) -> Hist:
        if self._hist is None:
            jd = self.jd
            n_cust = len(jd.ctx.customers)
            B = side_matrix(self.ta, n_cust, jd.W, True)
            if not np.allclose(B, jd.B, rtol=1e-9, atol=1e-6):
                raise AssertionError("自己建的買進矩陣與 JointData.B 不一致")
            self._hist = Hist(B, side_matrix(self.ta, n_cust, jd.W, False))
        return self._hist

    @property
    def catmed(self) -> CatMedian:
        if self._catmed is None:
            ta = self.ta
            m = ta["buy"]
            self._catmed = CatMedian(ta["cid"][m], ta["cat"][m], ta["week"][m], ta["value"][m], self.jd.W)
        return self._catmed

    @property
    def cm(self) -> np.ndarray:
        if self._cm is None:
            self._cm = self.p1.tabs.candidate_matrix(fj.N_BACK, self.p1.ctx.price)
        return self._cm

    def f_feats(self, rows: np.ndarray) -> np.ndarray:
        return self.hist.features(self.jd.cid[rows], self.jd.week[rows])

    def c1_feats(self, rows: np.ndarray) -> np.ndarray:
        jd = self.jd
        a = jd.out.buy_prim[rows]
        if (a < 0).any():
            raise AssertionError("C1 只用在有買進的列")
        nb, _last = self.p1.pi_buy.query(jd.cid[rows], a, jd.week[rows])
        return c1_features(jd.cid[rows], jd.week[rows], a, jd.y_class[rows], jd.ctx.cat_of, self.cm, nb, self.catmed)


# ---------------------------------------------------------------------------------------------
# 路徑與快取（每折、每個階段、每組相關設定一個 npz；中斷後續跑）
# ---------------------------------------------------------------------------------------------


class Paths:
    def __init__(self, quick: bool = False, root: Path | None = None):
        self.root = (root or OUT_DIR) / ("quick" if quick else "")
        self.cache = self.root / "cache"
        self.models = self.root / "models"
        self.quick = quick


def sub_paths(paths: Paths, name: str) -> Paths:
    p = Paths(paths.quick)
    p.root = paths.root / name
    p.cache, p.models = p.root / "cache", p.root / "models"
    return p


def save_npz(path: Path, arrays: dict[str, np.ndarray], info: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays, info_json=np.array(json.dumps(fj.J(info), ensure_ascii=False)))
    os.replace(tmp, path)


def load_npz(path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files if k != "info_json"}
        info = json.loads(str(z["info_json"]))
    return arrays, info


@dataclass
class StageRes:
    lp: np.ndarray  # 與 fc.rows 對齊；不在該階段母體 = NaN
    extra: dict[str, np.ndarray] = field(default_factory=dict)
    info: dict[str, Any] = field(default_factory=dict)


class StageDropped(RuntimeError):
    """訓練列太少（丟棄規則）：這個階段在該折沒有模型。"""


def check_probs(P: np.ndarray, tol: float = 1e-6) -> None:
    P = np.asarray(P)
    if not np.isfinite(P).all() or (P <= 0).any() or np.abs(P.sum(1) - 1.0).max() > tol:
        raise AssertionError("機率不合法（非有限、非正或每列總和 ≠ 1）")


def check_lp(lp: np.ndarray) -> None:
    ok = lp[~np.isnan(lp)]
    if not np.isfinite(ok).all() or (ok > 1e-9).any() or (ok < math.log(fj.EPS_FLOOR) - 1e-6).any():
        raise AssertionError("對數機率不合法（非有限、> 0 或低於地板）")


# ---------------------------------------------------------------------------------------------
# 折的脈絡
# ---------------------------------------------------------------------------------------------


@dataclass
class FoldCtx:
    q: str
    per: fj.Period
    rows: np.ndarray  # 評估期有交易的列（遞增）
    ev_rows: np.ndarray
    t_last: int  # 訓練期最後一個原點週
    edges: np.ndarray  # S4 邊界：由 BASE 的訓練遮罩決定，所有臂共用（選項集不變）
    y4: np.ndarray
    sel: dict[str, str | None]  # BASE 在 S2、S4、S6 選到的 L2／L3（所有臂沿用；設計決定，見文件）
    guard: Callable[[fj.Period], None]

    def idx(self, r: np.ndarray) -> np.ndarray:
        i = np.searchsorted(self.rows, r)
        if len(r) and (i.max() >= len(self.rows) or not np.array_equal(self.rows[i], r)):
            raise AssertionError("階段的列不在評估列裡")
        return i

    def align(self, r: np.ndarray, v: np.ndarray) -> np.ndarray:
        out = np.full(len(self.rows), np.nan)
        out[self.idx(r)] = v
        return out

    def per_for(self, jd: Any, spec: Spec) -> fj.Period:
        """依 Spec 縮小訓練遮罩（T：最近 k 週；學習曲線：抽群）。校準與評估遮罩不變。每個遮罩都過防護。"""
        train = self.per.train
        if spec.last_weeks:
            train = train & last_weeks_mask(jd.week, self.t_last, spec.last_weeks)
        if spec.train_frac < 1.0:
            keep = subset_clusters(jd.cluster[self.per.train], spec.train_frac)
            train = train & np.isin(jd.cluster, keep)
        per2 = dataclasses.replace(self.per, train=train)
        self.guard(per2)
        return per2


def make_ctx(jd: Any, per: fj.Period, name: str, sel: dict[str, str | None], guard: Callable[[fj.Period], None]) -> FoldCtx:
    o = jd.out
    guard(per)
    rows = np.flatnonzero(per.ev & (jd.y_trade == 1))
    tr_buy = o.has_buy & per.train
    edges = fj.amount_edges(np.log(o.buy_amt[tr_buy]))
    y4 = fj.amount_bin(o.buy_amt, edges).astype(np.int64)
    return FoldCtx(name, per, rows, np.flatnonzero(per.ev), int(jd.week[per.train].max()), edges, y4, sel, guard)


def make_fold(jd: Any, q: str, sel: dict[str, str | None]) -> FoldCtx:
    per = ft.period_fold_tune(jd, q)  # 不在 2020Q1–2021Q4 的季直接丟 AssertionError
    return make_ctx(jd, per, q, sel, lambda p: assert_phase_ab(p, jd))


# ---------------------------------------------------------------------------------------------
# 表格階段（S2、S4、S6）
# ---------------------------------------------------------------------------------------------


def tab_arm(stage: str, jd: Any, p1: Any, fc: FoldCtx, spec: Spec, fs: FeatureStore, diag: bool = False) -> StageRes:
    t0 = time.time()
    per = fc.per_for(jd, spec)
    o = jd.out
    extras: list[tuple[list[str], Callable[[np.ndarray], np.ndarray]]] = []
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
        if spec.c1:
            extras.append((C1_NAMES, fs.c1_feats))
    elif stage == "S6":
        y, pop, K = jd.s6_bin.astype(np.int64), jd.s6_bin >= 0, 3
        names = list(fj.S5_NAMES)

        def base_x(r):
            return np.hstack([jd.beh[r], fj.holding_feats(jd, p1, r, jd.prim_pos[r])])
        if spec.c2:
            extras.append((C2_NAMES, lambda r: c2_flag(jd.y_class[r])))
    else:
        raise KeyError(stage)
    if spec.feat_f:
        extras.insert(0, (F_NAMES, fs.f_feats))
    names = [*names, *[n for ns, _f in extras for n in ns]]

    def xfn(r: np.ndarray) -> np.ndarray:
        return np.hstack([base_x(r)] + [f(r) for _ns, f in extras]) if extras else base_x(r)

    pr = fc.ev_rows[pop[fc.ev_rows]]
    tr = np.flatnonzero(pop & per.train)
    cap: dict[str, Any] = {}
    with patched_tab_fit(spec, cap, jd.week[tr], fc.t_last, diag):
        r = fj.tab_stage(stage, jd, per, xfn, names, y, pop, None, K, pr, locked_model=fc.sel.get(stage))
    if r["info"].get("dropped"):
        raise StageDropped(f"{fc.q} {stage}：訓練列太少")
    P = r["P"]["model"]
    check_probs(P)
    info: dict[str, Any] = {"rounds": cap.get("rounds"), "rounds_new": cap.get("rounds_new"), "n_train": int(len(tr)), "locked_model": fc.sel.get(stage), "would_select": r["info"].get("model_selected_this_run"),
                            "cal_nll_by_model": r["info"].get("cal_nll_by_model"), "seconds": round(time.time() - t0, 1), "n_features": len(names)}
    if diag:
        info["train_nll"], info["cal_nll"] = cap.get("train_nll"), cap.get("cal_nll")
        info["test_nll_L3"] = float(fj.nll_rows(r["P"]["L3"], y[pr]).mean()) if "L3" in r["P"] else None
    lp = fj.stage_lp(P, y[pr])
    return StageRes(fc.align(pr, lp), {}, info)


# ---------------------------------------------------------------------------------------------
# S3 與 S5：選項集型。自己的訓練、掃描與校準（校準量由校準期、用「未重訓」的模型的分數擬合，再套到評估期的分數 = 校準轉移）
# ---------------------------------------------------------------------------------------------


def p1_train_set_x(p1: Any, uidx: np.ndarray, n_back: int, seed: int, neg: int = fn.NEG_PER_UNIT, chunk: int = 3000) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """fn.p1_train_set（mode 'A'）的複本，多回傳每個群（單位）對到的面板列（供近期加權）。抽樣的亂數次序與原函式逐位相同（冒煙檢查）。"""
    rng = np.random.default_rng(seed)
    Xs, ys, gs, ug = [], [], [], []
    for c0 in range(0, len(uidx), chunk):
        sub = uidx[c0:c0 + chunk]
        u, a = p1.gen_pairs(sub, n_back)
        if len(u) == 0:
            continue
        truth = p1.truth_flag(sub, u, a)
        npos = np.bincount(u, weights=truth, minlength=len(sub))
        r = rng.random(len(u))
        r[truth] = -1.0
        o = np.lexsort((r, u))
        ustart = np.r_[0, np.flatnonzero(np.diff(u[o])) + 1]
        cnt = np.diff(np.r_[ustart, len(u)])
        pos_in = np.arange(len(u)) - np.repeat(ustart, cnt)
        take = np.zeros(len(u), bool)
        take[o] = pos_in < (neg + np.repeat(npos[u[o][ustart]], cnt)).astype(np.int64)
        take &= (npos[u] > 0)
        if not take.any():
            continue
        u, a, truth = u[take], a[take], truth[take]
        f = p1.features(sub, u, a)
        Xs.append(p1.matrix(f))
        ys.append(truth.astype(np.int8))
        bc = np.bincount(u)
        keep = np.flatnonzero(bc > 0)
        gs.append(bc[keep])
        ug.append(sub[keep])
    if not Xs:
        return np.zeros((0, len(fn.P1_FEATURES)), np.float32), np.zeros(0, np.int8), np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(gs), np.concatenate(ug)


def _member_files(paths: Paths, q: str, stage: str, tag: str) -> tuple[Path, Path, Path]:
    d = paths.models / q
    return d / f"{stage}__{tag}.json", d / f"{stage}__{tag}__orig.txt", d / f"{stage}__{tag}__new.txt"


def get_member(paths: Paths, q: str, stage: str, spec1: Spec, build: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """S3、S5 的單一種子成員：有存檔就載入（種子平均因此不必重訓），否則訓練並存檔。spec1.seeds 必須只有一個種子。"""
    import lightgbm as lgb

    if len(spec1.seeds) != 1:
        raise ValueError("get_member 只處理單一種子")
    jf, of, nf = _member_files(paths, q, stage, stage_tag(stage, spec1))
    if jf.exists() and of.exists() and (not spec1.retrain or nf.exists()):
        meta = json.loads(jf.read_text(encoding="utf-8"))
        orig = (lgb.Booster(model_file=str(of)), int(meta["it"]))
        new = (lgb.Booster(model_file=str(nf)), int(meta["it_new"])) if spec1.retrain else orig
        return {"orig": orig, "new": new, "n_tr": meta["n_tr"], "n_va": meta["n_va"], "seconds": meta.get("seconds"), "cached": True}
    t0 = time.time()
    r = build()
    sec = round(time.time() - t0, 1)
    jf.parent.mkdir(parents=True, exist_ok=True)
    b, it = r["orig"]
    b.save_model(str(of), num_iteration=it)
    if spec1.retrain:
        r["new"][0].save_model(str(nf), num_iteration=r["new"][1])
    jf.write_text(json.dumps({"it": it, "it_new": r["new"][1], "n_tr": r["n_tr"], "n_va": r["n_va"], "seconds": sec}), encoding="utf-8")
    r["seconds"], r["cached"] = sec, False
    return r


def within_nll(st: dict[str, np.ndarray], j: Any) -> float:
    """結果在選項集內的單位，softmax（溫度格點 j）的平均負對數似然（診斷用的同一把尺）。"""
    ins = st["in_set"] & (st["n_cand"] > 0)
    if not ins.any():
        return float("nan")
    jj = np.asarray(j).astype(np.int64)[ins] if np.ndim(j) else np.full(int(ins.sum()), int(j))
    return float(-fj.softmax_lp(st["s_true"][ins], st["logz"][ins], jj).mean())


def concat_st(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def s3_scan(p1: Any, rows: np.ndarray, model: Any, chunk: int = 2000) -> dict[str, np.ndarray]:
    """rows 的選項集統計（沒有規則排名；只給模型層）。"""
    parts = []
    for c0 in range(0, len(rows), chunk):
        sub = rows[c0:c0 + chunk]
        u, a = p1.gen_pairs(sub, fj.N_BACK)
        if len(u) == 0:
            parts.append(fj.pair_stats(np.zeros(0, np.int64), len(sub), np.zeros(0, bool), np.zeros(0), {}))
            continue
        f = p1.features(sub, u, a)
        parts.append(fj.pair_stats(u, len(sub), p1.truth_flag(sub, u, a), model.predict(p1.matrix(f)), {}))
    return fj.concat_stats(parts)


def s3_arm(jd: Any, p1: Any, fc: FoldCtx, spec: Spec, fs: FeatureStore, paths: Paths, diag: bool = False) -> StageRes:
    t0 = time.time()
    per = fc.per_for(jd, spec)
    o = jd.out
    tr_rows = np.flatnonzero(o.has_buy & per.train)
    va_rows = np.flatnonzero(o.has_buy & fc.per.cal)
    sc_rows = fc.ev_rows[o.has_buy[fc.ev_rows]]
    n_cl = int(len(np.unique(jd.cluster[tr_rows]))) if len(tr_rows) else 0
    if len(tr_rows) < fj.DROP_MIN_EVENTS or n_cl < fj.DROP_MIN_CLUSTERS or len(va_rows) == 0:
        raise StageDropped(f"{fc.q} S3：訓練列太少")
    kind = {"lambdarank": "lambdarank", "rank_xendcg": "rank_xendcg", "softmax": "softmax_rank"}[spec.s3_obj]
    mems = []
    for k in spec.seeds:
        spec1 = dataclasses.replace(spec, seeds=(k,))

        def build(k=k):
            Xtr, ytr, gtr, utr = p1_train_set_x(p1, tr_rows, fj.N_BACK, fj.SEED + k)
            Xva, yva, gva, _ = p1_train_set_x(p1, va_rows, fj.N_BACK, fj.SEED + 1 + k)
            w = None if spec.tau is None else np.repeat(recency_weights(jd.week[utr], fc.t_last, spec.tau), gtr)
            return train_one(kind, Data(Xtr, ytr, Xva, yva, list(fn.P1_FEATURES), w, gtr, gva), fn.SEED + k, spec.retrain)
        mems.append(get_member(paths, fc.q, "S3", spec1, build))
    orig, new = Scorer([m["orig"] for m in mems]), Scorer([m["new"] for m in mems])
    cat_prim = np.where(o.has_buy, jd.cat_of[np.maximum(o.buy_prim, 0)], -1).astype(np.int64)
    cm = fs.cm
    st_cal, st_ev = s3_scan(p1, va_rows, orig), s3_scan(p1, sc_rows, new)
    inc_cal = cm[o.buy_prim[va_rows], jd.week[va_rows]]
    if not np.array_equal(st_cal["in_set"], inc_cal) or not np.array_equal(st_ev["n_cand"], cm.sum(0)[jd.week[sc_rows]]):
        raise AssertionError("S3：掃描得到的候選集與候選矩陣不一致")
    st = concat_st([st_cal, st_ev])
    week_s = np.concatenate([jd.week[va_rows], jd.week[sc_rows]])
    cat_s = np.concatenate([cat_prim[va_rows], cat_prim[sc_rows]])
    cal_pos, ev_pos = np.arange(len(va_rows)), len(va_rows) + np.arange(len(sc_rows))
    res = fj.choice_calibrate(st, week_s, cat_s, None, 3, fj.RANK_K["S3"], 1, [], cal_pos, ev_pos, per.crossfit)
    check_lp(res["lp_model"])
    info: dict[str, Any] = {"rounds": [m["orig"][1] for m in mems], "rounds_new": [m["new"][1] for m in mems], "n_train_units": int(len(tr_rows)), "n_train_rows": [m["n_tr"] for m in mems],
                            "member_seconds": [m["seconds"] for m in mems], "temperature_idx": int(res["j"][0]) if len(res["j"]) else None, "seconds": round(time.time() - t0, 1)}
    if diag:
        res_cf = fj.choice_calibrate(st_cal, jd.week[va_rows], cat_prim[va_rows], None, 3, fj.RANK_K["S3"], 1, [], cal_pos, cal_pos, True)
        rng = np.random.default_rng(DIAG_SEED)
        sub_tr = np.sort(rng.choice(tr_rows, min(DIAG_TRAIN_UNITS, len(tr_rows)), replace=False))
        st_tr = s3_scan(p1, sub_tr, orig)
        j = int(res["j"][0])
        info["diag"] = {"within_nll": {"train_sub": within_nll(st_tr, j), "cal_crossfit": within_nll(st_cal, res_cf["j"]), "test": within_nll(st_ev, j)},
                        "other_rate": {"train_sub": float(1 - st_tr["in_set"].mean()), "cal": float(1 - st_cal["in_set"].mean()), "test": float(1 - st_ev["in_set"].mean())},
                        "n_units": {"train_sub": int(len(sub_tr)), "cal": int(len(va_rows)), "test": int(len(sc_rows))}}
    return StageRes(fc.align(sc_rows, res["lp_model"]), {"gate": fc.align(sc_rows, res["gate"]), "in_cand": fc.align(sc_rows, st_ev["in_set"].astype(float))}, info)


def s5_matrix_x(jd: Any, p1: Any, rows: np.ndarray, u: np.ndarray, p: np.ndarray, c2: bool) -> np.ndarray:
    X = fj.s5_matrix(jd, p1, rows, u, p)
    return np.hstack([X, c2_flag(jd.y_class[rows[u]])]) if c2 else X


def s5_pairset(jd: Any, p1: Any, rows: np.ndarray, c2: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """賣出事件的持股列（只留結果在持倉裡的事件）：X、是不是賣出的那一檔、群大小、每個群對到的面板列。"""
    u, p = fj.s5_pairs(jd, rows)
    truth = p == jd.prim_pos[rows][u]
    hasp = np.bincount(u[truth], minlength=len(rows)) > 0
    keep = hasp[u]
    u, p, truth = u[keep], p[keep], truth[keep]
    bc = np.bincount(u, minlength=len(rows))
    return s5_matrix_x(jd, p1, rows, u, p, c2), truth.astype(np.int8), bc[bc > 0], rows[np.flatnonzero(bc > 0)]


def s5_scan(jd: Any, p1: Any, rows: np.ndarray, model: Any, c2: bool) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """rows（有賣出的列）的選項集統計；持股 0 檔的列（確定是 OTHER_SELL）填 n_cand = 0。回傳（統計, 是否確定）。"""
    cert = jd.n_hold[rows] == 0
    nz = rows[~cert]
    u, p = fj.s5_pairs(jd, nz)
    truth = p == jd.prim_pos[nz][u]
    score = model.predict(s5_matrix_x(jd, p1, nz, u, p, c2), raw_score=True) if len(u) else np.zeros(0)
    stn = fj.pair_stats(u, len(nz), truth, score, {})
    full: dict[str, np.ndarray] = {}
    for k, v in stn.items():
        arr = np.zeros((len(rows),) + v.shape[1:], dtype=v.dtype)
        arr[~cert] = v
        full[k] = arr
    return full, cert


def s5_arm(jd: Any, p1: Any, fc: FoldCtx, spec: Spec, fs: FeatureStore, paths: Paths, diag: bool = False) -> StageRes:
    t0 = time.time()
    per = fc.per_for(jd, spec)
    o = jd.out
    sell = o.has_sell
    tr_rows = np.flatnonzero(sell & per.train & (jd.n_hold >= 1))
    va_rows = np.flatnonzero(sell & fc.per.cal & (jd.n_hold >= 1))
    tr_pos = tr_rows[jd.prim_pos[tr_rows] >= 0]
    n_cl = int(len(np.unique(jd.cluster[tr_pos]))) if len(tr_pos) else 0
    if len(tr_pos) < fj.DROP_MIN_EVENTS or n_cl < fj.DROP_MIN_CLUSTERS or len(va_rows) == 0:
        raise StageDropped(f"{fc.q} S5：訓練列太少")
    kind = "binary" if spec.s5_obj == "binary" else "softmax_gbm"
    names = [*fj.S5_NAMES, *(C2_NAMES if spec.c2 else [])]
    fj.feature_names_ok(names)
    mems = []
    for k in spec.seeds:
        spec1 = dataclasses.replace(spec, seeds=(k,))

        def build(k=k):
            Xtr, ytr, gtr, rtr = s5_pairset(jd, p1, tr_rows, spec.c2)
            Xva, yva, gva, _ = s5_pairset(jd, p1, va_rows, spec.c2)
            w = None if spec.tau is None else np.repeat(recency_weights(jd.week[rtr], fc.t_last, spec.tau), gtr)
            return train_one(kind, Data(Xtr, ytr, Xva, yva, names, w, gtr, gva), fm.SEED + k, spec.retrain)
        mems.append(get_member(paths, fc.q, "S5", spec1, build))
    orig, new = Scorer([m["orig"] for m in mems]), Scorer([m["new"] for m in mems])
    cal_all = np.flatnonzero(sell & fc.per.cal)
    ev_rows = fc.ev_rows[sell[fc.ev_rows]]
    st_cal, cert_cal = s5_scan(jd, p1, cal_all, orig, spec.c2)
    st_ev, cert_ev = s5_scan(jd, p1, ev_rows, new, spec.c2)
    st = concat_st([st_cal, st_ev])
    cert = np.concatenate([cert_cal, cert_ev])
    week_s = np.concatenate([jd.week[cal_all], jd.week[ev_rows]])
    cal_pos, ev_pos = np.arange(len(cal_all)), len(cal_all) + np.arange(len(ev_rows))
    cal_nc = cal_pos[~cert[cal_pos]]
    kw = dict(st=st, week=week_s, cat_other=np.zeros(len(week_s), np.int64), bucket=None, n_other_cats=1, K=fj.RANK_K["S5"], n_buckets=1, rules=[], certain_other=cert)
    res = fj.choice_calibrate(cal_idx=cal_nc, ev_idx=ev_pos, crossfit=per.crossfit, **kw)
    check_lp(res["lp_model"])
    info: dict[str, Any] = {"rounds": [m["orig"][1] for m in mems], "rounds_new": [m["new"][1] for m in mems], "n_train_events": int(len(tr_pos)), "n_train_rows": [m["n_tr"] for m in mems],
                            "member_seconds": [m["seconds"] for m in mems], "temperature_idx": int(res["j"][0]) if len(res["j"]) else None, "seconds": round(time.time() - t0, 1)}
    if diag:
        res_cf = fj.choice_calibrate(cal_idx=cal_nc, ev_idx=cal_nc, crossfit=True, **kw)
        rng = np.random.default_rng(DIAG_SEED)
        sub_tr = np.sort(rng.choice(tr_rows, min(DIAG_TRAIN_UNITS, len(tr_rows)), replace=False))
        st_tr, cert_tr = s5_scan(jd, p1, sub_tr, orig, spec.c2)
        j = int(res["j"][0])
        st_cal_nc = {k: v[cal_nc] for k, v in st.items()}
        info["diag"] = {"within_nll": {"train_sub": within_nll(st_tr, j), "cal_crossfit": within_nll(st_cal_nc, res_cf["j"]), "test": within_nll(st_ev, j)},
                        "other_rate": {"train_sub": float(1 - st_tr["in_set"][~cert_tr].mean()), "cal": float(1 - st_cal["in_set"][~cert_cal].mean()), "test": float(1 - st_ev["in_set"][~cert_ev].mean())},
                        "n_units": {"train_sub": int(len(sub_tr)), "cal": int(len(cal_all)), "test": int(len(ev_rows))}}
    return StageRes(fc.align(ev_rows, res["lp_model"]), {"gate": fc.align(ev_rows, res["gate"])}, info)


# ---------------------------------------------------------------------------------------------
# BASE（階段 6 的折程序，原樣呼叫 fj.run_conditional）、臂的各階段、學習式 OTHER 閘
# ---------------------------------------------------------------------------------------------


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def base_path(paths: Paths, q: str) -> Path:
    return paths.cache / q / "BASE.npz"


def stage_path(paths: Paths, q: str, stage: str, spec: Spec) -> Path:
    return paths.cache / q / f"{stage}__{stage_tag(stage, spec)}.npz"


def base_arrays_from_cond(jd: Any, rows: np.ndarray, cond: dict[str, Any]) -> dict[str, np.ndarray]:
    a: dict[str, np.ndarray] = {"rows": rows, "cluster": jd.cluster[rows], "week": jd.week[rows]}
    for s in STAGES:
        for t in fj.TIERS:
            a[f"lp_{s}_{t}"] = cond["lp"][s][t][rows]
    a["gate3_model"], a["gate3_L1"], a["gate5_model"] = cond["gate3"]["model"][rows], cond["gate3"]["L1"][rows], cond["gate5"]["model"][rows]
    a["in_cand"] = cond["in_cand"][rows].astype(np.float64)
    return a


def selected_models(selected: dict[str, Any]) -> dict[str, str | None]:
    return {s: selected[s]["model"] for s in ("S2", "S4", "S6")}


def run_base(jd: Any, p1: Any, q: str, paths: Paths, force: bool = False) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """BASE 臂 = 階段 6 的折程序（每折各自選規則與模型、預設超參數、常數閘、原始種子）。結果快取。"""
    path = base_path(paths, q)
    if path.exists() and not force:
        return load_npz(path)
    t0 = time.time()
    per = ft.period_fold_tune(jd, q)
    assert_phase_ab(per, jd)
    cond = fj.run_conditional(jd, p1, per, False, None)
    rows = np.flatnonzero(per.ev & (jd.y_trade == 1))
    arrays = base_arrays_from_cond(jd, rows, cond)
    info = {"selected": cond["selected"], "stage_info": cond["info"], "seconds": round(time.time() - t0, 1), "n_rows": int(len(rows))}
    save_npz(path, arrays, info)
    return arrays, info


def has_diag(stage: str, info: dict[str, Any]) -> bool:
    return ("train_nll" in info) if stage in ("S2", "S4", "S6") else ("diag" in info)


def get_stage(jd: Any, p1: Any, fc: FoldCtx, fs: FeatureStore, paths: Paths, stage: str, spec: Spec, diag: bool = False, force: bool = False) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    path = stage_path(paths, fc.q, stage, spec)
    if path.exists() and not force:
        arrays, info = load_npz(path)
        if not diag or has_diag(stage, info):
            return arrays, info
    if stage in ("S2", "S4", "S6"):
        res = tab_arm(stage, jd, p1, fc, spec, fs, diag)
    elif stage == "S3":
        with ext_grid():
            res = s3_arm(jd, p1, fc, spec, fs, paths, diag)
    elif stage == "S5":
        with ext_grid():
            res = s5_arm(jd, p1, fc, spec, fs, paths, diag)
    else:
        raise KeyError(stage)
    arrays = {"lp": res.lp, **res.extra}
    save_npz(path, arrays, res.info)
    return arrays, res.info


def arm_lps(jd: Any, p1: Any, fc: FoldCtx, fs: FeatureStore, paths: Paths, spec: Spec, base: dict[str, np.ndarray], diag: bool = False, log_prefix: str = "", own: bool = False) -> dict[str, np.ndarray]:
    """各階段（模型層）的逐列對數機率：有變的階段重算（有快取就讀），沒變的沿用 BASE。"""
    out: dict[str, np.ndarray] = {}
    for s in STAGES:
        if stage_tag(s, spec) == "default" and not diag and not own:
            out[s] = base[f"lp_{s}_model"]
            continue
        t0 = time.time()
        arrays, info = get_stage(jd, p1, fc, fs, paths, s, spec, diag)
        out[s] = arrays["lp"]
        log(f"{log_prefix}{fc.q} {s} [{stage_tag(s, spec)}]：{info.get('seconds')} 秒（本次 {time.time() - t0:.0f} 秒）")
    return out


def load_arm_lps(paths: Paths, q: str, spec: Spec, base: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """只讀快取（組報告用；缺了就丟錯，不重算）。"""
    out = {}
    for s in STAGES:
        if stage_tag(s, spec) == "default":
            out[s] = base[f"lp_{s}_model"]
        else:
            p = stage_path(paths, q, s, spec)
            if not p.exists():
                raise FileNotFoundError(p)
            out[s] = load_npz(p)[0]["lp"]
    return out


def joint_nll(lps: dict[str, np.ndarray]) -> np.ndarray:
    return -fj.total_from_terms(lps)[0]


def get_gate(jd: Any, p1: Any, fc: FoldCtx, paths: Paths, base: dict[str, np.ndarray], tuned: bool, force: bool = False) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """G：學習式 OTHER 閘放到折上（S3 的閘項換掉，候選內不變）；三個層 constant／rule／model。tuned = model 層的 GBM 用 TUNED 的閘參數。"""
    path = paths.cache / fc.q / f"G__{'tuned' if tuned else 'default'}.npz"
    if path.exists() and not force:
        return load_npz(path)
    t0 = time.time()
    per = fc.per
    pr = np.flatnonzero(per.ev & jd.out.has_buy)
    with (ft.scoped_params({"G": ft.TUNED["params"]["G"]}) if tuned else contextlib.nullcontext()):
        gs = fj.gate_stage(jd, p1, per, pr, None)

    arrays = {f"lp_{t}": gate_variant(jd, fc, base["lp_S3_model"], base["gate3_model"], base["in_cand"], gs, t) for t in fj.S3GATE_TIERS}
    ok = ~np.isnan(arrays["lp_constant"]) & ~np.isnan(base["lp_S3_model"])
    info = {"cal_nll_by_tier": gs["info"].get("cal_nll_by_tier"), "gbm_rounds": gs["info"].get("gbm_rounds"), "constant_vs_base_maxdiff": float(np.abs(arrays["lp_constant"][ok] - base["lp_S3_model"][ok]).max()) if ok.any() else None,
            "tuned": tuned, "seconds": round(time.time() - t0, 1)}
    save_npz(path, arrays, info)
    return arrays, info


# ---------------------------------------------------------------------------------------------
# 比較與事先登錄的規則（篩選、確認、配方、2022 門檻）
# ---------------------------------------------------------------------------------------------


@dataclass
class Cmp:
    base_mean: float
    new_mean: float
    gain: fm.Est
    rel: fm.Est
    n: int
    clusters: int

    def d(self) -> dict[str, Any]:
        return {"base": round(self.base_mean, 6), "new": round(self.new_mean, 6), "gain": fj.J(self.gain), "rel": fj.J(self.rel), "n": self.n, "clusters": self.clusters}


def compare(cluster: np.ndarray, base: np.ndarray, new: np.ndarray, reps: int, boot: fm.Boot | None = None) -> Cmp:
    """配對群 bootstrap：base 與 new 的平均負對數似然、差（base − new；正 = new 較好）與相對改善 (base − new) ÷ base。與 ft.paired_rel 同一個 bootstrap（種子相同；測試核對）。"""
    boot = boot or fm.Boot(cluster, reps)
    eb, en = boot.mean(base), boot.mean(new)
    return Cmp(float(eb.point), float(en.point), eb - en, fl.rel_est(eb, en), int(len(base)), int(len(np.unique(cluster))))


def est_ci(est: fm.Est, level: float) -> tuple[float, float]:
    """bootstrap 抽樣值的對稱百分位區間（level = 信心水準；Bonferroni 用 1 − 0.05 ÷ m）。"""
    d = est.draws[np.isfinite(est.draws)]
    a = (1.0 - level) / 2.0 * 100.0
    return float(np.percentile(d, a)), float(np.percentile(d, 100.0 - a))


def noise_band(alt_rels: list[float]) -> float:
    """雜訊帶 = 替代種子相對原始種子的合併相對差的絕對值的最大值。"""
    return float(max(abs(x) for x in alt_rels))


def n_worse_folds(fold_rels: list[dict[str, Any]]) -> int:
    """區間完全在 0 以下的折數（95% 群 bootstrap）。"""
    return int(sum(r["hi"] is not None and r["hi"] < 0 for r in fold_rels))


def seed_consistency(seed_rels: list[dict[str, Any]]) -> dict[str, Any]:
    """種子一致性（取代雜訊帶當門檻）：逐種子的合併相對改善（槓桿@k vs 基準@k；E 是集成 vs 單一種子 k）點估計為正的個數，至少 4／5。"""
    n = int(sum(r["value"] is not None and r["value"] > 0 for r in seed_rels))
    return {"n_positive": n, "of": len(seed_rels), "min_required": MIN_SEEDS_POSITIVE, "ok": bool(n >= MIN_SEEDS_POSITIVE)}


def screen_decision(pooled: dict[str, Any], fold_rels: list[dict[str, Any]], seed_rels: list[dict[str, Any]], band: float | None = None) -> dict[str, Any]:
    """篩選（2020 四折合併；比較 = 5 個種子平均的 NLL，槓桿 vs 基準）：合併 95% 下界 > 0、逐種子至少 4／5 為正、區間完全在 0 以下的折（折層級也用種子平均）不超過 1 個。不做多重比較校正（只是篩子）。雜訊帶只當參考。"""
    nw, sc = n_worse_folds(fold_rels), seed_consistency(seed_rels)
    c1, c3 = bool(pooled["lo"] is not None and pooled["lo"] > 0), bool(nw <= MAX_WORSE_FOLDS)
    return {"lo_gt0": c1, "seeds_positive": sc["n_positive"], "seeds_of": sc["of"], "seeds_ok": sc["ok"], "n_worse_folds": nw, "worse_folds_ok": c3, "noise_band_reference": band, "pass": bool(c1 and sc["ok"] and c3)}


def family_pick(passed: dict[str, dict[str, Any]]) -> list[str]:
    """通過篩選的槓桿；同一族（W52／W104）多個水準只留合併點估計最好的一個。回傳進確認的代號（照 LEVER_ORDER）。"""
    keep = [c for c, d in passed.items() if d["pass"]]
    for fam in FAMILIES.values():
        in_fam = [c for c in keep if c in fam]
        if len(in_fam) > 1:
            best = max(in_fam, key=lambda c: passed[c]["pooled_value"])
            keep = [c for c in keep if c not in fam or c == best]
    return [c for c in LEVER_ORDER if c in keep]


def confirm_decision(est: fm.Est, fold_rels: list[dict[str, Any]], seed_rels: list[dict[str, Any]], m: int, band: float | None = None) -> dict[str, Any]:
    """確認（2021 四折合併）：對進到確認的 m 個槓桿做 Bonferroni（信心水準 1 − 0.05 ÷ m）；校正後下界 > 0、逐種子至少 4／5 為正、較差的折不超過 1 個 → 採用。雜訊帶只當參考。"""
    m = max(int(m), 1)
    level = 1.0 - BONF_ALPHA / m
    lo, hi = est_ci(est, level)
    nw, sc = n_worse_folds(fold_rels), seed_consistency(seed_rels)
    c1, c3 = bool(lo > 0), bool(nw <= MAX_WORSE_FOLDS)
    return {"m": m, "level": round(level, 6), "lo_bonferroni": lo, "hi_bonferroni": hi, "value": float(est.point), "lo_gt0": c1, "seeds_positive": sc["n_positive"], "seeds_of": sc["of"], "seeds_ok": sc["ok"],
            "n_worse_folds": nw, "worse_folds_ok": c3, "noise_band_reference": band, "adopt": bool(c1 and sc["ok"] and c3)}


def recipe_codes(confirm: dict[str, dict[str, Any]]) -> list[str]:
    """配方 = 所有採用的槓桿（不含 G）。"""
    return [c for c in LEVER_ORDER if c in confirm and confirm[c].get("adopt")]


def gate_2022(rel: dict[str, Any]) -> dict[str, Any]:
    """2022 的門檻：配方在確認折的合併相對改善 ≥ 1.0% 且下界 > 0，才由指揮者決定跑 2022 一次。"""
    a, b = bool(rel["value"] >= RECIPE_MIN_REL), bool(rel["lo"] is not None and rel["lo"] > 0)
    return {"point_ge_1pct": a, "lo_gt0": b, "may_run_2022": bool(a and b)}


def final_verdict(rel: dict[str, Any]) -> str:
    """2022 的成功 = 相對改善 ≥ 1.0%、下界 > 0。四個判定詞：區間含 0 一律 無法判定。"""
    return ft.verdict_word(rel, RECIPE_MIN_REL)


# ---------------------------------------------------------------------------------------------
# 一個臂 × 一組折：比較
# ---------------------------------------------------------------------------------------------


def fold_pair(base: dict[str, np.ndarray], lps: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """單一臂 vs 單一基準（種子臂、學習曲線用）。"""
    out = {"cluster": base["cluster"], "week": base["week"], "base": joint_nll({s: base[f"lp_{s}_model"] for s in STAGES}), "arm": joint_nll(lps), "rule": joint_nll({s: base[f"lp_{s}_L1"] for s in STAGES})}
    for s in STAGES:
        out[f"base_{s}"], out[f"arm_{s}"] = -base[f"lp_{s}_model"], -lps[s]
    return out


def make_pair(stock: dict[str, np.ndarray], base_list: list[dict[str, np.ndarray]], arm_list: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """M1：多種子配對。base_list／arm_list 是各種子的各階段對數機率（長度 5；E 的 arm_list 只有一個集成）。
    主要估計 = 每列先對種子取平均 NLL（基準、槓桿各自平均）；base_k／arm_k 保留逐種子的 NLL（種子一致性用）；ref_base0 = 登錄 BASE（階段 6、原始種子）的 NLL（參考列）。"""
    nb = np.stack([joint_nll(x) for x in base_list])
    na = np.stack([joint_nll(x) for x in arm_list])
    out = {"cluster": stock["cluster"], "week": stock["week"], "base": nb.mean(0), "arm": na.mean(0), "base_k": nb, "arm_k": na,
           "rule": joint_nll({s: stock[f"lp_{s}_L1"] for s in STAGES}), "ref_base0": joint_nll({s: stock[f"lp_{s}_model"] for s in STAGES})}
    for s in STAGES:
        out[f"base_{s}"] = np.mean([-x[s] for x in base_list], axis=0)
        out[f"arm_{s}"] = np.mean([-x[s] for x in arm_list], axis=0)
    return out


def pool_pairs(pairs: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {k: np.concatenate([p[k] for p in pairs], axis=-1) for k in pairs[0]}


def compare_pair(pair: dict[str, np.ndarray], reps: int, stages: tuple[str, ...] = STAGES, boot: fm.Boot | None = None) -> dict[str, Any]:
    boot = boot or fm.Boot(pair["cluster"], reps)
    c = compare(pair["cluster"], pair["base"], pair["arm"], reps, boot)
    out: dict[str, Any] = {"joint": c.d(), "_est": c, "stages": {}}
    if "base_k" in pair:
        bk, ak = pair["base_k"], pair["arm_k"]
        cs = [compare(pair["cluster"], bk[k], ak[k if len(ak) > 1 else 0], reps, boot) for k in range(len(bk))]
        out["per_seed"] = [fj.J(x.rel) for x in cs]
        out["vs_BASE_original_seed"] = compare(pair["cluster"], pair["ref_base0"], pair["arm"], reps, boot).d()
    for s in stages:
        ok = ~np.isnan(pair[f"base_{s}"])
        if ok.any() and not np.array_equal(pair[f"base_{s}"][ok], pair[f"arm_{s}"][ok]):
            cs_ = compare(pair["cluster"][ok], pair[f"base_{s}"][ok], pair[f"arm_{s}"][ok], reps)
            out["stages"][s] = {"nats_gain": fj.J(cs_.gain), "rel": fj.J(cs_.rel), "base_nats": round(cs_.base_mean, 6), "n": cs_.n}
    return out


def strip_est(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


# ---------------------------------------------------------------------------------------------
# 診斷（只用 BASE 與種子臂、學習曲線；不是槓桿的結果）
# ---------------------------------------------------------------------------------------------


def stage_shares(base: dict[str, np.ndarray]) -> dict[str, Any]:
    """各階段占條件聯合 nats 的份額（每個有交易的列；不適用 = 0）；S3 拆成「閘」（候選內／OTHER 的決定）與「候選內」（其餘）。"""
    nz = lambda x: np.where(np.isnan(x), 0.0, x)  # noqa: E731
    n = len(base["week"])
    nats = {s: float(-nz(base[f"lp_{s}_model"]).sum() / n) for s in STAGES}
    gate = float(-nz(base["gate3_model"]).sum() / n)
    tot = sum(nats.values())
    out = {"nats_per_row": {s: round(v, 5) for s, v in nats.items()}, "share": {s: round(v / tot, 5) for s, v in nats.items()}, "total_nats": round(tot, 5), "rows": int(n),
           "S3_split": {"gate_nats": round(gate, 5), "within_nats": round(nats["S3"] - gate, 5), "gate_share_of_S3": round(gate / nats["S3"], 5), "gate_share_of_total": round(gate / tot, 5)}}
    return out


WEEK_BUCKETS = ((1, 4), (5, 8), (9, 99))


def week_bucket_table(arrs: list[dict[str, np.ndarray]], reps: int) -> dict[str, Any]:
    """測試季內依「第幾週」（1–4、5–8、9–13）的模型與 L1 規則的條件聯合 NLL。距離訓練結束其實還要再加校準季的 13 週（訓練 → 校準季 → 測試季）。"""
    out: dict[str, Any] = {}
    cl, mod, rul, k = [], [], [], []
    for a in arrs:
        wk = a["week"]
        cl.append(a["cluster"])
        mod.append(joint_nll({s: a[f"lp_{s}_model"] for s in STAGES}))
        rul.append(joint_nll({s: a[f"lp_{s}_L1"] for s in STAGES}))
        k.append(wk - wk.min() + 1)
    cl, mod, rul, k = np.concatenate(cl), np.concatenate(mod), np.concatenate(rul), np.concatenate(k)
    for lo, hi in WEEK_BUCKETS:
        m = (k >= lo) & (k <= hi)
        c = compare(cl[m], rul[m], mod[m], reps)
        out[f"{lo}-{hi if hi < 99 else 13}"] = {"rows": int(m.sum()), "model_nll": round(c.new_mean, 5), "rule_L1_nll": round(c.base_mean, 5), "model_vs_rule_rel": fj.J(c.rel)}
    return out


def ruler_table(infos: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    """每個 GBM 的早停棵數與 訓練／校準／測試 的 NLL（同一把尺；S2、S4、S6 = 多類 logloss；S3、S5 = 結果在選項集內的 softmax NLL，溫度由校準期選）。infos[折][階段] = 原始種子臂的 info。"""
    out: dict[str, Any] = {}
    for q, st in infos.items():
        row: dict[str, Any] = {}
        for s, info in st.items():
            if s in ("S2", "S4", "S6"):
                row[s] = {"rounds": (info.get("rounds") or [None])[0], "train": info.get("train_nll"), "cal": info.get("cal_nll"), "test": info.get("test_nll_L3"), "n_train": info.get("n_train"), "would_select": info.get("would_select"), "locked_model": info.get("locked_model")}
            else:
                dg = info.get("diag") or {}
                row[s] = {"rounds": (info.get("rounds") or [None])[0], "train_sub": (dg.get("within_nll") or {}).get("train_sub"), "cal_crossfit": (dg.get("within_nll") or {}).get("cal_crossfit"), "test": (dg.get("within_nll") or {}).get("test"),
                          "other_rate": dg.get("other_rate"), "n_units": dg.get("n_units")}
        out[q] = row
    return out


# ---------------------------------------------------------------------------------------------
# 執行環境與各部分
# ---------------------------------------------------------------------------------------------


@dataclass
class Env:
    jd: Any
    p1: Any
    fs: FeatureStore
    paths: Paths
    reps: int


def get_fold(env: Env, q: str) -> tuple[FoldCtx, dict[str, np.ndarray], dict[str, Any]]:
    base, binfo = run_base(env.jd, env.p1, q, env.paths)
    fc = make_fold(env.jd, q, selected_models(binfo["selected"]))
    if not np.array_equal(fc.rows, base["rows"]):
        raise AssertionError("BASE 快取的評估列與目前的折不一致（面板變了？請清掉快取）")
    return fc, base, binfo


def write_key(path: Path, key: str, value: Any) -> None:
    """結果檔的一個鍵：整份先寫到 outputs/far_train/ 的暫存檔，成功才搬到目的地（其他鍵保留）。"""
    cur = read_json(path)
    cur[key] = value
    tmp = OUT_DIR / (path.name + ".tmp")
    fj.write(tmp, cur)
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(tmp), str(path))


def dev_path(paths: Paths) -> Path:
    return paths.root / "far_train_dev.json" if paths.quick else OUT_DEV


def part_base(env: Env, folds: tuple[str, ...]) -> None:
    """BASE（階段 6 的折程序）+ 自己的管線在原始種子下的各階段（含診斷）。"""
    for q in folds:
        t0 = time.time()
        fc, base, binfo = get_fold(env, q)
        log(f"[{q}] BASE：{binfo['seconds']} 秒；選擇 {binfo['selected']}")
        arm_lps(env.jd, env.p1, fc, env.fs, env.paths, Spec(), base, diag=True, log_prefix="default ")
        log(f"[{q}] 完成 {time.time() - t0:.0f} 秒")


def part_seeds(env: Env, folds: tuple[str, ...], offsets: tuple[int, ...] = SEED_OFFSETS[1:]) -> None:
    """替代種子 +1 到 +4（BASE 的訓練做法；只存各階段的逐列結果與 S3、S5 的成員模型）。"""
    for k in offsets:
        for q in folds:
            fc, base, _ = get_fold(env, q)
            arm_lps(env.jd, env.p1, fc, env.fs, env.paths, Spec(seeds=(k,)), base, log_prefix=f"seed+{k} ")


def part_lc(env: Env, folds: tuple[str, ...]) -> None:
    """學習曲線（診斷）：訓練群抽 25%、50%。只有篩選折；S4 邊界與選項集不變。"""
    for f in LC_FRACS:
        for q in folds:
            if q not in SCREEN_FOLDS:
                raise AssertionError("學習曲線只在篩選折")
            fc, base, _ = get_fold(env, q)
            arm_lps(env.jd, env.p1, fc, env.fs, env.paths, Spec(train_frac=f), base, log_prefix=f"lc{f} ")


def own_base_from(stock: dict[str, np.ndarray], lps: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """BASE 的陣列，但各階段的模型層換成自己的管線（原始種子）的結果（M2 之後槓桿一律對自己管線的種子臂比較）。"""
    b = dict(stock)
    for s in STAGES:
        b[f"lp_{s}_model"] = lps[s]
    return b


def load_pairs(paths: Paths, spec: Spec, folds: tuple[str, ...]) -> list[dict[str, np.ndarray]]:
    """只讀快取：spec 的臂 vs 自己管線的原始種子（種子臂、學習曲線用）。"""
    out = []
    for q in folds:
        stock, _ = load_npz(base_path(paths, q))
        own = own_base_from(stock, {s: load_npz(stage_path(paths, q, s, Spec()))[0]["lp"] for s in STAGES})
        out.append(fold_pair(own, load_arm_lps(paths, q, spec, own)))
    return out


def fold_rel_row(pair: dict[str, np.ndarray], reps: int) -> dict[str, Any]:
    c = compare(pair["cluster"], pair["base"], pair["arm"], reps)
    r = fj.J(c.rel)
    return {**r, "flag": "better" if r["lo"] is not None and r["lo"] > 0 else ("worse" if r["hi"] is not None and r["hi"] < 0 else "inconclusive"), "rows": int(len(pair["base"]))}


def seed_arms(paths: Paths, folds: tuple[str, ...], reps: int) -> dict[str, Any]:
    """種子雜訊（步驟 0；現在只當參考，不是門檻）：每個替代種子（+1 到 +4）相對原始種子的合併相對差（篩選折、確認折各算）。雜訊帶 = 四個替代種子合併相對差絕對值的最大值。"""
    out: dict[str, Any] = {"definition": "替代種子（+1 到 +4）與自己管線的原始種子的條件聯合 NLL 的配對群 bootstrap 相對差；雜訊帶 = 四個替代種子合併相對差的絕對值的最大值（M1 之後只當參考）", "per_seed": {}}
    pools = {"screen": tuple(q for q in folds if q in SCREEN_FOLDS), "confirm": tuple(q for q in folds if q in CONFIRM_FOLDS)}
    boots: dict[str, fm.Boot] = {}
    allpairs: dict[int, list[dict[str, np.ndarray]]] = {}
    for k in SEED_OFFSETS[1:]:
        allpairs[k] = load_pairs(paths, Spec(seeds=(k,)), folds)
    for name, qs in pools.items():
        if not qs:
            continue
        cl = np.concatenate([p["cluster"] for p, q in zip(allpairs[1], folds) if q in qs])
        boots[name] = fm.Boot(cl, reps)
    for k in SEED_OFFSETS[1:]:
        row: dict[str, Any] = {"per_fold": {}, "pooled": {}}
        for q, pr in zip(folds, allpairs[k]):
            row["per_fold"][q] = fold_rel_row(pr, reps)
        for name, qs in pools.items():
            if not qs:
                continue
            pp = pool_pairs([pr for pr, q in zip(allpairs[k], folds) if q in qs])
            cp = compare_pair(pp, reps, boot=boots[name])
            row["pooled"][name] = {**strip_est(cp), "_value": cp["joint"]["rel"]["value"]}
        out["per_seed"][f"+{k}"] = row
    out["noise_band"] = {name: noise_band([out["per_seed"][f"+{k}"]["pooled"][name]["_value"] for k in SEED_OFFSETS[1:]]) for name in pools if pools[name]}
    return out


def noise_bands_from_cache(paths: Paths, reps: int, folds: tuple[str, ...] = FOLDS) -> dict[str, float]:
    return seed_arms(paths, folds, reps)["noise_band"]


def noise_band_or_none(paths: Paths, reps: int, folds: tuple[str, ...], name: str) -> float | None:
    try:
        return noise_bands_from_cache(paths, reps, folds).get(name)
    except (FileNotFoundError, KeyError, IndexError):
        return None


# ---- M1：多種子配對比較 ----


def lever_stage_set(spec: Spec) -> tuple[str, ...]:
    """槓桿影響的階段（忽略種子）。"""
    return affected_stages(dataclasses.replace(spec, seeds=(0,)))


def seed_lps(env: Env, fc: FoldCtx, spec_rest: Spec, k: int, tag: str = "") -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """種子 k 的臂：槓桿影響的階段用「槓桿@種子 k」，其餘階段用「基準@種子 k」（自己的管線，同一份）。spec_rest = 槓桿（不含 E）。
    回傳（各階段逐列對數機率, S3 的快取陣列（lp、gate、in_cand））。"""
    aff = lever_stage_set(spec_rest)
    sk, bk = dataclasses.replace(spec_rest, seeds=(k,)), Spec(seeds=(k,))
    lps: dict[str, np.ndarray] = {}
    s3: dict[str, np.ndarray] = {}
    for st in STAGES:
        arr, info = get_stage(env.jd, env.p1, fc, env.fs, env.paths, st, sk if st in aff else bk)
        lps[st] = arr["lp"]
        if st == "S3":
            s3 = arr
    log(f"{tag}{fc.q} 種子 {k}（影響 {','.join(aff) or '無'}）")
    return lps, s3


def multi_arm(env: Env, fc: FoldCtx, codes: list[str], tag: str = "") -> dict[str, Any]:
    """一個臂（槓桿或配方）× 5 個種子，對 5 個「基準@種子 k」。E 在 codes 裡 = 集成（種子 0 到 4 平均）：arm 只有一個，逐種子比較是集成 vs 單一種子 k。"""
    ens = "E" in codes
    rest = spec_of([c for c in codes if c != "E"])
    base = [seed_lps(env, fc, Spec(), k, tag + "基準 ") for k in SEED_OFFSETS]
    if ens:
        spec = spec_of(codes)
        lps, s3 = {}, {}
        for st in STAGES:
            arr, _ = get_stage(env.jd, env.p1, fc, env.fs, env.paths, st, spec)
            lps[st] = arr["lp"]
            if st == "S3":
                s3 = arr
        arm = [(lps, s3)]
    else:
        arm = [seed_lps(env, fc, rest, k, tag + "槓桿 ") for k in SEED_OFFSETS]
    return {"base": base, "arm": arm, "ens": ens, "rest": rest}


def run_multi_pairs(env: Env, codes: list[str], folds: tuple[str, ...], tag: str = "") -> list[dict[str, np.ndarray]]:
    pairs = []
    for q in folds:
        fc, stock, _ = get_fold(env, q)
        m = multi_arm(env, fc, codes, tag)
        pairs.append(make_pair(stock, [x[0] for x in m["base"]], [x[0] for x in m["arm"]]))
    return pairs


def arm_report(pairs: list[dict[str, np.ndarray]], reps: int, folds: tuple[str, ...]) -> tuple[dict[str, Any], dict[str, Any]]:
    pooled = pool_pairs(pairs)
    cp = compare_pair(pooled, reps, boot=fm.Boot(pooled["cluster"], reps))
    rep = {"pooled": strip_est(cp), "per_fold": {q: fold_rel_row(pr, reps) for q, pr in zip(folds, pairs)}}
    return rep, cp


def censor_flags(stage: str, info: dict[str, Any]) -> list[str]:
    """這個階段的結果有沒有貼著延伸後的邊界：溫度在延伸格點（17 格）的兩端，或早停棵數撞到延伸後的上限（S3 排名 2,000、GBM 3,000）。只揭露、不修正。"""
    out = []
    j = info.get("temperature_idx")
    if j is not None and j in (0, len(TEMPS_EXT) - 1):
        out.append("temperature_at_grid_edge")
    cap = ROUNDS_RANK if stage == "S3" else ROUNDS_GBM
    if any(r is not None and r >= cap for r in (info.get("rounds") or []) + (info.get("rounds_new") or [])):
        out.append("rounds_at_cap")
    return out


def lever_row(rep: dict[str, Any], paths: Paths, codes: list[str], folds: tuple[str, ...]) -> dict[str, Any]:
    """每個階段的秒數（槓桿臂的快取 info；基準種子臂不算）、L2／L3 選擇翻轉的折、被設定截斷的折與階段（溫度貼著延伸格點的邊、棵數撞上限）。"""
    ens = "E" in codes
    rest = spec_of([c for c in codes if c != "E"])
    specs = [spec_of(codes)] if ens else [dataclasses.replace(rest, seeds=(k,)) for k in SEED_OFFSETS]
    stages = STAGES if ens else lever_stage_set(rest)
    sec: dict[str, float] = {}
    flips: list[str] = []
    censored: dict[str, list[str]] = {}
    for q in folds:
        for sp in specs:
            for s in stages:
                info = load_npz(stage_path(paths, q, s, sp))[1]
                sec[s] = round(sec.get(s, 0.0) + float(info.get("seconds") or 0.0), 1)
                if s in ("S2", "S4", "S6") and not sp.retrain and info.get("would_select") not in (None, info.get("locked_model")):
                    flips.append(f"{q}:{s}:seed{sp.seeds[0] if len(sp.seeds) == 1 else 'ens'}")
                for f in censor_flags(s, info):
                    censored.setdefault(f, []).append(f"{q}:{s}:seed{sp.seeds[0] if len(sp.seeds) == 1 else 'ens'}")
    return {**rep, "seconds_by_stage": sec, "l2_l3_would_flip": flips, "censored_by_fixed_settings": censored}


def part_screen(env: Env, codes: list[str], dev: Path, folds: tuple[str, ...] = SCREEN_FOLDS) -> dict[str, Any]:
    """階段 B 的篩選（2020 四折合併）。每個槓桿 × 5 個種子（E = 集成）；比較 = 5 個種子平均的 NLL；G 另報，不計入採用。"""
    band = noise_band_or_none(env.paths, env.reps, folds, "screen")
    res: dict[str, Any] = {"noise_band_reference": band, "arms": {}, "folds": list(folds), "comparison": "槓桿（5 種子平均 NLL）vs 基準（自己管線 5 種子平均 NLL）；逐種子 = 槓桿@k vs 基準@k（E：集成 vs 單一種子 k）"}
    passed: dict[str, dict[str, Any]] = {}
    for c in codes:
        pairs = run_multi_pairs(env, [c], folds, f"{c} ")
        rep, cp = arm_report(pairs, env.reps, folds)
        rep = lever_row(rep, env.paths, [c], folds)
        dec = screen_decision(rep["pooled"]["joint"]["rel"], list(rep["per_fold"].values()), rep["pooled"]["per_seed"], band)
        dec["pooled_value"] = rep["pooled"]["joint"]["rel"]["value"]
        rep["decision"] = dec
        res["arms"][c] = rep
        passed[c] = dec
        log(f"[篩選] {c}：{rep['pooled']['joint']['rel']}；種子 {dec['seeds_positive']}/{dec['seeds_of']} 為正 → {dec['pass']}")
    res["carry_to_confirm"] = family_pick(passed)
    res["G"] = part_gate(env, folds)
    write_key(dev, "screen", res)
    return res


def part_confirm(env: Env, dev: Path, carry: list[str] | None = None, folds: tuple[str, ...] = CONFIRM_FOLDS) -> dict[str, Any]:
    """階段 B 的確認（2021 四折合併；Bonferroni）。進確認的槓桿由篩選結果決定。"""
    screen = read_json(dev).get("screen", {})
    carry = carry if carry is not None else screen.get("carry_to_confirm", [])
    band = noise_band_or_none(env.paths, env.reps, folds, "confirm")
    res: dict[str, Any] = {"noise_band_reference": band, "m": len(carry), "arms": {}, "folds": list(folds)}
    for c in carry:
        pairs = run_multi_pairs(env, [c], folds, f"{c} ")
        rep, cp = arm_report(pairs, env.reps, folds)
        rep = lever_row(rep, env.paths, [c], folds)
        rep["decision"] = confirm_decision(cp["_est"].rel, list(rep["per_fold"].values()), rep["pooled"]["per_seed"], len(carry), band)
        res["arms"][c] = rep
        log(f"[確認] {c}：{rep['pooled']['joint']['rel']}；種子 {rep['decision']['seeds_positive']}/{rep['decision']['seeds_of']} 為正 → 採用 {rep['decision']['adopt']}")
    res["adopted"] = recipe_codes({c: {"adopt": d["decision"]["adopt"]} for c, d in res["arms"].items()})
    res["G"] = part_gate(env, folds)
    write_key(dev, "confirm", res)
    return res


def part_recipe(env: Env, dev: Path, codes: list[str] | None = None, folds: tuple[str, ...] = CONFIRM_FOLDS) -> dict[str, Any]:
    """配方 = 全部採用的槓桿疊在一起 × 5 個種子（有 E = 疊起來的槓桿再做 5 種子平均）；對照 = 自己管線 5 種子平均 NLL；另列對登錄 BASE（原始種子）的參考列。有選擇後的樂觀。"""
    codes = codes if codes is not None else read_json(dev).get("confirm", {}).get("adopted", [])
    res: dict[str, Any] = {"recipe": codes, "folds": list(folds), "note": "槓桿是在這些折上被採用的，所以配方的估計有選擇後的樂觀"}
    if not codes:
        res["result"] = "沒有槓桿通過，沒有配方"
        write_key(dev, "recipe", res)
        return res
    pairs = run_multi_pairs(env, codes, folds, "配方 ")
    rep, cp = arm_report(pairs, env.reps, folds)
    res["arm"] = lever_row(rep, env.paths, codes, folds)
    res["gate_2022"] = gate_2022(rep["pooled"]["joint"]["rel"])
    write_key(dev, "recipe", res)
    return res


def part_gate(env: Env, folds: tuple[str, ...]) -> dict[str, Any]:
    """G：學習式 OTHER 閘放到折上（常數／rule／model 預設參數／model TUNED 的閘參數）。已知發現的穩健性檢查，不計入採用與 2022 的門檻。對自己管線的原始種子（單一種子，不做 5 種子）。"""
    out: dict[str, Any] = {"note": "已知發現的穩健性檢查；不計入採用與 2022 的門檻；對自己管線的原始種子單一種子比較（M1：G 不做 5 種子）", "folds": list(folds), "tiers": {}}
    per: dict[str, list[dict[str, np.ndarray]]] = {}
    for q in folds:
        fc, stock, _ = get_fold(env, q)
        lps0, s3 = seed_lps(env, fc, Spec(), 0)
        like = {"lp_S3_model": s3["lp"], "gate3_model": s3["gate"], "in_cand": s3["in_cand"], "lp_S3_L0": stock["lp_S3_L0"]}
        for tuned in (False, True):
            arr, _info = get_gate(env.jd, env.p1, fc, env.paths, like, tuned)
            for t in fj.S3GATE_TIERS:
                if tuned and t != "model":
                    continue
                name = "model_tuned" if (tuned and t == "model") else t
                per.setdefault(name, []).append(make_pair(stock, [lps0], [{**lps0, "S3": arr[f"lp_{t}"]}]))
    for name, pairs in per.items():
        out["tiers"][name] = {"pooled": strip_est(compare_pair(pool_pairs(pairs), env.reps)), "per_fold": {q: fold_rel_row(pr, env.reps) for q, pr in zip(folds, pairs)}}
    return out


# ---------------------------------------------------------------------------------------------
# 組裝階段 A 的結果（只讀快取）
# ---------------------------------------------------------------------------------------------


def phase6_ref(q: str) -> float | None:
    for f in read_json(PHASE6_JSON).get("rolling_folds", {}).get("folds", []):
        if f["quarter"] == q and "joint" in f:
            return float(f["joint"]["model_vs_rule"]["rel"]["value"])
    return None


def anchor_section(paths: Paths, folds: tuple[str, ...], reps: int) -> dict[str, Any]:
    """BASE 在每折的「模型 vs 規則」要和 far_joint.json 一致（容差 REPRO_TOL）；自己的管線（原始種子）逐列和 BASE 核對。"""
    out: dict[str, Any] = {"tolerance_rel": REPRO_TOL, "eq_tolerance_nats": EQ_TOL, "folds": {}, "threads": THREADS}
    arrs = []
    for q in folds:
        base, binfo = load_npz(base_path(paths, q))
        arrs.append(base)
        c = compare(base["cluster"], joint_nll({s: base[f"lp_{s}_L1"] for s in STAGES}), joint_nll({s: base[f"lp_{s}_model"] for s in STAGES}), reps)
        ref = phase6_ref(q)
        row: dict[str, Any] = {"rows": c.n, "model_vs_rule": fj.J(c.rel), "phase6": ref, "diff": None if ref is None else round(c.rel.point - ref, 6), "within_tol": None if ref is None else bool(abs(c.rel.point - ref) <= REPRO_TOL),
                               "base_seconds": binfo["seconds"], "selected": binfo["selected"]}
        eq = {}
        for s in STAGES:
            p = stage_path(paths, q, s, Spec())
            if p.exists():
                lp = load_npz(p)[0]["lp"]
                b = base[f"lp_{s}_model"]
                same_nan = bool(np.array_equal(np.isnan(lp), np.isnan(b)))
                d = np.abs(lp - b)
                eq[s] = {"nan_pattern_equal": same_nan, "max_abs_diff": float(np.nanmax(d)) if np.isfinite(d).any() else 0.0, "n_gt_tol": int((d > EQ_TOL).sum())}
        row["own_pipeline_vs_base"] = eq
        out["folds"][q] = row
    out["all_within_tol"] = bool(all(r["within_tol"] for r in out["folds"].values() if r["within_tol"] is not None))
    out["all_own_equal"] = bool(all(e["nan_pattern_equal"] and e["n_gt_tol"] == 0 for r in out["folds"].values() for e in r["own_pipeline_vs_base"].values()))
    out["own_differs_from_base"] = [{"fold": q, "stage": s, "max_abs_diff": e["max_abs_diff"], "n_gt_tol": e["n_gt_tol"]} for q, r in out["folds"].items() for s, e in r["own_pipeline_vs_base"].items() if e["n_gt_tol"] > 0 or not e["nan_pattern_equal"]]
    return out


def m2_grid_check(paths: Paths, old_cache: Path) -> dict[str, Any]:
    """M2：舊快取（9 格溫度、舊棵數上限）與新快取（17 格、新上限）逐檔比較：哪一格的逐列對數機率變了、變多少、最佳溫度的位置（舊格點的第 j 格 = 延伸格點的第 j + 4 格）。"""
    out: dict[str, Any] = {"old_cache": str(old_cache), "n_files": 0, "n_changed": 0, "changed": [], "temperature_moved": [], "rounds_changed": []}
    for f in sorted(old_cache.glob("*/*__*.npz")):
        new = paths.cache / f.parent.name / f.name
        if not new.exists():
            continue
        (a_old, i_old), (a_new, i_new) = load_npz(f), load_npz(new)
        out["n_files"] += 1
        d = np.abs(a_old["lp"] - a_new["lp"])
        mx = float(np.nanmax(d)) if np.isfinite(d).any() else 0.0
        if mx > 1e-9:
            out["n_changed"] += 1
            out["changed"].append({"fold": f.parent.name, "file": f.stem, "max_abs_diff": mx, "n_rows_changed": int((d > 1e-9).sum())})
        if i_old.get("temperature_idx") is not None and i_new.get("temperature_idx") != i_old["temperature_idx"] + 4:
            out["temperature_moved"].append({"fold": f.parent.name, "file": f.stem, "old_idx_in_9_grid": i_old["temperature_idx"], "new_idx_in_17_grid": i_new.get("temperature_idx")})
        if i_old.get("rounds") != i_new.get("rounds") or i_old.get("rounds_new") != i_new.get("rounds_new"):
            out["rounds_changed"].append({"fold": f.parent.name, "file": f.stem, "old": i_old.get("rounds"), "new": i_new.get("rounds")})
    return out


def diagnosis_section(paths: Paths, folds: tuple[str, ...], reps: int) -> dict[str, Any]:
    bases = {q: load_npz(base_path(paths, q))[0] for q in folds}
    out: dict[str, Any] = {"stage_shares": {q: stage_shares(b) for q, b in bases.items()}}
    pooled = {k: np.concatenate([b[k] for b in bases.values()]) for k in bases[folds[0]] if k not in ("rows",)}
    out["stage_shares"]["pooled"] = stage_shares(pooled)
    infos = {q: {s: load_npz(stage_path(paths, q, s, Spec()))[1] for s in STAGES if stage_path(paths, q, s, Spec()).exists()} for q in folds}
    out["rounds_and_ruler"] = ruler_table(infos)
    out["base_gbm_info"] = {q: {s: {k: v for k, v in i.items() if k in ("gbm_rounds", "cal_nll_by_model", "model_selected_this_run")} for s, i in load_npz(base_path(paths, q))[1]["stage_info"].items() if isinstance(i, dict)} for q in folds}
    out["week_in_quarter"] = {"definition": "測試季內第幾週（1 = 季的第一週）。訓練 → 校準季（13 週）→ 測試季，所以離訓練結束的實際距離 = 13 + 這個數字；model_vs_rule_rel 是模型相對 L1 規則的相對改善（用規則當對照，扣掉各週難易的差別）",
                              "pooled": week_bucket_table(list(bases.values()), reps), "per_fold": {q: week_bucket_table([b], reps) for q, b in bases.items()}}
    lc: dict[str, Any] = {"definition": "訓練群抽 25%、50%（以群為單位，種子固定，25% 是 50% 的子集）相對 100% 的條件聯合 NLL；相對差 = (100% − 抽樣) ÷ 100%，負 = 較差。診斷，不是可採用的槓桿", "folds": [q for q in folds if q in SCREEN_FOLDS]}
    qs = tuple(lc["folds"])
    for f in LC_FRACS:
        try:
            pairs = load_pairs(paths, Spec(train_frac=f), qs)
        except FileNotFoundError:
            continue
        cp = compare_pair(pool_pairs(pairs), reps)
        lc[f"{int(f * 100)}pct"] = {"pooled": strip_est(cp), "per_fold": {q: fold_rel_row(pr, reps) for q, pr in zip(qs, pairs)}}
    out["learning_curve"] = lc
    return out


def timing_section(paths: Paths, folds: tuple[str, ...]) -> dict[str, Any]:
    """BASE 與自己的管線各階段的秒數（每折），種子臂與學習曲線的秒數。"""
    out: dict[str, Any] = {"base_seconds_by_fold": {}, "default_stage_seconds": {}, "seed_stage_seconds": {}, "lc_stage_seconds": {}}
    for q in folds:
        out["base_seconds_by_fold"][q] = load_npz(base_path(paths, q))[1]["seconds"]
        out["default_stage_seconds"][q] = {s: load_npz(stage_path(paths, q, s, Spec()))[1].get("seconds") for s in STAGES if stage_path(paths, q, s, Spec()).exists()}
        out["seed_stage_seconds"][q] = {f"+{k}": {s: load_npz(stage_path(paths, q, s, Spec(seeds=(k,))))[1].get("seconds") for s in STAGES if stage_path(paths, q, s, Spec(seeds=(k,))).exists()} for k in SEED_OFFSETS[1:]}
    return out


def stage_b_estimate(paths: Paths, folds: tuple[str, ...]) -> dict[str, Any]:
    """階段 B 的耗時估計：完整面板上「原始種子」各階段的實測秒數 × 冒煙（10% 面板，2021Q4）裡該臂相對原始種子的秒數比。
    E 的 S3、S5 成員已在階段 A 存檔（載入不重訓），只算掃描與校準（原始種子秒數 − 成員訓練秒數）。粗估，10% 面板的比值偏向固定成本。"""
    sm = read_json(Paths(True).root / "smoke.json").get("smoke", {}).get("folds", {})
    if not sm:
        return {"status": "沒有冒煙記錄，未估計"}
    qd = sm[max(sm)]["default_seconds"]
    qa = sm[max(sm)]["arms"]
    full_def: dict[str, dict[str, float]] = {}
    full_member: dict[str, dict[str, float]] = {}
    for q in folds:
        full_def[q], full_member[q] = {}, {}
        for s in STAGES:
            p = stage_path(paths, q, s, Spec())
            if p.exists():
                info = load_npz(p)[1]
                full_def[q][s] = float(info.get("seconds") or 0.0)
                full_member[q][s] = float(sum(x or 0.0 for x in info.get("member_seconds", [])))
    out: dict[str, Any] = {"method": "完整面板原始種子的各階段秒數 × 冒煙裡該臂與原始種子的秒數比（2021Q4，10% 面板）", "arms": {}}
    tot = {"screen": 0.0, "confirm": 0.0}
    for code, a in qa.items():
        row: dict[str, Any] = {}
        for name, qs in (("screen", [q for q in folds if q in SCREEN_FOLDS]), ("confirm", [q for q in folds if q in CONFIRM_FOLDS])):
            sec = 0.0
            for q in qs:
                for st in a["affected"]:
                    if st not in full_def.get(q, {}):
                        continue
                    ratio = (a["stage_seconds"].get(st) or 0.0) / max(qd.get(st) or 1e-9, 1e-9)
                    base_s = full_def[q][st]
                    if code == "E" and st in ("S3", "S5"):
                        sec += max(base_s - full_member[q][st], 0.0) * 1.2  # 成員已存檔：只掃描與校準（掃描兩次的保守係數）
                    else:
                        sec += base_s * ratio  # M1：冒煙裡的 stage_seconds 已是 5 個種子的合計（E = 集成，一個臂），所以比值已含 × 5
            row[f"{name}_seconds"] = round(sec)
            tot[name] += sec
        out["arms"][code] = row
    out["total_screen_seconds_all_arms_plus_G"] = round(tot["screen"] + 10 * len([q for q in folds if q in SCREEN_FOLDS]))
    out["total_confirm_seconds_if_all_arms_carry"] = round(tot["confirm"])
    out["note"] = "M1 之後每個槓桿 × 5 個種子（E 是集成，S3、S5 載入已存檔的成員）；基準@種子 k 已在階段 A 算好（快取）；G 的閘 GBM 每折約數秒到十秒（粗估 10 秒／折）；confirm 實際只跑通過篩選的槓桿"
    return out


def part_assemble(paths: Paths, reps: int, folds: tuple[str, ...]) -> dict[str, Any]:
    dev = dev_path(paths)
    timing = timing_section(paths, folds)
    timing["stage_b_estimate"] = stage_b_estimate(paths, folds)
    res = {"anchor": anchor_section(paths, folds, reps), "m2_grid": m2_grid_check(paths, paths.root / "cache_grid9") if (paths.root / "cache_grid9").exists() else {"status": "沒有舊快取"}, "diagnosis": diagnosis_section(paths, folds, reps), "seeds": seed_arms(paths, folds, reps), "timing": timing}
    for k, v in res.items():
        write_key(dev, k, v)
    log(f"組裝完成：{dev}")
    return res


# ---------------------------------------------------------------------------------------------
# 冒煙（--quick；不是證據）：每個臂都走過一次，不當掉、機率合法、沒有「空轉」的槓桿
# ---------------------------------------------------------------------------------------------


def check_equal_sampling(env: Env, fc: FoldCtx) -> bool:
    """p1_train_set_x（複本）與 fn.p1_train_set 逐位相等。"""
    o = env.jd.out
    rows = np.flatnonzero(o.has_buy & fc.per.train)[:2500]
    a = p1_train_set_x(env.p1, rows, fj.N_BACK, fj.SEED)
    b = fn.p1_train_set(env.p1, rows, fj.N_BACK, "A", fj.SEED)
    return bool(np.array_equal(a[0], b[0], equal_nan=True) and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2]))


def part_smoke(env: Env, folds: tuple[str, ...]) -> dict[str, Any]:
    out: dict[str, Any] = {"note": "10% 面板的冒煙，不是證據", "folds": {}}
    for q in folds:
        t_fold = time.time()
        fc, base, binfo = get_fold(env, q)
        row: dict[str, Any] = {"selected": binfo["selected"], "p1_sampling_identical": check_equal_sampling(env, fc)}
        if not row["p1_sampling_identical"]:
            raise AssertionError("p1_train_set_x 與 fn.p1_train_set 不一致")
        lps0 = arm_lps(env.jd, env.p1, fc, env.fs, env.paths, Spec(), base, diag=True, log_prefix="default ", own=True)
        row["default_vs_base_max_abs_diff"] = {s: float(np.nanmax(np.abs(lps0[s] - base[f"lp_{s}_model"]))) for s in STAGES}  # M2 之後只列出，不當錯誤
        row["default_seconds"] = {s: load_npz(stage_path(env.paths, q, s, Spec()))[1].get("seconds") for s in STAGES}
        arms: dict[str, Any] = {}
        for code in LEVER_ORDER:
            t0 = time.time()
            m = multi_arm(env, fc, [code], f"{code} ")
            rest = m["rest"]
            aff = STAGES if m["ens"] else lever_stage_set(rest)
            if not m["ens"] and set(aff) != set(LEVER_STAGES[code]):
                raise AssertionError(f"{code} 影響的階段與登錄不符：{aff}")
            for k, ((bl, _b3), (al, _a3)) in enumerate(zip(m["base"], m["arm"] if not m["ens"] else [m["arm"][0]] * len(m["base"]))):
                for s in STAGES:
                    d = float(np.nanmax(np.abs(al[s] - bl[s])))
                    if s in aff and not d > 1e-9:
                        raise AssertionError(f"{code}@種子{k} 在 {s} 空轉（逐列對數機率與基準完全相同）")
                    if s not in aff and d != 0.0:
                        raise AssertionError(f"{code}@種子{k} 沒有影響 {s}，卻和基準不同")
            pair = make_pair(base, [x[0] for x in m["base"]], [x[0] for x in m["arm"]])
            if not (np.isfinite(pair["base"]).all() and np.isfinite(pair["arm"]).all()):
                raise AssertionError(f"{code}：聯合 NLL 有非有限值")
            cp = compare_pair(pair, 100)
            specs = [spec_of([code])] if m["ens"] else [dataclasses.replace(rest, seeds=(k,)) for k in SEED_OFFSETS]
            infos = {(s, i): load_npz(stage_path(env.paths, q, s, sp))[1] for i, sp in enumerate(specs) for s in aff}
            arms[code] = {"affected": list(aff), "n_arms": len(m["arm"]), "joint_nll_arm": round(float(pair["arm"].mean()), 5), "joint_nll_base_mean": round(float(pair["base"].mean()), 5),
                          "per_seed_rel": [round(x["value"], 5) for x in cp["per_seed"]], "seconds": round(time.time() - t0, 1),
                          "stage_seconds": {s: round(sum((infos[(s, i)].get("seconds") or 0.0) for i in range(len(specs))), 1) for s in aff},
                          "censored": sorted({f for (s, i), inf in infos.items() for f in censor_flags(s, inf)})}
        row["arms"] = arms
        for name, codes in (("stacked", ["R", "W52", "T52", "O2", "O3", "C1", "C2", "F"]), ("stacked_with_E", ["E", "R", "W52", "T52", "O2", "O3", "C1", "C2", "F"])):
            t0 = time.time()
            m = multi_arm(env, fc, codes, f"{name} ")
            pair = make_pair(base, [x[0] for x in m["base"]], [x[0] for x in m["arm"]])
            row[name] = {"levers": codes, "joint_nll_arm": round(float(pair["arm"].mean()), 5), "joint_nll_base_mean": round(float(pair["base"].mean()), 5), "seconds": round(time.time() - t0, 1)}
        gates = {}
        lps_g, s3g = seed_lps(env, fc, Spec(), 0)
        like = {"lp_S3_model": s3g["lp"], "gate3_model": s3g["gate"], "in_cand": s3g["in_cand"], "lp_S3_L0": base["lp_S3_L0"]}
        for k_, tuned in (("default", False), ("tuned", True)):
            gates[k_] = {kk: vv for kk, vv in get_gate(env.jd, env.p1, fc, env.paths, like, tuned)[1].items() if kk != "seconds"}
        row["gate"] = gates
        if gates["default"]["constant_vs_base_maxdiff"] is not None and gates["default"]["constant_vs_base_maxdiff"] > 1e-3:
            raise AssertionError("G 的 constant 層與基準的 S3 差太多")
        row["seconds"] = round(time.time() - t_fold, 1)
        out["folds"][q] = row
    rh = part_test_like(env, ["O1", "F"], real_test=False)
    rh2 = part_test_like(env, ["E", "F"], real_test=False)
    out["rehearse_path"] = {"recipes": [["O1", "F"], ["E", "F"]], "ran": True, "keys": sorted(rh.keys()), "keys_with_E": sorted(rh2.keys())}
    write_key(env.paths.root / "smoke.json", "smoke", out)
    return out


# ---------------------------------------------------------------------------------------------
# 2022 年（--part test --confirm-final；最多一次，指揮者許可後）與演練（--part rehearse；評估期 = 驗證期，不含 DH、不碰 2022）
# ---------------------------------------------------------------------------------------------


def gate_variant(jd: Any, fc: FoldCtx, lp3: np.ndarray, gate3: np.ndarray, in_cand: np.ndarray, gs: dict[str, Any], tier: str) -> np.ndarray:
    """某個臂的 S3 把閘項換成學習式閘（候選內不變）；回傳與 fc.rows 對齊的 S3 對數機率。"""
    n = jd.n

    def full(v: np.ndarray, fill: float = np.nan) -> np.ndarray:
        a = np.full(n, fill)
        a[fc.rows] = v
        return a
    cond = {"in_cand": full(in_cand, 0.0) > 0.5, "lp": {"S3": {"L0": full(lp3), "L1": full(lp3), "model": full(lp3)}}, "gate3": {"L1": full(gate3), "model": full(gate3)}}
    return ft.lp_with_gate(cond, gs, tier, n)["S3"]["model"][fc.rows]


def part_test_like(env: Env, codes: list[str], real_test: bool) -> dict[str, Any]:
    """配方 vs 基準（M1：兩臂各 5 個種子、種子平均 NLL；有 E 的配方 = 疊起來的槓桿再做 5 種子平均）；兩臂都用常數閘為主，另報兩臂都用學習式閘；另附對登錄 LOCKED（原始種子）的參考列。
    real_test = 2022 年（main 與 DH）；否則演練（驗證期，樣本內，數字無意義）。"""
    jd, p1 = env.jd, env.p1
    if real_test:
        per = fj.period_main(jd, "test")
        fj.check_period(per, jd, "test")

        def guard(p: fj.Period) -> None:
            fj.check_period(p, jd, "test")
            assert_fit_masks(p, jd)
        guard(per)
    else:
        bp = ft.period_tune(jd)
        per = fj.Period("rehearse_val", bp.train, bp.cal, bp.cal.copy(), False, ft.STEP1_END)

        def guard(p: fj.Period) -> None:
            assert_phase_ab(p, jd)
        guard(per)
    cond = fj.run_conditional(jd, p1, per, False, fj.LOCKED)
    rows = np.flatnonzero(per.ev & (jd.y_trade == 1))
    stock = base_arrays_from_cond(jd, rows, cond)
    sel = {s: fj.LOCKED[s]["model"] for s in ("S2", "S4", "S6")}
    fc = make_ctx(jd, per, per.name, sel, guard)
    paths_t = sub_paths(env.paths, "test" if real_test else "rehearse")
    env_t = Env(jd, p1, env.fs, paths_t, env.reps)
    m = multi_arm(env_t, fc, codes)
    m_noe = multi_arm(env_t, fc, [c for c in codes if c != "E"]) if m["ens"] and len(codes) > 1 else None  # 描述用：不含種子平均的配方（5 個單一種子的平均 NLL）
    pr = np.flatnonzero(per.ev & jd.out.has_buy)
    tier, params = ft.TUNED.get("gate_tier", "model"), ft.TUNED["params"].get("G")
    with ft.scoped_params({"G": params} if params else {}):
        gs = fj.gate_stage(jd, p1, per, pr, None)

    def with_gate(lps: dict[str, np.ndarray], s3: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {**lps, "S3": gate_variant(jd, fc, s3["lp"], s3["gate"], s3["in_cand"], gs, tier)}
    arr = {"base_k": np.stack([joint_nll(x[0]) for x in m["base"]]), "arm_k": np.stack([joint_nll(x[0]) for x in m["arm"]]),
           "base_gate_k": np.stack([joint_nll(with_gate(*x)) for x in m["base"]]), "arm_gate_k": np.stack([joint_nll(with_gate(*x)) for x in m["arm"]]),
           "locked_orig": joint_nll({s: stock[f"lp_{s}_model"] for s in STAGES}), "rule": joint_nll({s: stock[f"lp_{s}_L1"] for s in STAGES})}
    if m_noe is not None:
        arr["noe_k"] = np.stack([joint_nll(x[0]) for x in m_noe["arm"]])
    d0 = np.abs(arr["base_k"][0] - arr["locked_orig"])
    res: dict[str, Any] = {"recipe": codes, "gate_tier": tier, "real_test": real_test, "seeds": list(SEED_OFFSETS), "comparison": "兩臂各 5 個種子的平均 NLL（有 E：集成 vs 5 個單一種子基準的平均）",
                           "anchor_own_seed0_vs_LOCKED": {"max_abs_diff_nats": float(np.nanmax(d0)), "n_gt_tol": int(np.sum(d0 > EQ_TOL)), "nan_pattern_equal": bool(np.array_equal(np.isnan(arr["base_k"][0]), np.isnan(arr["locked_orig"])))}}
    for pn, dh in (("main", False), ("dh", True)):
        if dh and not real_test:
            continue
        mk = jd.is_dh[rows] == dh
        if not mk.any():
            continue
        boot = fm.Boot(stock["cluster"][mk], env.reps)
        e = lambda v: boot.mean(v[mk])  # noqa: E731
        b, a, bg, ag = e(arr["base_k"].mean(0)), e(arr["arm_k"].mean(0)), e(arr["base_gate_k"].mean(0)), e(arr["arm_gate_k"].mean(0))
        lo, ru = e(arr["locked_orig"]), e(arr["rule"])
        r = lambda x, y: {"gain": fj.J(x - y), "rel": fj.J(fl.rel_est(x, y))}  # noqa: E731
        per_seed = [fj.J(fl.rel_est(e(arr["base_k"][k]), a if m["ens"] else e(arr["arm_k"][k]))) for k in range(len(arr["base_k"]))]
        sec = {"rows": int(mk.sum()), "mean_nll": {"baseline_seedmean": fj.J(b), "recipe": fj.J(a), "baseline_gate": fj.J(bg), "recipe_gate": fj.J(ag), "locked_original_seed": fj.J(lo)},
               "recipe_vs_baseline_seedmean": r(b, a), "per_seed": per_seed, "seeds_positive": int(sum(x["value"] > 0 for x in per_seed)),
               "recipe_gate_vs_baseline_gate": r(bg, ag), "reference_recipe_vs_LOCKED_original_seed": r(lo, a), "locked_vs_rule_phase6_headline": r(ru, lo)}
        if "noe_k" in arr:  # 描述用（事先登錄，第 13.5 節）：不含 E 的配方，逐種子配對後取平均
            sec["descriptive_recipe_without_E_vs_baseline_seedmean"] = r(b, e(arr["noe_k"].mean(0)))
        sec["verdict_recipe_vs_baseline"] = final_verdict(sec["recipe_vs_baseline_seedmean"]["rel"])
        sec["verdict_recipe_gate_vs_baseline_gate"] = final_verdict(sec["recipe_gate_vs_baseline_gate"]["rel"])
        res[pn] = sec
    return res


# ---------------------------------------------------------------------------------------------
# 圖（只讀 far_train_dev.json 與 far_train.json；不載入資料、不訓練）
# ---------------------------------------------------------------------------------------------

FIG_DIR = ROOT / "docs" / "far-train"
LEVER_PLAIN = {  # 圖上用的白話名稱（依確認折的結果由好到差排）
    "F": "分買賣的近況特徵",
    "C1": "買多少參考買哪一類",
    "R": "把最近一季併回訓練",
    "E": "5 個種子平均",
    "O3": "賣哪一檔的目標對準計分",
    "O2": "買哪一檔的目標對準計分",
    "C2": "賣出端參考買賣類型",
    "W104": "近期加權（兩年）",
    "W52": "近期加權（一年）",
    "T52": "只用最近一年",
    "O1": "另一種排名目標",
}
FIG_ADOPT, FIG_REJECT, FIG_RECIPE = "#2a78d6", "#898781", "#104281"


def levers_svg(dev: dict[str, Any], final: dict[str, Any]) -> str:
    """11 個槓桿的點加區間圖（forest plot）：每列兩個標記，空心 = 篩選（2020 四折）、實心 = 確認（2021 四折，只有進確認的）；
    藍 = 採用、灰 = 沒採用；最下面兩列是配方（2021 確認折、2022 年）。超出刻度的（例如 rank_xendcg −6.83%）用箭頭與文字標示。"""
    scr, conf = dev["screen"]["arms"], dev["confirm"]["arms"]
    carry, adopted = set(dev["screen"]["carry_to_confirm"]), set(dev["confirm"]["adopted"])
    rec21 = dev["recipe"]["arm"]["pooled"]["joint"]["rel"]
    rec22 = final["main"]["recipe_vs_baseline_seedmean"]["rel"]
    codes = [c for c in LEVER_PLAIN if c in scr]
    clip_lo = -0.03  # 點估計低於此值的槓桿不納入刻度，用箭頭標示
    shown = [scr[c]["pooled"]["joint"]["rel"] for c in codes if scr[c]["pooled"]["joint"]["rel"]["value"] >= clip_lo]
    shown += [conf[c]["pooled"]["joint"]["rel"] for c in codes if c in conf]
    shown += [rec21, rec22]
    lo_all, hi_all = min(r["lo"] for r in shown), max(r["hi"] for r in shown)
    a = math.floor(lo_all * 100 - 0.4) / 100  # 以整數百分點為刻度端點，留一點邊
    b = math.ceil(hi_all * 100 + 0.2) / 100
    ch, y0, px0, pw = 30, 116, 240, 430
    rows = len(codes) + 2
    gap = 26  # 配方列前的間隔
    H = y0 + ch * rows + gap + 70
    W = px0 + pw + 235
    ytop, ybot = y0 - 6, y0 + ch * rows + gap

    def xp(v: float) -> float:
        return px0 + (min(max(v, a), b) - a) / (b - a) * pw

    def row_y(i: int) -> float:
        return y0 + ch * i + ch / 2 + (gap if i >= len(codes) else 0)

    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="11 個訓練做法的相對改善與配方在 2022 年的結果" font-family="system-ui, -apple-system, \'Noto Sans TC\', \'Microsoft JhengHei\', sans-serif" font-size="13">',
         f'<rect width="{W}" height="{H}" fill="{ft.SURFACE}"/>',
         f'<text x="16" y="26" font-size="17" font-weight="600" fill="{ft.INK}">哪些訓練做法有用？一次開一個，5 個種子配對比較</text>',
         f'<text x="16" y="48" fill="{ft.INK2}" font-size="12">橫軸 = 條件聯合負對數似然的相對改善（正 = 這個做法較好），點 = 估計，線 = 95% 區間。</text>',
         f'<text x="16" y="66" fill="{ft.INK2}" font-size="12">空心 = 2020 年四季篩選，實心 = 2021 年四季確認；每個做法換 5 個種子各比一次。</text>']
    # 圖例
    lx = 16
    for kind, txt in (("adopt", "採用"), ("reject", "沒採用"), ("recipe", "配方（採用的疊在一起）")):
        col = {"adopt": FIG_ADOPT, "reject": FIG_REJECT, "recipe": FIG_RECIPE}[kind]
        if kind == "recipe":
            o.append(f'<path d="M{lx + 6} 77 l6 6 l-6 6 l-6 -6 Z" fill="{col}"/>')
        else:
            o.append(f'<circle cx="{lx + 6}" cy="83" r="5" fill="{col}"/>')
        o.append(f'<text x="{lx + 17}" y="87" fill="{ft.INK2}" font-size="12">{svg_text(txt)}</text>')
        lx += 17 + 12 * len(txt) + 24
    o.append(f'<circle cx="{lx + 6}" cy="83" r="4.5" fill="{ft.SURFACE}" stroke="{ft.INK2}" stroke-width="2"/><text x="{lx + 17}" y="87" fill="{ft.INK2}" font-size="12">篩選（2020）</text>')
    lx += 17 + 12 * 7 + 20
    o.append(f'<circle cx="{lx + 6}" cy="83" r="4.5" fill="{ft.INK2}"/><text x="{lx + 17}" y="87" fill="{ft.INK2}" font-size="12">確認（2021）</text>')
    # 欄標題
    cx = (px0 + pw + 12, px0 + pw + 78, px0 + pw + 144)  # 右側三欄：篩選、確認、判定
    for x, t in zip(cx, ("篩選 2020", "確認 2021", "判定")):
        o.append(f'<text x="{x}" y="{y0 - 12}" fill="{ft.INK2}" font-size="12">{t}</text>')
    # 格線、刻度
    n_tick = int(round((b - a) * 100))
    for k in range(n_tick + 1):
        v = a + k / 100
        o.append(f'<line x1="{xp(v):.1f}" y1="{ytop}" x2="{xp(v):.1f}" y2="{ybot}" stroke="{ft.GRID}" stroke-width="0.5"/>')
        o.append(f'<text x="{xp(v):.1f}" y="{ybot + 16}" text-anchor="middle" fill="{ft.INK2}" font-size="11">{v * 100:+.0f}%</text>' if abs(v) > 1e-9 else f'<text x="{xp(v):.1f}" y="{ybot + 16}" text-anchor="middle" fill="{ft.INK2}" font-size="11">0</text>')
    o.append(f'<line x1="{xp(0):.1f}" y1="{ytop}" x2="{xp(0):.1f}" y2="{ybot}" stroke="{ft.INK2}" stroke-width="1"/>')
    o.append(f'<line x1="16" y1="{y0 + ch * len(codes) + gap / 2:.1f}" x2="{W - 16}" y2="{y0 + ch * len(codes) + gap / 2:.1f}" stroke="{ft.GRID}" stroke-dasharray="4 3"/>')
    o.append(f'<text x="{px0 + pw / 2:.1f}" y="{ybot + 34}" text-anchor="middle" fill="{ft.INK2}" font-size="12">相對改善（%）</text>')

    def mark(r: dict[str, float], y: float, col: str, hollow: bool, tip: str, diamond: bool = False) -> str:
        v, lo, hi = r["value"], r["lo"], r["hi"]
        s = f'<g><title>{svg_text(tip)}</title>'
        if v < a:  # 超出刻度：箭頭
            return s + f'<path d="M{px0 + 10:.1f} {y - 5:.1f} L{px0:.1f} {y:.1f} L{px0 + 10:.1f} {y + 5:.1f} Z" fill="{col}"/></g>'
        s += f'<line x1="{xp(lo):.1f}" y1="{y:.1f}" x2="{xp(hi):.1f}" y2="{y:.1f}" stroke="{col}" stroke-width="2"/>'
        if diamond:
            s += f'<path d="M{xp(v) - 7:.1f} {y:.1f} l7 -7 l7 7 l-7 7 Z" fill="{col}" stroke="{ft.SURFACE}" stroke-width="1.5"/>'
        elif hollow:
            s += f'<circle cx="{xp(v):.1f}" cy="{y:.1f}" r="4.5" fill="{ft.SURFACE}" stroke="{col}" stroke-width="2"/>'
        else:
            s += f'<circle cx="{xp(v):.1f}" cy="{y:.1f}" r="4.5" fill="{col}" stroke="{ft.SURFACE}" stroke-width="1.5"/>'
        return s + "</g>"

    pct = lambda r: f'{r["value"] * 100:+.2f}%'  # noqa: E731
    for i, c in enumerate(codes):
        y = row_y(i)
        col = FIG_ADOPT if c in adopted else FIG_REJECT
        s = scr[c]["pooled"]["joint"]["rel"]
        o.append(f'<text x="{px0 - 12}" y="{y + 4:.1f}" text-anchor="end" fill="{ft.INK}">{svg_text(LEVER_PLAIN[c])}</text>')
        yy = y - 5 if c in conf else y
        o.append(mark(s, yy, col, True, f'{LEVER_PLAIN[c]}（{c}）篩選 2020：{pct(s)} [{s["lo"] * 100:+.2f}, {s["hi"] * 100:+.2f}]'))
        if s["value"] < a:
            o.append(f'<text x="{px0 + 16}" y="{yy + 4:.1f}" fill="{col}" font-size="12">篩選 {pct(s)}（超出刻度，只畫箭頭）</text>')
        verdict = "採用" if c in adopted else ("未過確認" if c in conf else "未進確認")
        o.append(f'<text x="{cx[0]}" y="{y + 4:.1f}" fill="{col}" font-size="12">{pct(s)}</text>')
        if c in conf:
            cf = conf[c]["pooled"]["joint"]["rel"]
            o.append(mark(cf, y + 5, col, False, f'{LEVER_PLAIN[c]}（{c}）確認 2021：{pct(cf)} [{cf["lo"] * 100:+.2f}, {cf["hi"] * 100:+.2f}]'))
            o.append(f'<text x="{cx[1]}" y="{y + 4:.1f}" fill="{col}" font-size="12">{pct(cf)}</text>')
        else:
            o.append(f'<text x="{cx[1]}" y="{y + 4:.1f}" fill="{col}" font-size="12">—</text>')
        o.append(f'<text x="{cx[2]}" y="{y + 4:.1f}" fill="{col}" font-size="12">{verdict}</text>')
    for j, (name, r, tip) in enumerate((("配方（2021 確認折）", rec21, "配方 2021 確認折（有選擇後的樂觀）"), ("配方（2022 年，只跑一次）", rec22, "配方 2022 年（第十一次使用，次要分析）"))):
        i = len(codes) + j
        y = row_y(i)
        o.append(f'<text x="{px0 - 12}" y="{y + 4:.1f}" text-anchor="end" fill="{ft.INK}" font-weight="600">{svg_text(name)}</text>')
        o.append(mark(r, y, FIG_RECIPE, False, f'{tip}：{pct(r)} [{r["lo"] * 100:+.2f}, {r["hi"] * 100:+.2f}]', diamond=True))
        o.append(f'<text x="{px0 + pw + 12}" y="{y + 4:.1f}" fill="{FIG_RECIPE}" font-size="12" font-weight="600">{pct(r)} [{r["lo"] * 100:+.2f}, {r["hi"] * 100:+.2f}]</text>')
    o.append(f'<text x="16" y="{H - 12}" fill="{ft.INK2}" font-size="11">逐項細節見 docs/far-train.md 第 11、14 節。確認折上的配方有選擇後的樂觀；2022 年是第十一次使用，次要分析。</text>')
    o.append("</svg>")
    return "\n".join(o)


svg_text = ft.svg_escape


def part_figures() -> None:
    dev, final = read_json(OUT_DEV), read_json(OUT_FINAL)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    (FIG_DIR / "levers.svg").write_text(levers_svg(dev, final), encoding="utf-8")
    log(f"圖：{FIG_DIR / 'levers.svg'}")


# ---------------------------------------------------------------------------------------------
# 主程式
# ---------------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="FAR-Trans 階段 6 延伸：訓練做法研究（docs/far-train.md）")
    ap.add_argument("--part", required=True, choices=("smoke", "base", "seeds", "lc", "assemble", "screen", "confirm", "recipe", "rehearse", "test", "figures"))
    ap.add_argument("--quick", action="store_true", help="10%% 面板、bootstrap 200 次；輸出在 outputs/far_train/quick/，不是證據")
    ap.add_argument("--folds", default=None, help="逗號分隔的測試季（必須在 2020Q1–2021Q4）")
    ap.add_argument("--arms", default=None, help="逗號分隔的槓桿代號（screen／confirm 用；預設全部）")
    ap.add_argument("--recipe", default=None, help="逗號分隔的槓桿代號（rehearse／test／recipe 用）")
    ap.add_argument("--registered", action="store_true", help="階段 B 的確認：登錄文件已經 commit，才能在完整資料上跑槓桿")
    ap.add_argument("--confirm-final", action="store_true", help="2022 年：指揮者許可後才加")
    ap.add_argument("--reps", type=int, default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows 管線預設不是 UTF-8
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.part == "test" and (not args.confirm_final or args.quick):
        ap.error("--part test 需要 --confirm-final，且不能搭配 --quick")
    if args.part in ("screen", "confirm", "recipe") and not args.registered and not args.quick:
        ap.error(f"--part {args.part} 在完整資料上是階段 B：登錄文件 commit 之後加 --registered")
    if args.part in ("rehearse", "test") and not args.recipe and not args.quick:
        ap.error(f"--part {args.part} 需要 --recipe（採用的槓桿）")
    if args.part == "rehearse" and not args.quick and not args.registered:
        ap.error("完整面板的演練是階段 B 的最後一步：需要 --registered")
    folds = tuple(f for f in args.folds.split(",") if f) if args.folds else FOLDS
    for q in folds:
        if q not in FOLDS:
            raise AssertionError(f"{ft.STEP2_FORBIDDEN_MSG}：{q} 不在 {FOLDS[0]}–{FOLDS[-1]}")
    reps = args.reps or (QUICK_REPS if args.quick else REPS)
    paths = Paths(args.quick)
    t_start = time.time()
    if args.part == "assemble":
        part_assemble(paths, reps, folds)
        return 0
    if args.part == "figures":  # 只讀 far_train_dev.json 與 far_train.json，不載入資料、不訓練
        part_figures()
        return 0
    jd, p1 = ft.load_data(args.quick)
    log(f"資料就緒（{time.time() - t_start:.0f} 秒）")
    env = Env(jd, p1, FeatureStore(jd, p1), paths, reps)
    codes = [c for c in args.arms.split(",") if c] if args.arms else list(LEVER_ORDER)
    if args.part == "smoke":
        part_smoke(env, folds if args.folds else (("2020Q4", "2021Q4") if args.quick else folds))
    elif args.part == "base":
        part_base(env, folds)
    elif args.part == "seeds":
        part_seeds(env, folds)
    elif args.part == "lc":
        part_lc(env, tuple(q for q in folds if q in SCREEN_FOLDS))
    elif args.part == "screen":
        part_screen(env, codes, dev_path(paths), tuple(q for q in folds if q in SCREEN_FOLDS))
    elif args.part == "confirm":
        part_confirm(env, dev_path(paths), [c for c in args.arms.split(",") if c] if args.arms else None, tuple(q for q in folds if q in CONFIRM_FOLDS))
    elif args.part == "recipe":
        part_recipe(env, dev_path(paths), [c for c in args.recipe.split(",") if c] if args.recipe else None, tuple(q for q in folds if q in CONFIRM_FOLDS))
    elif args.part == "rehearse":
        res = part_test_like(env, [c for c in args.recipe.split(",") if c] if args.recipe else ["O1", "F"], real_test=False)
        res["runtime_seconds"] = round(time.time() - t_start)
        fj.write(paths.root / "rehearse.json", res)
    elif args.part == "test":
        res = part_test_like(env, [c for c in args.recipe.split(",") if c], real_test=True)
        res["runtime_seconds"] = round(time.time() - t_start)
        res["peak_memory_gb"] = fj.peak_memory_gb()
        tmp = OUT_DIR / "far_train_test.tmp.json"
        fj.write(tmp, res)
        OUT_FINAL.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(tmp), str(OUT_FINAL))
        log(f"完成：{OUT_FINAL}")
    log(f"全部完成（{time.time() - t_start:.0f} 秒）")
    return 0


if __name__ == "__main__":
    sys.exit(main())

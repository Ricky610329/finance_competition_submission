"""FAR-Trans 行為機率模型（階段 1）：擬合、評估、T5 描述。設計與事先登錄的規則：docs/far-trans-model.md。面板由 far_panel.py 產生。

    uv run --with scikit-learn --with lightgbm --with pyarrow python scripts/experiments/far_models.py [--quick] [--parts t1,t2,t3,t5] [--reps 2000] --confirm-final

只用 CPU。每次都會評估 2022 測試期（含 --quick），所以一定要 --confirm-final，否則在載入資料前拒絕。結果（只有彙總，沒有客戶 ID）寫到 docs/experiments/far_models.json。--quick：用 quick/ 面板（10% 的群）、bootstrap 200 次。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import far_panel as fp  # noqa: E402

ROOT = fp.ROOT
OUT_JSON = ROOT / "docs" / "experiments" / "far_models.json"
SEED = 42
HOLDOUT_FRAC = 0.2
EPS = 1e-6
THREADS = os.cpu_count() or 4
BEH = [*fp.BEHAVIOUR_FEATURES, *fp.MARKET_FEATURES]
BEH_NOMKT = list(fp.BEHAVIOUR_FEATURES)
KYC = list(fp.KYC_FEATURES)
BETA_GRID = (1, 2, 5, 10, 20, 50, 100)
DIRICHLET_GRID = (0.5, 1, 2, 5, 10, 20, 50)
GBM_PARAMS = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0,
                  verbose=-1, num_threads=THREADS, seed=SEED)
GBM_ROUNDS, GBM_PATIENCE = 1000, 50
LOG1P_COLS = {"weeks_since_last", "n_tx_1w", "n_tx_4w", "n_tx_13w", "n_tx_52w", "act_wk_4w", "act_wk_13w", "act_wk_52w", "tenure_wk", "n_pos"}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def rj(x: Any, nd: int = 6) -> Any:
    """JSON 友善：numpy → python、浮點數四捨五入、NaN → None。"""
    if isinstance(x, dict):
        return {k: rj(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rj(v, nd) for v in x]
    if isinstance(x, np.ndarray):
        return rj(x.tolist(), nd)
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else round(float(x), nd)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


# ---------------------------------------------------------------------------------------------
# 以群為單位的 bootstrap（配對：同一組權重算所有模型）
# ---------------------------------------------------------------------------------------------


class Est:
    """一個統計量：點估計 + bootstrap 抽樣值。差值用減法。"""

    def __init__(self, point: float, draws: np.ndarray):
        self.point, self.draws = float(point), np.asarray(draws, float)

    def __sub__(self, o: "Est") -> "Est":
        return Est(self.point - o.point, self.draws - o.draws)

    def ci(self) -> tuple[float, float]:
        d = self.draws[np.isfinite(self.draws)]
        return (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))) if d.size else (np.nan, np.nan)

    def to_dict(self) -> dict[str, float]:
        lo, hi = self.ci()
        return {"value": self.point, "lo": lo, "hi": hi}


class Boot:
    """把列歸到群（或週）後，重抽群（有放回、抽 K 個）reps 次。權重矩陣共用，所以所有模型的差值是配對的。"""

    def __init__(self, group: np.ndarray, reps: int, seed: int = SEED):
        uniq, self.code = np.unique(group, return_inverse=True)
        self.K, self.reps = len(uniq), reps
        rng = np.random.default_rng(seed)
        self.W32 = rng.multinomial(self.K, np.full(self.K, 1.0 / self.K), size=reps).astype(np.float32)
        self.W = self.W32.astype(np.float64)

    def sums(self, v: np.ndarray) -> np.ndarray:
        return np.bincount(self.code, weights=np.asarray(v, float), minlength=self.K)

    def ratio(self, num: np.ndarray, den: np.ndarray) -> Est:
        """num、den 是每群的總和：Σnum ÷ Σden。"""
        d = self.W @ den
        with np.errstate(invalid="ignore", divide="ignore"):
            draws = np.where(d > 0, (self.W @ num) / d, np.nan)
        return Est(num.sum() / den.sum() if den.sum() > 0 else np.nan, draws)

    def mean(self, v: np.ndarray) -> Est:
        return self.ratio(self.sums(v), self.sums(np.ones(len(v))))


def binary_metrics(boot: Boot, y: np.ndarray, p: np.ndarray, raw: np.ndarray | None = None, n_bins: int = 10, auc_bins: int = 1024) -> dict[str, Any]:
    """log loss、Brier、ECE（十分位等頻）、AUC（原始分數；1,024 個分位箱）；全部帶群 bootstrap 抽樣值。回傳 {名稱: Est, "reliability": [...]}。"""
    y = y.astype(np.float64)
    p = np.clip(p.astype(np.float64), EPS, 1 - EPS)
    n = boot.sums(np.ones(len(y)))
    ll = boot.ratio(boot.sums(-(y * np.log(p) + (1 - y) * np.log1p(-p))), n)
    br = boot.ratio(boot.sums((p - y) ** 2), n)
    # ECE：Σ_箱 |Σp − Σy| ÷ N；箱界取預測值的十分位
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)[1:-1]))
    b = np.searchsorted(edges, p, side="right")
    nb = len(edges) + 1
    flat = boot.code.astype(np.int64) * nb + b
    sp = np.bincount(flat, weights=p, minlength=boot.K * nb).reshape(boot.K, nb)
    sy = np.bincount(flat, weights=y, minlength=boot.K * nb).reshape(boot.K, nb)
    cnt = np.bincount(flat, minlength=boot.K * nb).reshape(boot.K, nb).astype(np.float64)
    tot = n.sum()
    ece_pt = np.abs(sp.sum(0) - sy.sum(0)).sum() / tot
    ece_dr = np.abs(boot.W @ sp - boot.W @ sy).sum(1) / (boot.W @ n)
    rel = [{"mean_pred": float(sp[:, j].sum() / cnt[:, j].sum()), "mean_obs": float(sy[:, j].sum() / cnt[:, j].sum()), "n": int(cnt[:, j].sum())} for j in range(nb) if cnt[:, j].sum() > 0]
    # AUC：每群的 (正例、負例) 分箱直方圖，加權相加後由累積負例數算
    s = (p if raw is None else raw).astype(np.float64)
    e2 = np.unique(np.quantile(s, np.linspace(0, 1, auc_bins + 1)[1:-1]))
    bb = np.searchsorted(e2, s, side="right")
    nbb = len(e2) + 1
    fl = boot.code.astype(np.int64) * nbb + bb
    pos = np.bincount(fl, weights=y, minlength=boot.K * nbb).reshape(boot.K, nbb).astype(np.float32)
    neg = np.bincount(fl, weights=1 - y, minlength=boot.K * nbb).reshape(boot.K, nbb).astype(np.float32)

    def auc_from(P: np.ndarray, N: np.ndarray) -> np.ndarray:
        P, N = np.atleast_2d(P).astype(np.float64), np.atleast_2d(N).astype(np.float64)
        below = np.cumsum(N, axis=1) - N
        return (P * (below + 0.5 * N)).sum(1) / (P.sum(1) * N.sum(1))

    auc_pt = auc_from(pos.sum(0), neg.sum(0))[0]
    draws = []
    for i in range(0, boot.reps, 250):
        w = boot.W32[i:i + 250]
        draws.append(auc_from(w @ pos, w @ neg))
    return {"logloss": ll, "brier": br, "ece": Est(ece_pt, ece_dr), "auc": Est(auc_pt, np.concatenate(draws)), "reliability": rel}


def summarize(m: dict[str, Any]) -> dict[str, Any]:
    out = {k: v.to_dict() for k, v in m.items() if isinstance(v, Est)}
    out["reliability"] = m["reliability"]
    return out


def compare(simple: dict[str, Any], complex_: dict[str, Any]) -> dict[str, Any]:
    """較簡單 vs 較複雜；正值 = 較複雜較好（loss 取 simple − complex，AUC 取 complex − simple）。"""
    return {"logloss_gain": (simple["logloss"] - complex_["logloss"]).to_dict(), "brier_gain": (simple["brier"] - complex_["brier"]).to_dict(),
            "auc_gain": (complex_["auc"] - simple["auc"]).to_dict()}


# ---------------------------------------------------------------------------------------------
# 模型零件
# ---------------------------------------------------------------------------------------------


def iso_fit(score_va: np.ndarray, y_va: np.ndarray):
    from sklearn.isotonic import IsotonicRegression

    return IsotonicRegression(y_min=EPS, y_max=1 - EPS, out_of_bounds="clip", increasing=True).fit(score_va, y_va)


def fit_gbm(X_tr, y_tr, X_va, y_va, names, objective="binary", num_class=None, w_tr=None, w_va=None):
    import lightgbm as lgb

    params = {**GBM_PARAMS, "objective": objective, **({"num_class": num_class, "metric": "multi_logloss"} if num_class else {"metric": "binary_logloss"})}
    dtr = lgb.Dataset(X_tr, y_tr, weight=w_tr, feature_name=list(names), free_raw_data=True)
    dva = lgb.Dataset(X_va, y_va, weight=w_va, reference=dtr)
    b = lgb.train(params, dtr, GBM_ROUNDS, valid_sets=[dva], callbacks=[lgb.early_stopping(GBM_PATIENCE, verbose=False)])
    return b, b.best_iteration


class Prep:
    """邏輯迴歸的前處理：次數取 log1p、unreal_pct 夾在 [−1, 3]、缺值補訓練期中位數並附缺值旗標、標準化。"""

    def __init__(self, names: list[str]):
        self.names = list(names)

    def _t(self, X: np.ndarray) -> np.ndarray:
        X = X.astype(np.float64).copy()
        for j, c in enumerate(self.names):
            if c in LOG1P_COLS:
                X[:, j] = np.log1p(np.maximum(X[:, j], 0))
            elif c == "unreal_pct":
                X[:, j] = np.clip(X[:, j], -1, 3)
        return X

    def fit(self, X: np.ndarray) -> "Prep":
        T = self._t(X)
        self.med = np.nanmedian(T, axis=0)
        self.nan_cols = [j for j in range(T.shape[1]) if np.isnan(T[:, j]).any()]
        F = self._fill(T)
        self.mu, self.sd = F.mean(0), F.std(0)
        self.sd[self.sd == 0] = 1.0
        return self

    def _fill(self, T: np.ndarray) -> np.ndarray:
        ind = np.isnan(T[:, self.nan_cols]).astype(np.float64) if self.nan_cols else np.empty((len(T), 0))
        return np.hstack([np.where(np.isnan(T), self.med, T), ind])

    def transform(self, X: np.ndarray) -> np.ndarray:
        F = self._fill(self._t(X))
        k = len(self.names)
        F[:, :k] = (F[:, :k] - self.mu[:k]) / self.sd[:k]
        return F.astype(np.float32)


LOGISTIC_MAX_ITER = 300
LOGISTIC_ITERS: dict[str, int] = {}  # 各邏輯迴歸實際用了幾次迭代（等於 LOGISTIC_MAX_ITER 就是沒收斂）


def fit_logistic(X_tr: np.ndarray, y_tr: np.ndarray, names: list[str], tag: str, sample_weight=None):
    from sklearn.linear_model import LogisticRegression

    prep = Prep(names).fit(X_tr)
    Z = prep.transform(X_tr)
    clf = LogisticRegression(C=1.0, max_iter=LOGISTIC_MAX_ITER, tol=1e-4, solver="lbfgs")
    clf.fit(Z, y_tr, sample_weight=sample_weight)
    LOGISTIC_ITERS[tag] = int(np.max(clf.n_iter_))
    return prep, clf


def pick_beta(y_va: np.ndarray, k: np.ndarray, n: np.ndarray, p0: float) -> tuple[float, dict[float, float]]:
    """Beta 強度 a：以驗證期 log loss 選（候選 BETA_GRID）。"""
    res = {}
    for a in BETA_GRID:
        p = np.clip((k + a * p0) / (n + a), EPS, 1 - EPS)
        res[a] = float(-(y_va * np.log(p) + (1 - y_va) * np.log1p(-p)).mean())
    return min(res, key=res.get), res


# ---------------------------------------------------------------------------------------------
# T1
# ---------------------------------------------------------------------------------------------


def split_rows(panel: pd.DataFrame, train_ok: np.ndarray, test_ok: np.ndarray, extra: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = panel["split1"].to_numpy()
    ex = np.ones(len(panel), bool) if extra is None else extra
    return np.flatnonzero((s == 0) & train_ok & ex), np.flatnonzero((s == 1) & train_ok & ex), np.flatnonzero((s == 2) & test_ok & ex)


def run_t1(panel: pd.DataFrame, train_ok: np.ndarray, test_ok: np.ndarray, reps: int, full: bool, label: str) -> dict[str, Any]:
    """T1：模型階梯。full = False（客戶 holdout 流程 B）只跑 M1、M1v、M2、M2v、M4、M4k。"""
    log(f"T1 {label}：開始")
    tr, va, te = split_rows(panel, train_ok, test_ok)
    y = panel["y_trade"].to_numpy()
    boot = Boot(panel["cluster"].to_numpy()[te], reps)
    yt, yv = y[te], y[va]
    preds: dict[str, tuple[np.ndarray, np.ndarray]] = {}  # 名稱 → (原始分數, 重校後機率)
    info: dict[str, Any] = {"rows": {"train": len(tr), "val": len(va), "test": len(te)}, "positive_rate": {"train": float(y[tr].mean()), "val": float(yv.mean()), "test": float(yt.mean())},
                            "test_customers": int(np.unique(panel["cid"].to_numpy()[te]).size), "test_clusters": boot.K}
    p0 = float(y[tr].mean())
    preds["M1"] = (np.full(len(te), p0), np.full(len(te), p0))
    pv = float(yv.mean())
    preds["M1v"] = (np.full(len(te), pv), np.full(len(te), pv))
    k, n = panel["own_k"].to_numpy(), panel["own_n"].to_numpy()
    a, grid = pick_beta(yv, k[va], n[va], p0)
    info["beta_strength"] = {"chosen": a, "val_logloss": grid}

    def own(ix):
        return (k[ix] + a * p0) / (n[ix] + a)

    raw_own_te = own(te)
    preds["M2"] = (raw_own_te, raw_own_te)
    iso = iso_fit(own(va), yv)
    preds["M2v"] = (raw_own_te, iso.predict(raw_own_te))

    def gbm(name, cols, tr_ix=tr, va_ix=va, te_ix=te):
        X = panel[cols].to_numpy(np.float32)
        t0 = time.time()
        bst, bi = fit_gbm(X[tr_ix], y[tr_ix], X[va_ix], y[va_ix], cols)
        raw_va, raw_te = bst.predict(X[va_ix], num_iteration=bi), bst.predict(X[te_ix], num_iteration=bi)
        iso_ = iso_fit(raw_va, y[va_ix])
        log(f"  {name}: {bi} 棵、{time.time() - t0:.0f} 秒")
        info.setdefault("gbm_rounds", {})[name] = bi
        imp = dict(zip(cols, bst.feature_importance("gain").tolist()))
        tot = sum(imp.values()) or 1.0
        info.setdefault("gbm_gain_share", {})[name] = {c: v / tot for c, v in sorted(imp.items(), key=lambda kv: -kv[1])[:12]}
        return raw_te, iso_.predict(raw_te)

    if full:
        X = panel[BEH].to_numpy(np.float32)
        t0 = time.time()
        prep, clf = fit_logistic(X[tr], y[tr], BEH, "T1_M3")
        raw_va = clf.predict_proba(prep.transform(X[va]))[:, 1]
        raw_te = clf.predict_proba(prep.transform(X[te]))[:, 1]
        preds["M3"] = (raw_te, iso_fit(raw_va, yv).predict(raw_te))
        log(f"  M3 邏輯迴歸：{time.time() - t0:.0f} 秒")
    preds["M4"] = gbm("M4", BEH)
    preds["M4k"] = gbm("M4k", [*BEH, *KYC])
    if full:
        preds["M4c"] = gbm("M4c", KYC)
        preds["M4x"] = gbm("M4x", BEH_NOMKT)

    metrics = {name: binary_metrics(boot, yt, p, raw) for name, (raw, p) in preds.items()}
    out: dict[str, Any] = {"info": info, "models": {k_: summarize(v) for k_, v in metrics.items()}}
    pairs = {"a_M4_vs_M2v": ("M2v", "M4"), "a2_M4_vs_M2": ("M2", "M4"), "b_M4k_vs_M4": ("M4", "M4k")}
    if full:
        pairs |= {"c_M4c_vs_M1v": ("M1v", "M4c"), "c2_M4c_vs_M1": ("M1", "M4c"), "d_M4_vs_M3": ("M3", "M4"), "e1_M2v_vs_M1v": ("M1v", "M2v"), "e2_M3_vs_M2v": ("M2v", "M3"),
                  "x_M4_vs_M4x": ("M4x", "M4")}
    out["comparisons"] = {name: compare(metrics[s], metrics[c]) for name, (s, c) in pairs.items()}
    if full:  # 時間區塊 bootstrap：重抽測試週（log loss）
        wb = Boot(panel["week"].to_numpy()[te], reps, seed=SEED + 1)
        ev = {}
        for name, (s, c) in {"a_M4_vs_M2v": ("M2v", "M4"), "b_M4k_vs_M4": ("M4", "M4k"), "c_M4c_vs_M1v": ("M1v", "M4c"), "d_M4_vs_M3": ("M3", "M4")}.items():
            def ll(nm):
                p = np.clip(preds[nm][1], EPS, 1 - EPS)
                return wb.mean(-(yt * np.log(p) + (1 - yt) * np.log1p(-p)))
            ev[name] = (ll(s) - ll(c)).to_dict()
        out["comparisons_week_block_bootstrap_logloss"] = ev
        out["test_weeks"] = wb.K
        # 每月的實際與預測平均（M4）：看有沒有隨時間漂移
        month = panel["week_end"].dt.to_period("M").astype(str).to_numpy()[te]
        dfm = pd.DataFrame({"month": month, "y": yt, "M1v": preds["M1v"][1], "M4": preds["M4"][1]}).groupby("month").mean()
        out["monthly_mean_test"] = {m: {"obs": float(r["y"]), "M1v": float(r["M1v"]), "M4": float(r["M4"])} for m, r in dfm.iterrows()}
        # 各客群（確認的風險等級）的校準：實際 vs M4 預測
        risk = np.where((panel["kyc_risk_pred"].to_numpy()[te] == 0) & (panel["kyc_risk_na"].to_numpy()[te] == 0), panel["kyc_risk"].to_numpy()[te], -1)
        names = {0: "Conservative", 1: "Income", 2: "Balanced", 3: "Aggressive", -1: "predicted_or_NA"}
        out["by_risk_test"] = {names[r]: {"n": int((risk == r).sum()), "obs": float(yt[risk == r].mean()), "M4": float(preds["M4"][1][risk == r].mean()), "M1v": float(pv)} for r in names if (risk == r).any()}
        out["sensitivity_kyc_clean"] = kyc_sensitivity(panel, train_ok, test_ok, reps, preds, te)
        out["exploratory_by_ever_traded"] = by_ever_traded(panel, te, yt, preds)
    return out


def by_ever_traded(panel: pd.DataFrame, te: np.ndarray, yt: np.ndarray, preds: dict) -> dict[str, Any]:
    """【探索，事後加入，沒有事先登錄】把測試列分成「到原點週為止交易過」與「從沒交易過」（期初載入但沒有行為交易的客戶），各自的點估計。"""
    from sklearn.metrics import roc_auc_score

    et = panel["ever_traded"].to_numpy()[te]
    res: dict[str, Any] = {}
    for name, m in (("ever_traded", et == 1), ("never_traded", et == 0)):
        e: dict[str, Any] = {"rows": int(m.sum()), "share_of_rows": float(m.mean()), "positive_rate": float(yt[m].mean()), "models": {}}
        for k in ("M1v", "M2v", "M3", "M4", "M4k"):
            if k not in preds:
                continue
            p = np.clip(preds[k][1][m], EPS, 1 - EPS)
            e["models"][k] = {"logloss": float(-(yt[m] * np.log(p) + (1 - yt[m]) * np.log1p(-p)).mean()), "auc": float(roc_auc_score(yt[m], preds[k][0][m])) if k != "M1v" else 0.5}
        res[name] = e
    return res


def kyc_sensitivity(panel: pd.DataFrame, train_ok: np.ndarray, test_ok: np.ndarray, reps: int, preds: dict, te: np.ndarray) -> dict[str, Any]:
    """S1：只評估 kyc_clean = 1 的測試列（模型不變）。S2：只用 kyc_clean = 1 的訓練與驗證列重新訓練三個 GBM，再評估。"""
    y = panel["y_trade"].to_numpy()
    clean = panel["kyc_clean"].to_numpy() == 1
    sel = clean[te]
    yt = y[te][sel]
    boot = Boot(panel["cluster"].to_numpy()[te][sel], reps, seed=SEED + 2)
    res: dict[str, Any] = {"test_rows_clean": int(sel.sum()), "test_rows": int(len(te))}
    m1 = {n: binary_metrics(boot, yt, preds[n][1][sel], preds[n][0][sel]) for n in ("M1v", "M4", "M4k", "M4c")}
    res["S1"] = {"comparisons": {"b_M4k_vs_M4": compare(m1["M4"], m1["M4k"]), "c_M4c_vs_M1v": compare(m1["M1v"], m1["M4c"])}, "models": {n: summarize(v) for n, v in m1.items()}}
    tr, va, te2 = split_rows(panel, train_ok, test_ok, clean)
    boot2 = Boot(panel["cluster"].to_numpy()[te2], reps, seed=SEED + 3)
    yt2, yv2 = y[te2], y[va]
    pv2 = float(yv2.mean())
    p2: dict[str, tuple[np.ndarray, np.ndarray]] = {"M1v": (np.full(len(te2), pv2), np.full(len(te2), pv2))}
    for name, cols in (("M4", BEH), ("M4k", [*BEH, *KYC]), ("M4c", KYC)):
        X = panel[cols].to_numpy(np.float32)
        bst, bi = fit_gbm(X[tr], y[tr], X[va], y[va], cols)
        raw = bst.predict(X[te2], num_iteration=bi)
        p2[name] = (raw, iso_fit(bst.predict(X[va], num_iteration=bi), yv2).predict(raw))
        log(f"  S2 {name}: {bi} 棵")
    m2 = {n: binary_metrics(boot2, yt2, p, r) for n, (r, p) in p2.items()}
    res["S2"] = {"rows": {"train": len(tr), "val": len(va), "test": len(te2)}, "positive_rate_test": float(yt2.mean()),
                 "comparisons": {"b_M4k_vs_M4": compare(m2["M4"], m2["M4k"]), "c_M4c_vs_M1v": compare(m2["M1v"], m2["M4c"])}, "models": {n: summarize(v) for n, v in m2.items()}}
    return res


# ---------------------------------------------------------------------------------------------
# T2
# ---------------------------------------------------------------------------------------------


def mc_metrics(boot: Boot, Y: np.ndarray, P: np.ndarray, soft: bool) -> dict[str, Any]:
    """Y：(n, 3) 的 one-hot（T2a）或比例（T2b）；P：(n, 3) 的機率。回傳 log loss（交叉熵）與 Brier（平方誤差和）。"""
    P = np.clip(P, EPS, 1.0)
    P = P / P.sum(1, keepdims=True)
    n = boot.sums(np.ones(len(P)))
    ce = boot.ratio(boot.sums(-(Y * np.log(P)).sum(1)), n)
    br = boot.ratio(boot.sums(((P - Y) ** 2).sum(1)), n)
    return {"logloss": ce, "brier": br}


def class_ece(Y: np.ndarray, P: np.ndarray, n_bins: int = 10) -> list[float]:
    out = []
    for k in range(P.shape[1]):
        p, y = P[:, k], Y[:, k]
        edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)[1:-1]))
        b = np.searchsorted(edges, p, side="right")
        out.append(float(sum(abs(p[b == j].sum() - y[b == j].sum()) for j in range(len(edges) + 1)) / len(p)))
    return out


def dirichlet_own(counts: np.ndarray, prior: np.ndarray, a: float, mass: np.ndarray | None = None) -> np.ndarray:
    """(counts + a·prior) ÷ (Σcounts + a)；mass 給定時，counts 先正規化成比例再乘 mass（T2b：以買進週數當有效樣本數）。"""
    if mass is None:
        return (counts + a * prior) / (counts.sum(1, keepdims=True) + a)
    tot = counts.sum(1, keepdims=True)
    share = np.where(tot > 0, counts / np.maximum(tot, 1e-12), prior)
    m = np.where(tot[:, 0] > 0, mass, 0.0)[:, None]
    return (m * share + a * prior) / (m + a)


def run_t2(panel: pd.DataFrame, reps: int) -> dict[str, Any]:
    log("T2：開始")
    out: dict[str, Any] = {}
    ok = np.ones(len(panel), bool)
    ycls = panel["y_class"].to_numpy()
    bvc = ["bv_next_stock", "bv_next_fund", "bv_next_bond"]
    bv = panel[bvc].to_numpy(np.float64)
    bsum = bv.sum(1)
    for tname, rows_mask in (("T2a", ycls >= 0), ("T2b", bsum > 0)):
        tr, va, te = (np.flatnonzero(m & rows_mask) for m in ((panel["split1"].to_numpy() == s) for s in (0, 1, 2)))
        if tname == "T2a":
            Y = np.eye(3)[np.maximum(ycls, 0)]
            counts = panel[["cum_buyonly", "cum_sellonly", "cum_both"]].to_numpy(np.float64)
            mass = None
        else:
            Y = bv / np.maximum(bsum, 1e-12)[:, None]
            counts = panel[["cum_bv_stock", "cum_bv_fund", "cum_bv_bond"]].to_numpy(np.float64)
            mass = (panel["cum_buyonly"] + panel["cum_both"]).to_numpy(np.float64)
        boot = Boot(panel["cluster"].to_numpy()[te], reps, seed=SEED + 4)
        prior = Y[tr].mean(0)
        priorv = Y[va].mean(0)
        preds = {"B": np.tile(prior, (len(te), 1)), "Bv": np.tile(priorv, (len(te), 1))}
        grid = DIRICHLET_GRID if tname == "T2a" else (0.5, 1, 2, 5, 10, 20, 50)
        res = {}
        for a in grid:
            P = np.clip(dirichlet_own(counts[va], prior, a, None if mass is None else mass[va]), EPS, 1)
            res[a] = float(-(Y[va] * np.log(P)).sum(1).mean())
        a_best = min(res, key=res.get)
        preds["O"] = dirichlet_own(counts[te], prior, a_best, None if mass is None else mass[te])
        info = {"rows": {"train": len(tr), "val": len(va), "test": len(te)}, "prior_train": prior, "prior_val": priorv, "test_mean": Y[te].mean(0), "dirichlet_strength": {"chosen": a_best, "val_logloss": res}}
        # 邏輯迴歸與 LightGBM：T2b 用「展開成 3 列、權重 = 比例」的軟標籤
        from sklearn.linear_model import LogisticRegression

        def expand(ix):
            X = np.repeat(np.arange(len(ix)), 3)
            lab = np.tile(np.arange(3), len(ix))
            w = Y[ix].reshape(-1)
            keep = w > 0
            return X[keep], lab[keep], w[keep]

        for name, cols in (("L", BEH), ("G", BEH), ("Gk", [*BEH, *KYC])):
            Xall = panel[cols].to_numpy(np.float32)
            t0 = time.time()
            if tname == "T2a":
                Xtr, ytr, wtr = Xall[tr], ycls[tr], None
                Xva, yva, wva = Xall[va], ycls[va], None
            else:
                ex_tr, lab_tr, w_tr = expand(tr)
                ex_va, lab_va, w_va = expand(va)
                Xtr, ytr, wtr = Xall[tr][ex_tr], lab_tr, w_tr
                Xva, yva, wva = Xall[va][ex_va], lab_va, w_va
            if name == "L":
                prep = Prep(cols).fit(Xall[tr])
                clf = LogisticRegression(C=1.0, max_iter=LOGISTIC_MAX_ITER, tol=1e-4)
                clf.fit(prep.transform(Xtr), ytr, sample_weight=wtr)
                LOGISTIC_ITERS[f"{tname}_L"] = int(np.max(clf.n_iter_))
                preds[name] = clf.predict_proba(prep.transform(Xall[te]))
            else:
                bst, bi = fit_gbm(Xtr, ytr, Xva, yva, cols, objective="multiclass", num_class=3, w_tr=wtr, w_va=wva)
                preds[name] = bst.predict(Xall[te], num_iteration=bi)
                info.setdefault("gbm_rounds", {})[name] = bi
            log(f"  {tname} {name}: {time.time() - t0:.0f} 秒")
        mets = {n: mc_metrics(boot, Y[te], P, tname == "T2b") for n, P in preds.items()}
        res_models = {n: {**{k: v.to_dict() for k, v in m.items()}, "ece_per_class": class_ece(Y[te], preds[n])} for n, m in mets.items()}
        pairs = {"O_vs_B": ("B", "O"), "L_vs_O": ("O", "L"), "G_vs_O": ("O", "G"), "G_vs_L": ("L", "G"), "Gk_vs_G": ("G", "Gk"), "O_vs_Bv": ("Bv", "O")}
        comps = {k: {"logloss_gain": (mets[s]["logloss"] - mets[c]["logloss"]).to_dict(), "brier_gain": (mets[s]["brier"] - mets[c]["brier"]).to_dict()} for k, (s, c) in pairs.items()}
        out[tname] = {"info": info, "models": res_models, "comparisons": comps, "class_names": list(fp.CLASS_NAMES) if tname == "T2a" else list(fp.CATEGORY_NAME)}
    return out


# ---------------------------------------------------------------------------------------------
# T3
# ---------------------------------------------------------------------------------------------

POS_FEATURES = ["ret", "abs_ret", "is_gain", "pos_value_log", "value_share", "age_wk", "cat"]


def t3_dataset(panel: pd.DataFrame, pos: pd.DataFrame, cfg: fp.Config) -> pd.DataFrame:
    """部位週（報酬 ≤ −10% 或 ≥ +10%，目標窗口完整）接上同一客戶週的面板特徵。"""
    kp = panel["cid"].to_numpy(np.int64) * 300 + panel["week"].to_numpy()
    sel = np.isfinite(pos["ret"].to_numpy()) & ((pos["ret"].to_numpy() <= cfg.loss_thr) | (pos["ret"].to_numpy() >= cfg.gain_thr))
    pos = pos[sel].reset_index(drop=True)
    kq = pos["cid"].to_numpy(np.int64) * 300 + pos["week"].to_numpy()
    idx = np.searchsorted(kp, kq)
    if not (kp[idx] == kq).all():
        raise ValueError("持倉列對不到面板列")
    cols = ["cluster", "week", "week_end", "kyc_clean", "kyc_risk", "kyc_risk_pred", "kyc_risk_na", "kyc_cap", "kyc_cap_pred", "kyc_cap_na", *BEH, *KYC]
    d = panel.iloc[idx][list(dict.fromkeys(cols))].reset_index(drop=True)
    d["cid"] = pos["cid"].to_numpy()
    d["ret"] = pos["ret"].to_numpy()
    d["abs_ret"] = np.abs(d["ret"])
    d["is_gain"] = (d["ret"] >= cfg.gain_thr).astype(np.float32)
    d["pos_value_log"] = np.log1p(pos["value"].to_numpy()).astype(np.float32)
    d["value_share"] = np.clip(pos["value"].to_numpy() / np.maximum(np.expm1(d["hold_value_log"].to_numpy(np.float64)), 1e-9), 0, 1).astype(np.float32)
    d["age_wk"] = pos["age_wk"].to_numpy(np.float32)
    d["cat"] = pos["cat"].to_numpy(np.float32)
    d["cost_open"] = pos["cost_open"].to_numpy()
    d["y"] = pos["y_sell4"].to_numpy()
    d["split4"] = pos["split4"].to_numpy()
    return d


RISK_NAME = {0: "Conservative", 1: "Income", 2: "Balanced", 3: "Aggressive"}


def risk_group(d: pd.DataFrame) -> np.ndarray:
    return np.where((d["kyc_risk_pred"].to_numpy() == 0) & (d["kyc_risk_na"].to_numpy() == 0), d["kyc_risk"].to_numpy(), -1)


def disposition(boot: Boot, d: pd.DataFrame, mask: np.ndarray) -> dict[str, Any]:
    """合併與同客戶同週的處分效果指標（群 bootstrap）。boot 的列必須和 d 一一對應。"""
    g, l_ = mask & (d["is_gain"].to_numpy() == 1), mask & (d["is_gain"].to_numpy() == 0)
    y = d["y"].to_numpy(float)
    sg, ng, sl, nl = boot.sums(y * g), boot.sums(g.astype(float)), boot.sums(y * l_), boot.sums(l_.astype(float))
    pg, pl = boot.ratio(sg, ng), boot.ratio(sl, nl)
    res = {"n_gain": int(g.sum()), "n_loss": int(l_.sum()), "p_sell_gain": pg.to_dict(), "p_sell_loss": pl.to_dict(), "diff_gain_minus_loss": (pg - pl).to_dict()}
    if g.sum() and l_.sum():
        ratio = Est(pg.point / pl.point if pl.point > 0 else np.nan, np.where(pl.draws > 0, pg.draws / pl.draws, np.nan))
        res["ratio_gain_over_loss"] = ratio.to_dict()
    # 同客戶同週：該週同時有獲利與虧損部位的 (客戶, 週)，賣出率差（獲利 − 虧損）
    key = d["cid"].to_numpy(np.int64) * 300 + d["week"].to_numpy()
    df = pd.DataFrame({"k": key[mask], "g": g[mask].astype(float), "l": l_[mask].astype(float), "yg": (y * g)[mask], "yl": (y * l_)[mask], "code": boot.code[mask]})
    agg = df.groupby("k").agg(g=("g", "sum"), l=("l", "sum"), yg=("yg", "sum"), yl=("yl", "sum"), code=("code", "first"))
    agg = agg[(agg["g"] > 0) & (agg["l"] > 0)]
    diff = agg["yg"] / agg["g"] - agg["yl"] / agg["l"]
    cs = np.bincount(agg["code"].to_numpy(), weights=diff.to_numpy(), minlength=boot.K)
    cn = np.bincount(agg["code"].to_numpy(), minlength=boot.K).astype(float)
    res["within_customer_week"] = {"n_customer_weeks": int(len(agg)), "diff_gain_minus_loss": boot.ratio(cs, cn).to_dict() if len(agg) else None}
    return res


def run_t3(panel: pd.DataFrame, pos: pd.DataFrame, cfg: fp.Config, reps: int, last_full: int) -> dict[str, Any]:
    log("T3：建資料")
    d = t3_dataset(panel, pos, cfg)
    del pos
    valid = (d["week"].to_numpy() + 4 <= last_full)
    risk = risk_group(d)
    small = d[["cid", "week", "is_gain", "y", "cluster"]]
    out: dict[str, Any] = {"definition": f"報酬 ≤ {cfg.loss_thr:.0%} 或 ≥ +{cfg.gain_thr:.0%} 的部位週；目標 = t+1 到 t+4 週內有賣該部位", "rows_total_valid_window": int(valid.sum())}
    s4 = d["split4"].to_numpy()
    primary = d["cost_open"].to_numpy() == 0
    # ---- 描述性：處分效果 ----
    disp: dict[str, Any] = {}
    for pop_name, pop in (("primary_cost_from_behaviour_buys", primary), ("secondary_all_positions", np.ones(len(d), bool))):
        for per_name, per in (("test_period", s4 == 2), ("all_periods", valid)):
            m = pop & per & valid
            boot = Boot(d["cluster"].to_numpy()[m], reps, seed=SEED + 5)
            dm = small.loc[m].reset_index(drop=True)
            entry = {"pooled": disposition(boot, dm, np.ones(len(dm), bool))}
            rk = risk[m]
            entry["by_risk"] = {RISK_NAME[r]: disposition(boot, dm, rk == r) for r in RISK_NAME if (rk == r).sum() > 200}
            disp.setdefault(pop_name, {})[per_name] = entry
    out["disposition"] = disp
    log("T3：處分效果完成；擬合模型")
    # ---- 模型 ----
    pm = primary
    tr, va, te = np.flatnonzero((s4 == 0) & pm), np.flatnonzero((s4 == 1) & pm), np.flatnonzero((s4 == 2) & pm)
    y = d["y"].to_numpy()
    yt, yv = y[te], y[va]
    boot = Boot(d["cluster"].to_numpy()[te], reps, seed=SEED + 6)
    p0, pv = float(y[tr].mean()), float(yv.mean())
    preds: dict[str, tuple[np.ndarray, np.ndarray]] = {"M1": (np.full(len(te), p0),) * 2, "M1v": (np.full(len(te), pv),) * 2}
    out["info"] = {"rows": {"train": len(tr), "val": len(va), "test": len(te)}, "positive_rate": {"train": p0, "val": pv, "test": float(yt.mean())}}
    gl_cols = ["is_gain", "abs_ret"]
    Xg = d[gl_cols].to_numpy(np.float32)
    prep, clf = fit_logistic(Xg[tr], y[tr], gl_cols, "T3_GL")
    raw_va, raw_te = clf.predict_proba(prep.transform(Xg[va]))[:, 1], clf.predict_proba(prep.transform(Xg[te]))[:, 1]
    preds["GL"] = (raw_te, iso_fit(raw_va, yv).predict(raw_te))
    lcols = [*POS_FEATURES, *BEH]
    Xl = d[lcols].to_numpy(np.float32)
    prep, clf = fit_logistic(Xl[tr], y[tr], lcols, "T3_L")
    raw_va, raw_te = clf.predict_proba(prep.transform(Xl[va]))[:, 1], clf.predict_proba(prep.transform(Xl[te]))[:, 1]
    preds["L"] = (raw_te, iso_fit(raw_va, yv).predict(raw_te))
    for name, cols in (("G", lcols), ("Gk", [*lcols, *KYC])):
        X = d[cols].to_numpy(np.float32)
        bst, bi = fit_gbm(X[tr], y[tr], X[va], y[va], cols)
        raw_va, raw_te = bst.predict(X[va], num_iteration=bi), bst.predict(X[te], num_iteration=bi)
        preds[name] = (raw_te, iso_fit(raw_va, yv).predict(raw_te))
        out["info"].setdefault("gbm_rounds", {})[name] = bi
        log(f"  T3 {name}: {bi} 棵")
    mets = {n: binary_metrics(boot, yt, p, r) for n, (r, p) in preds.items()}
    out["models"] = {n: summarize(m) for n, m in mets.items()}
    pairs = {"GL_vs_M1v": ("M1v", "GL"), "L_vs_GL": ("GL", "L"), "G_vs_GL": ("GL", "G"), "G_vs_L": ("L", "G"), "Gk_vs_G": ("G", "Gk")}
    out["comparisons"] = {k: compare(mets[s], mets[c]) for k, (s, c) in pairs.items()}
    return out


# ---------------------------------------------------------------------------------------------
# T5：崩盤與回檔窗口的群體描述
# ---------------------------------------------------------------------------------------------


def window_weeks(cfg: fp.Config, last_full: int, idx_level: pd.Series) -> dict[str, dict[str, Any]]:
    """窗口（以目標週編號列出）：2019 基準、2020 崩盤、2022 回檔（由指數機械決定）。"""
    wk = lambda d: int(fp.week_of([pd.Timestamp(d)], cfg.start)[0])  # noqa: E731
    base = [w for w in range(wk("2019-01-01"), wk("2019-12-31") + 1) if fp.week_start([w], cfg.start)[0] >= pd.Timestamp("2019-01-01") and fp.week_end([w], cfg.start)[0] <= pd.Timestamp("2019-12-31")]
    crash = list(range(wk("2020-02-24"), wk("2020-04-05") + 1))
    sundays = fp.week_end(np.arange(0, last_full + 1), cfg.start)
    days = pd.date_range(cfg.start, sundays[-1], freq="D")
    lvl = idx_level.reindex(idx_level.index.union(days)).sort_index().ffill().reindex(days).loc[sundays].to_numpy()
    w22 = [w for w in range(last_full + 1) if sundays[w] >= pd.Timestamp("2022-01-02")]
    peak = w22[int(np.argmax(lvl[w22]))]
    after = [w for w in range(peak + 1, last_full + 1)]
    out = {"base_2019": {"weeks": base}, "crash_2020": {"weeks": crash}}
    if after:
        trough = after[int(np.argmin(lvl[after]))]
        out["drawdown_2022"] = {"weeks": list(range(peak + 1, trough + 1)), "peak_week_sunday": str(sundays[peak].date()), "trough_week_sunday": str(sundays[trough].date()),
                                "index_peak_to_trough": float(lvl[trough] / lvl[peak] - 1.0)}
    else:
        out["drawdown_2022"] = {"weeks": [], "note": "高點週是最後一週，無回檔窗口"}
    for k, v in out.items():
        if v["weeks"]:
            v["monday"], v["sunday"] = str(fp.week_start([v["weeks"][0]], cfg.start)[0].date()), str(fp.week_end([v["weeks"][-1]], cfg.start)[0].date())
    return out


def run_t5(panel: pd.DataFrame, customers: pd.DataFrame, raw_dir: Path, cfg: fp.Config, last_full: int, reps: int, min_customers: int = 100, min_buys: int = 50) -> dict[str, Any]:
    log("T5：開始")
    tx, ci, ai, cp = fp.load_raw(raw_dir)
    del ci
    tx["date"] = pd.to_datetime(tx["date"]).dt.normalize()
    cmap = pd.Series(customers["cid"].to_numpy(), index=customers["customerID"])
    tx["cid"] = tx["customerID"].map(cmap)
    tx = tx[tx["cid"].notna() & (tx["date"] != cfg.open_date)].copy()
    tx["cid"] = tx["cid"].astype(np.int64)
    tx["week"] = fp.week_of(tx["date"], cfg.start)
    tx = tx[tx["week"] <= last_full]
    stocks = set(ai.loc[ai["assetCategory"] == "Stock", "ISIN"])
    idx_level = fp.market_index(cp, stocks)
    wins = window_weeks(cfg, last_full, idx_level)
    # 面板列：目標週 = week + 1；KYC 取原點週
    kp = panel["cid"].to_numpy(np.int64) * 300 + panel["week"].to_numpy()
    tx["isbuy"] = (tx["transactionType"] == "Buy").astype(np.int64)
    cnt = tx.groupby(["cid", "week"]).agg(nb=("isbuy", "sum"), n=("isbuy", "size")).reset_index()
    cnt["ns"] = cnt["n"] - cnt["nb"]
    ck = cnt["cid"].to_numpy() * 300 + cnt["week"].to_numpy()  # groupby 已依 (cid, week) 排序
    tk = kp + 1
    ix_c = np.minimum(np.searchsorted(ck, tk), len(ck) - 1)
    hit = ck[ix_c] == tk
    nb = np.where(hit, cnt["nb"].to_numpy()[ix_c], 0)
    ns = np.where(hit, cnt["ns"].to_numpy()[ix_c], 0)
    conf_r = (panel["kyc_risk_pred"].to_numpy() == 0) & (panel["kyc_risk_na"].to_numpy() == 0)
    conf_c = (panel["kyc_cap_pred"].to_numpy() == 0) & (panel["kyc_cap_na"].to_numpy() == 0)
    risk = np.where(conf_r, panel["kyc_risk"].to_numpy(), -1).astype(int)
    cap = np.where(conf_c, panel["kyc_cap"].to_numpy(), -1).astype(int)
    # 逢低買進：買進當日收盤 ≤ 過去 56 日曆日最高收盤的 90%
    px = cp.pivot_table(index="date", columns="ISIN", values="closePrice", aggfunc="last")
    days = pd.date_range(px.index.min(), px.index.max(), freq="D")
    px = px.reindex(days)
    dd = px / px.rolling(56, min_periods=1).max() - 1.0
    dd_long = dd.stack()
    buys = tx[tx["isbuy"] == 1].copy()
    buys["dd"] = dd_long.reindex(pd.MultiIndex.from_arrays([buys["date"], buys["ISIN"]])).to_numpy()
    bk = buys["cid"].to_numpy() * 300 + (buys["week"].to_numpy() - 1)  # 買進發生在目標週 = 原點週 + 1
    b_ix = np.minimum(np.searchsorted(kp, bk), len(kp) - 1)
    keep = (kp[b_ix] == bk) & buys["dd"].notna().to_numpy()
    buys, buy_row = buys[keep], b_ix[keep]  # buy_row：該買進對應的面板列（原點週）
    buys["dip"] = (buys["dd"] <= -0.10).astype(float)
    clusters_all = panel["cluster"].to_numpy()
    allc = np.unique(clusters_all)
    boot = Boot(allc, reps, seed=SEED + 7)
    code_of = pd.Series(np.arange(boot.K), index=allc)
    y_all = panel["y_trade"].to_numpy()
    cid_all = panel["cid"].to_numpy()

    def win_stats(weeks: list[int]) -> dict[str, np.ndarray]:
        return {"row": np.flatnonzero(np.isin(panel["week"].to_numpy() + 1, weeks)), "buy": np.flatnonzero(np.isin(buys["week"].to_numpy(), weeks))}

    def group_masks(row_ix: np.ndarray, buy_ix: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        r_risk, r_cap = risk[row_ix], cap[row_ix]
        b_risk, b_cap = risk[buy_row[buy_ix]], cap[buy_row[buy_ix]]
        caps = {0: "<30K", 1: "30K-80K", 2: "80K-300K", 3: ">300K"}
        g = {"all": (np.ones(len(row_ix), bool), np.ones(len(buy_ix), bool))}
        for r, nm in RISK_NAME.items():
            g[f"risk={nm}"] = (r_risk == r, b_risk == r)
        g["risk=predicted_or_NA"] = (r_risk == -1, b_risk == -1)
        for c, nm in caps.items():
            g[f"capacity={nm}"] = (r_cap == c, b_cap == c)
        for r, rn in RISK_NAME.items():
            for c, cn in caps.items():
                g[f"cell={rn}|{cn}"] = ((r_risk == r) & (r_cap == c), (b_risk == r) & (b_cap == c))
        return g

    def sums_for(row_ix, buy_ix, gm):
        rm, bm = gm
        rc = code_of.reindex(clusters_all[row_ix][rm]).to_numpy()
        bc = code_of.reindex(clusters_all[buy_row[buy_ix]][bm]).to_numpy()
        f = lambda codes, v: np.bincount(codes, weights=np.asarray(v, float), minlength=boot.K)  # noqa: E731
        return {"rows": f(rc, np.ones(rm.sum())), "trade": f(rc, y_all[row_ix][rm]), "nb": f(rc, nb[row_ix][rm]), "ns": f(rc, ns[row_ix][rm]),
                "dipbuys": f(bc, buys["dip"].to_numpy()[buy_ix][bm]), "buys": f(bc, np.ones(bm.sum())), "customers": int(np.unique(cid_all[row_ix][rm]).size)}

    # 可得性：窗口內全部 (ISIN, 交易日) 中處於逢低的比例
    def availability(weeks):
        d0, d1 = fp.week_start([weeks[0]], cfg.start)[0], fp.week_end([weeks[-1]], cfg.start)[0]
        sub = dd.loc[d0:d1].to_numpy()
        v = sub[np.isfinite(sub)]
        return float((v <= -0.10).mean()) if v.size else None

    ws = {k: win_stats(v["weeks"]) if v["weeks"] else None for k, v in wins.items()}
    avail = {k: availability(v["weeks"]) if v["weeks"] else None for k, v in wins.items()}
    gm = {k: group_masks(w["row"], w["buy"]) if w else None for k, w in ws.items()}
    res: dict[str, Any] = {"windows": {k: {kk: vv for kk, vv in v.items() if kk != "weeks"} | {"n_weeks": len(v["weeks"])} for k, v in wins.items()},
                           "dip_definition": "買進當日收盤價 ≤ 過去 56 日曆日（含當日）最高收盤價的 90%", "dip_availability": avail,
                           "min_cell": {"customers": min_customers, "buys": min_buys}}
    base_gm = gm["base_2019"]
    for wname in ("crash_2020", "drawdown_2022"):
        if ws[wname] is None:
            continue
        table = {}
        for g in base_gm:
            b = sums_for(ws["base_2019"]["row"], ws["base_2019"]["buy"], base_gm[g])
            w = sums_for(ws[wname]["row"], ws[wname]["buy"], gm[wname][g])
            if g.startswith("cell=") and (min(b["customers"], w["customers"]) < min_customers or min(b["buys"].sum(), w["buys"].sum()) < min_buys):
                table[g] = {"suppressed": "n < 最小", "customers_base": b["customers"], "customers_window": w["customers"], "buys_base": int(b["buys"].sum()), "buys_window": int(w["buys"].sum())}
                continue
            ci_ok = not g.startswith("cell=")
            e = {"customers_base": b["customers"], "customers_window": w["customers"], "customer_weeks_base": int(b["rows"].sum()), "customer_weeks_window": int(w["rows"].sum()),
                 "buys_base": int(b["buys"].sum()), "buys_window": int(w["buys"].sum()), "sells_base": int(b["ns"].sum()), "sells_window": int(w["ns"].sum())}

            tb, tw_ = boot.ratio(b["trade"], b["rows"]), boot.ratio(w["trade"], w["rows"])
            sb, sw_ = boot.ratio(b["ns"], b["nb"] + b["ns"]), boot.ratio(w["ns"], w["nb"] + w["ns"])
            db, dw_ = boot.ratio(b["dipbuys"], b["buys"]), boot.ratio(w["dipbuys"], w["buys"])
            ratio = Est(tw_.point / tb.point if tb.point > 0 else np.nan, np.where(tb.draws > 0, tw_.draws / tb.draws, np.nan))
            e["trade_rate"] = {"base": tb.point, "window": tw_.point, "ratio": ratio.to_dict() if ci_ok else ratio.point}
            e["sell_share"] = {"base": sb.point, "window": sw_.point, "diff": (sw_ - sb).to_dict() if ci_ok else sw_.point - sb.point}
            lift_b = db.point / avail["base_2019"] if avail["base_2019"] else np.nan
            lift_w = dw_.point / avail[wname] if avail[wname] else np.nan
            e["dip_buy_share"] = {"base": db.point, "window": dw_.point, "diff": (dw_ - db).to_dict() if ci_ok else dw_.point - db.point, "lift_base": lift_b, "lift_window": lift_w}
            table[g] = e
        res[wname] = table
    return res


# ---------------------------------------------------------------------------------------------
# 主程式
# ---------------------------------------------------------------------------------------------


def require_confirm_final(ap: argparse.ArgumentParser, confirmed: bool, what: str) -> None:
    """2022 測試期已用過多次、受保護：沒有 --confirm-final 就在載入資料前拒絕。"""
    if not confirmed:
        ap.error(f"{what}會評估 2022 測試期（受保護，已用過多次），需要 --confirm-final（指揮者許可後才加）")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows 管線預設不是 UTF-8
    ap = argparse.ArgumentParser(description="FAR-Trans 行為機率模型（docs/far-trans-model.md）")
    ap.add_argument("--quick", action="store_true", help="用 quick/ 面板、bootstrap 200 次、輸出放在面板資料夾（不進 git）")
    ap.add_argument("--parts", default="t1,t1b,t2,t3,t5")
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--panel-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--confirm-final", action="store_true", help="確認要評估 2022 測試期（本腳本每次都會評估，含 --quick）")
    args = ap.parse_args()
    require_confirm_final(ap, args.confirm_final, "far_models.py ")
    cfg = fp.Config()
    pdir = Path(args.panel_dir) if args.panel_dir else fp.OUT_DIR / ("quick" if args.quick else "")
    reps = args.reps or (200 if args.quick else 2000)
    out_path = Path(args.out) if args.out else (pdir / "far_models_quick.json" if args.quick else OUT_JSON)  # quick 的結果放在 gitignored 的 data/curated
    parts = set(args.parts.split(","))
    t_start = time.time()
    panel = pd.read_parquet(pdir / "panel.parquet")
    customers = pd.read_parquet(pdir / "customers.parquet")
    last_full = int(panel["week"].max()) + 1
    log(f"面板 {len(panel):,} 列、{panel['cid'].nunique():,} 位客戶、群 {panel['cluster'].nunique():,}；reps={reps}")

    clusters = np.sort(panel["cluster"].unique())
    rng = np.random.default_rng(SEED)
    hold = set(rng.choice(clusters, size=int(round(HOLDOUT_FRAC * len(clusters))), replace=False).tolist())
    fp.check_holdout("phase1_holdout", hold, len(clusters))  # 完整面板上和鎖定檔核對
    is_hold = panel["cluster"].isin(hold).to_numpy()
    results: dict[str, Any] = {"config": {"seed": SEED, "bootstrap_reps": reps, "holdout_fraction_of_clusters": HOLDOUT_FRAC, "holdout_clusters": len(hold), "clusters": len(clusters),
                                          "quick": args.quick, "gbm_params": {k: v for k, v in GBM_PARAMS.items() if k not in ("num_threads", "verbose")},
                                          "gbm_max_rounds": GBM_ROUNDS, "gbm_patience": GBM_PATIENCE, "logistic": "L2、C=1、lbfgs、標準化", "calibration": "isotonic（驗證期）",
                                          "features": {"behaviour_incl_market": BEH, "kyc": KYC}}}
    everyone = np.ones(len(panel), bool)
    if "t1" in parts:
        results["T1_main_all_customers"] = run_t1(panel, everyone, everyone, reps, True, "流程 A（全部群訓練、全部群測試）")
        write(out_path, results)
    if "t1b" in parts:
        results["T1_holdout_unseen_clusters"] = run_t1(panel, ~is_hold, is_hold, reps, False, "流程 B（80% 群訓練、holdout 群測試）")
        write(out_path, results)
    if "t2" in parts:
        results["T2"] = run_t2(panel, reps)
        write(out_path, results)
    if "t3" in parts:
        pos = pd.read_parquet(pdir / "positions.parquet")
        results["T3"] = run_t3(panel, pos, cfg, reps, last_full)
        del pos
        write(out_path, results)
    if "t5" in parts:
        results["T5"] = run_t5(panel, customers, fp.RAW_DIR, cfg, last_full, reps)
        write(out_path, results)
    results["config"]["runtime_seconds"] = round(time.time() - t_start)
    results["config"]["logistic_max_iter"] = LOGISTIC_MAX_ITER
    results["config"]["logistic_n_iter_used"] = dict(LOGISTIC_ITERS)
    write(out_path, results)
    log(f"完成：{out_path}（{time.time() - t_start:.0f} 秒）")
    return 0


def write(path: Path, results: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rj(results), ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())

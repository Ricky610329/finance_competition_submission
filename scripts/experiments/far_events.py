"""FAR-Trans 事件反應（D）與個人處分強度（E）。設計與事先登錄的規則：docs/far-trans-events.md。面板由 far_panel.py 產生。

    uv run --with scikit-learn --with lightgbm --with pyarrow --with matplotlib python scripts/experiments/far_events.py [--quick] [--parts d,e] [--reps 2000] --confirm-final

只用 CPU，不呼叫 LLM。事件 2 與個人處分強度會用到 2022 測試期（含 --quick），一定要 --confirm-final，否則在載入資料前拒絕。結果（只有彙總，沒有客戶 ID）寫到 docs/experiments/far_events.json；圖在 docs/far-trans-events/。
--quick：用 quick/ 面板（10% 的群）、bootstrap 200 次、輸出放在面板資料夾（不進 git）。
頂層只 import numpy、pandas（測試不需要 sklearn、lightgbm、pyarrow、matplotlib）；其餘延後到用到才 import。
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
import far_models as fm  # noqa: E402
import far_panel as fp  # noqa: E402

ROOT = fp.ROOT
OUT_JSON = ROOT / "docs" / "experiments" / "far_events.json"
FIG_DIR = ROOT / "docs" / "far-trans-events"
SEED = 42
THREADS = os.cpu_count() or 4
N_WEEKS = 6  # 所有事件與安慰劑窗口的長度
DIP_WINDOW, DIP_FRAC = 20, 0.90  # 與 sim_vs_real.py 相同：近 20 個有價格的交易日最高收盤的 90%
WSL_CAP = 104  # weeks_since_last 的上限（事件 2 的年資超出事件 1 的範圍）
N_FOLDS = 5
AUC_BINS = 256
MIN_CELL = 100
LABELS = ("E1", "E2", "E3", "E4", "E5", "E5c")
LABEL_TEXT = {"E1": "有交易", "E2": "有買進", "E3": "逢低買進", "E4": "有賣出", "E5": "淨買方（沒交易 = 0）", "E5c": "淨買方（只含有交易者）"}
PRIMARY_LABELS = ("E1", "E2")
B_COLS = [c for c in fp.BEHAVIOUR_FEATURES if c != "tenure_wk"]
K_NUM = ["kyc_risk", "kyc_risk_pred", "kyc_risk_na", "kyc_cap", "kyc_cap_pred", "kyc_cap_na"]
K_COLS = ["kyc_type", *K_NUM]
GROUPS = {"B": B_COLS, "K": K_COLS, "BK": [*B_COLS, *K_COLS]}
MODELS = ("M0", "LB", "LBK", "LK", "GB", "GBK", "GK")
TYPE_LEVELS = (0, 1, 2, 3, 4)
GBM_SMALL = dict(objective="binary", metric="binary_logloss", learning_rate=0.05, num_leaves=7, min_data_in_leaf=40, feature_fraction=0.8, bagging_fraction=0.8,
                 bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=THREADS, seed=SEED)
GBM_ROUNDS, GBM_PATIENCE = 400, 30
RISK_NAME = fm.RISK_NAME
CAP_NAME = {0: "<30K", 1: "30K-80K", 2: "80K-300K", 3: ">300K"}
PANEL_COLS = list(dict.fromkeys(["cid", "cluster", "week", "week_end", "ever_traded", *B_COLS, *K_COLS, "kyc_clean", "kyc_fallback"]))


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------
# 窗口
# ---------------------------------------------------------------------------------------------


def sunday_levels(idx_level: pd.Series, last_full: int, cfg: fp.Config) -> np.ndarray:
    """指數在每個週日（含以前最後一個交易日）的水準，週編號 0 到 last_full。"""
    sundays = fp.week_end(np.arange(0, last_full + 1), cfg.start)
    days = pd.date_range(cfg.start, sundays[-1], freq="D")
    return idx_level.reindex(idx_level.index.union(days)).sort_index().ffill().reindex(days).loc[sundays].to_numpy()


def rolling_returns(lvl: np.ndarray, first_start: int, last_full: int, n: int = N_WEEKS) -> dict[int, float]:
    """窗口 [s, s+n−1] 的指數報酬 = 第 s+n−1 週週日 ÷ 第 s−1 週週日 − 1；s 從 first_start 到 last_full − n + 1。"""
    return {s: float(lvl[s + n - 1] / lvl[s - 1] - 1.0) for s in range(first_start, last_full - n + 2)}


def pick_event2_windows(rets: dict[int, float], n: int = N_WEEKS) -> tuple[int, int | None]:
    """主要 = 報酬最低的窗口；重複 = 與主要不重疊（起點差 ≥ n）、報酬最低的窗口。沒有則 None。"""
    primary = min(rets, key=rets.get)
    rest = {s: r for s, r in rets.items() if abs(s - primary) >= n}
    return primary, (min(rest, key=rest.get) if rest else None)


def build_windows(cfg: fp.Config, last_full: int, lvl: np.ndarray) -> list[dict[str, Any]]:
    wk = lambda d: int(fp.week_of([pd.Timestamp(d)], cfg.start)[0])  # noqa: E731

    def mk(name: str, role: str, first: int, n: int) -> dict[str, Any]:
        ret = float(lvl[first + n - 1] / lvl[first - 1] - 1.0) if first >= 1 else None
        return {"name": name, "role": role, "first_week": first, "n_weeks": n, "origin_week": first - 1,
                "monday": str(fp.week_start([first], cfg.start)[0].date()), "sunday": str(fp.week_end([first + n - 1], cfg.start)[0].date()),
                "freeze_sunday": str(fp.week_end([first - 1], cfg.start)[0].date()), "index_return": ret}

    out = [mk("event1", "event1", wk("2020-02-24"), N_WEEKS)]
    s_lo = wk("2022-01-17")
    rets = rolling_returns(lvl, s_lo, last_full)
    primary, rep = pick_event2_windows(rets)
    out.append(mk("event2_primary", "event2", primary, N_WEEKS))
    if rep is not None:
        out.append(mk("event2_replicate", "event2", rep, N_WEEKS))
    # 全程：2022-01-17 起，到 2022-06-19（週 s_lo 起 22 週）
    out.append(mk("event2_full22", "event2_full", s_lo, 22))
    s19 = wk("2019-01-07")
    for k in range(8):
        out.append(mk(f"O19_{k + 1}", "placebo", s19 + N_WEEKS * k, N_WEEKS))
    s21 = wk("2020-07-06")
    for k in range(12):
        out.append(mk(f"O21_{k + 1}", "placebo", s21 + N_WEEKS * k, N_WEEKS))
    return out


# ---------------------------------------------------------------------------------------------
# 標籤與凍結列
# ---------------------------------------------------------------------------------------------


def dip_table(cp: pd.DataFrame, window: int = DIP_WINDOW, frac: float = DIP_FRAC) -> pd.DataFrame:
    """每個（ISIN, 日期）的收盤是否 ≤ 該資產近 window 個有價格日（含當日）最高收盤的 frac。不足 window 筆 → NaN（未知）。"""
    c = cp[["ISIN", "date", "closePrice"]].dropna().drop_duplicates(["ISIN", "date"], keep="last").sort_values(["ISIN", "date"]).reset_index(drop=True)
    hi = c.groupby("ISIN", sort=False)["closePrice"].transform(lambda s: s.rolling(window, min_periods=window).max())
    c["dip"] = np.where(hi.isna(), np.nan, (c["closePrice"] <= frac * hi).astype(float))
    return c[["ISIN", "date", "dip"]]


def window_labels(tx: pd.DataFrame, cids: np.ndarray, first_week: int, n_weeks: int) -> pd.DataFrame:
    """每位客戶（cids 的順序）在窗口 [first_week, first_week + n_weeks − 1] 的標籤 E1 到 E5、E5c。

    tx 欄位：cid、week、side（1 買、0 賣）、value（成交金額）、dip（1 逢低、0 不是、NaN 未知）。E5c：沒有交易者 = NaN（條件版本）。
    """
    d = tx[(tx["week"] >= first_week) & (tx["week"] < first_week + n_weeks)]
    buy = d["side"].to_numpy() == 1
    g = pd.DataFrame({"cid": d["cid"].to_numpy(), "n": 1, "nb": buy.astype(int), "ns": (~buy).astype(int),
                      "bv": np.where(buy, d["value"].to_numpy(float), 0.0), "sv": np.where(~buy, d["value"].to_numpy(float), 0.0),
                      "dipb": (buy & (d["dip"].to_numpy(float) == 1)).astype(int), "unk": (buy & np.isnan(d["dip"].to_numpy(float))).astype(int)}).groupby("cid").sum()
    g = g.reindex(cids).fillna(0.0)
    out = pd.DataFrame({"E1": (g["n"] > 0).astype(np.int8).to_numpy(), "E2": (g["nb"] > 0).astype(np.int8).to_numpy(), "E3": (g["dipb"] > 0).astype(np.int8).to_numpy(),
                        "E4": (g["ns"] > 0).astype(np.int8).to_numpy(), "E5": (g["bv"] > g["sv"]).astype(np.int8).to_numpy(), "n_buys": g["nb"].to_numpy(), "n_unknown_dip_buys": g["unk"].to_numpy()})
    out["E5c"] = np.where(out["E1"] == 1, out["E5"], np.nan)
    return out


def frozen_rows(panel: pd.DataFrame, origin_week: int) -> pd.DataFrame:
    """凍結列：原點週 = 窗口第一週 − 1 的面板列，且到凍結日已有行為交易（ever_traded = 1）。特徵只含原點週週日以前的資訊。"""
    r = panel[(panel["week"] == origin_week) & (panel["ever_traded"] == 1)].copy()
    r["weeks_since_last"] = np.minimum(r["weeks_since_last"].to_numpy(float), WSL_CAP).astype(np.float32)
    return r.reset_index(drop=True)


def conf_level(pred: np.ndarray, na: np.ndarray, val: np.ndarray) -> np.ndarray:
    """確認的等級（非 Predicted_*、非 Not_Available）→ 0 到 3，否則 −1。"""
    return np.where((pred == 0) & (na == 0) & np.isfinite(val), val, -1).astype(int)


def build_dataset(panel: pd.DataFrame, tx: pd.DataFrame, windows: list[dict[str, Any]]) -> pd.DataFrame:
    parts = []
    for w in windows:
        rows = frozen_rows(panel, w["origin_week"])
        lab = window_labels(tx, rows["cid"].to_numpy(), w["first_week"], w["n_weeks"])
        rows = pd.concat([rows, lab], axis=1)
        rows["win"], rows["role"] = w["name"], w["role"]
        parts.append(rows)
    df = pd.concat(parts, ignore_index=True)
    df["risk"] = conf_level(df["kyc_risk_pred"].to_numpy(), df["kyc_risk_na"].to_numpy(), df["kyc_risk"].to_numpy())
    df["cap"] = conf_level(df["kyc_cap_pred"].to_numpy(), df["kyc_cap_na"].to_numpy(), df["kyc_cap"].to_numpy())
    return df


# ---------------------------------------------------------------------------------------------
# 模型
# ---------------------------------------------------------------------------------------------


class LogitDesign:
    """邏輯迴歸的設計矩陣：數值欄用 far_models.Prep；kyc_type 另展開成類別旗標（0 到 4 與缺值）。"""

    def __init__(self, names: list[str]):
        self.names = list(names)
        self.type_ix = self.names.index("kyc_type") if "kyc_type" in self.names else None
        self.num_ix = [i for i, n in enumerate(self.names) if n != "kyc_type"]

    def fit(self, X: np.ndarray) -> "LogitDesign":
        self.prep = fm.Prep([self.names[i] for i in self.num_ix]).fit(X[:, self.num_ix])
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = self.prep.transform(X[:, self.num_ix])
        if self.type_ix is not None:
            t = X[:, self.type_ix]
            oh = np.stack([(t == k) for k in TYPE_LEVELS] + [np.isnan(t)], axis=1).astype(np.float32)
            Z = np.hstack([Z, oh])
        return Z

    def feature_names(self) -> list[str]:
        base = [self.names[i] for i in self.num_ix]
        out = base + [f"{base[j]}_missing" for j in self.prep.nan_cols]
        if self.type_ix is not None:
            out += [f"kyc_type={k}" for k in TYPE_LEVELS] + ["kyc_type=missing"]
        return out


class Fitted:
    def __init__(self, fn, rounds: int | None = None, booster=None, design: LogitDesign | None = None, clf=None):
        self.fn, self.rounds, self.booster, self.design, self.clf = fn, rounds, booster, design, clf

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.fn(X)


def _inner_val_mask(clusters: np.ndarray, frac: float = 0.2, seed: int = SEED) -> np.ndarray:
    uniq = np.unique(clusters)
    rng = np.random.default_rng(seed)
    val = set(rng.choice(uniq, size=max(1, int(round(frac * len(uniq)))), replace=False).tolist())
    return np.isin(clusters, list(val))


def fit_model(kind: str, X: np.ndarray, y: np.ndarray, names: list[str], clusters: np.ndarray, rounds: int | None = None) -> Fitted:
    """kind：M0、L（邏輯迴歸）、G（LightGBM）。G 的 rounds 給定時直接用該棵數（用全部列訓練）；沒給時用群分的 20% 內部驗證早停。"""
    p0 = float(np.mean(y))
    if kind == "M0" or y.sum() < 20 or (len(y) - y.sum()) < 20:
        return Fitted(lambda Xn, p=p0: np.full(len(Xn), p))
    if kind == "L":
        from sklearn.linear_model import LogisticRegression

        design = LogitDesign(names).fit(X)
        clf = LogisticRegression(C=1.0, max_iter=300, tol=1e-4, solver="lbfgs").fit(design.transform(X), y)
        return Fitted(lambda Xn: clf.predict_proba(design.transform(Xn))[:, 1], design=design, clf=clf)
    import lightgbm as lgb

    if rounds is None:
        v = _inner_val_mask(clusters)
        dtr = lgb.Dataset(X[~v], y[~v], feature_name=list(names), free_raw_data=True)
        dva = lgb.Dataset(X[v], y[v], reference=dtr)
        b = lgb.train(GBM_SMALL, dtr, GBM_ROUNDS, valid_sets=[dva], callbacks=[lgb.early_stopping(GBM_PATIENCE, verbose=False)])
        bi = max(int(b.best_iteration), 1)
        return Fitted(lambda Xn: b.predict(Xn, num_iteration=bi), rounds=bi, booster=b)
    b = lgb.train(GBM_SMALL, lgb.Dataset(X, y, feature_name=list(names), free_raw_data=True), int(rounds))
    return Fitted(lambda Xn: b.predict(Xn), rounds=int(rounds), booster=b)


def model_spec(name: str) -> tuple[str, str]:
    """'LBK' → ('L', 'BK')；'M0' → ('M0', 'B')。"""
    return ("M0", "B") if name == "M0" else (name[0], name[1:])


def matrices(df: pd.DataFrame) -> dict[str, np.ndarray]:
    return {g: df[cols].to_numpy(np.float32) for g, cols in GROUPS.items()}


def fold_map(all_clusters: np.ndarray, k: int = N_FOLDS, seed: int = SEED) -> pd.Series:
    """群 → 折號。對全面板的群統一指定，所以同一個群在所有資料集裡落在同一折。"""
    uniq = np.sort(np.unique(all_clusters))
    perm = np.random.default_rng(seed).permutation(len(uniq))
    f = np.empty(len(uniq), dtype=int)
    f[perm] = np.arange(len(uniq)) % k
    return pd.Series(f, index=uniq)


def cv_predict(mats: dict[str, np.ndarray], y: np.ndarray, valid: np.ndarray, clusters: np.ndarray, folds: np.ndarray, models=MODELS) -> tuple[dict[str, np.ndarray], dict[str, list[int]]]:
    """群分折的交叉驗證：每折以訓練折擬合、預測保留折。回傳（每個模型的全樣本預測、GBM 各折最佳棵數）。"""
    oof = {m: np.full(len(y), np.nan) for m in models}
    best: dict[str, list[int]] = {m: [] for m in models}
    for f in range(N_FOLDS):
        tr, te = valid & (folds != f), valid & (folds == f)
        if not te.any():
            continue
        for m in models:
            kind, grp = model_spec(m)
            fit = fit_model(kind, mats[grp][tr], y[tr], GROUPS[grp], clusters[tr])
            oof[m][te] = fit.predict(mats[grp][te])
            if fit.rounds:
                best[m].append(fit.rounds)
    return oof, best


# ---------------------------------------------------------------------------------------------
# bootstrap 視圖與指標
# ---------------------------------------------------------------------------------------------


class BootView(fm.Boot):
    """與母 Boot 共用抽樣權重（所以跨資料集的差值是配對的），但列只取某個資料子集。"""

    def __init__(self, parent: fm.Boot, code: np.ndarray):
        self.K, self.reps, self.W32, self.W, self.code = parent.K, parent.reps, parent.W32, parent.W, np.asarray(code)


def make_view(parent: fm.Boot, code_of: pd.Series, clusters: np.ndarray) -> BootView:
    return BootView(parent, code_of.reindex(clusters).to_numpy())


def skill_est(m0: fm.Est, m: fm.Est) -> fm.Est:
    """相對技能 = (M0 的 log loss − 模型的 log loss) ÷ M0 的 log loss。"""
    with np.errstate(invalid="ignore", divide="ignore"):
        return fm.Est((m0.point - m.point) / m0.point, (m0.draws - m.draws) / m0.draws)


def evaluate(view: BootView, y: np.ndarray, preds: dict[str, np.ndarray], models=None) -> dict[str, dict[str, Any]]:
    models = models or list(preds)
    return {m: fm.binary_metrics(view, y, preds[m], auc_bins=AUC_BINS) for m in models}


def summarize(mets: dict[str, dict[str, Any]], keep_reliability: bool = False) -> dict[str, Any]:
    out = {}
    for m, v in mets.items():
        s = fm.summarize(v)
        if not keep_reliability:
            s.pop("reliability", None)
        out[m] = s
    return out


def kyc_value(mets: dict[str, dict[str, Any]]) -> dict[str, fm.Est]:
    """KYC 的邊際（行為已知後加 KYC）與單獨訊號，邏輯迴歸（L）與 GBM（G）各一組。"""
    out: dict[str, fm.Est] = {}
    for fam in ("L", "G"):
        b, bk, k = mets[f"{fam}B"], mets[f"{fam}BK"], mets[f"{fam}K"]
        out[f"{fam}_skill_gain_BK_vs_B"] = skill_est(mets["M0"]["logloss"], bk["logloss"]) - skill_est(mets["M0"]["logloss"], b["logloss"])
        out[f"{fam}_logloss_gain_BK_vs_B"] = b["logloss"] - bk["logloss"]
        out[f"{fam}_auc_gain_BK_vs_B"] = bk["auc"] - b["auc"]
        out[f"{fam}_K_only_skill"] = skill_est(mets["M0"]["logloss"], k["logloss"])
        out[f"{fam}_K_only_auc_minus_half"] = k["auc"] - fm.Est(0.5, np.full_like(k["auc"].draws, 0.5))
    return out


def est_dict(d: dict[str, fm.Est]) -> dict[str, Any]:
    return {k: v.to_dict() for k, v in d.items()}


def logit_shift(p: np.ndarray, target: float) -> np.ndarray:
    """把 logit 加上同一個常數，使平均預測 = target（診斷用的水準調整）。"""
    p = np.clip(p, fm.EPS, 1 - fm.EPS)
    z = np.log(p / (1 - p))
    lo, hi = -15.0, 15.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if (1 / (1 + np.exp(-(z + mid)))).mean() < target:
            lo = mid
        else:
            hi = mid
    return 1 / (1 + np.exp(-(z + (lo + hi) / 2)))


def auc_rank(y: np.ndarray, s: np.ndarray) -> float:
    """Mann–Whitney AUC（同分算 0.5）。"""
    y = np.asarray(y)
    npos, nneg = int((y == 1).sum()), int((y == 0).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    r = pd.Series(s).rank(method="average").to_numpy()
    return float((r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


# ---------------------------------------------------------------------------------------------
# 客群表
# ---------------------------------------------------------------------------------------------


def rel_index(rate: np.ndarray, overall: float) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return rate / overall


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    ra, rb = pd.Series(a[ok]).rank().to_numpy(), pd.Series(b[ok]).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def segment_table(view: BootView, risk: np.ndarray, cap: np.ndarray, y: np.ndarray, preds: dict[str, np.ndarray], ref_rate: dict[Any, float] | None = None,
                  min_n: int = MIN_CELL) -> dict[str, Any]:
    """風險等級 × 投資能力（確認的等級；−1 = 預測或缺值）的實際與預測率。每格 < min_n 位客戶不報。ref_rate：事件 1 的格子實際率（查表基準，只取相對模式）。"""
    cells: list[dict[str, Any]] = []
    overall = float(y.mean())
    over_pred = {m: float(p.mean()) for m, p in preds.items()}
    conf_cells: dict[tuple[int, int], dict[str, Any]] = {}

    def one(name: str, mask: np.ndarray, key: tuple[int, int] | None) -> None:
        n = int(mask.sum())
        if n < min_n:
            cells.append({"cell": name, "n": n, "suppressed": f"n < {min_n}"})
            return
        e: dict[str, Any] = {"cell": name, "n": n, "actual": float(y[mask].mean()), "actual_rel": float(y[mask].mean() / overall), "pred": {}, "pred_rel": {}}
        for m, p in preds.items():
            e["pred"][m] = float(p[mask].mean())
            e["pred_rel"][m] = float(p[mask].mean() / over_pred[m])
        k2 = key if key is not None else name
        if ref_rate and k2 in ref_rate:
            e["pred_rel"]["E1cells"] = float(ref_rate[k2])
        cells.append(e)
        if key is not None:
            conf_cells[key] = {"mask": mask, **e}

    one("all", np.ones(len(y), bool), None)
    for r in (0, 1, 2, 3, -1):
        one(f"risk={RISK_NAME.get(r, 'predicted_or_NA')}", risk == r, None)
    for c in (0, 1, 2, 3, -1):
        one(f"capacity={CAP_NAME.get(c, 'predicted_or_NA')}", cap == c, None)
    for r in (0, 1, 2, 3):
        for c in (0, 1, 2, 3):
            one(f"cell={RISK_NAME[r]}|{CAP_NAME[c]}", (risk == r) & (cap == c), (r, c))
    out: dict[str, Any] = {"cells": cells, "overall_actual": overall, "overall_pred": over_pred, "min_cell": min_n}
    # 格子層級的 Spearman（相對指數），含群 bootstrap 區間
    keys = sorted(conf_cells)
    if len(keys) >= 4:
        n_cell = np.stack([view.sums(conf_cells[k]["mask"].astype(float)) for k in keys])
        y_cell = np.stack([view.sums(y * conf_cells[k]["mask"]) for k in keys])
        tot_n, tot_y = view.sums(np.ones(len(y))), view.sums(y)
        W = view.W
        act_rel_draw = ((W @ y_cell.T) / np.maximum(W @ n_cell.T, 1)) / ((W @ tot_y) / (W @ tot_n))[:, None]
        sp: dict[str, Any] = {}
        for m, p in preds.items():
            p_cell = np.stack([view.sums(p * conf_cells[k]["mask"]) for k in keys])
            tot_p = view.sums(p)
            pr_draw = ((W @ p_cell.T) / np.maximum(W @ n_cell.T, 1)) / ((W @ tot_p) / (W @ tot_n))[:, None]
            draws = np.array([spearman(pr_draw[i], act_rel_draw[i]) for i in range(view.reps)])
            pt = spearman([conf_cells[k]["pred_rel"][m] for k in keys], [conf_cells[k]["actual_rel"] for k in keys])
            sp[m] = fm.Est(pt, draws).to_dict()
        if ref_rate:
            ok = [k for k in keys if k in ref_rate]
            if len(ok) >= 4:
                a = np.array([conf_cells[k]["actual_rel"] for k in ok])
                sp["E1cells"] = {"value": spearman([ref_rate[k] for k in ok], a), "lo": None, "hi": None, "note": "查表基準；格子數 " + str(len(ok))}
        out["spearman_rel_index"] = sp
        out["n_conf_cells"] = len(keys)
    return out


# ---------------------------------------------------------------------------------------------
# D：事件模型
# ---------------------------------------------------------------------------------------------


def feature_report(df1: pd.DataFrame, label: str, mats: dict[str, np.ndarray], full_models: dict[str, Fitted]) -> dict[str, Any]:
    """哪些行為特徵預測崩盤反應：GBM gain 占比、邏輯迴歸標準化係數、單一特徵 AUC（事件 1 全母體）。"""
    y = df1[label].to_numpy()
    valid = ~np.isnan(y.astype(float))
    out: dict[str, Any] = {"label": label, "n": int(valid.sum())}
    g = full_models.get("GB")
    if g is not None and g.booster is not None:
        imp = dict(zip(B_COLS, g.booster.feature_importance("gain").tolist()))
        tot = sum(imp.values()) or 1.0
        out["gbm_gain_share_top"] = {k: v / tot for k, v in sorted(imp.items(), key=lambda kv: -kv[1])[:10]}
    l = full_models.get("LB")
    if l is not None and l.clf is not None:
        names = l.design.feature_names()
        coef = dict(zip(names, l.clf.coef_[0].tolist()))
        out["logit_std_coef_top"] = {k: v for k, v in sorted(coef.items(), key=lambda kv: -abs(kv[1]))[:10]}
    uni = {}
    X = mats["B"]
    for j, c in enumerate(B_COLS):
        x = X[valid, j]
        ok = np.isfinite(x)
        if ok.sum() > 50 and np.nanstd(x) > 0:
            uni[c] = auc_rank(y[valid][ok].astype(int), x[ok])
    out["univariate_auc_top"] = {k: v for k, v in sorted(uni.items(), key=lambda kv: -abs(kv[1] - 0.5))[:8]}
    return out


def run_d(df: pd.DataFrame, windows: list[dict[str, Any]], all_clusters: np.ndarray, reps: int, quick: bool) -> dict[str, Any]:
    log("D：開始")
    parent = fm.Boot(np.sort(np.unique(all_clusters)), reps)
    code_of = pd.Series(np.arange(parent.K), index=np.sort(np.unique(all_clusters)))
    fmap = fold_map(all_clusters)
    res: dict[str, Any] = {"windows": windows}
    role = df["role"].to_numpy()
    cl = df["cluster"].to_numpy()
    folds = fmap.reindex(cl).to_numpy()
    # ---- 母體與標籤率 ----
    pop = {}
    for w in windows:
        d = df[df["win"] == w["name"]]
        pop[w["name"]] = {"customers": int(len(d)), "clusters": int(d["cluster"].nunique()), "kyc_clean_share": float(d["kyc_clean"].mean()), "kyc_fallback_share": float(d["kyc_fallback"].mean()),
                          "risk_predicted_or_na_share": float((d["risk"] == -1).mean()), "label_rates": {k: float(d[k].mean()) for k in LABELS}, "unknown_dip_buy_share": float(d["n_unknown_dip_buys"].sum() / max(d["n_buys"].sum(), 1))}
    res["population"] = pop
    ds = {"event1": role == "event1", "placebo": role == "placebo"}
    sets: dict[str, np.ndarray] = {"event1": ds["event1"], "placebo": ds["placebo"], "O19": df["win"].str.startswith("O19").to_numpy(), "O21": df["win"].str.startswith("O21").to_numpy()}
    mats_all = matrices(df)
    # ---- 交叉驗證：事件 1 與安慰劑 ----
    cv: dict[str, Any] = {}
    value: dict[str, dict[str, dict[str, fm.Est]]] = {}
    clean = df["kyc_clean"].to_numpy() == 1
    for dsname in ("event1", "placebo"):
        m = sets[dsname]
        sub_idx = np.flatnonzero(m)
        mats = {g: a[sub_idx] for g, a in mats_all.items()}
        for lab in LABELS:
            y_full = df[lab].to_numpy(float)[sub_idx]
            valid = ~np.isnan(y_full)
            t0 = time.time()
            oof, best = cv_predict(mats, np.nan_to_num(y_full).astype(int), valid, cl[sub_idx], folds[sub_idx])
            log(f"  CV {dsname} {lab}：{time.time() - t0:.0f} 秒；列 {int(valid.sum()):,}、正例率 {float(np.nanmean(y_full)):.4f}")
            entry: dict[str, Any] = {"rows": int(valid.sum()), "positive_rate": float(np.nanmean(y_full)), "gbm_best_rounds": {k: v for k, v in best.items() if v}}
            subsets = {"all": np.ones(len(sub_idx), bool), "kyc_clean_only": clean[sub_idx]}
            if dsname == "placebo":
                subsets["O19"], subsets["O21"] = sets["O19"][sub_idx], sets["O21"][sub_idx]
            for sname, sm in subsets.items():
                mk = valid & sm
                view = make_view(parent, code_of, cl[sub_idx][mk])
                mets = evaluate(view, y_full[mk].astype(int), {k: v[mk] for k, v in oof.items()})
                entry[sname] = {"models": summarize(mets), "kyc_value": est_dict(kyc_value(mets))}
                value.setdefault(dsname, {}).setdefault(lab, {})[sname] = kyc_value(mets)
            cv.setdefault(dsname, {})[lab] = entry
        res["cv"] = cv
    # ---- D1：事件 1 的 KYC 邊際 − 安慰劑的 ----
    d1: dict[str, Any] = {}
    for lab in LABELS:
        d1[lab] = {}
        for sname in ("all", "kyc_clean_only"):
            a, b = value["event1"][lab][sname], value["placebo"][lab][sname]
            d1[lab][sname] = {k: (a[k] - b[k]).to_dict() for k in a if k.endswith("skill_gain_BK_vs_B") or k.endswith("auc_gain_BK_vs_B") or k.endswith("K_only_skill")}
    res["D1_kyc_event_minus_placebo"] = d1
    # ---- 特徵重要性（事件 1 全母體，全擬合）與事件 2 轉移 ----
    e1 = np.flatnonzero(sets["event1"])
    mats1 = {g: a[e1] for g, a in mats_all.items()}
    res["transfer"] = {}
    res["feature_report"] = {}
    res["segment_table"] = {}
    hold_clusters = set(np.random.default_rng(SEED).choice(np.sort(np.unique(all_clusters)), size=int(round(0.2 * len(np.unique(all_clusters)))), replace=False).tolist())
    e1_cell: dict[tuple[int, int], float] = {}
    y_e2 = df["E1"].to_numpy(float)[e1]
    overall1 = float(np.nanmean(y_e2))
    for r in range(4):
        for c in range(4):
            mk = (df["risk"].to_numpy()[e1] == r) & (df["cap"].to_numpy()[e1] == c)
            if mk.sum() >= MIN_CELL:
                e1_cell[(r, c)] = float(y_e2[mk].mean() / overall1)
    risk1, cap1 = df["risk"].to_numpy()[e1], df["cap"].to_numpy()[e1]
    for r in (0, 1, 2, 3, -1):
        if (risk1 == r).sum() >= MIN_CELL:
            e1_cell[f"risk={RISK_NAME.get(r, 'predicted_or_NA')}"] = float(y_e2[risk1 == r].mean() / overall1)
    for c in (0, 1, 2, 3, -1):
        if (cap1 == c).sum() >= MIN_CELL:
            e1_cell[f"capacity={CAP_NAME.get(c, 'predicted_or_NA')}"] = float(y_e2[cap1 == c].mean() / overall1)
    targets = [w for w in windows if w["role"].startswith("event2")]
    for lab in LABELS:
        y1 = df[lab].to_numpy(float)[e1]
        valid1 = ~np.isnan(y1)
        best_rounds = {m: int(np.median(cv["event1"][lab]["gbm_best_rounds"][m])) if cv["event1"][lab]["gbm_best_rounds"].get(m) else None for m in MODELS}
        for variant in ("main", "strict"):
            tr_mask = valid1 if variant == "main" else (valid1 & ~np.isin(cl[e1], list(hold_clusters)))
            fits: dict[str, Fitted] = {}
            for m in MODELS:
                kind, grp = model_spec(m)
                fits[m] = fit_model(kind, mats1[grp][tr_mask], y1[tr_mask].astype(int), GROUPS[grp], cl[e1][tr_mask], rounds=best_rounds[m] if kind == "G" else None)
            if variant == "main" and lab in ("E2", "E3", "E4"):
                res["feature_report"][lab] = feature_report(df.iloc[e1], lab, mats1, fits)
            for w in targets:
                wm = (df["win"] == w["name"]).to_numpy()
                if variant == "strict":
                    wm = wm & np.isin(cl, list(hold_clusters))
                idx = np.flatnonzero(wm)
                yw = df[lab].to_numpy(float)[idx]
                vw = ~np.isnan(yw)
                idx, yw = idx[vw], yw[vw].astype(int)
                if len(idx) < 200 or yw.sum() < 5:
                    continue
                preds = {m: fits[m].predict(mats_all[model_spec(m)[1]][idx]) for m in MODELS}
                # 事件 1 的基準率 = M0（不重新擬合）；另加 oracle（事件 2 的實際率，診斷）
                rate = float(yw.mean())
                preds["M0oracle"] = np.full(len(idx), rate)
                adj = {f"{m}_adj": logit_shift(p, rate) for m, p in preds.items() if m not in ("M0", "M0oracle")}
                view = make_view(parent, code_of, cl[idx])
                entry: dict[str, Any] = {"rows": int(len(idx)), "actual_rate": rate, "e1_rate": float(y1[valid1].mean()), "mean_pred": {m: float(p.mean()) for m, p in preds.items()},
                                         "calibration_in_the_large_ratio": {m: float(p.mean() / rate) for m, p in preds.items()}}
                if w["role"] == "event2_full":
                    mets = {m: fm.binary_metrics(view, yw, preds[m], auc_bins=AUC_BINS) for m in MODELS if m != "M0"}
                    entry["auc"] = {m: v["auc"].to_dict() for m, v in mets.items()}
                else:
                    mets = evaluate(view, yw, preds)
                    mets_adj = evaluate(view, yw, {**{m: preds[m] for m in ("M0", "M0oracle")}, **adj})
                    entry["raw"] = summarize(mets, keep_reliability=(w["name"] == "event2_primary" and variant == "main" and lab in PRIMARY_LABELS))
                    entry["level_adjusted"] = summarize(mets_adj)
                    # KYC 的時間外邊際（水準調整後）：LBK vs LB、GBK vs GB 的 log loss 差
                    kv = {}
                    for fam in ("L", "G"):
                        kv[f"{fam}_logloss_gain_BK_vs_B_adj"] = (mets_adj[f"{fam}B_adj"]["logloss"] - mets_adj[f"{fam}BK_adj"]["logloss"]).to_dict()
                        kv[f"{fam}_logloss_gain_BK_vs_B_raw"] = (mets[f"{fam}B"]["logloss"] - mets[f"{fam}BK"]["logloss"]).to_dict()
                        kv[f"{fam}_auc_gain_BK_vs_B"] = (mets[f"{fam}BK"]["auc"] - mets[f"{fam}B"]["auc"]).to_dict()
                    # 敏感度 S1：只在 kyc_clean = 1 的列評估
                    cm = clean[idx]
                    if cm.sum() > 200:
                        vc = make_view(parent, code_of, cl[idx][cm])
                        mc = evaluate(vc, yw[cm], {"M0": preds["M0"][cm], **{f"{m}_adj": adj[f"{m}_adj"][cm] for m in ("LB", "LBK", "GB", "GBK")}}, ["M0", "LB_adj", "LBK_adj", "GB_adj", "GBK_adj"])
                        kv["S1_clean"] = {f"{fam}_logloss_gain_BK_vs_B_adj": (mc[f"{fam}B_adj"]["logloss"] - mc[f"{fam}BK_adj"]["logloss"]).to_dict() for fam in ("L", "G")}
                        kv["S1_clean_rows"] = int(cm.sum())
                    entry["kyc_value_out_of_time"] = kv
                    if lab in ("E1", "E2", "E4") and variant == "main" and w["role"] == "event2":
                        res["segment_table"].setdefault(w["name"], {})[lab] = segment_table(
                            view, df["risk"].to_numpy()[idx], df["cap"].to_numpy()[idx], yw,
                            {m: preds[m] for m in ("M0", "LK", "LBK", "GBK", "GK")}, e1_cell if lab == "E1" else None)
                res["transfer"].setdefault(variant, {}).setdefault(w["name"], {})[lab] = entry
        log(f"  轉移 {lab} 完成")
    res["event1_cell_rel_index_E1"] = {(f"{RISK_NAME[k[0]]}|{CAP_NAME[k[1]]}" if isinstance(k, tuple) else k): v for k, v in e1_cell.items()}
    return res


# ---------------------------------------------------------------------------------------------
# E：個人處分強度
# ---------------------------------------------------------------------------------------------


def eb_theta(kg, ng, kl, nl) -> tuple[np.ndarray, np.ndarray]:
    """獲利 vs 虧損的對數勝算比（每格 +0.5）與其變異數。"""
    kg, ng, kl, nl = (np.asarray(x, float) for x in (kg, ng, kl, nl))
    a, b = kg + 0.5, ng - kg + 0.5
    c, d = kl + 0.5, nl - kl + 0.5
    return np.log(a / b) - np.log(c / d), 1 / a + 1 / b + 1 / c + 1 / d


def dl_tau2(theta: np.ndarray, v: np.ndarray) -> tuple[float, float]:
    """DerSimonian–Laird 動差法：回傳（人群平均 θ₀、客戶間變異 τ²，下限 0）。"""
    theta, v = np.asarray(theta, float), np.asarray(v, float)
    if len(theta) < 3:
        return float("nan"), float("nan")
    w = 1 / v
    sw = w.sum()
    th_w = (w * theta).sum() / sw
    q = (w * (theta - th_w) ** 2).sum()
    c = sw - (w ** 2).sum() / sw
    tau2 = max(0.0, (q - (len(theta) - 1)) / c) if c > 0 else 0.0
    w2 = 1 / (v + tau2)
    return float((w2 * theta).sum() / w2.sum()), float(tau2)


def eb_shrink(theta: np.ndarray, v: np.ndarray, theta0: float, tau2: float) -> tuple[np.ndarray, np.ndarray]:
    b = tau2 / (tau2 + np.asarray(v, float))
    return theta0 + b * (np.asarray(theta, float) - theta0), b


ML_BOOT_REPS = 200  # 階層模型的 bootstrap 次數（每次要重新擬合，較慢）
_GH_Q = 11


def _gh_grid() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """二維 Gauss–Hermite 節點（標準常態）：回傳 z1、z2（各 Q²）與 log 權重。"""
    x, w = np.polynomial.hermite_e.hermegauss(_GH_Q)
    w = w / np.sqrt(2 * np.pi)
    z1, z2 = np.meshgrid(x, x, indexing="ij")
    return z1.ravel(), z2.ravel(), np.log(np.outer(w, w).ravel())


_GRID = _gh_grid()


def _hier_ll(params: np.ndarray, kg, ng, kl, nl) -> np.ndarray:
    """每位客戶 × 每個節點的對數概似（不含二項係數）。模型：虧損狀態 logit p = α_i；獲利狀態 logit p = α_i + θ_i；
    α_i ~ N(α₀, σ²)、θ_i ~ N(θ₀, τ²)，相關 ρ。"""
    a0, ls, t0, lt, rr = params
    sig, tau, rho = np.exp(ls), np.exp(lt), np.tanh(rr)
    z1, z2, logw = _GRID
    a = a0 + sig * z1
    t = t0 + tau * (rho * z1 + np.sqrt(1 - rho ** 2) * z2)
    sp = lambda x: np.logaddexp(0.0, x)  # noqa: E731
    xl, xg = a[None, :], (a + t)[None, :]
    return -kl[:, None] * sp(-xl) - (nl - kl)[:, None] * sp(xl) - kg[:, None] * sp(-xg) - (ng - kg)[:, None] * sp(xg) + logw[None, :]


def _hier_nll(params: np.ndarray, kg, ng, kl, nl) -> float:
    if not (-12 < params[1] < 3 and np.log(1e-3) <= params[3] < 3 and abs(params[4]) < 6):
        return 1e18
    ll = _hier_ll(params, kg, ng, kl, nl)
    m = ll.max(axis=1)
    return float(-(m + np.log(np.exp(ll - m[:, None]).sum(axis=1))).sum())


def nelder_mead(f, x0: np.ndarray, step: np.ndarray, maxiter: int = 400, tol: float = 1e-6) -> np.ndarray:
    n = len(x0)
    sim = np.vstack([x0] + [x0 + np.eye(n)[i] * step[i] for i in range(n)])
    fv = np.array([f(x) for x in sim])
    for _ in range(maxiter):
        o = np.argsort(fv)
        sim, fv = sim[o], fv[o]
        if abs(fv[-1] - fv[0]) < tol * (1 + abs(fv[0])) and np.abs(sim[-1] - sim[0]).max() < 1e-4:
            break
        c = sim[:-1].mean(axis=0)
        xr = c + (c - sim[-1])
        fr = f(xr)
        if fr < fv[0]:
            xe = c + 2 * (c - sim[-1])
            fe_ = f(xe)
            sim[-1], fv[-1] = (xe, fe_) if fe_ < fr else (xr, fr)
        elif fr < fv[-2]:
            sim[-1], fv[-1] = xr, fr
        else:
            xc = c + 0.5 * ((xr if fr < fv[-1] else sim[-1]) - c)
            fc = f(xc)
            if fc < min(fr, fv[-1]):
                sim[-1], fv[-1] = xc, fc
            else:
                sim[1:] = sim[0] + 0.5 * (sim[1:] - sim[0])
                fv[1:] = [f(x) for x in sim[1:]]
    return sim[int(np.argmin(fv))]


def fit_hier(kg, ng, kl, nl, init: dict[str, float] | None = None, maxiter: int = 400) -> dict[str, float]:
    """階層二項模型的邊際概似最大化（Gauss–Hermite、Nelder–Mead）。回傳 α₀、σ（客戶間的基準賣出傾向）、θ₀、τ（處分強度的客戶間標準差）、ρ。
    稀有事件（賣出率 3% 到 8%、每人筆數少）時，動差法（DerSimonian–Laird）會因為零格的變異數估計偏大而把 τ² 低估成 0，所以主要估計用這個。"""
    kg, ng, kl, nl = (np.asarray(x, float) for x in (kg, ng, kl, nl))
    pl = (kl.sum() + 0.5) / (nl.sum() + 1)
    pg = (kg.sum() + 0.5) / (ng.sum() + 1)
    a0 = float(np.log(pl / (1 - pl)))
    t0 = float(np.log(pg / (1 - pg)) - a0)
    if init is None:
        x0 = np.array([a0, np.log(0.5), t0, np.log(0.3), 0.0])
    else:
        x0 = np.array([init["alpha0"], np.log(init["sigma"]), init["theta0"], np.log(max(init["tau"], 1e-3)), np.arctanh(np.clip(init["rho"], -0.95, 0.95))])
    best = nelder_mead(lambda x: _hier_nll(x, kg, ng, kl, nl), x0, np.array([0.3, 0.3, 0.3, 0.4, 0.4]), maxiter=maxiter)
    return {"alpha0": float(best[0]), "sigma": float(np.exp(best[1])), "theta0": float(best[2]), "tau": float(np.exp(best[3])), "rho": float(np.tanh(best[4]))}


def hier_posterior(params: dict[str, float], kg, ng, kl, nl) -> tuple[np.ndarray, np.ndarray]:
    """每位客戶 θ_i 的事後平均與事後變異數（經驗貝氏收縮後的個人處分強度）。"""
    kg, ng, kl, nl = (np.asarray(x, float) for x in (kg, ng, kl, nl))
    p = np.array([params["alpha0"], np.log(params["sigma"]), params["theta0"], np.log(max(params["tau"], 1e-3)), np.arctanh(np.clip(params["rho"], -0.95, 0.95))])
    ll = _hier_ll(p, kg, ng, kl, nl)
    w = np.exp(ll - ll.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)
    z1, z2, _ = _GRID
    t = p[2] + params["tau"] * (params["rho"] * z1 + np.sqrt(1 - params["rho"] ** 2) * z2)
    mean = (w * t[None, :]).sum(axis=1)
    return mean, (w * (t[None, :] - mean[:, None]) ** 2).sum(axis=1)


def spearman_brown(r: float) -> float:
    return float(2 * r / (1 + r)) if np.isfinite(r) and r > -1 else float("nan")


def disattenuate(r12: float, rel1: float, rel2: float, floor: float = 0.2) -> float | None:
    """r₁₂ ÷ √(rel₁·rel₂)，夾在 [−1, 1]；任一信度 < floor 就不報（None）。"""
    if not (np.isfinite(rel1) and np.isfinite(rel2) and np.isfinite(r12)) or rel1 < floor or rel2 < floor:
        return None
    return float(np.clip(r12 / np.sqrt(rel1 * rel2), -1, 1))


def period_of(week: np.ndarray, last_full: int, cfg: fp.Config = fp.Config()) -> np.ndarray:
    """持倉週（原點週）→ 期間：1 = P1（目標窗口結束日 ≤ 2020-06-30）、2 = P2（目標窗口開始日 ≥ 2020-07-01、結束在最後完整週內）、0 = 跨界或超出。"""
    w = np.asarray(week).astype(int)
    p1 = fp.week_end(w + 4, cfg.start) <= pd.Timestamp("2020-06-30")
    p2 = (fp.week_start(w + 1, cfg.start) >= pd.Timestamp("2020-07-01")) & (w + 4 <= last_full)
    return np.where(p1, 1, np.where(p2, 2, 0))


def sample_position_weeks(pos: pd.DataFrame, last_full: int, cost_open_only: bool, p2_open_after: int | None = None) -> pd.DataFrame:
    """持倉週取樣（每 4 週一個週）、報酬有值、目標窗口完整、加上期間與半分組別。cat：1 獲利（≥ +10%）、−1 虧損（≤ −10%）、0 其餘。"""
    d = pos[np.isfinite(pos["ret"].to_numpy()) & (pos["week"].to_numpy() % 4 == 0) & (pos["week"].to_numpy() + 4 <= last_full)]
    if cost_open_only:
        d = d[d["cost_open"].to_numpy() == 0]
    period = period_of(d["week"].to_numpy(), last_full)
    d = d[period > 0].copy()
    d["period"] = period[period > 0]
    if p2_open_after is not None:
        d = d[(d["period"] == 1) | (d["open_week"].to_numpy() >= p2_open_after)]
    ret = d["ret"].to_numpy()
    d["cat"] = np.where(ret >= 0.10, 1, np.where(ret <= -0.10, -1, 0)).astype(np.int8)
    d["half"] = ((d["week"].to_numpy() // 4) % 2).astype(np.int8)
    d["y"] = d["y_sell4"].to_numpy().astype(np.int8)
    return d[["cid", "week", "period", "cat", "half", "y"]]


def customer_table(rows: pd.DataFrame) -> pd.DataFrame:
    """某期的取樣持倉週 → 每位客戶的計數表：ng/kg（獲利）、nl/kl（虧損）、no/ko（其餘），以及各半（後綴 0、1）。"""
    g = rows.groupby(["cid", "cat", "half"])["y"].agg(["size", "sum"]).reset_index()
    tab = pd.DataFrame(index=pd.Index(np.sort(rows["cid"].unique()), name="cid"))
    for cat, nm in ((1, "g"), (-1, "l"), (0, "o")):
        for half in (0, 1):
            s = g[(g["cat"] == cat) & (g["half"] == half)].set_index("cid")
            tab[f"n{nm}{half}"] = s["size"].reindex(tab.index).fillna(0).to_numpy()
            tab[f"k{nm}{half}"] = s["sum"].reindex(tab.index).fillna(0).to_numpy()
    for nm in "glo":
        tab[f"n{nm}"] = tab[f"n{nm}0"] + tab[f"n{nm}1"]
        tab[f"k{nm}"] = tab[f"k{nm}0"] + tab[f"k{nm}1"]
    return tab


def qualified(tab: pd.DataFrame, thr: int) -> np.ndarray:
    return ((tab["ng"] >= thr) & (tab["nl"] >= thr)).to_numpy()


def half_thetas(tab: pd.DataFrame, min_half: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """兩半各自的 θ̂；兩半的獲利與虧損筆數都 ≥ min_half 才算合格。回傳（θ̂ 半 0、θ̂ 半 1、合格旗標）。"""
    ok = np.ones(len(tab), bool)
    th = []
    for h in (0, 1):
        ok &= (tab[f"ng{h}"].to_numpy() >= min_half) & (tab[f"nl{h}"].to_numpy() >= min_half)
        t, _ = eb_theta(tab[f"kg{h}"], tab[f"ng{h}"], tab[f"kl{h}"], tab[f"nl{h}"])
        th.append(t)
    return th[0], th[1], ok


def weighted_logit(X: np.ndarray, k: np.ndarray, n: np.ndarray, w: np.ndarray, ridge: float = 1e-4, iters: int = 30) -> np.ndarray:
    """加權二項邏輯迴歸（牛頓法）。k = 成功數、n = 試驗數、w = 群權重（bootstrap 重複次數）。"""
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        z = np.clip(X @ beta, -30, 30)
        p = 1 / (1 + np.exp(-z))
        grad = X.T @ (w * (k - n * p)) - ridge * beta
        H = (X * (w * n * p * (1 - p))[:, None]).T @ X + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(H, grad)
        beta = beta + step
        if np.abs(step).max() < 1e-8:
            break
    return beta


def cluster_multiplicity(cluster_code: np.ndarray, n_clusters: int, rng: np.random.Generator) -> np.ndarray:
    """重抽群（有放回、抽 n_clusters 個），回傳每位客戶的重複次數。"""
    m = rng.multinomial(n_clusters, np.full(n_clusters, 1.0 / n_clusters))
    return m[cluster_code]


def run_e(pos: pd.DataFrame, panel_p1: pd.DataFrame, clusters: pd.DataFrame, last_full: int, reps: int) -> dict[str, Any]:
    """pos：positions.parquet（欄位 cid、week、ret、cost_open、open_week、y_sell4）。panel_p1：P1 結束週（129）的面板列（cid、n_tx_52w、風險）。clusters：cid → cluster。"""
    log("E：開始")
    cl_of = pd.Series(clusters["cluster"].to_numpy(), index=clusters["cid"].to_numpy())
    pr = panel_p1.set_index("cid")
    res: dict[str, Any] = {"definition": "每 4 週取樣的持倉週；θ̂ = 獲利 vs 虧損 4 週內賣出的對數勝算比（每格 +0.5）；經驗貝氏收縮（DL 動差法）", "config": {"p1": "目標窗口結束 ≤ 2020-06-30", "p2": "目標窗口開始 ≥ 2020-07-01", "reps": reps}}
    configs = {"primary": dict(cost_open_only=True, thr=10, p2_open_after=None), "thr20": dict(cost_open_only=True, thr=20, p2_open_after=None),
               "all_positions_thr20": dict(cost_open_only=False, thr=20, p2_open_after=None), "all_positions_thr10": dict(cost_open_only=False, thr=10, p2_open_after=None),
               "p2_new_positions_only": dict(cost_open_only=True, thr=10, p2_open_after=131)}
    for name, cfgd in configs.items():
        t0 = time.time()
        rows = sample_position_weeks(pos, last_full, cfgd["cost_open_only"], cfgd["p2_open_after"])
        tabs = {p: customer_table(rows[rows["period"] == p]) for p in (1, 2)}
        res[name] = analyse_configuration(tabs, cfgd["thr"], cl_of, pr, reps, full=(name == "primary"))
        res[name]["config"] = {**cfgd}
        log(f"  E {name}：{time.time() - t0:.0f} 秒；P1 合格 {res[name]['n_qualified']['P1']}、P2 {res[name]['n_qualified']['P2']}、兩期 {res[name]['n_qualified']['both']}")
    return res


def analyse_configuration(tabs: dict[int, pd.DataFrame], thr: int, cl_of: pd.Series, pr: pd.DataFrame, reps: int, full: bool) -> dict[str, Any]:
    t1, t2 = tabs[1], tabs[2]
    cust = np.sort(np.union1d(t1.index.to_numpy(), t2.index.to_numpy()))
    n = len(cust)
    q = {1: np.zeros(n, bool), 2: np.zeros(n, bool)}
    th = {1: np.full(n, np.nan), 2: np.full(n, np.nan)}  # 原始 θ̂
    v = {1: np.full(n, np.nan), 2: np.full(n, np.nan)}
    post = {1: np.full(n, np.nan), 2: np.full(n, np.nan)}  # 階層模型的事後平均 θ_EB
    h = {p: (np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, bool)) for p in (1, 2)}
    hier: dict[int, dict[str, float] | None] = {}
    counts: dict[int, tuple[np.ndarray, ...]] = {}
    for p, tab in ((1, t1), (2, t2)):
        ix = np.searchsorted(cust, tab.index.to_numpy())
        qq = qualified(tab, thr)
        t, vv = eb_theta(tab["kg"], tab["ng"], tab["kl"], tab["nl"])
        q[p][ix] = qq
        th[p][ix], v[p][ix] = t, vv
        a, b, ok = half_thetas(tab)
        h[p][0][ix], h[p][1][ix], h[p][2][ix] = a, b, ok & qq
        cnt = np.full((4, n), np.nan)
        for r, c in enumerate(("kg", "ng", "kl", "nl")):
            cnt[r, ix] = tab[c].to_numpy()
        counts[p] = tuple(cnt)
        sel = q[p]
        hier[p] = fit_hier(*(c[sel] for c in counts[p])) if sel.sum() >= 30 else None
        if hier[p] is not None:
            post[p][sel] = hier_posterior(hier[p], *(c[sel] for c in counts[p]))[0]
    # 客戶屬性（P1 結束時）
    risk = pr["kyc_risk"].where((pr["kyc_risk_pred"] == 0) & (pr["kyc_risk_na"] == 0)).reindex(cust).to_numpy(float)
    act = np.log1p(pr["n_tx_52w"].reindex(cust).to_numpy(float))
    sell_rate = np.full(n, np.nan)
    ix1 = np.searchsorted(cust, t1.index.to_numpy())
    sell_rate[ix1] = (((t1["kg"] + t1["kl"] + t1["ko"]) + 0.5) / ((t1["ng"] + t1["nl"] + t1["no"]) + 1)).to_numpy()
    cl_code = pd.factorize(cl_of.reindex(cust).fillna(-1).to_numpy())[0]
    n_cl = int(cl_code.max()) + 1
    both = q[1] & q[2]

    def stats(idx: np.ndarray) -> dict[str, float]:
        out: dict[str, float] = {}
        rel = {}
        for p in (1, 2):
            sel = idx[q[p][idx]]
            t0_, tau2 = dl_tau2(th[p][sel], v[p][sel])
            out[f"tau2_dl_P{p}"], out[f"theta0_dl_P{p}"] = tau2, t0_
            hs = idx[h[p][2][idx]]
            r = spearman(h[p][0][hs], h[p][1][hs])
            rel[p] = spearman_brown(r)
            out[f"split_half_spearman_P{p}"], out[f"split_half_rel_P{p}"] = r, rel[p]
            out[f"eb_reliability_P{p}"] = float(np.nanvar(post[p][sel]) / hier[p]["tau"] ** 2) if hier[p] is not None and len(sel) > 3 else float("nan")
        b = idx[both[idx]]
        r12 = spearman(th[1][b], th[2][b])
        out["spearman_P1_P2_raw"] = r12
        out["spearman_P1_P2_eb"] = spearman(post[1][b], post[2][b])
        d = disattenuate(r12, rel[1], rel[2])
        out["spearman_P1_P2_disattenuated"] = d if d is not None else float("nan")
        for p in (1, 2):
            s_ = idx[q[p][idx]]
            out[f"spearman_theta_risk_P{p}"] = spearman(th[p][s_], risk[s_])
            out[f"spearman_theta_activity_P{p}"] = spearman(th[p][s_], act[s_])
            out[f"spearman_theta_sellrate_P{p}"] = spearman(th[p][s_], sell_rate[s_])
        out["n_both"] = float(len(b))
        return out

    base = stats(np.arange(n))
    rng = np.random.default_rng(SEED)
    draws, ml_draws = [], []
    for r_ in range(reps if full else min(reps, 300)):
        m = cluster_multiplicity(cl_code, n_cl, rng)
        idx = np.repeat(np.arange(n), m)
        draws.append(stats(idx))
        if full and r_ < min(reps, ML_BOOT_REPS):  # 階層模型要重新擬合，較慢：只做前 ML_BOOT_REPS 次
            md = {}
            for p in (1, 2):
                sel = idx[q[p][idx]]
                f = fit_hier(*(c[sel] for c in counts[p]), init=hier[p], maxiter=150) if hier[p] is not None and len(sel) >= 30 else None
                md[f"tau2_ml_P{p}"] = f["tau"] ** 2 if f else float("nan")
                md[f"theta0_ml_P{p}"] = f["theta0"] if f else float("nan")
            ml_draws.append(md)

    def ci(vals: list[float]) -> tuple[float | None, float | None]:
        a = np.array(vals, float)
        a = a[np.isfinite(a)]
        return (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))) if a.size > 20 else (None, None)

    out: dict[str, Any] = {"n_qualified": {"P1": int(q[1].sum()), "P2": int(q[2].sum()), "both": int(both.sum())},
                           "n_split_half": {"P1": int(h[1][2].sum()), "P2": int(h[2][2].sum())}, "stats": {},
                           "hierarchical_ml": {f"P{p}": ({k: float(val) for k, val in hier[p].items()} | {"tau2": float(hier[p]["tau"] ** 2)}) if hier[p] else None for p in (1, 2)}}
    for k, val in base.items():
        lo, hi = ci([d_[k] for d_ in draws])
        out["stats"][k] = {"value": val if np.isfinite(val) else None, "lo": lo, "hi": hi}
    if ml_draws:
        for p in (1, 2):
            for nm in ("tau2_ml", "theta0_ml"):
                k = f"{nm}_P{p}"
                lo, hi = ci([d_[k] for d_ in ml_draws])
                point = (hier[p]["tau"] ** 2 if nm == "tau2_ml" else hier[p]["theta0"]) if hier[p] else None
                out["stats"][k] = {"value": point, "lo": lo, "hi": hi, "bootstrap_reps": len(ml_draws)}
    if full:
        out["time_out_validity"] = oot_validity(t2, cust, q[1], post[1], act, sell_rate, cl_code, n_cl, reps)
        out["binned_p1_to_p2"] = binned_p1_to_p2(t2, cust, q[1], th[1], post[1], hier[1])
    return out


def oot_validity(t2, cust, q1, eb1, act, sell_rate, cl_code, n_cl, reps) -> dict[str, Any]:
    """P1 合格客戶的 P2 資料（客戶 × 獲利／虧損）：logit P(賣) = a + b·g + c·A + d·A·g + e·S + f·S·g + g1·θ_EB + h·θ_EB·g。A、S 只用 P1 資訊。"""
    ix2 = np.searchsorted(cust, t2.index.to_numpy())
    has2 = np.zeros(len(cust), bool)
    ng2, kg2, nl2, kl2 = (np.zeros(len(cust)) for _ in range(4))
    has2[ix2] = (t2["ng"].to_numpy() >= 1) & (t2["nl"].to_numpy() >= 1)
    ng2[ix2], kg2[ix2], nl2[ix2], kl2[ix2] = t2["ng"].to_numpy(), t2["kg"].to_numpy(), t2["nl"].to_numpy(), t2["kl"].to_numpy()
    use = q1 & has2 & np.isfinite(act) & np.isfinite(sell_rate) & np.isfinite(eb1)
    if use.sum() < 30:
        return {"n_customers": int(use.sum()), "note": "人數太少，不估計"}
    z = lambda x: (x - np.mean(x[use])) / (np.std(x[use]) or 1.0)  # noqa: E731
    A, S = z(act), z(np.log(sell_rate / (1 - sell_rate)))
    T = z(eb1) if np.std(eb1[use]) > 1e-9 else np.zeros_like(eb1)
    u = np.flatnonzero(use)
    g1 = np.ones(len(u))
    rows_x, rows_k, rows_n, rows_c = [], [], [], []
    for gflag, nn, kk in ((1.0, ng2, kg2), (0.0, nl2, kl2)):
        g = np.full(len(u), gflag)
        rows_x.append(np.stack([g1, g, A[u], A[u] * g, S[u], S[u] * g, T[u], T[u] * g], axis=1))
        rows_k.append(kk[u])
        rows_n.append(nn[u])
        rows_c.append(cl_code[u])
    X, k, nn, cc = np.vstack(rows_x), np.concatenate(rows_k), np.concatenate(rows_n), np.concatenate(rows_c)
    names = ["intercept", "gain", "activity", "activity_x_gain", "sell_propensity", "sell_propensity_x_gain", "theta_eb", "theta_eb_x_gain"]
    beta = weighted_logit(X, k, nn, np.ones(len(k)))
    rng = np.random.default_rng(SEED + 1)
    draws = []
    for _ in range(min(reps, 1000)):
        m = cluster_multiplicity(cl_code, n_cl, rng)[cc]
        draws.append(weighted_logit(X, k, nn, m.astype(float)))
    D = np.array(draws)
    coef = {nm: {"value": float(beta[i]), "lo": float(np.percentile(D[:, i], 2.5)), "hi": float(np.percentile(D[:, i], 97.5))} for i, nm in enumerate(names)}
    return {"n_customers": int(use.sum()), "p2_gain_weeks": int(ng2[u].sum()), "p2_loss_weeks": int(nl2[u].sum()), "coef": coef,
            "note": "θ_EB 與活躍度標準化；θ_EB 本身固定（沒有納入 P1 估計的不確定性），區間略為樂觀"}


def binned_p1_to_p2(t2, cust, q1, th1, eb1, hier1, n_bins: int = 5) -> dict[str, Any]:
    """P1 強度（θ_EB）五等分，各等分在 P2 的合併處分強度（獲利 vs 虧損的對數勝算比，附解析標準誤）。只有分箱摘要。"""
    ix2 = np.searchsorted(cust, t2.index.to_numpy())
    kg, ng, kl, nl = (np.zeros(len(cust)) for _ in range(4))
    kg[ix2], ng[ix2], kl[ix2], nl[ix2] = t2["kg"].to_numpy(), t2["ng"].to_numpy(), t2["kl"].to_numpy(), t2["nl"].to_numpy()
    use = q1 & ((ng + nl) > 0) & np.isfinite(eb1)
    if use.sum() < n_bins * 10 or hier1 is None:
        return {}
    key = eb1 if np.nanstd(eb1[use]) > 1e-9 else th1
    order = pd.qcut(pd.Series(key[use]).rank(method="first"), n_bins, labels=False).to_numpy()
    bins = []
    for b in range(n_bins):
        sel = np.flatnonzero(use)[order == b]
        t, v = eb_theta(kg[sel].sum(), ng[sel].sum(), kl[sel].sum(), nl[sel].sum())
        bins.append({"bin": b + 1, "customers": int(len(sel)), "mean_p1_theta_raw": float(np.mean(th1[sel])), "mean_p1_theta_eb": float(np.mean(eb1[sel])),
                     "p2_pooled_log_or": float(t), "p2_se": float(np.sqrt(v)), "p2_gain_weeks": int(ng[sel].sum()), "p2_loss_weeks": int(nl[sel].sum()),
                     "p2_sell_rate_gain": float(kg[sel].sum() / max(ng[sel].sum(), 1)), "p2_sell_rate_loss": float(kl[sel].sum() / max(nl[sel].sum(), 1))})
    return {"binned_by": "P1 θ_EB（階層模型的事後平均；全部相同時用原始 θ̂）", "bins": bins}


# ---------------------------------------------------------------------------------------------
# 圖
# ---------------------------------------------------------------------------------------------


def make_figure(res: dict[str, Any], out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import font_manager
    import matplotlib.pyplot as plt

    plt.rcParams.update({"svg.fonttype": "none", "axes.unicode_minus": False,
                         "font.family": [f for f in ["Microsoft JhengHei", "PingFang TC", "Noto Sans CJK TC"] if f in {x.name for x in font_manager.fontManager.ttflist}] + ["sans-serif"]})
    out_dir.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax = axes[0]
    seg = res.get("D", {}).get("segment_table", {}).get("event2_primary", {}).get("E1")
    if seg:
        cells = {c["cell"]: c for c in seg["cells"] if "actual" in c}
        names = [f"risk={RISK_NAME[r]}" for r in range(4) if f"risk={RISK_NAME[r]}" in cells]
        series = [("實際", lambda c: c["actual_rel"], "#1f1f1f"), ("LBK（行為＋KYC）", lambda c: c["pred_rel"]["LBK"], "#2a6fdb"), ("LK（只有 KYC）", lambda c: c["pred_rel"]["LK"], "#e08a1e"),
                  ("事件 1 的格子", lambda c: c["pred_rel"].get("E1cells", np.nan), "#7a7a7a")]
        x = np.arange(len(names))
        wbar = 0.2
        data["panel_a"] = {"title": "事件 2 主要窗口：各風險等級有交易的相對指數（÷ 整體）", "x": [n.split("=")[1] for n in names], "series": {}}
        for i, (lab, f, col) in enumerate(series):
            vals = [f(cells[n]) for n in names]
            if lab == "事件 1 的格子":  # 事件 1 的風險邊際：用事件 1 各邊際沒有輸出時，省略
                if not all(np.isfinite(vals)):
                    continue
            ax.bar(x + (i - 1.5) * wbar, vals, wbar, label=lab, color=col)
            data["panel_a"]["series"][lab] = vals
        ax.axhline(1, color="#999", lw=0.8)
        ax.set_xticks(x, [n.split("=")[1] for n in names])
        ax.set_ylabel("÷ 整體比率")
        ax.set_title("(a) 事件 2：各風險等級的有交易率（相對指數）", fontsize=10)
        ax.legend(fontsize=8, frameon=False)
    ax = axes[1]
    b = res.get("E", {}).get("primary", {}).get("binned_p1_to_p2", {}).get("bins")
    if b:
        xs = np.arange(1, len(b) + 1)
        ys = np.array([r["p2_pooled_log_or"] for r in b])
        se = np.array([r["p2_se"] for r in b])
        ax.errorbar(xs, ys, yerr=1.96 * se, fmt="o-", color="#2a6fdb", capsize=3)
        ax.axhline(0, color="#999", lw=0.8)
        ax.set_xticks(xs, [f"{i}\n(n={r['customers']})" for i, r in zip(xs, b)])
        ax.set_xlabel("P1 處分強度（低 → 高，五等分）")
        ax.set_ylabel("P2 合併的對數勝算比（獲利 vs 虧損）")
        ax.set_title("(b) P1 強度分箱 vs P2 的處分強度", fontsize=10)
        data["panel_b"] = {"title": "P1 強度分箱 vs P2 合併處分強度", "bins": b}
    fig.tight_layout()
    fig.savefig(out_dir / "events.svg", format="svg", bbox_inches="tight")
    (out_dir / "data.json").write_text(json.dumps(fm.rj(data), ensure_ascii=False, indent=1), encoding="utf-8")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# 主程式
# ---------------------------------------------------------------------------------------------


def prepare_transactions(tx: pd.DataFrame, cp: pd.DataFrame, customers: pd.DataFrame, cfg: fp.Config, last_full: int) -> pd.DataFrame:
    tx = tx.copy()
    tx["date"] = pd.to_datetime(tx["date"]).dt.normalize()
    cmap = pd.Series(customers["cid"].to_numpy(), index=customers["customerID"])
    tx["cid"] = tx["customerID"].map(cmap)
    tx = tx[tx["cid"].notna() & (tx["date"] != cfg.open_date)].copy()
    tx["cid"] = tx["cid"].astype(np.int64)
    tx["week"] = fp.week_of(tx["date"], cfg.start)
    tx = tx[tx["week"] <= last_full].copy()
    tx["side"] = (tx["transactionType"] == "Buy").astype(np.int8)
    tx["value"] = tx["totalValue"].astype(float)
    cpn = cp.copy()
    cpn["date"] = pd.to_datetime(cpn["date"]).dt.normalize()
    tx = tx.merge(dip_table(cpn), on=["ISIN", "date"], how="left")
    return tx[["cid", "week", "side", "value", "dip"]]


def write(path: Path, results: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fm.rj(results), ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows 管線預設不是 UTF-8
    ap = argparse.ArgumentParser(description="FAR-Trans 事件反應與個人處分強度（docs/far-trans-events.md）")
    ap.add_argument("--quick", action="store_true", help="用 quick/ 面板、bootstrap 200 次、輸出放在面板資料夾（不進 git）")
    ap.add_argument("--parts", default="d,e")
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--panel-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--fig-dir", default=None)
    ap.add_argument("--confirm-final", action="store_true", help="確認要評估 2022 測試期（本腳本每次都會評估，含 --quick）")
    args = ap.parse_args()
    fm.require_confirm_final(ap, args.confirm_final, "far_events.py ")
    cfg = fp.Config()
    pdir = Path(args.panel_dir) if args.panel_dir else fp.OUT_DIR / ("quick" if args.quick else "")
    reps = args.reps or (200 if args.quick else 2000)
    out_path = Path(args.out) if args.out else (pdir / "far_events_quick.json" if args.quick else OUT_JSON)
    fig_dir = Path(args.fig_dir) if args.fig_dir else (pdir / "far_events_fig" if args.quick else FIG_DIR)
    parts = set(args.parts.split(","))
    t_start = time.time()
    customers = pd.read_parquet(pdir / "customers.parquet")
    wk_only = pd.read_parquet(pdir / "panel.parquet", columns=["week"])
    last_full = int(wk_only["week"].max()) + 1
    del wk_only
    results: dict[str, Any] = {"config": {"seed": SEED, "bootstrap_reps": reps, "quick": args.quick, "n_weeks_window": N_WEEKS, "folds": N_FOLDS, "gbm_params": {k: v for k, v in GBM_SMALL.items() if k not in ("num_threads", "verbose")},
                                          "gbm_max_rounds": GBM_ROUNDS, "gbm_patience": GBM_PATIENCE, "auc_bins": AUC_BINS, "min_cell": MIN_CELL, "behaviour_features": B_COLS, "kyc_features": K_COLS}}
    if "d" in parts:
        tx, ci, ai, cp = fp.load_raw(fp.RAW_DIR)
        del ci
        idx_level = fp.market_index(cp, set(ai.loc[ai["assetCategory"] == "Stock", "ISIN"]))
        lvl = sunday_levels(idx_level, last_full, cfg)
        windows = build_windows(cfg, last_full, lvl)
        origins = sorted({w["origin_week"] for w in windows})
        panel = pd.read_parquet(pdir / "panel.parquet", columns=PANEL_COLS, filters=[("week", "in", origins)])
        txp = prepare_transactions(tx, cp, customers, cfg, last_full)
        del tx, cp
        df = build_dataset(panel, txp, windows)
        log(f"D 資料集：{len(df):,} 列、{df['win'].nunique()} 個窗口")
        all_clusters = pd.read_parquet(pdir / "panel.parquet", columns=["cluster"])["cluster"].to_numpy()
        results["D"] = run_d(df, windows, all_clusters, reps, args.quick)
        write(out_path, results)
        del panel, txp, df
    if "e" in parts:
        pos = pd.read_parquet(pdir / "positions.parquet", columns=["cid", "week", "ret", "cost_open", "open_week", "y_sell4"])
        p1_end = int(fp.week_of([pd.Timestamp("2020-06-28")], cfg.start)[0])
        panel_p1 = pd.read_parquet(pdir / "panel.parquet", columns=["cid", "week", "n_tx_52w", "kyc_risk", "kyc_risk_pred", "kyc_risk_na"], filters=[("week", "==", p1_end)])
        results["E"] = run_e(pos, panel_p1, customers[["cid", "cluster"]], last_full, reps)
        write(out_path, results)
    results["config"]["runtime_seconds"] = round(time.time() - t_start)
    write(out_path, results)
    try:
        make_figure(results, fig_dir)
    except ImportError as e:  # matplotlib 沒裝
        log(f"略過圖：{e}")
    log(f"完成：{out_path}（{time.time() - t_start:.0f} 秒）")
    return 0


if __name__ == "__main__":
    sys.exit(main())

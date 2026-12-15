"""客群分析（不呼叫 API，只讀已完成的 run）：

A. 客群效度：模擬能不能重現「組與組之間的差異」？逐指標 × 題目 × 組別類型，比較各組相對全體的位移（真實 vs 模擬），
   再依組別類型彙總，決定哪些人口維度可以拿來下客群結論。
B. 驅動因素：實支實付定價情境（med_reimb_pricing）裡，哪些特徵讓人願意買、讓人對價格敏感（標準化迴歸 + bootstrap 區間）。
C. 決策機率分布與行為分群：客群內的個人接受度是齊一還是兩極；用 12 個條件的接受度輪廓做 k-means，描述每一群。

uv run python scripts/experiments/segments.py --out docs/experiments/segments.json
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from memory.layers import load_layer
from memory.life import INCOME_BANDS
from personas.store import active_set_id, load_persona_set
from survey.evaluate import evaluate
from survey.indicators import TOTAL, list_indicators, load_indicator
from survey.routing import config_for
from survey.runner import OUTPUTS, RunConfig
from survey.scenarios import acceptance_frame, expand, load_scenario, segment_of

ROOT = Path(__file__).resolve().parents[2]
MIN_GROUP_N = 15  # 模擬人數少於這個數的組不納入（縣市小組多半不到）
SCENARIO = "med_reimb_pricing"
FINANCE_DOMAINS = ("insurance", "savings", "economy")
EDU_LEVEL = {"國小畢以下": 0, "國中畢": 1, "高中畢": 2, "專畢": 3, "大畢": 4, "碩畢": 5, "博畢": 6}
TRAITS = ("financial_attention", "optimism", "political_interest", "health_concern", "social_trust", "information_exposure")
LIFE_FLAGS = ("home_owner", "mortgage", "consumer_debt", "vehicle", "minor_children", "caregiving", "investing",
              "commercial_insurance", "reimbursement_medical", "savings_or_property")
LABELS = {
    "age": "年齡（中心化）", "age_sq": "年齡平方", "female": "女性", "edu": "教育程度（0–6）", "employed": "就業中",
    "married": "有偶（對照：未婚）", "div_wid": "離婚或喪偶（對照：未婚）", "income": "收入級距（0–4）",
    "home_owner": "住自有房", "mortgage": "有房貸", "consumer_debt": "有消費性貸款", "vehicle": "有機車或汽車",
    "minor_children": "有未成年子女", "caregiving": "需照顧家人", "investing": "有投資股票基金",
    "commercial_insurance": "有商業保險", "reimbursement_medical": "已有實支實付", "savings_or_property": "有儲蓄或財產",
    "financial_attention": "特質：對金錢的在意", "optimism": "特質：樂觀", "political_interest": "特質：政治興趣",
    "health_concern": "特質：健康關注", "social_trust": "特質：社會信任", "information_exposure": "特質：資訊接觸",
}
# 驅動因素對應到 A 的哪一個人口維度；None＝指標資料裡沒有對應的真實組別，A 無法檢驗
FEATURE_DIM = {"age": "age", "age_sq": "age", "female": "sex", "edu": "education"}


# ---------------------------------------------------------------------------
# 純函式（有單元測試：tests/test_segments.py）
# ---------------------------------------------------------------------------

def weighted_corr(x: Sequence[float], y: Sequence[float], w: Sequence[float] | None = None) -> float:
    """加權 Pearson 相關；任一邊沒有變異時回 NaN。"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    w = np.ones_like(x) if w is None else np.asarray(w, float)
    ok = np.isfinite(x) & np.isfinite(y) & (w > 0)
    x, y, w = x[ok], y[ok], w[ok]
    if len(x) < 3 or w.sum() <= 0:
        return float("nan")
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    vx, vy = np.average((x - mx) ** 2, weights=w), np.average((y - my) ** 2, weights=w)
    if vx < 1e-12 or vy < 1e-12:
        return float("nan")
    return float(np.average((x - mx) * (y - my), weights=w) / np.sqrt(vx * vy))


def shift_metrics(real: np.ndarray, sim: np.ndarray, real_total: np.ndarray, sim_total: np.ndarray, n: Sequence[float]) -> dict[str, float]:
    """real、sim：(組數, 選項數) 的分布（百分比）；n：每組模擬人數（當權重）。

    corr：各組相對全體的位移（組 × 選項攤平）在真實與模擬之間的加權相關。
    err：位移的平均誤差（0.5 × 絕對差總和，百分點，依組加權）；flat：模擬位移全為 0（各組都用全體分布）的誤差。
    skill＝1 − err / flat，> 0 代表勝過基準。amp＝模擬位移大小 ÷ 真實位移大小（> 1 代表模擬放大了組間差異）。
    """
    n = np.asarray(n, float)
    d_real, d_sim = real - real_total, sim - sim_total
    err_g = 0.5 * np.abs(d_sim - d_real).sum(axis=1)
    flat_g = 0.5 * np.abs(d_real).sum(axis=1)
    err, flat = float(np.average(err_g, weights=n)), float(np.average(flat_g, weights=n))
    sim_size = float(np.average(0.5 * np.abs(d_sim).sum(axis=1), weights=n))
    cell_w = np.repeat(n[:, None], real.shape[1], axis=1)
    return {"corr": weighted_corr(d_real.ravel(), d_sim.ravel(), cell_w.ravel()), "err": err, "flat": flat,
            "skill": 1.0 - err / flat if flat > 1e-9 else float("nan"), "amp": sim_size / flat if flat > 1e-9 else float("nan")}


def _zscore(X: np.ndarray) -> np.ndarray:
    sd = X.std(axis=0)
    sd[sd < 1e-12] = np.inf  # 沒有變異的欄位 → 係數 0
    return (X - X.mean(axis=0)) / sd


def standardized_ols(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """X、y 都標準化後的最小平方係數與 R²。"""
    Z, t = _zscore(np.asarray(X, float)), _zscore(np.asarray(y, float)[:, None])[:, 0]
    beta = np.linalg.lstsq(Z, t, rcond=None)[0]
    resid = t - Z @ beta
    return beta, float(1.0 - (resid @ resid) / (t @ t)) if (t @ t) > 1e-12 else float("nan")


def bootstrap_ols(X: np.ndarray, y: np.ndarray, reps: int = 500, seed: int = 0) -> np.ndarray:
    """以人為單位重抽，回傳 (reps, 特徵數) 的標準化係數。"""
    rng = np.random.default_rng(seed)
    n = len(y)
    return np.array([standardized_ols(X[i], y[i])[0] for i in (rng.integers(0, n, n) for _ in range(reps))])


def boot_diff(y: np.ndarray, mask: np.ndarray, reps: int = 500, seed: int = 0) -> tuple[float, float, float]:
    """mask 為真的組減為假的組之平均差與 95% bootstrap 區間（以人為單位重抽；某組抽空的重抽略過）。"""
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(reps):
        i = rng.integers(0, len(y), len(y))
        m = mask[i]
        if m.any() and (~m).any():
            diffs.append(y[i][m].mean() - y[i][~m].mean())
    point = float(y[mask].mean() - y[~mask].mean())
    return point, float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def quantile_summary(values: Sequence[float], low: float = 0.05, high: float = 0.5) -> dict[str, float]:
    v = np.asarray(values, float)
    q = np.percentile(v, [10, 25, 50, 75, 90])
    return {"n": int(len(v)), "mean": float(v.mean()), "sd": float(v.std()), "p10": float(q[0]), "p25": float(q[1]), "p50": float(q[2]),
            "p75": float(q[3]), "p90": float(q[4]), "share_below_low": float((v < low - 1e-9).mean()),
            "share_at_or_below_low": float((v <= low + 1e-9).mean()), "share_above_high": float((v > high + 1e-9).mean())}


def bimodality_coefficient(values: Sequence[float]) -> float:
    """SAS 的 bimodality coefficient：> 0.555（均勻分布的值）暗示雙峰或平坦。"""
    v = np.asarray(values, float)
    n = len(v)
    if n < 4 or v.std() < 1e-12:
        return float("nan")
    z = (v - v.mean()) / v.std()
    skew, kurt = (z ** 3).mean(), (z ** 4).mean() - 3.0
    return float((skew ** 2 + 1) / (kurt + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))))


def eta_squared(values: Sequence[float], groups: Sequence[str]) -> float:
    """分組解釋的變異比例（組間平方和 ÷ 總平方和）。"""
    v, g = np.asarray(values, float), np.asarray(groups)
    total = ((v - v.mean()) ** 2).sum()
    if total < 1e-12:
        return float("nan")
    between = sum((g == k).sum() * (v[g == k].mean() - v.mean()) ** 2 for k in np.unique(g))
    return float(between / total)


def kmeans(X: np.ndarray, k: int, n_init: int = 20, seed: int = 0, iters: int = 200) -> tuple[np.ndarray, np.ndarray, float]:
    """k-means++ 初始化的 Lloyd 演算法，取 n_init 次中慣性最小的一次。回傳 (標籤, 中心, 慣性)。"""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, float)
    best = None
    for _ in range(n_init):
        centers = [X[rng.integers(len(X))]]
        for _ in range(k - 1):
            d2 = np.min([((X - c) ** 2).sum(axis=1) for c in centers], axis=0)
            centers.append(X[rng.choice(len(X), p=d2 / d2.sum())] if d2.sum() > 0 else X[rng.integers(len(X))])
        centers = np.array(centers)
        labels = np.full(len(X), -1)
        for _ in range(iters):
            d = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            new = d.argmin(axis=1)
            if (new == labels).all():
                break
            labels = new
            for j in range(k):
                if (labels == j).any():
                    centers[j] = X[labels == j].mean(axis=0)
                else:  # 空群：搬到離現有中心最遠的點
                    centers[j] = X[d.min(axis=1).argmax()]
        inertia = float(((X - centers[labels]) ** 2).sum())
        if best is None or inertia < best[2]:
            best = (labels.copy(), centers.copy(), inertia)
    return best


def silhouette(X: np.ndarray, labels: np.ndarray) -> float:
    """平均 silhouette；只有一人的群記 0。"""
    X, labels = np.asarray(X, float), np.asarray(labels)
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    ks = np.unique(labels)
    if len(ks) < 2:
        return float("nan")
    s = np.zeros(len(X))
    for i in range(len(X)):
        own = labels == labels[i]
        if own.sum() < 2:
            continue
        a = D[i, own].sum() / (own.sum() - 1)
        b = min(D[i, labels == k].mean() for k in ks if k != labels[i])
        s[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
    return float(s.mean())


def adjusted_rand(a: Sequence[int], b: Sequence[int]) -> float:
    a, b = np.asarray(a), np.asarray(b)
    table = np.array([[np.sum((a == i) & (b == j)) for j in np.unique(b)] for i in np.unique(a)], float)
    comb = lambda x: x * (x - 1) / 2  # noqa: E731
    sum_cells, sum_rows, sum_cols = comb(table).sum(), comb(table.sum(axis=1)).sum(), comb(table.sum(axis=0)).sum()
    expected = sum_rows * sum_cols / comb(len(a))
    maximum = (sum_rows + sum_cols) / 2
    return float((sum_cells - expected) / (maximum - expected)) if maximum - expected > 1e-12 else 1.0


def assign(X: np.ndarray, centers: np.ndarray) -> np.ndarray:
    return ((np.asarray(X, float)[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)


# ---------------------------------------------------------------------------
# A. 客群效度
# ---------------------------------------------------------------------------

def _family(indicator_id: str) -> str:
    """同一指標的不同月份（cci_2026_08/09/10）只算一個，避免重複計入。"""
    return "cci" if indicator_id.startswith("cci_") else indicator_id


def segment_validity(set_id: str, people: dict[str, dict], n: int) -> list[dict]:
    rows = []
    for ind_id in list_indicators():
        ind = load_indicator(ind_id)
        cfg = config_for(ind, set_id, n)
        run_dir = OUTPUTS / cfg.run_id
        if not (run_dir / "responses.jsonl").exists() or not ind.groups:
            continue
        table, _ = evaluate(run_dir, people, ind)
        answered = {json.loads(line)["persona_id"] for line in (run_dir / "responses.jsonl").read_text(encoding="utf-8").splitlines()}
        for g in ind.groups:
            counts = pd.Series([g.label_of(people[pid]) for pid in answered]).value_counts()
            for q in ind.questions:
                if not q.primary:
                    continue
                rows_q = table[(table["question"] == q.key)]
                base = rows_q[rows_q["group_type"] == TOTAL[0]]
                grp = rows_q[(rows_q["group_type"] == g.group_type) & rows_q["group"].map(lambda x: counts.get(x, 0) >= MIN_GROUP_N)]
                if base.empty or len(grp) < 2:
                    continue
                cols_r, cols_s = [f"real:{o}" for o in q.ask_options], [f"sim:{o}" for o in q.ask_options]
                m = shift_metrics(grp[cols_r].to_numpy(), grp[cols_s].to_numpy(), base[cols_r].to_numpy()[0], base[cols_s].to_numpy()[0],
                                  [counts[x] for x in grp["group"]])
                rows.append({"indicator": ind_id, "family": _family(ind_id), "domain": ind.domain, "question": q.key, "group_type": g.group_type,
                             "groups_kept": int(len(grp)), "groups_total": len(g.labels), "n_min": int(min(counts[x] for x in grp["group"])), **m})
    return rows


def verdict_of(mean_corr: float, skill_lo: float) -> str:
    """可信：勝過「各組都用全體分布」的基準（技巧的 95% 區間下界 > 0）而且平均相關 ≥ 0.3；只看方向：平均相關 ≥ 0.3；其餘不可信。"""
    if skill_lo > 0 and mean_corr >= 0.3:
        return "可信"
    return "只看方向" if mean_corr >= 0.3 else "不可信"


def summarize_validity(rows: list[dict], reps: int = 2000, seed: int = 0, domains: Sequence[str] | None = None) -> list[dict]:
    df = pd.DataFrame(rows)
    if domains is not None:
        df = df[df["domain"].isin(domains)]
    # 題目層 → 指標層（題目平均）→ 家族層（CCI 三個月平均）
    ind = df.groupby(["family", "indicator", "group_type"])[["corr", "err", "flat", "skill", "amp"]].mean().reset_index()
    fam = ind.groupby(["family", "group_type"])[["corr", "err", "flat", "skill", "amp"]].mean().reset_index()
    rng = np.random.default_rng(seed)
    out = []
    for gt, sub in fam.groupby("group_type"):
        err, flat, corr = sub["err"].to_numpy(), sub["flat"].to_numpy(), sub["corr"].to_numpy()
        idx = [rng.integers(0, len(sub), len(sub)) for _ in range(reps)]
        boots = [1 - err[i].mean() / flat[i].mean() for i in idx]  # 合併技巧：1 − 平均誤差 ÷ 平均基準誤差，避免小分母的比值爆掉
        lo, hi = np.percentile(boots, [2.5, 97.5])
        mean_corr = float(np.nanmean(corr))
        out.append({"group_type": gt, "indicators": int(len(sub)), "mean_corr": mean_corr, "median_corr": float(np.nanmedian(corr)),
                    "share_corr_positive": float(np.mean(corr > 0)), "mean_err": float(err.mean()), "mean_flat": float(flat.mean()),
                    "pooled_skill": float(1 - err.mean() / flat.mean()), "skill_ci": [float(lo), float(hi)], "mean_amp": float(np.nanmean(sub["amp"])),
                    "beats_flat": int((err < flat).sum()), "verdict": verdict_of(mean_corr, float(lo))})
    return out


# ---------------------------------------------------------------------------
# B、C. 情境資料
# ---------------------------------------------------------------------------

def load_scenario_data(set_id: str, people: dict[str, dict], n: int):
    sc = load_scenario(SCENARIO)
    conditions = expand(SCENARIO)
    cfgs = {c.id: RunConfig(indicator=c.id, persona_set=set_id, n=n, frame="roleplay", effort="medium", life_layer="life-v2") for c in conditions}
    missing = [c.id for c in cfgs.values() if not (OUTPUTS / c.run_id / "responses.jsonl").exists()]
    if missing:
        raise SystemExit(f"缺少已完成的 run（本腳本不呼叫 API）：{missing}")
    df = acceptance_frame(conditions, {k: OUTPUTS / c.run_id for k, c in cfgs.items()}, sc["analysis"], people)
    ids = sorted(df["persona_id"].unique())
    wide = df.pivot_table(index="persona_id", columns=["billing", "price"], values="accept").loc[ids]
    hold = df.groupby("persona_id")["hold"].mean().loc[ids]
    return sc, ids, wide, hold


def build_features(set_id: str, people: dict[str, dict], ids: list[str]) -> pd.DataFrame:
    life, traits = load_layer(set_id, "life-v2"), load_layer(set_id, "traits-v1")
    rows = []
    for pid in ids:
        p = people[pid]
        age = float(p["age"])
        rows.append({"age": age, "age_sq": age ** 2, "female": float(p["sex"] == "女"), "edu": float(EDU_LEVEL[p["education"]]),
                     "employed": float(p["labor_status"] == "就業"), "married": float(p["marital"].startswith("有偶")),
                     "div_wid": float(p["marital"].startswith(("離婚", "喪偶"))), "income": float(INCOME_BANDS.index(life[pid]["income"])),
                     **{f: float(life[pid][f]) for f in LIFE_FLAGS}, **{t: float(traits[pid][t]) for t in TRAITS}})
    df = pd.DataFrame(rows, index=ids)
    df["age_sq"] = (df["age"] - df["age"].mean()) ** 2  # 中心化後再平方，和線性項的共線性才小
    df["age"] = df["age"] - df["age"].mean()
    return df


def drivers(feats: pd.DataFrame, outcomes: dict[str, np.ndarray], reps: int, verdicts: dict[str, str], mean_age: float) -> dict:
    X = feats.to_numpy()
    names = list(feats.columns)
    Z = _zscore(X)
    vif = [float(1 / max(1e-9, 1 - standardized_ols(np.delete(Z, j, axis=1), Z[:, j])[1])) for j in range(Z.shape[1])]
    out = {"features": names, "vif": dict(zip(names, vif)), "regressions": {}, "univariate": {}}
    for key, y in outcomes.items():
        beta, r2 = standardized_ols(X, y)
        boots = bootstrap_ols(X, y, reps)
        lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
        sd_y = float(y.std())
        out["regressions"][key] = {
            "r2": r2, "adj_r2": 1 - (1 - r2) * (len(y) - 1) / (len(y) - len(names) - 1), "n": int(len(y)), "sd_y_pp": 100 * sd_y,
            "coef": [{"feature": f, "label": LABELS[f], "beta": float(b), "lo": float(l), "hi": float(h), "pp_per_sd": float(100 * b * sd_y),
                      "ci_excludes_0": bool(l > 0 or h < 0), "dimension": FEATURE_DIM.get(f), "dimension_verdict": verdicts.get(FEATURE_DIM.get(f), "未驗證")}
                     for f, b, l, h in zip(names, beta, lo, hi)]}
    f = feats
    # 商業保險 × 實支實付的 2×2（迴歸裡兩者符號相反，先看原始平均）
    cells = []
    for com in (True, False):
        for reim in (True, False):
            m = ((f["commercial_insurance"] > 0.5) == com).to_numpy() & ((f["reimbursement_medical"] > 0.5) == reim).to_numpy()
            if m.any():
                cells.append({"commercial_insurance": com, "reimbursement_medical": reim, "n": int(m.sum()),
                              **{k: float(100 * y[m].mean()) for k, y in outcomes.items()}})
    out["insurance_cells"] = cells
    # 單變量：主要的二元特徵（連續特徵取門檻）
    binaries = {"female": f["female"] > 0.5, "age_50plus": f["age"] + mean_age >= 50, "employed": f["employed"] > 0.5,
                "married": f["married"] > 0.5, "college_plus": f["edu"] >= 3, "income_5plus": f["income"] >= 3,
                **{k: f[k] > 0.5 for k in LIFE_FLAGS},
                **{f"{t}_above_median": f[t] > f[t].median() for t in TRAITS}}
    for key, y in outcomes.items():
        rows = []
        for name, mask in binaries.items():
            m = mask.to_numpy()
            if m.sum() < 10 or (~m).sum() < 10:
                continue
            d, lo, hi = boot_diff(y, m, reps)
            rows.append({"feature": name, "n_with": int(m.sum()), "n_without": int((~m).sum()), "mean_with": float(100 * y[m].mean()),
                         "mean_without": float(100 * y[~m].mean()), "diff_pp": 100 * d, "lo": 100 * lo, "hi": 100 * hi, "ci_excludes_0": bool(lo > 0 or hi < 0)})
        out["univariate"][key] = rows
    return out


def segment_distributions(ids: list[str], people: dict, wide: pd.DataFrame, hold: pd.Series, life: dict) -> list[dict]:
    seg = pd.DataFrame([segment_of(people[pid]) for pid in ids], index=ids)[["年齡"]]
    seg["收入"] = [life[pid]["income"] for pid in ids]
    seg["已有實支實付"] = np.where([life[pid]["reimbursement_medical"] for pid in ids], "已有", "沒有")
    out = []
    for col in seg.columns:
        labels = [b for b in INCOME_BANDS if b in set(seg[col])] if col == "收入" else sorted(set(seg[col]))
        for label in labels:
            members = list(seg.index[seg[col] == label])
            row = {"split": col, "segment": label, "n": len(members), "prices": {}}
            for price in (300, 1500):
                v = wide.loc[members, ("monthly", price)].to_numpy()
                row["prices"][str(price)] = {**quantile_summary(v), "bimodality": bimodality_coefficient(v)}
            out.append(row)
        for price in (300, 1500):
            v = wide[("monthly", price)].to_numpy()
            out.append({"split": col, "segment": f"_eta2@{price}", "eta2": eta_squared(v, seg[col].to_numpy())})
    out.append({"split": "全體", "segment": "全體", "n": len(ids), "prices": {
        str(price): {**quantile_summary(wide[("monthly", price)].to_numpy()), "bimodality": bimodality_coefficient(wide[("monthly", price)].to_numpy())}
        for price in (300, 1500)}})
    return out


def clustering(ids: list[str], wide: pd.DataFrame, feats: pd.DataFrame, raw_feats: dict, ks=(2, 3, 4, 5), seed: int = 0, boot_reps: int = 100) -> dict:
    X = wide.to_numpy()
    cols = [f"{b}-{p}" for b, p in wide.columns]
    fits = {k: kmeans(X, k, seed=seed) for k in ks}
    scores = [{"k": k, "silhouette": silhouette(X, fits[k][0]), "inertia": fits[k][2], "sizes": sorted(np.bincount(fits[k][0]).tolist(), reverse=True)} for k in ks]
    best = max(scores, key=lambda s: s["silhouette"])["k"]
    labels, centers, _ = fits[best]
    rng = np.random.default_rng(seed + 1)
    aris = []
    for _ in range(boot_reps):
        i = rng.integers(0, len(X), len(X))
        _, c, _ = kmeans(X[i], best, n_init=5, seed=int(rng.integers(1 << 30)))
        aris.append(adjusted_rand(labels, assign(X, c)))
    order = np.argsort(-centers.mean(axis=1))  # 接受度高的群排前面
    remap = {int(old): new for new, old in enumerate(order)}
    labels = np.array([remap[int(x)] for x in labels])
    overall_mean, overall_sd = raw_feats["df"].mean(), raw_feats["df"].std(ddof=0)
    clusters = []
    for c in range(best):
        m = labels == c
        sub = raw_feats["df"][m]
        rest = raw_feats["df"][~m]
        prof = []
        for f in raw_feats["df"].columns:
            diff = float(sub[f].mean() - overall_mean[f])
            se = float(np.sqrt(sub[f].var(ddof=1) / m.sum() + rest[f].var(ddof=1) / (~m).sum())) if m.sum() > 1 else float("nan")
            prof.append({"feature": f, "label": LABELS[f], "mean": float(sub[f].mean()), "overall": float(overall_mean[f]), "diff": diff,
                         "std_diff": float(diff / overall_sd[f]) if overall_sd[f] > 0 else 0.0, "z_vs_rest": float((sub[f].mean() - rest[f].mean()) / se) if se and se > 0 else 0.0})
        prof.sort(key=lambda r: -abs(r["z_vs_rest"]))
        curve = wide[m].mean()
        clusters.append({"cluster": c, "n": int(m.sum()), "share": float(m.mean()), "mean_curve": {k: float(v) for k, v in zip(cols, curve.to_numpy())},
                         "accept_300": float(wide[m][("monthly", 300)].mean()), "accept_1500": float(wide[m][("monthly", 1500)].mean()),
                         "sensitivity": float((wide[m][("monthly", 300)] - wide[m][("monthly", 1500)]).mean()),
                         "within_sd_300": float(wide[m][("monthly", 300)].std()), "profile": prof})
    shape = X - X.mean(axis=1, keepdims=True)  # 扣掉每人自己的平均：只看曲線形狀（對價格的反應）
    shape_scores = [{"k": k, "silhouette": silhouette(shape, (f := kmeans(shape, k, seed=seed))[0]), "sizes": sorted(np.bincount(f[0]).tolist(), reverse=True)} for k in ks]
    return {"shape_scores": shape_scores, "columns": cols, "scores": scores, "chosen_k": best, "bootstrap_ari_mean": float(np.mean(aris)), "bootstrap_ari_p10": float(np.percentile(aris, 10)),
            "clusters": clusters, "labels": dict(zip(ids, labels.tolist()))}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--reps", type=int, default=500)
    parser.add_argument("--out", default="docs/experiments/segments.json")
    args = parser.parse_args()

    set_id = active_set_id()
    people = {p["persona_id"]: p for p in load_persona_set(set_id)}
    result: dict = {"persona_set": set_id, "n": args.n, "min_group_n": MIN_GROUP_N}

    # A
    rows = segment_validity(set_id, people, args.n)
    summary = summarize_validity(rows)
    finance = summarize_validity(rows, domains=FINANCE_DOMAINS)
    result["A"] = {"units": rows, "summary": summary, "summary_finance": finance, "finance_domains": list(FINANCE_DOMAINS)}
    print("== A. 客群效度（各指標平均後再跨指標；CCI 三個月合為一個）==")
    print(pd.DataFrame(summary).drop(columns=["skill_ci"]).round(3).to_string(index=False))
    for s in summary:
        print(f"  {s['group_type']}: 合併技巧 {s['pooled_skill']:+.3f} [{s['skill_ci'][0]:+.3f}, {s['skill_ci'][1]:+.3f}] → {s['verdict']}")
    print("-- 只看金融相關領域", FINANCE_DOMAINS)
    print(pd.DataFrame(finance).drop(columns=["skill_ci"]).round(3).to_string(index=False))
    for s in finance:
        print(f"  {s['group_type']}: 合併技巧 {s['pooled_skill']:+.3f} [{s['skill_ci'][0]:+.3f}, {s['skill_ci'][1]:+.3f}] → {s['verdict']}")
    verdicts = {s["group_type"]: s["verdict"] for s in summary}

    # B、C
    sc, ids, wide, hold = load_scenario_data(set_id, people, args.n)
    feats = build_features(set_id, people, ids)
    mean_age = float(np.mean([people[i]["age"] for i in ids]))
    y300 = wide[("monthly", 300)].to_numpy()
    y1500 = wide[("monthly", 1500)].to_numpy()
    outcomes = {"accept_300": y300, "sensitivity": y300 - y1500}
    result["scenario"] = {"id": SCENARIO, "n": len(ids), "mean_age": mean_age, "hold_agrees_with_life_flag": float(np.mean((hold.to_numpy() >= 0.5) == (feats["reimbursement_medical"].to_numpy() > 0.5))),
                          "curve_mean": {f"{b}-{p}": float(wide[(b, p)].mean()) for b, p in wide.columns}}
    result["B"] = drivers(feats, outcomes, args.reps, verdicts, mean_age)
    for key, reg in result["B"]["regressions"].items():
        print(f"\n== B. {key}（n={reg['n']}，R²={reg['r2']:.3f}，調整後 {reg['adj_r2']:.3f}）==")
        for c in sorted(reg["coef"], key=lambda c: -abs(c["beta"]))[:10]:
            print(f"  {c['label']:<20} β={c['beta']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}] {'*' if c['ci_excludes_0'] else ' '} {c['pp_per_sd']:+.1f}pp/SD")

    life = load_layer(set_id, "life-v2")
    result["C_segments"] = segment_distributions(ids, people, wide, hold, life)
    for r in result["C_segments"]:
        if "prices" in r:
            a, b = r["prices"]["300"], r["prices"]["1500"]
            print(f"  {r['split']}/{r['segment']:<12} n={r['n']:<4} @300 p50={a['p50']:.2f} IQR=[{a['p25']:.2f},{a['p75']:.2f}] ≤5%={a['share_at_or_below_low']:.2f} >50%={a['share_above_high']:.2f} BC={a['bimodality']:.2f} | "
                  f"@1500 p50={b['p50']:.2f} ≤5%={b['share_at_or_below_low']:.2f} >50%={b['share_above_high']:.2f}")
        else:
            print(f"  {r['split']} {r['segment']} = {r['eta2']:.3f}")
    raw = {"df": feats.drop(columns=["age_sq"]).assign(age=lambda d: d["age"] + mean_age)}
    result["C_clusters"] = clustering(ids, wide, feats, raw)
    cl = result["C_clusters"]
    print("\n== C. k-means ==")
    for s in cl["scores"]:
        print(f"  k={s['k']} silhouette={s['silhouette']:.3f} inertia={s['inertia']:.2f} sizes={s['sizes']}")
    for s in cl["shape_scores"]:
        print(f"  （只看形狀）k={s['k']} silhouette={s['silhouette']:.3f} sizes={s['sizes']}")
    print(f"  選 k={cl['chosen_k']}；bootstrap ARI 平均 {cl['bootstrap_ari_mean']:.2f}（p10 {cl['bootstrap_ari_p10']:.2f}）")
    for c in cl["clusters"]:
        print(f"  群 {c['cluster']}: n={c['n']} @300={c['accept_300']:.2f} @1500={c['accept_1500']:.2f} 敏感度={c['sensitivity']:+.2f}  "
              + "；".join(f"{p['label']} {p['mean']:.2f}（總體 {p['overall']:.2f}，z={p['z_vs_rest']:+.1f}）" for p in c["profile"][:5]))

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
    print(f"\n寫入 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""小樣本真人交易資料：問卷資訊能不能預測個人的逐期決策？（Liêu & Pelster 2020 的實驗室資料）

資料：data/raw/liu_pelster_2020/data_de_scopic.csv（81 人 × 17 輪：3 輪練習 + 14 期；6 檔股票 A–F）。
設計、成功標準（事先寫定）與結果見 docs/lp-disposition.md。

預測單位：受試者 × 期 × 股票。
- 賣出事件：期初持有該股；y = 該期賣出至少一股。
- 買進事件：期初現金買得起該股至少一股；y = 該期買進至少一股。

三個部分：
1. --offline：真人處分效果（Odean PGR - PLR）、ML 基準（留一人交叉驗證）、問卷與處分效果的相關。不需要 API。
2. LLM 代理人（老師強迫：看到本人真實的過去）：--dry-run 只算呼叫數與花費；--run 才會呼叫 API；--score 只評分已有的快取結果。
3. 預設（沒給任何模式）等同 --offline。

  uv run python scripts/experiments/lp_disposition.py --offline
  uv run python scripts/experiments/lp_disposition.py --dry-run --limit 2
  uv run python scripts/experiments/lp_disposition.py --run --limit 2 --conditions C0,C1,C2   # 會打 API（Haiku）
  uv run python scripts/experiments/lp_disposition.py --score --limit 2                        # 只評分快取
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "liu_pelster_2020"
CSV = RAW / "data_de_scopic.csv"
OUTPUTS = ROOT / "outputs" / "lp"
OUT_OFFLINE = ROOT / "docs" / "experiments" / "lp_disposition_offline.json"
OUT_LLM = ROOT / "docs" / "experiments" / "lp_disposition.json"

STOCKS = "ABCDEF"
N_ROUNDS, N_PRACTICE, N_PERIODS = 17, 3, 14
START_CASH = 10_000
PROMPT_ID = "lp/predict"
MODEL = "claude-haiku-5-5"

# Haiku 價格（美元 / 百萬 tokens，見 CLAUDE.md）；快取讀取約一成、5 分鐘快取寫入 1.25 倍
PRICE_IN, PRICE_OUT = 0.10, 0.50
CACHE_READ_RATIO, CACHE_WRITE_RATIO = 0.10, 1.25
MIN_CACHE_TOKENS = 512
CHARS_PER_TOKEN = 2.8  # 與 twin_individual 相同（2026-11-08 實測）
# docs/experiments/twin_individual.json：600 次呼叫 1.309 美元，約 14k 輸入、1.5k 輸出 tokens / 次
TWIN_COST_PER_CALL = 1.309 / 600
EST_OUTPUT_TOKENS = 1500

EPS = 0.02  # 機率截尾
LAMBDA = 10.0  # ML 的 L2
LAMBDA_CAL = 1.0  # LLM 校正用
CROWD_K = 5.0  # (c2) 向全體比例收縮的 pseudo-count
REPS = 2000
SEED = 0

Q_NAMES = ["age", "male", "finance", "business", "economics", "experience", "recognize", "hl_safe", "eg_lottery", "coin_accept"]
FORBIDDEN_WORDS = ("disposition", "處分", "bias", "偏誤")
CONDITIONS = {
    "C0": "無人格",
    "C1": "人口欄位 + 交易經驗",
    "C2": "C1 + 風險與損失趨避（事實與相對位置）",
}

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "predictions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "stock": {"type": "string", "enum": list(STOCKS)},
                    "p_sell": {"type": "number"},
                    "p_buy": {"type": "number"},
                },
                "required": ["stock", "p_sell", "p_buy"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["predictions"],
    "additionalProperties": False,
}


# ----------------------------------------------------------------------------------------------
# 資料：CSV → 面板
# ----------------------------------------------------------------------------------------------

_RENAME = {
    "participant.code": "code", "participant._current_app_name": "app", "session.code": "session",
    "group.id_in_subsession": "group", "subsession.round_number": "round",
}


@dataclass
class Panel:
    """pre / buy / sell：(人, 17 輪, 6 檔)；prices：(17, 6)，所有人相同。treat = 1 為 spt1（依獲利交易比例排名）。"""

    codes: list[str]
    treat: np.ndarray
    session: list[str]
    group: np.ndarray
    q: pd.DataFrame  # 列 = 人，欄 = Q_NAMES
    pre: np.ndarray
    buy: np.ndarray
    sell: np.ndarray
    prices: np.ndarray
    result_final: np.ndarray  # (人, 17)；含下一輪價格，只用來驗證，不是特徵

    @property
    def n(self) -> int:
        return len(self.codes)


def _lead_int(value: Any) -> float:
    """"1 - no experience in trading" → 1；"4: ..." → 4；沒有數字 → nan。"""
    match = re.match(r"\s*(\d+)", str(value))
    return float(match.group(1)) if match else math.nan


def _yes(value: Any) -> float:
    return 1.0 if str(value).strip().lower() in ("yes", "true", "1") else 0.0


def _count_choices(row: pd.Series, prefix: str, n: int, accept: str) -> float:
    """十題中選到 accept 開頭的次數；任何一題缺值 → nan。"""
    vals = [row.get(f"{prefix}{j}") for j in range(1, n + 1)]
    if any(not isinstance(v, str) or not v.strip() for v in vals):
        return math.nan
    return float(sum(v.strip().upper().startswith(accept.upper()) for v in vals))


def parse_panel(df: pd.DataFrame) -> Panel:
    """原始 CSV（DataFrame）→ Panel。只做解析與結構檢查，不執行任何檔案內容。"""
    df = df.rename(columns=_RENAME)
    prices = None
    codes, treat, sessions, groups, q_rows = [], [], [], [], []
    pre, buy, sell, res = [], [], [], []
    for code, g in df.groupby("code", sort=True):
        g = g.sort_values("round").reset_index(drop=True)
        if list(g["round"]) != list(range(1, N_ROUNDS + 1)):
            raise ValueError(f"{code}：輪次不是 1..{N_ROUNDS}")
        merged = g.bfill().iloc[0]  # 每欄第一個非空值（人口欄位在第 1 輪，風險測驗在最後一輪）
        p = g[[f"player.price_{s.lower()}" for s in STOCKS]].to_numpy(float)
        if prices is None:
            prices = p
        elif not np.array_equal(prices, p):
            raise ValueError(f"{code}：價格路徑和其他人不同")
        codes.append(code)
        treat.append(1 if str(g["app"].iloc[0]) == "spt1" else 0)
        sessions.append(str(g["session"].iloc[0]))
        groups.append(int(g["group"].iloc[0]))
        q_rows.append({
            "age": float(merged["player.age"]),
            "male": 1.0 if str(merged["player.gender"]).strip().lower() == "male" else 0.0,
            "finance": _yes(merged["player.finance"]),
            "business": _yes(merged["player.business"]),
            "economics": _yes(merged["player.economics"]),
            "experience": _lead_int(merged["player.selfassessment"]),
            "recognize": _yes(merged["player.recognize_participants"]),
            "hl_safe": _count_choices(merged, "player.holt_laury", 10, "A"),
            "eg_lottery": _lead_int(merged["player.lottery"]),
            "coin_accept": _count_choices(merged, "player.coin_", 10, "A"),
        })
        pre.append(g[[f"player.quantity_pre_{s.lower()}" for s in STOCKS]].to_numpy(float))
        buy.append(g[[f"player.quantity_buy_{s.lower()}" for s in STOCKS]].to_numpy(float))
        sell.append(g[[f"player.quantity_sell_{s.lower()}" for s in STOCKS]].to_numpy(float))
        res.append(g["player.result_final"].to_numpy(float))
    panel = Panel(
        codes, np.array(treat), sessions, np.array(groups), pd.DataFrame(q_rows, columns=Q_NAMES),
        np.array(pre), np.array(buy), np.array(sell), prices, np.array(res),
    )
    validate_panel(panel)
    return panel


def validate_panel(panel: Panel) -> None:
    """結構檢查：練習後重設、持股連續、買賣與持股一致、不賣超過持有、現金不為負、result_final 的時間對齊。"""
    for i, code in enumerate(panel.codes):
        pre, buy, sell, p = panel.pre[i], panel.buy[i], panel.sell[i], panel.prices
        if pre[N_PRACTICE].any():
            raise ValueError(f"{code}：第 {N_PRACTICE + 1} 輪（第 1 期）期初持股不是 0")
        end = pre + buy - sell
        if (end < 0).any():
            raise ValueError(f"{code}：賣超過持有")
        if not np.array_equal(pre[N_PRACTICE + 1:], end[N_PRACTICE:-1]):
            raise ValueError(f"{code}：期初持股和上一期期末不連續")
        cash = float(START_CASH)
        for r in range(N_PRACTICE, N_ROUNDS):
            cash += float((sell[r] * p[r]).sum() - (buy[r] * p[r]).sum())
            if cash < -1e-6:
                raise ValueError(f"{code}：現金為負")
            if r + 1 < N_ROUNDS and abs(cash + float((end[r] * p[r + 1]).sum()) - panel.result_final[i, r]) > 1e-6:
                raise ValueError(f"{code}：result_final 與（現金 + 期末持股 × 下一輪價格）不符")


def load_panel(path: Path = CSV) -> Panel:
    if not path.exists():
        raise FileNotFoundError(f"找不到 {path}；下載方式見 docs/lp-disposition.md 第 1 節")
    return parse_panel(pd.read_csv(path))


# ----------------------------------------------------------------------------------------------
# 持有部位：平均成本與各種參考價格
# ----------------------------------------------------------------------------------------------


def build_positions(panel: Panel) -> pd.DataFrame:
    """每人 × 期（1..14）× 股票一列。cost_*：期初持有部位的參考價格（沒持有 = nan），只用當期以前的買進。"""
    rows = []
    p = panel.prices
    for i in range(panel.n):
        h = np.zeros(6)
        avg = np.zeros(6)
        last = np.zeros(6)
        first = np.zeros(6)
        cash = float(START_CASH)
        sold_hist = np.zeros(6, dtype=bool)  # 上一期對該檔是否賣出／買進
        bought_hist = np.zeros(6, dtype=bool)
        for t in range(1, N_PERIODS + 1):
            r = N_PRACTICE + t - 1
            price, prev, p0 = p[r], p[r - 1], p[N_PRACTICE - 1]
            assert np.array_equal(h, panel.pre[i, r]), "持股重建不一致"
            pv = cash + float((h * price).sum())
            n_held = int((h > 0).sum())
            for s in range(6):
                held = h[s] > 0
                rows.append({
                    "pi": i, "t": t, "s": s, "pre": h[s], "price": price[s], "prev": prev[s], "p0": p0[s],
                    "cash": cash, "pv": pv, "n_held": n_held, "treat": int(panel.treat[i]),
                    "sell_q": panel.sell[i, r, s], "buy_q": panel.buy[i, r, s],
                    "cost_avg": avg[s] if held else math.nan,
                    "cost_last": last[s] if held else math.nan,
                    "cost_first": first[s] if held else math.nan,
                    "prev_sold": bool(sold_hist[s]), "prev_bought": bool(bought_hist[s]),
                })
            # 更新：先賣（平均不變，歸零重算），再買
            for s in range(6):
                sq, bq = panel.sell[i, r, s], panel.buy[i, r, s]
                cash += sq * price[s] - bq * price[s]
                h[s] -= sq
                if h[s] == 0:
                    avg[s] = last[s] = first[s] = 0.0
                if bq > 0:
                    if h[s] == 0:
                        first[s] = price[s]
                    avg[s] = (avg[s] * h[s] + price[s] * bq) / (h[s] + bq)
                    last[s] = price[s]
                    h[s] += bq
            sold_hist = panel.sell[i, r] > 0
            bought_hist = panel.buy[i, r] > 0
    pos = pd.DataFrame(rows)
    pos["sell_elig"] = pos["pre"] > 0
    pos["buy_elig"] = pos["cash"] >= pos["price"]
    pos["sold"] = pos["sell_q"] > 0
    pos["bought"] = pos["buy_q"] > 0
    return pos


def event_diagnostics(pos: pd.DataFrame) -> dict[str, Any]:
    se, be = pos[pos.sell_elig], pos[pos.buy_elig]
    return {
        "sell_events": int(len(se)), "sell_rate": round(float(se.sold.mean()), 4),
        "buy_events": int(len(be)), "buy_rate": round(float(be.bought.mean()), 4),
        "buys_without_cash_at_start": int((pos.bought & ~pos.buy_elig).sum()),
        "sell_and_buy_same_stock_same_period": int((pos.sold & pos.bought).sum()),
        "positions_held": int(pos.sell_elig.sum()),
    }


# ----------------------------------------------------------------------------------------------
# 處分效果（Odean 1998）
# ----------------------------------------------------------------------------------------------

DE_VARIANTS = {
    "primary": "平均成本、每期都計、全期加總（主要）",
    "period_avg": "平均成本、逐期算 PGR / PLR 再對有定義的期取平均（工作論文的描述）",
    "sale_days": "平均成本、只計有賣出的期、全期加總（Odean 原始算法）",
    "last_price": "最近一次買進價、每期都計、全期加總",
    "first_price": "本部位第一次買進價、每期都計、全期加總",
    "shares": "平均成本、以股數計（賣出股數 / 持有股數）、全期加總（事後加入，見文件第 8 節）",
    "shares_period_avg": "平均成本、以股數計、逐期算再對有定義的期取平均（事後加入）",
}


def classify(pos: pd.DataFrame, cost_col: str) -> pd.DataFrame:
    """持有的列分成 RG / PG / RL / PL（價格等於成本的不計）。"""
    held = pos[pos.sell_elig].copy()
    c = held[cost_col]
    held["gain"] = held.price > c
    held["loss"] = held.price < c
    held["RG"] = held.gain & held.sold
    held["PG"] = held.gain & ~held.sold
    held["RL"] = held.loss & held.sold
    held["PL"] = held.loss & ~held.sold
    return held


def _ratio(a: pd.Series, b: pd.Series) -> pd.Series:
    d = a + b
    return (a / d).where(d > 0)


def de_per_participant(pos: pd.DataFrame, n: int, variant: str = "primary") -> pd.DataFrame:
    """每人的 RG、PG、RL、PL、PGR、PLR、DE（分母為 0 → nan）。"""
    cost = {"last_price": "cost_last", "first_price": "cost_first"}.get(variant, "cost_avg")
    held = classify(pos, cost)
    if variant.startswith("shares"):  # 以股數計：實現 = 賣出股數，帳面 = 沒賣的股數
        sq, rest = held.sell_q, held.pre - held.sell_q
        held["RG"], held["PG"] = sq.where(held.gain, 0.0), rest.where(held.gain, 0.0)
        held["RL"], held["PL"] = sq.where(held.loss, 0.0), rest.where(held.loss, 0.0)
    if variant == "sale_days":
        sold_any = held.groupby(["pi", "t"])["sold"].transform("any")
        held = held[sold_any]
    cols = ["RG", "PG", "RL", "PL"]
    if variant in ("period_avg", "shares_period_avg"):
        per = held.groupby(["pi", "t"])[cols].sum()
        per["PGR"], per["PLR"] = _ratio(per.RG, per.PG), _ratio(per.RL, per.PL)
        out = per.groupby("pi").agg(RG=("RG", "sum"), PG=("PG", "sum"), RL=("RL", "sum"), PL=("PL", "sum"), PGR=("PGR", "mean"), PLR=("PLR", "mean"))
    else:
        out = held.groupby("pi")[cols].sum()
        out["PGR"], out["PLR"] = _ratio(out.RG, out.PG), _ratio(out.RL, out.PL)
    out = out.reindex(range(n))
    out[cols] = out[cols].fillna(0)
    out["DE"] = out.PGR - out.PLR
    return out


def pooled_de(counts: pd.DataFrame) -> dict[str, float]:
    s = counts[["RG", "PG", "RL", "PL"]].sum()
    pgr = s.RG / (s.RG + s.PG) if s.RG + s.PG else math.nan
    plr = s.RL / (s.RL + s.PL) if s.RL + s.PL else math.nan
    return {"PGR": pgr, "PLR": plr, "DE": pgr - plr}


def ci(draws: np.ndarray, point: float) -> dict[str, float | None]:
    draws = draws[~np.isnan(draws)]
    # 人數太少（例如 2 人的試跑）時重抽的相關全是 NaN：區間給 None，不要當掉
    if draws.size == 0:
        return {"value": None if math.isnan(point) else round(float(point), 4), "lo": None, "hi": None}
    return {"value": round(float(point), 4), "lo": round(float(np.percentile(draws, 2.5)), 4), "hi": round(float(np.percentile(draws, 97.5)), 4)}


def de_summary(pos: pd.DataFrame, panel: Panel, reps: int = REPS, seed: int = SEED) -> dict[str, Any]:
    """各種算法的 PGR / PLR / DE：全體與依處理組；以受試者為單位的 bootstrap。"""
    n = panel.n
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (reps, n))
    out: dict[str, Any] = {}
    for name, label in DE_VARIANTS.items():
        d = de_per_participant(pos, n, name)
        entry: dict[str, Any] = {"label": label, "n_defined": int(d.DE.notna().sum())}
        for grp, mask in (("all", np.ones(n, bool)), ("control_spt2", panel.treat == 0), ("treatment_spt1", panel.treat == 1)):
            sub = d[mask]
            entry[grp] = {
                "n": int(mask.sum()), "n_de_defined": int(sub.DE.notna().sum()),
                "mean_PGR": round(float(sub.PGR.mean()), 4), "mean_PLR": round(float(sub.PLR.mean()), 4),
                "mean_DE": round(float(sub.DE.mean()), 4),
            }
        dv = d.DE.to_numpy()
        draws = np.array([np.nanmean(dv[i]) for i in idx])
        entry["mean_DE_ci"] = ci(draws, np.nanmean(dv))
        # 母體合併（加總計次）
        pooled = pooled_de(d)
        pd_draws = np.array([pooled_de(d.iloc[i])["DE"] for i in idx[:500]])
        entry["pooled"] = {k: round(float(v), 4) for k, v in pooled.items()} | {"DE_ci": ci(pd_draws, pooled["DE"])}
        tdiff = np.array([
            np.nanmean(dv[i][panel.treat[i] == 1]) - np.nanmean(dv[i][panel.treat[i] == 0]) for i in idx
        ])
        entry["treatment_minus_control_DE"] = ci(tdiff, np.nanmean(dv[panel.treat == 1]) - np.nanmean(dv[panel.treat == 0]))
        out[name] = entry
    return out


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    m = ~(np.isnan(x) | np.isnan(y))
    if m.sum() < 3:
        return math.nan
    rx, ry = pd.Series(x[m]).rank().to_numpy(), pd.Series(y[m]).rank().to_numpy()
    if rx.std() == 0 or ry.std() == 0:
        return math.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def questionnaire_de_correlations(de: np.ndarray, panel: Panel, reps: int = REPS, seed: int = SEED) -> dict[str, Any]:
    """Spearman(DE, 每個問卷變項)，以受試者為單位的 bootstrap 區間；另含處理組（對照用）。"""
    rng = np.random.default_rng(seed)
    n = panel.n
    idx = rng.integers(0, n, (reps, n))
    out = {}
    cols = {name: panel.q[name].to_numpy(float) for name in Q_NAMES} | {"treatment_spt1": panel.treat.astype(float)}
    for name, x in cols.items():
        point = spearman(de, x)
        draws = np.array([spearman(de[i], x[i]) for i in idx])
        out[name] = ci(draws, point) | {"n": int((~(np.isnan(de) | np.isnan(x))).sum())}
    return out


# ----------------------------------------------------------------------------------------------
# 機器學習基準（只用 numpy）
# ----------------------------------------------------------------------------------------------


def fit_logit(X: np.ndarray, y: np.ndarray, lam: float, iters: int = 50) -> np.ndarray:
    """L2 logistic（IRLS）；截距不罰。回傳 (d+1,) 係數，第 0 個是截距。"""
    n, d = X.shape
    Xb = np.hstack([np.ones((n, 1)), X])
    w = np.zeros(d + 1)
    pen = np.r_[0.0, np.full(d, lam)]
    for _ in range(iters):
        eta = np.clip(Xb @ w, -30, 30)
        p = 1 / (1 + np.exp(-eta))
        W = p * (1 - p) + 1e-9
        grad = Xb.T @ (p - y) + pen * w
        hess = (Xb * W[:, None]).T @ Xb + np.diag(pen)
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def predict_logit(w: np.ndarray, X: np.ndarray) -> np.ndarray:
    eta = np.clip(w[0] + X @ w[1:], -30, 30)
    return 1 / (1 + np.exp(-eta))


def state_features(pos: pd.DataFrame, hist: bool = False) -> pd.DataFrame:
    """狀態特徵（只用當期以前的資訊）。hist=True 加上本人過去的行為（模型 d）。"""
    f = pd.DataFrame(index=pos.index)
    for s, letter in enumerate(STOCKS):
        f[f"stock_{letter}"] = (pos.s == s).astype(float)
    held = pos.pre > 0
    gain = (held & (pos.price > pos.cost_avg)).astype(float)
    f["period"] = pos.t / N_PERIODS
    f["treat"] = pos.treat.astype(float)
    f["up_last"] = (pos.price > pos.prev).astype(float)
    f["dprice"] = ((pos.price - pos.prev) / pos.prev).clip(-0.2, 0.2)
    f["cum_ret"] = pos.price / pos.p0 - 1
    f["cash_frac"] = pos.cash / pos.pv
    f["n_held"] = pos.n_held.astype(float)
    f["held"] = held.astype(float)
    f["weight"] = pos.pre * pos.price / pos.pv
    f["log_pre"] = np.log1p(pos.pre)
    f["gain"] = gain
    f["loss"] = (held & (pos.price < pos.cost_avg)).astype(float)
    f["relret"] = (pos.price / pos.cost_avg - 1).clip(-0.5, 0.5).where(held, 0.0)
    if hist:
        g = pos.sort_values(["pi", "t"])
        # 往前累計（不含當期）：賣出事件數與賣出數、買進事件數與買進數
        per = g.assign(
            se=g.sell_elig.astype(float), sh=(g.sell_elig & g.sold).astype(float),
            be=g.buy_elig.astype(float), bh=(g.buy_elig & g.bought).astype(float),
        ).groupby(["pi", "t"])[["se", "sh", "be", "bh"]].sum()
        cum = per.groupby("pi").cumsum() - per
        c = cum.reindex(pd.MultiIndex.from_arrays([pos.pi.to_numpy(), pos.t.to_numpy()])).to_numpy()
        f["own_sell_rate"] = (c[:, 1] + 1) / (c[:, 0] + 2)
        f["own_buy_rate"] = (c[:, 3] + 1) / (c[:, 2] + 2)
        f["prev_sold_same"] = pos.prev_sold.astype(float)
        f["prev_bought_same"] = pos.prev_bought.astype(float)
    return f


def questionnaire_features(pos: pd.DataFrame, panel: Panel, interact: bool) -> pd.DataFrame:
    q = panel.q.iloc[pos.pi.to_numpy()].reset_index(drop=True)
    q.index = pos.index
    q = q.fillna(q.median())  # 缺值（若有）以全體中位數補；正式資料沒有缺值
    out = q.copy()
    if interact:
        gain = ((pos.pre > 0) & (pos.price > pos.cost_avg)).astype(float)
        for c in Q_NAMES:
            out[f"{c}_x_gain"] = q[c] * gain
    return out


def _standardize(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu, sd = train.mean(axis=0), train.std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (train - mu) / sd, (test - mu) / sd


def lopo_logit(X: np.ndarray, y: np.ndarray, pi: np.ndarray, lam: float) -> np.ndarray:
    """留一人：每位受試者的預測來自只用其他人訓練的模型（標準化也只用訓練折）。"""
    out = np.empty(len(y))
    for i in np.unique(pi):
        te = pi == i
        Xtr, Xte = _standardize(X[~te], X[te])
        w = fit_logit(Xtr, y[~te], lam)
        out[te] = predict_logit(w, Xte)
    return out


def lopo_rate(y: np.ndarray, pi: np.ndarray) -> np.ndarray:
    """(c)：其他人的平均比例。"""
    out = np.empty(len(y))
    total, n = y.sum(), len(y)
    for i in np.unique(pi):
        te = pi == i
        out[te] = (total - y[te].sum()) / (n - te.sum())
    return out


def lopo_crowd(y: np.ndarray, pi: np.ndarray, cell: np.ndarray, k: float = CROWD_K) -> np.ndarray:
    """(c2)：每個（檔，期）格子其他人的比例，向全體比例收縮。"""
    out = np.empty(len(y))
    cells = np.unique(cell)
    for i in np.unique(pi):
        te = pi == i
        base = y[~te].mean()
        for c in cells:
            m_tr = (~te) & (cell == c)
            m_te = te & (cell == c)
            if m_te.any():
                out[m_te] = (y[m_tr].sum() + k * base) / (m_tr.sum() + k)
    return out


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def lopo_calibrate(p: np.ndarray, y: np.ndarray, pi: np.ndarray, lam: float = LAMBDA_CAL) -> np.ndarray:
    """LLM 機率的 logit 做線性校正（斜率 + 截距），留一人。"""
    z = logit(p)[:, None]
    out = np.empty(len(y))
    for i in np.unique(pi):
        te = pi == i
        mu, sd = z[~te].mean(), z[~te].std() or 1.0
        w = fit_logit((z[~te] - mu) / sd, y[~te], lam)
        out[te] = predict_logit(w, (z[te] - mu) / sd)
    return out


@dataclass
class Events:
    kind: str
    frame: pd.DataFrame  # pos 的子集（保留 pos 的 index）
    y: np.ndarray
    pi: np.ndarray
    cell: np.ndarray


def make_events(pos: pd.DataFrame) -> dict[str, Events]:
    out = {}
    for kind, elig, target in (("sell", "sell_elig", "sold"), ("buy", "buy_elig", "bought")):
        fr = pos[pos[elig]]
        out[kind] = Events(kind, fr, fr[target].to_numpy(float), fr.pi.to_numpy(), (fr.s * 100 + fr.t).to_numpy())
    return out


def ml_predictions(pos: pd.DataFrame, panel: Panel, events: dict[str, Events], lam: float = LAMBDA) -> dict[str, dict[str, np.ndarray]]:
    """模型 → 事件類型 → 預測（和 events[kind].frame 的列對齊）。"""
    st = state_features(pos)
    sth = state_features(pos, hist=True)
    qi = questionnaire_features(pos, panel, interact=True)
    q0 = questionnaire_features(pos, panel, interact=False)
    preds: dict[str, dict[str, np.ndarray]] = {k: {} for k in ("c", "c2", "a", "b", "b0", "d")}
    for kind, ev in events.items():
        idx = ev.frame.index
        preds["c"][kind] = lopo_rate(ev.y, ev.pi)
        preds["c2"][kind] = lopo_crowd(ev.y, ev.pi, ev.cell)
        Xa = st.loc[idx].to_numpy()
        preds["a"][kind] = lopo_logit(Xa, ev.y, ev.pi, lam)
        preds["b"][kind] = lopo_logit(np.hstack([Xa, qi.loc[idx].to_numpy()]), ev.y, ev.pi, lam)
        preds["b0"][kind] = lopo_logit(np.hstack([Xa, q0.loc[idx].to_numpy()]), ev.y, ev.pi, lam)
        preds["d"][kind] = lopo_logit(sth.loc[idx].to_numpy(), ev.y, ev.pi, lam)
    return preds


# ----------------------------------------------------------------------------------------------
# 評分：log loss、Brier、AUC；以受試者為單位的配對 bootstrap
# ----------------------------------------------------------------------------------------------


def clip_probs(p: np.ndarray, eps: float = EPS) -> np.ndarray:
    return np.clip(p, eps, 1 - eps)


def log_loss_terms(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = clip_probs(p)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def brier_terms(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    return (clip_probs(p) - y) ** 2


def auc_weighted(y: np.ndarray, s: np.ndarray, w: np.ndarray) -> float:
    """加權 Mann-Whitney AUC（同分給 0.5）。w 是每個事件的權重（bootstrap 的重抽次數）。"""
    uniq, inv = np.unique(s, return_inverse=True)
    g = len(uniq)
    pos_w = np.bincount(inv, weights=w * y, minlength=g)
    neg_w = np.bincount(inv, weights=w * (1 - y), minlength=g)
    below = np.cumsum(neg_w) - neg_w
    denom = pos_w.sum() * neg_w.sum()
    return float((pos_w * (below + 0.5 * neg_w)).sum() / denom) if denom > 0 else math.nan


class Boot:
    """同一組重抽次數（reps × 人數）用在所有統計 → 配對比較。只重抽 subset 裡的人。"""

    def __init__(self, n_people: int, subset: np.ndarray, reps: int = REPS, seed: int = SEED):
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, len(subset), (reps, len(subset)))
        self.counts = np.zeros((reps, n_people))
        for r in range(reps):
            np.add.at(self.counts[r], subset[draws[r]], 1)
        self.subset = subset
        self.reps = reps

    def per_event(self, pi: np.ndarray) -> np.ndarray:
        return self.counts[:, pi]  # (reps, events)


@dataclass
class Scored:
    """一個模型的逐人、逐事件類型的加總，供 bootstrap 使用。"""

    ll: dict[str, np.ndarray]  # kind → (n_people,)
    brier: dict[str, np.ndarray]
    cnt: dict[str, np.ndarray]


def score_model(preds: dict[str, np.ndarray], events: dict[str, Events], n_people: int) -> Scored:
    ll, br, cnt = {}, {}, {}
    for kind, ev in events.items():
        p = preds[kind]
        ll[kind] = np.bincount(ev.pi, weights=log_loss_terms(ev.y, p), minlength=n_people)
        br[kind] = np.bincount(ev.pi, weights=brier_terms(ev.y, p), minlength=n_people)
        cnt[kind] = np.bincount(ev.pi, minlength=n_people).astype(float)
    return Scored(ll, br, cnt)


def rep_metric(sc: Scored, boot: Boot, which: str, kind: str | None = None) -> np.ndarray:
    """reps 長度的指標：which = 'll' / 'brier'；kind = None → 兩類事件的平均（macro）。"""
    kinds = [kind] if kind else list(sc.cnt)
    vals = []
    for k in kinds:
        num = boot.counts @ getattr(sc, which)[k]
        den = boot.counts @ sc.cnt[k]
        vals.append(num / den)
    return np.mean(vals, axis=0)


def point_metric(sc: Scored, subset: np.ndarray, which: str, kind: str | None = None) -> float:
    kinds = [kind] if kind else list(sc.cnt)
    return float(np.mean([getattr(sc, which)[k][subset].sum() / sc.cnt[k][subset].sum() for k in kinds]))


def auc_ci(y: np.ndarray, p: np.ndarray, pi: np.ndarray, boot: Boot) -> dict[str, float]:
    m = np.isin(pi, boot.subset)
    y, p, pi = y[m], p[m], pi[m]
    point = auc_weighted(y, p, np.ones(len(y)))
    w = boot.counts[:, pi]
    draws = np.array([auc_weighted(y, p, w[r]) for r in range(boot.reps)])
    return ci(draws, point)


def evaluate(
    preds: dict[str, dict[str, np.ndarray]], events: dict[str, Events], n_people: int, subset: np.ndarray, boot: Boot,
) -> dict[str, Any]:
    """每個模型：各事件類型與 macro 的 log loss、Brier（點估計 + 區間）、各事件類型的 AUC。"""
    out: dict[str, Any] = {}
    for name, pr in preds.items():
        sc = score_model(pr, events, n_people)
        entry: dict[str, Any] = {}
        for kind in (*events, None):
            key = kind or "macro"
            entry[key] = {
                "log_loss": ci(rep_metric(sc, boot, "ll", kind), point_metric(sc, subset, "ll", kind)),
                "brier": ci(rep_metric(sc, boot, "brier", kind), point_metric(sc, subset, "brier", kind)),
            }
            if kind:
                # (c) 是常數，AUC 定義為 0.5（留一人的平均值會和本人比例反向，不能直接算）
                score = np.zeros(len(pr[kind])) if name == "c" else pr[kind]
                entry[key]["auc"] = auc_ci(events[kind].y, score, events[kind].pi, boot)
        out[name] = entry
    return out


def paired_differences(
    preds: dict[str, dict[str, np.ndarray]], events: dict[str, Events], n_people: int, subset: np.ndarray, boot: Boot,
    pairs: list[tuple[str, str]],
) -> dict[str, Any]:
    """(x, y) → log loss(y) - log loss(x)：正值 = x 較好。macro 與各事件類型；另附 AUC 差。"""
    scored = {name: score_model(pr, events, n_people) for name, pr in preds.items()}
    out = {}
    for x, y in pairs:
        if x not in preds or y not in preds:
            continue
        entry = {}
        for kind in (*events, None):
            d = rep_metric(scored[y], boot, "ll", kind) - rep_metric(scored[x], boot, "ll", kind)
            point = point_metric(scored[y], subset, "ll", kind) - point_metric(scored[x], subset, "ll", kind)
            entry[kind or "macro"] = {"log_loss_gain": ci(d, point)}
        for kind, ev in events.items():
            m = np.isin(ev.pi, subset)
            w = boot.counts[:, ev.pi[m]]
            ax = np.array([auc_weighted(ev.y[m], preds[x][kind][m], w[r]) for r in range(boot.reps)])
            ay = np.array([auc_weighted(ev.y[m], preds[y][kind][m], w[r]) for r in range(boot.reps)])
            point = auc_weighted(ev.y[m], preds[x][kind][m], np.ones(m.sum())) - auc_weighted(ev.y[m], preds[y][kind][m], np.ones(m.sum()))
            entry[kind]["auc_gain"] = ci(ax - ay, point)
        out[f"{x} vs {y}"] = entry
    return out


def lambda_sensitivity(pos: pd.DataFrame, panel: Panel, events: dict[str, Events], subset: np.ndarray, boot: Boot) -> dict[str, Any]:
    """不同 L2 強度下，(b) 相對 (a) 的 macro log loss 差（只是看結論穩不穩，不用來挑 λ）。"""
    st = state_features(pos)
    qi = questionnaire_features(pos, panel, interact=True)
    out = {}
    for lam in (1.0, 10.0, 100.0, 1000.0):
        preds: dict[str, dict[str, np.ndarray]] = {"a": {}, "b": {}}
        for kind, ev in events.items():
            Xa = st.loc[ev.frame.index].to_numpy()
            preds["a"][kind] = lopo_logit(Xa, ev.y, ev.pi, lam)
            preds["b"][kind] = lopo_logit(np.hstack([Xa, qi.loc[ev.frame.index].to_numpy()]), ev.y, ev.pi, lam)
        d = paired_differences(preds, events, panel.n, subset, boot, [("b", "a")])["b vs a"]
        out[str(lam)] = {k: {"log_loss_gain": v["log_loss_gain"]} for k, v in d.items()}
    return out


# ----------------------------------------------------------------------------------------------
# 模型隱含的處分效果
# ----------------------------------------------------------------------------------------------


def implied_de(sell_events: Events, p_sell: np.ndarray, n_people: int) -> pd.DataFrame:
    """把 p_sell 當作『期望的實現比例』，在受試者真實的持股狀態上算 PGR、PLR、DE（和真人同一批列）。"""
    fr = sell_events.frame
    held = fr.copy()
    held["p"] = p_sell
    gain = held.price > held.cost_avg
    loss = held.price < held.cost_avg
    held["eg"], held["ng"] = np.where(gain, held.p, 0.0), gain.astype(float)
    held["el"], held["nl"] = np.where(loss, held.p, 0.0), loss.astype(float)
    g = held.groupby("pi")[["eg", "ng", "el", "nl"]].sum().reindex(range(n_people)).fillna(0)
    out = pd.DataFrame({"PGR": (g.eg / g.ng).where(g.ng > 0), "PLR": (g.el / g.nl).where(g.nl > 0)})
    out["DE"] = out.PGR - out.PLR
    out[["eg", "ng", "el", "nl"]] = g
    return out


def human_de_same_rows(sell_events: Events, n_people: int) -> pd.DataFrame:
    """和 implied_de 同一批列、同一套分類的真人 DE（等同 variant primary）。"""
    return implied_de(sell_events, sell_events.y, n_people)


def de_agreement(sell_events: Events, p_sell: np.ndarray, n_people: int, subset: np.ndarray, boot: Boot) -> dict[str, Any]:
    human = human_de_same_rows(sell_events, n_people)
    model = implied_de(sell_events, p_sell, n_people)
    hs, ms = human.DE.to_numpy()[subset], model.DE.to_numpy()[subset]

    def pooled(d: pd.DataFrame, w: np.ndarray) -> float:
        s = (d[["eg", "ng", "el", "nl"]].to_numpy() * w[:, None]).sum(axis=0)
        return float(s[0] / s[1] - s[2] / s[3]) if s[1] > 0 and s[3] > 0 else math.nan

    ones = np.zeros(n_people)
    ones[subset] = 1
    h_pool, m_pool = pooled(human, ones), pooled(model, ones)
    rho_draws, diff_draws = [], []
    for r in range(boot.reps):
        w = boot.counts[r]
        sel = w > 0
        # 相關用重抽的人（含重複）；合併 DE 用權重
        rep_idx = np.repeat(np.flatnonzero(sel), w[sel].astype(int))
        rho_draws.append(spearman(human.DE.to_numpy()[rep_idx], model.DE.to_numpy()[rep_idx]))
        diff_draws.append(pooled(model, w) - pooled(human, w))
    return {
        "human_pooled_DE": round(h_pool, 4), "model_pooled_DE": round(m_pool, 4),
        "pooled_DE_difference_model_minus_human": ci(np.array(diff_draws), m_pool - h_pool),
        "spearman_with_human_DE": ci(np.array(rho_draws), spearman(hs, ms)),
        "n_both_defined": int((~(np.isnan(hs) | np.isnan(ms))).sum()),
        "mean_model_DE": round(float(np.nanmean(ms)), 4), "mean_human_DE": round(float(np.nanmean(hs)), 4),
    }


# ----------------------------------------------------------------------------------------------
# LLM 代理人：prompt、解析、快取、花費
# ----------------------------------------------------------------------------------------------

RANKING_TEXT = {
    1: (
        "After periods 5, 10 and 14 the participant is shown a ranking against two other randomly chosen participants "
        "in the room. The participants are ordered by their percentage of successful (winning) trades: the number of "
        "trades closed at a price higher than the price paid, divided by the number of trades started (the number of "
        "times new shares of a stock were bought). Shares still in the portfolio do not count as successful trades. "
        "The portfolio value is shown too. The ranking has no effect on pay."
    ),
    0: (
        "After periods 5, 10 and 14 the participant is shown a ranking against two other randomly chosen participants "
        "in the room. The participants are ordered by their total assets (cash plus the value of all shares). "
        "The ranking has no effect on pay."
    ),
}


def mid_percentile(values: np.ndarray, i: int) -> int:
    """其他人中，值嚴格低於本人的比例 + 0.5 × 同值的比例（取整數百分比）。"""
    others = np.delete(values, i)
    v = values[i]
    return int(round(100 * ((others < v).sum() + 0.5 * (others == v).sum()) / len(others)))


def persona_text(cond: str, panel: Panel, i: int) -> str | None:
    if cond == "C0":
        return None
    q = panel.q.iloc[i]
    majors = [m for m, k in (("finance", "finance"), ("business", "business"), ("economics", "economics")) if q[k] > 0]
    lines = [
        f"- Age: {int(q['age'])}.",
        f"- Gender: {'male' if q['male'] > 0 else 'female'}.",
        f"- Studies or has studied: {', '.join(majors) if majors else 'none of finance, business or economics'}.",
        f"- Self-rated experience with trading stocks: {int(q['experience'])} on a scale from 1 (no experience) to 10 (high experience).",
    ]
    if cond == "C2":
        hl, eg, coin = (panel.q[c].to_numpy(float) for c in ("hl_safe", "eg_lottery", "coin_accept"))
        lines += [
            f"- Risk choice task with real money: ten paired choices between a safer lottery and a riskier one. "
            f"The participant chose the safer lottery {int(q['hl_safe'])} times out of 10. "
            f"This is more cautious than {mid_percentile(hl, i)}% of the other participants in this study.",
            f"- Lottery task with real money: choose one of nine lotteries, from 1 (a sure 2.00 Euro) to 9 (the riskiest, "
            f"with the highest spread between the two outcomes). The participant chose lottery {int(q['eg_lottery'])}. "
            f"This is a riskier choice than {mid_percentile(eg, i)}% of the other participants.",
            f"- Coin-flip bets with real money: ten bets, each with a 60-cent win on tails and a loss on heads that grows from 12 cents "
            f"to a much larger amount. The participant accepted {int(q['coin_accept'])} of the 10 bets. "
            f"This is more willing to accept possible losses than {mid_percentile(coin, i)}% of the other participants.",
        ]
    return "\n".join(lines)


def ranking_text(treat: int, t: int) -> str:
    seen = [p for p in (5, 10, 14) if p < t]
    names = " and ".join(map(str, seen)) if len(seen) < 3 else "5, 10 and 14"
    if len(seen) == 1:
        note = f" The ranking after period {names} has already been shown (its content is not included here)."
    elif seen:
        note = f" The rankings after periods {names} have already been shown (their content is not included here)."
    else:
        note = ""
    return RANKING_TEXT[treat] + note


def _fmt_trade(letter_qty: list[tuple[str, int]]) -> str:
    return ", ".join(f"{s} {q}" for s, q in letter_qty)


def prompt_variables(panel: Panel, i: int, t: int, cond: str) -> dict[str, Any]:
    """第 i 位受試者在第 t 期（1..14）開始時看得到的一切（老師強迫：本人真實的過去）。"""
    p = panel.prices
    r = N_PRACTICE + t - 1
    labels = [str(k) for k in (-2, -1, 0)] + [str(k) for k in range(1, t + 1)]
    price_rows = [{"label": lab, "cells": [str(int(x)) for x in p[k]]} for k, lab in enumerate(labels)]
    trade_lines = []
    for k in range(1, t):
        rr = N_PRACTICE + k - 1
        bought = [(STOCKS[s], int(panel.buy[i, rr, s])) for s in range(6) if panel.buy[i, rr, s] > 0]
        sold = [(STOCKS[s], int(panel.sell[i, rr, s])) for s in range(6) if panel.sell[i, rr, s] > 0]
        parts = ([f"bought {_fmt_trade(bought)}"] if bought else []) + ([f"sold {_fmt_trade(sold)}"] if sold else [])
        trade_lines.append(f"Period {k}: " + ("; ".join(parts) if parts else "no trades") + ".")
    pre = panel.pre[i, r]
    cash = float(START_CASH)
    for rr in range(N_PRACTICE, r):
        cash += float((panel.sell[i, rr] * p[rr]).sum() - (panel.buy[i, rr] * p[rr]).sum())
    value = cash + float((pre * p[r]).sum())
    return {
        "persona": persona_text(cond, panel, i), "ranking": ranking_text(int(panel.treat[i]), t), "period": t,
        "price_rows": price_rows, "trade_lines": trade_lines,
        "holdings": [(STOCKS[s], int(pre[s])) for s in range(6)], "cash": f"{int(round(cash)):,}", "value": f"{int(round(value)):,}",
    }


def build_prompt(panel: Panel, i: int, t: int, cond: str):
    from llm import load_prompt

    return load_prompt(PROMPT_ID).render(**prompt_variables(panel, i, t, cond))


def parse_predictions(text: str) -> dict[str, tuple[float, float]]:
    """模型輸出（JSON 字串）→ {股票: (p_sell, p_buy)}。格式錯誤、不認得的股票、不是 0 到 1 的數字都丟掉；重複的股票取第一個。"""
    try:
        rows = json.loads(text)["predictions"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return {}
    out: dict[str, tuple[float, float]] = {}
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict) or row.get("stock") not in tuple(STOCKS) or row["stock"] in out:
            continue
        vals = []
        for k in ("p_sell", "p_buy"):
            v = row.get(k)
            ok = isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and 0.0 <= v <= 1.0
            vals.append(float(v) if ok else math.nan)
        out[row["stock"]] = (vals[0], vals[1])
    return out


def approx_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def estimate_cost(system_tokens: int, user_tokens: list[int], output_tokens: int) -> dict[str, float]:
    """同 twin_individual：system 夠長才快取（第一次寫入，其餘讀取）；user 與輸出全價。"""
    n = len(user_tokens)
    if n == 0:
        return {"input": 0.0, "output": 0.0, "total": 0.0}
    if system_tokens >= MIN_CACHE_TOKENS:
        system_cost = system_tokens * (PRICE_IN * CACHE_WRITE_RATIO + (n - 1) * PRICE_IN * CACHE_READ_RATIO) / 1e6
    else:
        system_cost = n * system_tokens * PRICE_IN / 1e6
    input_cost = system_cost + sum(user_tokens) * PRICE_IN / 1e6
    output_cost = n * output_tokens * PRICE_OUT / 1e6
    return {"input": input_cost, "output": output_cost, "total": input_cost + output_cost}


def usage_cost(usage: dict[str, int]) -> float:
    return (
        usage["input"] * PRICE_IN + usage["cache_read"] * PRICE_IN * CACHE_READ_RATIO
        + usage["cache_write"] * PRICE_IN * CACHE_WRITE_RATIO + usage["output"] * PRICE_OUT
    ) / 1e6


def select_subjects(panel: Panel, limit: int | None, seed: int = SEED) -> np.ndarray:
    """--limit：每個處理組各自用固定種子排序後交錯取，小樣本也同時含兩組。回傳受試者索引（遞增）。"""
    if limit is None or limit >= panel.n:
        return np.arange(panel.n)
    rng = np.random.default_rng(seed)
    groups = [list(rng.permutation(np.flatnonzero(panel.treat == g))) for g in (1, 0)]
    order = []
    while any(groups) and len(order) < limit:
        for g in groups:
            if g and len(order) < limit:
                order.append(int(g.pop(0)))
    return np.array(sorted(order))


def dry_run_plan(panel: Panel, subjects: np.ndarray, conditions: list[str]) -> dict[str, Any]:
    """每個條件：呼叫數、system / user tokens、花費與範圍。不呼叫 API。"""
    plan: dict[str, Any] = {}
    system_tokens = 0
    for cond in conditions:
        user_tokens = []
        for i in subjects:
            for t in range(1, N_PERIODS + 1):
                rp = build_prompt(panel, int(i), t, cond)
                system_tokens = sum(approx_tokens(s) for s in rp.system)
                user_tokens.append(approx_tokens(rp.user))
        mid = estimate_cost(system_tokens, user_tokens, EST_OUTPUT_TOKENS)["total"]
        low = estimate_cost(system_tokens, user_tokens, EST_OUTPUT_TOKENS // 2)["total"]
        high = estimate_cost(system_tokens, user_tokens, EST_OUTPUT_TOKENS * 2)["total"]
        plan[cond] = {
            "calls": len(user_tokens), "system_tokens": system_tokens, "user_tokens_mean": round(float(np.mean(user_tokens))),
            "user_tokens_max": int(max(user_tokens)), "cost_usd": round(mid, 3), "cost_low": round(low, 3), "cost_high": round(high, 3),
            "cost_if_twin_per_call": round(len(user_tokens) * TWIN_COST_PER_CALL, 3),
        }
    plan["total"] = {
        "calls": sum(v["calls"] for v in plan.values()),
        **{k: round(sum(v[k] for v in plan.values()), 3) for k in ("cost_usd", "cost_low", "cost_high", "cost_if_twin_per_call")},
    }
    return plan


def response_path(model: str, effort: str, cond: str) -> Path:
    safe = model.replace(":", "-").replace("/", "-")
    return OUTPUTS / f"{safe}_e-{effort}" / f"{cond}.jsonl"


def load_records(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[(r["code"], r["t"])] = r  # 同一鍵多筆時取最後一筆
    return out


def run_condition(cond: str, panel: Panel, subjects: np.ndarray, args: argparse.Namespace, live: bool) -> dict[tuple[str, int], dict[str, Any]]:
    """回傳（受試者代碼, 期）→ 記錄（只含 prompt 沒變的）；live 時缺的呼叫 API，每批寫檔，可續跑。"""
    path = response_path(args.model, args.effort, cond)
    prompts = {(panel.codes[i], t): build_prompt(panel, int(i), t, cond) for i in subjects for t in range(1, N_PERIODS + 1)}
    records = {k: r for k, r in load_records(path).items() if k in prompts and r["h"] == prompts[k].prompt_hash}
    missing = [k for k in prompts if k not in records]
    print(f"條件 {cond}：已有 {len(records)} 筆，缺 {len(missing)} 筆", flush=True)
    if not (missing and live):
        return records
    from llm import PartialFailure, complete_many, get_settings

    settings = replace(get_settings(), anthropic_effort=args.effort)
    path.parent.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(missing), args.chunk):
        batch = missing[start:start + args.chunk]
        keyed = {f"{c}_{t}": (prompts[(c, t)].system, prompts[(c, t)].user) for c, t in batch}
        # 走 Batch 時記下 batch id；檔名用這一批 custom_id 的雜湊，中斷後重跑同一批會續取、不重複計費
        digest = hashlib.sha256("|".join(sorted(keyed)).encode("utf-8")).hexdigest()[:12]
        try:
            results, failures = complete_many(keyed, provider=None, model=args.model, settings=settings,
                                              output_schema=OUTPUT_SCHEMA, max_tokens=args.max_tokens,
                                              batch_state=path.parent / f"batch_{cond}_{digest}.json"), {}
        except PartialFailure as exc:
            results, failures = exc.results, exc.failures
        with path.open("a", encoding="utf-8", newline="\n") as f:
            for key, r in results.items():
                code, t = key.rsplit("_", 1)
                rec = {
                    "code": code, "t": int(t), "h": prompts[(code, int(t))].prompt_hash, "text": r.text, "stop_reason": r.stop_reason,
                    "usage": {"input": r.input_tokens, "output": r.output_tokens, "cache_read": r.cache_read_tokens, "cache_write": r.cache_write_tokens},
                }
                records[(code, int(t))] = rec
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"  {min(start + args.chunk, len(missing))}/{len(missing)}，失敗 {len(failures)}", flush=True)
        for key, why in failures.items():
            print(f"  失敗 {key}：{why}")
    return records


def llm_event_predictions(
    records: dict[tuple[str, int], dict[str, Any]], panel: Panel, events: dict[str, Events], base: dict[str, np.ndarray],
    subjects: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """把模型輸出對到事件列；缺漏或格式錯誤的事件以基準率 base（模型 c）計分，並計數（只計被選的受試者）。"""
    parsed = {k: parse_predictions(r["text"]) for k, r in records.items()}
    chosen = set(int(i) for i in subjects)
    preds, missing, total = {}, 0, 0
    for kind, ev in events.items():
        fr = ev.frame
        p = base[kind].copy()
        for n, (pi, t, s) in enumerate(zip(fr.pi.to_numpy(), fr.t.to_numpy(), fr.s.to_numpy())):
            if int(pi) not in chosen:
                continue
            total += 1
            got = parsed.get((panel.codes[pi], int(t)), {}).get(STOCKS[s])
            v = None if got is None else got[0 if kind == "sell" else 1]
            if v is None or math.isnan(v):
                missing += 1
            else:
                p[n] = v
        preds[kind] = p
    return preds, {"events": total, "replaced_by_base_rate": missing, "invalid_rate": round(missing / max(total, 1), 4)}


# ----------------------------------------------------------------------------------------------
# 報告
# ----------------------------------------------------------------------------------------------

MODEL_LABELS = {
    "c": "(c) 母體基準率", "c2": "(c2) 同儕平均（檔×期）", "a": "(a) 只用狀態", "b": "(b) 狀態 + 問卷（含交互）",
    "b0": "(b0) 狀態 + 問卷（主效果）", "d": "(d) 狀態 + 自己過去",
}
ML_PAIRS = [("b", "a"), ("b0", "a"), ("a", "c"), ("d", "a"), ("c2", "c")]


def fmt_ci(x: dict[str, float | None], digits: int = 3) -> str:
    if x["value"] is None:
        return "—（人數太少）"
    if x["lo"] is None:
        return f"{x['value']:.{digits}f}（人數太少，沒有區間）"
    return f"{x['value']:.{digits}f} [{x['lo']:.{digits}f}, {x['hi']:.{digits}f}]"


def metrics_table(res: dict[str, Any]) -> str:
    lines = [f"{'模型':<28}{'賣出 LL':>8}{'賣出 Brier':>11}{'賣出 AUC':>10}{'買進 LL':>9}{'買進 Brier':>11}{'買進 AUC':>10}{'macro LL':>9}"]
    for name, m in res.items():
        label = MODEL_LABELS.get(name, name)
        lines.append(
            f"{label:<28}{m['sell']['log_loss']['value']:>8.3f}{m['sell']['brier']['value']:>11.4f}{m['sell']['auc']['value']:>10.3f}"
            f"{m['buy']['log_loss']['value']:>9.3f}{m['buy']['brier']['value']:>11.4f}{m['buy']['auc']['value']:>10.3f}{m['macro']['log_loss']['value']:>9.3f}"
        )
    return "\n".join(lines)


def pair_table(pairs: dict[str, Any]) -> str:
    lines = [f"{'比較（x vs y；正值 = x 較好）':<30}{'macro LL 差':>26}{'賣出 LL 差':>26}{'買進 LL 差':>26}"]
    for name, e in pairs.items():
        lines.append(f"{name:<30}{fmt_ci(e['macro']['log_loss_gain'], 4):>26}{fmt_ci(e['sell']['log_loss_gain'], 4):>26}{fmt_ci(e['buy']['log_loss_gain'], 4):>26}")
    return "\n".join(lines)


def run_offline(panel: Panel, args: argparse.Namespace) -> dict[str, Any]:
    pos = build_positions(panel)
    diag = event_diagnostics(pos)
    print(f"受試者 {panel.n} 人（spt1 {int(panel.treat.sum())}、spt2 {int((1 - panel.treat).sum())}）；每人 {N_PERIODS} 期 × 6 檔")
    print("事件：", diag)

    de = de_summary(pos, panel, args.reps)
    print("\n== 真人處分效果（以受試者為單位的 bootstrap）==")
    print(f"{'算法':<12}{'平均 PGR':>9}{'平均 PLR':>9}{'平均 DE':>9}{'95% 區間':>20}{'對照 DE':>9}{'處理 DE':>9}{'處理-對照':>22}{'合併 DE':>9}")
    for name, e in de.items():
        a = e["all"]
        print(f"{name:<12}{a['mean_PGR']:>9.3f}{a['mean_PLR']:>9.3f}{a['mean_DE']:>9.3f}{'[%.3f, %.3f]' % (e['mean_DE_ci']['lo'], e['mean_DE_ci']['hi']):>20}"
              f"{e['control_spt2']['mean_DE']:>9.3f}{e['treatment_spt1']['mean_DE']:>9.3f}{fmt_ci(e['treatment_minus_control_DE']):>22}{e['pooled']['DE']:>9.3f}")
    print("工作論文 Table 2（參考）：PGR 0.150、PLR 0.107、DE 0.043；對照 -0.006（N=39）、處理 0.088（N=42）")

    per = de_per_participant(pos, panel.n, "primary")
    corr = questionnaire_de_correlations(per.DE.to_numpy(), panel, args.reps)
    print("\n== 問卷與個人 DE 的 Spearman（主要算法）==")
    for name, c in corr.items():
        print(f"{name:<16}{fmt_ci(c):>26}  n={c['n']}")
    corr_a = {}
    for name in ("period_avg",):
        corr_a[name] = questionnaire_de_correlations(de_per_participant(pos, panel.n, name).DE.to_numpy(), panel, args.reps)

    events = make_events(pos)
    subset = np.arange(panel.n)
    boot = Boot(panel.n, subset, args.reps)
    preds = ml_predictions(pos, panel, events)
    ml = evaluate(preds, events, panel.n, subset, boot)
    pairs = paired_differences(preds, events, panel.n, subset, boot, ML_PAIRS)
    print("\n== ML 基準（留一人；機率截在 [%.2f, %.2f]）==" % (EPS, 1 - EPS))
    print(metrics_table(ml))
    print("\n" + pair_table(pairs))
    sens = lambda_sensitivity(pos, panel, events, subset, boot)
    print("\n== 敏感度（不是選擇，主要結果固定 λ = %g）：(a) − (b) 的 macro log loss 差，正值 = 問卷有幫助 ==" % LAMBDA)
    for lam, e in sens.items():
        print(f"λ = {lam:<8}{fmt_ci(e['macro']['log_loss_gain'], 4):>28}")
    ml_de = {name: de_agreement(events["sell"], preds[name]["sell"], panel.n, subset, boot) for name in ("a", "b", "d", "c")}
    print("\n== 模型隱含的 DE（真實持股狀態上）==")
    for name, e in ml_de.items():
        print(f"{MODEL_LABELS[name]:<28}合併 DE {e['model_pooled_DE']:.3f}（真人 {e['human_pooled_DE']:.3f}）；Spearman {fmt_ci(e['spearman_with_human_DE'])}")
    result = {
        "experiment": "lp_disposition_offline",
        "dataset": "Liêu & Pelster 2020 (Mendeley jfg8s32xdm), data_de_scopic.csv",
        "design": {
            "n_subjects": panel.n, "events": diag, "eps": EPS, "lambda": LAMBDA, "crowd_k": CROWD_K,
            "bootstrap": {"reps": args.reps, "seed": SEED, "unit": "participant"},
            "de_variants": DE_VARIANTS,
        },
        "human_de": de,
        "questionnaire_de_spearman": corr,
        "questionnaire_de_spearman_period_avg": corr_a["period_avg"],
        "questionnaire_summary": {name: {"mean": round(float(panel.q[name].mean()), 3), "sd": round(float(panel.q[name].std()), 3)} for name in Q_NAMES},
        "ml": ml,
        "ml_pairs": pairs,
        "ml_lambda_sensitivity_b_vs_a": sens,
        "ml_implied_de": ml_de,
    }
    return result | {"_preds": preds, "_events": events, "_pos": pos}


def write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = {k: v for k, v in obj.items() if not k.startswith("_")}
    path.write_text(json.dumps(clean, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")


def run_llm(panel: Panel, args: argparse.Namespace, off: dict[str, Any], live: bool) -> dict[str, Any]:
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    subjects = select_subjects(panel, args.limit)
    events, preds_ml, pos = off["_events"], off["_preds"], off["_pos"]
    boot = Boot(panel.n, subjects, args.reps)
    all_preds: dict[str, dict[str, np.ndarray]] = {k: preds_ml[k] for k in ("c", "a", "b", "d")}
    usage_total = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
    quality = {}
    for cond in conditions:
        records = run_condition(cond, panel, subjects, args, live)
        for r in records.values():
            for k in usage_total:
                usage_total[k] += r["usage"][k]
        # 只有被選的受試者有 LLM 輸出；其他人的事件不評分，但需要有值 → 用基準率先填
        p, qual = llm_event_predictions(records, panel, events, preds_ml["c"], subjects)
        all_preds[cond] = p
        cal = {}
        for kind, ev in events.items():  # 校正只用被選受試者的事件
            m = np.isin(ev.pi, subjects)
            q = preds_ml["c"][kind].copy()
            q[m] = lopo_calibrate(p[kind][m], ev.y[m], ev.pi[m])
            cal[kind] = q
        all_preds[f"{cond}_cal"] = cal
        quality[cond] = qual | {"records": len(records), "stop_reasons": {k: sum(1 for r in records.values() if r["stop_reason"] == k) for k in {r["stop_reason"] for r in records.values()}}}
    res = evaluate(all_preds, events, panel.n, subjects, boot)
    pairs_def = [("C0_cal", "c"), ("C1_cal", "C0_cal"), ("C2_cal", "C1_cal"), ("C2_cal", "a"), ("C2_cal", "d"), ("C1_cal", "d"), ("C0_cal", "d")]
    pairs = paired_differences(all_preds, events, panel.n, subjects, boot, ML_PAIRS + pairs_def)
    de_llm = {name: de_agreement(events["sell"], all_preds[name]["sell"], panel.n, subjects, boot) for name in all_preds if name in conditions or name in ("a", "d", "c")}
    print(f"\n== LLM 與 ML（受試者 {len(subjects)} 人；事件相同）==")
    print(metrics_table(res))
    print("\n" + pair_table(pairs))
    print("\n隱含 DE：")
    for name, e in de_llm.items():
        print(f"{MODEL_LABELS.get(name, name):<28}合併 DE {e['model_pooled_DE']:.3f}（真人 {e['human_pooled_DE']:.3f}）；Spearman {fmt_ci(e['spearman_with_human_DE'])}（n={e['n_both_defined']}）")
    print("品質：", quality)
    print(f"實際用量：{usage_total}，約 {usage_cost(usage_total):.3f} 美元")
    return {
        "experiment": "lp_disposition", "model": args.model, "effort": args.effort, "conditions": {c: CONDITIONS[c] for c in conditions},
        "subjects": [panel.codes[i] for i in subjects], "prompt_versions": build_prompt(panel, int(subjects[0]), 1, conditions[0]).versions,
        "usage": usage_total, "cost_usd": round(usage_cost(usage_total), 3), "quality": quality,
        "metrics": res, "pairs": pairs, "implied_de": de_llm,
        "note": "未校正（C0）與校正後（C0_cal，留一人 logit 線性校正）都列出；主要比較用校正後。",
    }


def print_dry_run(panel: Panel, args: argparse.Namespace) -> None:
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    subjects = select_subjects(panel, args.limit)
    print(f"== dry-run：不呼叫 API（模型 {args.model}，推理檔位 {args.effort}）==")
    scopes = [("本次範圍", subjects)] + ([("全部受試者", np.arange(panel.n))] if len(subjects) < panel.n else [])
    for label, subj in scopes:
        plan = dry_run_plan(panel, subj, conditions)
        print(f"\n[{label}] 受試者 {len(subj)} 人（{', '.join(panel.codes[i] for i in subj[:6])}{'…' if len(subj) > 6 else ''}）× {N_PERIODS} 期 × {len(conditions)} 個條件")
        for cond in conditions:
            v = plan[cond]
            print(f"  {cond}（{CONDITIONS[cond]}）：{v['calls']:,} 次呼叫；system {v['system_tokens']} tokens（"
                  f"{'會' if v['system_tokens'] >= MIN_CACHE_TOKENS else '不會'}快取），user 平均 {v['user_tokens_mean']:,}（最長 {v['user_tokens_max']:,}）；"
                  f"{v['cost_usd']:.2f} 美元（輸出減半 {v['cost_low']:.2f}、加倍 {v['cost_high']:.2f}）")
        t = plan["total"]
        print(f"  合計：{t['calls']:,} 次呼叫，約 {t['cost_usd']:.2f} 美元（範圍 {t['cost_low']:.2f} 到 {t['cost_high']:.2f}）；"
              f"若每次呼叫都和 Twin 實測一樣貴（{TWIN_COST_PER_CALL:.5f} 美元 / 次）則 {t['cost_if_twin_per_call']:.2f} 美元")
    print(f"\n估計方式：{CHARS_PER_TOKEN} 字元 / token；輸出每次 {EST_OUTPUT_TOKENS:,} tokens（Twin 實測 1,525，含思考）；Haiku 輸入 {PRICE_IN}、輸出 {PRICE_OUT} 美元 / 百萬 tokens。")
    first = build_prompt(panel, int(subjects[0]), N_PERIODS, conditions[-1])
    if args.show_prompt:
        print("=" * 30, "SYSTEM", "=" * 30, *first.system, "=" * 30, "USER", "=" * 30, first.user, sep="\n")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="真人處分效果、ML 基準、問卷相關（不需要 API；預設）")
    mode.add_argument("--dry-run", action="store_true", help="只算呼叫數與花費")
    mode.add_argument("--run", action="store_true", help="呼叫 API（Haiku）補齊缺的結果，再評分")
    mode.add_argument("--score", action="store_true", help="只評分已快取的 LLM 結果，不呼叫 API")
    parser.add_argument("--limit", type=int, default=None, help="只取 N 位受試者（兩個處理組交錯，固定種子）")
    parser.add_argument("--conditions", default="C0,C1,C2")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--max-tokens", type=int, default=8000)
    parser.add_argument("--chunk", type=int, default=200, help="每批送出的呼叫數；每批寫檔，中斷後可續跑")
    parser.add_argument("--reps", type=int, default=REPS, help="bootstrap 次數")
    parser.add_argument("--show-prompt", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    for c in args.conditions.split(","):
        if c.strip() not in CONDITIONS:
            parser.error(f"未知的條件 {c}")

    panel = load_panel()
    if args.dry_run:
        print_dry_run(panel, args)
        return 0
    off = run_offline(panel, args)
    if args.run or args.score:
        out = ROOT / (args.out or OUT_LLM.relative_to(ROOT))
        result = run_llm(panel, args, off, live=args.run)
        write_json(out, result)
        print(f"已寫入 {out}")
    else:
        out = ROOT / (args.out or OUT_OFFLINE.relative_to(ROOT))
        write_json(out, off)
        print(f"\n已寫入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

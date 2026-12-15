"""真實客戶（FAR-Trans）對照模擬代理人：同一套指標、同一種算法、日曆對齊到 2020 年。設計與事先登錄：docs/sim-vs-real.md。

不呼叫任何 LLM／API。兩個來源（真實交易紀錄、模擬 run）先轉成同一種「正規化表」，再由同一組函式算指標：

| 表 | 欄位 |
|---|---|
| trades | unit（bootstrap 單位）、person、group（風險等級）、date、asset、side（buy／sell）、units、value、is_open（期初載入，不算交易）、equity（M3 只看股票） |
| prices | asset、date、close（每個標的各自的收盤價序列；模擬含 warmup） |

指標（細節見 docs/sim-vs-real.md 第 2 節）：
M1 每週交易率（有交易的人週 ÷ 風險人週）：崩盤窗口 ÷ 崩盤前窗口；M2 崩盤窗口的賣出占比；
M3 崩盤窗口的逢低買進（買進金額中，當日收盤 ≤ 近 20 個交易日最高的 90% 者）；
M4 處分：週末持有、未實現 ≥ +10% 與 ≤ −10% 的部位，之後 4 週內有沒有賣出，比值與差。

用法：
    uv run python scripts/experiments/sim_vs_real.py compare [--runs <run_id> ...]      # 第 1 部分：真實 vs 既有模擬 run
    uv run python scripts/experiments/sim_vs_real.py calibrate --c0 <id> --c1 <id> --c2 <id>   # 第 2 部分：校準實驗評分
    uv run python scripts/experiments/sim_vs_real.py reweight --c0 <id>                        # 第 3 部分：組成重新加權與偏差倍數（docs/sim-vs-real.md 4.8）
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import far_panel as fp  # noqa: E402

RAW_DIR = ROOT / "data" / "raw" / "glasgow_far_trans" / "x" / "FAR-Trans"
CURATED = ROOT / "data" / "curated" / "far_trans"
OUT_DIR = ROOT / "docs" / "sim-vs-real"
INVEST_OUT = ROOT / "outputs" / "invest"

EPOCH = pd.Timestamp("2018-01-01")  # 第 0 週的週一（與 far_panel 相同）
OPEN_DATE = pd.Timestamp("2018-01-02")  # FAR-Trans 的期初持倉載入日
# 窗口：以「週一到週五都在窗口內」的完整週為準（見 window_weeks）。崩盤窗口與第一階段 T5 同樣是 6 週
WINDOWS = {"pre": ("2020-01-02", "2020-02-21"), "crash": ("2020-02-24", "2020-04-03"), "base2019": ("2019-01-07", "2019-12-29")}
GAIN, LOSS = 0.10, -0.10
HORIZON_WEEKS = 4  # 約等於 20 個交易日
DIP_WINDOW, DIP_FRAC = 20, 0.90
MIN_EVENTS = {"m1": 5, "m2": 10, "m3": 5, "m4": 5}  # 事件太少就「不可算」（見文件第 2.6 節）
RISK_NAMES = ("Conservative", "Income", "Balanced", "Aggressive")
# 假設：模擬客群對應到 FAR-Trans 的風險等級（只是為了分群對照，不是資料裡的對應）
SEG_TO_RISK = {"young_growth": "Aggressive", "social_short": "Aggressive", "salary_dca": "Balanced",
               "mid_dividend": "Income", "pre_retire": "Conservative"}

COUNTS = ["n_pre", "k_pre", "n_crash", "k_crash", "n_base", "k_base", "sells_crash", "trades_crash", "buys_crash", "dip_val", "buy_val", "buys_all", "dip_all", "buyval_all",
          "g_n", "g_s", "l_n", "l_s", "go_n", "go_s", "lo_n", "lo_s"]
CI = (2.5, 97.5)


# ---------------------------------------------------------------------------------------------
# 日曆
# ---------------------------------------------------------------------------------------------


def week_idx(dates) -> np.ndarray:
    """日期 → 週編號（週一到週日；第 0 週 = 2018-01-01 起）。"""
    return ((pd.to_datetime(pd.Series(dates)).dt.normalize() - EPOCH).dt.days // 7).to_numpy()


def monday(w: int) -> pd.Timestamp:
    return EPOCH + pd.Timedelta(days=7 * int(w))


def window_weeks(start, end) -> list[int]:
    """週一 ≥ start 且週五 ≤ end 的週編號。窗口前後不完整的週不算（兩個來源用同一條規則）。"""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    first = int(np.ceil((s - EPOCH).days / 7))
    out = []
    w = first
    while monday(w) + pd.Timedelta(days=4) <= e:
        out.append(w)
        w += 1
    return out


@dataclass
class Source:
    """一個來源（真實或模擬）的正規化資料。"""
    name: str
    trades: pd.DataFrame  # unit, person, group, segment, date, asset, side, units, value, is_open, equity
    prices: pd.DataFrame  # asset, date, close
    persons: pd.DataFrame  # person, unit, group, segment（風險人週的母體；從沒交易的人也在內）
    first_date: pd.Timestamp  # 觀察區間（M4 的持倉快照與 4 週追蹤都落在這裡面）
    last_date: pd.Timestamp
    meta: dict[str, Any]


# ---------------------------------------------------------------------------------------------
# 價格：逢低旗標、週末價格
# ---------------------------------------------------------------------------------------------


def dip_table(prices: pd.DataFrame) -> pd.DataFrame:
    """每個（標的, 日期）的收盤是否 ≤ 該標的近 DIP_WINDOW 個有價格的日子（含當日）最高收盤的 DIP_FRAC。不足 20 筆 → NaN。"""
    p = prices.sort_values(["asset", "date"], kind="stable").reset_index(drop=True)
    hi = p.groupby("asset", sort=False)["close"].transform(lambda s: s.rolling(DIP_WINDOW, min_periods=DIP_WINDOW).max())
    p["dip"] = np.where(hi.notna(), (p["close"] <= DIP_FRAC * hi).astype(float), np.nan)
    return p[["asset", "date", "close", "dip"]]


def sunday_prices(prices: pd.DataFrame, assets: list, weeks: list[int], stale_days: int = 28) -> np.ndarray:
    """(標的數, 週數) 的週日（含）以前最後一個收盤價；超過 stale_days 天沒有新價格 → NaN。"""
    px = prices.pivot_table(index="date", columns="asset", values="close", aggfunc="last").sort_index()
    days = pd.date_range(monday(min(weeks)), monday(max(weeks)) + pd.Timedelta(days=6), freq="D")
    px = px.reindex(px.index.union(days)).sort_index().ffill(limit=stale_days).reindex(days).reindex(columns=assets)
    sundays = pd.DatetimeIndex([monday(w) + pd.Timedelta(days=6) for w in range(min(weeks), max(weeks) + 1)])
    return px.loc[sundays].to_numpy(float).T.copy()


# ---------------------------------------------------------------------------------------------
# 持倉：平均成本法（沿用 far_panel 的重建函式，兩個來源同一份程式）
# ---------------------------------------------------------------------------------------------


def build_positions(trades: pd.DataFrame, prices: pd.DataFrame, obs_weeks: list[int]) -> pd.DataFrame:
    """週末持倉快照（在 obs_weeks 的每個週末，持有中的每個標的一列）與「之後 4 週內有沒有賣出」。

    欄位：person、asset、week、units、avg_cost、cost_open、price、ret、sold4。期初載入的買進是期初部位（cost_open 看有沒有行為買進）。
    """
    last_w = max(obs_weeks) + HORIZON_WEEKS
    t = trades.copy()
    t["week"] = week_idx(t["date"])
    t = t[t["week"] <= last_w]
    pc, pu = pd.factorize(t["person"])
    ac, au = pd.factorize(t["asset"])
    t["cid"], t["isin"] = pc.astype(np.int32), ac.astype(np.int32)
    t["side_i"] = (t["side"] == "buy").astype(np.int8)
    agg = (t.groupby(["cid", "isin", "date", "side_i"], sort=False)
           .agg(week=("week", "first"), units=("units", "sum"), value=("value", "sum"), is_open=("is_open", "first"))
           .reset_index().rename(columns={"side_i": "side"}))
    states = fp.reconstruct_positions(agg)
    pos = fp.expand_positions(states, last_w)
    pos = pos[pos["week"].isin(obs_weeks)].reset_index(drop=True)
    w0 = min(min(obs_weeks), int(pos["week"].min()) if len(pos) else min(obs_weeks))
    px = sunday_prices(prices, list(au), list(range(w0, last_w + 1)))
    pos["price"] = px[pos["isin"].to_numpy(), pos["week"].to_numpy().astype(int) - w0] if len(pos) else np.array([])
    pos["ret"] = np.where(np.isfinite(pos["price"]), pos["price"] / pos["avg_cost"] - 1.0, np.nan)
    # 之後 4 週內（t+1 到 t+4 週）有沒有行為賣出（期初載入的賣出不算）
    sells = t[(t["side"] == "sell") & (~t["is_open"])]
    nI, W = len(au), last_w + 1
    skeys = np.unique((sells["cid"].to_numpy(np.int64) * nI + sells["isin"].to_numpy()) * W + sells["week"].to_numpy())
    q = (pos["cid"].to_numpy(np.int64) * nI + pos["isin"].to_numpy()) * W + pos["week"].to_numpy(np.int64)
    i = np.searchsorted(skeys, q + 1)
    pos["sold4"] = ((i < len(skeys)) & (skeys[np.minimum(i, len(skeys) - 1)] <= q + HORIZON_WEEKS)).astype(np.int8) if len(skeys) else 0
    pos["person"] = pu[pos["cid"].to_numpy()]
    pos["asset"] = au[pos["isin"].to_numpy()]
    return pos[["person", "asset", "week", "units", "avg_cost", "cost_open", "price", "ret", "sold4"]]


def obs_weeks_for(first_date, last_date) -> list[int]:
    """M4 的觀察週：該週在觀察區間內，且之後 4 週也都在區間內（要有完整追蹤）。"""
    span = window_weeks(first_date, last_date)
    return [w for w in span if w + HORIZON_WEEKS <= span[-1]] if span else []


# ---------------------------------------------------------------------------------------------
# 每人（或每個 bootstrap 單位）的充分統計量
# ---------------------------------------------------------------------------------------------


def person_stats(src: Source, windows: dict[str, tuple[str, str]] = WINDOWS) -> tuple[pd.DataFrame, dict[str, Any]]:
    """每位 person 一列的計數（COUNTS 的欄位）＋說明用的彙總。兩個來源走同一條路。"""
    tr, persons = src.trades, src.persons.set_index("person")
    trading_weeks = set(week_idx(src.prices["date"].drop_duplicates()))
    entry = tr.assign(w=week_idx(tr["date"])).groupby("person")["w"].min().reindex(persons.index)  # 含期初載入
    beh = tr[~tr["is_open"]].assign(w=lambda d: week_idx(d["date"]))
    out = pd.DataFrame(0.0, index=persons.index, columns=COUNTS)
    info: dict[str, Any] = {"windows": {}}

    for key, col in (("pre", "pre"), ("crash", "crash"), ("base2019", "base")):
        ww = [w for w in window_weeks(*windows[key]) if w in trading_weeks]
        info["windows"][key] = {"weeks": len(ww), "first_monday": str(monday(ww[0]).date()) if ww else None,
                                "last_monday": str(monday(ww[-1]).date()) if ww else None}
        if not ww:
            continue
        ent = entry.to_numpy()
        out[f"n_{col}"] = (np.asarray(ww)[None, :] > ent[:, None]).sum(1)  # 風險人週：進入週之後的週
        sel = beh[beh["w"].isin(ww)]
        sel = sel[sel["w"].to_numpy() > np.asarray(sel["person"].map(entry), dtype=float)]
        out[f"k_{col}"] = sel.drop_duplicates(["person", "w"]).groupby("person").size().reindex(out.index).fillna(0).to_numpy()

    # M2、M3：崩盤窗口（以日期，不是週）
    c0, c1 = pd.Timestamp(windows["crash"][0]), pd.Timestamp(windows["crash"][1])
    cr = beh[(beh["date"] >= c0) & (beh["date"] <= c1)]
    out["trades_crash"] = cr.groupby("person").size().reindex(out.index).fillna(0).to_numpy()
    out["sells_crash"] = cr[cr["side"] == "sell"].groupby("person").size().reindex(out.index).fillna(0).to_numpy()
    dips = dip_table(src.prices)
    buys_all = cr[cr["side"] == "buy"].merge(dips[["asset", "date", "dip"]], on=["asset", "date"], how="left")
    matched_all = buys_all[buys_all["dip"].notna()]
    out["buys_all"] = matched_all.groupby("person").size().reindex(out.index).fillna(0).to_numpy()
    out["buyval_all"] = matched_all.groupby("person")["value"].sum().reindex(out.index).fillna(0).to_numpy()
    out["dip_all"] = matched_all[matched_all["dip"] > 0].groupby("person")["value"].sum().reindex(out.index).fillna(0).to_numpy()
    buys = buys_all[buys_all["equity"]]  # M3 主要口徑：只看股票（模擬的標的都是股票或股票型 ETF；真實資料的債券、基金價格幾乎不動）
    matched = buys[buys["dip"].notna()]
    out["buys_crash"] = matched.groupby("person").size().reindex(out.index).fillna(0).to_numpy()
    out["buy_val"] = matched.groupby("person")["value"].sum().reindex(out.index).fillna(0).to_numpy()
    out["dip_val"] = matched[matched["dip"] > 0].groupby("person")["value"].sum().reindex(out.index).fillna(0).to_numpy()
    traded_assets = set(tr.loc[tr["equity"], "asset"])
    cdips = dips[(dips["date"] >= c0) & (dips["date"] <= c1) & dips["asset"].isin(traded_assets) & dips["dip"].notna()]
    info["dip_availability_crash"] = float(cdips["dip"].mean()) if len(cdips) else None
    info["crash_buy_value_matched_share"] = float(len(matched) / len(buys)) if len(buys) else None
    info["crash_buys_equity_share_of_value"] = float(buys["value"].sum() / buys_all["value"].sum()) if len(buys_all) and buys_all["value"].sum() else None
    wk_days = pd.Series(week_idx(src.prices["date"].drop_duplicates())).value_counts()
    info["trading_days_per_week"] = {k: float(np.mean([wk_days[w] for w in window_weeks(*windows[k]) if w in wk_days.index] or [np.nan]))
                                     for k in ("pre", "crash")}

    # M4：持倉快照
    ow = obs_weeks_for(src.first_date, src.last_date)
    info["m4_obs_weeks"] = {"n": len(ow), "first_monday": str(monday(ow[0]).date()) if ow else None,
                            "last_monday": str(monday(ow[-1]).date()) if ow else None}
    if ow:
        pos = build_positions(tr, src.prices, ow)
        pos = pos[np.isfinite(pos["ret"])]
        for tag, sub in (("", pos), ("o", pos[pos["cost_open"] == 0])):
            for side, mask in (("g", sub["ret"] >= GAIN), ("l", sub["ret"] <= LOSS)):
                s = sub[mask]
                out[f"{side}{tag}_n"] = s.groupby("person").size().reindex(out.index).fillna(0).to_numpy()
                out[f"{side}{tag}_s"] = s.groupby("person")["sold4"].sum().reindex(out.index).fillna(0).to_numpy()
        info["m4_positions"] = {"snapshots": int(len(pos)), "cost_open_share": float(pos["cost_open"].mean()) if len(pos) else None}
    out = out.reset_index().merge(persons.reset_index()[["person", "unit", "group", "segment"]], on="person")
    # 說明用：過去 52 週內有行為交易的人（只有真實資料有意義；模擬沒有歷史）
    w0 = week_idx(pd.Series([pd.Timestamp(windows["pre"][0])]))[0]
    recent = set(beh[(beh["w"] >= w0 - 52) & (beh["w"] < w0)]["person"])
    out["active52"] = out["person"].isin(recent)
    return out, info


# ---------------------------------------------------------------------------------------------
# 指標與 bootstrap
# ---------------------------------------------------------------------------------------------


def _sm(k, n):
    """連續性校正：(k + 0.5) ÷ (n + 1)。只用在比值（見文件第 2.6 節）。"""
    return (k + 0.5) / (n + 1.0)


def _div(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, 1.0), np.nan)


def derive(s: np.ndarray) -> dict[str, np.ndarray]:
    """充分統計量的和（最後一維 = COUNTS）→ 指標。可以一次算很多次 bootstrap（前面的維度）。"""
    c = {k: s[..., i] for i, k in enumerate(COUNTS)}
    m: dict[str, np.ndarray] = {}
    m["m1_pre"], m["m1_crash"], m["m1_base2019"] = _div(c["k_pre"], c["n_pre"]), _div(c["k_crash"], c["n_crash"]), _div(c["k_base"], c["n_base"])
    ok1 = (c["n_crash"] > 0) & (c["n_pre"] > 0)
    m["m1_ratio"] = np.where(ok1, _sm(c["k_crash"], c["n_crash"]) / _sm(c["k_pre"], c["n_pre"]), np.nan)
    m["m1_ratio_raw"] = _div(m["m1_crash"], m["m1_pre"])
    m["m1_vs2019"] = _div(m["m1_crash"], m["m1_base2019"])
    m["m2"] = _div(c["sells_crash"], c["trades_crash"])
    m["m3"] = _div(c["dip_val"], c["buy_val"])
    m["m3_all"] = _div(c["dip_all"], c["buyval_all"])
    for tag, pre in (("", "m4"), ("o", "m4o")):
        pg, pl = _div(c[f"g{tag}_s"], c[f"g{tag}_n"]), _div(c[f"l{tag}_s"], c[f"l{tag}_n"])
        m[f"{pre}_pg"], m[f"{pre}_pl"], m[f"{pre}_diff"] = pg, pl, pg - pl
        both = (c[f"g{tag}_n"] > 0) & (c[f"l{tag}_n"] > 0)  # 沒有獲利（或虧損）部位時沒有比值，不是「校正後的比值」
        m[f"{pre}_ratio"] = np.where(both, _sm(c[f"g{tag}_s"], c[f"g{tag}_n"]) / _sm(c[f"l{tag}_s"], c[f"l{tag}_n"]), np.nan)
        m[f"{pre}_ratio_raw"] = _div(pg, pl)
    return m


def computable(s: np.ndarray) -> dict[str, bool]:
    """事件數夠不夠算（MIN_EVENTS）。"""
    c = {k: float(s[i]) for i, k in enumerate(COUNTS)}
    return {"m1": c["k_pre"] + c["k_crash"] >= MIN_EVENTS["m1"], "m2": c["trades_crash"] >= MIN_EVENTS["m2"],
            "m3": c["buys_crash"] >= MIN_EVENTS["m3"], "m4": c["g_s"] + c["l_s"] >= MIN_EVENTS["m4"] and c["g_n"] > 0 and c["l_n"] > 0}


def unit_array(stats: pd.DataFrame, mask=None) -> tuple[np.ndarray, pd.Index]:
    d = stats if mask is None else stats[mask]
    agg = d.groupby("unit")[COUNTS].sum()
    return agg.to_numpy(float), agg.index


def boot_sums(arr: np.ndarray, n_boot: int, seed: int, chunk: int = 200):
    """以單位為單位重抽（同一個單位的所有列一起抽）。回傳 (n_boot, 欄數) 的和；同一個 seed 與單位數給同一批索引（可配對）。"""
    rng = np.random.default_rng(seed)
    n = len(arr)
    out = np.empty((n_boot, arr.shape[1]))
    for i in range(0, n_boot, chunk):
        b = min(chunk, n_boot - i)
        idx = rng.integers(0, n, size=(b, n))
        out[i:i + b] = arr[idx].sum(axis=1)
    return out


def summarize(arr: np.ndarray, n_boot: int = 2000, seed: int = 0, ci: bool = True) -> dict[str, Any]:
    """點估計＋bootstrap 區間（95% 百分位）。ci=False 只給點估計（單位太少時）。"""
    tot = arr.sum(0)
    point = derive(tot)
    res: dict[str, Any] = {"units": int(len(arr)), "counts": {k: float(tot[i]) for i, k in enumerate(COUNTS)}, "computable": computable(tot)}
    draws = derive(boot_sums(arr, n_boot, seed)) if (ci and len(arr) > 1) else None
    for k, v in point.items():
        e: dict[str, Any] = {"value": _f(v)}
        if draws is not None:
            d = draws[k][np.isfinite(draws[k])]
            e["lo"], e["hi"] = (_f(np.percentile(d, CI[0])), _f(np.percentile(d, CI[1]))) if len(d) >= 20 else (None, None)
            e["undefined_share"] = _f(1 - len(d) / n_boot)
        res[k] = e
    return res


def _f(x) -> float | None:
    x = float(x)
    return x if np.isfinite(x) else None


def summarize_source(stats: pd.DataFrame, n_boot: int, seed: int) -> dict[str, Any]:
    """整體、依風險等級（有 CI）、依模擬客群（只有點估計）。"""
    out = {"overall": summarize(unit_array(stats)[0], n_boot, seed), "by_group": {}, "by_segment": {}}
    for g in sorted(stats["group"].unique()):
        out["by_group"][g] = summarize(unit_array(stats, stats["group"] == g)[0], n_boot, seed)
    segs = stats["segment"].dropna().unique()
    if len(segs) > 1:
        for sg in sorted(segs):
            out["by_segment"][sg] = summarize(unit_array(stats, stats["segment"] == sg)[0], n_boot, seed, ci=False)
    return out


# ---------------------------------------------------------------------------------------------
# 來源 1：真實客戶（FAR-Trans）
# ---------------------------------------------------------------------------------------------


def load_real(raw_dir: Path = RAW_DIR, curated: Path = CURATED, last_date: str | pd.Timestamp = "2020-12-31") -> Source:
    tx = pd.read_csv(raw_dir / "transactions.csv", parse_dates=["timestamp"])
    cp = pd.read_csv(raw_dir / "close_prices.csv", parse_dates=["timestamp"])
    cust = pd.read_parquet(curated / "customers.parquet")
    panel = pd.read_parquet(curated / "panel.parquet", columns=["cid", "week", "kyc_risk", "kyc_risk_pred", "kyc_risk_na"])
    ai = pd.read_csv(raw_dir / "asset_information.csv", parse_dates=["timestamp"])
    return real_source(tx, cp, cust, panel, ai, last_date)


def real_source(tx: pd.DataFrame, cp: pd.DataFrame, cust: pd.DataFrame, panel: pd.DataFrame, ai: pd.DataFrame, last_date) -> Source:
    last = pd.Timestamp(last_date)
    cmap = cust.set_index("customerID")
    t = tx.rename(columns={"timestamp": "date", "ISIN": "asset", "totalValue": "value"})
    t = t[t["customerID"].isin(cmap.index)].copy()
    t["person"] = cmap.loc[t["customerID"], "cid"].to_numpy()
    t["unit"] = cmap.loc[t["customerID"], "cluster"].to_numpy()
    t["side"] = np.where(t["transactionType"] == "Buy", "buy", "sell")
    t["is_open"] = t["date"] == OPEN_DATE
    stocks = set(ai.sort_values("timestamp").groupby("ISIN").tail(1).query("assetCategory == 'Stock'")["ISIN"])
    t["equity"] = t["asset"].isin(stocks)
    # 風險等級：崩盤前一週的原點列；還沒進面板的客戶取之後第一列。只用「確認的」等級（不含預測、缺值）
    ref = int(week_idx(pd.Series([pd.Timestamp(WINDOWS["crash"][0])]))[0]) - 1
    first = panel[panel["week"] >= ref].groupby("cid", sort=False).head(1).set_index("cid")
    confirmed = (first["kyc_risk_pred"] == 0) & (first["kyc_risk_na"] == 0) & first["kyc_risk"].notna()
    label = pd.Series(np.where(confirmed, first["kyc_risk"].fillna(-1).astype(int).map(dict(enumerate(RISK_NAMES))), "other"), index=first.index)
    persons = cust[["cid", "cluster"]].rename(columns={"cid": "person", "cluster": "unit"})
    persons["group"] = persons["person"].map(label).fillna("other")
    persons["segment"] = np.nan
    t["group"] = t["person"].map(persons.set_index("person")["group"])
    t["segment"] = np.nan
    t = t[t["date"] <= last]
    persons = persons[persons["person"].isin(set(t["person"]))].reset_index(drop=True)
    prices = cp.rename(columns={"timestamp": "date", "ISIN": "asset", "closePrice": "close"})
    prices = prices[prices["date"] <= last + pd.Timedelta(days=7)]
    return Source("FAR-Trans", t[["unit", "person", "group", "segment", "date", "asset", "side", "units", "value", "is_open", "equity"]].reset_index(drop=True),
                  prices[["asset", "date", "close"]], persons, pd.Timestamp("2020-01-02"), last,
                  {"customers": int(len(persons)), "clusters": int(persons["unit"].nunique())})


# ---------------------------------------------------------------------------------------------
# 來源 2：模擬 run
# ---------------------------------------------------------------------------------------------


def load_sim(run_dir: Path | str) -> Source:
    from invest.market import load_market
    from invest.metrics import load_run

    run_dir = Path(run_dir)
    if not run_dir.exists():
        run_dir = INVEST_OUT / run_dir.name
    run = load_run(run_dir)
    meta = run["meta"]
    cfg = meta["config"]
    market = load_market(cfg["market"], seed=None if cfg["market_seed"] < 0 else cfg["market_seed"], days=cfg["days"] or None)
    if market.digest != meta["market"]["digest"]:
        raise RuntimeError(f"{run_dir.name}：行情與 run.json 的 digest 不同（{market.digest} ≠ {meta['market']['digest']}）")
    if not market.dates:
        raise ValueError("需要有真實日期的行情（例如 taiex_replay）才能對齊日曆")
    dates = pd.to_datetime(pd.Series(market.dates)).reset_index(drop=True)
    day_date = lambda n: dates[market.warmup + int(n)]  # noqa: E731
    rows = []
    seg_of = {}
    for a in meta["agents"]:
        seg_of[a["agent_id"]] = (a["persona_id"], a["segment"])
        for code, p in (a.get("positions") or {}).items():  # 起始持股 = 期初載入（部位，不是交易）
            rows.append((a["persona_id"], a["agent_id"], a["segment"], day_date(0), code, "buy", p["shares"], p["shares"] * p["avg_cost"], True))
    for d in run["decisions"]:
        ex = d.get("execution") or {}
        for f in ex.get("fills") or []:
            rows.append((d["persona_id"], d["agent_id"], d["segment"], day_date(ex.get("day", d["day"])), f["asset"], f["side"], f["shares"], f["gross"], False))
    t = pd.DataFrame(rows, columns=["unit", "person", "segment", "date", "asset", "side", "units", "value", "is_open"])
    t["group"] = t["segment"].map(SEG_TO_RISK)
    t["equity"] = True
    persons = pd.DataFrame([{"person": a["agent_id"], "unit": a["persona_id"], "segment": a["segment"], "group": SEG_TO_RISK[a["segment"]]}
                            for a in meta["agents"]])
    pr = pd.DataFrame([{"asset": code, "date": dates[i], "close": float(market.prices[i, j])}
                       for j, code in enumerate(market.codes) for i in range(len(dates))])
    src = Source(run_dir.name, t, pr, persons, day_date(1), day_date(market.days),
                 {"agents": len(persons), "days_done": meta["days_done"], "config": cfg, "usage": meta.get("usage", {})})
    return src


def check_positions_against_ledger(src: Source, run_dir: Path | str, tol: float = 5e-3) -> dict[str, Any]:
    """獨立檢查：由 trades 表重建的持倉（週末）要和 ledger.jsonl 同日的持股一致（股數完全相同、平均成本差 < tol，因為帳本的成本含手續費）。"""
    from invest.market import load_market
    from invest.metrics import read_jsonl

    run_dir = Path(run_dir) if Path(run_dir).exists() else INVEST_OUT / Path(run_dir).name
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    cfg = meta["config"]
    market = load_market(cfg["market"], seed=None if cfg["market_seed"] < 0 else cfg["market_seed"], days=cfg["days"] or None)
    dates = pd.to_datetime(pd.Series(market.dates)).reset_index(drop=True)
    day_of = {dates[market.warmup + n]: n for n in range(0, market.days + 1)}
    obs = obs_weeks_for(src.first_date, src.last_date)
    pos = build_positions(src.trades, src.prices, obs)
    led = {}
    for r in read_jsonl(run_dir / "ledger.jsonl"):
        led[(r["agent_id"], r["day"])] = r["positions"]
    bad = 0
    n = 0
    for w in obs:
        # 該週最後一個交易日的帳本
        days = [d for d in dates[market.warmup + 1:] if monday(w) <= d < monday(w + 1)]
        if not days:
            continue
        n_day = day_of[max(days)]
        snap = pos[pos["week"] == w]
        for person, g in snap.groupby("person"):
            book = led.get((person, n_day), {})
            rebuilt = {r.asset: (r.units, r.avg_cost) for r in g.itertuples()}
            if set(book) != set(rebuilt):
                bad += 1
                continue
            for a, (u, c) in rebuilt.items():
                n += 1
                if int(book[a]["shares"]) != int(round(u)) or abs(book[a]["avg_cost"] / c - 1) > tol:
                    bad += 1
    return {"checked_positions": n, "mismatches": bad}


# ---------------------------------------------------------------------------------------------
# 第 1 部分：真實 vs 既有模擬 run
# ---------------------------------------------------------------------------------------------

DEFAULT_RUNS = ["taiex_replay_dall_llm-emedium_mem-full_rf10-k3", "taiex_replay_dall_llm-emedium_mem-full_rf10-k3_nomask"]
METRICS = [("m1_ratio", "M1 週交易率 崩盤÷崩盤前", "ratio"), ("m2", "M2 崩盤期賣出占比", "share"), ("m3", "M3 崩盤期逢低買進占買進金額", "share"),
           ("m4_ratio", "M4 賺÷賠 的賣出率比值", "ratio")]
SCORED = [m for m, _, _ in METRICS]
KIND = {m: k for m, _, k in METRICS}
# 第 2 部分 C2 的量化錨點：由真實資料（全部客戶，2020 年崩盤前窗口的每週交易率與崩盤÷崩盤前比值）依風險等級算出。
# compare 會重算並和這裡核對（見 anchors_check）；寫進 configs/invest/segments_calibrated_q.yaml 的數字必須和這裡一致。
ANCHORS = {"Conservative": {"n_weeks": 65, "k": 1.0}, "Income": {"n_weeks": 25, "k": 1.6},
           "Balanced": {"n_weeks": 14, "k": 1.9}, "Aggressive": {"n_weeks": 11, "k": 1.8}}


def compute_anchors(real_summary: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for g in RISK_NAMES:
        s = real_summary["by_group"][g]
        pre, ratio = s["m1_pre"]["value"], s["m1_ratio_raw"]["value"]
        out[g] = {"pre_rate": pre, "n_weeks": int(round(1 / pre)), "ratio_raw": ratio, "k": round(ratio, 1)}
    return out


def build_real(n_boot: int, seed: int, last_date) -> tuple[dict[str, Any], pd.DataFrame]:
    real = load_real(last_date=last_date)
    real.first_date = pd.Timestamp("2020-01-02")
    st, info = person_stats(real)
    summ = summarize_source(st, n_boot, seed)
    # 敏感度：只看「崩盤前 52 週內有過交易」的客戶（排除沉睡的期初客戶）
    summ["active52_overall"] = summarize(unit_array(st, st["active52"])[0], n_boot, seed)
    summ["info"] = info
    summ["meta"] = real.meta
    summ["anchors"] = compute_anchors(summ)
    summ["anchors_check"] = {g: {"n_weeks_match": summ["anchors"][g]["n_weeks"] == ANCHORS[g]["n_weeks"], "k_match": summ["anchors"][g]["k"] == ANCHORS[g]["k"]}
                             for g in RISK_NAMES}
    return summ, st


def build_sim(run_id: str, n_boot: int, seed: int) -> dict[str, Any]:
    src = load_sim(run_id)
    st, info = person_stats(src)
    summ = summarize_source(st, n_boot, seed)
    summ["info"] = info
    summ["ledger_check"] = check_positions_against_ledger(src, run_id)
    summ["meta"] = {"agents": src.meta["agents"], "config": src.meta["config"], "usage": src.meta["usage"]}
    return summ


def fmt(e: dict[str, Any] | None, kind: str = "share", ci: bool = True) -> str:
    if not e or e.get("value") is None:
        return "—"
    v = e["value"]
    s = f"{100 * v:.1f}%" if kind == "share" else f"{v:.2f}"
    if ci and e.get("lo") is not None:
        s += f" [{100 * e['lo']:.1f}, {100 * e['hi']:.1f}]" if kind == "share" else f" [{e['lo']:.2f}, {e['hi']:.2f}]"
    return s


def figure(real: dict[str, Any], sims: dict[str, dict[str, Any]], path: Path, preview: Path | None = None) -> dict[str, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager, ticker

    plt.rcParams.update({
        "svg.fonttype": "none",
        "font.family": [f for f in ["Microsoft JhengHei", "PingFang TC", "Noto Sans CJK TC"] if f in {x.name for x in font_manager.fontManager.ttflist}] + ["sans-serif"],
        "font.size": 9.5, "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
    })
    colors = ["#6b7280", "#2563eb", "#d97706", "#0f766e"]
    labels = ["FAR-Trans\n真實客戶", *[("模擬\n不遮蔽" if "nomask" in k else "模擬\n遮蔽") for k in sims]]
    allsrc = [real["overall"], *[s["overall"] for s in sims.values()]]
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 3.6))
    data: dict[str, Any] = {}
    for ax, (m, title, kind) in zip(axes, METRICS):
        pts = []
        for i, s in enumerate(allsrc):
            e = s[m]
            v, lo, hi = e["value"], e.get("lo"), e.get("hi")
            ok = s["computable"][m[:2]]
            pts.append({"label": labels[i].replace("\n", ""), "value": v, "lo": lo, "hi": hi, "computable": ok})
            if v is None:
                ax.text(i, 0.02, "不可算", ha="center", va="bottom", color="#6b7280", transform=ax.get_xaxis_transform())
                continue
            yerr = [[v - lo], [hi - v]] if lo is not None and hi is not None else None
            ax.errorbar(i, v, yerr=yerr, fmt="o", color=colors[i], ecolor=colors[i], capsize=3, ms=6, mfc=colors[i] if ok else "white")
        data[m] = pts
        ax.axhline(allsrc[0][m]["value"], color="#9ca3af", lw=0.8, ls=":")
        if kind == "ratio":
            ax.axhline(1.0, color="#e5e7eb", lw=0.8, zorder=0)
            ax.set_yscale("log")
            ax.set_yticks([0.25, 0.5, 1, 2, 4, 8])
            ax.get_yaxis().set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:g}"))
            ax.minorticks_off()
        else:
            ax.set_ylim(0, 1.02)
            ax.yaxis.set_major_formatter(ticker.PercentFormatter(1.0, decimals=0))
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_xlim(-0.5, len(labels) - 0.5)
        ax.set_title(title, fontsize=9, loc="left")
        ax.grid(axis="y", color="#e5e7eb", lw=0.6)
        ax.set_axisbelow(True)
    fig.text(0.01, 0.01, "圓點 = 點估計，線 = 95% bootstrap 區間（FAR-Trans 依群、模擬依人格）；空心 = 事件太少，不可算；虛線 = 真實客戶的值。",
             fontsize=8, color="#4b5563")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight")
    if preview:
        fig.savefig(preview, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return data


def compare(args: argparse.Namespace) -> int:
    runs = args.runs or DEFAULT_RUNS
    first = load_sim(runs[0])
    real, _ = build_real(args.n_boot, args.seed, first.last_date)
    sims = {r: build_sim(r, args.n_boot, args.seed) for r in runs}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig_data = figure(real, sims, out / "sim_vs_real.svg")
    payload = {
        "definitions": {"windows": WINDOWS, "gain_loss": [GAIN, LOSS], "horizon_weeks": HORIZON_WEEKS, "dip": [DIP_WINDOW, DIP_FRAC], "min_events": MIN_EVENTS,
                        "seg_to_risk_assumption": SEG_TO_RISK, "n_boot": args.n_boot, "seed": args.seed},
        "real": real, "sims": sims, "figure": fig_data,
    }
    (out / "data.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"寫入 {out / 'data.json'} 與 {out / 'sim_vs_real.svg'}")
    print("anchors_check：", json.dumps(real["anchors_check"]))
    print("ledger_check：", {r: s["ledger_check"] for r, s in sims.items()})
    for m, title, kind in METRICS:
        print(f"{title}：真實 {fmt(real['overall'][m], kind)}　" + "　".join(f"{r[-14:]} {fmt(s['overall'][m], kind)}" for r, s in sims.items()))
    return 0


# ---------------------------------------------------------------------------------------------
# 第 2 部分：校準實驗評分（C0／C1／C2 對真實值的距離）
# ---------------------------------------------------------------------------------------------


def distance(kind: str, value, target):
    """比值：|ln(模擬 ÷ 真實)|；占比：|模擬 − 真實|。"""
    v = np.asarray(value, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.abs(np.log(v / target)) if kind == "ratio" else np.abs(v - target)


def _side(kind: str, v, t) -> float:
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(np.sign(np.log(v / t))) if kind == "ratio" else float(np.sign(v - t))


def score_calibration(arrs: dict[str, np.ndarray], targets: dict[str, float], n_boot: int = 2000, seed: int = 0,
                      ok_arrs: dict[str, np.ndarray] | None = None) -> dict[str, Any]:
    """arrs：變體 → (人格數, COUNTS) 的陣列（列順序必須相同）。C0 必須在內。同一批重抽索引用在所有變體（配對）。

    ok_arrs：事件下限（computable）改用這組陣列判斷（例如加權時用未加權的原始計數）；預設用 arrs 本身。"""
    base = arrs["C0"]
    if any(a.shape != base.shape for a in arrs.values()):
        raise ValueError("各變體的人格數必須相同（同一批人格）")
    pts = {k: derive(a.sum(0)) for k, a in arrs.items()}
    ok = {k: computable((ok_arrs or arrs)[k].sum(0)) for k in arrs}
    draws = {k: derive(boot_sums(a, n_boot, seed)) for k, a in arrs.items()}
    out: dict[str, Any] = {"targets": targets, "variants": {}}
    for k in arrs:
        v: dict[str, Any] = {"metrics": {}}
        wins, sig = 0, 0
        for m in SCORED:
            kind, t = KIND[m], targets[m]
            val = float(pts[k][m])
            dist = float(distance(kind, val, t))
            e: dict[str, Any] = {"value": _f(val), "distance": _f(dist), "computable": bool(ok[k][m[:2]])}
            if k != "C0":
                v0 = float(pts["C0"][m])
                d0 = float(distance(kind, v0, t))
                scored = bool(ok[k][m[:2]] and ok["C0"][m[:2]] and np.isfinite(dist) and np.isfinite(d0))
                diff_draw = distance(kind, draws["C0"][m], t) - distance(kind, draws[k][m], t)  # 正值 = Ck 比 C0 更接近
                fin = diff_draw[np.isfinite(diff_draw)]
                lo, hi = (float(np.percentile(fin, CI[0])), float(np.percentile(fin, CI[1]))) if len(fin) >= 20 else (None, None)
                closer = bool(scored and d0 - dist > 0)
                signif = bool(closer and lo is not None and lo > 0)
                crossed = bool(scored and _side(kind, val, t) != _side(kind, v0, t) and _side(kind, val, t) != 0)
                overshoot = bool(crossed and dist > d0)  # 越過真實值，而且比 C0 原本的差距還遠
                e.update({"c0_minus_ck": _f(d0 - dist) if scored else None, "ci": [lo, hi], "undefined_share": _f(1 - len(fin) / n_boot),
                          "scored": scored, "closer": closer, "significant": signif, "crossed_real": crossed, "overshoot": overshoot})
                wins += closer
                sig += signif
            v["metrics"][m] = e
        if k != "C0":
            v["closer_count"], v["significant_count"] = wins, sig
            v["meets_rule"] = bool(wins >= 3 and sig >= 2)
        out["variants"][k] = v
    return out


def calibrate(args: argparse.Namespace) -> int:
    data_path = Path(args.out_dir) / "data.json"
    if not data_path.exists():
        raise SystemExit("找不到 docs/sim-vs-real/data.json；先跑 compare 產生真實客戶的目標值")
    real = json.loads(data_path.read_text(encoding="utf-8"))["real"]["overall"]
    targets = {m: real[m]["value"] for m in SCORED}
    ids = {"C0": args.c0, "C1": args.c1, "C2": args.c2}
    arrs, idx, infos = {}, None, {}
    for k, rid in ids.items():
        if not rid:
            continue
        st, info = person_stats(load_sim(rid))
        a, ix = unit_array(st)
        if idx is not None and not ix.equals(idx):
            raise SystemExit(f"{rid} 的人格和 C0 不同；三個變體必須是同一批人格")
        arrs[k], idx, infos[k] = a, ix, {"run_id": rid, "agents": int(len(st)), "dip_availability_crash": info["dip_availability_crash"]}
    res = score_calibration(arrs, targets, args.n_boot, args.seed)
    res["runs"] = infos
    out = Path(args.out_dir) / "calibration.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"寫入 {out}")
    print("目標（FAR-Trans）：", {m: round(t, 3) for m, t in targets.items()})
    for k, v in res["variants"].items():
        print(f"\n{k}" + ("" if k == "C0" else f"：比 C0 更接近 {v['closer_count']}/4（區間排除 0：{v['significant_count']}）→ {'符合' if v['meets_rule'] else '不符合'}事先規則"))
        for m, e in v["metrics"].items():
            extra = "" if k == "C0" else (f"  C0−Ck={e['c0_minus_ck']} CI={e['ci']} {'更近' if e['closer'] else '未更近'}{'（顯著）' if e['significant'] else ''}"
                                         f"{'　越過真實值' if e['crossed_real'] else ''}{'　過頭' if e['overshoot'] else ''}{'' if e['scored'] else '　未能評分'}")
            print(f"  {m}: 值 {e['value']}  距離 {e['distance']}{'' if e['computable'] else '（不可算）'}{extra}")
    return 0


# ---------------------------------------------------------------------------------------------
# 第 3 部分：組成重新加權與偏差倍數（事先登錄：docs/sim-vs-real.md 4.8）
# ---------------------------------------------------------------------------------------------

SIMILAR_MAX_SPREAD = 1.25  # 各群偏差倍數「相似」：同一側（相對 1），且最大 ÷ 最小 ≤ 1.25（4.8.3）
METRIC_KEY = {"m1_ratio": "m1", "m2": "m2", "m3": "m3", "m4_ratio": "m4"}


def risk_mix(persons: pd.DataFrame) -> dict[str, Any]:
    """真實客戶的風險等級組成（以客戶為單位）。不是 4 個等級之一的（other）不計入占比，只回報人數。"""
    cnt = persons["group"].value_counts()
    n4 = int(sum(cnt.get(g, 0) for g in RISK_NAMES))
    return {"customers_total": int(len(persons)), "customers_4level": n4, "excluded_other": int(len(persons) - n4),
            "counts": {g: int(cnt.get(g, 0)) for g in RISK_NAMES}, "shares": {g: float(cnt.get(g, 0) / n4) for g in RISK_NAMES}}


def agent_weights(groups: pd.Series, shares: dict[str, float]) -> pd.Series:
    """等級 g 的每個代理人權重 = share_g × N ÷ n_g（N = 代理人總數，平均權重 = 1）。N 是任務原式 share_g ÷ n_g 的常數倍，
    因為 M1、M4 的連續性校正不是尺度不變的；權重全相等時和未加權逐位相同。"""
    n = groups.value_counts()
    missing = set(groups.unique()) - set(shares)
    if missing:
        raise ValueError(f"代理人的等級不在真實占比裡：{missing}")
    return groups.map(lambda g: shares[g] * len(groups) / n[g]).astype(float)


def weighted_unit_array(stats: pd.DataFrame, weights: pd.Series | None = None) -> tuple[np.ndarray, pd.Index]:
    """每位人格（unit）的計數；weights（與 stats 同索引）給定時，每個代理人先乘權重再加總。每個 unit 只能屬於一個等級。"""
    if stats.groupby("unit")["group"].nunique().max() > 1:
        raise ValueError("同一個 unit 屬於多個風險等級；權重不能放在人格層級")
    d = stats[COUNTS] if weights is None else stats[COUNTS].mul(weights, axis=0)
    agg = d.groupby(stats["unit"]).sum()
    return agg.to_numpy(float), agg.index


def kish_n(w) -> float:
    """有效樣本數 (Σw)² ÷ Σw²。"""
    w = np.asarray(w, float)
    return float(w.sum() ** 2 / (w ** 2).sum())


def similarity(factors: dict[str, float | None]) -> dict[str, Any]:
    """各群偏差倍數是否相似（4.8.3）：至少 2 個可算的群；全在 1 的同一側且最大 ÷ 最小 ≤ SIMILAR_MAX_SPREAD。"""
    f = {g: v for g, v in factors.items() if v is not None and np.isfinite(v) and v >= 0}  # 倍數 0（代理人這個指標為 0）是有效值
    if len(f) < 2:
        return {"verdict": "cannot_judge", "groups": sorted(f), "same_side_of_1": None, "spread": None}
    v = np.array(list(f.values()))
    same_side = bool((v > 1).all() or (v < 1).all())
    spread = float(v.max() / v.min()) if v.min() > 0 else float("inf")  # 有一群倍數為 0 → 差距無限大
    return {"verdict": "similar" if same_side and spread <= SIMILAR_MAX_SPREAD else "not_similar", "groups": sorted(f),
            "same_side_of_1": same_side, "spread": spread if np.isfinite(spread) else None}


def _ratio_or_none(a, b):
    return float(a / b) if a is not None and b not in (None, 0) else None


def reweight(args: argparse.Namespace) -> int:
    data_path = Path(args.out_dir) / "data.json"
    if not data_path.exists():
        raise SystemExit("找不到 docs/sim-vs-real/data.json；先跑 compare 產生真實客戶的目標值")
    real_data = json.loads(data_path.read_text(encoding="utf-8"))["real"]
    real_all, real_grp = real_data["overall"], real_data["by_group"]
    targets = {m: real_all[m]["value"] for m in SCORED}

    sim = load_sim(args.c0)
    real = load_real(last_date=sim.last_date)
    real.first_date = pd.Timestamp("2020-01-02")
    mix = risk_mix(real.persons)
    if mix["customers_total"] != real_data["meta"]["customers"]:
        raise SystemExit(f"客戶數 {mix['customers_total']} ≠ data.json 的 {real_data['meta']['customers']}")

    st, _ = person_stats(sim)
    w = agent_weights(st["group"], mix["shares"])
    raw, idx = weighted_unit_array(st)
    wtd, idx_w = weighted_unit_array(st, w)
    assert idx.equals(idx_w)
    res = score_calibration({"C0": raw, "RW": wtd}, targets, args.n_boot, args.seed, ok_arrs={"C0": raw, "RW": raw})
    res["definition"] = "RW = 組成重新加權的 C0；C0 = 未加權（4.8.2）；computable 用未加權原始計數"
    res["run"] = {"run_id": args.c0, "agents": int(len(st)), "personas": int(len(raw))}
    res["mix"] = mix
    grp_n = st["group"].value_counts()
    res["weights"] = {g: {"agents": int(grp_n.get(g, 0)), "personas": int(st[st["group"] == g]["unit"].nunique()),
                          "weight_per_agent": _f(w[st["group"] == g].iloc[0]) if (st["group"] == g).any() else None,
                          "weight_mass_share": _f(w[st["group"] == g].sum() / w.sum())} for g in RISK_NAMES}
    res["kish_n"] = {"agents": kish_n(w), "personas": kish_n(st.assign(w=w).groupby("unit")["w"].sum())}

    # 敏感度（a）：目標改成只含 4 個等級的真實客戶（描述，不計入判定）
    rst, _ = person_stats(real)
    r4 = derive(unit_array(rst, rst["group"].isin(RISK_NAMES))[0].sum(0))
    targets4 = {m: float(r4[m]) for m in SCORED}
    sens = score_calibration({"C0": raw, "RW": wtd}, targets4, args.n_boot, args.seed, ok_arrs={"C0": raw, "RW": raw})
    res["sensitivity_target_4level"] = {
        "targets": targets4,
        "metrics": {m: {"c0_distance": sens["variants"]["C0"]["metrics"][m]["distance"], "rw_distance": sens["variants"]["RW"]["metrics"][m]["distance"],
                        "c0_minus_rw": sens["variants"]["RW"]["metrics"][m]["c0_minus_ck"]} for m in SCORED}}

    # 偏差倍數（描述，不是檢定）：代理人（未加權 C0）÷ 真實
    bias: dict[str, Any] = {"overall": {}, "overall_reweighted": {}, "by_group": {}, "similarity": {}}
    tot, tot_w = raw.sum(0), wtd.sum(0)
    p0, pw, ok0 = derive(tot), derive(tot_w), computable(tot)
    for m in SCORED:
        bias["overall"][m] = {"agent": _f(p0[m]), "real": real_all[m]["value"], "factor": _ratio_or_none(_f(p0[m]), real_all[m]["value"]),
                              "computable": bool(ok0[METRIC_KEY[m]])}
        bias["overall_reweighted"][m] = {"agent": _f(pw[m]), "factor": _ratio_or_none(_f(pw[m]), real_all[m]["value"])}
    for g in RISK_NAMES:
        sub = st[st["group"] == g]
        c = sub[COUNTS].sum().to_numpy(float)
        pg, okg = derive(c), computable(c)
        bias["by_group"][g] = {"agents": int(len(sub)), "counts": {k: float(c[i]) for i, k in enumerate(COUNTS)}, "metrics": {}}
        for m in SCORED:
            rv = real_grp[g][m]["value"]
            bias["by_group"][g]["metrics"][m] = {"agent": _f(pg[m]), "real": rv, "factor": _ratio_or_none(_f(pg[m]), rv), "computable": bool(okg[METRIC_KEY[m]])}
    for m in SCORED:
        bias["similarity"][m] = similarity({g: (bias["by_group"][g]["metrics"][m]["factor"] if bias["by_group"][g]["metrics"][m]["computable"] else None)
                                            for g in RISK_NAMES})
    res["bias_factors"] = bias
    res["note_bias"] = "偏差倍數取自 2020 年目標，乘上它在同一目標上必然達標（循環）；只描述，不是檢定（4.8.3）"

    out = Path(args.out_dir) / "reweight.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"寫入 {out}")
    print("風險組成（客戶）：", mix["counts"], "排除 other", mix["excluded_other"], {g: round(v, 4) for g, v in mix["shares"].items()})
    print("權重：", {g: (v["agents"], round(v["weight_per_agent"], 3)) for g, v in res["weights"].items()}, "Kish n", res["kish_n"])
    v = res["variants"]["RW"]
    print(f"RW 比 C0 更接近 {v['closer_count']}/4（區間排除 0：{v['significant_count']}）→ {'符合' if v['meets_rule'] else '不符合'}事先規則")
    for m, e in v["metrics"].items():
        print(f"  {m}: C0 {res['variants']['C0']['metrics'][m]['value']}  RW {e['value']}  d(C0) {res['variants']['C0']['metrics'][m]['distance']}  d(RW) {e['distance']}"
              f"  C0−RW={e['c0_minus_ck']} CI={e['ci']} {'更近' if e['closer'] else '未更近'}{'（顯著）' if e['significant'] else ''}")
    print("偏差倍數（整體）：", {m: (None if b["factor"] is None else round(b["factor"], 3)) for m, b in bias["overall"].items()})
    for g in RISK_NAMES:
        print(" ", g, {m: (None if b["factor"] is None else round(b["factor"], 3), b["computable"]) for m, b in bias["by_group"][g]["metrics"].items()})
    print("相似性：", {m: s["verdict"] for m, s in bias["similarity"].items()})
    return 0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("compare", "calibrate", "reweight"):
        p = sub.add_parser(name)
        p.add_argument("--n-boot", type=int, default=2000)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--out-dir", default=str(OUT_DIR))
        if name == "compare":
            p.add_argument("--runs", nargs="*", default=None, help="模擬 run 的 run_id（預設：既有的遮蔽與不遮蔽 taiex_replay）")
        elif name == "calibrate":
            p.add_argument("--c0", required=True)
            p.add_argument("--c1", default="")
            p.add_argument("--c2", default="")
        else:
            p.add_argument("--c0", required=True, help="C0 的 run_id（未加權對照；加權也用同一批代理人）")
    args = ap.parse_args()
    return {"compare": compare, "calibrate": calibrate, "reweight": reweight}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())

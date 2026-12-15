"""FAR-Trans 客戶 × 週面板（機率行為模型，階段 1）。設計與事先登錄的規則：docs/far-trans-model.md。

只依賴 numpy、pandas（寫檔才用 pyarrow）。不呼叫 LLM、不需要 GPU。

- 一列 = (客戶, 原點週 t)。特徵只用到 t 週週日為止的資訊；目標是 t+1 週（T1、T2）或 t+1 到 t+4 週（T3，在持倉表）。
- 2018-01-02 是期初持倉載入：只當期初部位，不計入任何行為特徵與目標（文件 §3.1）。
- 共用 transactionID 的客戶連成「群」（聯名／連動帳戶），holdout 與 bootstrap 以群為單位（文件 §3.2）。
- KYC 取原點週週日（含）以前最新的一列，沒有就取最早的一列並標 kyc_fallback（文件 §3.3）。
- 持倉用平均成本法由資料內的買賣重建（沿用 behavior_profile_far.build_history 的規則：同日先賣後買、賣出量超過持有量就截到 0）。

用法：
    uv run python scripts/experiments/far_panel.py [--quick] [--raw-dir ...] [--out-dir ...]

原始資料的下載與位置見 docs/far-trans-data.md；讀預設位置時會用 configs/far_trans.lock.json 核對 sha256
（設環境變數 FAR_TRANS_SKIP_SHA=1 可跳過，例如換了資料版本、要另外記錄時）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "glasgow_far_trans" / "x" / "FAR-Trans"
OUT_DIR = ROOT / "data" / "curated" / "far_trans"
META_PATH = ROOT / "docs" / "experiments" / "far_panel_meta.json"
LOCK_PATH = ROOT / "configs" / "far_trans.lock.json"  # 原始檔的 sha256（docs/far-trans-data.md）

CATEGORY_CODE = {"Stock": 0, "MTF": 1, "Bond": 2}  # 0 股票、1 基金、2 債券
CATEGORY_NAME = ("stock", "fund", "bond")
CHANNEL_CODE = {"Internet Banking": 0, "Phone Banking": 1, "Branch": 2}
TYPE_CODE = {"Mass": 0, "Premium": 1, "Professional": 2, "Legal Entity": 3, "Inactive": 4}
RISK_CODE = {"Conservative": 0, "Income": 1, "Balanced": 2, "Aggressive": 3}
CAP_CODE = {"LT30K": 0, "30K80K": 1, "80K300K": 2, "GT300K": 3}
UNIT_EPS = 1e-9
CLASS_NAMES = ("buy_only", "sell_only", "both")

BEHAVIOUR_FEATURES = [
    "weeks_since_last", "ever_traded", "n_tx_1w", "n_tx_4w", "n_tx_13w", "n_tx_52w", "act_wk_4w", "act_wk_13w", "act_wk_52w",
    "tenure_wk", "opening_start", "buy_share_all", "buy_share_13w", "cat_stock", "cat_fund", "cat_bond",
    "ch_internet", "ch_phone", "ch_branch", "n_pos", "hold_value_log", "unreal_pct", "share_loss10", "share_gain10", "share_open_cost",
]
MARKET_FEATURES = ["idx_ret_1w", "idx_ret_4w", "idx_vol_4w"]
KYC_FEATURES = ["kyc_type", "kyc_risk", "kyc_risk_pred", "kyc_risk_na", "kyc_cap", "kyc_cap_pred", "kyc_cap_na"]
OWN_HISTORY = ["own_k", "own_n", "cum_buyonly", "cum_sellonly", "cum_both", "cum_bv_stock", "cum_bv_fund", "cum_bv_bond"]
TARGETS = ["y_trade", "y_class", "bv_next_stock", "bv_next_fund", "bv_next_bond", "split1", "split4"]
SPLIT_NAMES = {0: "train", 1: "val", 2: "test", -1: "dropped"}


@dataclass(frozen=True)
class Config:
    start: pd.Timestamp = pd.Timestamp("2018-01-01")  # 第 0 週的週一
    open_date: pd.Timestamp = pd.Timestamp("2018-01-02")  # 期初持倉載入日
    train_end: pd.Timestamp = pd.Timestamp("2021-06-30")
    val_start: pd.Timestamp = pd.Timestamp("2021-07-01")
    val_end: pd.Timestamp = pd.Timestamp("2021-12-31")
    test_start: pd.Timestamp = pd.Timestamp("2022-01-01")
    test_end: pd.Timestamp = pd.Timestamp("2022-11-30")
    stale_days: int = 28  # 價格超過這麼多天沒更新就視為過時
    loss_thr: float = -0.10
    gain_thr: float = 0.10
    seed: int = 42


# ---------------------------------------------------------------------------------------------
# 週的算術
# ---------------------------------------------------------------------------------------------


def week_of(dates, start: pd.Timestamp) -> np.ndarray:
    """日期 → 週編號（第 0 週 = start 起的七天）。"""
    d = pd.to_datetime(pd.Series(dates)).dt.normalize()
    return ((d - start).dt.days // 7).to_numpy()


def week_start(w, start: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(start + pd.to_timedelta(np.atleast_1d(w) * 7, unit="D"))


def week_end(w, start: pd.Timestamp) -> pd.DatetimeIndex:
    """該週的週日。"""
    return pd.DatetimeIndex(start + pd.to_timedelta(np.atleast_1d(w) * 7 + 6, unit="D"))


def last_full_week(data_end: pd.Timestamp, start: pd.Timestamp) -> int:
    """最後一個完整週（週日 ≤ data_end）的編號。2022-11-30 是週三，所以最後完整週是 2022-11-21 起的那一週。"""
    return int(((data_end - start).days - 6) // 7)


def window_split(first_week, last_week, cfg: Config, last_full: int | None = None) -> np.ndarray:
    """目標窗口（第 first_week 週週一到第 last_week 週週日）整段落在哪個切分：0 訓練、1 驗證、2 測試、-1 跨界或超出而丟棄。

    訓練：窗口結束日 ≤ train_end；驗證：開始日 ≥ val_start 且結束日 ≤ val_end；測試：開始日 ≥ test_start 且結束日 ≤ test_end。
    last_full 給定時，窗口超出最後完整週的一律丟棄。
    """
    fw, lw = np.asarray(first_week), np.asarray(last_week)
    s, e = week_start(fw, cfg.start), week_end(lw, cfg.start)
    out = np.full(fw.shape, -1, dtype=np.int8)
    out[(e <= cfg.train_end)] = 0
    out[(s >= cfg.val_start) & (e <= cfg.val_end)] = 1
    out[(s >= cfg.test_start) & (e <= cfg.test_end)] = 2
    if last_full is not None:
        out[lw > last_full] = -1
    return out


# ---------------------------------------------------------------------------------------------
# 群（共用 transactionID 的客戶）
# ---------------------------------------------------------------------------------------------


def find_clusters(cid: np.ndarray, tid: np.ndarray, n: int) -> np.ndarray:
    """共用同一個 transactionID 的客戶連成一群（union-find）。回傳長度 n 的群編號（依第一次出現排序，0 起算）。"""
    parent = np.arange(n)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pairs = pd.DataFrame({"t": tid, "c": cid}).drop_duplicates()
    multi = pairs[pairs.duplicated("t", keep=False)]
    for _, g in multi.groupby("t", sort=False):
        cs = g["c"].to_numpy()
        r0 = find(int(cs[0]))
        for c in cs[1:]:
            r = find(int(c))
            if r != r0:
                parent[r] = r0
    roots = np.array([find(i) for i in range(n)])
    _, labels = np.unique(roots, return_inverse=True)
    return labels.astype(np.int32)


# ---------------------------------------------------------------------------------------------
# 價格、市場指數
# ---------------------------------------------------------------------------------------------


def asset_table(ai: pd.DataFrame, tx_isins, cp_isins) -> tuple[list[str], np.ndarray]:
    """ISIN 清單（排序）與類別代碼（0 股票、1 基金、2 債券）。資產表同一檔有多列，取最新一列。"""
    a = ai.sort_values("timestamp").groupby("ISIN").tail(1).set_index("ISIN")["assetCategory"].map(CATEGORY_CODE)
    isins = sorted(set(a.index) | set(tx_isins) | set(cp_isins))
    cat = a.reindex(isins)
    missing = cat.index[cat.isna()]
    if len(set(missing) & set(tx_isins)):
        raise ValueError("有交易的 ISIN 不在資產表")
    return isins, cat.fillna(-1).to_numpy(np.int8)  # 只有價格、沒交易也不在資產表的 ISIN：類別 −1


def weekly_price_table(cp: pd.DataFrame, isins: list[str], n_weeks: int, cfg: Config) -> np.ndarray:
    """(ISIN 數, 週數) 的價格矩陣：週日（含）以前最後一個收盤價；超過 cfg.stale_days 天沒新價格 → NaN。"""
    px = cp.pivot_table(index="date", columns="ISIN", values="closePrice", aggfunc="last")
    days = pd.date_range(cfg.start, week_end(n_weeks - 1, cfg.start)[0], freq="D")
    px = px.reindex(px.index.union(days)).sort_index().ffill(limit=cfg.stale_days).reindex(days)
    px = px.reindex(columns=isins)
    sundays = week_end(np.arange(n_weeks), cfg.start)
    return px.loc[sundays].to_numpy(np.float32).T.copy()


def market_index(cp: pd.DataFrame, stocks: set[str], max_abs_return: float = 0.5) -> pd.Series:
    """全部股票的等權重指數：各檔日報酬（連續兩個有價格的日子）取平均，|報酬| > 50% 視為資料錯誤而排除；第一天 = 100。
    （與 behavior_profile_far.build_market_index 相同的規則。）"""
    px = cp[cp["ISIN"].isin(stocks)].pivot_table(index="date", columns="ISIN", values="closePrice").sort_index()
    ret = px.pct_change(fill_method=None)
    ret = ret.where(ret.abs() <= max_abs_return)
    daily = ret.mean(axis=1, skipna=True).fillna(0.0)
    return 100.0 * (1.0 + daily).cumprod()


def market_features(cp: pd.DataFrame, stocks: set[str], n_weeks: int, cfg: Config) -> pd.DataFrame:
    """每週（編號 0 起）的市場特徵：1 週報酬、4 週報酬（指數水準取週日以前最後一個交易日）、近 28 天日報酬標準差。"""
    idx = market_index(cp, stocks)
    days = pd.date_range(cfg.start - pd.Timedelta(days=7), week_end(n_weeks - 1, cfg.start)[0], freq="D")
    level = idx.reindex(idx.index.union(days)).sort_index().ffill().reindex(days)
    ret = idx.pct_change().reindex(days)  # 交易日以外是 NaN
    vol = ret.rolling(28, min_periods=5).std()
    sundays = week_end(np.arange(-1, n_weeks), cfg.start)  # 含第 -1 週，算第 0 週的 1 週報酬
    lv = level.loc[sundays].to_numpy()  # lv[j] = 第 j−1 週週日的指數水準
    r4 = np.full(n_weeks, np.nan)
    if n_weeks > 3:
        r4[3:] = lv[4:] / lv[: n_weeks - 3] - 1.0  # 第 w 週週日 ÷ 第 w−4 週週日
    out = pd.DataFrame({"idx_ret_1w": lv[1:] / lv[:-1] - 1.0, "idx_ret_4w": r4, "idx_vol_4w": vol.loc[sundays[1:]].to_numpy()})
    return out


# ---------------------------------------------------------------------------------------------
# 持倉重建
# ---------------------------------------------------------------------------------------------


def reconstruct_positions(agg: pd.DataFrame) -> pd.DataFrame:
    """逐筆（客戶, ISIN, 日期, 方向）訂單 → 每筆之後的部位狀態。agg 欄位：cid、isin、week、side（1 買、0 賣）、units、value、is_open。

    平均成本法；同日先賣後買；賣出量超過持有量就截到 0；價格 = 金額 ÷ 單位數。回傳每個 (cid, isin, week) 最後一筆之後的狀態：
    units、avg_cost、cost_open（部位從未有過行為買進 = 成本是期初價）、open_week（這段持有開始的週）。
    """
    agg = agg.sort_values(["cid", "isin", "date", "side"], kind="stable")  # side 0（賣）排在 1（買）前面
    cid, isin, week = agg["cid"].to_numpy(), agg["isin"].to_numpy(), agg["week"].to_numpy()
    side, units, value, is_open = agg["side"].to_numpy(), agg["units"].to_numpy(float), agg["value"].to_numpy(float), agg["is_open"].to_numpy(bool)
    n = len(agg)
    o_units, o_avg, o_beh, o_ow = np.zeros(n), np.zeros(n), np.zeros(n, bool), np.zeros(n, np.int32)
    pc, pi = -1, -1
    u = avg = 0.0
    beh = False
    ow = 0
    for i in range(n):
        if cid[i] != pc or isin[i] != pi:
            pc, pi = cid[i], isin[i]
            u = avg = 0.0
            beh = False
            ow = 0
        if units[i] > 0 and math.isfinite(value[i]):
            price = value[i] / units[i]
            if side[i] == 1:
                if u <= UNIT_EPS:
                    u, avg, ow, beh = 0.0, 0.0, int(week[i]), False
                avg = (avg * u + price * units[i]) / (u + units[i])
                u += units[i]
                beh = beh or not is_open[i]
            elif u > UNIT_EPS:
                left = u - units[i]
                u = left if left > UNIT_EPS * max(1.0, u) else 0.0
        o_units[i], o_avg[i], o_beh[i], o_ow[i] = u, avg, beh, ow
    st = pd.DataFrame({"cid": cid, "isin": isin, "week": week, "units": o_units, "avg_cost": o_avg, "cost_open": ~o_beh, "open_week": o_ow})
    return st.groupby(["cid", "isin", "week"], sort=False).tail(1).reset_index(drop=True)  # 每週取最後一筆


def expand_positions(states: pd.DataFrame, last_origin: int) -> pd.DataFrame:
    """部位狀態（事件）→ 每個持有中的週末一列（週 ≤ last_origin）。狀態沿用到下一次事件前一週。"""
    s = states.sort_values(["cid", "isin", "week"], kind="stable").reset_index(drop=True)
    same_next = (s["cid"].shift(-1) == s["cid"]) & (s["isin"].shift(-1) == s["isin"])
    next_week = np.where(same_next, s["week"].shift(-1).fillna(0).to_numpy(), last_origin + 1).astype(np.int64)
    end = np.minimum(next_week - 1, last_origin)
    length = np.where((s["units"].to_numpy() > UNIT_EPS) & (s["week"].to_numpy() <= last_origin), end - s["week"].to_numpy() + 1, 0)
    length = np.maximum(length, 0)
    rep = np.repeat(np.arange(len(s)), length)
    offs = np.arange(len(rep)) - np.repeat(np.cumsum(length) - length, length)
    out = s.iloc[rep][["cid", "isin", "units", "avg_cost", "cost_open", "open_week"]].reset_index(drop=True)
    out["week"] = (s["week"].to_numpy()[rep] + offs).astype(np.int16)
    return out


# ---------------------------------------------------------------------------------------------
# KYC
# ---------------------------------------------------------------------------------------------


def _norm_level(x: str) -> tuple[str | None, bool]:
    """'Predicted_Balanced' → ('Balanced', True)；'Not_Available' → (None, False)。"""
    if not isinstance(x, str) or x == "Not_Available":
        return None, False
    pred = x.startswith("Predicted_")
    return (x[len("Predicted_"):] if pred else x), pred


def _norm_cap(x: str) -> tuple[str | None, bool]:
    base, pred = _norm_level(x)
    if base is None:
        return None, pred
    return base.replace("CAP_", "").replace("_", ""), pred


def encode_kyc(ci: pd.DataFrame) -> pd.DataFrame:
    """KYC 列 → 數值編碼。風險、能力：0 到 3，Predicted_* 同編碼並標 pred；Not_Available → NaN 並標 na。"""
    out = ci[["cid", "timestamp", "lastQuestionnaireDate"]].copy()
    out["kyc_type"] = ci["customerType"].map(TYPE_CODE).astype(float)
    risk = ci["riskLevel"].map(_norm_level)
    cap = ci["investmentCapacity"].map(_norm_cap)
    out["kyc_risk"] = [RISK_CODE.get(b, np.nan) if b is not None else np.nan for b, _ in risk]
    out["kyc_risk_pred"] = [float(p) for _, p in risk]
    out["kyc_risk_na"] = [float(b is None) for b, _ in risk]
    out["kyc_cap"] = [CAP_CODE.get(b, np.nan) if b is not None else np.nan for b, _ in cap]
    out["kyc_cap_pred"] = [float(p) for _, p in cap]
    out["kyc_cap_na"] = [float(b is None) for b, _ in cap]
    return out


def kyc_as_of(rows: pd.DataFrame, ci_enc: pd.DataFrame) -> pd.DataFrame:
    """每個面板列取「週日（含）以前最新的 KYC 列」；沒有就取最早的一列（kyc_fallback = 1）。
    rows 需要 cid、week_end。kyc_clean = 沒有 fallback 且問卷日期 ≤ 週日。回傳與 rows 同索引的欄位。"""
    cols = ["kyc_type", "kyc_risk", "kyc_risk_pred", "kyc_risk_na", "kyc_cap", "kyc_cap_pred", "kyc_cap_na"]
    right = ci_enc.assign(timestamp=pd.to_datetime(ci_enc["timestamp"]).astype("datetime64[ns]"),
                          qdate=pd.to_datetime(ci_enc["lastQuestionnaireDate"], errors="coerce").astype("datetime64[ns]"))
    right = right.sort_values("timestamp", kind="stable")
    left = pd.DataFrame({"cid": rows["cid"].to_numpy(), "we": pd.to_datetime(rows["week_end"]).astype("datetime64[ns]")})
    left["_pos"] = np.arange(len(left))
    left = left.sort_values("we", kind="stable")
    m = pd.merge_asof(left, right[["cid", "timestamp", "qdate", *cols]], left_on="we", right_on="timestamp", by="cid", direction="backward")
    m = m.sort_values("_pos").reset_index(drop=True)
    fallback = m["timestamp"].isna().to_numpy()
    if fallback.any():
        first = right.groupby("cid", sort=False).head(1).set_index("cid")
        miss = m.loc[fallback, "cid"]
        for c in [*cols, "qdate"]:
            m.loc[fallback, c] = first[c].reindex(miss).to_numpy()
    nokyc = m["kyc_risk_na"].isna().to_numpy()  # 完全沒有 KYC 列的客戶：視為缺值
    m.loc[nokyc, ["kyc_risk_na", "kyc_cap_na", "kyc_risk_pred", "kyc_cap_pred"]] = [1.0, 1.0, 0.0, 0.0]
    out = m[cols].astype(np.float32)
    out["kyc_fallback"] = fallback.astype(np.int8)
    q_ok = (m["qdate"] <= m["we"]).to_numpy()
    out["kyc_clean"] = ((~fallback) & q_ok).astype(np.int8)
    out.index = rows.index
    return out


# ---------------------------------------------------------------------------------------------
# 面板
# ---------------------------------------------------------------------------------------------


@dataclass
class PanelData:
    panel: pd.DataFrame
    positions: pd.DataFrame
    customers: pd.DataFrame  # 含真實客戶 ID（只存本機，不進 git）
    meta: dict[str, Any] = field(default_factory=dict)


def _dense(cid: np.ndarray, week: np.ndarray, n_cust: int, n_weeks: int, weights: np.ndarray | None = None) -> np.ndarray:
    """(客戶, 週) 稠密矩陣：落在同格的筆數（或權重和）。"""
    flat = cid.astype(np.int64) * n_weeks + week
    return np.bincount(flat, weights=weights, minlength=n_cust * n_weeks).reshape(n_cust, n_weeks)


def _cumsum(mat: np.ndarray) -> np.ndarray:
    """前綴和，cs[:, k] = 第 0 到 k−1 週的和（多一個前導 0 欄）。"""
    cs = np.zeros((mat.shape[0], mat.shape[1] + 1))
    np.cumsum(mat, axis=1, out=cs[:, 1:])
    return cs


def _window(cs: np.ndarray, cid: np.ndarray, t: np.ndarray, k: int) -> np.ndarray:
    """第 (t−k, t] 週的和（t 週含，不足 k 週就從第 0 週起）。"""
    return cs[cid, t + 1] - cs[cid, np.maximum(t + 1 - k, 0)]


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.full(num.shape, np.nan, dtype=np.float32)
    np.divide(num, den, out=out, where=den > 0)
    return out


def build_panel(tx: pd.DataFrame, ci: pd.DataFrame, ai: pd.DataFrame, cp: pd.DataFrame, cfg: Config = Config(), data_end: pd.Timestamp | None = None) -> PanelData:
    """原始四張表（日期欄叫 date／timestamp，已轉 datetime）→ 面板、持倉表、客戶表與 meta。"""
    t0 = time.time()
    data_end = data_end or tx["date"].max()
    L = last_full_week(data_end, cfg.start)  # 最後完整週
    W = L + 1  # 週數 0..L（週 L 只當目標與特徵來源，面板原點最大是 L−1）

    tx = tx.copy()
    tx["date"] = pd.to_datetime(tx["date"]).dt.normalize()
    tx["week"] = week_of(tx["date"], cfg.start)
    n_partial = int((tx["week"] > L).sum())
    n_open_rows = int((tx["date"] == cfg.open_date).sum())
    if (tx["week"] < 0).any():
        raise ValueError("有交易早於 start")
    tx = tx[tx["week"] <= L].copy()
    tx["is_open"] = tx["date"] == cfg.open_date
    tx["side"] = (tx["transactionType"] == "Buy").astype(np.int8)

    customers = pd.DataFrame({"customerID": np.sort(tx["customerID"].unique())})
    customers["cid"] = np.arange(len(customers), dtype=np.int32)
    cmap = pd.Series(customers["cid"].to_numpy(), index=customers["customerID"])
    tx["cid"] = tx["customerID"].map(cmap).to_numpy()
    C = len(customers)

    isins, cat_of = asset_table(ai, tx["ISIN"].unique(), cp["ISIN"].unique())
    imap = pd.Series(np.arange(len(isins)), index=isins)
    tx["isin"] = tx["ISIN"].map(imap).to_numpy().astype(np.int32)
    tx["cat"] = cat_of[tx["isin"].to_numpy()]
    tx["ch"] = tx["channel"].map(CHANNEL_CODE).fillna(2).astype(np.int8)  # 未知通路歸分行（資料中沒有）

    # 群
    tid_codes, _ = pd.factorize(tx["transactionID"])
    customers["cluster"] = find_clusters(tx["cid"].to_numpy(), tid_codes, C)
    first_week = tx.groupby("cid")["week"].min().reindex(customers["cid"]).to_numpy()  # 含期初載入
    first_date = tx.groupby("cid")["date"].min().reindex(customers["cid"]).to_numpy()
    opening_start = (first_date == np.datetime64(cfg.open_date)).astype(np.int8)
    customers["entry_week"] = first_week.astype(np.int16)
    customers["opening_start"] = opening_start

    # ---- 行為矩陣（不含期初載入）----
    b = tx[~tx["is_open"]]
    bc, bw = b["cid"].to_numpy(), b["week"].to_numpy()
    n_tx = _dense(bc, bw, C, W)
    n_buy = _dense(bc, bw, C, W, (b["side"] == 1).to_numpy(float))
    n_sell = n_tx - n_buy
    act = (n_tx > 0).astype(float)
    cs_tx, cs_buy, cs_act = _cumsum(n_tx), _cumsum(n_buy), _cumsum(act)
    cs_bo, cs_so, cs_both = _cumsum(((n_buy > 0) & (n_sell == 0)).astype(float)), _cumsum(((n_sell > 0) & (n_buy == 0)).astype(float)), _cumsum(((n_buy > 0) & (n_sell > 0)).astype(float))
    last_trade = np.maximum.accumulate(np.where(n_tx > 0, np.arange(W)[None, :], -1), axis=1)
    val = b["totalValue"].to_numpy(float)
    bv = [_dense(bc, bw, C, W, np.where((b["cat"] == k) & (b["side"] == 1), val, 0.0)) for k in range(3)]
    tv = [_cumsum(_dense(bc, bw, C, W, np.where(b["cat"] == k, val, 0.0))) for k in range(3)]
    ch = [_cumsum(_dense(bc, bw, C, W, (b["ch"] == k).to_numpy(float))) for k in range(3)]
    cs_bv = [_cumsum(m) for m in bv]

    # ---- 持倉 ----
    agg = tx.groupby(["cid", "isin", "date", "side"], sort=False).agg(week=("week", "first"), units=("units", "sum"), value=("totalValue", "sum"), is_open=("is_open", "first")).reset_index()
    states = reconstruct_positions(agg)
    pos = expand_positions(states, L - 1)
    price = weekly_price_table(cp, isins, W, cfg)
    pos["price"] = price[pos["isin"].to_numpy(), pos["week"].to_numpy()]
    priced = np.isfinite(pos["price"].to_numpy())
    pos["ret"] = np.where(priced, pos["price"] / pos["avg_cost"] - 1.0, np.nan).astype(np.float32)
    mark = np.where(priced, pos["price"].to_numpy(), pos["avg_cost"].to_numpy())
    pos["value"] = (pos["units"].to_numpy() * mark).astype(np.float64)
    pos["cat"] = cat_of[pos["isin"].to_numpy()]
    pos["age_wk"] = (pos["week"].to_numpy().astype(np.int32) - pos["open_week"].to_numpy()).astype(np.int16)
    pc, pw = pos["cid"].to_numpy(), pos["week"].to_numpy().astype(np.int64)
    ret = pos["ret"].to_numpy()
    pnl = np.where(priced, pos["units"].to_numpy() * (pos["price"].to_numpy() - pos["avg_cost"].to_numpy()), 0.0)
    cost = np.where(priced, pos["units"].to_numpy() * pos["avg_cost"].to_numpy(), 0.0)
    h_n = _dense(pc, pw, C, W)
    h_val = _dense(pc, pw, C, W, pos["value"].to_numpy())
    h_pnl, h_cost = _dense(pc, pw, C, W, pnl), _dense(pc, pw, C, W, cost)
    h_priced = _dense(pc, pw, C, W, priced.astype(float))
    h_loss = _dense(pc, pw, C, W, (priced & (ret <= cfg.loss_thr)).astype(float))
    h_gain = _dense(pc, pw, C, W, (priced & (ret >= cfg.gain_thr)).astype(float))
    h_open = _dense(pc, pw, C, W, pos["cost_open"].to_numpy(float))

    # T3 目標：t+1 到 t+4 週內有沒有賣出同客戶同 ISIN（行為賣單）
    nI = len(isins)
    sells = b[b["side"] == 0]
    skeys = np.unique((sells["cid"].to_numpy(np.int64) * nI + sells["isin"].to_numpy()) * W + sells["week"].to_numpy())
    q = (pos["cid"].to_numpy(np.int64) * nI + pos["isin"].to_numpy()) * W + pw
    i = np.searchsorted(skeys, q + 1)
    hit = (i < len(skeys)) & (skeys[np.minimum(i, len(skeys) - 1)] <= q + 4)
    pos["y_sell4"] = np.where(pw + 4 <= L, hit, False).astype(np.int8)
    pos["split4"] = window_split(pw + 1, pw + 4, cfg, L)
    pos = pos.astype({"cid": np.int32, "isin": np.int16, "units": np.float32, "avg_cost": np.float32, "price": np.float32, "value": np.float32,
                      "cat": np.int8, "cost_open": np.int8, "open_week": np.int16})

    # ---- 面板列 ----
    last_origin = L - 1
    n_rows = np.maximum(last_origin - first_week + 1, 0).astype(np.int64)
    cid_r = np.repeat(customers["cid"].to_numpy(), n_rows)
    start_idx = np.cumsum(n_rows) - n_rows
    t = (np.repeat(first_week, n_rows) + np.arange(n_rows.sum()) - np.repeat(start_idx, n_rows)).astype(np.int64)
    entry_r = first_week[cid_r]
    panel = pd.DataFrame({"cid": cid_r.astype(np.int32), "cluster": customers["cluster"].to_numpy()[cid_r], "week": t.astype(np.int16)})
    panel["week_end"] = week_end(t, cfg.start)

    lt = last_trade[cid_r, t]
    panel["ever_traded"] = (lt >= 0).astype(np.int8)
    panel["weeks_since_last"] = np.where(lt >= 0, t - lt, t + 1).astype(np.float32)
    for k in (1, 4, 13, 52):
        panel[f"n_tx_{k}w"] = _window(cs_tx, cid_r, t, k).astype(np.float32)
    for k in (4, 13, 52):
        panel[f"act_wk_{k}w"] = _window(cs_act, cid_r, t, k).astype(np.float32)
    panel["tenure_wk"] = (t - entry_r).astype(np.float32)
    panel["opening_start"] = opening_start[cid_r]
    tx_all = cs_tx[cid_r, t + 1]
    panel["buy_share_all"] = _ratio(cs_buy[cid_r, t + 1], tx_all)
    panel["buy_share_13w"] = _ratio(_window(cs_buy, cid_r, t, 13), _window(cs_tx, cid_r, t, 13))
    tv_all = [m[cid_r, t + 1] for m in tv]
    tv_sum = tv_all[0] + tv_all[1] + tv_all[2]
    for k, name in enumerate(CATEGORY_NAME):
        panel[f"cat_{name}"] = _ratio(tv_all[k], tv_sum)
    for k, name in enumerate(("internet", "phone", "branch")):
        panel[f"ch_{name}"] = _ratio(ch[k][cid_r, t + 1], tx_all)
    panel["n_pos"] = h_n[cid_r, t].astype(np.float32)
    panel["hold_value_log"] = np.log1p(h_val[cid_r, t]).astype(np.float32)
    panel["unreal_pct"] = _ratio(h_pnl[cid_r, t], h_cost[cid_r, t])
    panel["share_loss10"] = _ratio(h_loss[cid_r, t], h_priced[cid_r, t])
    panel["share_gain10"] = _ratio(h_gain[cid_r, t], h_priced[cid_r, t])
    panel["share_open_cost"] = _ratio(h_open[cid_r, t], h_n[cid_r, t])

    mkt = market_features(cp, {isins[j] for j in range(nI) if cat_of[j] == 0}, W, cfg)
    for c in MARKET_FEATURES:
        panel[c] = mkt[c].to_numpy(np.float32)[t]

    kyc = kyc_as_of(panel[["cid", "week_end"]], encode_kyc(ci.assign(cid=ci["customerID"].map(cmap)).dropna(subset=["cid"]).astype({"cid": np.int32})))
    panel = pd.concat([panel, kyc], axis=1)

    panel["own_n"] = (t - entry_r).astype(np.float32)
    panel["own_k"] = (cs_act[cid_r, t + 1] - cs_act[cid_r, entry_r + 1]).astype(np.float32)
    panel["cum_buyonly"] = cs_bo[cid_r, t + 1].astype(np.float32)
    panel["cum_sellonly"] = cs_so[cid_r, t + 1].astype(np.float32)
    panel["cum_both"] = cs_both[cid_r, t + 1].astype(np.float32)
    for k, name in enumerate(CATEGORY_NAME):
        panel[f"cum_bv_{name}"] = cs_bv[k][cid_r, t + 1].astype(np.float32)

    # 目標（t+1 週）
    nb1, ns1 = n_buy[cid_r, t + 1], n_sell[cid_r, t + 1]
    panel["y_trade"] = ((nb1 + ns1) > 0).astype(np.int8)
    panel["y_class"] = np.where(nb1 + ns1 == 0, -1, np.where(ns1 == 0, 0, np.where(nb1 == 0, 1, 2))).astype(np.int8)
    for k, name in enumerate(CATEGORY_NAME):
        panel[f"bv_next_{name}"] = bv[k][cid_r, t + 1].astype(np.float32)
    panel["split1"] = window_split(t + 1, t + 1, cfg, L)
    panel["split4"] = window_split(t + 1, t + 4, cfg, L)

    ordered = ["cid", "cluster", "week", "week_end", *BEHAVIOUR_FEATURES, *MARKET_FEATURES, *KYC_FEATURES, "kyc_fallback", "kyc_clean", *OWN_HISTORY, *TARGETS]
    panel = panel[ordered]

    meta = panel_meta(panel, pos, customers, cfg, L, n_partial, n_open_rows, mkt, price, time.time() - t0)
    return PanelData(panel, pos, customers, meta)


def panel_meta(panel: pd.DataFrame, pos: pd.DataFrame, customers: pd.DataFrame, cfg: Config, L: int, n_partial: int, n_open_rows: int,
               mkt: pd.DataFrame, price: np.ndarray, seconds: float) -> dict[str, Any]:
    """面板摘要（只有彙總，沒有客戶 ID）。"""
    rate = lambda m: float(panel.loc[m, "y_trade"].mean()) if m.any() else None  # noqa: E731
    by_split = {SPLIT_NAMES[s]: {"rows": int((panel["split1"] == s).sum()), "customers": int(panel.loc[panel["split1"] == s, "cid"].nunique()),
                                 "positive_rate": rate(panel["split1"] == s)} for s in (0, 1, 2, -1)}
    test = panel["split1"] == 2
    p_ok = pos["split4"] >= 0
    return {
        "week_definition": "週一到週日；第 0 週 = " + str(cfg.start.date()) + " 起的七天",
        "last_full_week": {"index": L, "monday": str(week_start([L], cfg.start)[0].date()), "sunday": str(week_end([L], cfg.start)[0].date())},
        "transactions_in_partial_last_week_dropped": n_partial,
        "opening_day": {"date": str(cfg.open_date.date()), "rows": n_open_rows, "customers_starting_there": int(customers["opening_start"].sum())},
        "customers_in_data": int(len(customers)), "clusters": int(customers["cluster"].nunique()),
        "clusters_with_more_than_one_customer": int((customers.groupby("cluster").size() > 1).sum()),
        "customers_in_clusters_of_2plus": int((customers.groupby("cluster")["cid"].transform("size") > 1).sum()),
        "panel_rows": int(len(panel)), "panel_customers": int(panel["cid"].nunique()), "positive_rate_all": float(panel["y_trade"].mean()),
        "by_split_t1": by_split,
        "kyc": {"fallback_rate_all_rows": float(panel["kyc_fallback"].mean()), "fallback_rate_test_rows": float(panel.loc[test, "kyc_fallback"].mean()) if test.any() else None,
                "clean_rate_all_rows": float(panel["kyc_clean"].mean()), "clean_rate_test_rows": float(panel.loc[test, "kyc_clean"].mean()) if test.any() else None,
                "risk_predicted_rate": float(panel["kyc_risk_pred"].mean()), "risk_na_rate": float(panel["kyc_risk_na"].mean()),
                "capacity_predicted_rate": float(panel["kyc_cap_pred"].mean()), "capacity_na_rate": float(panel["kyc_cap_na"].mean())},
        "positions": {"rows": int(len(pos)), "stale_or_missing_price_rate": float((~np.isfinite(pos["price"])).mean()), "cost_open_rate": float(pos["cost_open"].mean()),
                      "t3_rows_with_window": int(p_ok.sum()), "t3_sell4_rate": float(pos.loc[p_ok, "y_sell4"].mean()) if p_ok.any() else None},
        "market_index": {"weekly_ret_mean": float(np.nanmean(mkt["idx_ret_1w"])), "note": "等權重指數有上漲趨勢（見 weekly_ret_mean），絕對水準不當特徵"},
        "features": {"behaviour": BEHAVIOUR_FEATURES, "market": MARKET_FEATURES, "kyc": KYC_FEATURES, "own_history": OWN_HISTORY, "targets": TARGETS},
        "target_notes": {"y_trade": "t+1 週有沒有行為交易（不含期初載入）", "y_class": "t+1 週有交易者：0 僅買、1 僅賣、2 買賣皆有；沒交易 = −1",
                         "bv_next_*": "t+1 週買進金額（股票、基金、債券）", "split1/split4": "0 訓練、1 驗證、2 測試、−1 跨界或超出而丟棄（窗口 1 週 / 4 週）",
                         "y_sell4 (positions)": "t+1 到 t+4 週內有沒有賣出該部位"},
        "build_seconds": round(seconds, 1),
    }


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------


FULL_PANEL_MIN_CLUSTERS = 20_000  # 群數在這以上就當成真實的完整資料（合成資料與 quick 面板都遠小於此）


def holdout_fingerprint(ids) -> str:
    """保留群的指紋：排序後的群編號用逗號串起來取 sha256（configs/far_trans.lock.json 的 holdouts）。"""
    return hashlib.sha256(",".join(str(int(x)) for x in sorted(ids)).encode()).hexdigest()


def check_holdout(name: str, ids, n_clusters: int, lock_path: Path = LOCK_PATH) -> None:
    """保留群（phase1_holdout、dh）要和鎖定檔一致。

    - 群數和鎖定檔相同（完整面板）：比對指紋，不同就丟 ValueError。
    - 群數達到真實資料的規模、卻和鎖定檔不同：丟 ValueError。保留群一定要用面板的群抽
      （2026-11-22 發現 far_newasset.py 用客戶表的群抽 DH，和其他程式的 DH 只重疊 1,145／5,007 群）。
    - 群數很小（合成資料、quick 面板）：不核對。
    """
    if not lock_path.exists():
        return
    lock = json.loads(lock_path.read_text(encoding="utf-8")).get("holdouts", {})
    want_n = lock.get("panel_clusters")
    if not lock or want_n is None:
        return
    if n_clusters != want_n:
        if n_clusters >= FULL_PANEL_MIN_CLUSTERS:
            raise ValueError(f"{name}：用 {n_clusters} 個群抽保留群，但完整面板是 {want_n} 個群；保留群要用 panel.parquet 的群抽（docs/far-trans-data.md）")
        return
    want = lock.get(f"{name}_sha256")
    if want and holdout_fingerprint(ids) != want:
        raise ValueError(f"{name} 的保留群和 configs/far_trans.lock.json 不同：面板或抽樣方式變了，最後驗收的客戶會換掉（docs/far-trans-data.md）")


RAW_FILES = ("transactions.csv", "customer_information.csv", "asset_information.csv", "close_prices.csv")


def verify_raw(raw_dir: Path, lock_path: Path = LOCK_PATH, files: tuple[str, ...] = RAW_FILES) -> None:
    """核對原始檔的 sha256；和鎖定檔不同就丟 ValueError（資料版本不同，所有數字都會跟著變）。"""
    if not lock_path.exists():
        return
    expected = json.loads(lock_path.read_text(encoding="utf-8")).get("files", {})
    bad = []
    for name in files:
        want = expected.get(name)
        if want is None:
            continue
        got = hashlib.sha256((raw_dir / name).read_bytes()).hexdigest()
        if got != want:
            bad.append(f"{name}（預期 {want[:12]}…，實際 {got[:12]}…）")
    if bad:
        raise ValueError("FAR-Trans 原始檔和 configs/far_trans.lock.json 不符：" + "；".join(bad)
                         + "。確認下載版本（docs/far-trans-data.md）；確定要用別的版本時設 FAR_TRANS_SKIP_SHA=1 並另外記錄。")


def load_raw(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not (raw_dir / "transactions.csv").exists():
        raise FileNotFoundError(f"找不到 {raw_dir}（data/raw 不進 git；下載方式見 docs/far-trans-data.md）")
    if Path(raw_dir).resolve() == RAW_DIR.resolve() and os.environ.get("FAR_TRANS_SKIP_SHA") != "1":
        verify_raw(Path(raw_dir))
    tx = pd.read_csv(raw_dir / "transactions.csv", parse_dates=["timestamp"]).rename(columns={"timestamp": "date"})
    ci = pd.read_csv(raw_dir / "customer_information.csv", parse_dates=["timestamp", "lastQuestionnaireDate"])
    ai = pd.read_csv(raw_dir / "asset_information.csv", parse_dates=["timestamp"])
    cp = pd.read_csv(raw_dir / "close_prices.csv", parse_dates=["timestamp"]).rename(columns={"timestamp": "date"})
    return tx, ci, ai, cp


def subset_customers(tx: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    """--quick：隨機取一部分「群」的客戶（先連群再抽，群不被拆開）。"""
    ids = np.sort(tx["customerID"].unique())
    cid = pd.Series(np.arange(len(ids)), index=ids)[tx["customerID"]].to_numpy()
    lab = find_clusters(cid, pd.factorize(tx["transactionID"])[0], len(ids))
    rng = np.random.default_rng(seed)
    keep_clusters = rng.choice(lab.max() + 1, size=max(1, int((lab.max() + 1) * fraction)), replace=False)
    keep = ids[np.isin(lab, keep_clusters)]
    return tx[tx["customerID"].isin(keep)]


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows 管線預設不是 UTF-8
    ap = argparse.ArgumentParser(description="建 FAR-Trans 客戶 × 週面板（文件 docs/far-trans-model.md）")
    ap.add_argument("--raw-dir", default=str(RAW_DIR))
    ap.add_argument("--out-dir", default=None, help="預設 data/curated/far_trans（--quick 時是其下的 quick/）")
    ap.add_argument("--quick", action="store_true", help="只取 10%% 的群，輸出到 quick/（開發與冒煙測試用）")
    ap.add_argument("--meta", default=None, help="meta JSON 路徑（預設 docs/experiments/far_panel_meta.json；--quick 時不寫）")
    args = ap.parse_args()
    cfg = Config()
    tx, ci, ai, cp = load_raw(Path(args.raw_dir))
    out_dir = Path(args.out_dir) if args.out_dir else OUT_DIR / ("quick" if args.quick else "")
    if args.quick:
        tx = subset_customers(tx, 0.10, cfg.seed)
    data = build_panel(tx, ci, ai, cp, cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    data.panel.to_parquet(out_dir / "panel.parquet", index=False)
    data.positions.to_parquet(out_dir / "positions.parquet", index=False)
    data.customers.to_parquet(out_dir / "customers.parquet", index=False)  # 含真實客戶 ID，只存本機
    meta_path = Path(args.meta) if args.meta else (None if args.quick else META_PATH)
    if meta_path:
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(data.meta, ensure_ascii=False, indent=2), encoding="utf-8")
    m = data.meta
    print(f"面板 {m['panel_rows']:,} 列、{m['panel_customers']:,} 位客戶、正例率 {m['positive_rate_all']:.4f}；持倉表 {m['positions']['rows']:,} 列；{m['build_seconds']} 秒")
    for k, v in m["by_split_t1"].items():
        print(f"  {k}: {v}")
    print("  KYC：", m["kyc"])
    print(f"已寫入 {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

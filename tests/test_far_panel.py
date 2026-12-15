"""scripts/experiments/far_panel.py（FAR-Trans 客戶 × 週面板）：週的對齊、切分邊界、平均成本重建、不洩漏（動未來、特徵不變）、目標、群、KYC 的時間有效性、
期初載入、過時價格、市場特徵。全部用合成資料；只需要 numpy、pandas（不需要 sklearn、lightgbm、pyarrow）。
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))
import far_panel as fp  # noqa: E402

TS = pd.Timestamp
START = TS("2018-01-01")  # 週一
DATA_END = TS("2018-10-03")  # 週三：最後一週不完整，最後完整週是第 38 週（2018-09-24 到 09-30）
LAST_FULL = 38
CFG = fp.Config(train_end=TS("2018-05-31"), val_start=TS("2018-06-01"), val_end=TS("2018-07-31"), test_start=TS("2018-08-01"), test_end=DATA_END)
A, B, F, D = "GRS000000001", "GRB000000002", "GRF000000003", "GRS000000004"  # 股票、債券、基金、後來停止報價的股票
DAYS = pd.bdate_range("2018-01-01", DATA_END)


def px(isin: str, d: pd.Timestamp) -> float:
    k = (d - START).days
    return {A: 10.0 + 0.02 * k - (6.0 if d >= TS("2018-06-15") else 0.0), B: 100.0 + 0.01 * k, F: 5.0 + 0.01 * k, D: 8.0 + 0.01 * k}[isin]


def cp_frame() -> pd.DataFrame:
    rows = [(isin, d, px(isin, d)) for isin in (A, B, F, D) for d in DAYS if not (isin == D and d > TS("2018-03-01"))]
    return pd.DataFrame(rows, columns=["ISIN", "date", "closePrice"])


def ai_frame() -> pd.DataFrame:
    return pd.DataFrame({"ISIN": [A, B, F, D], "assetCategory": ["Stock", "Bond", "MTF", "Stock"], "timestamp": TS("2018-01-02")})


def trade(cust: str, isin: str, side: str, date: str, units: float, tid: int, channel: str = "Internet Banking") -> dict:
    d = TS(date)
    return {"customerID": cust, "ISIN": isin, "transactionID": tid, "transactionType": side, "date": d, "totalValue": units * px(isin, d), "units": units, "channel": channel}


def tx_frame() -> pd.DataFrame:
    rows = [
        trade("C1", A, "Buy", "2018-01-02", 10, 1, "Branch"),      # 期初載入
        trade("C1", A, "Buy", "2018-02-07", 10, 2),                # 第 5 週
        trade("C1", A, "Sell", "2018-03-14", 5, 3),                # 第 10 週
        trade("C1", F, "Buy", "2018-03-15", 20, 4, "Phone Banking"),  # 第 10 週
        trade("C1", A, "Sell", "2018-04-25", 4, 5),                # 第 16 週
        trade("C1", A, "Buy", "2018-08-08", 3, 6),                 # 第 31 週
        trade("C1", A, "Buy", "2018-10-02", 1, 7),                 # 第 39 週（不完整的最後一週）：丟棄
        trade("C2", B, "Buy", "2018-04-04", 5, 8),                 # 第 13 週：第一筆（不是期初）
        trade("C2", B, "Sell", "2018-05-02", 5, 9),                # 第 17 週
        trade("C2", A, "Buy", "2018-07-11", 7, 10),
        trade("C2", A, "Sell", "2018-08-01", 7, 11),
        trade("C3", D, "Buy", "2018-01-02", 10, 12, "Branch"),     # 只有期初載入
        trade("C4", F, "Buy", "2018-02-14", 3, 900),               # C4、C5 共用 900；C5、C6 共用 902
        trade("C5", F, "Buy", "2018-02-14", 3, 900),
        trade("C5", A, "Buy", "2018-03-07", 2, 902),
        trade("C6", A, "Buy", "2018-03-07", 2, 902),
        trade("C1", A, "Sell", "2018-06-14", 2, 15),               # 第 23 週：緊接在「不洩漏」測試的截止日之後
        trade("C2", F, "Buy", "2018-06-13", 4, 16),
        trade("C4", F, "Sell", "2018-09-05", 3, 13),
        trade("C6", A, "Sell", "2018-09-12", 2, 14),
    ]
    return pd.DataFrame(rows)


def ci_frame() -> pd.DataFrame:
    def row(c, ts, risk, cap, typ="Mass", q="2017-06-01"):
        return {"customerID": c, "customerType": typ, "riskLevel": risk, "investmentCapacity": cap, "lastQuestionnaireDate": TS(q), "timestamp": TS(ts)}
    return pd.DataFrame([
        row("C1", "2018-01-02", "Income", "CAP_LT_30K"),
        row("C1", "2018-05-10", "Balanced", "CAP_30K_80K", "Premium", "2018-05-10"),
        row("C2", "2018-06-01", "Predicted_Balanced", "Predicted_CAP_LT30K", "Mass", "2018-05-30"),
        row("C3", "2018-01-02", "Not_Available", "Not_Available", "Inactive"),
        row("C4", "2018-01-02", "Aggressive", "CAP_GT300K"),
        row("C5", "2018-01-02", "Aggressive", "CAP_80K_300K"),
        row("C6", "2018-01-02", "Conservative", "Predicted_GT300K"),
    ])


def build(tx=None, ci=None, cp=None):
    return fp.build_panel(tx_frame() if tx is None else tx, ci_frame() if ci is None else ci, ai_frame(), cp_frame() if cp is None else cp, CFG, DATA_END)


@pytest.fixture(scope="module")
def data() -> fp.PanelData:
    return build()


def rows_of(data: fp.PanelData, cust: str) -> pd.DataFrame:
    cid = int(data.customers.loc[data.customers["customerID"] == cust, "cid"].iloc[0])
    return data.panel[data.panel["cid"] == cid].set_index("week")


# ---- 週的對齊 ----------------------------------------------------------------------------------


def test_week_alignment():
    w = fp.week_of(pd.to_datetime(["2018-01-01", "2018-01-07", "2018-01-08", "2018-10-03"]), START)
    assert w.tolist() == [0, 0, 1, 39]
    assert fp.week_end([0, 38], START).tolist() == [TS("2018-01-07"), TS("2018-09-30")]
    assert fp.week_start([1], START)[0] == TS("2018-01-08")
    assert fp.last_full_week(DATA_END, START) == LAST_FULL  # 週三收尾 → 最後一週不完整
    assert fp.last_full_week(TS("2018-09-30"), START) == LAST_FULL  # 週日收尾 → 該週完整
    assert fp.last_full_week(TS("2022-11-30"), START) == 255  # 真實資料：2022-11-21 起的那週


def test_partial_last_week_dropped(data):
    assert data.meta["transactions_in_partial_last_week_dropped"] == 1
    assert data.meta["last_full_week"]["sunday"] == "2018-09-30"
    assert int(data.panel["week"].max()) == LAST_FULL - 1  # 原點最大是最後完整週的前一週（目標週要是完整週）


# ---- 切分邊界 ----------------------------------------------------------------------------------


def test_window_split_boundaries():
    def one(first, last=None):
        return int(fp.window_split(np.array([first]), np.array([first if last is None else last]), CFG, LAST_FULL)[0])
    w = lambda d: int(fp.week_of([TS(d)], START)[0])  # noqa: E731
    # 訓練：窗口結束日 ≤ 2018-05-31。5/21–5/27 在內；5/28–6/3 跨界 → 丟棄
    assert one(w("2018-05-21")) == 0
    assert one(w("2018-05-28")) == -1
    # 驗證：開始日 ≥ 6/1 → 第一個窗口是 6/4 起；結束日 ≤ 7/31 → 7/23–7/29 在內，7/30–8/5 跨界（跨驗證與測試）
    assert one(w("2018-06-04")) == 1
    assert one(w("2018-07-23")) == 1
    assert one(w("2018-07-30")) == -1
    # 測試：開始日 ≥ 8/1 → 第一個窗口 8/6 起；最後完整週（9/24–9/30）在內
    assert one(w("2018-08-06")) == 2
    assert one(LAST_FULL) == 2
    assert one(LAST_FULL + 1) == -1  # 不完整的最後一週
    # 4 週窗口：t+1..t+4 全部在內才算；跨過訓練與驗證界線 → 丟棄
    assert one(w("2018-05-07"), w("2018-05-28")) == -1
    assert one(w("2018-04-30"), w("2018-05-21")) == 0
    assert one(w("2018-09-03"), LAST_FULL) == 2
    assert one(w("2018-09-10"), LAST_FULL + 1) == -1


def test_panel_split_columns_consistent(data):
    p = data.panel
    t1 = p["week"].to_numpy().astype(int)
    s_start, s_end = fp.week_start(t1 + 1, START), fp.week_end(t1 + 1, START)
    assert (s_end[p["split1"] == 0] <= CFG.train_end).all()
    assert ((s_start[p["split1"] == 1] >= CFG.val_start) & (s_end[p["split1"] == 1] <= CFG.val_end)).all()
    assert ((s_start[p["split1"] == 2] >= CFG.test_start) & (s_end[p["split1"] == 2] <= CFG.test_end)).all()
    assert (p["split1"] != -1).sum() > 0 and set(p["split1"].unique()) == {-1, 0, 1, 2}
    # 邊界週：2018-05-28 起那週（t+1）跨界，原點是前一週
    cross = p[p["week"] == int(fp.week_of([TS("2018-05-28")], START)[0]) - 1]
    assert (cross["split1"] == -1).all()
    # 4 週窗口一定不比 1 週窗口鬆
    assert ((p["split4"] >= 0) <= (p["split1"] >= 0)).all()
    pos = data.positions
    pw = pos["week"].to_numpy().astype(int)
    assert (fp.week_end(pw + 4, START)[pos["split4"] == 0] <= CFG.train_end).all()
    assert (pos.loc[pos["week"] + 4 > LAST_FULL, "split4"] == -1).all()


# ---- 平均成本重建 ------------------------------------------------------------------------------


def _agg(rows):
    df = pd.DataFrame(rows, columns=["date", "side", "units", "value", "is_open"])
    df["cid"], df["isin"], df["date"] = 0, 0, pd.to_datetime(df["date"])
    df["week"] = fp.week_of(df["date"], START)
    return df


def test_average_cost_reconstruction():
    agg = _agg([
        ("2018-01-02", 1, 10, 100.0, True),    # 期初：10 單位 @ 10
        ("2018-02-07", 1, 10, 200.0, False),   # 10 @ 20 → 平均 15
        ("2018-03-14", 0, 5, 90.0, False),     # 賣 5：單位 15，平均不變
        ("2018-04-25", 0, 20, 400.0, False),   # 賣超過持有量 → 截到 0
        ("2018-05-02", 1, 4, 120.0, False),    # 重新買進 4 @ 30：新的一段，平均 30，成本是行為買進
    ])
    st = fp.reconstruct_positions(agg).set_index("week")
    assert st.loc[0, "units"] == 10 and st.loc[0, "avg_cost"] == pytest.approx(10.0) and bool(st.loc[0, "cost_open"])
    w5 = int(fp.week_of([TS("2018-02-07")], START)[0])
    assert st.loc[w5, "units"] == 20 and st.loc[w5, "avg_cost"] == pytest.approx(15.0) and not bool(st.loc[w5, "cost_open"])  # 有行為買進
    w10 = int(fp.week_of([TS("2018-03-14")], START)[0])
    assert st.loc[w10, "units"] == 15 and st.loc[w10, "avg_cost"] == pytest.approx(15.0)
    w16 = int(fp.week_of([TS("2018-04-25")], START)[0])
    assert st.loc[w16, "units"] == 0
    w18 = int(fp.week_of([TS("2018-05-02")], START)[0])
    assert st.loc[w18, "units"] == 4 and st.loc[w18, "avg_cost"] == pytest.approx(30.0) and st.loc[w18, "open_week"] == w18


def test_same_day_sell_before_buy():
    agg = _agg([("2018-01-02", 1, 10, 100.0, True), ("2018-02-07", 1, 10, 400.0, False), ("2018-02-07", 0, 10, 300.0, False)])
    agg.loc[2, "side"] = 0
    st = fp.reconstruct_positions(agg).set_index("week")
    # 同日先賣（用日初平均 10，賣 10 單位 → 剩 0）再買（10 @ 40）：平均成本 40
    assert st.loc[5, "units"] == 10 and st.loc[5, "avg_cost"] == pytest.approx(40.0)


def test_positions_table_matches_trades(data):
    pos = data.positions
    cid = int(data.customers.loc[data.customers["customerID"] == "C1", "cid"].iloc[0])
    isin = {k: i for i, k in enumerate(sorted([A, B, F, D]))}[A]
    a = pos[(pos["cid"] == cid) & (pos["isin"] == isin)].set_index("week")
    p0, p1 = px(A, TS("2018-01-02")), px(A, TS("2018-02-07"))
    assert a.loc[0, "units"] == 10 and a.loc[0, "avg_cost"] == pytest.approx(p0, rel=1e-5) and a.loc[0, "cost_open"] == 1
    assert a.loc[4, "units"] == 10  # 買進發生在第 5 週：第 4 週末還沒有
    assert a.loc[5, "units"] == 20 and a.loc[5, "avg_cost"] == pytest.approx((p0 + p1) / 2, rel=1e-5) and a.loc[5, "cost_open"] == 0
    assert a.loc[9, "units"] == 20 and a.loc[10, "units"] == 15 and a.loc[16, "units"] == 11  # 賣出發生當週就反映
    # 價格 = 週日（含）以前最後一個收盤價；報酬 = 價格 ÷ 平均成本 − 1
    sunday = fp.week_end([9], START)[0]
    last_close = px(A, pd.bdate_range(end=sunday, periods=1)[0])
    assert a.loc[9, "price"] == pytest.approx(last_close, rel=1e-5)
    assert a.loc[9, "ret"] == pytest.approx(last_close / ((p0 + p1) / 2) - 1.0, rel=1e-4)
    assert a.loc[9, "age_wk"] == 9 - 0  # 期初買進的那週起算
    # 2018-10-02（不完整的最後一週）的買進不在持倉表
    assert a.index.max() <= LAST_FULL - 1


def test_stale_price_gives_no_return(data):
    pos = data.positions
    cid = int(data.customers.loc[data.customers["customerID"] == "C3", "cid"].iloc[0])
    d = pos[pos["cid"] == cid].set_index("week")
    assert d.loc[4, "price"] == pytest.approx(px(D, TS("2018-02-02")), rel=1e-5)  # 第 4 週週日 2/4：用週五 2/2 的收盤價
    # 報價停在 3/1：第 11 週週日 3/25 距最後價格 24 天仍沿用；第 12 週週日 4/1 距 31 天 > 28 天 → 過時
    assert d.loc[11, "price"] == pytest.approx(px(D, TS("2018-03-01")), rel=1e-5) and np.isnan(d.loc[12, "price"])
    far = d.loc[30]
    assert np.isnan(far["price"]) and np.isnan(far["ret"])
    assert far["value"] == pytest.approx(far["units"] * far["avg_cost"], rel=1e-5)  # 價值改用成本
    row = rows_of(data, "C3").loc[30]
    assert np.isnan(row["unreal_pct"]) and row["n_pos"] == 1 and row["share_open_cost"] == 1


# ---- 期初載入 ----------------------------------------------------------------------------------


def test_opening_load_is_not_behaviour(data):
    r3 = rows_of(data, "C3")
    assert (r3["opening_start"] == 1).all() and (r3["ever_traded"] == 0).all()
    assert (r3[["n_tx_1w", "n_tx_4w", "n_tx_13w", "n_tx_52w", "act_wk_52w", "own_k"]] == 0).all().all()
    assert (r3["y_trade"] == 0).all()
    assert r3.index.min() == 0  # 期初客戶從第 0 週進入
    assert (r3["weeks_since_last"] == r3.index + 1).all()
    assert r3["buy_share_all"].isna().all() and r3["cat_stock"].isna().all()
    r1 = rows_of(data, "C1")
    assert r1.loc[0, "n_tx_1w"] == 0 and r1.loc[0, "ever_traded"] == 0  # 第 0 週只有期初載入
    assert r1.loc[5, "ever_traded"] == 1 and r1.loc[5, "n_tx_1w"] == 1
    assert r1.loc[4, "y_trade"] == 1  # 目標是第 5 週的買進
    assert r1.loc[0, "y_trade"] == 0  # 第 1 週沒有交易（期初那天不算）
    r2 = rows_of(data, "C2")
    assert (r2["opening_start"] == 0).all() and r2.index.min() == 13  # 第一筆交易所在週就是第一個原點
    assert (data.customers["opening_start"].to_numpy() == np.array([1, 0, 1, 0, 0, 0])).all()


# ---- 特徵：次數、近因、組合 --------------------------------------------------------------------


def test_behaviour_features_hand_computed(data):
    r = rows_of(data, "C1")
    # 第 10 週末：行為交易在第 5、10（賣 A、買 F 同一週，2 筆）週
    assert r.loc[10, "n_tx_1w"] == 2 and r.loc[10, "n_tx_4w"] == 2 and r.loc[10, "n_tx_13w"] == 3
    assert r.loc[10, "act_wk_13w"] == 2 and r.loc[10, "weeks_since_last"] == 0
    assert r.loc[12, "weeks_since_last"] == 2 and r.loc[12, "n_tx_1w"] == 0
    # 買進比例（不含期初）：第 5 週買 A、第 10 週賣 A 與買 F → 2 買 1 賣
    assert r.loc[10, "buy_share_all"] == pytest.approx(2 / 3)
    # 通路：網銀 2、電話 1、分行 0（分行那筆是期初）
    assert r.loc[10, "ch_internet"] == pytest.approx(2 / 3) and r.loc[10, "ch_phone"] == pytest.approx(1 / 3) and r.loc[10, "ch_branch"] == 0
    # 類別成交值（買 + 賣）：A 10×px + 5×px、F 20×px
    a_val = 10 * px(A, TS("2018-02-07")) + 5 * px(A, TS("2018-03-14"))
    f_val = 20 * px(F, TS("2018-03-15"))
    assert r.loc[10, "cat_stock"] == pytest.approx(a_val / (a_val + f_val), rel=1e-5) and r.loc[10, "cat_bond"] == 0
    # 持倉：A（單位 15）與 F（單位 20），2 檔
    assert r.loc[10, "n_pos"] == 2
    # 自己的歷史：進入週（第 0 週）之後到第 10 週有交易的週 = 第 5、10 週
    assert r.loc[10, "own_k"] == 2 and r.loc[10, "own_n"] == 10
    assert r.loc[10, "cum_buyonly"] == 1 and r.loc[10, "cum_both"] == 1 and r.loc[10, "cum_sellonly"] == 0
    assert r.loc[10, "tenure_wk"] == 10


# ---- 目標 --------------------------------------------------------------------------------------


def test_target_construction(data):
    r = rows_of(data, "C1")
    assert r.loc[9, "y_trade"] == 1 and r.loc[9, "y_class"] == 2  # 第 10 週：賣 A + 買 F → 買賣皆有
    assert r.loc[9, "bv_next_fund"] == pytest.approx(20 * px(F, TS("2018-03-15")), rel=1e-5) and r.loc[9, "bv_next_stock"] == 0
    assert r.loc[4, "y_class"] == 0 and r.loc[4, "bv_next_stock"] == pytest.approx(10 * px(A, TS("2018-02-07")), rel=1e-5)  # 第 5 週僅買
    assert r.loc[15, "y_class"] == 1 and r.loc[15, "bv_next_stock"] == 0  # 第 16 週僅賣
    assert r.loc[11, "y_trade"] == 0 and r.loc[11, "y_class"] == -1
    # 目標只看 t+1 週，與 t 週自己的交易無關：第 10 週有交易但第 11 週沒有
    assert r.loc[10, "n_tx_1w"] == 2 and r.loc[10, "y_trade"] == 0
    # 第 39 週（不完整）的買進不是任何目標
    assert r.loc[LAST_FULL - 1, "y_trade"] == 0


def test_position_sell_target(data):
    pos = data.positions
    cid = int(data.customers.loc[data.customers["customerID"] == "C1", "cid"].iloc[0])
    iA, iF = sorted([A, B, F, D]).index(A), sorted([A, B, F, D]).index(F)
    a = pos[(pos["cid"] == cid) & (pos["isin"] == iA)].set_index("week")
    assert a.loc[5, "y_sell4"] == 0  # 第 6 到 9 週沒有賣 A
    assert a.loc[6, "y_sell4"] == 1  # 第 7 到 10 週有賣 A（第 10 週）
    assert a.loc[9, "y_sell4"] == 1 and a.loc[10, "y_sell4"] == 0  # 第 11 到 14 週沒有賣；第 16 週的賣超出 4 週
    assert a.loc[12, "y_sell4"] == 1  # 第 13 到 16 週含第 16 週的賣
    f = pos[(pos["cid"] == cid) & (pos["isin"] == iF)].set_index("week")
    assert (f["y_sell4"] == 0).all()  # F 從沒賣過（賣 A 不算）
    assert (pos.loc[pos["week"] + 4 > LAST_FULL, "y_sell4"] == 0).all()


# ---- 不洩漏：動未來，過去的特徵不變 ------------------------------------------------------------


def test_no_lookahead_features_and_positions():
    cutoff = TS("2018-06-10")  # 第 22 週的週日
    full = build()
    tx, ci, cp = tx_frame(), ci_frame(), cp_frame()
    tx2 = tx[tx["date"] <= cutoff].copy()
    cp2 = cp.copy()
    cp2.loc[cp2["date"] > cutoff, "closePrice"] *= 7.0  # 把未來價格弄亂
    ci2 = ci[ci["timestamp"] <= cutoff].copy()
    cut = build(tx2, ci2, cp2)
    cols = [*fp.BEHAVIOUR_FEATURES, *fp.MARKET_FEATURES, *fp.KYC_FEATURES, "kyc_fallback", "kyc_clean", *fp.OWN_HISTORY]
    a = full.panel[full.panel["week_end"] <= cutoff].merge(full.customers[["cid", "customerID"]], on="cid")
    b = cut.panel[cut.panel["week_end"] <= cutoff].merge(cut.customers[["cid", "customerID"]], on="cid")
    m = a.merge(b, on=["customerID", "week"], suffixes=("_a", "_b"))
    assert len(m) == len(a) == len(b) and len(m) > 50
    for c in cols:
        assert np.allclose(m[f"{c}_a"].to_numpy(float), m[f"{c}_b"].to_numpy(float), equal_nan=True), c
    # 對照：目標確實不同（資料真的被動過）
    t_a = full.panel[full.panel["week_end"] > cutoff]
    t_b = cut.panel[cut.panel["week_end"] > cutoff]
    assert t_a["y_trade"].sum() > t_b["y_trade"].sum()
    # 持倉表：週日 ≤ cutoff 的列也一樣
    pa = full.positions[full.positions["week"] <= 22].merge(full.customers[["cid", "customerID"]], on="cid")
    pb = cut.positions[cut.positions["week"] <= 22].merge(cut.customers[["cid", "customerID"]], on="cid")
    pm = pa.merge(pb, on=["customerID", "isin", "week"], suffixes=("_a", "_b"))
    assert len(pm) == len(pa) == len(pb) and len(pm) > 20
    for c in ("units", "avg_cost", "price", "ret", "value", "cost_open", "open_week", "age_wk"):
        assert np.allclose(pm[f"{c}_a"].to_numpy(float), pm[f"{c}_b"].to_numpy(float), equal_nan=True), c


def test_features_do_not_use_current_or_future_targets(data):
    """第 t 週的特徵不含 t+1 週的交易：把某一列的目標週交易拿掉，該列特徵不變（上面的整體測試已涵蓋；這裡專看單一客戶的次數）。"""
    r = rows_of(data, "C1")
    # 第 5 週買進：第 4 週末的次數還是 0
    assert r.loc[4, "n_tx_1w"] == 0 and r.loc[4, "n_tx_52w"] == 0 and r.loc[4, "own_k"] == 0 and r.loc[4, "act_wk_52w"] == 0


# ---- 群 ----------------------------------------------------------------------------------------


def test_clusters_via_shared_transaction_ids(data):
    c = data.customers.set_index("customerID")["cluster"]
    assert c["C4"] == c["C5"] == c["C6"]  # C4–C5（900）、C5–C6（902）：傳遞連通
    assert len({c["C1"], c["C2"], c["C3"], c["C4"]}) == 4
    assert data.meta["clusters_with_more_than_one_customer"] == 1
    # 直接測 union-find
    lab = fp.find_clusters(np.array([0, 1, 1, 2, 3]), np.array([7, 7, 8, 8, 9]), 5)
    assert lab[0] == lab[1] == lab[2] and lab[3] != lab[0] and lab[4] != lab[0]
    assert lab.tolist()[:3] == [0, 0, 0]  # 依第一次出現編號
    assert (data.panel.groupby("cid")["cluster"].nunique() == 1).all()


# ---- KYC ---------------------------------------------------------------------------------------


def test_kyc_valid_at_week_end(data):
    r = rows_of(data, "C1")
    # 5/10 的列（Balanced、Premium）：第 18 週週日 5/13 ≥ 5/10 起生效；第 17 週（週日 5/6）仍是 Income
    assert r.loc[17, "kyc_risk"] == 1 and r.loc[17, "kyc_type"] == 0 and r.loc[17, "kyc_cap"] == 0
    assert r.loc[18, "kyc_risk"] == 2 and r.loc[18, "kyc_type"] == 1 and r.loc[18, "kyc_cap"] == 1
    assert (r.loc[:20, "kyc_fallback"] == 0).all()
    assert r.loc[17, "kyc_clean"] == 1 and r.loc[18, "kyc_clean"] == 1
    # C2：唯一一列是 6/1（第 21 週週日 6/3 起生效）；之前退而取最早的一列（= 同一列）並標 fallback
    r2 = rows_of(data, "C2")
    assert (r2.loc[:20, "kyc_fallback"] == 1).all() and (r2.loc[21:, "kyc_fallback"] == 0).all()
    assert (r2.loc[:20, "kyc_clean"] == 0).all() and (r2.loc[21:, "kyc_clean"] == 1).all()
    assert (r2["kyc_risk"] == 2).all() and (r2["kyc_risk_pred"] == 1).all() and (r2["kyc_cap"] == 0).all() and (r2["kyc_cap_pred"] == 1).all()
    # Not_Available → NaN 且旗標；Predicted_GT300K 編碼為 3
    r3 = rows_of(data, "C3")
    assert r3["kyc_risk"].isna().all() and (r3["kyc_risk_na"] == 1).all() and (r3["kyc_type"] == 4).all()
    assert (rows_of(data, "C6")["kyc_cap"] == 3).all() and (rows_of(data, "C6")["kyc_cap_pred"] == 1).all()
    assert 0 < data.meta["kyc"]["fallback_rate_all_rows"] < 1 and data.meta["kyc"]["fallback_rate_test_rows"] == 0


def test_kyc_clean_requires_questionnaire_not_after_week_end():
    ci = ci_frame()
    ci.loc[(ci["customerID"] == "C4"), "lastQuestionnaireDate"] = TS("2018-06-20")  # 問卷日期晚於 timestamp
    d = build(ci=ci)
    r = rows_of(d, "C4")
    w = int(fp.week_of([TS("2018-06-20")], START)[0])  # 第 24 週，週日 6/24
    assert (r.loc[:w - 1, "kyc_clean"] == 0).all() and (r.loc[w:, "kyc_clean"] == 1).all()
    assert (r["kyc_fallback"] == 0).all()


# ---- 市場特徵 ----------------------------------------------------------------------------------


def test_market_features_use_only_past_prices():
    cp = cp_frame()
    stocks = {A}  # 只有一檔股票：指數 = 該檔價格路徑
    mf = fp.market_features(cp, stocks, LAST_FULL + 1, CFG)
    sunday = lambda w: fp.week_end([w], START)[0]  # noqa: E731
    close = lambda d: px(A, pd.bdate_range(end=d, periods=1)[0])  # noqa: E731
    assert mf.loc[5, "idx_ret_1w"] == pytest.approx(close(sunday(5)) / close(sunday(4)) - 1.0, rel=1e-6)
    assert mf.loc[10, "idx_ret_4w"] == pytest.approx(close(sunday(10)) / close(sunday(6)) - 1.0, rel=1e-6)
    assert np.isnan(mf.loc[0, "idx_ret_1w"]) and np.isnan(mf.loc[2, "idx_ret_4w"])
    # 6/15 價格跳降（−6）：該週（第 23 週）的報酬大幅為負、波動變大
    assert mf.loc[23, "idx_ret_1w"] < -0.2 and mf.loc[23, "idx_vol_4w"] > mf.loc[20, "idx_vol_4w"]
    # 改動第 24 週以後的價格，第 23 週以前不變
    cp2 = cp.copy()
    cp2.loc[cp2["date"] > sunday(23), "closePrice"] *= 3.0
    mf2 = fp.market_features(cp2, stocks, LAST_FULL + 1, CFG)
    pd.testing.assert_frame_equal(mf.loc[:23], mf2.loc[:23])


# ---- 摘要 --------------------------------------------------------------------------------------


def test_meta_has_no_identifiers_and_counts_match(data):
    m = data.meta
    assert m["panel_rows"] == len(data.panel) and m["panel_customers"] == data.panel["cid"].nunique() == 6
    text = json.dumps(m, ensure_ascii=False)
    assert not any(f'"C{i}"' in text for i in range(1, 7))
    assert sum(v["rows"] for v in m["by_split_t1"].values()) == len(data.panel)
    # 每位客戶的面板列數 = 最後原點週 − 第一個原點週 + 1
    n = data.panel.groupby("cid").size()
    first = data.customers.set_index("cid")["entry_week"]
    assert ((LAST_FULL - 1 - first.loc[n.index] + 1) == n).all()


def test_verify_raw_accepts_matching_files_and_rejects_a_changed_one(tmp_path: Path) -> None:
    """原始檔的 sha256 和鎖定檔不同就要停下來：換了資料版本，所有數字都會跟著變。"""
    import hashlib

    (tmp_path / "transactions.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (tmp_path / "close_prices.csv").write_text("x\n", encoding="utf-8")
    lock = tmp_path / "lock.json"
    digest = {n: hashlib.sha256((tmp_path / n).read_bytes()).hexdigest() for n in ("transactions.csv", "close_prices.csv")}
    lock.write_text(json.dumps({"files": digest}), encoding="utf-8")
    fp.verify_raw(tmp_path, lock, ("transactions.csv", "close_prices.csv"))
    (tmp_path / "transactions.csv").write_text("a,b\n1,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="transactions.csv"):
        fp.verify_raw(tmp_path, lock, ("transactions.csv", "close_prices.csv"))
    fp.verify_raw(tmp_path, tmp_path / "missing.json")  # 沒有鎖定檔就不核對


def test_lock_file_lists_every_raw_file_that_load_raw_reads() -> None:
    lock = json.loads(fp.LOCK_PATH.read_text(encoding="utf-8"))
    assert set(fp.RAW_FILES) <= set(lock["files"])
    assert all(len(v) == 64 for v in lock["files"].values())

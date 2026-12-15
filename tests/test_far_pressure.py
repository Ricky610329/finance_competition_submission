"""scripts/experiments/far_pressure.py（FAR-Trans 部位壓力：事先登錄的假設空間研究）的測試。全部用合成資料，不連網、不讀真實資料。
涵蓋：價值函數與參考價的手算、ρ = 0 時 P 只依賴成本、λ = 1 且 α = 1 時 P = 市值加權的 x、EMA 只用持有期間且只用 ≤ t−1 的價格（對照逐筆暴力算）、高點／連續虧損週數、
因果性（改掉第 t 週之後的價格與交易，第 t 週的成分與壓力指數不變；端到端經過面板建構）、DH 與 2022 的範圍斷言、Y4／Y5 對暴力算、同週內切分位、判定函式的每個分支、
相對改善的 bootstrap、SVG 可解析且文字在畫布內；需要 torch 的：格點擬合在合成資料上還原已知的 (ρ, h) 與 λ、λ 撞邊界、經驗貝氏收縮（事件少的客戶接近 0、還原個人斜率的排序）、
H4 對沒出現在擬合列的客戶用零向量、固定種子在 CPU 上可重現、H3 的輸出歸零時等於 H0、牛頓法的邏輯迴歸。沒有 torch 時那些測試 importorskip。
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))
import far_calendar as fc  # noqa: E402
import far_joint as fj  # noqa: E402
import far_models as fm  # noqa: E402
import far_panel as fp  # noqa: E402
import far_pressure as pr  # noqa: E402

TS = pd.Timestamp
START = TS("2018-01-01")


# ---------------------------------------------------------------------------------------------
# 價值函數、參考價、壓力指數（手算）
# ---------------------------------------------------------------------------------------------


def test_value_function_by_hand():
    v = pr.value_fn(np.array([0.25, -0.25, 0.0, 1.0, -1.0]), lam=2.0, alpha=0.5)
    assert v == pytest.approx([0.5, -2.0 * 0.5, 0.0, 1.0, -2.0])  # 0.25^0.5 = 0.5；−λ·(0.25)^0.5 = −1.0
    assert pr.value_fn(np.array([0.3, -0.3]), 1.0, 1.0) == pytest.approx([0.3, -0.3])  # λ = 1、α = 1：恆等


def test_reference_price_and_x_by_hand():
    R = pr.reference_price(np.array([10.0]), np.array([12.0]), 0.25)
    assert R[0] == pytest.approx(10.5)  # (1 − 0.25)·10 + 0.25·12
    x = 11.55 / R - 1
    assert x[0] == pytest.approx(0.1)
    # q 形式（成本 ÷ 現價、EMA ÷ 現價）與價格形式一致
    xq = pr.x_from_q(np.array([10.0 / 11.55]), np.array([12.0 / 11.55]), 0.25)
    assert xq[0] == pytest.approx(0.1)
    assert pr.reference_price(np.array([10.0]), np.array([12.0]), 0.0)[0] == 10.0 and pr.reference_price(np.array([10.0]), np.array([12.0]), 1.0)[0] == 12.0


def test_x_is_clipped_above_and_never_below_minus_one():
    x = pr.x_from_q(np.array([0.01, 5.0]), np.array([0.01, 5.0]), 0.5)  # 價格是成本的 100 倍；價格是成本的 0.2 倍
    assert x[0] == pr.X_CLIP_HI and -1.0 <= x[1] < 0


def make_view(q_c, q_e13, share, u):
    q_c, q_e13, share, u = (np.asarray(a, float) for a in (q_c, q_e13, share, u))
    u = u.astype(int)
    n = int(u.max()) + 1
    q_e = {h: q_e13.copy() for h in pr.HALF_LIVES}
    return pr.PairView(n, u, q_c, q_e, share, np.ones(n, bool))


def test_rho_zero_pressure_depends_on_cost_only():
    rng = np.random.default_rng(0)
    q_c = rng.uniform(0.6, 1.5, 12)
    u = np.repeat(np.arange(4), 3)
    share = np.tile([0.5, 0.3, 0.2], 4)
    a = pr.pressure_P(make_view(q_c, rng.uniform(0.5, 2, 12), share, u), pr.Theta(0.0, 13, 0.7, 0.8))
    b = pr.pressure_P(make_view(q_c, rng.uniform(0.5, 2, 12), share, u), pr.Theta(0.0, 13, 0.7, 0.8))
    assert np.allclose(a, b)  # EMA 不同，ρ = 0 時 P 不變
    c = pr.pressure_P(make_view(q_c, rng.uniform(0.5, 2, 12), share, u), pr.Theta(0.5, 13, 0.7, 0.8))
    assert not np.allclose(a, c)


def test_lambda_one_alpha_one_gives_value_weighted_x():
    q_c = np.array([1.25, 0.8, 1.0, 0.5])  # 現價 ÷ 成本 = 0.8、1.25、1.0、2.0 → x = −0.2、0.25、0、1.0
    share = np.array([0.6, 0.4, 1.0, 1.0])
    view = make_view(q_c, q_c, share, [0, 0, 1, 2])
    P = pr.pressure_P(view, pr.Theta(0.0, 13, 1.0, 1.0))
    assert P == pytest.approx([0.6 * -0.2 + 0.4 * 0.25, 0.0, 1.0])
    Pw = pr.pressure_P(view, pr.Theta(0.0, 13, 1.0, 1.0, "worst"))
    assert Pw == pytest.approx([-0.2, 0.0, 1.0])  # 最差一檔
    Pl = pr.pressure_P(view, pr.Theta(0.0, 13, 2.0, 1.0))
    assert Pl[0] == pytest.approx(0.6 * -0.4 + 0.4 * 0.25)  # λ = 2：虧損那一檔的 v = −2 × 0.2


def test_pressure_is_nan_for_rows_without_holdings():
    view = pr.PairView(3, np.array([0, 2]), np.array([1.0, 1.0]), {h: np.array([1.0, 1.0]) for h in pr.HALF_LIVES}, np.array([1.0, 1.0]), np.array([True, False, True]))
    P = pr.pressure_P(view, pr.Theta(0.0, 4, 1.0, 1.0))
    assert np.isnan(P[1]) and np.isfinite(P[[0, 2]]).all()


# ---------------------------------------------------------------------------------------------
# 持倉列的成分：持有期間、高點、EMA、連續虧損週數（對照暴力算）
# ---------------------------------------------------------------------------------------------


def pos_frame(rows):
    """rows：(cid, isin, week, units, avg_cost, open_week, cost_open)。"""
    return pd.DataFrame(rows, columns=["cid", "isin", "week", "units", "avg_cost", "open_week", "cost_open"])


def brute_ema(price_col, ow, t, h):
    """第 ow 週到第 t−1 週（含）的指數加權平均，缺價的週略過；沒有 → NaN。"""
    num = den = 0.0
    for k in range(ow, t):
        p = price_col[k]
        if np.isfinite(p) and p > 0:
            w = 0.5 ** ((t - 1 - k) / h)
            num += w * p
            den += w
    return num / den if den > 0 else np.nan


def test_ema_uses_only_the_holding_period_and_only_past_prices():
    rng = np.random.default_rng(1)
    W = 40
    price = np.exp(np.cumsum(rng.normal(0, 0.05, (3, W)), axis=1)) * 10
    price[1, 12] = np.nan  # 中間缺一週
    price[2, :5] = np.nan  # 開頭缺價
    rows = [(0, 0, w, 10.0, 9.0, 6, 0) for w in range(6, 30)]          # 資產 0 從第 6 週持有到第 29 週
    rows += [(0, 1, w, 5.0, 8.0, 4, 0) for w in range(4, 20)]          # 資產 1，中間缺價
    rows += [(1, 2, w, 5.0, 8.0, 0, 1) for w in range(0, 35)]          # 資產 2：期初載入（open_week = 0），開頭缺價
    pairs = pr.build_pairs(pos_frame(rows), price, W, W - 1)
    for h in pr.HALF_LIVES:
        for i in range(len(pairs)):
            c, a, t = int(pairs.cid[i]), int(pairs.isin[i]), int(pairs.week[i])
            ow = {(0, 0): 6, (0, 1): 4, (1, 2): 0}[(c, a)]
            ema = brute_ema(price[a], ow, t, h)
            q_expected = (ema / price[a, t]) if np.isfinite(ema) else pairs.q_c[i]  # 沒有過去價格：退回成本
            assert pairs.q_e[h][i] == pytest.approx(q_expected, rel=1e-9)
    # 持有第一週沒有過去價格：q_e = q_c
    first = (pairs.age == 0)
    assert np.allclose(pairs.q_e[13][first], pairs.q_c[first])


def test_ema_ignores_prices_before_the_holding_started_and_after_t():
    W = 30
    base = np.full((1, W), 10.0)
    rows = [(0, 0, w, 1.0, 10.0, 10, 0) for w in range(10, 25)]
    p1 = pr.build_pairs(pos_frame(rows), base, W, W - 1)
    changed = base.copy()
    changed[0, :10] = 1000.0  # 持有之前的價格
    changed[0, 20:] = 0.01    # 之後的價格：第 t 週（t ≤ 19）的 EMA 不能受影響
    p2 = pr.build_pairs(pos_frame(rows), changed, W, W - 1)
    early = p2.week <= 19
    assert np.allclose(p1.q_e[13][np.isin(p1.week, p2.week[early])][: early.sum()], p2.q_e[13][early])
    # 只改持有之前的價格：全部不變
    c2 = base.copy()
    c2[0, :10] = 1000.0
    p3 = pr.build_pairs(pos_frame(rows), c2, W, W - 1)
    assert all(np.allclose(p1.q_e[h], p3.q_e[h]) for h in pr.HALF_LIVES)


def test_peak_streak_and_age_by_hand():
    W = 12
    price = np.array([[10, 12, 14, 11, 9, 9.5, 13, 8, 8, 8, 8, 8]], float)
    rows = [(0, 0, w, 1.0, 10.0, 0, 0) for w in range(0, 12)]
    p = pr.build_pairs(pos_frame(rows), price, W, W - 1)
    assert p.age.tolist() == list(range(12))
    peak = np.maximum.accumulate(price[0])
    assert p.r_peak == pytest.approx(np.clip(price[0] / peak - 1, -1, 0))
    # 現價 < 成本（10）的連續週數：週 0 = 10（不算）、1、2、3 = 否、4 = 是(9)、5 = 是(9.5)、6 = 否(13)、7..11 = 是
    assert p.streak.tolist() == [0, 0, 0, 0, 1, 2, 0, 1, 2, 3, 4, 5]
    assert p.r_cost == pytest.approx(np.clip(price[0] / 10 - 1, -1, 3))


def test_new_holding_after_selling_out_resets_peak_and_streak():
    W = 14
    price = np.array([[10, 20, 20, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6]], float)
    rows = [(0, 0, w, 1.0, 10.0, 0, 0) for w in range(0, 4)] + [(0, 0, w, 1.0, 6.0, 7, 0) for w in range(7, 14)]  # 第 4–6 週空手
    p = pr.build_pairs(pos_frame(rows), price, W, W - 1)
    second = p.week >= 7
    assert p.r_peak[second] == pytest.approx(0.0)  # 新的持有期間：高點從第 7 週重算（6），不是 20
    assert p.age[second].tolist() == list(range(7))
    assert p.streak[second].tolist() == [0] * 7
    assert (p.age[~second] == np.arange(4)).all()


def test_pairs_drop_weeks_after_last_origin_and_dh_and_open_cost_and_unpriced():
    W = 20
    price = np.full((1, W), 10.0)
    price[0, 8] = np.nan
    rows = [(0, 0, w, 1.0, 10.0, 0, 0) for w in range(0, 20)] + [(1, 0, w, 1.0, 10.0, 0, 1) for w in range(0, 20)] + [(2, 0, w, 1.0, 10.0, 0, 0) for w in range(0, 20)]
    p = pr.build_pairs(pos_frame(rows), price, W, 11, keep_cid=np.array([True, True, False]))
    assert p.week.max() == 11 and set(p.cid) == {0, 1}  # 週 ≤ last_origin；DH 客戶 2 被排除
    assert not ((p.week == 8)).any()  # 價格缺值的週不是「有價格的持倉」
    q = pr.build_pairs(pos_frame(rows), price, W, 11, keep_cid=np.array([True, True, False]), exclude_open_cost=True)
    assert set(q.cid) == {0}
    # 價格在 last_origin 之後的欄位不被讀到
    price2 = price.copy()
    price2[0, 12:] = 999.0
    r = pr.build_pairs(pos_frame(rows), price2, W, 11, keep_cid=np.array([True, True, False]))
    assert all(np.allclose(p.q_c, r.q_c) for _ in [0]) and np.allclose(p.q_e[13], r.q_e[13])


# ---------------------------------------------------------------------------------------------
# 合成世界（面板、持倉、結果）
# ---------------------------------------------------------------------------------------------

DATA_END = TS("2018-12-31")
CFG = fp.Config(train_end=TS("2018-06-30"), val_start=TS("2018-07-01"), val_end=TS("2018-09-30"), test_start=TS("2018-10-01"), test_end=DATA_END)
A1, A2, F1 = "GRS000000001", "GRS000000002", "GRF000000003"
DAYS = pd.bdate_range("2018-01-01", DATA_END)


def px(isin: str, d: pd.Timestamp, shock_after: pd.Timestamp | None = None) -> float:
    k = (d - START).days
    base = {A1: 10.0 + 8.0 * np.sin(k / 40.0), A2: 20.0 - 6.0 * np.sin(k / 55.0), F1: 5.0 + 0.01 * k}[isin]
    if shock_after is not None and d > shock_after:
        base *= 0.4
    return float(base)


def cp_frame(shock_after: pd.Timestamp | None = None) -> pd.DataFrame:
    return pd.DataFrame([(i, d, px(i, d, shock_after)) for i in (A1, A2, F1) for d in DAYS], columns=["ISIN", "date", "closePrice"])


def ai_frame() -> pd.DataFrame:
    return pd.DataFrame({"ISIN": [A1, A2, F1], "assetCategory": ["Stock", "Stock", "MTF"], "assetSubCategory": [None, None, "Equity"], "sector": ["Energy", "Technology", None], "timestamp": TS("2018-01-02")})


def trade(cust: str, isin: str, side: str, date: str, units: float, tid: int, shock_after: pd.Timestamp | None = None) -> dict:
    d = TS(date)
    return {"customerID": cust, "ISIN": isin, "transactionID": tid, "transactionType": side, "date": d, "totalValue": units * px(isin, d, shock_after), "units": units, "channel": "Internet Banking"}


def tx_frame(extra_after: str | None = None, shock_after: pd.Timestamp | None = None) -> pd.DataFrame:
    s = shock_after
    rows = [
        trade("C1", A1, "Buy", "2018-01-02", 10, 1, s), trade("C1", A1, "Buy", "2018-02-07", 10, 2, s), trade("C1", A1, "Sell", "2018-04-11", 5, 3, s),
        trade("C1", A2, "Buy", "2018-03-14", 20, 4, s), trade("C1", A1, "Sell", "2018-06-13", 15, 5, s), trade("C1", A2, "Sell", "2018-06-13", 5, 6, s),     # 同週賣兩檔：A1 整檔賣光、A2 部分
        trade("C2", A2, "Buy", "2018-02-14", 8, 7, s), trade("C2", F1, "Buy", "2018-03-07", 30, 8, s), trade("C2", A2, "Sell", "2018-05-09", 8, 9, s),
        trade("C3", A1, "Buy", "2018-01-02", 10, 10, s),
        trade("C4", A2, "Buy", "2018-01-02", 5, 11, s), trade("C4", A2, "Sell", "2018-02-21", 2, 12, s),
        trade("C5", F1, "Buy", "2018-04-04", 6, 13, s), trade("C5", A1, "Buy", "2018-05-02", 3, 14, s), trade("C5", A1, "Sell", "2018-09-05", 3, 15, s),
    ]
    if extra_after is not None:  # 在 extra_after 之後多加的交易（因果性測試用）
        rows += [trade("C1", A2, "Sell", extra_after, 10, 90, s), trade("C2", F1, "Sell", extra_after, 30, 91, s), trade("C3", A1, "Sell", extra_after, 10, 92, s)]
    return pd.DataFrame(rows)


def ci_frame() -> pd.DataFrame:
    return pd.DataFrame([{"customerID": c, "customerType": "Mass", "riskLevel": "Income", "investmentCapacity": "CAP_LT_30K", "lastQuestionnaireDate": TS("2017-06-01"), "timestamp": TS("2018-01-02")}
                         for c in ("C1", "C2", "C3", "C4", "C5")])


def build_world(extra_after: str | None = None, shock_after: pd.Timestamp | None = None, dh: tuple[str, ...] = ()) -> fj.JointData:
    tx, ai, cp = tx_frame(extra_after, shock_after), ai_frame(), cp_frame(shock_after)
    data = fp.build_panel(tx, ci_frame(), ai, cp, CFG, DATA_END)
    jd = fj.JointData(data.panel, data.customers, data.positions, tx, ai, cp, CFG)
    is_dh = np.zeros(len(jd.ctx.customers), bool)
    for c in dh:
        is_dh[int(jd.ctx.customers.loc[jd.ctx.customers["customerID"] == c, "cid"].iloc[0])] = True
    jd.ctx.is_dh = is_dh
    jd.is_dh = is_dh[jd.cid]
    jd._tx = tx
    return jd


@pytest.fixture(scope="module")
def world():
    return build_world()


@pytest.fixture(scope="module")
def store(world):
    return pr.PressureStore(world, tx=world._tx, last_origin=world.W - 2)


def cid_of(jd, c):
    return int(jd.ctx.customers.loc[jd.ctx.customers["customerID"] == c, "cid"].iloc[0])


def row_of(jd, c, week):
    return int(np.flatnonzero((jd.cid == cid_of(jd, c)) & (jd.week == week))[0])


def wk(d):
    return int(fp.week_of([TS(d)], START)[0])


def test_store_interface_and_positions_ret_agree(world, store):
    names, arr = store.components(np.arange(world.n))
    assert names == pr.COMPONENT_NAMES and arr.shape == (world.n, len(names))
    # r_cost（未夾）與持倉表的 ret 一致
    pairs, pos = store.pairs, world.ctx.pos
    key = {(int(c), int(w), int(i)): r for c, w, i, r in zip(pos["cid"], pos["week"], pos["isin"], pos["ret"])}
    for k in range(0, len(pairs), 7):
        r = key[(int(pairs.cid[k]), int(pairs.week[k]), int(pairs.isin[k]))]
        assert np.clip(r, -1, 3) == pytest.approx(pairs.r_cost[k], abs=1e-5)
    # 沒有持倉價格的列 = NaN；有的列不是
    assert np.array_equal(np.isfinite(arr[:, 0]), store.has_pairs)
    P = store.index(np.flatnonzero(store.has_pairs), (0.5, 13, 1.0, 1.0))
    assert np.isfinite(P).all()


def test_aggregated_components_by_hand_for_a_known_row(world, store):
    # C1 在第 wk("2018-03-20") 週（A1 剩 15 單位、A2 20 單位）
    t = wk("2018-03-20")
    r = row_of(world, "C1", t)
    d = world.ctx.pos[(world.ctx.pos["cid"] == cid_of(world, "C1")) & (world.ctx.pos["week"] == t)]
    assert len(d) == 2
    d_end = fp.week_end(t, START)[0] - pd.Timedelta(days=2)  # 週價 = 週日（含）以前最後一個收盤價 = 週五
    pxs = {i: px(world.ctx.isins[i], d_end) for i in d["isin"]}
    val = np.array([u * pxs[i] for u, i in zip(d["units"], d["isin"])])
    share = val / val.sum()
    rc = np.clip(np.array([pxs[i] / c - 1 for i, c in zip(d["isin"], d["avg_cost"])]), -1, 3)
    names, arr = store.components([r])
    got = dict(zip(names, arr[0]))
    assert got["r_cost_wmean"] == pytest.approx(float((share * rc).sum()), abs=2e-5)
    assert got["r_cost_worst"] == pytest.approx(rc.min(), abs=2e-5)
    assert got["r_cost_largest"] == pytest.approx(rc[np.argmax(val)], abs=2e-5)
    assert got["max_share"] == pytest.approx(share.max(), abs=2e-5) and got["hhi"] == pytest.approx(float((share ** 2).sum()), abs=2e-5)


# ---------------------------------------------------------------------------------------------
# 因果性：改掉第 t 週之後的價格與交易，第 t 週的成分與壓力指數不變（端到端，經過面板建構）
# ---------------------------------------------------------------------------------------------


def test_features_are_causal_end_to_end():
    t0 = wk("2018-06-20")
    cut = fp.week_end(t0, START)[0]  # 第 t0 週的週日
    a = build_world()
    b = build_world(extra_after=str((cut + pd.Timedelta(days=9)).date()), shock_after=cut)  # 之後多幾筆交易、價格全部砍到 40%
    sa = pr.PressureStore(a, tx=a._tx, last_origin=a.W - 2)
    sb = pr.PressureStore(b, tx=b._tx, last_origin=b.W - 2)
    key = lambda j: (j.cid.astype(np.int64) * 1000 + j.week)  # noqa: E731
    ka, kb = key(a), key(b)
    common = np.intersect1d(ka[a.week <= t0], kb[b.week <= t0])
    ia, ib = np.flatnonzero(np.isin(ka, common)), np.flatnonzero(np.isin(kb, common))
    assert len(ia) == len(ib) > 40 and np.array_equal(ka[ia], kb[ib])
    _, ca = sa.components(ia)
    _, cb = sb.components(ib)
    assert np.allclose(ca, cb, equal_nan=True)
    for th in ((0.0, 4, 1.0, 1.0), (0.5, 13, 0.6, 0.8), (1.0, 52, 2.0, 0.5)):
        assert np.allclose(sa.index(ia, th), sb.index(ib, th), equal_nan=True)
    # 確實有東西被改了（否則測試空轉）：第 t0 + 2 週以後兩個世界不一樣
    late_a = np.flatnonzero(a.week >= t0 + 3)
    late_b = np.flatnonzero(b.week >= t0 + 3)
    ca2 = sa.components(late_a[:200])[1]
    cb2 = sb.components(late_b[:200])[1]
    assert not np.allclose(ca2[: min(len(ca2), len(cb2))], cb2[: min(len(ca2), len(cb2))], equal_nan=True)


# ---------------------------------------------------------------------------------------------
# 範圍：DH、2022、期初載入週
# ---------------------------------------------------------------------------------------------


class StubJD:
    def __init__(self, is_dh, week, split1=None):
        self.is_dh = np.asarray(is_dh, bool)
        self.week = np.asarray(week, np.int64)
        self.split1 = np.zeros(len(week), np.int8) if split1 is None else np.asarray(split1, np.int8)


def test_scope_assertions_reject_dh_2022_and_opening_week():
    ok = StubJD([False, False], [0, 206])
    pr.assert_study_mask(ok, np.array([True, True]), "ok")  # 原點週 0（目標週 1）到 206（目標週 207）都可以
    with pytest.raises(AssertionError, match="DH"):
        pr.assert_study_mask(StubJD([True, False], [5, 6]), np.array([True, True]), "x")
    with pytest.raises(AssertionError, match="2021-12-31"):
        pr.assert_study_mask(StubJD([False], [207]), np.array([True]), "x")  # 原點週 207 → 目標週 208 = 2021-12-27 起，週日 2022-01-02
    with pytest.raises(AssertionError):
        pr.assert_study_mask(StubJD([False], [5], split1=[2]), np.array([True]), "x")  # 測試期（2022）的列
    pr.assert_study_mask(StubJD([True], [999]), np.array([False]), "ok")  # 遮罩外的列不管
    assert pr.LAST_ORIGIN == 206 and fp.week_end(207, START)[0] <= pr.CUTOFF < fp.week_end(208, START)[0]


def test_study_population_excludes_dh_and_late_weeks_and_requires_priced_holdings():
    class S:
        has_pairs = np.array([True, True, True, False])

    jd = StubJD([False, True, False, False], [10, 10, 207, 10])
    pop = pr.study_population(jd, S())
    assert pop.tolist() == [True, False, False, False]


def test_store_with_exclude_dh_has_no_pairs_for_dh_clients():
    jd = build_world(dh=("C2",))
    s = pr.PressureStore(jd, tx=jd._tx, last_origin=jd.W - 2, exclude_dh=True)
    assert cid_of(jd, "C2") not in set(s.pairs.cid) and cid_of(jd, "C1") in set(s.pairs.cid)
    # DH 客戶的交易也不進近況旗標
    assert not s.cw.loss_sale[cid_of(jd, "C2")].any() and not s.cw.avgdown[cid_of(jd, "C2")].any()
    s_all = pr.PressureStore(jd, tx=jd._tx, last_origin=jd.W - 2)
    assert cid_of(jd, "C2") in set(s_all.pairs.cid)


def test_folds_outside_2020_2021_are_rejected_before_any_data_is_loaded():
    with pytest.raises(AssertionError, match="2022"):
        pr.main(["--part", "B", "--quick", "--folds", "2021Q4,2022Q1"])  # 在載入資料之前就丟錯
    jd = build_world()
    s = pr.PressureStore(jd, tx=jd._tx, last_origin=jd.W - 2)
    pop = s.has_pairs
    with pytest.raises(AssertionError):
        pr.prep_fold(jd, s, pop, "2022Q2", np.zeros((jd.n, len(pr.CTRL_NAMES)), np.float32), s._comp)  # period_fold_tune 不接受 2022 年的折
    assert pr.FOLDS == tuple(f"{y}Q{q}" for y in (2020, 2021) for q in (1, 2, 3, 4)) and len(pr.FOLDS) == 8


def test_store_last_origin_truncates_positions_and_prices():
    jd = build_world()
    s = pr.PressureStore(jd, tx=jd._tx, last_origin=20)
    assert s.pairs.week.max() <= 20 and s.last_origin == 20
    assert not s.has_pairs[jd.week > 20].any()


# ---------------------------------------------------------------------------------------------
# 結果 Y1–Y5：對暴力算
# ---------------------------------------------------------------------------------------------


def test_outcomes_y4_y5_match_brute_force(world, store):
    y = store.outcomes()
    tx = world._tx
    tx = tx[tx["date"] != CFG.open_date]
    cmap = dict(zip(world.ctx.customers["customerID"], world.ctx.customers["cid"]))
    pos = world.ctx.pos
    held = {(int(c), int(w), world.ctx.isins[int(i)]): (u, r) for c, w, i, u, r in zip(pos["cid"], pos["week"], pos["isin"], pos["units"], pos["ret"])}
    n_full = n_loss = 0
    for r in range(world.n):
        c, t = int(world.cid[r]), int(world.week[r])
        sub = tx[(tx["customerID"].map(cmap) == c) & (fp.week_of(tx["date"], START) == t + 1) & (tx["transactionType"] == "Sell")]
        full = loss = False
        for isin, g in sub.groupby("ISIN"):
            h = held.get((c, t, isin))
            if h is None:
                continue
            if g["units"].sum() / h[0] >= 1 - 1e-4:
                full = True
            if np.isfinite(h[1]) and h[1] < 0:
                loss = True
        assert bool(y["Y4"][r]) == full and bool(y["Y5"][r]) == loss, (c, t)
        assert bool(y["Y1"][r]) == (len(sub) > 0)
        n_full += full
        n_loss += loss
    assert n_full >= 2 and n_loss >= 1  # 合成資料裡確實有整檔賣光與認賠賣出（否則測試空轉）


def test_same_week_two_sells_counts_any_holding(world, store):
    y = store.outcomes()
    r = row_of(world, "C1", wk("2018-06-13") - 1)  # 同週賣 A1（整檔）與 A2（部分）
    assert y["Y1"][r] == 1 and y["Y4"][r] == 1


def test_recent_flags_follow_the_one_week_earlier_holding(world, store):
    # C1 在 2018-06-13 賣出 A1、A2（賣出前一週的現價是否 < 成本由持倉表決定）；窗口 13 週
    c = cid_of(world, "C1")
    t_sell = wk("2018-06-13")
    pos = world.ctx.pos
    prev = pos[(pos["cid"] == c) & (pos["week"] == t_sell - 1)]
    loss = bool(((prev["ret"] < 0)).any())
    assert bool(store.cw.loss_sale[c, t_sell]) == loss
    # 13 週視窗：第 t_sell + 12 週還在，t_sell + 13 週不在（除非別的認賠賣出）
    if loss:
        assert store.cw.loss_sale[c, t_sell + 12] and not store.cw.loss_sale[c, t_sell + 13]
    assert not store.cw.loss_sale[c, 3]


def test_matrices_unreal_drawdown_and_stuck(world, store):
    cw = store.cw
    c = cid_of(world, "C1")
    t = wk("2018-03-20")
    pos = world.ctx.pos
    d = pos[(pos["cid"] == c) & (pos["week"] == t)]
    pxs = np.array([px(world.ctx.isins[i], fp.week_end(t, START)[0] - pd.Timedelta(days=2)) for i in d["isin"]])
    exp = float((d["units"] * (pxs - d["avg_cost"])).sum() / (d["units"] * d["avg_cost"]).sum())
    assert cw.unreal[c, t] == pytest.approx(exp, abs=1e-4)
    assert (store.cw.drawdown <= 1e-12).all() and (store.cw.drawdown > -1).all()
    # 套牢時間：整體損益 < 0 的連續週數
    streak = 0
    for w in range(0, cw.unreal.shape[1]):
        u = cw.unreal[c, w]
        streak = streak + 1 if (np.isfinite(u) and u < 0) else 0
        assert cw.stuck[c, w] == streak


def test_drawdown_ignores_flows_by_hand():
    # 單一客戶、單一資產：第 1 週價 10 → 第 2 週 12（+20%）；第 2 週大量加碼（單位數 1 → 100）後第 3 週價 9.6（−20%）。
    # 報酬指數用「前一週的單位數」：第 2 週 +20%、第 3 週 −20% → 指數 1.2、0.96；回落 = 0.96 ÷ 1.2 − 1 = −20%，不受加碼影響
    W = 5
    price = np.array([[10, 10, 12, 9.6, 9.6]], float)
    rows = [(0, 0, 0, 1.0, 10.0, 0, 0), (0, 0, 1, 1.0, 10.0, 0, 0), (0, 0, 2, 100.0, 10.0, 0, 0), (0, 0, 3, 100.0, 10.0, 0, 0), (0, 0, 4, 100.0, 10.0, 0, 0)]
    pairs = pr.build_pairs(pos_frame(rows), price, W, W - 1)
    dd = pr.drawdown_matrix(pairs, price, 1, W, W - 1)
    assert dd[0, 3] == pytest.approx(-0.2) and dd[0, 2] == pytest.approx(0.0)


# ---------------------------------------------------------------------------------------------
# A：同週內切分位、成分分組、相對差
# ---------------------------------------------------------------------------------------------


def test_week_quantiles_are_cut_within_the_week():
    rng = np.random.default_rng(2)
    week = np.repeat([0, 1], 100)
    v = np.r_[rng.normal(0, 1, 100), rng.normal(50, 1, 100)]  # 第 1 週整體高很多：若跨週切，第 1 週會全部落在最後幾組
    g = pr.week_quantile_groups(week, v)
    assert (np.bincount(g[:100], minlength=10) == 10).all() and (np.bincount(g[100:], minlength=10) == 10).all()
    assert pr.week_quantile_groups(week, v + np.where(week == 1, 1000, 0))[:100].tolist() == g[:100].tolist()  # 平移另一週不影響這週


def test_week_quantiles_ties_get_the_same_group_and_small_weeks_and_nan_are_dropped():
    week = np.r_[np.zeros(100, int), np.ones(30, int)]
    v = np.r_[np.zeros(60), np.arange(40, dtype=float), np.arange(30, dtype=float)]  # 第 0 週：60% 是 0（質量點）
    v[5] = np.nan
    g = pr.week_quantile_groups(week, v, 10, min_rows=50)
    assert g[5] == -1 and (g[100:] == -1).all()  # 缺值、人數 < 50 的週
    assert len(set(g[:60][np.arange(60) != 5])) == 1  # 質量點同一組
    assert g[60:100].min() >= g[0] and g[99] == 9


def test_stall_groups_and_run_length():
    v = np.array([0, 1, 4, 5, 13, 14, 26, 27, 100, np.nan])
    assert pr.stall_groups(v).tolist() == [0, 1, 1, 2, 2, 3, 3, 4, 4, -1]
    f = np.array([[1, 1, 0, 1, 1, 1, 0, 0, 1], [0, 0, 0, 0, 1, 1, 1, 1, 1]], bool)
    assert pr.run_length(f).tolist() == [[1, 2, 0, 1, 2, 3, 0, 0, 1], [0, 0, 0, 0, 1, 2, 3, 4, 5]]


def test_contrast_by_hand_and_defs():
    # 10 組；每組 100 列；Y1 比率 = 0.01×(j+1)
    S = np.zeros((10, 6))
    S[:, 0] = 100
    S[:, 1] = np.arange(1, 11)
    assert pr.contrast_values(S, [9], [0])[0] == pytest.approx(10.0 - 1)  # 0.10 ÷ 0.01 − 1
    d = pr.contrast_defs(10, "decile", S[:, 0])
    assert d == {"top_vs_bottom": ([9], [0])}  # 摘要只剩最高 ÷ 最低（第 6÷第 5、後半÷前半已刪）
    S2 = S.copy()
    S2[0, 0] = 5  # 最低組太小（< 30）：改取下一組
    assert pr.contrast_defs(10, "decile", S2[:, 0])["top_vs_bottom"] == ([9], [1])
    assert set(pr.contrast_defs(2, "binary", np.array([500, 500]))) == {"top_vs_bottom"}


def test_relative_difference_is_against_the_middle_groups_by_hand():
    S = np.zeros((10, 6))
    S[:, 0] = 100
    S[:, 1] = np.arange(1, 11)  # 比率 0.01 到 0.10
    n_pt = S[:, 0]
    assert pr.ref_groups(10, "decile", n_pt) == [4, 5]  # 十分位：第 5、6 組合併
    assert pr.ref_groups(2, "binary", np.array([900, 100])) == [0]
    assert pr.ref_groups(5, "category", np.array([10, 500, 30, 20, 40])) == [1]  # 固定分組：列數最多的組
    e = pr.rel_ref_entries(S, None, None, [4, 5])
    ref_rate = (5 + 6) / 200  # 參照 = 第 5、6 組合併的比率 0.055
    assert e[4] is None and e[5] is None  # 參照組本身沒有
    assert e[9]["rel"]["Y1"] == pytest.approx(0.10 / ref_rate - 1) and e[0]["rel"]["Y1"] == pytest.approx(0.01 / ref_rate - 1)
    S3 = S.copy()
    S3[2, 0] = 10  # 列數 < 30 的組不報
    assert pr.rel_ref_entries(S3, None, None, [4, 5])[2] is None


class StubBoots:
    """只給 analyze_groups 用的最小重抽權重：K 個單位、reps 次、每次重抽 K 個（有放回）。"""

    def __init__(self, K, reps, seed):
        rng = np.random.default_rng(seed)
        self.K, self.reps = K, reps
        self.W32 = rng.multinomial(K, np.full(K, 1.0 / K), size=reps).astype(np.float32)


def test_analyze_groups_reports_relative_difference_against_reference_with_intervals():
    rng = np.random.default_rng(21)
    n = 40000
    g = rng.integers(0, 10, n).astype(np.int16)
    cl = rng.integers(0, 200, n)
    wk = rng.integers(0, 50, n)
    rate = 0.02 * (1 + 0.1 * (g - 4.5))
    y = (rng.random(n) < rate).astype(np.int8)[:, None].repeat(5, axis=1)
    bt = pr.ABoots(StubBoots(200, 200, 1), StubBoots(50, 200, 2), cl, wk)
    res = pr.analyze_groups(g, "decile", 10, [f"D{j + 1}" for j in range(10)], y, bt, np.arange(n), False, np.random.default_rng(0), 10, True)
    assert res["ref_groups"] == [4, 5] and res["groups"][4]["rel_ref"] is None
    pooled = (y[(g == 4) | (g == 5), 0].mean())
    top = res["groups"][9]
    assert top["rel_ref"]["rel"]["Y1"] == pytest.approx(y[g == 9, 0].mean() / pooled - 1)
    lo, hi = top["rel_ref"]["ci_cluster_Y1"]
    assert lo < top["rel_ref"]["rel"]["Y1"] < hi and top["rel_ref"]["ci_week_block_Y1"][0] is not None
    assert set(res["contrast"]) == {"top_vs_bottom"}


def test_group_sums_and_perm_pvalue_behave():
    rng = np.random.default_rng(3)
    n = 20000
    g = rng.integers(0, 4, n).astype(np.int16)
    week = rng.integers(0, 40, n)
    y_null = (rng.random(n) < 0.05).astype(np.int8)
    y_eff = (rng.random(n) < np.where(g == 3, 0.12, 0.05)).astype(np.int8)
    for y, small in ((y_null, False), (y_eff, True)):
        S = pr.group_sums(g, y[:, None], 4, week, 40)
        assert S[..., 0].sum() == n and S[..., 1].sum() == y.sum()
        p = pr.perm_pvalue(S, [3], [0], 400, np.random.default_rng(4))["p"]
        assert (p < 0.02) == small


# ---------------------------------------------------------------------------------------------
# 判定與相對改善
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("lo,hi,rel,bad,gate,want", [
    (0.001, 0.02, 0.01, 0, 0.005, "成功"),            # 下界 > 0、折都沒變差、幅度達標
    (0.001, 0.02, 0.003, 1, 0.005, "未達門檻"),        # 下界 > 0、變差的折 = 1（可容許）、幅度不到 0.5%
    (0.001, 0.02, 0.01, 2, 0.005, "無法判定"),         # 下界 > 0 但變差的折 > 1：折間不一致
    (0.001, 0.02, 0.0004, 0, None, "成功"),            # 沒有幅度門檻的層
    (0.001, 0.02, 0.01, 3, None, "無法判定"),
    (-0.002, 0.01, 0.004, 0, 0.005, "無法判定"),       # 區間含 0：不寫輸贏
    (-0.03, -0.01, -0.02, 0, None, "較差"),            # 區間完全在 0 以下
    (-0.03, -0.01, -0.02, 5, 0.005, "較差"),
    (None, None, None, 0, None, "無法判定"),
    (float("nan"), 0.1, 0.05, 0, None, "無法判定"),
])
def test_verdict_every_branch(lo, hi, rel, bad, gate, want):
    assert pr.verdict(lo, hi, rel, bad, gate) == want


def synth_folds(rng, improve=0.02, n_per=4000, n_folds=3, bad_fold=None):
    folds = {}
    for k in range(n_folds):
        n = n_per
        base = rng.gamma(2.0, 0.05, n)
        better = base * (1 - improve)
        if bad_fold is not None and k == bad_fold:
            better = base * (1 + 0.5)  # 這一折故意變差很多
        folds[f"F{k}"] = {"nll": {"A": base.astype(np.float32), "B": better.astype(np.float32)}, "cluster_ev": rng.integers(0, 400, n)}
    return folds


def test_compare_models_recovers_a_known_improvement_and_counts_bad_folds():
    rng = np.random.default_rng(5)
    c = pr.compare_models(synth_folds(rng, 0.02), "A", "B", 300, gate=0.005)
    assert c["rel"]["value"] == pytest.approx(0.02, abs=1e-4) and c["rel"]["lo"] > 0.0195 and c["n_bad_folds"] == 0 and c["verdict"] == "成功"
    c2 = pr.compare_models(synth_folds(rng, 0.02, bad_fold=1), "A", "B", 300)
    assert c2["n_bad_folds"] == 1 and c2["per_fold"][1]["hi"] < 0
    c3 = pr.compare_models(synth_folds(rng, 0.0), "A", "B", 300)
    assert c3["verdict"] == "無法判定"


def test_fit_monotone_check_primed_chain_and_h1x():
    pr.check_fit_monotone({"H0p": 0.2, "H1p": 0.19, "H1bp": 0.18, "H1xp": 0.188})
    with pytest.raises(AssertionError):
        pr.check_fit_monotone({"H0p": 0.2, "H1p": 0.19, "H1bp": 0.195})
    with pytest.raises(AssertionError):
        pr.check_fit_monotone({"H0p": 0.2, "H1p": 0.19, "H1xp": 0.195})  # H1x′ 是 H1′ 的放寬，不能更差


def test_fit_monotone_check():
    pr.check_fit_monotone({"H0": 0.2, "H1": 0.19, "H1b": 0.18})
    with pytest.raises(AssertionError):
        pr.check_fit_monotone({"H0": 0.2, "H1": 0.21, "H1b": 0.18})
    with pytest.raises(AssertionError):
        pr.check_fit_monotone({"H0": 0.2, "H1": 0.19, "H1b": 0.195})


# ---------------------------------------------------------------------------------------------
# p_and_speed（用合成世界）
# ---------------------------------------------------------------------------------------------


def test_speed_is_p_minus_p_four_weeks_earlier_or_zero(world, store):
    pop_idx = np.flatnonzero(store.has_pairs)
    th = pr.Theta(0.5, 13, 0.7, 0.8)
    rows = pop_idx[::3]
    P, sp = pr.p_and_speed(store, world, pop_idx, th, rows)
    full = np.full(world.n, np.nan)
    full[pop_idx] = store.index(pop_idx, th)
    for r, p_, s_ in zip(rows, P, sp):
        t, c = int(world.week[r]), int(world.cid[r])
        r4 = np.flatnonzero((world.cid == c) & (world.week == t - 4))
        exp = p_ - full[r4[0]] if len(r4) and np.isfinite(full[r4[0]]) else 0.0
        assert s_ == pytest.approx(exp)


# ---------------------------------------------------------------------------------------------
# 需要 torch 的：引擎
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def torch_mod():
    return pytest.importorskip("torch")


def test_newton_logit_solves_the_score_equations_and_matches_the_intercept_only_closed_form(torch_mod):
    torch = torch_mod
    rng = np.random.default_rng(6)
    n = 5000
    X = rng.normal(size=(n, 3))
    eta = -1.0 + X @ np.array([0.8, -0.5, 0.0])
    y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(float)
    Z = torch.as_tensor(np.hstack([np.ones((n, 1)), X]), dtype=torch.float64)
    yt = torch.as_tensor(y, dtype=torch.float64)
    b, nll = pr.newton_logit(Z, yt)
    p = torch.sigmoid(Z @ b)
    assert float((Z.T @ (p - yt)).abs().max()) < 1e-3  # 分數方程式 ≈ 0
    assert np.allclose(b.numpy(), [-1.0, 0.8, -0.5, 0.0], atol=0.15)
    b0, _ = pr.newton_logit(torch.ones((n, 1), dtype=torch.float64), yt)
    assert float(b0[0]) == pytest.approx(np.log(y.mean() / (1 - y.mean())), abs=1e-6)


def simulate_pairs(rng, n_rows=40000, true=(0.5, 13, 0.5, 0.8), b=5.0, a=-3.5, hs=(4, 13, 52)):
    """合成客戶週與持倉：隨機漫步價格、隨機買進週與成本；賣出由真實的 (ρ, h, λ, α) 的壓力指數產生。回傳 (PairView, X 基底, y)。"""
    W, A = 150, 120
    price = 10 * np.exp(np.cumsum(rng.normal(0.0, 0.05, (A, W)), axis=1))
    tabs = pr.ema_tables(price, hs)
    n_hold = rng.integers(1, 3, n_rows)
    u = np.repeat(np.arange(n_rows), n_hold)
    t = np.repeat(rng.integers(60, W, n_rows), n_hold)
    asset = rng.integers(0, A, len(u))
    ow = np.maximum(t - rng.integers(1, 55, len(u)), 0)
    cost = price[asset, ow] * np.exp(rng.normal(0, 0.03, len(u)))
    pt = price[asset, t]
    q_c = cost / pt
    q_e = {}
    for h in hs:
        sn, sd = tabs[h]
        ema = (sn[asset, t] - sn[asset, ow]) / np.where(sd[asset, t] - sd[asset, ow] > 0.5, sd[asset, t] - sd[asset, ow], np.nan)
        q_e[h] = np.where(np.isfinite(ema), ema / pt, q_c)
    value = rng.uniform(0.5, 2.0, len(u)) * pt
    share = value / np.bincount(u, weights=value)[u]
    view = pr.PairView(n_rows, u, q_c, q_e, share, np.ones(n_rows, bool))
    rho, h, lam, alpha = true
    P = pr.pressure_P(view, pr.Theta(rho, h, lam, alpha))
    y = (rng.random(n_rows) < 1 / (1 + np.exp(-(a + b * P)))).astype(float)
    return view, y, P


def run_grid(torch, view, y, rhos, hs):
    dev = "cpu"
    f64 = torch.float64
    n = len(y)
    Zb = torch.ones((n, 1), dtype=f64)
    yt = torch.as_tensor(y, dtype=f64)
    eng = pr.H1Engine(view, Zb, yt, dev)
    return eng.fit_grid(init=None, rhos=rhos, hs=hs, alpha_iters=8)


def test_grid_fit_recovers_rho_h_and_lambda_on_synthetic_data(torch_mod):
    torch = torch_mod
    rng = np.random.default_rng(7)
    view, y, _ = simulate_pairs(rng, true=(0.5, 13, 0.5, 0.8), b=5.0, a=-3.5)
    grid = run_grid(torch, view, y, (0.0, 0.5, 1.0), (4, 13, 52))
    rho, h = grid["best"]
    r = grid["cells"][(rho, h)]
    assert (rho, h) == (0.5, 13)
    assert abs(r["lam"] - 0.5) < 0.3 and r["bound"] == "interior" and r["b"] > 0
    assert r["alpha"] == pytest.approx(0.8, abs=0.35)
    assert r["nll"] < grid["cells"][(0.0, 4)]["nll"] - 5  # 真值的格子明顯好於「只看成本」


def test_cost_only_truth_selects_rho_zero_and_ties_go_to_the_smaller_h(torch_mod):
    torch = torch_mod
    rng = np.random.default_rng(8)
    view, y, _ = simulate_pairs(rng, true=(0.0, 13, 0.6, 1.0), b=5.0, a=-3.5)
    grid = run_grid(torch, view, y, (0.0, 0.5, 1.0), (4, 13, 52))
    assert grid["best"] == (0.0, 4)  # ρ = 0 時 h 不起作用，三格相同；平手取最小的 h
    assert grid["cells"][(0.0, 4)] is grid["cells"][(0.0, 13)]


def test_lambda_outside_bounds_is_refit_on_the_boundary_and_flagged(torch_mod):
    torch = torch_mod
    rng = np.random.default_rng(9)
    view, y, _ = simulate_pairs(rng, true=(0.0, 13, 20.0, 1.0), b=2.0, a=-3.0)  # λ = 20 超出 [0.2, 5]
    grid = run_grid(torch, view, y, (0.0,), (4,))
    r = grid["cells"][(0.0, 4)]
    assert r["bound"] == "lam_high" and r["lam"] == pr.LAM_BOUNDS[1]


def test_negative_effect_is_flagged_as_nonpositive_b_not_as_a_lambda_boundary(torch_mod):
    torch = torch_mod
    rng = np.random.default_rng(16)
    view, y, P = simulate_pairs(rng, true=(0.0, 13, 0.6, 1.0), b=-5.0, a=-2.5)  # 賺的賣得少（符號和假設相反）
    grid = run_grid(torch, view, y, (0.0,), (4,))
    r = grid["cells"][(0.0, 4)]
    assert r["bound"] == "b_nonpositive" and r["b_unc"] < 0  # 沒受限的 b 是負的；不算「λ 撞邊界」
    assert r["lam"] in pr.LAM_BOUNDS


def test_eb_shrinkage_pulls_sparse_clients_to_zero_and_recovers_the_ordering(torch_mod):
    torch = torch_mod
    rng = np.random.default_rng(10)
    m_sparse, m_dense, n_sparse, n_dense = 150, 150, 3, 500
    m = m_sparse + m_dense
    cl = np.r_[np.repeat(np.arange(m_sparse), n_sparse), np.repeat(np.arange(m_sparse, m), n_dense)]
    u_true = rng.normal(0, 0.8, m)
    P = rng.normal(0, 1, len(cl))
    eta = -1.2 + 0.5 * P + u_true[cl] * P
    y = (rng.random(len(cl)) < 1 / (1 + np.exp(-eta))).astype(float)
    f64 = torch.float64
    Z = torch.as_tensor(np.column_stack([np.ones(len(cl)), P]), dtype=f64)
    yt = torch.as_tensor(y, dtype=f64)
    b0, _ = pr.newton_logit(Z, yt)
    fs = pr.fit_slopes(Z, yt, torch.as_tensor(P, dtype=f64), torch.as_tensor(cl), m, b0)
    u = fs["u"].numpy()
    assert np.abs(u[:m_sparse]).mean() < 0.6 * np.abs(u[m_sparse:]).mean()  # 資料少的客戶收縮到接近 0
    from_rank = lambda v: pd.Series(v).rank().to_numpy()  # noqa: E731
    rho = np.corrcoef(from_rank(u[m_sparse:]), from_rank(u_true[m_sparse:]))[0, 1]
    assert rho > 0.6  # 資料多的客戶，個人斜率的排序還原得出來
    assert 0.3 < fs["tau2"] / 0.64 < 2.0  # 變異數由資料估出，量級對（真值 0.8² = 0.64）
    # 收縮的方向：資料少的客戶，估計的絕對值小於真值的平均絕對值
    assert np.abs(u[:m_sparse]).mean() < np.abs(u_true[:m_sparse]).mean()


def test_em_status_flags_capped_and_converged_runs():
    assert pr.em_status([1.0, 0.9, 0.85], 3)["converged"] is False  # 用滿上限、最後一輪還在降 5.6%
    assert pr.em_status([1.0, 0.9, 0.8999], 3)["converged"] is True  # 用滿上限但最後一輪變動 < 0.1%
    s = pr.em_status([1.0, 0.9, 0.85], 12)
    assert s["converged"] is True and s["rounds"] == 3 and abs(s["last_rel_change"] - (0.85 - 0.9) / 0.9) < 1e-12  # 在上限之前停 = 收斂


def test_more_em_rounds_shrink_tau2_further_when_there_is_no_individual_slope(torch_mod):
    """B2 的前提：真值沒有個人斜率時，12 輪的 EM 停在偏大的 τ²；跑更多輪 τ² 繼續往下、u 更接近 0。"""
    torch = torch_mod
    rng = np.random.default_rng(11)
    m, n = 200, 60
    cl = np.repeat(np.arange(m), n)
    P = rng.normal(0, 1, len(cl))
    eta = -1.5 + 0.4 * P
    y = (rng.random(len(cl)) < 1 / (1 + np.exp(-eta))).astype(float)
    f64 = torch.float64
    Z = torch.as_tensor(np.column_stack([np.ones(len(cl)), P]), dtype=f64)
    yt, Pt, ct = torch.as_tensor(y, dtype=f64), torch.as_tensor(P, dtype=f64), torch.as_tensor(cl)
    b0, _ = pr.newton_logit(Z, yt)
    f12 = pr.fit_slopes(Z, yt, Pt, ct, m, b0, em_rounds=12)
    fmore = pr.fit_slopes(Z, yt, Pt, ct, m, b0, em_rounds=200)
    assert len(f12["tau2_hist"]) == 12 and not pr.em_status(f12["tau2_hist"], 12)["converged"]
    assert fmore["tau2"] < f12["tau2"]
    assert float(fmore["u"].abs().mean()) < float(f12["u"].abs().mean())


@pytest.mark.parametrize("part", ["B2", "auc"])
def test_post_hoc_parts_reject_2022_folds_before_any_data_is_loaded(part):
    with pytest.raises(AssertionError, match="2022"):
        pr.main(["--part", part, "--quick", "--folds", "2021Q4,2022Q1"])


def test_auc_by_hand_and_probability_recovered_from_row_nll():
    assert pr.auc_score(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.3, 0.4])) == 1.0
    assert pr.auc_score(np.array([0, 0, 1, 1]), np.array([0.4, 0.3, 0.2, 0.1])) == 0.0
    assert pr.auc_score(np.array([0, 1, 0, 1]), np.array([0.5, 0.5, 0.5, 0.5])) == 0.5  # 全部平手
    assert abs(pr.auc_score(np.array([0, 1, 0, 1]), np.array([0.1, 0.2, 0.3, 0.4])) - 0.75) < 1e-12  # 4 對裡 3 對排對
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.02, 0.3, 0.6])
    nll = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    assert np.allclose(pr.prob_from_row_nll(y, nll), p)
    assert np.isnan(pr.auc_score(np.array([1, 1]), np.array([0.2, 0.3])))  # 只有一類 → 無法定義


def test_client_index_maps_unseen_clients_to_the_zero_slot():
    idx, m = pr.client_index(np.array([5, 5, 9, 9, 12]), np.array([9, 5, 7, 12, 100, 0]))
    assert m == 3 and idx.tolist() == [1, 0, 3, 2, 3, 3]  # 沒出現在擬合列的客戶 → m（零向量的位置）


def tiny_net_data(torch, rng, n=3000, kx=4, kc=5, m=30):
    zx = rng.normal(size=(n, kx)).astype(np.float32)
    c = rng.normal(size=(n, kc)).astype(np.float32)
    ci = rng.integers(0, m, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(-1.5 + zx[:, 0] + 0.8 * np.tanh(c[:, 0]) + 0.3 * (ci % 2))))).astype(np.float32)
    t = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt)  # noqa: E731
    return {"zx": t(zx), "c": t(c), "ci": t(ci, torch.int64), "y": t(y)}, kx, kc, m


def test_h4_unseen_clients_use_the_zero_vector(torch_mod):
    torch = torch_mod
    rng = np.random.default_rng(11)
    data, kx, kc, m = tiny_net_data(torch, rng)
    net, _, _ = pr.train_net(data, None, kx, kc, True, m, -1.0, np.zeros(kx), 3, 3, "cpu")
    assert float(net.emb.weight[-1].detach().abs().sum()) == 0.0  # 最後一列永遠是零
    assert float(net.emb.weight[:-1].detach().abs().sum()) > 0  # 其他客戶的向量有被學到（沒有空轉）
    zx, c = data["zx"][:50], data["c"][:50]
    seen = pr._net_predict(net, zx, c, torch.zeros(50, dtype=torch.int64))
    unseen = pr._net_predict(net, zx, c, torch.full((50,), m, dtype=torch.int64))
    with torch.no_grad():
        net.emb.weight.zero_()
    zero_all = pr._net_predict(net, zx, c, torch.zeros(50, dtype=torch.int64))
    assert np.allclose(unseen, zero_all, atol=1e-6)  # 沒出現的客戶 = 用零向量
    assert not np.allclose(seen, zero_all, atol=1e-6)  # 出現過的客戶用自己的向量（不同）


def test_training_is_reproducible_on_cpu_with_a_fixed_seed(torch_mod):
    torch = torch_mod
    rng = np.random.default_rng(12)
    data, kx, kc, m = tiny_net_data(torch, rng)
    val = {k: v[:600] for k, v in data.items()}
    fit = {k: v[600:] for k, v in data.items()}
    outs = []
    for _ in range(2):
        net, ep, hist = pr.train_net(fit, val, kx, kc, True, m, -1.0, np.zeros(kx), 7, None, "cpu")
        outs.append((pr._net_predict(net, val["zx"], val["c"], val["ci"]), ep, hist))
    assert np.array_equal(outs[0][0], outs[1][0]) and outs[0][1] == outs[1][1] and outs[0][2] == outs[1][2]
    net3, _, _ = pr.train_net(fit, val, kx, kc, True, m, -1.0, np.zeros(kx), 8, None, "cpu")
    assert not np.array_equal(pr._net_predict(net3, val["zx"], val["c"], val["ci"]), outs[0][0])  # 換種子結果不同
    assert outs[0][2][0] >= min(outs[0][2]) - 1e-12 and len(outs[0][2]) >= 2  # 第 0 個 epoch 的驗證 NLL 有記錄、早停有跑


def test_h3_with_zero_output_equals_h0(torch_mod):
    torch = torch_mod
    rng = np.random.default_rng(13)
    data, kx, kc, m = tiny_net_data(torch, rng)
    beta = rng.normal(size=kx)
    net = pr._make_net(kx, kc, pr.NET_HIDDEN, 0, 0, -0.7, beta, 0, zero_out=True)
    p = pr._net_predict(net, data["zx"], data["c"], data["ci"])
    h0 = 1 / (1 + np.exp(-(-0.7 + data["zx"].numpy().astype(np.float64) @ beta)))
    assert np.allclose(p, h0, atol=1e-6)  # MLP 輸出歸零 → 就是 H0 的 logit
    net2 = pr._make_net(kx, kc, pr.NET_HIDDEN, 0, 0, -0.7, beta, 0)  # 預設初始化（最後一層小權重）：接近但不等於 H0，而且機率合法
    p2 = pr._net_predict(net2, data["zx"], data["c"], data["ci"])
    assert np.all((p2 > 0) & (p2 < 1)) and np.abs(p2 - h0).max() < 0.2


def test_gbm_early_stopping_then_refit_returns_legal_probabilities():
    pytest.importorskip("lightgbm")
    rng = np.random.default_rng(15)
    n = 6000
    X = rng.normal(size=(n, 4)).astype(np.float32)
    y = (rng.random(n) < 1 / (1 + np.exp(-(-2.0 + 1.5 * X[:, 0])))).astype(float)
    proper = np.arange(n) < 5000
    p, best_it, top = pr.fit_gbm_es(X[:5500], y[:5500], proper[:5500], X[5500:], ["a", "b", "c", "d"])
    assert best_it >= 1 and len(p) == 500 and np.all((p > 0) & (p < 1)) and top[0][0] == "a"  # 有訊號的欄位排第一


def test_crossfit_offset_is_out_of_fold_and_only_uses_controls():
    pytest.importorskip("lightgbm")
    rng = np.random.default_rng(31)
    n = 6000
    X = rng.normal(size=(n, 3)).astype(np.float32)
    y = (rng.random(n) < 1 / (1 + np.exp(-(-2.0 + 1.2 * X[:, 0])))).astype(float)
    cluster = rng.integers(0, 120, n)
    feats = ["a", "b", "c"]
    off, part = pr.crossfit_logits(X, y, cluster, 30, feats)
    assert set(part) == {0, 1, 2} and len(off) == n and np.isfinite(off).all() and off.std() > 0
    # 同一個群的列在同一份（依客戶群切）
    for c in np.unique(cluster)[:20]:
        assert len(set(part[cluster == c])) == 1
    # 把第 0 份的標籤全部改掉：第 0 份的 offset 不變（它由另外兩份訓練的模型給），其他份的 offset 會變
    y2 = y.copy()
    y2[part == 0] = 1 - y2[part == 0]
    off2, part2 = pr.crossfit_logits(X, y2, cluster, 30, feats)
    assert np.array_equal(part, part2)
    assert np.allclose(off[part == 0], off2[part == 0], atol=1e-9)
    assert not np.allclose(off[part != 0], off2[part != 0], atol=1e-6)
    # 有訊號：offset 與真實 logit 正相關
    assert np.corrcoef(off, X[:, 0])[0, 1] > 0.5
    # offset 只吃 X：特徵清單含任何壓力成分就丟錯
    with pytest.raises(AssertionError, match="壓力成分"):
        pr.crossfit_logits(X[:, :2], y, cluster, 5, ["a", pr.COMPONENT_NAMES[0]])


def test_split_slope_recovers_two_slopes(torch_mod):
    torch = torch_mod
    rng = np.random.default_rng(32)
    n = 60000
    P = rng.normal(0, 1, n)
    act = (rng.random(n) < 0.3).astype(float)
    eta = -2.5 + np.where(act > 0, 1.5, -0.4) * P  # 活躍的斜率 +1.5、不活躍的 −0.4（符號相反）
    y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(float)
    f64 = torch.float64
    Zb = torch.ones((n, 1), dtype=f64)
    beta, nll = pr.fit_split_slope(Zb, torch.as_tensor(y, dtype=f64), torch.as_tensor(P, dtype=f64), torch.as_tensor(act, dtype=f64), torch.zeros(1, dtype=f64), 0.1)
    assert beta[1].item() == pytest.approx(1.5, abs=0.15) and beta[2].item() == pytest.approx(-0.4, abs=0.15)
    b1, nll1 = pr.newton_logit(torch.cat([Zb, torch.as_tensor(P, dtype=f64)[:, None]], 1), torch.as_tensor(y, dtype=f64))
    assert nll < nll1 - 10  # 分兩個斜率（H1x）的擬合比共用一個斜率好很多（放寬 = 巢狀，不會更差）


def test_activity_report_and_ladder_chains_on_synthetic_folds():
    rng = np.random.default_rng(33)
    folds = {}
    act: dict[str, np.ndarray] = {}
    for k in range(2):
        n = 6000
        flag = rng.random(n) < 0.3  # 同一組旗標：造 H1x′ 的逐層倍率，也傳給 activity_report
        base = np.where(flag, 0.4, 0.05) * rng.gamma(2.0, 0.5, n)
        act[f"F{k}"] = flag
        folds[f"F{k}"] = {"nll": {"H0p": base.astype(np.float32), "H1p": (base * 0.98).astype(np.float32), "H1xp": (base * np.where(flag, 0.95, 0.99)).astype(np.float32),
                                  "H2p": (base * 0.97).astype(np.float32), "HG": (base * 0.9).astype(np.float32), "H0": (base * 1.01).astype(np.float32), "H1": (base * 0.99).astype(np.float32)},
                          "cluster_ev": rng.integers(0, 300, n), "y_ev": (rng.random(n) < 0.1).astype(np.int8)}
    rep = pr.activity_report(folds, act, 100)
    # 相對改善 = (NLL_H0′ − NLL_模型) ÷ NLL_H0′。每一層的倍率是常數，所以手算值不依賴抽樣：
    #   H1′ 全層 ×0.98 → 0.02；H1x′ 活躍 ×0.95 → 0.05、不活躍 ×0.99 → 0.01；H2′ ×0.97 → 0.03；HG ×0.9 → 0.10
    #   H1x′ 對 H1′ = 1 − 倍率 ÷ 0.98：活躍 1 − 0.95/0.98 = 0.030612、不活躍 1 − 0.99/0.98 = −0.010204
    want = {"active13": {"H1p": 0.02, "H1xp": 0.05, "H2p": 0.03, "HG": 0.10, "H1xp_vs_H1p": 1 - 0.95 / 0.98},
            "inactive13": {"H1p": 0.02, "H1xp": 0.01, "H2p": 0.03, "HG": 0.10, "H1xp_vs_H1p": 1 - 0.99 / 0.98}}
    for k, flag_value in (("active13", True), ("inactive13", False)):
        assert rep[k]["rows"] == sum(int((act[q] == flag_value).sum()) for q in folds) > 100
        for m in ("H1p", "H1xp", "H2p", "HG"):
            assert rep[k]["rel_vs_base"][m]["value"] == pytest.approx(want[k][m], abs=1e-5), (k, m)
        assert rep[k]["rel_extra"]["H1xp_vs_H1p"]["value"] == pytest.approx(want[k]["H1xp_vs_H1p"], abs=1e-5), k
    assert rep["active13"]["rel_extra"]["H1xp_vs_H1p"]["value"] > 0 > rep["inactive13"]["rel_extra"]["H1xp_vs_H1p"]["value"]  # 兩層的符號相反：旗標確實是同一組
    assert rep["active13"]["rows"] + rep["inactive13"]["rows"] == sum(len(f["y_ev"]) for f in folds.values())
    lad = pr.ladder_report(folds, 100)
    c = lad["comparisons"]
    assert c["H1p_vs_H0p"]["chain"] == "primary" and c["H1_vs_H0"]["chain"] == "secondary" and c["H1p_vs_H0p"]["verdict"] == "成功"  # 2% > 0.5% 門檻
    assert c["H1xp_vs_H1p"]["chain"] == "extra" and "H2p_vs_H0p" in c and c["HG_vs_H0p"]["rel"]["value"] == pytest.approx(0.1, abs=1e-3)
    assert "H1bp_vs_H1p" not in c  # 缺的模型不比較


@pytest.mark.parametrize("part,folds,outcomes,gbm,lin,ok", [
    ("B", pr.FOLDS, ("Y1", "Y2"), True, True, True),
    ("B", tuple(reversed(pr.FOLDS)), ("Y2", "Y1"), True, True, True),  # 順序不影響
    ("B", pr.FOLDS[:2], ("Y1", "Y2"), True, True, False),  # 折的子集
    ("B", pr.FOLDS, ("Y1",), True, True, False),  # 只有 Y1
    ("B", pr.FOLDS, ("Y1", "Y2", "Y3"), True, True, False),  # 多出來的結果也不是已發表的那一組
    ("B", pr.FOLDS, ("Y1", "Y2"), False, True, False),  # --no-gbm
    ("B", pr.FOLDS, ("Y1", "Y2"), True, False, False),  # --no-linear
    ("B", pr.QUICK_FOLDS, ("Y1", "Y2"), True, True, False),
    ("B2", pr.FOLDS, ("Y1", "Y2"), True, True, True),
    ("B2", pr.FOLDS, ("Y1", "Y2"), False, False, True),  # B2 / auc 不看 GBM 與線性
    ("B2", pr.FOLDS[:3], ("Y1", "Y2"), True, True, False),
    ("auc", pr.FOLDS, ("Y1", "Y2"), True, True, True),
    ("auc", pr.FOLDS, ("Y2",), True, True, False),
    ("A", (), (), True, True, True),
])
def test_is_complete_run_only_full_runs_may_update_the_published_json(part, folds, outcomes, gbm, lin, ok):
    got, why = pr.is_complete_run(part, folds, outcomes, gbm, lin)
    assert got is ok
    assert (why == "") == ok  # 不完整時一定附原因
    with pytest.raises(ValueError):
        pr.is_complete_run("svg", folds, outcomes)


def _fake_res(n: int = 5) -> dict:
    z = np.zeros(0, np.int64)
    return {"ev_g": np.arange(n, dtype=np.int64), "y_ev": np.ones(n, np.int8), "cluster_ev": np.arange(n, dtype=np.int64), "week_ev": np.full(n, 3, np.int32),
            "h2_cid": z, "h2_u": z.astype(np.float32), "h2p_cid": z, "h2p_u": z.astype(np.float32), "nll": {"H0p": np.linspace(0.1, 0.5, n, dtype=np.float32)},
            "fit_nll": {"H0p": 0.2}, "diag": {"seconds": {"total": 1}}}


def test_fold_cache_fingerprint_reuse_mismatch_and_legacy(tmp_path, capsys):
    path = tmp_path / "full" / "fold_2021Q4_Y1.npz"
    cfg = pr.cache_settings("fold", "cuda", with_gbm=True, linear=True, quick=False, split_half=True)
    pr.save_fold(path, _fake_res(), cfg)
    assert sorted(p.name for p in path.parent.iterdir()) == ["fold_2021Q4_Y1.npz"]  # 沒有留下 .part 暫存檔
    assert pr.read_cache_settings(path)["cache_version"] == pr.CACHE_VERSION
    # 同一組設定（裝置寫成 cuda:0 也算 cuda）→ 沿用，陣列與型別不變
    same = pr.cache_settings("fold", "cuda:0", with_gbm=True, linear=True, quick=False, split_half=True)
    r = pr.load_cached_fold(path, same)
    assert r is not None and r["y_ev"].dtype == np.int8 and r["week_ev"].dtype == np.int32 and r["nll"]["H0p"].dtype == np.float32
    assert np.array_equal(r["nll"]["H0p"], _fake_res()["nll"]["H0p"]) and r["fit_nll"] == {"H0p": 0.2} and "__settings__" not in r
    # 任何一項設定不同 → None（重算），日誌說明哪一項
    for change in ({"with_gbm": False}, {"linear": False}, {"split_half": False}, {"quick": True}):
        capsys.readouterr()
        assert pr.load_cached_fold(path, {**same, **change}) is None
        assert "設定和這次不同" in capsys.readouterr().out
    assert pr.load_cached_fold(path, pr.cache_settings("fold", "cpu", with_gbm=True, linear=True, quick=False, split_half=True)) is None  # 裝置不同
    assert pr.load_cached_fold(path, {**same, "cache_version": pr.CACHE_VERSION + 1}) is None  # 版本不同
    assert pr.load_cached_fold(path, same, force=True) is None  # --force
    assert pr.load_cached_fold(tmp_path / "nope.npz", same) is None
    # 舊快取（沒有指紋）：照用、警告、檔案還在
    legacy = tmp_path / "full" / "fold_2020Q1_Y1.npz"
    pr.save_fold(legacy, _fake_res())
    assert pr.read_cache_settings(legacy) is None
    capsys.readouterr()
    r2 = pr.load_cached_fold(legacy, {**same, "with_gbm": False})
    out = capsys.readouterr().out
    assert r2 is not None and legacy.exists() and "沒有設定指紋的舊快取" in out and r2["fit_nll"] == {"H0p": 0.2}
    assert pr.load_cached_fold(legacy, same, force=True) is None  # force 對舊快取同樣有效


def test_save_fold_is_atomic_and_overwrites_in_place(tmp_path, monkeypatch):
    path = tmp_path / "fold_x_Y1.npz"
    pr.save_fold(path, _fake_res(5), pr.cache_settings("fold", "cpu"))
    first = pr.load_fold(path)
    pr.save_fold(path, _fake_res(7), pr.cache_settings("fold", "cpu"))  # 蓋掉既有的檔（Windows 上讀過的檔不能還開著）
    assert len(pr.load_fold(path)["y_ev"]) == 7 and len(first["y_ev"]) == 5
    assert [p.name for p in tmp_path.iterdir()] == ["fold_x_Y1.npz"]
    # 寫到一半失敗：原檔不變、不留暫存檔
    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(pr.np, "savez_compressed", boom)
    with pytest.raises(OSError):
        pr.save_fold(path, _fake_res(9), pr.cache_settings("fold", "cpu"))
    assert len(pr.load_fold(path)["y_ev"]) == 7
    assert [p.name for p in tmp_path.iterdir()] == ["fold_x_Y1.npz"]  # 暫存檔也清掉了


def test_partial_runs_do_not_touch_the_published_json(tmp_path, monkeypatch, capsys):
    import json

    pub = tmp_path / "docs" / "far_pressure.json"
    pub.parent.mkdir(parents=True)
    pub.write_text(json.dumps({"B": "published", "B_auc": "published", "B2_h2conv": "published"}), encoding="utf-8")
    monkeypatch.setattr(pr, "OUT_JSON", pub)
    monkeypatch.setattr(pr, "OUT_DIR", tmp_path / "out")
    monkeypatch.setattr(pr.fj.JointData, "load", classmethod(lambda cls, *a, **k: object()))
    monkeypatch.setattr(pr, "build_store", lambda *a, **k: object())
    monkeypatch.setattr(pr, "pick_device", lambda d: "cpu")
    monkeypatch.setattr(pr, "run_part_b", lambda *a, **k: {"config": {}, "Y1": {}, "Y2": {}})
    monkeypatch.setattr(pr, "run_part_b_sens_open", lambda *a, **k: {})
    monkeypatch.setattr(pr, "run_part_b2", lambda *a, **k: {"x": 1})
    monkeypatch.setattr(pr, "auc_report", lambda tag, folds, outs: {y: {"diffs": {}} for y in outs})
    published = lambda: json.loads(pub.read_text(encoding="utf-8"))  # noqa: E731
    # 部分執行：已發表的檔不變，暫存檔寫在 OUT_DIR，日誌說明原因
    for args in (["--part", "B", "--folds", "2021Q4"], ["--part", "B", "--outcomes", "Y1"], ["--part", "B", "--no-gbm"], ["--part", "B", "--no-linear"]):
        assert pr.main(args) == 0
        assert published()["B"] == "published", args
        assert "沒有更新 far_pressure.json" in capsys.readouterr().out
    assert pr.main(["--part", "auc", "--folds", "2021Q4"]) == 0
    assert published()["B_auc"] == "published" and (tmp_path / "out" / "far_pressure_auc_partial.json").exists()
    assert (tmp_path / "out" / "far_pressure_B_partial.json").exists() and not (tmp_path / "out" / "far_pressure_B.json").exists()
    # 完整的一次：才更新
    assert pr.main(["--part", "B"]) == 0
    assert published()["B"] == {"config": {}, "Y1": {}, "Y2": {}, "sens_open_cost": {}}
    assert pr.main(["--part", "auc"]) == 0
    assert isinstance(published()["B_auc"], dict)
    # B2：完整與部分
    assert pr.main(["--part", "B2", "--folds", "2021Q4"]) == 0
    assert published()["B2_h2conv"] == "published" and (tmp_path / "out" / "far_pressure_B2_partial.json").exists()
    assert pr.main(["--part", "B2"]) == 0
    assert published()["B2_h2conv"]["x"] == 1


def test_peak_rss_is_reported_in_decimal_gb(monkeypatch):
    psutil = pytest.importorskip("psutil")

    class MI:
        peak_wset = 3_500_000_000
        rss = 1

    monkeypatch.setattr(psutil, "Process", lambda: type("P", (), {"memory_info": staticmethod(lambda: MI())})())
    assert pr.peak_rss_gb() == 3.5  # 除以 1e9（和 far_joint 一致），不是 2**30（那會是 3.26）


def test_search_ranges_were_widened_before_the_full_run():
    assert pr.LAM_BOUNDS == (0.1, 10.0) and pr.ALPHA_BOUNDS == (0.05, 2.0)


def test_comp_prep_is_fit_on_fit_rows_only():
    rng = np.random.default_rng(14)
    M = rng.normal(size=(500, len(pr.COMPONENT_NAMES)))
    M[:50, 3] = np.nan
    cp = pr.CompPrep(pr.COMPONENT_NAMES).fit(M[:300])
    Z = cp.transform(M)
    assert Z.shape[1] == len(pr.COMPONENT_NAMES) + len(cp.nan_cols) and np.isfinite(Z).all()
    assert np.allclose(Z[:300, : len(pr.COMPONENT_NAMES)].mean(0), 0, atol=0.2)
    assert np.abs(Z).max() <= 6.0


# ---------------------------------------------------------------------------------------------
# 圖（SVG 可解析、文字在畫布內、寬 ≤ 950）
# ---------------------------------------------------------------------------------------------


def fake_a():
    groups = lambda n, base, slope: [{"g": j, "label": f"D{j + 1}", "n": 1000 + 10 * j, "rate": {k: base + slope * j for k in pr.Y_NAMES}} for j in range(n)]  # noqa: E731
    def comp(kind, n):
        gs = groups(n, 0.015, 0.0008)
        for j, g in enumerate(gs):
            g["rel_ref"] = None if j in (n // 2 - 1, n // 2) else {"rel": {"Y1": 0.1 * (j - n // 2)}, "ci_cluster_Y1": [-0.2, 0.3], "ci_week_block_Y1": [-0.3, 0.4]}
        return comp_base(kind, gs, [n // 2 - 1, n // 2] if kind == "decile" else [0])

    comp_base = lambda kind, gs, ref: {"kind": kind, "groups": gs, "ref_groups": ref, "contrast": {"top_vs_bottom": {"rel": {"Y1": 0.4}, "ci_cluster": {"Y1": [0.1, 0.7]}, "ci_week_block": {"Y1": [0.0, 0.8]}, "perm_y1": {"p": 0.003}}}}  # noqa: E731
    main = {}
    for name in pr.COMPONENT_NAMES:
        main[name] = comp("binary" if name in pr.BINARY_COMPONENTS else "category" if name == "stuck_weeks" else "decile", 2 if name in pr.BINARY_COMPONENTS else 5 if name == "stuck_weeks" else 10)
    cells = [{"depth": d, "stall": s, "n": 500 if (d, s) != (0, 0) else 10, "rate": {k: 0.01 + 0.002 * d - 0.001 * s for k in pr.Y_NAMES}, "y1_ci": [0.005, 0.02]} for d in range(5) for s in range(5)]
    return {"scope": {"base_rate": {"Y1": 0.016}, "pop_rows": 2845711}, "main": main, "extra": {"n_holdings": comp("category", 5)}, "grid2d": {"stall_labels": pr.STALL_LABELS, "cells": cells}}


def fake_b():
    cmp_ = lambda v, lo, hi, vd: {"rel": {"value": v, "lo": lo, "hi": hi}, "n_bad_folds": 0, "verdict": vd}  # noqa: E731
    comps = {"H1p_vs_H0p": cmp_(0.012, 0.008, 0.016, "成功"), "H1bp_vs_H1p": cmp_(0.001, -0.0005, 0.0025, "無法判定"), "H2p_vs_H1bp": cmp_(0.004, 0.001, 0.007, "成功"), "H3p_vs_H1bp": cmp_(-0.01, -0.015, -0.005, "較差"),
             "H4p_vs_H3p": cmp_(0.0002, -0.0001, 0.0005, "無法判定"), "H1bp_vs_H0p": cmp_(0.013, 0.009, 0.017, "成功"), "H2p_vs_H0p": cmp_(0.017, 0.012, 0.022, "成功"), "H3p_vs_H0p": cmp_(0.002, 0.0, 0.004, "成功"),
             "H4p_vs_H0p": cmp_(0.0022, 0.0, 0.0044, "成功"), "HG_vs_H0p": cmp_(0.03, 0.02, 0.04, "成功"), "H1xp_vs_H1p": cmp_(0.003, 0.001, 0.005, "成功")}
    chosen = {"rho=0.5,h=13": 4, "rho=1.0,h=52": 2, "rho=0.0,h=4": 2}
    surf = {"rhos": list(pr.RHOS), "half_lives": list(pr.HALF_LIVES), "mean_ll_diff_vs_best": (-np.abs(np.random.default_rng(0).normal(0, 3e-5, (5, 4)))).tolist(), "chosen_counts": chosen,
            "param_ranges": {"lam": [0.2, 5.0], "alpha": [0.3, 1.2], "b": [0.1, 2.0]}, "boundary_counts": {"lam_low": 1, "lam_high": 2, "alpha_low": 3, "alpha_high": 0, "n_folds": 8}}
    y = {"ladder": {"comparisons": comps}, "surface": surf}
    return {"Y1": y, "Y2": {"ladder": {"comparisons": {k: cmp_(v["rel"]["value"] * 0.5, v["rel"]["lo"] * 0.5, v["rel"]["hi"] * 0.5, v["verdict"]) for k, v in comps.items()}}, "surface": surf}}


@pytest.mark.parametrize("builder", ["response", "surface", "ladder"])
def test_svgs_parse_stay_inside_canvas_and_are_at_most_950_wide(builder):
    svg = {"response": lambda: pr.response_svg(fake_a()), "surface": lambda: pr.surface_svg(fake_b()), "ladder": lambda: pr.ladder_svg(fake_b())}[builder]()
    root = ET.fromstring(svg)
    W, H = float(root.get("width")), float(root.get("height"))
    assert W <= 950 and root.get("viewBox") == f"0 0 {int(W)} {int(H)}"
    for x0, y0, x1, y1 in fc.svg_text_boxes(svg):
        assert x0 >= -1 and x1 <= W + 1 and y0 >= -1 and y1 <= H + 1, (x0, y0, x1, y1)
    assert "<script" not in svg and "http://" not in svg.replace("http://www.w3.org/2000/svg", "")  # 純 SVG、文字內嵌、不引用外部資源


def test_write_figures_reads_only_the_result_json(tmp_path):
    import json

    src = tmp_path / "res.json"
    src.write_text(json.dumps({"A": fake_a(), "B": fake_b()}), encoding="utf-8")
    paths = pr.write_figures(src, tmp_path / "fig")
    assert sorted(p.name for p in paths) == ["ladder.svg", "response.svg", "surface.svg"]
    for p in paths:
        ET.fromstring(p.read_text(encoding="utf-8"))

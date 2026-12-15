"""scripts/experiments/persona_bias_real.py 的測試：用合成資料，不讀真實資料、不依賴 outputs/、不訓練模型。

重點：已知答案檢查（模擬器的交易紀錄丟進真實這一邊的整理程式，每人計數要和 pb.trader_table 一致）、
各個定義的手算小例子、吉尼係數、配對重抽、判定規則、可讀條件。
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))
import persona_bias as pb  # noqa: E402
import persona_bias_real as pbr  # noqa: E402

nan = float("nan")


# ---------------------------------------------------------------- 合成世界

def holey_world(A=10, W=90, seed=0, hole=0.12, S=6) -> pb.World:
    """有缺值的價格（pxf 往後填補，第 0 週一定有價格）：讓「沒價格」的分支都走得到。"""
    rng = np.random.default_rng(seed)
    price = 50.0 * np.exp(np.cumsum(rng.normal(0.0, 0.04, (A, W)), axis=1))
    price[rng.random((A, W)) < hole] = np.nan
    price[:, 0] = 50.0
    pxf = pd.DataFrame(price.T).ffill().to_numpy().T.copy()
    ptr = np.arange(S + 1) * 3
    asset = np.concatenate([rng.choice(A, 3, replace=False) for _ in range(S)])
    return pb.World(price=price, pxf=pxf, cat=np.arange(A) % 3, mret1=rng.normal(0, 0.02, W), mret4=rng.normal(0, 0.04, W), mdd13=-np.abs(rng.normal(0, 0.03, W)),
                    pop4=rng.integers(0, 30, (A, W)).astype(float), week_start=pd.DatetimeIndex(pb.START + pd.to_timedelta(np.arange(W) * 7, unit="D")),
                    init_ptr=ptr, init_asset=asset, init_w=np.full(S * 3, 1 / 3), init_age=np.full(S * 3, 10), init_flags=np.zeros((S, 13), dtype=np.int8),
                    init_wsl=np.full(S, 20.0), init_lastbuy=np.full(S, np.nan))


def tiny_world(price: np.ndarray, cat=None, pop4=None) -> pb.World:
    A, W = price.shape
    pxf = pd.DataFrame(price.T).ffill().to_numpy().T.copy()
    return pb.World(price=price, pxf=pxf, cat=np.arange(A) % 3 if cat is None else np.asarray(cat), mret1=np.zeros(W), mret4=np.zeros(W), mdd13=np.zeros(W),
                    pop4=np.zeros((A, W)) if pop4 is None else pop4, week_start=pd.DatetimeIndex(pb.START + pd.to_timedelta(np.arange(W) * 7, unit="D")),
                    init_ptr=np.array([0]), init_asset=np.zeros(0, dtype=int), init_w=np.zeros(0), init_age=np.zeros(0, dtype=int),
                    init_flags=np.zeros((0, 13), dtype=np.int8), init_wsl=np.zeros(0), init_lastbuy=np.zeros(0))


class StubBase(pb.BaseModels):
    def __init__(self, p_trade=0.35):
        self.p_trade = p_trade
        self.bucket_typical = np.array([20.0, 50.0, 100.0, 200.0, 400.0])
        self.frac_means = np.array([0.25, 0.75, 1.0])
        self.pop_mu, self.pop_sd = 1.0, 1.0

    def trade(self, X): return np.full(len(X), self.p_trade)
    def ttype(self, X): return np.tile([0.4, 0.4, 0.2], (len(X), 1))
    def sell(self, X): return np.full(len(X), 0.3)
    def sell_frac(self, X): return np.tile([0.3, 0.3, 0.4], (len(X), 1))
    def buy(self, X): return np.full(len(X), 0.1)
    def bucket(self, X): return np.full((len(X), 5), 0.2)


def mixed_traders(n=200, seed=1) -> pb.Traders:
    """各種偏差、活動水準、金額等級混著，讓傾斜的路徑都走得到。"""
    rng = np.random.default_rng(seed)
    specs = [{b: int(rng.integers(-2, 3)) for b in pb.BIASES} | {"activity": int(rng.integers(-1, 2)), "amount": int(rng.integers(-1, 2))} for _ in range(n)]
    z = np.zeros(n, dtype=int)
    return pb.pack(specs, rng.integers(0, 6, n), z, np.arange(n), z, ["mix"], z)


def ev(rows) -> pd.DataFrame:
    """rows：(src, week, asset, side, amount, price, units, frac)，缺的用 nan。"""
    df = pd.DataFrame(rows, columns=pbr.EVENT_COLS)
    return df.astype({"src": np.int64, "week": np.int64, "asset": np.int64, "side": np.int64})


def buy(src, week, asset, amount, price):
    return (src, week, asset, 1, amount, price, nan, nan)


def sell(src, week, asset, units=nan, frac=nan):
    return (src, week, asset, 0, nan, nan, units, frac)


def init_df(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["src", "asset", "units"]).astype({"src": np.int64, "asset": np.int64})


# ---------------------------------------------------------------- 已知答案檢查

@pytest.mark.parametrize("traders,seed", [("control", 3), ("mixed", 5)])
def test_known_answer_simulated_events_through_real_side_reproduce_trader_table(traders, seed):
    world, base = holey_world(), StubBase()
    if traders == "control":
        z = np.zeros(150, dtype=int)
        tr = pb.pack([{}] * 150, np.random.default_rng(0).integers(0, 6, 150), z, np.arange(150), z, ["c"], z)
    else:
        tr = mixed_traders()
    w_first, w_last = 10, 89
    res = pb.simulate(world, base, tr, w_first, w_last, seed=seed)
    windows = {"y": pb.window_mask(world.week_start, w_first, w_last, pd.Timestamp("2018-06-01"), pd.Timestamp("2018-12-31"))}
    sim_tab = pb.trader_table(res, world)
    for k, v in pbr.window_columns(res.traded, windows).items():
        sim_tab[k] = v
    events, init = pbr.sim_to_events(res, world)
    rs = pbr.real_side_counts(events, init, tr.n, world, w_first, w_last, windows)
    ka = pbr.compare_counts(sim_tab, rs.tab)
    assert ka["passed"], ka["max_abs_diff"]
    assert all(ka["max_abs_diff"][c] == 0.0 for c in pbr.COUNT_COLS if c not in pbr.FLOAT_COLS)
    assert ka["max_abs_diff"]["buys_r4_sum"] <= pbr.KNOWN_TOL
    assert np.array_equal(rs.traded, res.traded)
    assert (sim_tab["trade_weeks_y"] == rs.tab["trade_weeks_y"]).all()
    # 這個世界要真的走過各個分支，不然一致沒有意義
    assert sim_tab["n_sells"].sum() > 100 and sim_tab["n_buys"].sum() > 200
    assert sim_tab[["RG", "RL", "PG", "PL"]].sum().min() > 0
    assert sim_tab["buys_held"].sum() > 0 and sim_tab["buys_losing"].sum() > 0 and sim_tab["buys_famil"].sum() > sim_tab["buys_held"].sum()
    assert sim_tab["buys_top5_real"].sum() > 0 and sim_tab["sells_near"].sum() > 0 and sim_tab["buys_r4_n"].sum() < sim_tab["n_buys"].sum()
    assert rs.diag["sell_untracked"] == 0 and rs.diag["sell_exceeds_held"] == 0  # 模擬器自己的紀錄不該有「賣沒有的東西」


def test_known_answer_detects_a_wrong_definition():
    """把一個事件改掉，一致性檢查要抓得到（檢查本身有效）。"""
    world, base = holey_world(), StubBase()
    tr = mixed_traders(80)
    res = pb.simulate(world, base, tr, 10, 89, seed=2)
    sim_tab = pb.trader_table(res, world)
    events, init = pbr.sim_to_events(res, world)
    i = events.index[events["side"] == 0][0]
    events.loc[i, "frac"] = 0.01 if events.loc[i, "frac"] > 0.5 else 1.0
    rs = pbr.real_side_counts(events, init, tr.n, world, 10, 89)
    assert not pbr.compare_counts(sim_tab, rs.tab)["passed"]


# ---------------------------------------------------------------- 手算小例子

def week_prices(A, W, **rows):
    p = np.full((A, W), 10.0)
    for k, v in rows.items():
        for w, x in v.items():
            p[int(k[1:]), w] = x
    return p


def test_cost_is_reset_to_start_week_price_then_average_cost():
    # 資產 0：起始週（第 9 週）價格 5 → 成本 5；第 10 週賣一半（收盤 6 > 5 → 實現賺）；第 11 週買 60（成交價 6，收盤 5.7）→ 剩 5 + 10 = 15 單位，成本 (5·5 + 60)/15
    price = week_prices(2, 30, a0={9: 5.0, 10: 6.0, 11: 5.7, 12: 5.5})
    world = tiny_world(price)
    events = ev([sell(0, 10, 0, frac=0.5), buy(0, 11, 0, 60.0, 6.0), sell(0, 12, 0, frac=1.0)])
    rs = pbr.real_side_counts(events, init_df([(0, 0, 10.0)]), 1, world, 10, 29)
    t = rs.tab.iloc[0]
    assert (t["RG"], t["RL"], t["PG"], t["PL"]) == (1, 1, 0, 0)  # 第 10 週賺（6 > 5）；第 12 週賠（5.5 < 85/15 = 5.667）
    assert t["n_sells"] == 2 and t["n_buys"] == 1 and t["trade_weeks"] == 3
    assert t["sells_near"] == 2.0  # 第 10 週：前週收盤 5 對成本 5 → 0%；第 12 週：5.7 / 5.667 − 1 = 0.6%
    assert t["buys_held"] == 1.0 and t["buys_losing"] == 0.0  # 第 11 週買進時持有，前週收盤 6 > 5 不虧
    assert t["sum_nhold"] == 2  # 第 10、11 週末各持有 1 檔；第 12 週賣光，之後 0 檔


def test_sum_nhold_counts_end_of_week_holdings():
    price = week_prices(3, 30)
    world = tiny_world(price)
    events = ev([sell(0, 12, 0, frac=1.0), buy(0, 15, 2, 100.0, 10.0)])
    rs = pbr.real_side_counts(events, init_df([(0, 0, 10.0), (0, 1, 5.0)]), 1, world, 10, 19)
    # 第 10、11 週末 2 檔；第 12–14 週末 1 檔；第 15–19 週末 2 檔
    assert rs.tab["sum_nhold"].iloc[0] == 2 * 2 + 1 * 3 + 2 * 5


def test_multiple_buys_in_one_week_share_a_total_weight_of_one():
    A, W = 8, 30
    price = week_prices(A, W, a1={5: 10.0, 9: 11.0}, a6={5: nan, 9: 9.0})  # 資產 1 的 4 週報酬 +10%；資產 6 的 4 週前沒價格 → r4 缺值
    pop4 = np.zeros((A, W))
    pop4[:5, 9] = [9, 8, 7, 6, 5]  # 第 10 週的前 5 熱門 = 資產 0..4
    world = tiny_world(price, pop4=pop4)
    rs = pbr.real_side_counts(ev([buy(0, 10, 1, 50.0, 11.0), buy(0, 10, 6, 50.0, 9.0)]), init_df([(0, 3, 4.0)]), 1, world, 10, 19)
    t = rs.tab.iloc[0]
    assert t["n_buys"] == 1 and t["trade_weeks"] == 1
    assert t["buys_top5_real"] == pytest.approx(0.5)  # 資產 1 在前 5、資產 6 不在
    assert t["buys_r4_n"] == pytest.approx(0.5) and t["buys_r4_sum"] == pytest.approx(0.5 * (11.0 / 10.0 - 1.0))  # 缺值的那檔不進分母
    assert t["buys_famil"] == pytest.approx(0.5)  # 資產 6 與持有的資產 3 同類別（都是 0），資產 1 不是
    assert t["buys_held"] == 0.0 and t["buys_losing"] == 0.0
    assert t["sum_nhold"] == 3 * 10  # 起始 1 檔 + 買 2 檔，整段 10 週都是 3 檔


def test_buy_held_loser_counts_as_losing_held_and_familiar():
    price = week_prices(4, 30, a3={9: 10.0, 10: 8.0})
    world = tiny_world(price)
    rs = pbr.real_side_counts(ev([buy(0, 11, 3, 40.0, 9.0)]), init_df([(0, 3, 4.0)]), 1, world, 10, 15)
    t = rs.tab.iloc[0]  # 成本重設成 10；前一週（第 10 週）收盤 8 → 虧損
    assert (t["buys_losing"], t["buys_held"], t["buys_famil"]) == (1.0, 1.0, 1.0)


def test_multiple_sells_in_one_week_each_count_as_realised_and_the_rest_as_paper():
    # 三檔起始成本都 10（第 9 週價格）；第 10 週收盤 12、8、11、10、NaN：賣 0 和 1，持有 2（賺）、3（持平）、4（沒價格）
    price = week_prices(5, 30, a0={10: 12.0}, a1={10: 8.0}, a2={10: 11.0}, a3={10: 10.0}, a4={10: nan})
    world = tiny_world(price)
    events = ev([sell(0, 10, 0, frac=1.0), sell(0, 10, 1, frac=1.0)])
    rs = pbr.real_side_counts(events, init_df([(0, a, 10.0) for a in range(5)]), 1, world, 10, 15)
    t = rs.tab.iloc[0]
    assert (t["RG"], t["RL"], t["PG"], t["PL"]) == (1, 1, 1, 0)  # 持平與沒價格的不算
    assert t["n_sells"] == 1 and t["sells_near"] == pytest.approx(1.0)  # 前一週收盤 = 成本 → 兩檔都在成本附近，各 1/2
    assert t["sum_nhold"] == 3 * 6


def test_sell_of_untracked_asset_and_oversell_and_unpriced_week_are_counted_in_diagnostics():
    price = week_prices(3, 30, a1={10: nan})
    world = tiny_world(price)
    events = ev([sell(0, 10, 2, units=5.0), sell(0, 10, 1, units=1.0), sell(0, 11, 0, units=99.0)])
    rs = pbr.real_side_counts(events, init_df([(0, 0, 10.0), (0, 1, 10.0)]), 1, world, 10, 15)
    d, t = rs.diag, rs.tab.iloc[0]
    assert (d["sell_events"], d["sell_untracked"], d["sell_exceeds_held"], d["sell_unpriced_week"]) == (3, 1, 1, 1)
    assert t["n_sells"] == 2 and t["trade_weeks"] == 2  # 兩週都有賣出動作（活動算數）；沒持有的那筆不進 Odean
    assert t["RG"] + t["RL"] + t["PG"] + t["PL"] == 0  # 價格都等於成本 → 沒有賺賠
    assert t["sells_near"] == pytest.approx(1.5)  # 第 10 週兩檔各 1/2：沒持有的資產 2 不算、資產 1 在成本 → 0.5；第 11 週賣光資產 0 → 1
    assert t["sum_nhold"] == 2 + 1 * 5  # 第 10 週末 2 檔（資產 1 只賣一成）；第 11 週起只剩資產 1


def test_same_week_buy_then_sell_when_not_held_at_week_start_counts_the_sale_as_realised():
    # 週初沒持有，同週買 10 單位（金額 100、成交價 10）賣 4 單位；當週收盤 12 > 買進後成本 10 → 實現賺
    price = week_prices(2, 30, a0={10: 12.0})
    world = tiny_world(price)
    rs = pbr.real_side_counts(ev([buy(0, 10, 0, 100.0, 10.0), sell(0, 10, 0, units=4.0)]), init_df([]), 1, world, 10, 12)
    t, d = rs.tab.iloc[0], rs.diag
    assert d["same_week_buy_then_sell"] == 1 and d["sell_untracked"] == 0 and d["sell_exceeds_held"] == 0
    assert (t["RG"], t["RL"], t["PG"], t["PL"]) == (1, 0, 0, 0)
    assert t["n_buys"] == 1 and t["n_sells"] == 1 and t["trade_weeks"] == 1
    assert t["buys_held"] == 0.0 and t["buys_famil"] == 0.0  # 買進特徵用週初狀態：沒持有
    assert t["sells_near"] == 1.0  # 前一週收盤 10 對買進後成本 10 → 0%
    assert t["sum_nhold"] == 3  # 剩 6 單位，整段都持有


def test_same_week_buy_then_sell_when_start_holding_is_too_small_uses_post_buy_average_cost():
    # 週初持有 3（成本重設 10），同週買 50 元（成交價 20 → 2.5 單位）賣 4：週初不夠 → 先買後賣；買進後成本 (30 + 50)/5.5；收盤 12 低於它 → 實現賠
    price = week_prices(2, 30, a0={10: 12.0})
    world = tiny_world(price)
    rs = pbr.real_side_counts(ev([buy(0, 10, 0, 50.0, 20.0), sell(0, 10, 0, units=4.0)]), init_df([(0, 0, 3.0)]), 1, world, 10, 12)
    t, d = rs.tab.iloc[0], rs.diag
    assert d["same_week_buy_then_sell"] == 1 and d["sell_untracked"] == 0 and d["sell_exceeds_held"] == 0
    assert (t["RG"], t["RL"], t["PG"], t["PL"]) == (0, 1, 0, 0)
    assert t["buys_held"] == 1.0 and t["buys_losing"] == 0.0  # 買進當下（賣出之前）持有，前一週收盤 10 不虧
    assert t["sum_nhold"] == 3  # 1.5 單位還在
    # 賣超過買進後的持有：仍當全賣並計數
    rs2 = pbr.real_side_counts(ev([buy(0, 10, 0, 50.0, 20.0), sell(0, 10, 0, units=9.0)]), init_df([(0, 0, 3.0)]), 1, world, 10, 12)
    assert rs2.diag["same_week_buy_then_sell"] == 1 and rs2.diag["sell_exceeds_held"] == 1 and rs2.tab["sum_nhold"].iloc[0] == 0


def test_same_week_sell_then_buy_when_start_holding_is_enough_is_unchanged():
    # 週初持有 10，同週賣 4 再買 5 → 先賣後買；結果要和用 frac 表達的同一組事件（模擬器格式）一致
    price = week_prices(2, 30, a0={10: 12.0})
    world = tiny_world(price)
    by_units = pbr.real_side_counts(ev([sell(0, 10, 0, units=4.0), buy(0, 10, 0, 50.0, 10.0)]), init_df([(0, 0, 10.0)]), 1, world, 10, 12)
    by_frac = pbr.real_side_counts(ev([sell(0, 10, 0, frac=0.4), buy(0, 10, 0, 50.0, 10.0)]), init_df([(0, 0, 10.0)]), 1, world, 10, 12)
    t = by_units.tab.iloc[0]
    assert by_units.diag["same_week_buy_then_sell"] == 0 and by_units.diag["sell_untracked"] == 0
    assert (t["RG"], t["RL"]) == (1, 0) and t["buys_held"] == 1.0  # 先賣後買：賣完仍持有 6 單位，買進時 held
    pd.testing.assert_frame_equal(by_units.tab, by_frac.tab)


def test_same_week_sell_then_buy_of_one_asset_uses_post_sell_state():
    price = week_prices(2, 30)
    world = tiny_world(price)
    events = ev([sell(0, 10, 0, frac=1.0), buy(0, 10, 0, 30.0, 10.0)])
    rs = pbr.real_side_counts(events, init_df([(0, 0, 10.0)]), 1, world, 10, 12)
    t = rs.tab.iloc[0]
    assert t["buys_held"] == 0.0 and t["n_buys"] == 1 and t["n_sells"] == 1 and t["trade_weeks"] == 1


def test_duplicate_or_out_of_range_events_are_rejected():
    world = tiny_world(week_prices(2, 30))
    with pytest.raises(ValueError, match="多列"):
        pbr.real_side_counts(ev([buy(0, 10, 0, 1.0, 1.0), buy(0, 10, 0, 1.0, 1.0)]), init_df([]), 1, world, 10, 15)
    with pytest.raises(ValueError, match="超出"):
        pbr.real_side_counts(ev([buy(0, 16, 0, 1.0, 1.0)]), init_df([]), 1, world, 10, 15)
    with pytest.raises(ValueError, match="不合法"):
        pbr.real_side_counts(ev([]), init_df([]), 1, world, 10, pb.LAST_WEEK + 1)


def test_window_columns_count_weeks_and_trades_inside_the_window():
    price = week_prices(2, 30)
    world = tiny_world(price)
    mask = np.array([False] * 3 + [True] * 4 + [False] * 3)  # 第 13..16 週
    rs = pbr.real_side_counts(ev([buy(0, 11, 0, 5.0, 10.0), buy(0, 14, 0, 5.0, 10.0), sell(0, 15, 0, frac=0.5)]), init_df([]), 2, world, 10, 19, {"w": mask})
    assert list(rs.tab["weeks_w"]) == [4, 4] and list(rs.tab["trade_weeks_w"]) == [2, 0]


# ---------------------------------------------------------------- 吉尼係數、前一成、百分位

def test_gini():
    assert pbr.gini_sorted(np.array([3.0, 3.0, 3.0, 3.0])) == pytest.approx(0.0)
    assert pbr.gini_sorted(np.zeros(5)) == 0.0  # 全為 0 視為全相等
    x = np.zeros(1000)
    x[-1] = 7.0
    assert pbr.gini_sorted(x) == pytest.approx(0.999)  # (n − 1) / n
    assert pbr.gini_sorted(np.array([1.0, 2.0, 3.0, 4.0])) == pytest.approx(0.25)  # 手算：2·30/(4·10) − 5/4
    assert pbr.gini_sorted(np.array([0.0, 10.0])) == pytest.approx(0.5)
    assert np.isnan(pbr.gini_sorted(np.array([])))
    # 與逐對平均絕對差的定義一致
    v = np.sort(np.random.default_rng(0).integers(0, 20, 60).astype(float))
    pair = np.abs(v[:, None] - v[None, :]).sum() / (2 * len(v) ** 2 * v.mean())
    assert pbr.gini_sorted(v) == pytest.approx(pair)


def test_top_decile_share_and_percentiles():
    x = np.arange(1.0, 11.0)  # 10 人，最多的一成 = 1 人
    assert pbr.top_share_sorted(x) == pytest.approx(10 / 55)
    assert pbr.top_share_sorted(np.arange(1.0, 12.0)) == pytest.approx((10 + 11) / 66)  # 11 人 → ceil(1.1) = 2 人
    assert np.isnan(pbr.top_share_sorted(np.zeros(10)))
    assert pbr.top_share_sorted(np.full(10, 2.0)) == pytest.approx(0.1)
    assert pbr.pct_sorted(np.arange(0.0, 101.0), 90) == pytest.approx(90.0)
    assert np.isnan(pbr.pct_sorted(np.array([]), 50))


# ---------------------------------------------------------------- 指標、可讀條件

def fake_tab(tw, J=155, weeks_y=51, tw_y=None, **extra) -> pd.DataFrame:
    n = len(tw)
    d = {c: np.zeros(n) for c in pbr.COUNT_COLS}
    d.update(weeks=np.full(n, J), trade_weeks=np.asarray(tw, float), crash_weeks=np.full(n, 6), base_weeks=np.full(n, 6), weeks_2021=np.full(n, weeks_y),
            trade_weeks_2021=np.asarray(tw if tw_y is None else tw_y, float))
    d.update({k: np.asarray(v, float) for k, v in extra.items()})
    return pd.DataFrame(d)


def test_metric_values_follow_pooled_ratio_and_shape_definitions():
    tw = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 31])
    g = pbr.make_group("g", fake_tab(tw, tw_y=np.array([0] * 9 + [10])))
    v = pbr.metric_values(g)
    assert v["trade_share"] == pytest.approx(31 / (10 * 155)) and v["share_never_traded"] == pytest.approx(0.9)
    assert v["trade_weeks_gini"] == pytest.approx(0.9) and v["trade_weeks_top10_share"] == pytest.approx(1.0)
    assert v["trade_weeks_p50"] == 0 and v["trade_weeks_p99"] == pytest.approx(0.91 * 31)  # 排序後第 8.91 個位置在 0 與 31 之間
    assert v["trade_share_2021"] == pytest.approx(10 / (10 * 51)) and v["share_never_traded_2021"] == pytest.approx(0.9)
    # 重抽次數 m 的加權結果 = 把人展開之後再算
    m = np.array([2, 0, 1, 0, 0, 0, 0, 0, 0, 3.0])
    expanded = pbr.make_group("e", fake_tab(np.repeat(tw, m.astype(int))))
    a, b = pbr.metric_values(g, m), pbr.metric_values(expanded)
    for k in ("trade_share", "share_never_traded", "trade_weeks_gini", "trade_weeks_top10_share", "trade_weeks_p50", "trade_weeks_p75", "trade_weeks_p90"):
        assert a[k] == pytest.approx(b[k]), k


def test_group_without_a_2021_window_reports_none_for_year_metrics():
    g = pbr.make_group("g", fake_tab([1, 2, 3], weeks_y=0))
    v = pbr.metric_values(g)
    assert np.isnan(v["trade_share_2021"]) and np.isnan(v["trade_weeks_gini_2021"]) and np.isfinite(v["trade_weeks_gini"])


def test_readable_threshold_is_200_events_per_denominator():
    s = {"n_sells": 199, "n_buys": 500, "RG": 150, "PG": 50, "RL": 100, "PL": 99, "crash_trades": 300, "base_trades": 199, "buys_r4_n": 200.0}
    assert not pbr.readable("share_sells_near_cost", s)
    assert pbr.readable("share_sells_near_cost", {**s, "n_sells": 200})
    assert pbr.readable("sell_share_of_actions", s) and pbr.readable("buy_concentration_top5_real", s)
    assert not pbr.readable("pgr_minus_plr", s)  # RL + PL = 199 → 較小的分母不夠
    assert pbr.readable("pgr_minus_plr", {**s, "PL": 100})
    assert not pbr.readable("crash_amplification", s) and not pbr.readable("crash_sell_share", s)  # 對照窗 199
    assert pbr.readable("crash_amplification", {**s, "base_trades": 200})
    assert pbr.readable("trade_share", {}) and pbr.readable("trade_weeks_gini", {}) and pbr.readable("mean_n_holdings", {})
    assert pbr.readable("buy_momentum_r4", s)
    assert not pbr.readable("buy_momentum_r4", {**s, "buys_r4_n": 199.5})


def test_readable_table_uses_group_point_sums():
    g = pbr.make_group("g", fake_tab(np.full(10, 3.0), n_sells=np.full(10, 20.0), n_buys=np.full(10, 19.0)))
    r = pbr.readable_table(g)
    assert r["share_sells_near_cost"] == {"denominator": 200.0, "readable": True}
    assert r["buy_concentration_top5_real"]["readable"] is False and r["buy_concentration_top5_real"]["denominator"] == 190.0


# ---------------------------------------------------------------- 配對重抽、雜訊底線

def test_paired_bootstrap_uses_the_same_indices_for_every_group():
    rng = np.random.default_rng(0)
    tw = rng.poisson(5, 300)
    groups = {"real": pbr.make_group("real", fake_tab(tw)), "control": pbr.make_group("control", fake_tab(tw + 2)), "same": pbr.make_group("same", fake_tab(tw))}
    boots = pbr.paired_bootstrap(groups, 60, seed=1)
    i = pbr.METRIC_NAMES.index("trade_share")
    assert np.allclose(boots["control"][:, i] - boots["real"][:, i], 2 / 155)  # 同一批人：差 = 2 週 / 155，沒有重抽雜訊
    assert np.array_equal(boots["same"], boots["real"], equal_nan=True)
    assert boots["real"][:, i].std() > 0  # 但各次重抽之間有變動
    j = pbr.METRIC_NAMES.index("trade_weeks_gini")
    assert (np.abs(boots["control"][:, j] - boots["real"][:, j]) > 0).any()


def test_bootstrap_interval_contains_the_point_estimate_and_the_truth_in_a_simple_case():
    rng = np.random.default_rng(3)
    tw = rng.poisson(6, 800)
    g = pbr.make_group("real", fake_tab(tw))
    boots = pbr.paired_bootstrap({"real": g}, 400, seed=4)
    i = pbr.METRIC_NAMES.index("trade_share")
    lo, hi = pbr._ci(boots["real"][:, i])
    point = pbr.metric_values(g)["trade_share"]
    assert lo < point < hi and hi - lo < 0.03
    assert lo < 6 / 155 < hi  # 母體真值（Poisson 平均 6 週）
    assert pbr.paired_bootstrap({"real": g}, 5, seed=4)["real"].shape == (5, len(pbr.METRIC_NAMES))
    with pytest.raises(ValueError, match="配對"):
        pbr.paired_bootstrap({"a": g, "b": pbr.make_group("b", fake_tab(tw[:10]))}, 3, seed=1)


def test_noise_floor_is_the_95th_percentile_of_half_split_differences():
    g = pbr.make_group("real", fake_tab(np.random.default_rng(5).poisson(4, 400)))
    f = pbr.noise_floor(g, 100, seed=2)
    assert f["trade_share"] is not None and 0 < f["trade_share"] < 0.02
    assert f["trade_share"] == pbr.noise_floor(g, 100, seed=2)["trade_share"]  # 固定種子可重現


def test_compare_flags_simulator_self_deviation_and_delta_sign():
    rng = np.random.default_rng(6)
    tw = rng.poisson(5, 600)
    real = pbr.make_group("real", fake_tab(tw))
    groups = {"real": real, "control": pbr.make_group("control", fake_tab(tw + 4)), "population": pbr.make_group("population", fake_tab(np.maximum(tw + 1, 0))),
              "far": pbr.make_group("far", fake_tab(tw + 9))}
    points = {k: pbr.metric_vector(g) for k, g in groups.items()}
    readables = {k: pbr.readable_table(g) for k, g in groups.items()}
    boots = pbr.paired_bootstrap(groups, 100, seed=7)
    floor = pbr.noise_floor(real, 50, seed=8)
    c = pbr.compare(points, boots, floor, readables)
    ts = c["trade_share"]
    assert ts["control"]["gap"] == pytest.approx(4 / 155) and ts["control"]["gap_lo"] > 0 and ts["sim_self_deviation"] is True
    assert ts["population"]["delta"] == pytest.approx(1 / 155 - 4 / 155) and ts["population"]["delta_hi"] < 0  # 加了偏差比較接近
    assert ts["far"]["delta"] > 0 and ts["far"]["delta_lo"] > 0
    assert "delta" not in ts["control"]


# ---------------------------------------------------------------- 判定規則

def drow(delta, lo, hi):
    return {"delta": delta, "delta_lo": lo, "delta_hi": hi}


def test_classify_uses_strict_interval_side():
    assert pbr.classify(-0.3, -0.1) == "closer" and pbr.classify(0.1, 0.3) == "farther"
    assert pbr.classify(-0.1, 0.1) == "unclear" and pbr.classify(-0.2, 0.0) == "unclear" and pbr.classify(0.0, 0.2) == "unclear"
    assert pbr.classify(None, 0.1) == "unclear" and pbr.classify(nan, nan) == "unclear"


def test_h1_h2_verdict_words():
    delta = {"trade_weeks_gini": drow(-0.1, -0.15, -0.05), "share_never_traded": drow(-0.05, -0.08, -0.02), "trade_weeks_top10_share": drow(0.02, -0.01, 0.05),
             "trade_share": drow(0.09, 0.07, 0.11)}
    v = pbr.decide(delta, {})
    assert v["H1"]["verdict"] == "成功" and v["H2"]["verdict"] == "較差"
    assert v["H1"]["directions_agree"] is False and v["H1"]["classes_agree"] is False  # 前一成的方向不同，要明說
    assert v["H1"]["auxiliary"]["share_never_traded"]["verdict"] == "成功" and v["H1"]["auxiliary"]["trade_weeks_top10_share"]["verdict"] == "無法判定"
    worse = pbr.decide({"trade_weeks_gini": drow(0.1, 0.05, 0.15), "trade_share": drow(0.0, -0.1, 0.1)}, {})
    assert worse["H1"]["verdict"] == "較差" and worse["H2"]["verdict"] == "無法判定"
    assert pbr.decide({}, {})["H1"]["verdict"] == "無法判定"  # 缺值


def h3_delta(closer=0, farther=0, unclear=0):
    names = iter(pbr.H3_METRICS)
    d = {}
    for _ in range(closer):
        d[next(names)] = drow(-0.1, -0.2, -0.01)
    for _ in range(farther):
        d[next(names)] = drow(0.1, 0.01, 0.2)
    for _ in range(unclear):
        d[next(names)] = drow(0.0, -0.1, 0.1)
    return d


def readable_all(n=10):
    return {m: i < n for i, m in enumerate(pbr.H3_METRICS)}


def test_h3_success_needs_half_closer_and_at_most_one_farther():
    r = pbr.verdict_h3(h3_delta(closer=6, farther=1, unclear=3), readable_all())
    assert r["verdict"] == "成功" and (r["n_readable"], r["n_closer"], r["n_farther"]) == (10, 6, 1)
    assert pbr.verdict_h3(h3_delta(closer=5, farther=2, unclear=3), readable_all())["verdict"] == "未達門檻"  # 較遠 2 個，且沒到一半
    assert pbr.verdict_h3(h3_delta(closer=4, farther=0, unclear=6), readable_all())["verdict"] == "未達門檻"  # 較近不到一半


def test_h3_worse_when_half_are_farther_and_only_readable_metrics_count():
    assert pbr.verdict_h3(h3_delta(closer=2, farther=5, unclear=3), readable_all())["verdict"] == "較差"
    # 不可讀的指標不算：前 6 個可讀，後 4 個（全是較遠）不可讀 → 只看前 6 個
    d = h3_delta(closer=4, unclear=2)
    for m in pbr.H3_METRICS[6:]:
        d[m] = drow(0.1, 0.01, 0.2)
    r = pbr.verdict_h3(d, readable_all(6))
    assert r["verdict"] == "成功" and r["n_readable"] == 6 and r["unreadable_metrics"] == pbr.H3_METRICS[6:]


def test_h3_corner_cases_are_undecided():
    assert pbr.verdict_h3({}, readable_all(0))["verdict"] == "無法判定"  # 沒有可讀的指標
    both = pbr.verdict_h3(h3_delta(closer=1, farther=1), readable_all(2))  # 成功與較差的條件同時成立
    assert both["verdict"] == "無法判定"
    assert pbr.verdict_h3(h3_delta(closer=1, unclear=1), readable_all(2))["verdict"] == "成功"


def test_decide_reports_all_three_hypotheses():
    delta = {**h3_delta(closer=7, unclear=3), "trade_weeks_gini": drow(-0.1, -0.2, -0.05), "share_never_traded": drow(-0.1, -0.2, -0.05),
             "trade_weeks_top10_share": drow(-0.1, -0.2, -0.05), "trade_share": drow(0.1, 0.05, 0.15)}
    v = pbr.decide(delta, readable_all())
    assert (v["H1"]["verdict"], v["H2"]["verdict"], v["H3"]["verdict"]) == ("成功", "較差", "成功")
    assert v["H1"]["directions_agree"] is True and v["H1"]["classes_agree"] is True


# ---------------------------------------------------------------- 模擬四組的建構

def test_group_builders_share_keys_and_taiwan_assignment():
    recs = [{"persona_id": f"p{i}", "levels": {b: (i % 5) - 2 for b in pb.BIASES}, "activity": i % 3 - 1, "amount": 0} for i in range(7)]
    g = pbr.build_groups(50, recs)
    assert set(g) == set(pbr.GROUPS)
    for t in g.values():
        assert np.array_equal(t.init, np.arange(50)) and np.array_equal(t.ukey, np.arange(50)) and t.n_pools == 1
    assert (g["control"].levels == 0).all() and (g["control"].activity == 0).all()
    assert np.abs(g["population"].levels).max() <= 2 and (g["population"].levels != 0).any()
    raw, cen = g["taiwan_raw"], g["taiwan_centered"]
    assert raw.levels.shape == cen.levels.shape == (50, 9) and not np.array_equal(raw.levels, cen.levels)
    again = pbr.build_groups(50, recs)  # 固定種子可重現
    assert np.array_equal(again["population"].levels, g["population"].levels) and np.array_equal(again["taiwan_raw"].levels, raw.levels)
    assert set(pbr.build_groups(10, None)) == {"control", "population"}

"""scripts/experiments/persona_bias.py 的測試：傾斜函式、偏誤特徵的方向、帳本、閉迴路人氣、資料界線、小型端到端模擬。
全部用合成資料與假基準模型；不讀真實資料、不訓練模型（只需要 numpy、pandas）。
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))
import persona_bias as pb  # noqa: E402

LN4 = np.log(4.0)


def lv(**kw) -> np.ndarray:
    """一列等級向量（欄位順序 BIASES）。"""
    a = np.zeros(len(pb.BIASES), dtype=int)
    for k, v in kw.items():
        a[pb.BI[k]] = v
    return a[None, :]


# ---------------------------------------------------------------- 傾斜

def test_tilt_identity_at_beta_zero():
    p = np.array([[0.2, 0.3, 0.5], [0.1, 0.1, 0.8]])
    F = np.array([[1.0, -1.0, 0.3], [0.5, 0.5, -1.0]])
    assert np.array_equal(pb.tilt(p, F, 0.0), p)
    assert np.array_equal(pb.tilt(p, F, np.zeros(2)), p)
    assert np.array_equal(pb.tilt(p, np.stack([F, F], -1), np.zeros((2, 2))), p)


def test_tilt_sums_to_one_and_follows_sign():
    p = np.array([0.25, 0.25, 0.5])
    q = pb.tilt(p, np.array([1.0, 0.0, -1.0]), 0.5)
    assert q.sum() == pytest.approx(1.0)
    assert q[0] > p[0] and q[2] < p[2]


def test_tilt_multiplier_is_clipped():
    p = np.array([0.5, 0.5])
    big = pb.tilt(p, np.array([1.0, 0.0]), 10.0)  # exp(10) 會被夾到 4
    assert big[0] / big[1] == pytest.approx(4.0)
    small = pb.tilt(p, np.array([1.0, 0.0]), -10.0)  # 夾到 0.25
    assert small[0] / small[1] == pytest.approx(0.25)
    lvl2 = pb.tilt(p, np.array([1.0, 0.0]), pb.beta_of(2))  # ±2 級正好 ×4
    assert lvl2[0] / lvl2[1] == pytest.approx(4.0)
    assert pb.beta_of(2) == pytest.approx(LN4)


def test_tilt_multiple_biases_add_exponents_before_clipping():
    p = np.array([[0.5, 0.5]])
    F = np.array([[[1.0, 1.0], [0.0, 0.0]]])  # (1, K=2, B=2)
    q = pb.tilt(p, F, np.array([[LN4 / 2, LN4 / 2]]))  # 兩個 β 相加 = ln4 → ×4
    assert q[0, 0] / q[0, 1] == pytest.approx(4.0)


def test_sample_rows_never_picks_zero_probability():
    p = np.array([[0.0, 0.5, 0.5, 0.0]] * 1000)
    u = np.linspace(0, 0.999999, 1000)
    idx = pb.sample_rows(p, u)
    assert set(np.unique(idx)) <= {1, 2}
    assert (idx == 1).mean() == pytest.approx(0.5, abs=0.01)


# ---------------------------------------------------------------- 偏誤特徵的方向

def test_disposition_sells_winners_first():
    p = np.array([[0.5, 0.5]])
    ret = np.array([[0.2, -0.2]])  # 贏家、輸家
    pos = pb.tilt_sell(p, ret, np.full((1, 2), np.nan), lv(disposition=2))
    neg = pb.tilt_sell(p, ret, np.full((1, 2), np.nan), lv(disposition=-2))
    assert pos[0, 0] > 0.5 > pos[0, 1] and neg[0, 0] < 0.5 < neg[0, 1]
    assert np.array_equal(pb.tilt_sell(p, ret, np.full((1, 2), np.nan), lv()), p)


def test_momentum_chases_winners_and_dip_buyer_does_the_opposite():
    p = np.array([[0.5, 0.5]])
    r4 = np.array([[0.15, -0.15]])
    z = np.zeros((1, 2))
    chase = pb.tilt_buy(p, z.astype(bool), z, r4, z, z.astype(bool), lv(momentum=2), 0.0, 1.0)
    dip = pb.tilt_buy(p, z.astype(bool), z, r4, z, z.astype(bool), lv(momentum=-2), 0.0, 1.0)
    assert chase[0, 0] > chase[0, 1] and dip[0, 0] < dip[0, 1]


def test_panic_raises_trade_and_sell_only_when_market_falls_and_not_when_rising():
    f_down, f_up = pb.f_panic(-0.05), pb.f_panic(0.04)
    assert f_down == 1.0 and f_up == 0.0
    p = np.array([0.04])
    assert pb.tilt_trade(p, lv(panic=2), 0, False, f_down)[0] > p[0]
    assert pb.tilt_trade(p, lv(panic=2), 0, False, f_up)[0] == pytest.approx(p[0])
    pt = np.array([[0.4, 0.4, 0.2]])
    q = pb.tilt_type(pt, lv(panic=2), np.array([1.0]))
    assert q[0, 1] > pt[0, 1] and q[0, 2] > pt[0, 2] and q[0, 0] < pt[0, 0]
    assert np.array_equal(pb.tilt_type(pt, lv(panic=2), np.array([0.0])), pt)


def test_averaging_down_prefers_held_losers():
    p = np.array([[0.25, 0.25, 0.25, 0.25]])  # 持有虧損、持有賺錢、未持有、未持有
    held = np.array([[True, True, False, False]])
    ret = np.array([[-0.1, 0.1, np.nan, np.nan]])
    z = np.zeros((1, 4))
    q = pb.tilt_buy(p, held, ret, z, z, np.zeros((1, 4), bool), lv(averaging_down=2), 0.0, 1.0)
    assert q[0, 0] > 0.25 and q[0, 0] > q[0, 1]
    assert np.array_equal(pb.f_averaging_down(held, ret), np.array([[1.0, 0.0, 0.0, 0.0]]))


def test_breakeven_feature_needs_deep_dip_then_back_to_cost():
    f = pb.f_breakeven(np.array([0.01, 0.01, 0.2, -0.01]), np.array([-0.08, -0.02, -0.08, np.nan]))
    assert f.tolist() == [1.0, 0.0, 0.0, 0.0]
    p = np.array([[0.5, 0.5]])
    ret = np.array([[0.0, 0.0]])
    mn = np.array([[-0.10, -0.01]])
    q = pb.tilt_sell(p, ret, mn, lv(breakeven=2))
    assert q[0, 0] > q[0, 1]


def test_herding_familiarity_overconfidence_inattention_signs():
    z = np.zeros((1, 2))
    q = pb.tilt_buy(np.array([[0.5, 0.5]]), z.astype(bool), z, z, np.array([[2.0, 0.0]]), z.astype(bool), lv(herding=2), 1.0, 1.0)
    assert q[0, 0] > q[0, 1]  # 較熱門的被加權
    q = pb.tilt_buy(np.array([[0.5, 0.5]]), np.array([[True, False]]), z, z, z, np.array([[False, False]]), lv(familiarity=2), 0.0, 1.0)
    assert q[0, 0] > q[0, 1]
    b = pb.tilt_bucket(np.full((1, 5), 0.2), lv(overconfidence=2))
    assert b[0, 4] > b[0, 0] and b.sum() == pytest.approx(1.0)
    assert np.array_equal(pb.tilt_bucket(np.full((1, 5), 0.2), lv()), np.full((1, 5), 0.2))
    p = np.array([0.1])
    assert pb.tilt_trade(p, lv(overconfidence=2), 0, True, 0.0)[0] > p[0]
    assert pb.tilt_trade(p, lv(overconfidence=2), 0, False, 0.0)[0] == pytest.approx(p[0])
    assert pb.tilt_trade(p, lv(inattention=2), 0, False, 0.0)[0] < p[0]
    assert pb.tilt_trade(p, lv(), 2, False, 0.0)[0] > p[0] > pb.tilt_trade(p, lv(), -2, False, 0.0)[0]
    # activity 是無條件的勝算 ×2^level，不被偏誤的夾限吃掉：注意力有限 +2（×1/4）再配 activity +2（×4）→ 回到原值
    assert pb.tilt_trade(p, lv(inattention=2), 2, False, 0.0)[0] == pytest.approx(p[0])
    assert pb.tilt_trade(p, lv(inattention=2), -1, False, 0.0)[0] < pb.tilt_trade(p, lv(inattention=2), 0, False, 0.0)[0]
    assert pb.tilt_trade(p, lv(), 1, False, 0.0)[0] == pytest.approx((0.1 / 0.9 * 2) / (1 + 0.1 / 0.9 * 2))
    assert pb.f_herding(10.0, 0.0, 1.0) == 1.0 and pb.f_momentum(-5.0) == -1.0 and pb.f_disposition(0.05) == pytest.approx(0.5)


# ---------------------------------------------------------------- 帳本

def test_ledger_buy_partial_sell_full_sell_average_cost_and_cash():
    units, cost = np.zeros((2, 3)), np.zeros((2, 3))
    opw = np.zeros((2, 3), dtype=int)
    cash = np.array([1000.0, 50.0])
    rows = np.array([0, 1])
    amt = pb.ledger_buy(units, cost, opw, cash, rows, np.array([1, 1]), np.array([400.0, 400.0]), np.array([10.0, 10.0]), week=7)
    assert amt.tolist() == [400.0, 50.0]  # 第二位受現金上限
    assert units[0, 1] == pytest.approx(40) and cost[0, 1] == pytest.approx(10) and opw[0, 1] == 7
    assert cash.tolist() == [600.0, 0.0] and (cash >= 0).all()
    pb.ledger_buy(units, cost, opw, cash, np.array([0]), np.array([1]), np.array([300.0]), np.array([20.0]), week=9)
    assert units[0, 1] == pytest.approx(55) and cost[0, 1] == pytest.approx((400 + 300) / 55) and opw[0, 1] == 7  # 加碼不改開始週
    c0 = cost[0, 1]
    pb.ledger_sell(units, cost, cash, np.array([0]), np.array([1]), np.array([0.4]), np.array([30.0]))
    assert units[0, 1] == pytest.approx(33) and cost[0, 1] == pytest.approx(c0)  # 部分賣：成本不變
    assert cash[0] == pytest.approx(300 + 22 * 30)
    pb.ledger_sell(units, cost, cash, np.array([0]), np.array([1]), np.array([1.0]), np.array([30.0]))
    assert units[0, 1] == 0 and cost[0, 1] == 0
    pb.ledger_buy(units, cost, opw, cash, np.array([0]), np.array([1]), np.array([100.0]), np.array([5.0]), week=20)
    assert cost[0, 1] == pytest.approx(5.0) and opw[0, 1] == 20  # 全賣後重新買：成本、開始週重算


# ---------------------------------------------------------------- 閉迴路人氣

def test_blended_pop_counts_simulated_buys():
    real = np.array([100.0, 100.0, 0.0])
    sim = np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]])
    out = pb.blended_pop(real, sim, kappa=10.0)
    assert out[0] == pytest.approx(real)  # 沒有模擬買進 = 真實先驗
    assert out[1, 0] > real[0] and out[1, 1] < real[1] and out[1, 2] == pytest.approx(0.0)
    assert out.sum(axis=1) == pytest.approx([200.0, 200.0])


# ---------------------------------------------------------------- 資料界線

def test_no_future_guard_and_week_guard_and_dh_guard():
    ok = pd.DataFrame({"date": pd.to_datetime(["2021-12-31", "2019-01-01"])})
    pb.assert_no_future(ok, "date", "表")
    bad = pd.DataFrame({"date": pd.to_datetime(["2021-12-31", "2022-01-03"])})
    with pytest.raises(ValueError, match="2022"):
        pb.assert_no_future(bad, "date", "表")
    pb.assert_week_ok(pb.LAST_WEEK, "x")
    with pytest.raises(ValueError, match="不可使用"):
        pb.assert_week_ok(pb.LAST_WEEK + 1, "x")
    assert pb.LAST_WEEK == 207 and pb.fp.week_end([pb.LAST_WEEK], pb.START)[0] <= pb.END
    cluster = np.array([0, 1, 2, 3])
    pb.assert_excluded_dh(np.array([0, 1]), cluster, {2, 3}, "客戶")
    with pytest.raises(ValueError, match="DH"):
        pb.assert_excluded_dh(np.array([0, 3]), cluster, {2, 3}, "客戶")


# ---------------------------------------------------------------- 小型端到端

class StubBase(pb.BaseModels):
    """假基準模型：固定機率（不看特徵），好讓偏誤的效果獨立出來。"""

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


def make_world(A=8, W=90, seed=0) -> pb.World:
    rng = np.random.default_rng(seed)
    price = 50.0 * np.exp(np.cumsum(rng.normal(0.0, 0.04, (A, W)), axis=1))
    S = 6
    ptr = np.arange(S + 1) * 3
    asset = np.concatenate([rng.choice(A, 3, replace=False) for _ in range(S)])
    return pb.World(price=price, pxf=price.copy(), cat=np.arange(A) % 3, mret1=rng.normal(0, 0.02, W), mret4=rng.normal(0, 0.04, W), mdd13=-np.abs(rng.normal(0, 0.03, W)),
                    pop4=rng.integers(0, 30, (A, W)).astype(float), week_start=pd.DatetimeIndex(pb.START + pd.to_timedelta(np.arange(W) * 7, unit="D")),
                    init_ptr=ptr, init_asset=asset, init_w=np.full(S * 3, 1 / 3), init_age=np.full(S * 3, 10), init_flags=np.zeros((S, 13), dtype=np.int8),
                    init_wsl=np.full(S, 20.0), init_lastbuy=np.full(S, np.nan))


def paired_traders(level_list, n=150, seed=1, bias="disposition", activity=0) -> pb.Traders:
    rng = np.random.default_rng(seed)
    init = rng.integers(0, 6, n)
    specs, ini, pool, ukey, group = [], [], [], [], []
    for g, level in enumerate(level_list):
        for i in range(n):
            specs.append({bias: level, "activity": activity}); ini.append(init[i]); pool.append(g); ukey.append(i); group.append(g)
    return pb.pack(specs, ini, pool, ukey, group, [f"{bias}={l}" for l in level_list], np.zeros(len(specs), dtype=int))


def test_end_to_end_disposition_raises_pgr_minus_plr():
    world, base = make_world(), StubBase()
    tr = paired_traders([-2, 2], bias="disposition")
    res = pb.simulate(world, base, tr, 10, 89, seed=5)
    tab = pb.trader_table(res, world)
    m = {g: pb.aggregate(tab[tr.group == g].reset_index(drop=True), 0)["pgr_minus_plr"]["value"] for g in (0, 1)}
    assert m[1] > m[0]
    assert res.cash.min() >= 0 and (res.traded.sum() > 100) and res.odean.sum() > 0
    # 帳本：現金不為負、持倉不為負
    assert np.isfinite(res.equity).all()


def test_same_seed_is_deterministic_and_paired_levels_share_noise():
    world, base = make_world(), StubBase()
    tr = paired_traders([0, 0], n=40)  # 兩組等級相同 → 結果完全相同（共用初始狀態與亂數）
    r1 = pb.simulate(world, base, tr, 10, 60, seed=3)
    r2 = pb.simulate(world, base, tr, 10, 60, seed=3)
    assert np.array_equal(r1.equity, r2.equity)
    n = 40
    assert np.array_equal(r1.traded[:n], r1.traded[n:]) and np.array_equal(r1.equity[:n], r1.equity[n:])


def test_activity_level_changes_trade_share_monotonically():
    world, base = make_world(), StubBase(p_trade=0.1)
    share = []
    for a in (-2, 0, 2):
        tr = paired_traders([0], n=200, activity=a)
        res = pb.simulate(world, base, tr, 10, 89, seed=2)
        share.append(res.traded.mean())
    assert share[0] < share[1] < share[2]


def test_closed_loop_pool_buys_count_the_simulated_buys():
    world, base = make_world(), StubBase(p_trade=0.5)
    tr = paired_traders([0], n=100)
    res = pb.simulate(world, base, tr, 10, 60, closed=True, seed=4)
    assert res.pool_buys.sum() == res.bought.sum() == len(res.buys) > 0
    j = res.buys["j"].to_numpy()
    for jj in (3, 20):
        assert res.pool_buys[0, :, jj].sum() == (j == jj).sum()


def test_inattention_lowers_trade_share_and_herding_raises_top5_concentration():
    world, base = make_world(), StubBase(p_trade=0.2)
    tr = paired_traders([-2, 2], bias="inattention", n=200)
    res = pb.simulate(world, base, tr, 10, 89, seed=6)
    assert res.traded[tr.group == 1].mean() < res.traded[tr.group == 0].mean()
    tr = paired_traders([-2, 2], bias="herding", n=200)
    res = pb.simulate(world, base, tr, 10, 89, seed=7)
    tab = pb.trader_table(res, world)
    conc = [pb.aggregate(tab[tr.group == g].reset_index(drop=True), 0)["buy_concentration_top5"]["value"] for g in (0, 1)]
    assert conc[1] > conc[0]


def test_simulate_refuses_weeks_after_cutoff():
    world = make_world(W=90)
    with pytest.raises(ValueError, match="不可使用"):
        pb.simulate(world, StubBase(), paired_traders([0], n=3), 10, pb.LAST_WEEK + 1)


def test_persona_sets_are_well_formed_and_taiwan_loader(tmp_path):
    arch = pb.archetype_traders(n_init=6, n_per=5, reps=2, seed=0)
    assert arch.n == 5 * 9 * 2 and arch.levels.shape == (arch.n, 9) and arch.n_pools == 18
    none = arch.levels[arch.group == 0]
    assert (none == 0).all() and (arch.activity[arch.group == 0] == 0).all()
    herd = arch.group_names.index("羊群型(herding)")
    assert (arch.levels[arch.group == herd][:, pb.BI["herding"]] == 2).all()
    # 配對：同一代的各群組共用初始狀態與亂數鍵
    r0 = arch.rep == 0
    assert np.array_equal(arch.init[r0 & (arch.group == 0)], arch.init[r0 & (arch.group == herd)])
    pop = pb.population_traders(6, 400, 1, seed=1)
    d = pop.levels[:, pb.BI["disposition"]]
    assert abs(pop.levels[:, pb.BI["panic"]].mean()) < 0.15 and d.mean() > 0.3 and np.abs(pop.levels).max() <= 2
    dose = pb.dose_traders("panic", 6, 4, 2, seed=2)
    assert sorted(set(dose.levels[:, pb.BI["panic"]].tolist())) == [-2, -1, 0, 1, 2] and dose.n == 4 * 5 * 2
    f = tmp_path / "records.jsonl"
    assert pb.load_taiwan(f) is None
    rows = ['{"persona_id": "p1", "levels": {"panic": 2, "momentum": -1}, "activity": 1, "amount": -1}',
            '{"persona_id": "p2", "levels": {}, "activity": 0, "amount": 0}']
    f.write_text(chr(10).join(rows) + chr(10), encoding="utf-8")
    recs = pb.load_taiwan(f)
    tw = pb.taiwan_traders(recs, 6, 2, seed=3)
    assert tw.n == 4 and tw.levels[0, pb.BI["panic"]] == 2 and tw.levels[0, pb.BI["momentum"]] == -1 and tw.activity[0] == 1 and tw.amount[0] == -1


def test_centering_taiwanese_levels_moves_each_median_to_zero_and_keeps_the_range():
    recs = [{"persona_id": f"P{i}", "levels": {b: (-1 if i % 3 else 1) for b in pb.BIASES}, "activity": -2 + (i % 2), "amount": -1} for i in range(9)]
    out, med = pb.center_records(recs)
    for b in pb.BIASES:
        assert np.median([r["levels"][b] for r in out]) == 0
        assert all(-2 <= r["levels"][b] <= 2 for r in out)
    assert med["amount"] == -1 and all(r["amount"] == 0 for r in out)
    assert np.median([r["activity"] for r in out]) == 0

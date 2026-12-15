"""scripts/experiments/news_tiers_real.py：市場消息後的行為分級（步驟 0）。全部用小的合成資料，不讀 data/、不連網。

檢查：
- 刺激分級的界線（左閉右開、NaN）
- 5 級分類：兩邊門檻、「淨額剛好為 0」各算 0.5 列、沒交易 = 不動
- 兩邊門檻的計算（中位數、淨額為 0 的列不算）
- 測試期保護：計數函式只收最小欄位、輸出只允許整數、輸出建構器拒絕比例
- 週的算術、客戶週彙總（不含期初載入）、客戶自己持股的報酬、D1 的點估計、D5 的過度離散
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))
import news_tiers_real as nt  # noqa: E402

TS = pd.Timestamp


# ---------------------------------------------------------------------------------------------
# 刺激分級
# ---------------------------------------------------------------------------------------------

def test_stimulus_bin_left_closed_edges():
    r = np.array([-0.5, -0.0300001, -0.03, -0.0100001, -0.01, 0.0, 0.0099999, 0.01, 0.0299999, 0.03, 0.5, np.nan])
    assert nt.stimulus_bin(r).tolist() == [0, 0, 1, 1, 2, 2, 2, 3, 3, 4, 4, -1]


# ---------------------------------------------------------------------------------------------
# 5 級分類
# ---------------------------------------------------------------------------------------------

def _levels(rows, t_sell=0.30, t_buy=0.10):
    """rows：(是否有交易, B, S, V)。回傳 (n, 5) 權重。"""
    tr, B, S, V = (np.array(x, float) for x in zip(*rows))
    return nt.classify_levels(tr.astype(bool), B, S, V, t_sell, t_buy)


def test_classify_no_trade_is_stay():
    w = _levels([(0, 0, 0, 1000)])
    assert w.tolist() == [[0, 0, 1, 0, 0]]


def test_classify_sell_uses_t_sell_with_ge_boundary():
    # (S − B) / V：0.29 → 小幅減碼、0.30（剛好等於門檻）→ 大幅減碼、0.50 → 大幅減碼
    w = _levels([(1, 0, 290, 1000), (1, 0, 300, 1000), (1, 100, 600, 1000)])
    assert w.tolist() == [[0, 1, 0, 0, 0], [1, 0, 0, 0, 0], [1, 0, 0, 0, 0]]


def test_classify_buy_uses_t_buy_not_t_sell():
    # (B − S) / V：0.09 → 小幅加碼、0.10 → 大幅加碼；0.25 對 T_sell = 0.30 還不算大，但對 T_buy = 0.10 是大幅加碼
    w = _levels([(1, 90, 0, 1000), (1, 100, 0, 1000), (1, 250, 0, 1000)])
    assert w.tolist() == [[0, 0, 0, 1, 0], [0, 0, 0, 0, 1], [0, 0, 0, 0, 1]]


def test_classify_net_zero_counts_half_small_sell_half_small_buy():
    # B = S 到 0.01 歐元：差 0.004 算淨額為 0；差 0.01 不算
    w = _levels([(1, 500.0, 500.004, 1000), (1, 500, 500, 1000), (1, 500, 500.01, 1000)], t_sell=0.30, t_buy=0.10)
    assert w[0].tolist() == [0, 0.5, 0, 0.5, 0]
    assert w[1].tolist() == [0, 0.5, 0, 0.5, 0]
    assert w[2].tolist() == [0, 1, 0, 0, 0]  # 差 0.01 / 1000 = 0.00001 的減碼 → 小幅減碼
    assert np.allclose(w.sum(1), 1.0)


def test_classify_net_zero_is_still_a_trade_row_in_net_zero_mask():
    tr, B, S = np.array([True, True, False]), np.array([5.0, 5.0, 0.0]), np.array([5.0, 6.0, 0.0])
    assert nt.net_zero_mask(tr, B, S).tolist() == [True, False, False]  # 沒交易的 0 = 0 不算淨額為 0


def test_side_thresholds_are_medians_per_side_and_skip_net_zero():
    tr = [1, 1, 1, 1, 1, 1, 0, 1]
    B = [0, 0, 0, 100, 100, 100, 0, 50]
    S = [100, 200, 300, 0, 0, 0, 0, 50]  # 最後一列淨額為 0（不算）；倒數第二列沒交易
    V = [1000] * 8
    th = nt.side_thresholds(tr, B, S, V)
    assert th["t_sell"] == pytest.approx(0.2)  # (S−B)/V：0.1、0.2、0.3 的中位數
    assert th["t_buy"] == pytest.approx(0.1)  # 0.1 × 3
    assert (th["n_sell_rows"], th["n_buy_rows"], th["n_net_zero_rows"]) == (3, 3, 1)


# ---------------------------------------------------------------------------------------------
# 測試期保護
# ---------------------------------------------------------------------------------------------

def _frame():
    return {"cid": np.array([1, 1, 2, 3, 3]), "bin": np.array([0, 0, 0, 1, -1]), "traded": np.array([True, False, True, True, True])}


def test_count_groups_counts_rows_customers_and_trade_rows_only():
    out = nt.count_groups(_frame(), {"all": (np.zeros(5, int), 1), "g2": (np.array([0, 1, 1, 0, 0]), 2)})
    assert out["all"]["rows"] == [3, 1, 0, 0, 0]  # bin = −1 的列不算
    assert out["all"]["customers"] == [2, 1, 0, 0, 0]
    assert out["all"]["trade_rows"] == [2, 1, 0, 0, 0]
    assert out["g2"]["rows"][:4] == [1, 2, 1, 0]  # (bin 0, 組 0)、(bin 0, 組 1)、(bin 1, 組 0)
    nt.assert_counts_only(out)  # 全部是整數


def test_count_groups_rejects_extra_columns_so_behaviour_cannot_reach_test_rows():
    fr = _frame()
    fr["stats"] = np.zeros((5, 8))
    with pytest.raises(ValueError):
        nt.count_groups(fr, {"all": (np.zeros(5, int), 1)})
    fr = _frame()
    fr["week"] = np.zeros(5)
    with pytest.raises(ValueError):
        nt.count_groups(fr, {"all": (np.zeros(5, int), 1)})


def test_assert_counts_only_rejects_floats_and_proportion_keys():
    nt.assert_counts_only({"rows": [1, 2], "customers": 3, "x": {"trade_rows": np.int64(4)}})
    with pytest.raises(ValueError):
        nt.assert_counts_only({"rows": [1.0, 2]})  # 浮點數
    with pytest.raises(ValueError):
        nt.assert_counts_only({"trade_rate": 3})  # 鍵名像比例
    with pytest.raises(ValueError):
        nt.assert_counts_only({"dist": {"stay": 1}})
    with pytest.raises(ValueError):
        nt.assert_counts_only({"a": True})  # 布林不是人數
    nt.assert_counts_only({"s1_secondary": {"rows": [1]}})  # 「secondary」裡有 cond，但不是獨立的詞，不誤判


def test_assert_dev_window_refuses_rows_whose_behaviour_window_leaves_the_dev_period():
    nt.assert_dev_window(np.array([0, 100, 128]), 1, 129)  # t+1 ≤ 129
    nt.assert_dev_window(np.array([125]), 4, 129)  # t+4 ≤ 129
    with pytest.raises(nt.AlignmentError):
        nt.assert_dev_window(np.array([128, 129]), 1, 129)  # 129 是跨界列：t+1 = 130 已在測試期
    with pytest.raises(nt.AlignmentError):
        nt.assert_dev_window(np.array([126]), 4, 129)  # 4 週窗口超出
    nt.assert_dev_window(np.array([], int), 1, 129)


def test_build_output_refuses_test_distributions_and_keeps_counts():
    meta, dev = {"m": 1}, {"d1": {"x": 0.5}}
    ok = nt.build_output(meta, dev, {"s1_primary": {"all": {"rows": [1, 2, 3, 4, 5]}}})
    assert set(ok) == {"meta", "dev", "test_counts"}
    with pytest.raises(ValueError):
        nt.build_output(meta, dev, {"s1_primary": {"all": {"trade_rate": [0.1, 0.2]}}})
    with pytest.raises(ValueError):
        nt.build_output(meta, dev, {"s1_primary": {"all": {"rows": [0.5]}}})


# ---------------------------------------------------------------------------------------------
# 週的算術與彙總
# ---------------------------------------------------------------------------------------------

def test_week_arithmetic_matches_registered_cutoffs():
    assert nt.last_week_ending_by(TS("2021-12-26")) == 207
    assert nt.last_week_ending_by(TS("2020-06-28")) == 129
    assert nt.first_week_ending_from(TS("2020-07-05")) == 130
    assert nt.week_end_date(0) == TS("2018-01-07")
    assert nt.week_end_date(207) == TS("2021-12-26")
    assert nt.week_year(np.array([0, 51, 52, 103, 104])).tolist() == [2018, 2018, 2019, 2019, 2020]


def test_weekly_arrays_excludes_opening_load_and_partial_last_week():
    tr = pd.DataFrame({
        "cid": [0, 0, 0, 1, 1],
        "date": pd.to_datetime(["2018-01-02", "2018-01-09", "2018-01-10", "2018-01-09", "2018-01-20"]),  # 第 0、1、1、1、2 週
        "side": [1, 1, 0, 0, 1], "value": [100.0, 10.0, 4.0, 7.0, 3.0], "is_open": [True, False, False, False, False]})
    a = nt.weekly_arrays(tr, n_cid=2, n_w=2)  # 只有週 0、1；週 2 的交易不收
    assert a["B"][0].tolist() == [0.0, 10.0] and a["S"][0].tolist() == [0.0, 4.0]
    assert a["NB"][0].tolist() == [0.0, 1.0] and a["NS"][1].tolist() == [0.0, 1.0]
    assert a["B"][1].tolist() == [0.0, 0.0]


def test_own_stock_return_weights_by_previous_week_value_and_skips_unpriced():
    pos = pd.DataFrame({
        "cid": np.array([0, 0, 0, 0, 0], np.int32), "isin": np.array([1, 1, 2, 2, 3], np.int16), "week": np.array([0, 1, 0, 1, 1], np.int16),
        "price": np.array([10.0, 11.0, 20.0, np.nan, 5.0], np.float32), "value": np.array([100.0, 110.0, 200.0, 200.0, 50.0], np.float32),
        "cat": np.array([0, 0, 0, 0, 0], np.int8)})
    s2 = nt.own_stock_return(pos, n_cid=1, n_w=3)
    assert s2[0, 1] == pytest.approx(0.10)  # 只有 isin 1 兩週都有價格：+10%；isin 2 的週 1 價格缺值、isin 3 的週 0 沒持有
    assert np.isnan(s2[0, 0]) and np.isnan(s2[0, 2])


# ---------------------------------------------------------------------------------------------
# bootstrap、D1、D5
# ---------------------------------------------------------------------------------------------

def test_boot_sums_is_deterministic_and_unbiased():
    M = np.ones((200, 3))
    a, b = nt.boot_sums(M, reps=400, seed=1), nt.boot_sums(M, reps=400, seed=1)
    assert np.array_equal(a, b)
    assert a.mean() == pytest.approx(200, rel=0.02)


def test_d1_block_point_estimates_match_hand_computation():
    rng = np.random.default_rng(0)
    n = 400
    cl = rng.integers(0, 20, n)
    bin_ = rng.integers(0, 5, n)
    tr = rng.random(n) < 0.2
    W = np.zeros((n, 5))
    W[~tr, 2] = 1
    W[tr, 0] = 1  # 有交易的都是大幅減碼
    stats = np.column_stack([np.ones(n), tr, np.zeros(n), W])
    frame = {"cl": cl, "cid": cl * 10, "bin": bin_, "week": rng.integers(0, 10, n), "stats": stats}
    out = nt.d1_block(frame, [("all", np.zeros(n, int), ["all"])], 20, reps=60)
    for bi, bk in enumerate(nt.BIN_KEYS):
        e = out["all"][bk]["all"]
        m = bin_ == bi
        assert e["rows"] == int(m.sum())
        assert e["trade_rate"] == pytest.approx(tr[m].mean(), abs=1e-6)
        assert e["dist"]["stay"] == pytest.approx(1 - tr[m].mean(), abs=1e-6)
        assert e["cond"]["big_sell"] == pytest.approx(1.0)
        lo, hi = e["trade_rate_ci"]
        assert lo <= e["trade_rate"] <= hi


def test_d5_overdispersion_is_one_for_identical_people_and_large_for_split_population():
    rng = np.random.default_rng(1)
    n_people, n_weeks = 400, 40
    cid = np.repeat(np.arange(n_people), n_weeks)
    same = rng.random(n_people * n_weeks) < 0.1
    r_same = nt.d5_block(cid, same)["overdispersion_ratio"]
    assert 0.8 < r_same < 1.25
    p = np.where(np.repeat(np.arange(n_people) % 10 == 0, n_weeks), 0.6, 0.0)  # 一成的人常交易，其餘從不交易
    split = rng.random(n_people * n_weeks) < p
    d = nt.d5_block(cid, split)
    assert d["overdispersion_ratio"] > 5
    assert d["never_traded_share"] == pytest.approx(0.9, abs=0.01)
    assert nt.d5_block(cid[:15], same[:15])["n_customers"] == 0  # 不到 20 週的客戶不納入


def test_usable_flags_use_both_thresholds():
    assert nt.usable_flags([300, 299, 1000], [30, 100, 29]).tolist() == [True, False, False]

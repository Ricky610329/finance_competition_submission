"""scripts/experiments/far_calendar.py（FAR-Trans 節慶與重點日期的事件研究，探索）的測試。全部用合成資料，不連網、不讀真實資料。
涵蓋：事件週 vs 鄰近對照週的估計式（已知效果要還原、趨勢不造成假效果、對照週不含該類別自己的週、對照太少或結果為 0 就丟掉不截尾）、週置換的 p 值在無效果資料上大致均勻、
區塊置換、BH、日曆分類（2019 年的聖週、復活節星期一、8/15、12/25、清潔星期一落在正確的週；開市日數；與 far_horizon.calendar_table 一致）、休市日推定、
範圍斷言（排除 DH、排除第 0 週與 2022 年）、每週結果的彙總、fold_s1 的遮罩檢查與快取、SVG 可解析且文字在畫布內。
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import far_calendar as fc  # noqa: E402
import far_horizon as fh  # noqa: E402
import far_joint as fj  # noqa: E402
import far_panel as fp  # noqa: E402

TS = pd.Timestamp
W = fc.n_weeks_dense()


def wk(d: str) -> int:
    return fc.week_of_date(TS(d))


@pytest.fixture(scope="module")
def cal_only() -> fc.Calendar:
    """只用日曆（greek_holidays）的休市日。"""
    return fc.build_calendar(W, fc.calendar_closed(range(2017, 2024)))


# ---------------------------------------------------------------------------------------------
# 日曆
# ---------------------------------------------------------------------------------------------


def test_target_week_convention_and_last_week():
    assert fc.last_target_week() == 207
    assert fp.week_end(207, fc.START)[0] == TS("2021-12-26") <= fc.CUTOFF
    assert fp.week_end(208, fc.START)[0] > fc.CUTOFF  # 含 2021-12-31 的那一週結束在 2022-01-02，不得用
    assert fc.week_monday(1) == TS("2018-01-08")  # 第 0 週（含 2018-01-02 期初載入）永遠不是目標週


def test_2019_festival_weeks_land_in_the_right_weeks(cal_only):
    m = cal_only.masks

    def has(cat, d):
        return bool(m[cat][wk(d)])

    # 2019 東正教復活節 = 4/28；受難日 4/26（週五）、復活節星期一 4/29、清潔星期一 3/11
    assert has("聖週", "2019-04-26") and fc.week_monday(wk("2019-04-26")) == TS("2019-04-22")
    assert has("復活節後一週", "2019-04-29") and not has("聖週", "2019-04-29")
    assert has("清潔星期一週", "2019-03-11")
    assert has("8/15 週", "2019-08-15") and fc.week_monday(wk("2019-08-15")) == TS("2019-08-12")
    assert has("聖誕到新年", "2019-12-25") and fc.week_monday(wk("2019-12-25")) == TS("2019-12-23")
    assert has("聖誕到新年", "2019-01-01") and fc.week_monday(wk("2019-01-01")) == TS("2018-12-31")  # 1/1 在週二，該週從 12/31 起
    assert has("國慶週", "2019-03-25") and has("國慶週", "2019-10-28")
    assert has("5/1 週", "2019-05-01")
    # 每個節慶類在 2019 的週數
    for cat, n in (("聖週", 1), ("復活節後一週", 1), ("清潔星期一週", 1), ("8/15 週", 1)):
        assert int(m[cat][wk("2019-01-01"):wk("2019-12-31") + 1].sum()) == n, cat
    # 2018、2021 的聖週也要對（4/6、4/30）
    assert has("聖週", "2018-04-06") and has("聖週", "2021-04-30")
    assert has("5/1 週", "2021-05-01") and has("聖週", "2021-05-01")  # 2021 的 5/1（週六）與受難日（4/30）同一週：類別可重疊


def test_open_days_per_week(cal_only):
    od = cal_only.open_days
    assert od[wk("2019-04-26")] == 4  # 聖週：受難日
    assert od[wk("2019-04-29")] == 3  # 復活節星期一 + 5/1（週三）
    assert od[wk("2019-12-25")] == 3  # 12/25、12/26
    assert od[wk("2019-06-03")] == 5
    assert od[wk("2019-08-15")] == 4
    # 與 far_horizon.calendar_table 的 n_hol 一致（日曆版）
    tab = fh.calendar_table(W, fc.START)
    assert np.array_equal(od, 5 - tab["n_hol"].astype(int))


def test_position_categories(cal_only):
    m = cal_only.masks
    assert m["月初第一週"][wk("2019-04-01")] and fc.week_monday(wk("2019-04-01")) == TS("2019-04-01")
    assert not m["月初第一週"][wk("2019-04-22")]
    assert m["月底週"][wk("2019-04-30")] and m["月底週"][wk("2019-03-29")]  # 3/31 是週日：那一週算 3 月月底
    assert m["季底週"][wk("2019-06-30")] and not m["季底週"][wk("2019-05-15")]
    assert m["12 月最後兩週"][wk("2019-12-31")] and m["12 月最後兩週"][wk("2019-12-24")] and not m["12 月最後兩週"][wk("2019-12-17")]
    assert m["1 月前兩週"][wk("2019-01-01")] and m["1 月前兩週"][wk("2019-01-08")] and not m["1 月前兩週"][wk("2019-01-15")]
    assert m["8 月"][wk("2019-08-15")] and not m["8 月"][wk("2019-09-16")]


def test_pre_post_are_disjoint_from_festival_weeks_and_controls_exclude_own(cal_only):
    assert not (cal_only.pre & cal_only.festival_any).any() and not (cal_only.post & cal_only.festival_any).any()
    assert cal_only.pre[wk("2019-04-15")]  # 聖週（4/22）的前一週
    assert not cal_only.base_clean[cal_only.festival_any].any() and (cal_only.open_days[cal_only.base_clean] == 5).all()
    assert cal_only.base_strict.sum() < cal_only.base_clean.sum()  # 字面版（前後一週可當對照）比嚴格版多


def test_covid_weeks():
    c = fc.covid_weeks(W)
    assert c[wk("2020-02-24")] and c[wk("2020-04-27")] and not c[wk("2020-02-17")] and not c[wk("2020-05-04")]


# ---------------------------------------------------------------------------------------------
# 休市日推定
# ---------------------------------------------------------------------------------------------


def test_infer_extra_closures():
    days = pd.date_range("2019-01-07", periods=60, freq="B")
    cnt = pd.Series(100, index=days)
    cal_closed = {days[10].date()}
    cnt[days[10]] = 0  # 日曆休市日：不重複推定
    cnt[days[20]] = 0  # 資料推定休市
    cnt[days[30]] = 5  # ≤ 10% × 中位數 100
    cnt[days[40]] = 60  # 正常的低一點，不算
    got = fc.infer_extra_closures(cnt, cal_closed)
    assert set(got) == {days[20].date(), days[30].date()}
    thin = pd.Series(5, index=days)
    thin[days[20]] = 0
    assert fc.infer_extra_closures(thin, set()) == []  # 中位數 < 20：交易太稀，零筆不代表休市


def test_day_counts_exclude_dh_open_date_and_cutoff():
    cfg = fp.Config()
    cust = pd.DataFrame({"customerID": ["a", "b", "c"], "cid": [0, 1, 2]})
    is_dh = np.array([False, True, False])
    tx = pd.DataFrame({"customerID": ["a", "a", "b", "b", "c", "c", "a"],
                       "date": pd.to_datetime(["2018-01-09", "2018-01-09", "2018-01-09", "2018-01-10", "2018-01-02", "2021-12-31", "2022-01-03"])})
    s = fc.day_counts_nondh(tx, cust, is_dh, cfg)
    assert s[TS("2018-01-09")] == 2  # b 是 DH，不算
    assert s[TS("2018-01-10")] == 0 and s.index.min() == TS("2018-01-08") and s.index.max() == TS("2021-12-31")
    assert s[TS("2021-12-31")] == 1 and s.sum() == 3  # 2018-01-02（期初載入）與 2022 年都不算


# ---------------------------------------------------------------------------------------------
# 範圍斷言
# ---------------------------------------------------------------------------------------------


def test_assert_scope_rejects_dh_week0_and_2022():
    ok_tw = np.array([1, 50, 207])
    fc.assert_scope(np.zeros(3, bool), ok_tw)
    with pytest.raises(AssertionError, match="DH"):
        fc.assert_scope(np.array([False, True, False]), ok_tw)
    with pytest.raises(AssertionError, match="第 0 週"):
        fc.assert_scope(np.zeros(3, bool), np.array([0, 5, 6]))
    with pytest.raises(AssertionError, match="2022"):
        fc.assert_scope(np.zeros(3, bool), np.array([1, 207, 208]))
    m = fc.scope_mask(np.array([False, True, False, False, False]), np.array([5, 5, 0, 207, 208]))
    assert m.tolist() == [True, False, False, True, False]


def test_weekly_outcomes_refuses_out_of_scope_rows():
    rows = _rows(is_dh=np.array([False, True]), tw=np.array([3, 3]))
    with pytest.raises(AssertionError, match="DH"):
        fc.weekly_outcomes(rows, np.full(10, 5), 10)
    rows = _rows(is_dh=np.zeros(2, bool), tw=np.array([3, 208]))
    with pytest.raises(AssertionError, match="2022"):
        fc.weekly_outcomes(rows, np.full(300, 5), 300)


def _rows(is_dh, tw, **kw):
    n = len(tw)
    base = dict(is_dh=is_dh, tw=tw, y_trade=np.zeros(n, int), y_class=np.full(n, -1), buy_amt=np.zeros(n), sell_amt=np.zeros(n), buy_cat=np.full(n, -1), buy_other=np.full(n, -1), s6=np.full(n, -1))
    base.update(kw)
    return base


def test_weekly_outcomes_values():
    n = 200
    tw = np.full(n, 5)
    y_class = np.full(n, -1)
    y_class[:60] = 0
    y_class[60:100] = 1
    y_class[100:120] = 2
    buy_amt = np.where(np.isin(y_class, (0, 2)), 1000.0, 0.0)
    sell_amt = np.where(np.isin(y_class, (1, 2)), 3000.0, 0.0)
    buy_cat = np.where(np.isin(y_class, (0, 2)), np.arange(n) % 2, -1)  # 股票／基金各半
    s6 = np.full(n, -1)
    s6[60:100] = np.where(np.arange(40) < 10, 2, 0)  # 賣出列的 1/4 全賣
    other = np.where(buy_cat >= 0, (np.arange(n) % 4 == 0).astype(int), -1)
    rows = _rows(np.zeros(n, bool), tw, y_trade=(y_class >= 0).astype(int), y_class=y_class, buy_amt=buy_amt, sell_amt=sell_amt, buy_cat=buy_cat, buy_other=other, s6=s6)
    Y, cnt = fc.weekly_outcomes(rows, np.full(10, 4), 10)
    j = {c: i for i, c in enumerate(fc.OUT_CODES)}
    assert Y[5, j["trade_rate"]] == pytest.approx(120 / 200) and Y[5, j["per_day"]] == pytest.approx(120 / 200 / 4)
    assert Y[5, j["only_buy"]] == pytest.approx(60 / 120) and Y[5, j["only_sell"]] == pytest.approx(40 / 120) and Y[5, j["both"]] == pytest.approx(20 / 120)
    assert Y[5, j["net_buy"]] == pytest.approx(80 * 1000 / (80 * 1000 + 60 * 3000))
    assert Y[5, j["med_log_buy"]] == pytest.approx(np.log(1000.0))
    assert Y[5, j["cat_stock"]] == pytest.approx(0.5) and Y[5, j["cat_fund"]] == pytest.approx(0.5) and Y[5, j["cat_bond"]] == pytest.approx(0.0)
    assert Y[5, j["sell_all"]] == pytest.approx(10 / 40)
    assert Y[5, j["other_share"]] == pytest.approx(20 / 80)
    assert np.isnan(Y[0]).all() and np.isnan(Y[4]).all()  # 第 0 週永遠 NaN；沒有資料的週 NaN
    # 條件型結果的分母 < 30 → NaN
    rows2 = _rows(np.zeros(n, bool), tw, y_trade=(y_class >= 0).astype(int) * (np.arange(n) < 10), y_class=np.where(np.arange(n) < 10, y_class, -1))
    Y2, _ = fc.weekly_outcomes(rows2, np.full(10, 5), 10)
    assert np.isnan(Y2[5, j["only_buy"]]) and np.isfinite(Y2[5, j["trade_rate"]])


# ---------------------------------------------------------------------------------------------
# 估計式
# ---------------------------------------------------------------------------------------------


def _series(n=207, growth=5.0, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    trend = np.exp(np.linspace(0, np.log(growth), n))
    return trend, rng, noise


def test_estimator_recovers_planted_effect_and_ignores_trend():
    trend, rng, noise = _series(noise=0.03)
    ev = np.zeros(len(trend), bool)
    ev[np.arange(12, len(trend) - 6, 9)] = True  # 單週事件，間隔 9 週
    y = trend * np.exp(rng.normal(0, noise, len(trend)))
    y_eff = np.where(ev, y * 0.7, y)
    ctrl = ~ev
    ctrl[0] = False
    for series, expected in ((y, 0.0), (y_eff, np.log(0.7))):
        lr = fc.log_ratios(series[:, None], np.array(["ratio"]), ctrl)
        got = np.nanmean(lr[ev, 0])
        assert abs(got - expected) < 0.025, (got, expected)  # 5 倍的趨勢被鄰近對照週吸收
    assert fc.effect_pct(np.log(0.7)) == pytest.approx(-30.0)


def test_diff_kind_for_log_valued_outcomes():
    y = np.linspace(5, 7, 60) + 0.0
    ev = np.zeros(60, bool)
    ev[30] = True
    y2 = y.copy()
    y2[30] += np.log(1.2)
    lr = fc.log_ratios(y2[:, None], np.array(["diff"]), ~ev)
    assert lr[30, 0] == pytest.approx(np.log(1.2), abs=0.01)  # 對照平均 ≈ 線性趨勢的中點
    assert fc.effect_pct(lr[30, 0]) == pytest.approx(20.0, abs=1.0)


def test_controls_exclude_category_weeks_and_respect_window_group_and_min_controls():
    y = np.arange(1.0, 31.0)[:, None]
    ctrl = np.ones(30, bool)
    ctrl[[10, 11]] = False  # 事件週不當對照
    m, c = fc.neighbor_mean(y, ctrl)
    # 第 10 週：前後各 4 週 = 6..9、11..14 扣掉 11（不是對照）→ 值 7、8、9、10 與 13、14、15
    assert c[10, 0] == 7 and m[10, 0] == pytest.approx(np.mean([7, 8, 9, 10, 13, 14, 15]))
    assert c[0, 0] == 4  # 邊界：只有後面 4 週
    g = np.r_[np.zeros(15, int), np.ones(15, int)]
    _, cg = fc.neighbor_mean(y, ctrl, g)
    assert c[14, 0] == 6 and cg[14, 0] == 2 and cg[15, 0] == 4  # 不跨折：第 14 週只看同一折的 10..13（10、11 不是對照），第 15 週只看 16..19
    # 對照太少 → NaN，不放寬視窗
    ctrl2 = np.zeros(30, bool)
    ctrl2[[5, 20, 21]] = True
    lr = fc.log_ratios(y, np.array(["ratio"]), ctrl2, min_controls=2)
    assert np.isnan(lr[6, 0])  # 6 的視窗只有 5 一個對照
    assert np.isfinite(lr[22, 0]) is np.True_  # 20、21 兩個對照


def test_zero_and_nonpositive_values_are_dropped_not_clipped():
    y = np.full((30, 1), 0.2)
    y[10, 0] = 0.0
    y[20, 0] = np.nan
    lr = fc.log_ratios(y, np.array(["ratio"]), np.ones(30, bool))
    assert np.isnan(lr[10, 0]) and np.isnan(lr[20, 0])  # 事件週的結果為 0 或缺值：丟掉
    y2 = np.full((30, 1), 0.0)
    y2[10, 0] = 0.3
    assert np.isnan(fc.log_ratios(y2, np.array(["ratio"]), np.ones(30, bool))[10, 0])  # 對照平均為 0：丟掉


# ---------------------------------------------------------------------------------------------
# 置換、BH
# ---------------------------------------------------------------------------------------------


def test_permutation_p_values_roughly_uniform_under_the_null():
    ps = []
    for s in range(150):
        rng = np.random.default_rng(1000 + s)
        lr = rng.normal(0, 0.1, 120)
        ev = np.zeros(120, bool)
        ev[rng.choice(120, 6, replace=False)] = True
        r = fc.perm_test(lr, ev, ~ev, 300, np.random.default_rng(s))
        ps.append(r["p"])
    ps = np.array(ps)
    assert 0.01 <= (ps < 0.05).mean() <= 0.12 and 0.38 <= ps.mean() <= 0.62
    assert 0.35 <= (ps < 0.5).mean() <= 0.65


def test_permutation_detects_planted_effect_and_reports_band():
    rng = np.random.default_rng(3)
    lr = rng.normal(0, 0.05, 150)
    ev = np.zeros(150, bool)
    ev[10:150:12] = True
    lr[ev] += 0.4
    r = fc.perm_test(lr, ev, ~ev, 1000, np.random.default_rng(0))
    assert r["status"] == "ok" and r["p"] < 0.01 and r["effect_pct"] > 30
    assert r["band_lo_pct"] < 0 < r["band_hi_pct"] and r["band_hi_pct"] < r["effect_pct"]
    assert fc.perm_test(lr, np.zeros(150, bool), ~ev, 100, rng)["status"] == "undefined"


def test_block_permutation_keeps_run_lengths():
    assert fc.runs_of(np.array([3, 4, 5, 9, 12, 13])) == [(3, 3), (9, 1), (12, 2)]
    lr = np.arange(100, dtype=float)  # 平均 = 起點 + (長度 − 1)/2 的線性函數，可以反推抽到的是不是連續段
    usable = np.ones(100, bool)
    usable[40:50] = False
    nb = fc.block_null(lr, np.array([10, 11, 12]), usable, 500, np.random.default_rng(0))
    assert nb is not None and len(nb) == 500
    starts = nb - 1.0  # 長度 3 的段，平均 = 起點 + 1
    assert np.allclose(starts, np.round(starts)) and not ((starts > 37) & (starts < 50)).any()  # 段不跨進不可用的週
    two = fc.block_null(lr, np.array([10, 11, 12, 30]), np.ones(100, bool), 200, np.random.default_rng(1))
    assert two is not None and len(two) > 100
    assert fc.block_null(lr, np.array([10, 11, 12]), np.zeros(100, bool), 10, np.random.default_rng(0)) is None


def test_benjamini_hochberg():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    q = fc.bh_adjust(p)
    # 手算：q_i = min_{j ≥ i} p_j × n / j
    n = len(p)
    ref = np.array([min(p[j] * n / (j + 1) for j in range(i, n)) for i in range(n)])
    assert np.allclose(q, np.minimum(ref, 1.0))
    assert fc.bh_pass(p, 0.10).tolist() == [True, True, True, True, True, True, True, False, False, False] or fc.bh_pass(p, 0.10).sum() >= 2
    # 順序無關、q ≥ p、單調
    perm = np.random.default_rng(0).permutation(n)
    assert np.allclose(fc.bh_adjust(p[perm]), q[perm])
    assert (q >= p - 1e-12).all() and (np.diff(q) >= -1e-12).all()
    # 與逐步程序一致：最大的 k 使 p_(k) ≤ k/n × FDR，通過者 = p ≤ p_(k)
    for fdr in (0.05, 0.1, 0.25):
        ks = [k for k in range(1, n + 1) if np.sort(p)[k - 1] <= k / n * fdr]
        expect = p <= (np.sort(p)[max(ks) - 1] if ks else -1)
        assert np.array_equal(fc.bh_pass(p, fdr), expect)
    assert len(fc.bh_adjust(np.array([]))) == 0


def test_run_matrix_end_to_end_planted_effect(cal_only):
    rng = np.random.default_rng(7)
    trend = np.exp(np.linspace(0, np.log(5), W))
    Y = np.stack([trend * np.exp(rng.normal(0, 0.04, W)) for _ in range(3)], axis=1)
    m = cal_only.masks["月底週"].copy()
    m[0] = False
    Y[m, 0] *= 0.6  # 月底週的第 0 欄少 40%
    elig = np.zeros(W, bool)
    elig[1:] = True
    cells = fc.run_matrix(Y, np.array(["ratio"] * 3), cal_only, elig, None, reps=400, cats=["月底週", "月初第一週", "聖週"])
    c0 = cells["月底週"][0]
    assert c0["status"] == "ok" and c0["fdr_pass"] and c0["fdr_both"] and c0["effect_pct"] == pytest.approx(-40.0, abs=4.0)
    assert not cells["月底週"][1]["fdr_pass"] and not cells["月初第一週"][2]["fdr_pass"] and not cells["聖週"][1]["fdr_pass"]  # 沒有效果的格子沒過
    # 已知的副作用：對照週含其他日期位置類別的週，所以月底的 −40% 會讓月初（對上同一批對照）看起來偏高
    assert cells["月初第一週"][0]["effect_pct"] > 0
    assert cells["月底週"][0]["n_weeks"] == int((m & elig).sum())
    # 週數太少
    few = fc.run_matrix(Y, np.array(["ratio"] * 3), cal_only, elig & (np.arange(W) < 60), None, reps=100, cats=["聖週"])
    c = few["聖週"][0]
    assert c["status"] == "too_few" and not c["fdr_pass"]  # 2018 前 60 週只有 1 個聖週：不判定
    assert "p" not in c and "q" not in c and c["n_weeks"] == 1  # 沒有 p、q
    assert c["n_valid"] >= 1 and np.isfinite(c["effect_pct"])  # 但仍給效果與有效事件週（只看方向）


def test_sens_label():
    a = {"status": "ok", "effect_pct": -10.0, "fdr_both": True}
    assert fc.sens_label(a, {"status": "ok", "effect_pct": -8.0, "fdr_both": True}) == "沒變"
    assert fc.sens_label(a, {"status": "ok", "effect_pct": -8.0, "fdr_both": False}) == "變了"
    assert fc.sens_label(a, {"status": "ok", "effect_pct": 3.0, "fdr_both": True}) == "變了"
    assert fc.sens_label(a, {"status": "too_few"}) == "不可比"


# ---------------------------------------------------------------------------------------------
# fold_s1：遮罩與快取（不訓練；fj.s1_stage 以替身取代）
# ---------------------------------------------------------------------------------------------


def _stub_jd(n=30_000, seed=0):
    from test_far_joint_tune import Stub

    s = Stub(n, seed)
    s.y_trade = (np.random.default_rng(seed).random(n) < 0.05).astype(np.int8)
    return s


def test_fold_s1_masks_exclude_dh_2022_and_week0_and_only_ev_rows_are_saved(tmp_path, monkeypatch):
    ft = pytest.importorskip("far_joint_tune")
    s = _stub_jd()
    per = ft.period_fold_tune(s, "2021Q4")
    called = {}

    def fake(jd, per_, st):
        called["n"] = called.get("n", 0) + 1
        P = np.full(jd.n, np.nan)
        P[per_.ev] = 0.05
        return {"P": {"L0": np.full(jd.n, 0.05), "L1": P.copy(), "model": P.copy(), "model_rolling": P.copy()}, "raw": None, "info": {"fake": True}}

    monkeypatch.setattr(fj, "s1_stage", fake)
    path = tmp_path / "s1" / "2021Q4.npz"
    out = fc.fold_s1(s, per, path)
    rows = np.flatnonzero(per.ev)
    assert np.array_equal(out["rows"], rows) and len(rows) > 0
    assert not s.is_dh[out["rows"]].any() and (s.t_end[out["rows"]] <= fc.CUTOFF).all() and not (s.split1[out["rows"]] == 2).any()
    assert (s.week[out["rows"]] + 1 >= 1).all()
    assert set(out) >= {"rows", "p_model", "p_rule", "y", "p_roll", "week"} and np.array_equal(out["y"], s.y_trade[rows])
    again = fc.fold_s1(s, per, path)  # 快取：不再呼叫 s1_stage
    assert called["n"] == 1 and np.array_equal(again["rows"], rows) and np.allclose(again["p_model"], out["p_model"])


@pytest.mark.parametrize("bad", ["dh", "test", "late"])
def test_fold_s1_refuses_bad_masks(bad, monkeypatch):
    ft = pytest.importorskip("far_joint_tune")
    s = _stub_jd()
    per = ft.period_fold_tune(s, "2021Q4")
    if bad == "dh":
        i = np.flatnonzero(s.is_dh & (s.t_end <= fc.CUTOFF))[0]
        per.train[i] = True
    elif bad == "test":
        i = np.flatnonzero(s.split1 == 2)[0]
        per.cal[i] = True
    else:
        i = np.flatnonzero((s.t_end > fc.CUTOFF) & ~s.is_dh)[0]
        per.ev[i] = True
    monkeypatch.setattr(fj, "s1_stage", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("不該走到訓練")))
    with pytest.raises(AssertionError):
        fc.fold_s1(s, per)


def test_fold_s1_stage_mask_check_is_independent_of_ft_guard():
    s = _stub_jd()
    per = fj.Period("x", np.zeros(s.n, bool), np.zeros(s.n, bool), np.zeros(s.n, bool), False)
    per.ev[np.flatnonzero(s.is_dh)[:3]] = True
    with pytest.raises(AssertionError, match="DH"):
        fc.s1_mask_check(per, s)


# ---------------------------------------------------------------------------------------------
# B 的每週彙總
# ---------------------------------------------------------------------------------------------


def test_weekly_mean_and_ratio_respect_min_base_and_nan():
    tw = np.repeat([3, 4], [25, 10])
    v = np.r_[np.ones(25), np.full(10, 2.0)]
    v[0] = np.nan
    m = fc.weekly_mean(tw, v, 8, min_base=20)
    assert m[3] == pytest.approx(1.0) and np.isnan(m[4])  # 第 4 週只有 10 列
    r = fc.weekly_ratio(tw, np.r_[np.ones(25), np.zeros(10)], np.full(35, 0.5), 8, min_base=20)
    assert r[3] == pytest.approx(2.0) and np.isnan(r[4])


# ---------------------------------------------------------------------------------------------
# SVG
# ---------------------------------------------------------------------------------------------


def _fake_cells():
    cells, wt = {}, {}
    rng = np.random.default_rng(0)
    for c in fc.CATS:
        wt[c] = {"n_weeks": int(rng.integers(2, 40))}
        cells[c] = {}
        for k, o in enumerate(fc.OUT_CODES):
            r = (k + len(c)) % 4
            if r == 0:
                cells[c][o] = {"status": "too_few", "n_weeks": 3}
            elif r == 1:
                cells[c][o] = {"status": "undefined", "n_weeks": 5}
            else:
                e = float(rng.normal(0, 40))
                cells[c][o] = {"status": "ok", "effect_pct": e, "p": 0.03, "p_block_used": 0.04, "q": 0.2, "q_block": 0.2, "band_lo_pct": -20.0, "band_hi_pct": 25.0,
                               "n_valid": 4, "n_weeks": 6, "fdr_both": bool(k % 5 == 0), "fdr_pass": True}
    return cells, wt


def test_heatmap_svg_parses_and_everything_is_inside_the_canvas():
    cells, wt = _fake_cells()
    outs = [{"code": o, "label": l, "kind": k} for o, l, k in fc.OUTCOMES]
    svg = fc.heatmap_svg(cells, wt, outs, "標題", "副標題")
    root = ET.fromstring(svg)
    W_, H_ = float(root.get("width")), float(root.get("height"))
    assert W_ <= 950 and root.get("viewBox") == f"0 0 {W_:g} {H_:g}"
    for (x0, y0, x1, y1) in fc.svg_text_boxes(svg):
        assert x0 >= 0 and y0 >= 0 and x1 <= W_ and y1 <= H_, (x0, y0, x1, y1)
    for r in root.iter("{http://www.w3.org/2000/svg}rect"):
        if r.get("width") in ("100%",):
            continue
        x, y, w, h = (float(r.get(k, 0)) for k in ("x", "y", "width", "height"))
        assert x >= 0 and y >= 0 and x + w <= W_ + 0.01 and y + h <= H_ + 0.01
    assert "http" not in svg.replace("http://www.w3.org/2000/svg", "")  # 不依賴外部資源
    assert svg.count('fill="url(#few)"') >= 3 and 'font-weight="700"' in svg


def test_cell_color_is_diverging_and_centered_on_zero():
    f0, _ = fc.cell_color(0.0)
    fn_, tn = fc.cell_color(-60.0)
    fp_, tp = fc.cell_color(+150.0)
    assert f0 == "#f7f6f2" and fn_ != fp_ and fn_ != f0 and fp_ != f0
    assert fc.cell_color(-30.0)[0] != fc.cell_color(30.0)[0]
    assert fc.fmt_pct(3.14159) == "+3.1" and fc.fmt_pct(-23.4) == "-23"


# ---------------------------------------------------------------------------------------------
# B 的週集合與文件表
# ---------------------------------------------------------------------------------------------


def test_b_expected_weeks_are_whole_weeks_inside_each_test_quarter(cal_only):
    import far_joint_tune as ft

    folds = tuple(f"{y}Q{q}" for y in (2020, 2021) for q in (1, 2, 3, 4))
    present, group = fc.b_expected_weeks(folds)
    assert present.sum() == 96 and (group[present] >= 0).all() and (group[~present] == -1).all()
    for fi, q in enumerate(folds):
        w = np.flatnonzero(group == fi)
        assert 12 <= len(w) <= 13 and (np.diff(w) == 1).all()
        qs, qe = fj.quarter_bounds(q)
        assert fc.week_monday(int(w[0])) >= qs and fc.week_monday(int(w[-1])) + pd.Timedelta(days=6) <= qe
    # 與 period_fold_tune 的評估遮罩（週一 ≥ 季初且週日 ≤ 季末）相同：用 Stub 的合成面板核對
    s = _stub_jd(80_000)
    for fi, q in enumerate(folds):
        per = ft.period_fold_tune(s, q)
        tw = np.unique(s.week[per.ev] + 1)
        assert set(tw.tolist()) <= set(np.flatnonzero(group == fi).tolist())
    # 季底週的最後一天落在下一季：整週在季內的季底週為 0；個別節慶只有 2 次
    assert int((cal_only.masks["季底週"] & present).sum()) == 0
    assert int((cal_only.masks["聖週"] & present).sum()) == 2


def test_tables_md_runs_and_uses_unicode_minus():
    cells, wt = _fake_cells()
    wc = {c: {"n_weeks": v["n_weeks"]} for c, v in wt.items()}
    wt = {**{c: {**v, "n_weeks_sens": v["n_weeks"], "by_year": {"2018": 1}} for c, v in wt.items()}, fc.REFERENCE_CAT: {"n_weeks": 5, "n_weeks_sens": 5, "by_year": {}}}
    wc[fc.REFERENCE_CAT] = {"n_weeks": 5}
    full = {}
    for c, cj in cells.items():
        full[c] = {}
        for o, v in cj.items():
            v = dict(v)
            if v["status"] == "ok":
                v.update(effect_pct=-12.0, block_lo_pct=-9.0, block_hi_pct=8.0, cal_only={"status": "ok", "effect_pct": -3.0, "p": 0.3})
            else:
                v["cal_only"] = {"status": "too_few", "effect_pct": 4.0}
            full[c][o] = v
    passed = [{"category": "月底週", "outcome": "trade_rate", "effect_pct": -12.0, "covid_sensitivity": "沒變", "strict_controls": "變了", "calendar_only_closures": "沒變"}]
    a = {"meta": {"outcomes": [{"code": o, "label": l, "kind": k} for o, l, k in fc.OUTCOMES]}, "week_table": wt, "week_table_calendar_only": wc, "cells": full, "fdr_passed": passed}
    full["月底週"]["trade_rate"].update(status="ok", effect_pct=-12.0, p=0.001, q=0.01, band_lo_pct=-5.0, band_hi_pct=6.0, n_valid=40, n_weeks=47, block_lo_pct=-6.0, block_hi_pct=7.0,
                                       cal_only={"status": "ok", "effect_pct": -12.0, "p": 0.001, "q": 0.01})
    t = fc.tables_md(a)
    assert set(t) == {"weeks", "passed", "perday"}
    assert "| 月底週 | 交易率 | 40/47 | −12% | [−5, +6] | [−6, +7] |" in t["passed"]
    assert len(t["weeks"].splitlines()) == len(fc.CATS) + 1 + 2 and "-12" not in t["passed"]
    b = fc.b_expected_md(fc.calendar_closed(range(2017, 2024)), ("2020Q1", "2020Q2"), ("2020Q2",))
    assert "（太少）" in b and "| 開市 5 天 |" in b


# ---------------------------------------------------------------------------------------------
# C：S1 加日曆特徵（日期規則、事後乘數、兩臂的列、指標與判定）
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def rule_cal() -> fc.Calendar:
    return fc.rule_calendar(W)


def test_rule_closed_days_cover_the_inferred_pattern():
    closed = fc.rule_closed_days(range(2017, 2024))
    from datetime import date as D

    # 西方復活節：2019-04-21、2021-04-04；受難日與星期一都休市
    for d in (D(2019, 4, 19), D(2019, 4, 22), D(2021, 4, 2), D(2021, 4, 5), D(2020, 4, 10), D(2020, 4, 13)):
        assert d in closed, d
    for y in (2018, 2019, 2020, 2021):
        assert D(y, 12, 24) in closed
    assert D(2021, 5, 4) in closed and D(2021, 5, 3) in closed  # 2021 勞動節（週六）順延，遇到復活節星期一（5/3）再順延到 5/4
    assert D(2019, 5, 1) in closed and D(2021, 5, 5) not in closed
    assert D(2021, 12, 25) not in closed  # 週六本來就不是平日
    assert all(d.weekday() < 5 for d in closed)


def test_rule_calendar_open_days_and_week_membership(rule_cal):
    od = rule_cal.open_days
    assert od[wk("2019-04-15")] == 4  # 西方受難日 4/19
    assert od[wk("2019-04-22")] == 3  # 西方復活節星期一 4/22 + 東正教受難日 4/26
    assert od[wk("2021-03-29")] == 4  # 西方受難日 4/2
    assert od[wk("2021-04-05")] == 4  # 西方復活節星期一 4/5
    assert od[wk("2021-05-03")] == 3  # 5/3 復活節星期一、5/4 順延的勞動節
    assert od[wk("2019-12-23")] == 2 and od[wk("2021-12-20")] == 4  # 12/24–26；2021：12/24 週五
    assert od[wk("2019-06-03")] == 5
    # 與資料推定的 12 天（A 部分）比較：規則只多 2018-03-30
    p = Path(__file__).resolve().parents[1] / "docs" / "experiments" / "far_calendar.json"
    if p.exists():
        import json

        inferred = {pd.Timestamp(x).date() for x in json.loads(p.read_text(encoding="utf-8"))["A"]["meta"]["closure"]["data_inferred_extra"]}
        rule = {d for d in fc.rule_closed_days(range(2017, 2024)) if fc.week_monday(1).date() <= d <= fc.CUTOFF.date()}
        assert inferred <= rule
        extra = rule - inferred - {d for d in fc.calendar_closed(range(2017, 2024))}
        assert extra == {pd.Timestamp("2018-03-30").date()}


def test_cal_feature_table_is_pure_date_arithmetic():
    tab = fc.cal_feature_table(W)
    assert tab.shape == (W, len(fc.CAL_FEATURES)) and tab.dtype == np.float32
    j = {c: i for i, c in enumerate(fc.CAL_FEATURES)}
    assert tab[wk("2019-08-12"), j["c_open_days"]] == 4 and tab[wk("2019-08-12"), j["c_aug"]] == 1 and tab[wk("2019-08-12"), j["c_festival"]] == 1
    assert tab[wk("2019-12-30"), j["c_xmas_ny"]] == 1 and tab[wk("2019-12-30"), j["c_month_end"]] == 1
    assert tab[wk("2019-04-01"), j["c_month_first"]] == 1 and tab[wk("2019-06-03"), j["c_festival"]] == 0
    assert np.array_equal(tab, fc.cal_feature_table(W))  # 沒有隨機性、沒有資料


def test_weekly_multipliers_use_only_given_weeks_and_skip_thin_open_day_counts():
    # 週 10..15：開市 5 天的週 4 週（實際 ÷ 預期 = 2），開市 4 天的週 2 週（不足 3 週，不調整）
    week = np.repeat([10, 11, 12, 13, 14, 15], 50)
    y = np.zeros(300)
    y[::2] = 1  # 每週 25 個交易
    p = np.full(300, 0.25)
    p[:200] = 0.125  # 5 天的週：預期 6.25 → 實際 ÷ 預期 = 4
    od = np.full(20, 5)
    od[[14, 15]] = 4
    m = fc.weekly_multipliers(week, y, p, od)
    assert m[5] == pytest.approx(25 * 4 / (0.125 * 50 * 4)) and m[4] == 1.0
    m2 = fc.weekly_multipliers(week, y, p, od, min_weeks=2)
    assert m2[4] == pytest.approx(50 / (0.25 * 100))


class _FakeBooster:
    def __init__(self, ncol):
        self.ncol = ncol

    def predict(self, X, num_iteration=None):
        import far_models as fm

        z = X[:, 0] * 0.5 + (0.8 * X[:, -1] if self.ncol > len(fm.BEH) else 0.0)
        return 1 / (1 + np.exp(-(z - 3.0)))


def _c_stub(n=40_000):
    import far_models as fm

    s = _stub_jd(n)
    rng = np.random.default_rng(5)
    s.beh = rng.normal(0, 1, (n, len(fm.BEH))).astype(np.float32)
    s.y_trade = (rng.random(n) < 0.08).astype(np.int8)
    return s


def test_fold_s1_c_arms_share_rows_and_multiplier_uses_only_realized_weeks(tmp_path, monkeypatch):
    import json

    pytest.importorskip("sklearn")
    ft = pytest.importorskip("far_joint_tune")
    import far_models as fm

    ncols = []

    def fake_fit(Xtr, ytr, Xva, yva, names, **k):
        ncols.append((Xtr.shape[1], len(names)))
        return _FakeBooster(Xtr.shape[1]), 5

    monkeypatch.setattr(fm, "fit_gbm", fake_fit)
    s = _c_stub()
    per = ft.period_fold_tune(s, "2021Q3")
    out = fc.fold_s1_c(s, per, tmp_path / "c" / "2021Q3.npz")
    rows = np.flatnonzero(per.ev)
    assert np.array_equal(out["rows"], rows) and not s.is_dh[rows].any() and (s.t_end[rows] <= fc.CUTOFF).all()
    for k in fc.C_ARMS:  # 四個臂在同一批列上、機率合法
        a = out[f"p_{k}"]
        assert a.shape == (len(rows),) and np.isfinite(a).all() and 0 < a.min() and a.max() < 1
    nb = len(fm.BEH)
    assert ncols == [(nb, nb), (nb + len(fc.CAL_FEATURES), nb + len(fc.CAL_FEATURES))]  # 唯一差別是多 6 個日曆特徵
    info = json.loads(str(out["info_json"]))
    cal_last = int(s.week[per.cal].max()) + 1
    assert info["hist_last_target_week"] == cal_last <= int(s.week[rows].min())  # 乘數只用校準季（含）以前
    # 把校準季之後的標籤全改掉，乘數不變（只用已實現的週）
    s2 = _c_stub()
    s2.y_trade = s.y_trade.copy()
    late = (s2.week + 1) > cal_last
    s2.y_trade[late] = 1 - s2.y_trade[late]
    out2 = fc.fold_s1_c(s2, ft.period_fold_tune(s2, "2021Q3"))
    assert json.loads(str(out2["info_json"]))["multipliers"] == info["multipliers"]
    again = fc.fold_s1_c(s, per, tmp_path / "c" / "2021Q3.npz")  # 快取
    assert np.array_equal(again["p_cal"], out["p_cal"])


@pytest.mark.parametrize("bad", ["dh", "late"])
def test_fold_s1_c_refuses_bad_masks(bad):
    ft = pytest.importorskip("far_joint_tune")
    s = _c_stub()
    per = ft.period_fold_tune(s, "2021Q4")
    if bad == "dh":
        per.train[np.flatnonzero(s.is_dh & (s.t_end <= fc.CUTOFF))[0]] = True
    else:
        per.ev[np.flatnonzero((s.t_end > fc.CUTOFF) & ~s.is_dh)[0]] = True
    with pytest.raises(AssertionError):
        fc.fold_s1_c(s, per)


def test_c_metrics_recover_planted_calendar_effect_and_verdicts():
    rng = np.random.default_rng(11)
    n_week, per_week = 96, 400
    week = np.repeat(np.arange(20, 20 + n_week), per_week)  # 原點週
    tw = week + 1
    cal = fc.rule_calendar(W)
    od = cal.open_days[tw]
    p_true = 0.05 * np.where(od <= 4, 0.7, 1.0) * np.exp(rng.normal(0, 0.3, len(week)))
    y = (rng.random(len(week)) < p_true).astype(np.int8)
    cluster = rng.integers(0, 500, len(week))
    p_base = np.clip(0.05 * np.exp(rng.normal(0, 0.3, len(week))), 1e-4, 0.9)
    p_good = np.clip(p_base * np.where(od <= 4, 0.7, 1.0), 1e-4, 0.9)
    a = {"week": week, "y": y, "cluster": cluster, "p_base": p_base, "p_cal": p_good, "p_mult": p_good, "p_multrel": p_base}
    groups = {"任一節慶週": cal.masks["任一節慶週"], "8 月": cal.masks["8 月"], "開市 ≤4 天": cal.open_days <= 4}
    r = fc.c_metrics(a, groups, reps=300)
    assert r["n_weeks"] == n_week and r["arms"]["cal"]["log_loss_rel_improvement"]["lo"] > 0
    assert r["arms"]["cal"]["wape_rel_improvement"]["value"] > 0
    ae_b, ae_c = r["arms"]["base"]["actual_over_expected"]["開市 ≤4 天"], r["arms"]["cal"]["actual_over_expected"]["開市 ≤4 天"]
    assert ae_b["value"] < 0.85 and abs(ae_c["value"] - 1) < 0.15 and ae_b["n_weeks"] == ae_c["n_weeks"] > 0
    assert abs(r["arms"]["multrel"]["log_loss_rel_improvement"]["value"]) < 1e-9  # 與基準相同的臂：差 0
    assert fc.c_verdict(0.01, 0.2) == "有用（只看方向）" and fc.c_verdict(-0.01, 0.2) == "對彙總預測有用、對個人排序沒有"
    assert fc.c_verdict(-0.01, -0.2) == "沒有用" and fc.c_verdict(0.01, -0.1).startswith("只有個人排序過")
    with pytest.raises(AssertionError, match="2022"):
        fc.c_metrics({**a, "week": a["week"] + 200}, groups, reps=10)


def test_b_and_c_table_generators():
    cells, wt = _fake_cells()
    metrics = ["nll_S2", "nll_S3", "nll_S4", "nll_S5", "nll_S6", "nll_joint", "s2_sell_ae", "s1_ae_model", "s1_ae_rule"]
    bc = {}
    for c in fc.CATS:
        bc[c] = {}
        for m in metrics:
            if c == "季底週":
                bc[c][m] = {"status": "too_few", "n_weeks": 0}
            elif c == "聖週":
                bc[c][m] = {"status": "too_few", "n_weeks": 2, "effect_pct": -3.0, "n_valid": 2}
            else:
                bc[c][m] = {"status": "ok", "effect_pct": 6.2, "p": 0.001, "q": 0.01, "fdr_both": c == "8 月", "n_valid": 8, "n_weeks": 8}
    wtb = {c: (0 if c == "季底週" else 5) for c in [fc.REFERENCE_CAT, *fc.CATS]}
    b = {"arms": {"base": {"metrics": metrics, "week_table": wtb, "cells": bc}}}
    t = fc.b_tables_md(b)
    assert set(t) == {"b_nll_base", "b_ae_base"} and "| 季底週 |" not in t["b_nll_base"]
    assert r"| 8 月 | 5 | +6.2\* |" in t["b_nll_base"] and "| 聖週 | 5 | *−3.0* |" in t["b_nll_base"] and "+6.2†" in t["b_nll_base"]
    # C
    rng = np.random.default_rng(0)
    n = 96 * 50
    week = np.repeat(np.arange(20, 116), 50)
    p = rng.uniform(0.02, 0.1, n)
    a = {"week": week, "y": (rng.random(n) < p).astype(np.int8), "cluster": rng.integers(0, 80, n), "p_base": p, "p_cal": p * 0.9, "p_mult": p * 1.1, "p_multrel": p}
    cal = fc.rule_calendar(W)
    res = fc.c_metrics(a, {"任一節慶週": cal.masks["任一節慶週"], "8 月": cal.masks["8 月"], "開市 ≤4 天": cal.open_days <= 4}, reps=100)
    res["per_fold_log_loss_rel"] = {"2020Q1": {"cal": 0.01, "mult": -0.02, "multrel": 0.0}}
    ct = fc.c_tables_md(res)
    assert set(ct) == {"c_main", "c_ae", "c_fold"} and "判定" in ct["c_main"] and "| 2020Q1 | +1.00% | −2.00% | +0.00% |" in ct["c_fold"]
    assert ct["c_ae"].count("\n") == len(fc.C_ARMS) + 1

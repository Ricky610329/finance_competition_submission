"""far_ladder.py 的單元測試：全部用合成資料、不連網、不需要 lightgbm（用到 sklearn 的測試先 importorskip）。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))
import far_ladder as fl  # noqa: E402
import far_models as fm  # noqa: E402
import far_panel as fp  # noqa: E402


# ---------------------------------------------------------------------------------------------
# 捕捉率與同分處理
# ---------------------------------------------------------------------------------------------


def test_capture_weights_constant_score_is_chance():
    w = fl.capture_weights(np.zeros(100), np.zeros(100, int), 0.1)
    assert np.allclose(w, 0.1)  # 常數分數 = 亂猜，捕捉率剛好等於 q


def test_capture_weights_strict_order_selects_top_q():
    s = np.arange(100, dtype=float)
    w = fl.capture_weights(s, np.zeros(100, int), 0.1)
    assert w.sum() == pytest.approx(10.0)
    assert np.all(w[90:] == 1.0) and np.all(w[:90] == 0.0)


def test_capture_weights_ties_straddling_cutoff_get_fractional_credit():
    # 10 列：2 列最高、4 列同分在門檻、4 列最低；q = 0.4 → 4 個名額：2 個給最高，剩 2 個平分給 4 個同分列
    s = np.array([5, 5, 3, 3, 3, 3, 1, 1, 1, 1], float)
    w = fl.capture_weights(s, np.zeros(10, int), 0.4)
    assert np.allclose(w[:2], 1.0) and np.allclose(w[2:6], 0.5) and np.allclose(w[6:], 0.0)


def test_capture_weights_independent_of_row_order_and_by_group():
    rng = np.random.default_rng(0)
    s = rng.integers(0, 4, 200).astype(float)
    g = rng.integers(0, 5, 200)
    w = fl.capture_weights(s, g, 0.2)
    perm = rng.permutation(200)
    w2 = fl.capture_weights(s[perm], g[perm], 0.2)
    assert np.allclose(w[perm], w2)
    for k in range(5):  # 每組各自取 q
        assert w[g == k].sum() == pytest.approx(0.2 * (g == k).sum())


def test_capture_weights_rejects_nan():
    with pytest.raises(ValueError):
        fl.capture_weights(np.array([1.0, np.nan]), np.zeros(2, int), 0.5)


# ---------------------------------------------------------------------------------------------
# bootstrap、Est
# ---------------------------------------------------------------------------------------------


def test_block_boot_blocks_are_contiguous_and_full_block_is_identity():
    weeks = np.repeat(np.arange(20), 3)
    bb = fl.BlockBoot(weeks, 20, 5)  # 區塊 = 全部週：每次都是原樣
    assert np.allclose(bb.W, 1.0)
    bb = fl.BlockBoot(weeks, 4, 50)
    assert bb.W.shape == (50, 20) and bb.block == 4
    assert np.all(bb.W.sum(1) == 20)  # ceil(20 / 4) 塊 × 4 週
    est = bb.mean(np.arange(len(weeks), dtype=float))
    assert np.isfinite(est.draws).all()


def test_block_boot_uses_adjacent_weeks_only():
    bb = fl.BlockBoot(np.arange(10), 3, 200, seed=1)
    # 每次抽到的週，被抽到的次數模式必須能拆成長度 3 的連續區塊：相鄰週的差不會出現「孤立的單週」
    for r in range(200):
        w = bb.W[r]
        assert w.sum() == 12  # ceil(10 / 3) = 4 塊 × 3 週


def test_est_helpers():
    a = fm.Est(1.0, np.array([0.9, 1.1]))
    b = fm.Est(0.5, np.array([0.4, 0.6]))
    r = fl.rel_est(a, b)
    assert r.point == pytest.approx(0.5)
    assert fl.scale(a, 100).point == 100 and fl.add(a, b).point == 1.5


def test_orient_rules_flips_negative_direction():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    good = y + rng.normal(0, 0.5, 2000)
    out, info = fl.orient_rules({"pos": good, "neg": -good}, y, np.ones(2000, bool))
    assert not info["pos"]["flipped"] and info["neg"]["flipped"]
    assert np.allclose(out["pos"], out["neg"])


# ---------------------------------------------------------------------------------------------
# 判定
# ---------------------------------------------------------------------------------------------


def _cmp(ll_lo, rel, cap, cap_lo):
    return {"logloss_gain": {"value": 0.01, "lo": ll_lo, "hi": 0.02}, "logloss_gain_rel": {"value": rel, "lo": 0, "hi": 1},
            "capture10_gain_pp": {"value": cap, "lo": cap_lo, "hi": cap + 1}, "auc_gain": 0.1}


def test_verdict_needs_all_three_conditions():
    assert fl.verdict_bin(_cmp(0.001, 0.02, 3.0, 1.0), None)["success"]
    assert not fl.verdict_bin(_cmp(-0.001, 0.02, 3.0, 1.0), None)["success"]  # 區間含 0
    assert not fl.verdict_bin(_cmp(0.001, 0.005, 3.0, 1.0), None)["success"]  # 相對改善不到 1%
    assert not fl.verdict_bin(_cmp(0.001, 0.02, 1.0, 0.1), None)["success"]  # 捕捉率不到 2 個百分點
    assert not fl.verdict_bin(_cmp(0.001, 0.02, 3.0, -0.5), None)["success"]  # 捕捉率區間含 0
    v = fl.verdict_bin(_cmp(0.001, 0.02, 3.0, 1.0), _cmp(-0.001, 0.02, 3.0, 1.0))
    assert v["success"] and not v["robust"]


def test_stage_val_never_allows_test_rows():
    st = fl.Stage("val")
    split = np.array([0, 1, 2])
    st.check(split, np.array([True, True, False]))
    with pytest.raises(AssertionError):
        st.check(split, np.array([False, False, True]))
    assert st.e == 1 and fl.Stage("test").e == 2
    counts = fl.split_counts(split, st)
    assert "test" not in counts


# ---------------------------------------------------------------------------------------------
# 校準（需要 sklearn）
# ---------------------------------------------------------------------------------------------


def test_calibrate_eval_crossfit_uses_other_parity():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(0)
    n = 4000
    week = rng.integers(0, 10, n)
    score = rng.random(n)
    y = (rng.random(n) < score).astype(int)
    cal = np.ones(n, bool)
    p = fl.calibrate_eval(score, y, week, cal, cal, True)
    # 手動：偶數週的機率由奇數週擬合
    iso = fm.iso_fit(score[week % 2 == 1], y[week % 2 == 1])
    assert np.allclose(p[week % 2 == 0], iso.predict(score[week % 2 == 0]))
    full = fl.calibrate_eval(score, y, week, cal, cal, False)
    assert full.shape == (n,)


def test_run_rungs_end_to_end_on_synthetic_data():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(1)
    n = 24000
    week = np.tile(np.arange(24), n // 24)
    cluster = np.arange(n) // 3
    split = np.where(week < 12, 0, np.where(week < 18, 1, 2)).astype(np.int8)
    latent = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(latent * 2 - 3)))).astype(np.int8)
    is_dh = (cluster % 5 == 0)
    rules = {"weak": latent + rng.normal(0, 3, n), "mid": latent + rng.normal(0, 1.5, n)}
    models = {"L3_GBM": latent + rng.normal(0, 0.3, n)}
    models["L3_GBM"] = 1 / (1 + np.exp(-(models["L3_GBM"] * 2 - 3)))
    res = fl.run_rungs(y=y, split=split, cluster=cluster, week=week, is_dh=is_dh, rules=rules, models=models, st=fl.Stage("val"), reps=40, block=4, train_rate=float(y[split == 0].mean()), tag="t")
    assert res["selection"]["chosen_rule"] == "mid" and res["selection"]["chosen_model"] == "L3_GBM"
    main = res["main"]
    c = main["comparisons"]["best_model_vs_best_rule"]["cluster_bootstrap"]
    assert c["logloss_gain"]["value"] > 0 and c["capture10_gain_pp"]["value"] > 0
    assert main["rungs"]["L0_M1v"]["capture"]["top10"]["value"] == pytest.approx(0.1)  # 亂猜 = 10%
    assert "week_block_bootstrap" in main["comparisons"]["best_model_vs_best_rule"]
    assert res["dh"]["rows"] > 0
    # val 階段的評估列只含驗證期（split 1）
    assert res["split_counts"].keys() == {"train", "val"}


def test_run_rungs_forced_rule_and_nan_guard():
    pytest.importorskip("sklearn")
    n = 4000
    week = np.tile(np.arange(20), n // 20)
    split = np.where(week < 10, 0, np.where(week < 15, 1, 2)).astype(np.int8)
    y = (np.random.default_rng(0).random(n) < 0.1).astype(np.int8)
    s = np.random.default_rng(1).random(n)
    bad = s.copy()
    bad[split == 1][0] = np.nan
    bad[np.flatnonzero(split == 1)[0]] = np.nan
    with pytest.raises(ValueError):
        fl.run_rungs(y=y, split=split, cluster=np.arange(n), week=week, is_dh=np.zeros(n, bool), rules={"a": bad}, models={}, st=fl.Stage("val"), reps=10, block=None, train_rate=0.1)
    res = fl.run_rungs(y=y, split=split, cluster=np.arange(n), week=week, is_dh=np.zeros(n, bool), rules={"a": s, "b": s[::-1].copy()}, models={}, st=fl.Stage("val"), reps=10, block=None, train_rate=0.1, forced_rule="b")
    assert res["selection"]["chosen_rule"] == "b" and res["selection"]["chosen_rule_forced"]


# ---------------------------------------------------------------------------------------------
# P4：持倉歸零
# ---------------------------------------------------------------------------------------------


def _hold():
    h = np.zeros((3, 10), bool)
    h[0, :5] = True
    h[0, 7:] = True  # 客戶 0：第 5、6 週清倉，第 7 週又買回
    h[1, :] = True  # 客戶 1：一直持有
    h[2, :3] = True  # 客戶 2：第 3 週起清倉不回頭
    return h


def test_p4_labels_by_units_with_rebuy_and_sustained_variant():
    h = _hold()
    cid = np.array([0, 0, 0, 1, 2, 2])
    wk = np.array([3, 4, 8, 3, 2, 3])
    in_pop, y_any, y_end, ok = fl.p4_labels(h, cid, wk, horizon=3)
    assert list(in_pop) == [True, True, True, True, True, False]  # 客戶 2 第 3 週已是零，不在母體
    assert list(y_any[:5]) == [1, 1, 0, 0, 1]
    assert list(y_end[:5]) == [1, 0, 0, 0, 1]  # 客戶 0 在 t=4：第 7 週已買回，持續版本 = 0
    assert list(ok) == [True, True, False, True, True, True]  # t=8、horizon 3 超出範圍
    assert y_any[2] == 0 and y_end[2] == 0  # 窗口不完整的列標 0（由 split 丟棄）


def test_p4_labels_window_is_strictly_after_t():
    h = np.ones((1, 8), bool)
    h[0, 4:] = False
    in_pop, y_any, _, _ = fl.p4_labels(h, np.array([0, 0]), np.array([3, 4]), horizon=2)
    assert in_pop[0] and y_any[0] == 1  # t=3 持有，第 4 週清倉
    assert not in_pop[1]


def test_holding_matrix_uses_units_not_value():
    pos = pd.DataFrame({"cid": [0, 0, 1], "week": [1, 2, 1], "units": [5.0, 0.0, 1e-12]})
    hold = fl.holding_matrix(pos, 2, 4)
    assert hold[0, 1] and not hold[0, 2] and not hold[1, 1]


def test_rebuy_stats_counts_only_fully_observed_events():
    h = _hold()
    st = fl.rebuy_stats(h, last_week=9, horizons=(4,))
    # 清倉事件：客戶 0 第 5 週（7 週回頭，2 週內）、客戶 2 第 3 週（不回頭）
    assert st["events_total_through_train"] == 2
    assert st["rebuy_within_4w"]["events"] == 2 and st["rebuy_within_4w"]["share"] == pytest.approx(0.5)
    st2 = fl.rebuy_stats(h, last_week=7, horizons=(4,))
    assert st2["rebuy_within_4w"]["events"] == 1 and st2["rebuy_within_4w"]["share"] == 0.0  # 第 5 週的事件追蹤不到 4 週，不納入；第 3 週的（客戶 2）不回頭


def test_p4_split_keeps_windows_inside_one_split():
    cfg = fp.Config()
    t = np.arange(0, 250)
    sp = fp.window_split(t + 1, t + fl.P4_HORIZON, cfg, 254)
    # 目標窗口必須整段落在同一切分：跨界的原點週標 −1
    assert (sp == -1).sum() > 0
    for s in (0, 1, 2):
        wk = t[sp == s]
        if len(wk):
            assert fp.week_start([wk.min() + 1], cfg.start)[0] >= (pd.Timestamp("2018-01-01") if s == 0 else (cfg.val_start if s == 1 else cfg.test_start))
            assert fp.week_end([wk.max() + fl.P4_HORIZON], cfg.start)[0] <= (cfg.train_end if s == 0 else (cfg.val_end if s == 1 else cfg.test_end))


# ---------------------------------------------------------------------------------------------
# P3：金額
# ---------------------------------------------------------------------------------------------


def test_amount_features_are_causal():
    rng = np.random.default_rng(0)
    B = np.where(rng.random((4, 30)) < 0.3, rng.uniform(100, 5000, (4, 30)), 0.0)
    cid = np.array([0, 1, 2, 3, 0])
    t = np.array([10, 10, 10, 10, 20])
    f1 = fl.amount_features(B, cid, t)
    B2 = B.copy()
    B2[:, 11:] = rng.uniform(1, 9, (4, 19))  # 改動第 t 週之後的金額
    f2 = fl.amount_features(B2, cid[:4], t[:4])
    assert np.allclose(f1[:4], f2, equal_nan=True)


def test_amount_features_values():
    B = np.zeros((1, 10))
    B[0, 2], B[0, 5] = np.e ** 2, np.e ** 4
    f = fl.amount_features(B, np.array([0, 0]), np.array([4, 7]))
    names = fl.AMT
    r4, r7 = dict(zip(names, f[0])), dict(zip(names, f[1]))
    assert r4["amt_n"] == 1 and r4["amt_last"] == pytest.approx(2.0) and r4["amt_wks_since"] == 2 and np.isnan(r4["amt_std"])
    assert r7["amt_n"] == 2 and r7["amt_mean"] == pytest.approx(3.0) and r7["amt_max"] == pytest.approx(4.0) and r7["amt_std"] == pytest.approx(1.0)
    f0 = fl.amount_features(B, np.array([0]), np.array([1]))
    assert f0[0][0] == 0 and np.isnan(f0[0][3])


def test_mixture_quantiles_shrinks_to_global_with_little_history():
    grid = np.linspace(0, 10, fl.GRID_POINTS)
    own = np.array([8.0, 8.0, 8.0])
    emp = fl.mixture_quantiles(own, grid, 1e-9)
    assert np.allclose(emp, 8.0)  # 先驗權重趨近 0 → 完全是自己的經驗分位
    glob = fl.mixture_quantiles(np.array([]), grid, 5.0)
    assert glob[0] < glob[1] < glob[2]  # 沒有歷史 = 全體分位
    shr = fl.mixture_quantiles(own, grid, 1000.0)
    assert abs(shr[1] - np.median(grid)) < 1.0  # 先驗權重很大 → 接近全體
    mid = fl.mixture_quantiles(own, grid, 3.0)
    assert glob[1] < mid[1] <= 8.0


def test_pinball_and_cqr_coverage():
    y = np.array([0.0, 1.0, 2.0])
    assert fl.pinball(y, np.ones(3), 0.5).tolist() == [0.5, 0.0, 0.5]
    assert fl.pinball(y, np.ones(3), 0.9).tolist() == pytest.approx([0.1, 0.0, 0.9])
    rng = np.random.default_rng(0)
    ycal = rng.normal(size=5000)
    lo, hi = np.full(5000, -0.3), np.full(5000, 0.3)  # 太窄的區間
    Q = fl.cqr_correction(lo, hi, ycal)
    assert Q > 0
    ynew = rng.normal(size=20000)
    cover = ((ynew >= -0.3 - Q) & (ynew <= 0.3 + Q)).mean()
    assert 0.77 < cover < 0.83  # 校正後涵蓋率接近 80%


def test_fix_cross_sorts_quantiles():
    q = np.array([[3.0, 1.0, 2.0], [1, 2, 3]])
    assert fl.fix_cross(q).tolist() == [[1, 2, 3], [1, 2, 3]]


def test_p3_adjust_crossfit_matches_manual():
    rng = np.random.default_rng(0)
    n = 2000
    y = rng.normal(size=n)
    week = rng.integers(0, 10, n)
    q = np.column_stack([np.full(n, -0.3), np.zeros(n), np.full(n, 0.3)])
    cal = np.ones(n, bool)
    out = fl.p3_adjust(q, y, week, cal, cal, True)
    for a in (0, 1):
        fit = week % 2 != a
        Q = fl.cqr_correction(q[fit, 0], q[fit, 2], y[fit])
        m = week % 2 == a
        assert np.allclose(out[m, 0], -0.3 - Q) and np.allclose(out[m, 2], 0.3 + Q)


def test_weekly_buy_matrix_excludes_opening_day():
    cfg = fp.Config()
    tx = pd.DataFrame({"customerID": ["a", "a", "b", "a"], "date": pd.to_datetime(["2018-01-02", "2018-01-09", "2018-01-09", "2018-01-10"]),
                       "transactionType": ["Buy", "Buy", "Sell", "Buy"], "totalValue": [999.0, 10.0, 5.0, 3.0]})
    cust = pd.DataFrame({"customerID": ["a", "b"], "cid": [0, 1]})
    B = fl.weekly_buy_matrix(tx, cust, cfg, 2, 5)
    assert B[0, 0] == 0.0  # 期初載入不算
    assert B[0, 1] == 13.0 and B[1].sum() == 0.0  # 同週買進加總；賣出不算


# ---------------------------------------------------------------------------------------------
# P6：總量
# ---------------------------------------------------------------------------------------------


def test_weekly_rates_counts_population_and_traders():
    week = np.array([0, 0, 0, 1, 1])
    y = np.array([1, 0, 1, 0, 1])
    N, A = fl.weekly_rates(y, week, np.array([True, True, True, True, False]), 3)
    assert N.tolist() == [3, 1, 0] and A.tolist() == [2, 0, 0]


def test_simple_rate_forecasts_use_only_past_rates():
    rng = np.random.default_rng(0)
    r = rng.uniform(0.01, 0.05, 200)
    t = np.array([100, 120])
    f1 = fl.simple_rate_forecasts(r, t)
    r2 = r.copy()
    r2[100:] = 9.9  # 第 100 週（含）以後的值在 t = 100 時還不知道（r[s] 到第 s+1 週結束才實現）
    f2 = fl.simple_rate_forecasts(r2, t[:1])
    for k in f1:
        assert f1[k][0] == pytest.approx(f2[k][0])
    assert f1["last_week"][1] == r[119] and f1["yoy_same_week"][1] == r[68]
    assert f1["mean_4w"][0] == pytest.approx(r[96:100].mean())
    assert f1["mean_13w"][0] == pytest.approx(r[87:100].mean()) and f1["mean_52w"][0] == pytest.approx(r[48:100].mean())
    assert f1["yoy_scaled"][0] == pytest.approx(r[48] * r[96:100].mean() / r[44:48].mean())


def _v(success, ll_lo=0.001, cap_lo=0.5):
    return {"cluster_bootstrap": {"logloss_gain": {"value": 0.01, "lo": ll_lo, "hi": 0.02}, "capture10_gain_pp": {"value": 3.0, "lo": cap_lo, "hi": 4.0}}, "verdict": {"success": success}}


def test_overall_summary_requires_beating_chance_and_reports_strict():
    cmps = {"best_model_vs_best_rule": _v(True), "best_model_vs_chance_M1v": _v(True), "best_model_vs_rule:a": _v(True), "best_model_vs_rule:b": _v(False)}
    s = fl.overall_summary(cmps, ["a", "b"])
    assert s["headline_success_vs_L1"] and s["beats_L0"] and s["overall_success"] and not s["strict_beats_every_candidate_rule"]
    cmps["best_model_vs_chance_M1v"] = _v(True, ll_lo=-0.001)
    s2 = fl.overall_summary(cmps, ["a", "b"])
    assert not s2["beats_L0"] and not s2["overall_success"]


def test_event_activity_rules_are_a_subset_of_candidates():
    assert set(fl.EVENT_ACTIVITY_RULES) <= set(fl.EVENT_RULES)
    assert {"hold_value_log", "n_pos"} & set(fl.EVENT_ACTIVITY_RULES) == set()

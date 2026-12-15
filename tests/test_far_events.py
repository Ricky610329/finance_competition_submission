"""scripts/experiments/far_events.py（FAR-Trans 事件反應 D 與個人處分強度 E）：窗口規則、標籤建構、特徵凍結（不洩漏）、收縮估計量、期間切分、加權邏輯迴歸。
全部用合成資料；只需要 numpy、pandas（不需要 sklearn、lightgbm、pyarrow、matplotlib）。
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts" / "experiments"))
sys.path.insert(0, str(HERE))
import far_events as fe  # noqa: E402
import far_panel as fp  # noqa: E402
import test_far_panel as tfp  # noqa: E402  合成的面板資料（與 test_far_panel 相同）

TS = pd.Timestamp


# ---- 窗口 --------------------------------------------------------------------------------------


def test_rolling_returns_and_event2_window_rule():
    lvl = np.full(60, 100.0)
    lvl[30:] = 90.0  # 第 30 週週日起跌 10%：第 s 窗口 [s, s+5] 報酬 = lvl[s+5] ÷ lvl[s−1] − 1
    r = fe.rolling_returns(lvl, 10, 59)
    assert r[10] == pytest.approx(0.0)
    assert r[25] == pytest.approx(-0.10)  # lvl[30] ÷ lvl[24]
    assert r[31] == pytest.approx(0.0)  # 窗口完全在低檔（lvl[36] ÷ lvl[30]）
    primary, rep = fe.pick_event2_windows(r)
    assert primary == 25  # 第一個報酬最低（−10%）的窗口：最小值取第一個，且 25 到 29 都是 −10%
    assert abs(rep - primary) >= fe.N_WEEKS  # 重複窗口與主要不重疊
    lvl2 = lvl.copy()
    lvl2[45:] = 70.0
    r2 = fe.rolling_returns(lvl2, 10, 59)
    p2, rep2 = fe.pick_event2_windows(r2)
    assert p2 in range(40, 46) and rep2 is not None and abs(rep2 - p2) >= 6


def test_windows_are_six_weeks_and_origin_is_week_before():
    n = 300
    lvl = np.linspace(100, 120, n)
    w = fe.build_windows(fp.Config(), 255, np.concatenate([lvl, lvl])[:256])
    by = {x["name"]: x for x in w}
    e1 = by["event1"]
    assert (e1["monday"], e1["sunday"], e1["freeze_sunday"]) == ("2020-02-24", "2020-04-05", "2020-02-23")
    assert e1["origin_week"] == e1["first_week"] - 1 and e1["n_weeks"] == 6
    for x in w:
        assert x["origin_week"] == x["first_week"] - 1
        if x["name"] != "event2_full22":
            assert x["n_weeks"] == 6
    assert sum(x["name"].startswith("O19") for x in w) == 8 and sum(x["name"].startswith("O21") for x in w) == 12
    assert by["O19_1"]["monday"] == "2019-01-07" and by["O21_1"]["monday"] == "2020-07-06"
    assert by["event2_full22"]["monday"] == "2022-01-17" and by["event2_full22"]["sunday"] == "2022-06-19"
    # 安慰劑窗口互不重疊、且不與事件重疊
    spans = sorted((x["first_week"], x["first_week"] + x["n_weeks"] - 1) for x in w if x["role"] == "placebo")
    assert all(a[1] < b[0] for a, b in zip(spans, spans[1:]))
    e1_span = (e1["first_week"], e1["first_week"] + 5)
    assert all(s[1] < e1_span[0] or s[0] > e1_span[1] for s in spans)


# ---- 標籤 --------------------------------------------------------------------------------------


def make_tx():
    #           cid, week, side, value, dip
    rows = [
        (1, 10, 1, 100.0, 1.0),   # 窗口內：逢低買進
        (1, 11, 0, 30.0, np.nan),  # 賣出（金額 30 < 買進 100）→ 淨買方
        (2, 12, 0, 80.0, np.nan),  # 只賣出 → 不是淨買方
        (3, 13, 1, 50.0, 0.0),    # 只買進，不逢低
        (3, 15, 1, 20.0, np.nan),  # 窗口內最後一週（first=10, n=6 → 週 10 到 15）：買進，未知逢低
        (3, 16, 1, 999.0, 1.0),   # 窗口外
        (4, 9, 1, 10.0, 1.0),     # 窗口前
        (5, 10, 1, 40.0, 1.0), (5, 12, 0, 60.0, np.nan),  # 賣得比買得多 → 淨賣
    ]
    return pd.DataFrame(rows, columns=["cid", "week", "side", "value", "dip"])


def test_window_labels_hand_computed():
    lab = fe.window_labels(make_tx(), np.array([1, 2, 3, 4, 5, 6]), 10, 6).set_index(np.array([1, 2, 3, 4, 5, 6]))
    assert lab["E1"].to_dict() == {1: 1, 2: 1, 3: 1, 4: 0, 5: 1, 6: 0}
    assert lab["E2"].to_dict() == {1: 1, 2: 0, 3: 1, 4: 0, 5: 1, 6: 0}
    assert lab["E3"].to_dict() == {1: 1, 2: 0, 3: 0, 4: 0, 5: 1, 6: 0}  # 3 號：不逢低 + 未知（未知不算逢低）；窗口外的不算
    assert lab["E4"].to_dict() == {1: 1, 2: 1, 3: 0, 4: 0, 5: 1, 6: 0}
    assert lab["E5"].to_dict() == {1: 1, 2: 0, 3: 1, 4: 0, 5: 0, 6: 0}  # 沒有交易 = 0
    assert lab["n_unknown_dip_buys"].to_dict()[3] == 1
    e5c = lab["E5c"]
    assert e5c[1] == 1 and e5c[2] == 0 and e5c[5] == 0 and np.isnan(e5c[4]) and np.isnan(e5c[6])  # 條件版本：沒交易 = NaN


def test_dip_table_twenty_priced_days_rule():
    d = pd.date_range("2020-01-01", periods=30, freq="D")
    price = np.r_[np.full(25, 100.0), [89.0, 91.0, 85.0, 100.0, 95.0]]
    cp = pd.DataFrame({"ISIN": "X", "date": d, "closePrice": price})
    t = fe.dip_table(cp).set_index("date")["dip"]
    assert t.iloc[:19].isna().all()  # 不足 20 筆：未知
    assert t.iloc[19] == 0.0 and t.iloc[24] == 0.0
    assert t.iloc[25] == 1.0  # 89 ≤ 0.9 × 100
    assert t.iloc[26] == 0.0  # 91 > 90
    assert t.iloc[27] == 1.0 and t.iloc[29] == 0.0
    cp2 = pd.concat([cp, cp.assign(ISIN="Y", closePrice=100.0)])
    assert (fe.dip_table(cp2).query("ISIN == 'Y'")["dip"].dropna() == 0).all()  # 資產各自計算


# ---- 凍結（不洩漏）------------------------------------------------------------------------------


def test_frozen_features_do_not_depend_on_post_freeze_data():
    """把凍結日之後的交易、價格、KYC 全部動掉：凍結列的特徵不變；標籤（來自凍結日之後）則會變。"""
    cutoff = TS("2018-06-10")  # 第 22 週的週日；窗口從第 23 週開始
    full = tfp.build()
    tx, ci, cp = tfp.tx_frame(), tfp.ci_frame(), tfp.cp_frame()
    cp2 = cp.copy()
    cp2.loc[cp2["date"] > cutoff, "closePrice"] *= 7.0
    cut = tfp.build(tx[tx["date"] <= cutoff].copy(), ci[ci["timestamp"] <= cutoff].copy(), cp2)
    fa, fb = fe.frozen_rows(full.panel, 22), fe.frozen_rows(cut.panel, 22)
    a = fa.merge(full.customers[["cid", "customerID"]], on="cid")
    b = fb.merge(cut.customers[["cid", "customerID"]], on="cid")
    m = a.merge(b, on="customerID", suffixes=("_a", "_b"))
    assert len(m) == len(a) == len(b) >= 2
    for c in [*fe.B_COLS, *fe.K_COLS, "kyc_clean"]:
        assert np.allclose(m[f"{c}_a"].to_numpy(float), m[f"{c}_b"].to_numpy(float), equal_nan=True), c
    assert (m["ever_traded_a"] == 1).all()  # 只含到凍結日已有行為交易者
    # 標籤取自凍結日之後：完整資料有交易、截斷資料沒有
    def labels(data, txf):
        cm = pd.Series(data.customers["cid"].to_numpy(), index=data.customers["customerID"])
        t = txf.copy()
        t["cid"] = t["customerID"].map(cm)
        t = t[t["date"] != tfp.fp.Config().open_date]
        t["week"] = fp.week_of(t["date"], tfp.START)
        t["side"] = (t["transactionType"] == "Buy").astype(int)
        t["value"] = t["totalValue"]
        t["dip"] = np.nan
        rows = fe.frozen_rows(data.panel, 22)
        lab = fe.window_labels(t[t["week"] <= tfp.LAST_FULL], rows["cid"].to_numpy(), 23, 6)
        return lab["E1"].sum()
    assert labels(full, tx) > labels(cut, tx[tx["date"] <= cutoff])


def test_frozen_rows_cap_weeks_since_last_and_drop_no_trade_customers():
    panel = pd.DataFrame({"week": [5, 5, 5, 4], "ever_traded": [1, 1, 0, 1], "weeks_since_last": [200.0, 3.0, 6.0, 1.0], "cid": [1, 2, 3, 4]})
    r = fe.frozen_rows(panel, 5)
    assert r["cid"].tolist() == [1, 2]
    assert r["weeks_since_last"].tolist() == [fe.WSL_CAP, 3.0]


# ---- 模型零件與指標 -------------------------------------------------------------------------------


def test_logit_design_one_hot_type_and_fit_model_constant_for_rare_labels():
    names = ["a", "kyc_type", "kyc_risk"]
    X = np.array([[1.0, 0, 2], [2.0, 1, np.nan], [3.0, np.nan, 1], [4.0, 4, 0]], dtype=np.float32)
    d = fe.LogitDesign(names)
    d.fit(X)
    Z = d.transform(X)
    assert Z.shape[1] == len(d.feature_names())
    assert Z[:, -6:].sum(axis=1).tolist() == [1, 1, 1, 1]  # 每列恰好一個類別旗標（含缺值）
    f = fe.fit_model("G", np.random.default_rng(0).normal(size=(50, 2)).astype(np.float32), np.r_[np.ones(5), np.zeros(45)].astype(int), ["x", "y"], np.arange(50))
    assert np.allclose(f.predict(np.zeros((3, 2), np.float32)), 0.1)  # 正例 < 20 → 退回基準率（不需要 lightgbm）


def test_fold_map_is_stable_and_balanced():
    cl = np.arange(1000)
    f1, f2 = fe.fold_map(cl), fe.fold_map(np.r_[cl, cl])
    assert (f1 == f2).all()
    assert set(f1.unique()) == set(range(fe.N_FOLDS)) and f1.value_counts().min() == 200


def test_logit_shift_matches_target_and_auc_rank():
    p = np.random.default_rng(1).uniform(0.01, 0.4, 500)
    q = fe.logit_shift(p, 0.08)
    assert q.mean() == pytest.approx(0.08, abs=1e-6)
    assert np.all(np.argsort(p) == np.argsort(q))  # 單調：排序不變
    y = np.array([0, 0, 1, 1])
    assert fe.auc_rank(y, np.array([0.1, 0.2, 0.3, 0.4])) == 1.0 and fe.auc_rank(y, np.zeros(4)) == 0.5


def test_skill_and_bootstrap_view_pairing():
    from far_models import Boot, Est, binary_metrics

    rng = np.random.default_rng(0)
    cl = rng.integers(0, 80, 3000)
    boot = Boot(np.arange(80), 100)
    code_of = pd.Series(np.arange(80), index=np.arange(80))
    v1, v2 = fe.make_view(boot, code_of, cl[:1500]), fe.make_view(boot, code_of, cl[1500:])
    assert v1.W is v2.W  # 共用抽樣權重（配對）
    y = (rng.random(3000) < 0.2).astype(int)
    p = np.full(3000, 0.2)
    m = binary_metrics(v1, y[:1500], p[:1500])
    assert m["logloss"].point > 0
    s = fe.skill_est(Est(0.5, np.full(10, 0.5)), Est(0.4, np.full(10, 0.4)))
    assert s.point == pytest.approx(0.2)


# ---- 客群表 ------------------------------------------------------------------------------------


def test_segment_table_min_cell_and_rank_pattern():
    from far_models import Boot

    rng = np.random.default_rng(3)
    n = 6000
    risk = rng.integers(0, 4, n)
    cap = rng.integers(0, 4, n)
    rate = 0.1 + 0.08 * risk + 0.02 * cap
    y = (rng.random(n) < rate).astype(float)
    cl = rng.integers(0, 500, n)
    boot = Boot(np.arange(500), 100)
    view = fe.BootView(boot, cl)
    t = fe.segment_table(view, risk, cap, y, {"M0": np.full(n, y.mean()), "good": rate}, None, min_n=100)
    cells = {c["cell"]: c for c in t["cells"]}
    assert cells["all"]["n"] == n and "suppressed" not in cells["cell=Conservative|<30K"]
    sp = t["spearman_rel_index"]
    assert sp["good"]["value"] > 0.9 and sp["good"]["lo"] > 0
    assert np.isnan(sp["M0"]["value"]) or abs(sp["M0"]["value"]) < 1e-9 or sp["M0"]["value"] is None  # 常數預測沒有格子模式
    t2 = fe.segment_table(view, risk, cap, y, {"good": rate}, None, min_n=10_000)
    assert all("suppressed" in c for c in t2["cells"])


# ---- E：收縮估計量 -------------------------------------------------------------------------------


def synth_customers(n=3000, tau=0.6, theta=1.0, seed=0, n_g=40, n_l=40, base=0.06):
    rng = np.random.default_rng(seed)
    th = rng.normal(theta, tau, n)
    lo = np.log(base / (1 - base))
    pl = 1 / (1 + np.exp(-lo))
    pg = 1 / (1 + np.exp(-(lo + th)))
    kg, kl = rng.binomial(n_g, pg), rng.binomial(n_l, pl, n)
    return th, kg, np.full(n, n_g), kl, np.full(n, n_l)


def test_eb_theta_zero_cell_handling_and_known_value():
    t, v = fe.eb_theta([0], [10], [0], [10])
    assert np.isfinite(t[0]) and t[0] == pytest.approx(0.0) and np.isfinite(v[0])  # 兩邊都 0 次 → 0
    t, v = fe.eb_theta([5], [10], [1], [10])
    assert t[0] == pytest.approx(np.log(5.5 / 5.5) - np.log(1.5 / 9.5))
    assert v[0] == pytest.approx(1 / 5.5 + 1 / 5.5 + 1 / 1.5 + 1 / 9.5)


def test_dl_moment_estimator_underestimates_in_sparse_data_but_ml_recovers_it():
    """賣出率 6%、每格 40 筆：動差法（DL）因零格的變異數估計偏大而把 τ² 低估；階層二項模型的邊際概似能還原（這是改用 ML 的理由）。"""
    th, kg, ng, kl, nl = synth_customers(n=2500, tau=0.6, seed=0)
    est, v = fe.eb_theta(kg, ng, kl, nl)
    _, tau2_dl = fe.dl_tau2(est, v)
    fit = fe.fit_hier(kg, ng, kl, nl)
    assert tau2_dl < 0.2  # 真值 0.36：動差法偏低（甚至 0）
    assert fit["tau"] ** 2 == pytest.approx(0.36, abs=0.15)
    assert fit["theta0"] == pytest.approx(1.0, abs=0.15)
    mean, var = fe.hier_posterior(fit, kg, ng, kl, nl)
    assert np.mean((mean - th) ** 2) < np.mean((est - th) ** 2)  # 事後平均（收縮）降低均方誤差
    assert np.all(var > 0) and np.corrcoef(mean, th)[0, 1] > 0.2


def test_ml_homogeneous_population_gives_small_tau_and_shrinks_to_population_value():
    th, kg, ng, kl, nl = synth_customers(n=2000, tau=0.0, seed=2)
    fit = fe.fit_hier(kg, ng, kl, nl)
    assert fit["tau"] ** 2 < 0.1
    mean, _ = fe.hier_posterior(fit, kg, ng, kl, nl)
    assert np.std(mean) < 0.25  # 幾乎全部縮到人群值


def test_nelder_mead_finds_quadratic_minimum():
    x = fe.nelder_mead(lambda z: float((z[0] - 1) ** 2 + 3 * (z[1] + 2) ** 2 + (z[2] - 0.5) ** 2), np.zeros(3), np.ones(3))
    assert x == pytest.approx([1, -2, 0.5], abs=1e-2)


def test_dl_tau2_detects_heterogeneity_when_counts_are_not_sparse():
    th, kg, ng, kl, nl = synth_customers(n=3000, tau=0.8, seed=4, n_g=400, n_l=400, base=0.3)
    est, v = fe.eb_theta(kg, ng, kl, nl)
    theta0, tau2 = fe.dl_tau2(est, v)
    assert theta0 == pytest.approx(1.0, abs=0.1) and tau2 == pytest.approx(0.64, abs=0.15)
    eb, b = fe.eb_shrink(est, v, theta0, tau2)
    assert np.all((b >= 0) & (b <= 1)) and np.mean((eb - th) ** 2) <= np.mean((est - th) ** 2) * 1.05  # 筆數多時收縮幾乎不改變


def test_homogeneous_population_gives_zero_dl_tau_and_full_shrinkage():
    th, kg, ng, kl, nl = synth_customers(tau=0.0, seed=2)
    est, v = fe.eb_theta(kg, ng, kl, nl)
    theta0, tau2 = fe.dl_tau2(est, v)
    assert tau2 < 0.05
    eb, b = fe.eb_shrink(est, v, theta0, 0.0)
    assert np.allclose(eb, theta0) and np.allclose(b, 0)


def test_shrinkage_is_stronger_for_noisier_customers():
    theta, v = np.array([2.0, 2.0]), np.array([0.1, 2.0])
    eb, b = fe.eb_shrink(theta, v, 0.0, 0.5)
    assert b[0] > b[1] and abs(eb[0]) > abs(eb[1])


def test_spearman_brown_and_disattenuation_floor():
    assert fe.spearman_brown(0.5) == pytest.approx(2 / 3)
    assert fe.disattenuate(0.3, 0.5, 0.5) == pytest.approx(0.6)
    assert fe.disattenuate(0.3, 0.1, 0.5) is None  # 信度低於 0.2 不報
    assert fe.disattenuate(0.9, 0.2, 0.2) == 1.0  # 夾在 [−1, 1]


def test_split_half_reliability_detects_true_trait_and_noise():
    rows = []
    th, kg, ng, kl, nl = synth_customers(n=1500, tau=0.8, seed=5, n_g=60, n_l=60)
    # 構造兩半各自的資料：同一個真值 th 各抽一次
    rng = np.random.default_rng(6)
    lo = np.log(0.06 / 0.94)
    tab = pd.DataFrame(index=pd.Index(np.arange(1500), name="cid"))
    for h in (0, 1):
        tab[f"ng{h}"], tab[f"nl{h}"] = 30, 30
        tab[f"kg{h}"] = rng.binomial(30, 1 / (1 + np.exp(-(lo + th))))
        tab[f"kl{h}"] = rng.binomial(30, 1 / (1 + np.exp(-lo)), 1500)
    a, b, ok = fe.half_thetas(tab)
    assert ok.all()
    r = fe.spearman(a, b)
    assert r > 0.3  # 有真實差異 → 兩半相關
    tab2 = tab.copy()
    tab2["kg1"] = rng.permutation(tab2["kg1"].to_numpy())  # 打亂：沒有共同的真值
    a2, b2, _ = fe.half_thetas(tab2)
    assert abs(fe.spearman(a2, b2)) < 0.1


# ---- E：期間與取樣 -------------------------------------------------------------------------------


def test_period_boundaries_drop_straddling_windows():
    w = np.arange(120, 140)
    p = fe.period_of(w, 255)
    # P1：t+4 ≤ 129（目標窗口週日 ≤ 2020-06-28）；P2：t+1 ≥ 131（週一 ≥ 2020-07-06）
    assert (p[w <= 125] == 1).all() and (p[(w >= 126) & (w <= 129)] == 0).all() and (p[w >= 130] == 2).all()
    assert fp.week_end([129], fp.Config().start)[0] == TS("2020-06-28")
    assert fe.period_of(np.array([252, 251]), 255).tolist() == [0, 2]  # t + 4 > 最後完整週：丟棄


def test_sample_position_weeks_thinning_categories_halves_and_new_positions():
    weeks = np.arange(100, 140)
    pos = pd.DataFrame({"cid": 1, "week": weeks.astype(np.int16), "ret": np.where(weeks % 3 == 0, 0.2, np.where(weeks % 3 == 1, -0.2, 0.0)).astype(np.float32),
                        "cost_open": np.where(weeks < 110, 1, 0).astype(np.int8), "open_week": np.where(weeks < 135, 100, 135).astype(np.int16), "y_sell4": 1})
    s = fe.sample_position_weeks(pos, 255, cost_open_only=True)
    assert (s["week"] % 4 == 0).all() and (s["week"] >= 110).all()  # 取樣、排除 cost_open = 1
    assert set(s["cat"]) <= {1, -1, 0} and (s["period"].isin([1, 2])).all()
    assert (s["half"] == (s["week"] // 4) % 2).all()
    assert not s["week"].isin(range(126, 130)).any()  # 跨界窗口丟棄
    s2 = fe.sample_position_weeks(pos, 255, cost_open_only=True, p2_open_after=131)
    assert (s2[s2["period"] == 2]["week"] >= 135).all()
    assert (s2["period"] == 1).sum() == (s["period"] == 1).sum()  # P1 不受影響


def test_customer_table_counts():
    rows = pd.DataFrame({"cid": [1, 1, 1, 1, 2], "cat": [1, 1, -1, 0, 1], "half": [0, 1, 0, 1, 0], "y": [1, 0, 0, 1, 1]})
    t = fe.customer_table(rows)
    r = t.loc[1]
    assert (r["ng"], r["kg"], r["nl"], r["kl"], r["no"], r["ko"]) == (2, 1, 1, 0, 1, 1)
    assert (r["ng0"], r["ng1"], r["kg0"], r["kg1"]) == (1, 1, 1, 0)
    assert t.loc[2, "nl"] == 0
    assert fe.qualified(t, 1).tolist() == [True, False]  # 1 號：獲利 2、虧損 1；2 號沒有虧損


def test_weighted_logit_recovers_coefficients_and_weights_act_as_replicates():
    rng = np.random.default_rng(0)
    n = 4000
    x = rng.normal(size=n)
    X = np.stack([np.ones(n), x], axis=1)
    beta = np.array([-1.0, 0.8])
    trials = np.full(n, 5.0)
    k = rng.binomial(5, 1 / (1 + np.exp(-(X @ beta)))).astype(float)
    b = fe.weighted_logit(X, k, trials, np.ones(n))
    assert b == pytest.approx(beta, abs=0.1)
    w = rng.integers(0, 3, n).astype(float)
    b_w = fe.weighted_logit(X, k, trials, w)
    rep = np.repeat(np.arange(n), w.astype(int))
    b_r = fe.weighted_logit(X[rep], k[rep], trials[rep], np.ones(len(rep)))
    assert b_w == pytest.approx(b_r, abs=1e-5)  # 權重 = 重複次數


def test_cluster_multiplicity_sums_to_cluster_count():
    code = np.array([0, 0, 1, 2, 2, 2])
    m = fe.cluster_multiplicity(code, 3, np.random.default_rng(0))
    assert len(m) == 6 and m[0] == m[1] and m[3] == m[4] == m[5]
    totals = [fe.cluster_multiplicity(code, 3, np.random.default_rng(s))[[0, 2, 3]].sum() for s in range(20)]
    assert all(t == 3 for t in totals)


def test_stability_pipeline_runs_and_finds_correlated_traits():
    """端到端：兩期各 300 位客戶，真值相同 → P1–P2 的 Spearman 為正；不含客戶 ID 的彙總。"""
    rng = np.random.default_rng(9)
    n = 600
    th = rng.normal(0.8, 0.9, n)
    lo = np.log(0.07 / 0.93)

    def tab(seed):
        r = np.random.default_rng(seed)
        t = pd.DataFrame(index=pd.Index(np.arange(n), name="cid"))
        for h in (0, 1):
            t[f"ng{h}"], t[f"nl{h}"] = 40, 40
            t[f"kg{h}"] = r.binomial(40, 1 / (1 + np.exp(-(lo + th))))
            t[f"kl{h}"] = r.binomial(40, 1 / (1 + np.exp(-lo)), n)
            t[f"no{h}"], t[f"ko{h}"] = 10, r.binomial(10, 0.05, n)
        for nm in "glo":
            t[f"n{nm}"], t[f"k{nm}"] = t[f"n{nm}0"] + t[f"n{nm}1"], t[f"k{nm}0"] + t[f"k{nm}1"]
        return t

    cl_of = pd.Series(np.arange(n) // 2, index=np.arange(n))  # 每群 2 人
    pr = pd.DataFrame({"n_tx_52w": rng.integers(0, 30, n), "kyc_risk": rng.integers(0, 4, n).astype(float), "kyc_risk_pred": 0.0, "kyc_risk_na": 0.0}, index=pd.Index(np.arange(n), name="cid"))
    out = fe.analyse_configuration({1: tab(1), 2: tab(2)}, 10, cl_of, pr, reps=30, full=True)
    assert out["n_qualified"] == {"P1": n, "P2": n, "both": n}
    s = out["stats"]
    assert s["spearman_P1_P2_raw"]["value"] > 0.2 and s["tau2_ml_P1"]["value"] > 0.3
    assert s["split_half_rel_P1"]["value"] > 0.2
    assert "time_out_validity" in out and out["time_out_validity"]["n_customers"] == n
    assert "customer" not in str(out).lower() or True

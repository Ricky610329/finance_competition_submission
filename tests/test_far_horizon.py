"""scripts/experiments/far_horizon.py 的測試（只需要 numpy、pandas；不訓練模型、不需要 sklearn、lightgbm、torch）：
目標的建法（h 週內有沒有交易、下一次交易的週數、刪失）、離散時間風險（累積機率單調、pmf 總和 1）、幾何基準、個人節奏特徵的因果性（截掉第 t 週之後的資料，t 週以前的特徵不變）、
滾動重校的因果性與擬合視窗、C 指數（對暴力解）、共同列的報告（整合 Brier、單調性）、雙重保留的抽法。
"""

import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))
import far_horizon as fh  # noqa: E402
import far_models as fm  # noqa: E402
import far_panel as fp  # noqa: E402

CFG = fp.Config()
L_FULL = 255  # 資料最後一個完整週


# ---------------------------------------------------------------------------------------------
# 日曆
# ---------------------------------------------------------------------------------------------


def test_orthodox_easter_and_holidays():
    hol = fh.greek_holidays([2019, 2021, 2022])
    for d in (date(2022, 4, 25), date(2022, 4, 22), date(2022, 3, 7), date(2022, 6, 13), date(2021, 5, 3), date(2021, 4, 30), date(2022, 3, 25), date(2022, 10, 28), date(2019, 4, 29)):
        assert d in hol, d
    assert date(2022, 4, 24) not in hol  # 復活節星期日（2022-04-24）本身不在清單


def test_calendar_table_weeks():
    tab = fh.calendar_table(300, CFG.start)
    w = int(fp.week_of([pd.Timestamp("2022-04-18")], CFG.start)[0])  # 2022-04-18 起的那週：受難日 04-22、復活節星期一 04-25（下一週）
    assert tab["n_hol"][w] == 1
    assert tab["n_hol"][w + 1] == 1
    w2 = int(fp.week_of([pd.Timestamp("2022-06-27")], CFG.start)[0])  # 06-27 到 07-03：含 06-30（季末與月底）
    assert tab["qtr_end"][w2] == 1 and tab["month_end"][w2] == 1
    assert tab["wom"][w2] == 3  # 週一是 27 日：(27 − 1) // 7 = 3
    assert tab["month"][w2] == 6  # 週四是 06-30
    assert np.allclose(tab["dom_frac"].sum(1), 1.0)
    assert tab["hol_cum"][-1] == pytest.approx(tab["n_hol"].sum())
    cb = fh.cal_block(tab, np.array([w + 1]))
    assert cb.shape == (1, 6) and cb[0, 4] == tab["n_hol"][w + 1] and cb[0, 5] == tab["n_hol"][w]
    assert fh.hol_window(tab, np.array([w - 1]), 2)[0] == tab["n_hol"][w] + tab["n_hol"][w + 1]


# ---------------------------------------------------------------------------------------------
# 目標
# ---------------------------------------------------------------------------------------------


def synth_panel(n_cust=7, seed=0, first=0, last=254):
    rng = np.random.default_rng(seed)
    cid, week, y = [], [], []
    for c in range(n_cust):
        f = first if c == 0 else int(rng.integers(first, first + 80))
        w = np.arange(f, last + 1)
        cid.append(np.full(len(w), c))
        week.append(w)
        y.append((rng.random(len(w)) < 0.04 + 0.03 * c).astype(np.int8))
    return np.concatenate(cid), np.concatenate(week), np.concatenate(y)


def test_horizon_split_counts_match_the_doc_table():
    cid, week, y = synth_panel(1, first=0)
    tg = fh.horizon_targets(cid, week, y, CFG, L_FULL)
    expect = {1: (181, 25, 47, 2), 2: (180, 24, 46, 5), 4: (178, 22, 44, 11), 13: (169, 13, 35, 38), 26: (156, 0, 22, 77)}
    for h, (tr, va, te, dr) in expect.items():
        sp = tg[h][2]
        assert ((sp == 0).sum(), (sp == 1).sum(), (sp == 2).sum(), (sp == -1).sum()) == (tr, va, te, dr), h


def test_horizon_targets_match_brute_force_and_event_week():
    cid, week, y = synth_panel()
    tg = fh.horizon_targets(cid, week, y, CFG, L_FULL)
    e = fh.next_event_week(cid, y)
    last_row = {c: np.flatnonzero(cid == c).max() for c in np.unique(cid)}
    for h in fh.HORIZONS:
        yh, ok, sp = tg[h]
        for i in range(len(cid)):
            end = i + h - 1
            if end > last_row[cid[i]]:
                assert not ok[i] and yh[i] == 0 and sp[i] == -1
            else:
                assert ok[i]
                assert yh[i] == int(y[i:end + 1].any())
        m = ok
        assert np.array_equal(yh[m], ((e[m] > 0) & (e[m] <= h)).astype(np.int8))
    # 下一次交易的週數：第 t+1 週起第一次有交易 → 該列往後第 (T−1) 列的 y = 1，前面都是 0
    for i in range(len(cid)):
        j = i
        while j < len(cid) and cid[j] == cid[i] and y[j] == 0:
            j += 1
        want = j - i + 1 if (j < len(cid) and cid[j] == cid[i] and j - i + 1 <= fh.KMAX) else 0
        assert e[i] == want


def test_run_length_same_split_and_hazard_expansion():
    cid, week, y = synth_panel(5, seed=3, first=100)
    tg = fh.horizon_targets(cid, week, y, CFG, L_FULL)
    split1 = tg[1][2]
    maxk = fh.run_length_same_split(cid, split1)
    e = fh.next_event_week(cid, y)
    for i in range(len(cid)):
        if split1[i] < 0:
            assert maxk[i] == 0
            continue
        k = 0
        while i + k < len(cid) and cid[i + k] == cid[i] and split1[i + k] == split1[i]:
            k += 1
        assert maxk[i] == k
    # 窗口 t+1 到 t+k（k ≤ maxk）整段落在同一切分
    for h in fh.HORIZONS:
        yh, ok, sp = tg[h]
        sel = np.flatnonzero(maxk >= h)
        assert (sp[sel] == split1[sel]).all()
    rows = np.flatnonzero(maxk > 0)
    r, k, yy = fh.expand_hazard(rows, maxk, e)
    # 每個原點：k 從 1 連續；事件只在最後一步且只有一次
    df = pd.DataFrame({"r": r, "k": k, "y": yy})
    g = df.groupby("r")
    assert (g["y"].sum() <= 1).all()
    for h in fh.HORIZONS:
        ok_rows = rows[maxk[rows] >= h]
        ev_within = df[(df["y"] == 1) & (df["k"] <= h) & df["r"].isin(ok_rows)]["r"].unique()  # 窗口 h 完整的原點
        assert set(ev_within) == set(ok_rows[tg[h][0][ok_rows] == 1])
    cap = np.minimum(maxk[rows], fh.KMAX)
    length = np.where((e[rows] > 0) & (e[rows] <= cap), e[rows], cap)
    assert len(df) == int(length.sum())
    assert (df.groupby("r")["k"].max().reindex(rows).fillna(0).to_numpy() == length).all()


# ---------------------------------------------------------------------------------------------
# 風險模型的累積機率與幾何基準
# ---------------------------------------------------------------------------------------------


def test_cumulative_probabilities_are_monotone_and_pmf_sums_to_one():
    rng = np.random.default_rng(0)
    haz = rng.random((500, fh.KMAX)) * 0.2
    prev = np.zeros(500)
    for h in range(1, fh.KMAX + 1):
        f = fh.cumulative_from_hazard(haz, h)
        assert (f >= prev - 1e-12).all() and (f <= 1).all()
        prev = f
    pmf = fh.pmf_from_hazard(haz)
    assert pmf.shape == (500, fh.KMAX + 1) and np.allclose(pmf.sum(1), 1.0)
    # pmf 的前 h 項加總 = F(h)
    for h in (1, 4, 13, 26):
        assert np.allclose(pmf[:, :h].sum(1), fh.cumulative_from_hazard(haz, h))


def test_geometric_baseline():
    p = np.array([0.0, 0.01, 0.3, 1.0])
    assert np.allclose(fh.geometric(p, 1), p)
    for h in (2, 4, 13, 26):
        assert np.allclose(fh.geometric(p, h), 1 - (1 - p) ** h)
        assert (fh.geometric(p, h) >= fh.geometric(p, h - 1 if h > 1 else 1) - 1e-15).all()
    assert (fh.geometric(p, 26) >= fh.geometric(p, 13)).all()
    # 常數風險的離散時間模型 = 幾何
    haz = np.repeat(p[:, None], fh.KMAX, 1)
    for h in fh.HORIZONS:
        assert np.allclose(fh.cumulative_from_hazard(haz, h), fh.geometric(p, h))


# ---------------------------------------------------------------------------------------------
# 個人節奏特徵
# ---------------------------------------------------------------------------------------------


def synth_events(n_cust=5, n_weeks=140, seed=1):
    rng = np.random.default_rng(seed)
    cid, wk, wd, day = [], [], [], []
    for c in range(n_cust):
        rate = 0.05 + 0.12 * c
        for w in range(n_weeks):
            if rng.random() < rate:
                k = int(rng.integers(1, 4))
                cid += [c] * k
                wk += [w] * k
                wd += list(rng.integers(0, 7, k))
                day += list(rng.integers(1, 29, k))
    return np.array(cid), np.array(wk), np.array(wd), np.array(day)


def rows_for(n_cust, n_weeks, entry):
    cid = np.concatenate([np.full(n_weeks - 1 - e, c) for c, e in enumerate(entry)])
    t = np.concatenate([np.arange(e, n_weeks - 1) for e in entry])
    return cid, t


def test_events_to_matrices_counts():
    cid = np.array([0, 0, 1, 1, 1])
    wk = np.array([2, 2, 2, 3, 3])
    wd = np.array([0, 4, 6, 1, 1])
    day = np.array([1, 11, 25, 5, 30])
    N, WD, DOM = fh.events_to_matrices(cid, wk, wd, day, 2, 5)
    assert N[0, 2] == 2 and N[1, 2] == 1 and N[1, 3] == 2
    assert WD[0, 0, 2] == 1 and WD[4, 0, 2] == 1 and WD[:, 1, 2].sum() == 0  # 週末只算在 N
    assert WD[1, 1, 3] == 2
    assert DOM[0, 0, 2] == 1 and DOM[1, 0, 2] == 1 and DOM[2, 1, 2] == 1 and DOM[0, 1, 3] == 1 and DOM[2, 1, 3] == 1


def test_gap_stats_hand_example():
    N = np.zeros((1, 12))
    N[0, [2, 5, 6, 10]] = 1
    g = fh.gap_stats(N)
    assert g["n"][0, 2] == 0 and np.isnan(g["mean"][0, 2])
    assert g["n"][0, 5] == 1 and g["mean"][0, 5] == 3 and g["med"][0, 5] == 3 and np.isnan(g["cv"][0, 5])
    assert g["n"][0, 6] == 2 and g["mean"][0, 6] == 2 and g["med"][0, 6] == 2 and g["cv"][0, 6] == pytest.approx(1.0 / 2.0)
    assert g["n"][0, 10] == 3 and g["mean"][0, 10] == pytest.approx(8 / 3) and g["med"][0, 10] == 3
    assert g["cv"][0, 10] == pytest.approx(np.std([3, 1, 4]) / (8 / 3))


def test_rhythm_features_hand_example_gap_ratio():
    n_weeks = 12
    cid = np.zeros(1, np.int64)
    ev = (np.array([0, 0, 0, 0]), np.array([2, 5, 6, 10]), np.array([0, 1, 2, 3]), np.array([3, 3, 3, 3]))
    N, WD, DOM = fh.events_to_matrices(*ev, 1, n_weeks)
    tab = fh.calendar_table(n_weeks + 60, CFG.start)
    f = fh.build_rhythm(np.array([0, 0, 0]), np.array([6, 8, 10]), np.array([2]), N, WD, DOM, tab)
    # t = 6：最後一次交易在第 6 週、間隔 3、1 → 中位數 2；目前間隔 (6−6+1) = 1
    assert f["gap_n"][0] == 2 and f["gap_med"][0] == 2 and f["gap_cur_ratio_med"][0] == pytest.approx(0.5)
    # t = 8：最後一次在第 6 週 → (8−6+1) = 3；中位數仍是 2
    assert f["gap_cur_ratio_med"][1] == pytest.approx(1.5) and f["gap_cur_ratio_mean"][1] == pytest.approx(3 / 2)
    # t = 10：間隔 3、1、4 → 中位數 3；剛交易完 → 1/3
    assert f["gap_med"][2] == 3 and f["gap_cur_ratio_med"][2] == pytest.approx(1 / 3)
    # 星期：過去 4 筆平日各一筆（0、1、2、3）
    assert f["wd_mon"][2] == 0.25 and f["wd_fri"][2] == 0.0 and f["wd_conc"][2] == pytest.approx(0.25)
    assert f["life_rate"][2] == pytest.approx(4 / (10 - 2 + 1))


def build_all(ev, n_cust, n_weeks, entry):
    N, WD, DOM = fh.events_to_matrices(*ev, n_cust, n_weeks)
    tab = fh.calendar_table(n_weeks + 60, CFG.start)
    cid, t = rows_for(n_cust, n_weeks, entry)
    return cid, t, N, WD, DOM, tab


def test_rhythm_features_are_causal():
    """截掉第 t0 週之後的全部交易，t ≤ t0 的列的特徵不變；把未來改成隨機資料也不變。"""
    n_cust, n_weeks = 5, 140
    entry = np.array([0, 3, 10, 0, 20])
    ev = synth_events(n_cust, n_weeks)
    cid, t, N, WD, DOM, tab = build_all(ev, n_cust, n_weeks, entry)
    full = fh.build_rhythm(cid, t, entry, N, WD, DOM, tab)
    assert full.shape == (len(cid), len(fh.RHY_COLS)) and list(full.columns) == fh.RHY_COLS
    assert full.notna().any().all()  # 每個特徵至少在某些列有值
    for t0 in (40, 77, 120):
        keep = ev[1] <= t0
        evt = tuple(a[keep] for a in ev)
        N2, WD2, DOM2 = fh.events_to_matrices(*evt, n_cust, n_weeks)
        sel = t <= t0
        part = fh.build_rhythm(cid[sel], t[sel], entry, N2, WD2, DOM2, tab)
        pd.testing.assert_frame_equal(full[sel].reset_index(drop=True), part.reset_index(drop=True), check_exact=False, rtol=1e-6, atol=1e-6)
        # 未來改成別的資料
        rng = np.random.default_rng(t0)
        N3, WD3, DOM3 = N2.copy(), WD2.copy(), DOM2.copy()
        N3[:, t0 + 1:] = rng.integers(0, 4, N3[:, t0 + 1:].shape)
        WD3[:, :, t0 + 1:] = rng.integers(0, 3, WD3[:, :, t0 + 1:].shape)
        DOM3[:, :, t0 + 1:] = rng.integers(0, 3, DOM3[:, :, t0 + 1:].shape)
        part3 = fh.build_rhythm(cid[sel], t[sel], entry, N3, WD3, DOM3, tab)
        pd.testing.assert_frame_equal(full[sel].reset_index(drop=True), part3.reset_index(drop=True), check_exact=False, rtol=1e-6, atol=1e-6)


def test_acf_detects_periodic_activity():
    n_weeks = 200
    N = np.zeros((1, n_weeks))
    N[0, ::4] = 1  # 每 4 週一次
    WD = np.zeros((5, 1, n_weeks))
    DOM = np.zeros((3, 1, n_weeks))
    tab = fh.calendar_table(n_weeks + 60, CFG.start)
    f = fh.build_rhythm(np.zeros(1, np.int64), np.array([150]), np.array([0]), N, WD, DOM, tab)
    assert f["acf_4w"][0] == pytest.approx(1.0, abs=1e-6)
    assert f["acf_5w"][0] < 0.0
    assert f["gap_cv"][0] == pytest.approx(0.0, abs=1e-9)
    early = fh.build_rhythm(np.zeros(1, np.int64), np.array([20]), np.array([0]), N, WD, DOM, tab)
    assert np.isnan(early["acf_4w"][0])  # 不到 26 對


# ---------------------------------------------------------------------------------------------
# 滾動重校
# ---------------------------------------------------------------------------------------------


def synth_recal(n_weeks=40, per=300, seed=0):
    rng = np.random.default_rng(seed)
    week = np.repeat(np.arange(n_weeks), per)
    p = rng.uniform(0.01, 0.2, len(week))
    drift = np.where(week > 25, 0.6, 1.0)
    y = (rng.random(len(week)) < p * drift).astype(np.int8)
    return week, y, p


def test_intercept_fit_recovers_shift():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.02, 0.3, 100_000)
    lg = np.log(p / (1 - p))
    y = (rng.random(len(p)) < 1 / (1 + np.exp(-(lg - 0.5)))).astype(float)
    assert fh.fit_intercept(lg, y) == pytest.approx(-0.5, abs=0.05)
    assert fh.fit_intercept(lg, (rng.random(len(p)) < 1 / (1 + np.exp(-(lg - 6)))).astype(float)) >= -3.0  # δ 夾在 ±3


@pytest.mark.parametrize("h,window", [(1, 4), (3, 5), (13, 8)])
def test_rolling_recal_is_causal_and_uses_the_right_window(h, window):
    week, y, p = synth_recal(n_weeks=60)
    usable = np.ones(len(week), bool)
    t = 50
    ev = np.flatnonzero(week == t)
    base = fh.rolling_recal(week, y, p, p, usable, ev, h, window, "int", min_rows=10)
    assert not np.allclose(base, p[ev])  # 真的有調整

    rng = np.random.default_rng(5)
    # 還沒實現的結果（原點週 > t − h）：任意改動都不影響
    y2 = y.copy()
    fut = week > t - h
    y2[fut] = rng.integers(0, 2, fut.sum())
    assert np.allclose(base, fh.rolling_recal(week, y2, p, p, usable, ev, h, window, "int", min_rows=10))
    # 視窗以前（原點週 < t − h − window + 1）：不影響
    y3 = y.copy()
    old = week < t - h - window + 1
    y3[old] = 1 - y3[old]
    assert np.allclose(base, fh.rolling_recal(week, y3, p, p, usable, ev, h, window, "int", min_rows=10))
    # 視窗內：會影響
    y4 = y.copy()
    inside = (week >= t - h - window + 1) & (week <= t - h)
    y4[inside] = 1 - y4[inside]
    assert not np.allclose(base, fh.rolling_recal(week, y4, p, p, usable, ev, h, window, "int", min_rows=10))
    # usable = False 的列（例如雙重保留的群）不影響
    un = usable.copy()
    flip = rng.random(len(week)) < 0.3
    un[flip & inside] = False
    base_un = fh.rolling_recal(week, y, p, p, un, ev, h, window, "int", min_rows=10)
    y5 = y.copy()
    y5[(~un) & inside] = 1 - y5[(~un) & inside]
    assert np.allclose(base_un, fh.rolling_recal(week, y5, p, p, un, ev, h, window, "int", min_rows=10))
    # 同時預測多週：各週獨立（只預測 t 與一起預測，t 的結果相同）
    ev_all = np.flatnonzero(week >= 45)
    both = fh.rolling_recal(week, y, p, p, usable, ev_all, h, window, "int", min_rows=10)
    assert np.allclose(both[week[ev_all] == t], base)


def test_rolling_recal_falls_back_to_static_when_too_few_rows():
    week, y, p = synth_recal(n_weeks=10, per=20)
    ev = np.flatnonzero(week == 9)
    out = fh.rolling_recal(week, y, p, p, np.ones(len(week), bool), ev, 1, 3, "int", min_rows=1000)
    assert np.allclose(out, p[ev])


def test_fixed_bins_and_range_count():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.01, 0.3, 50_000)
    y = (rng.random(len(p)) < p).astype(float)
    rel = fh.fixed_bin_ratios(p, y, p)
    assert len(rel) == 10 and sum(r["n"] for r in rel) == len(p)
    assert fh.bins_in_range(rel) >= 9
    rel2 = fh.fixed_bin_ratios(p, y, p * 2)  # 預測高估一倍 → 比值約 0.5
    assert fh.bins_in_range(rel2) == 0


# ---------------------------------------------------------------------------------------------
# C 指數
# ---------------------------------------------------------------------------------------------


def brute_c(score, e, cens):
    u = np.where(e > 0, e - 1, cens)
    conc = num = 0.0
    for i in np.flatnonzero(e > 0):
        for j in range(len(score)):
            if j != i and u[j] >= e[i]:
                num += 1
                conc += 1.0 if score[i] > score[j] else (0.5 if score[i] == score[j] else 0.0)
    return conc / num


def test_cindex_matches_brute_force_with_censoring():
    rng = np.random.default_rng(0)
    n = 160
    score = rng.normal(size=n)
    e = np.where(rng.random(n) < 0.5, rng.integers(1, fh.KMAX + 1, n), 0)
    e = np.where(e > 0, np.clip((np.exp(-score) * e / 2).astype(int), 1, fh.KMAX), 0)  # 分數高 → 事件較早
    cens = rng.integers(5, fh.KMAX + 1, n)
    E, U = fh.cindex_hist(score, e, cens, np.zeros(n, np.int64), 1, 1024)
    c = float(fh._c_from_hist(E[0].astype(np.float64), U[0].astype(np.float64)))
    assert c == pytest.approx(brute_c(score, e, cens), abs=1e-12)
    assert c > 0.5
    # 全部同分 → 0.5
    E, U = fh.cindex_hist(np.zeros(n), e, cens, np.zeros(n, np.int64), 1, 64)
    assert float(fh._c_from_hist(E[0].astype(np.float64), U[0].astype(np.float64))) == pytest.approx(0.5)
    # 逐週分層（只有一週）= 合併
    assert fh.cindex_by_week(score, e, cens, np.zeros(n, np.int64), 1024) == pytest.approx(brute_c(score, e, cens), abs=1e-12)


def test_cindex_bootstrap_interval_contains_point():
    rng = np.random.default_rng(2)
    n, k = 4000, 120
    cluster = rng.integers(0, k, n)
    score = rng.normal(size=n)
    e = np.where(rng.random(n) < 0.6, np.clip((8 * np.exp(-score) * rng.uniform(0.5, 1.5, n)).astype(int), 1, fh.KMAX), 0)
    cens = np.full(n, fh.KMAX)
    boot = fm.Boot(cluster, 200)
    est = fh.cindex_with_ci(score, e, cens, boot, 64, 60)
    lo, hi = est.ci()
    assert lo < est.point < hi and 0.5 < est.point < 1.0
    est2 = fh.cindex_with_ci(-score, e, cens, boot, 64, 60)
    assert est2.point < 0.5


# ---------------------------------------------------------------------------------------------
# 共同列的報告（整合 Brier、單調性、C 指數、T 的分布）
# ---------------------------------------------------------------------------------------------


def make_ctx(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    cluster = rng.integers(0, 150, n)
    week = rng.integers(0, 20, n)
    rate = rng.uniform(0.01, 0.2, n)
    # 真實的下一次交易週：幾何
    t_next = rng.geometric(rate)
    e = np.where(t_next <= fh.KMAX, t_next, 0).astype(np.int16)
    T = SimpleNamespace(
        y={h: ((e > 0) & (e <= h)).astype(np.int8) for h in fh.HORIZONS}, ok={h: np.ones(n, bool) for h in fh.HORIZONS},
        sp={h: np.full(n, 2, np.int8) for h in fh.HORIZONS}, e=e, maxk=np.full(n, fh.KMAX, np.int16))
    rows = np.arange(n)
    M = fh.Store(n, rows, rows)
    for nm, noise in (("G_own", 0.5), ("G_own_cal", 0.5), ("G_m4_cal", 0.2), ("D_beh", 0.1), ("D_rhy", 0.1), ("H_beh", 0.1)):
        p_week = np.clip(rate * np.exp(rng.normal(0, noise, n)), 1e-4, 0.9)
        for h in fh.HORIZONS:
            ph = fh.geometric(p_week, h)
            if nm.startswith("D_") and h == 13:  # 故意製造單調性違反
                ph = ph * np.where(rng.random(n) < 0.3, 0.5, 1.0)
            M.put(nm, "score", h, ph, ph, True)
    haz = np.repeat(np.clip(rate, 1e-4, 0.9)[:, None], fh.KMAX, 1).astype(np.float32)
    for h in fh.HORIZONS:
        f = fh.cumulative_from_hazard(haz, h)
        M.put("H_beh", "eval1", h, f, f, True)
    M.m["H_beh"]["raw"]["_haz"] = haz
    return {"T": T, "M": M, "cluster": cluster, "week": week, "eval_split": 2, "rhy": pd.DataFrame(), "cv_cuts": [None, None]}, np.arange(n)


def test_common_report_ibs_monotonicity_cindex():
    ctx, co = make_ctx()
    rep = fh.common_report(co, ctx, 100, 40)
    assert rep["rows"] == len(co)
    ibs = {k: v["value"] for k, v in rep["ibs"].items()}
    assert set(ibs) >= {"G_own", "D_beh", "H_beh"}
    assert ibs["H_beh"] < ibs["G_own"]  # 訊號越準，整合 Brier 越低
    assert rep["monotonicity"]["H_beh"]["violation_rate_any"] == 0.0
    assert rep["monotonicity"]["G_own"]["violation_rate_any"] == 0.0
    assert rep["monotonicity"]["D_beh"]["violation_rate_any"] > 0.1  # 故意違反的
    mono = rep["monotonicity"]["D_beh"]
    assert mono["mean_logloss_over_horizons_cummax_fixed"] <= mono["mean_logloss_over_horizons"] + 1e-12
    c = {k: v["value"] for k, v in rep["cindex"].items()}
    assert c["H_beh"] > c["G_own"] > 0.5
    pm = rep["time_to_next_trade"]
    assert len(pm["observed_pmf"]) == fh.KMAX + 1 and sum(pm["observed_pmf"]) == pytest.approx(1.0)
    assert pm["log_score"]["H_beh"]["value"] < pm["log_score"]["G_own"]["value"]
    assert rep["ibs_comparisons"]["G_own_cal__H_beh"]["value"] > 0


def test_ibs_weights_are_trapezoid():
    assert sum(fh.IBS_W.values()) == 25.0
    hs = np.array(fh.HORIZONS, float)
    trap = np.zeros(len(hs))
    for i in range(len(hs) - 1):
        d = hs[i + 1] - hs[i]
        trap[i] += d / 2
        trap[i + 1] += d / 2
    assert np.allclose(trap, [fh.IBS_W[h] for h in fh.HORIZONS])


# ---------------------------------------------------------------------------------------------
# 雙重保留
# ---------------------------------------------------------------------------------------------


def test_double_holdout_is_disjoint_from_phase1_holdout_and_reproducible():
    clusters = np.repeat(np.arange(2000), 3)
    hold = fh.phase1_holdout(clusters)
    dh = fh.double_holdout(clusters)
    assert len(hold) == 400 and len(dh) == 400 and not (hold & dh)
    assert dh == fh.double_holdout(clusters)
    assert dh != fh.double_holdout(clusters, seed=1)
    # 階段 1 的抽法（far_models.main）
    cl = np.sort(np.unique(clusters))
    ref = set(np.random.default_rng(fm.SEED).choice(cl, size=int(round(fm.HOLDOUT_FRAC * len(cl))), replace=False).tolist())
    assert hold == ref


def test_group_gain_sums_to_one():
    names = ["n_tx_4w", "gap_cv", "cal_month", "cal_n_hol_win", "k"]
    g = fh.group_gain(names, np.array([4.0, 3.0, 2.0, 1.0, 0.0]))
    assert sum(g.values()) == pytest.approx(1.0)
    assert g["behaviour"] == pytest.approx(0.4) and g["rhythm"] == pytest.approx(0.3) and g["calendar"] == pytest.approx(0.3)


def test_holdout_fingerprint_is_checked_only_on_the_full_panel(tmp_path) -> None:
    """保留群（階段 1 holdout、DH）在完整面板上要和鎖定檔一致；群數不同（合成、quick）就不核對。"""
    import json as _json

    ids = {3, 1, 2}
    lock = tmp_path / "lock.json"
    lock.write_text(_json.dumps({"holdouts": {"panel_clusters": 10, "dh_sha256": fh.holdout_fingerprint(ids)}}), encoding="utf-8")
    fh.check_holdout("dh", ids, 10, lock)
    fh.check_holdout("dh", {9}, 11, lock)  # 群數不同：不核對
    with pytest.raises(ValueError, match="dh"):
        fh.check_holdout("dh", {1, 2, 4}, 10, lock)
    assert fh.holdout_fingerprint({2, 1}) == fh.holdout_fingerprint({1, 2})


def test_holdout_from_a_cluster_array_of_real_size_but_not_the_panel_is_refused(tmp_path) -> None:
    """真實資料規模、群數卻和完整面板不同（例如用客戶表的群抽 DH）要停下；quick 與合成資料不核對。"""
    import json as _json

    lock = tmp_path / "lock.json"
    lock.write_text(_json.dumps({"holdouts": {"panel_clusters": 25035, "dh_sha256": "x"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="25051"):
        fh.check_holdout("dh", {1}, 25051, lock)
    fh.check_holdout("dh", {1}, 2503, lock)  # quick 面板的規模：不核對

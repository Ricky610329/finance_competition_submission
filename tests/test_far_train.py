"""scripts/experiments/far_train.py（階段 6 延伸：訓練做法研究）的測試。全部用合成資料，不連網；需要 lightgbm、scikit-learn 的測試先 importorskip。
涵蓋：自訂 softmax 目標（梯度對數值微分、群內機率和為 1、單一選項的群梯度為 0）、近期權重／52 週視窗／重訓棵數、F 與 C1 的特徵（防偷看、期初載入不算交易）、
C1／C2 的條件機率每列和為 1 且條件特徵只來自鏈上較前面的階段、階段閘（2021-12-31 之後的遮罩丟 AssertionError、--part test 沒有 --confirm-final 拒絕）、
採用規則函式的各分支（篩選、確認含 Bonferroni、配方、2022 門檻）、折的常數、context manager 離開後還原、訓練預設值與原函式逐位相等、Spec 與階段對應。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")
pytest.importorskip("sklearn")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import far_joint as fj  # noqa: E402
import far_joint_tune as ft  # noqa: E402
import far_models as fm  # noqa: E402
import far_next as fn  # noqa: E402
import far_panel as fp  # noqa: E402
import far_train as tr  # noqa: E402
from test_far_joint_tune import Stub  # noqa: E402

TS = pd.Timestamp


# ---------------------------------------------------------------------------------------------
# 自訂 softmax 交叉熵
# ---------------------------------------------------------------------------------------------


def _toy_groups(seed=0):
    rng = np.random.default_rng(seed)
    sizes = np.array([5, 1, 3, 8, 2])
    n = int(sizes.sum())
    y = np.zeros(n)
    start = np.r_[0, np.cumsum(sizes)[:-1]]
    for s, k in zip(start, sizes):
        y[s + rng.integers(0, k)] = 1
    return rng.normal(size=n), y, sizes


def _total_nll(scores, y, sizes):
    return float(np.nansum(tr.softmax_group_nll(scores, y, sizes)))


def test_softmax_probabilities_sum_to_one_per_group():
    s, y, sizes = _toy_groups()
    p, _, gid, starts = tr.softmax_group(s, sizes)
    assert np.allclose(np.add.reduceat(p, starts), 1.0) and (p > 0).all()


def test_softmax_gradient_matches_numerical_derivative():
    s, y, sizes = _toy_groups(1)
    g, h = tr.softmax_ce_grad_hess(s, y, sizes)
    num = np.zeros_like(s)
    for i in range(len(s)):
        e = np.zeros_like(s)
        e[i] = 1e-6
        num[i] = (_total_nll(s + e, y, sizes) - _total_nll(s - e, y, sizes)) / 2e-6
    assert np.allclose(g, num, atol=1e-6)
    p = tr.softmax_group(s, sizes)[0]
    assert np.allclose(h, np.maximum(p * (1 - p), tr.HESS_FLOOR))


def test_softmax_single_option_group_has_zero_gradient():
    s, y, sizes = _toy_groups()
    g, h = tr.softmax_ce_grad_hess(s, y, sizes)
    i = int(np.r_[0, np.cumsum(sizes)[:-1]][list(sizes).index(1)])
    assert g[i] == 0.0 and h[i] >= tr.HESS_FLOOR


def test_softmax_group_without_positive_contributes_nothing_and_weights_scale():
    s, y, sizes = _toy_groups()
    y2 = y.copy()
    y2[:5] = 0  # 第一群沒有正例
    g, _ = tr.softmax_ce_grad_hess(s, y2, sizes)
    assert (g[:5] == 0).all()
    w = np.full(len(s), 3.0)
    g1, h1 = tr.softmax_ce_grad_hess(s, y, sizes)
    g3, h3 = tr.softmax_ce_grad_hess(s, y, sizes, w)
    assert np.allclose(g3, 3 * g1) and np.allclose(h3, 3 * h1)


def test_softmax_objective_trains_and_roundtrips_through_model_file(tmp_path):
    rng = np.random.default_rng(0)
    sizes = np.full(300, 6)
    X = rng.normal(size=(int(sizes.sum()), 4)).astype(np.float32)
    y = np.zeros(len(X), np.int8)
    for gi, s in enumerate(np.r_[0, np.cumsum(sizes)[:-1]]):
        y[s + int(np.argmax(X[s:s + 6, 0] + 0.5 * rng.normal(size=6)))] = 1
    d = tr.Data(X[:900], y[:900], X[900:], y[900:], list("abcd"), None, sizes[:150], sizes[150:])
    r = tr.train_one("softmax_gbm", d, 42)
    b, it = r["orig"]
    assert it > 1
    s = b.predict(X, num_iteration=it)
    nll = np.nanmean(tr.softmax_group_nll(s[900:], y[900:], sizes[150:]))
    assert nll < np.log(6)  # 學到東西（比均勻好）
    f = tmp_path / "m.txt"
    b.save_model(str(f), num_iteration=it)
    import lightgbm as lgb
    assert np.array_equal(lgb.Booster(model_file=str(f)).predict(X), s)


# ---------------------------------------------------------------------------------------------
# 近期權重、視窗、重訓棵數、抽群
# ---------------------------------------------------------------------------------------------


def test_recency_weights_formula_and_monotone():
    w = tr.recency_weights(np.array([100, 99, 48, 0]), 100, 52.0)
    assert w[0] == 1.0 and np.allclose(w[2], np.exp(-1.0)) and (np.diff(w) < 0).all()
    assert np.allclose(tr.recency_weights(np.array([104]), 208, 104.0), np.exp(-1.0))
    assert tr.recency_weights(np.array([120]), 100, 52.0)[0] == 1.0  # 不會大於 1


def test_last_weeks_mask_keeps_exactly_52_origin_weeks():
    wk = np.arange(0, 200)
    m = tr.last_weeks_mask(wk, 150, 52)
    assert m.sum() == 52 and wk[m].min() == 99 and wk[m].max() == 150


def test_retrain_rounds_formula():
    assert tr.retrain_rounds(100, 1000, 250) == 125
    assert tr.retrain_rounds(37, 3, 1) == round(37 * 4 / 3)
    assert tr.retrain_rounds(1, 1000, 0) == 1 and tr.retrain_rounds(0, 10, 5) == 1


def test_subset_clusters_nested_and_by_cluster():
    cl = np.repeat(np.arange(400), 3)
    a, b = tr.subset_clusters(cl, 0.25), tr.subset_clusters(cl, 0.5)
    assert len(a) == 100 and len(b) == 200 and set(a) <= set(b)
    assert np.array_equal(a, tr.subset_clusters(cl, 0.25))


# ---------------------------------------------------------------------------------------------
# 訓練：預設值與原函式逐位相等、重訓、種子平均、還原
# ---------------------------------------------------------------------------------------------


def _toy_multi(n=4000, k=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6)).astype(np.float32)
    y = np.argmax(X[:, :k] + rng.normal(size=(n, k)), axis=1).astype(np.int64)
    return X, y


def test_train_one_default_equals_fit_gbm_multiclass_and_binary():
    X, y = _toy_multi()
    names = [f"f{i}" for i in range(6)]
    b0, it0 = fm.fit_gbm(X[:3000], y[:3000], X[3000:], y[3000:], names, objective="multiclass", num_class=3)
    r = tr.train_one("multi", tr.Data(X[:3000], y[:3000], X[3000:], y[3000:], names, num_class=3), fm.SEED)
    assert r["orig"][1] == it0 and np.array_equal(r["orig"][0].predict(X, num_iteration=it0), b0.predict(X, num_iteration=it0))
    yb = (y == 0).astype(np.int8)
    b1, i1 = fm.fit_gbm(X[:3000], yb[:3000], X[3000:], yb[3000:], names)
    r1 = tr.train_one("binary", tr.Data(X[:3000], yb[:3000], X[3000:], yb[3000:], names), fm.SEED)
    assert r1["orig"][1] == i1 and np.array_equal(r1["orig"][0].predict(X, raw_score=True, num_iteration=i1), b1.predict(X, raw_score=True, num_iteration=i1))


def test_train_one_default_equals_fit_ranker():
    rng = np.random.default_rng(1)
    sizes = np.full(400, 10)
    X = rng.normal(size=(4000, 5)).astype(np.float32)
    y = np.zeros(4000, np.int8)
    for s in np.r_[0, np.cumsum(sizes)[:-1]]:
        y[s + int(np.argmax(X[s:s + 10, 0] + rng.normal(size=10)))] = 1
    names = list("abcde")
    b0, it0 = fn.fit_ranker(X[:3000], y[:3000], sizes[:300], X[3000:], y[3000:], sizes[300:], names)
    r = tr.train_one("lambdarank", tr.Data(X[:3000], y[:3000], X[3000:], y[3000:], names, None, sizes[:300], sizes[300:]), fn.SEED)
    assert r["orig"][1] == it0 and np.array_equal(r["orig"][0].predict(X, num_iteration=it0), b0.predict(X, num_iteration=it0))
    x1 = tr.train_one("rank_xendcg", tr.Data(X[:3000], y[:3000], X[3000:], y[3000:], names, None, sizes[:300], sizes[300:]), fn.SEED)
    assert x1["orig"][1] >= 1  # rank_xendcg 走得通


def test_retrain_uses_formula_rounds_and_keeps_original():
    X, y = _toy_multi()
    names = [f"f{i}" for i in range(6)]
    d = tr.Data(X[:3000], y[:3000], X[3000:], y[3000:], names, num_class=3)
    r = tr.train_one("multi", d, fm.SEED, retrain=True)
    assert r["new"][1] == tr.retrain_rounds(r["orig"][1], 3000, 1000)
    assert r["new"][0] is not r["orig"][0] and r["new"][0].num_trees() == r["new"][1] * 3


def test_scorer_single_member_identical_and_ensemble_is_mean():
    X, y = _toy_multi()
    names = [f"f{i}" for i in range(6)]
    ms = [tr.train_one("multi", tr.Data(X[:3000], y[:3000], X[3000:], y[3000:], names, num_class=3), fm.SEED + k)["orig"] for k in range(3)]
    assert np.array_equal(tr.Scorer(ms[:1]).predict(X), ms[0][0].predict(X, num_iteration=ms[0][1]))
    ens = tr.Scorer(ms).predict(X)
    assert np.allclose(ens, np.mean([b.predict(X, num_iteration=it) for b, it in ms], axis=0)) and np.allclose(ens.sum(1), 1.0)
    assert tr.mean_rounds(ms) == int(round(np.mean([it for _b, it in ms])))


def test_seed_changes_the_gbm_but_same_seed_repeats():
    X, y = _toy_multi()
    names = [f"f{i}" for i in range(6)]
    d = tr.Data(X[:3000], y[:3000], X[3000:], y[3000:], names, num_class=3)
    a, b, c = (tr.train_one("multi", d, fm.SEED + k)["orig"] for k in (0, 0, 1))
    assert np.array_equal(a[0].predict(X, num_iteration=a[1]), b[0].predict(X, num_iteration=b[1]))
    assert not np.array_equal(a[0].predict(X, num_iteration=min(a[1], c[1])), c[0].predict(X, num_iteration=min(a[1], c[1])))


def test_patched_tab_fit_restores_original_and_params():
    orig, params = fm.fit_gbm, dict(fm.GBM_PARAMS)
    X, y = _toy_multi()
    names = [f"f{i}" for i in range(6)]
    cap: dict = {}
    with tr.patched_tab_fit(tr.Spec(seeds=(0, 1), retrain=True), cap, None, None):
        assert fm.fit_gbm is not orig
        sc, it = fm.fit_gbm(X[:3000], y[:3000], X[3000:], y[3000:], names, objective="multiclass", num_class=3)
        P = sc.predict(X, num_iteration=it).reshape(len(X), 3)
        assert np.allclose(P.sum(1), 1.0) and len(cap["rounds"]) == 2
    assert fm.fit_gbm is orig and fm.GBM_PARAMS == params
    with pytest.raises(RuntimeError):
        with tr.patched_tab_fit(tr.Spec(), {}, None, None):
            raise RuntimeError("boom")
    assert fm.fit_gbm is orig


def test_patched_tab_fit_weights_need_aligned_weeks():
    X, y = _toy_multi()
    names = [f"f{i}" for i in range(6)]
    with tr.patched_tab_fit(tr.Spec(tau=52.0), {}, np.arange(10), 10):
        with pytest.raises(AssertionError):
            fm.fit_gbm(X[:3000], y[:3000], X[3000:], y[3000:], names, objective="multiclass", num_class=3)


def test_threads_cap_is_five():
    assert tr.THREADS == 5 and fm.GBM_PARAMS["num_threads"] == 5 and fj.THREADS == 5 and fn.THREADS == 5


# ---------------------------------------------------------------------------------------------
# F、C1、C2 的特徵
# ---------------------------------------------------------------------------------------------

CFG = fp.Config()


def _tx_frame():
    d0 = CFG.open_date
    rows = []
    rng = np.random.default_rng(0)
    for c in range(6):
        rows.append((f"C{c}", "A0", "Buy", d0, 1000.0, 10.0))  # 期初載入
        for w in range(1, 40):
            if rng.random() < 0.3:
                rows.append((f"C{c}", f"A{rng.integers(0, 3)}", "Buy" if rng.random() < 0.6 else "Sell", CFG.start + pd.Timedelta(days=7 * w + int(rng.integers(0, 7))), float(rng.integers(100, 5000)), 5.0))
    return pd.DataFrame(rows, columns=["customerID", "ISIN", "transactionType", "date", "totalValue", "units"])


def _arrays(tx):
    customers = pd.DataFrame({"customerID": [f"C{c}" for c in range(6)], "cid": np.arange(6)})
    return tr.tx_arrays(tx, customers, ["A0", "A1", "A2"], np.array([0, 1, 2]), CFG)


def test_opening_load_is_not_a_trade():
    ta = _arrays(_tx_frame())
    assert len(ta["cid"]) == int((_tx_frame()["date"] != CFG.open_date).sum())
    B = tr.side_matrix(ta, 6, 45, True)
    assert (B[:, 0] == 0).all()  # 第 0 週（含 2018-01-02）沒有買進
    h = tr.Hist(B, tr.side_matrix(ta, 6, 45, False))
    f = h.features(np.arange(6), np.zeros(6, np.int64))
    assert np.isnan(f[:, [0, 1, 2, 5, 6]]).all() and (f[:, [3, 4]] == 0).all()


def test_f_features_do_not_peek_beyond_week_t():
    ta = _arrays(_tx_frame())
    B, S = tr.side_matrix(ta, 6, 45, True), tr.side_matrix(ta, 6, 45, False)
    h = tr.Hist(B, S)
    for t in (5, 12, 20, 30):
        cid = np.arange(6)
        f1 = h.features(cid, np.full(6, t))
        B2, S2 = B.copy(), S.copy()
        B2[:, t + 1:], S2[:, t + 1:] = 0.0, 0.0  # 把第 t 週之後的交易刪掉
        assert np.array_equal(f1, tr.Hist(B2, S2).features(cid, np.full(6, t)), equal_nan=True)
        B3, S3 = B.copy(), S.copy()
        B3[:, t + 1:], S3[:, t + 1:] = 7777.0, 8888.0  # 或換成別的
        assert np.array_equal(f1, tr.Hist(B3, S3).features(cid, np.full(6, t)), equal_nan=True)


def test_f_features_values_on_a_hand_example():
    B = np.zeros((1, 30))
    S = np.zeros((1, 30))
    B[0, 3], B[0, 10] = 500.0, 2000.0
    S[0, 10], S[0, 12] = 300.0, 900.0
    f = tr.Hist(B, S).features(np.array([0]), np.array([14]))[0]
    assert f[0] == 4 and f[1] == 2 and f[2] == 2.0  # 上次買進第 10 週、賣出第 12 週 → 最後一次是賣出
    assert f[3] == 2 and f[4] == 2  # 近 13 週 = 第 2 到 14 週：買進的週 3、10；賣出的週 10、12
    assert np.isclose(f[5], np.log(2000.0)) and np.isclose(f[6], np.log(900.0))


def test_f_last_type_marks_same_week_as_3():
    B = np.zeros((1, 10))
    S = np.zeros((1, 10))
    B[0, 4], S[0, 4] = 100.0, 100.0
    assert tr.Hist(B, S).features(np.array([0]), np.array([6]))[0, 2] == 3.0


def test_cat_median_expanding_and_no_peeking():
    cid = np.array([0, 0, 0, 0, 1])
    cat = np.array([1, 1, 1, 2, 1])
    wk = np.array([2, 5, 5, 3, 4])
    val = np.exp(np.array([1.0, 3.0, 5.0, 9.0, 7.0]))
    cm = tr.CatMedian(cid, cat, wk, val, 20)
    q = cm.query(np.array([0, 0, 0, 0, 1, 1]), np.array([1, 1, 1, 2, 1, 2]), np.array([1, 2, 5, 3, 4, 4]))
    assert np.isnan(q[0]) and np.isclose(q[1], 1.0) and np.isclose(q[2], 3.0) and np.isclose(q[3], 9.0) and np.isclose(q[4], 7.0) and np.isnan(q[5])
    cm2 = tr.CatMedian(cid[:2], cat[:2], wk[:2], val[:2], 20)  # 刪掉第 5 週的交易
    assert np.isclose(cm2.query(np.array([0]), np.array([1]), np.array([4]))[0], 1.0) and np.isclose(cm.query(np.array([0]), np.array([1]), np.array([4]))[0], 1.0)


def test_c1_history_features_unchanged_when_later_trades_removed_and_chain_only():
    cid, t = np.array([0, 0]), np.array([4, 6])
    a = np.array([1, 2])
    cat_of = np.array([0, 1, 2])
    cand = np.ones((3, 20), bool)
    cand[2, 6] = False
    ycl = np.array([2, 0])
    n_prior = np.array([3, 0])
    ta = {"cid": np.array([0, 0, 0]), "cat": np.array([1, 1, 2]), "week": np.array([2, 5, 8]), "value": np.array([100.0, 400.0, 900.0])}
    cmed = tr.CatMedian(ta["cid"], ta["cat"], ta["week"], ta["value"], 20)
    f = tr.c1_features(cid, t, a, ycl, cat_of, cand, n_prior, cmed)
    assert f.shape == (2, len(tr.C1_NAMES))
    # 條件特徵 = 前面階段的實際結果
    assert list(f[:, 0]) == [1.0, 0.0] and list(f[:, 1]) == [1.0, 2.0] and list(f[:, 2]) == [1.0, 0.0]
    # 歷史特徵：把第 t 週之後的交易刪掉不變
    keep = ta["week"] <= 4
    cmed2 = tr.CatMedian(ta["cid"][keep], ta["cat"][keep], ta["week"][keep], ta["value"][keep], 20)
    f2 = tr.c1_features(cid[:1], t[:1], a[:1], ycl[:1], cat_of, cand, n_prior[:1], cmed2)
    hist = [tr.C1_NAMES.index(c) for c in tr.C1_HISTORY]
    assert np.array_equal(f[:1, hist], f2[:, hist], equal_nan=True)
    # 不吃 S4 自己的結果：函式簽名裡沒有買進金額，也沒有 S5、S6 的任何東西
    import inspect
    assert not {"buy_amt", "sell_prim", "s6_bin", "sell_units"} & set(inspect.signature(tr.c1_features).parameters)


def test_c2_flag_reads_only_s2_class():
    f = tr.c2_flag(np.array([1, 2, 2, 1]))
    assert f.shape == (4, 1) and list(f[:, 0]) == [0, 1, 1, 0]
    import inspect
    assert list(inspect.signature(tr.c2_flag).parameters) == ["y_class"]


# ---------------------------------------------------------------------------------------------
# 條件機率每列和為 1（C1／C2／F 的額外特徵走過 fj.tab_stage）
# ---------------------------------------------------------------------------------------------


class TabStub:
    def __init__(self, n=6000, seed=0):
        rng = np.random.default_rng(seed)
        self.week = rng.integers(0, 120, n)
        self.cluster = rng.integers(0, 400, n)
        self.n = n


@pytest.mark.parametrize("extra", [0, 1, 5, 7])
def test_conditional_probabilities_sum_to_one_with_extra_features(extra):
    jd = TabStub()
    rng = np.random.default_rng(1)
    X = rng.normal(size=(jd.n, 8)).astype(np.float32)
    E = rng.normal(size=(jd.n, extra)).astype(np.float32)
    E[:50] = np.nan
    y = np.argmax(X[:, :3] + 0.3 * rng.normal(size=(jd.n, 3)) + (E[:, :1] if extra else 0), axis=1).astype(np.int64)
    names = [f"f{i}" for i in range(8)] + [f"x{i}" for i in range(extra)]
    train = jd.week < 80
    per = fj.Period("stub", train, (jd.week >= 80) & (jd.week < 100), jd.week >= 100, False)
    pop = np.ones(jd.n, bool)
    pr = np.flatnonzero(per.ev)
    cap: dict = {}
    with tr.patched_tab_fit(tr.Spec(seeds=(0, 1), tau=52.0), cap, jd.week[np.flatnonzero(pop & per.train)], 79):
        r = fj.tab_stage("S2", jd, per, lambda rr: np.hstack([X[rr], E[rr]]), names, y, pop, None, 3, pr)
    P = r["P"]["model"]
    tr.check_probs(P)
    assert P.shape == (len(pr), 3) and not r["info"]["dropped"]


def test_stage_fields_and_affected_stages_match_the_registered_table():
    for c in tr.LEVER_ORDER:
        assert set(tr.affected_stages(tr.spec_of([c]))) == set(tr.LEVER_STAGES[c]), c
    assert tr.affected_stages(tr.Spec()) == ()
    assert tr.stage_tag("S3", tr.Spec()) == "default"
    assert tr.stage_tag("S3", tr.spec_of(["O2"])) != tr.stage_tag("S3", tr.spec_of(["O1"]))
    assert tr.stage_tag("S2", tr.spec_of(["O2"])) == "default"  # O2 只影響 S3
    assert tr.stage_tag("S6", tr.spec_of(["C2"])) != "default" and tr.stage_tag("S4", tr.spec_of(["C2"])) == "default"


def test_spec_of_rejects_exclusive_and_unknown():
    with pytest.raises(ValueError):
        tr.spec_of(["O1", "O2"])
    with pytest.raises(ValueError):
        tr.spec_of(["W52", "W104"])
    with pytest.raises(KeyError):
        tr.spec_of(["X"])
    s = tr.spec_of(["E", "R", "W52", "C1", "C2", "F", "O3"])
    assert s.seeds == tr.SEED_OFFSETS and s.retrain and s.tau == 52.0 and s.c1 and s.c2 and s.feat_f and s.s5_obj == "softmax"


# ---------------------------------------------------------------------------------------------
# 階段閘
# ---------------------------------------------------------------------------------------------


def test_folds_constants():
    assert tr.SCREEN_FOLDS == ("2020Q1", "2020Q2", "2020Q3", "2020Q4") and tr.CONFIRM_FOLDS == ("2021Q1", "2021Q2", "2021Q3", "2021Q4")
    assert not set(tr.SCREEN_FOLDS) & set(tr.CONFIRM_FOLDS) and tr.SCREEN_FOLDS + tr.CONFIRM_FOLDS == ft.TUNE_FOLDS == tr.FOLDS
    assert tr.SEED_OFFSETS == (0, 1, 2, 3, 4) and tr.LC_FRACS == (0.25, 0.5)


def test_assert_phase_ab_refuses_masks_after_2021_dh_and_test_period():
    s = Stub()
    per = ft.period_fold_tune(s, "2021Q4")
    tr.assert_phase_ab(per, s)
    late = per.ev | (s.t_end > pd.Timestamp("2022-01-31")) & ~s.is_dh
    with pytest.raises(AssertionError):
        tr.assert_phase_ab(fj.Period("bad", per.train, per.cal, late, False, ft.STEP1_END), s)
    with pytest.raises(AssertionError):
        tr.assert_phase_ab(fj.Period("bad", per.train, per.cal, per.ev | s.is_dh, False, ft.STEP1_END), s)


def test_make_fold_refuses_2022_and_fold_ctx_per_for_guards_masks():
    s = Stub()
    s.out = None
    with pytest.raises(AssertionError):
        tr.make_fold(s, "2022Q1", {})
    per = ft.period_fold_tune(s, "2021Q2")

    class J2(Stub):
        pass
    j = J2()
    j.out = type("O", (), {"has_buy": np.ones(j.n, bool), "buy_amt": np.exp(np.random.default_rng(0).normal(size=j.n))})()
    j.y_trade = np.ones(j.n, np.int8)
    fc = tr.make_ctx(j, per, "2021Q2", {}, lambda p: tr.assert_phase_ab(p, j))
    p2 = fc.per_for(j, tr.Spec(last_weeks=52))
    assert p2.train.sum() < per.train.sum() and (j.week[p2.train] > fc.t_last - 52).all()
    p3 = fc.per_for(j, tr.Spec(train_frac=0.25))
    assert 0 < p3.train.sum() < 0.5 * per.train.sum() and set(np.unique(j.cluster[p3.train])) <= set(np.unique(j.cluster[per.train]))
    # S4 邊界與 y4 只由 BASE 的訓練遮罩決定，不隨 Spec 變
    assert np.array_equal(fc.y4, fj.amount_bin(j.out.buy_amt, fc.edges).astype(np.int64))
    bad = fj.Period("late", per.train, per.cal, j.t_end > pd.Timestamp("2022-03-01"), False, ft.STEP1_END)
    with pytest.raises(AssertionError):
        tr.make_ctx(j, bad, "late", {}, lambda p: tr.assert_phase_ab(p, j))


def test_part_test_without_confirm_final_is_refused():
    with pytest.raises(SystemExit):
        tr.main(["--part", "test", "--recipe", "O1"])
    with pytest.raises(SystemExit):
        tr.main(["--part", "test", "--recipe", "O1", "--confirm-final", "--quick"])
    with pytest.raises(SystemExit):
        tr.main(["--part", "screen"])  # 階段 B 要 --registered
    with pytest.raises(SystemExit):
        tr.main(["--part", "rehearse"])  # 完整面板的演練需要 --recipe


def test_main_refuses_folds_outside_2020_2021():
    with pytest.raises(AssertionError):
        tr.main(["--part", "base", "--folds", "2022Q1"])


# ---------------------------------------------------------------------------------------------
# 採用規則（事先登錄）
# ---------------------------------------------------------------------------------------------


def R(v, lo, hi):
    return {"value": v, "lo": lo, "hi": hi}


def seeds_rel(npos, n=5, v=0.01):
    return [R(v if i < npos else -v, 0.0, 0.02) for i in range(n)]


def test_seed_consistency_needs_four_of_five_positive():
    assert tr.seed_consistency(seeds_rel(5))["ok"] and tr.seed_consistency(seeds_rel(4))["ok"]
    d = tr.seed_consistency(seeds_rel(3))
    assert not d["ok"] and d["n_positive"] == 3 and d["of"] == 5 and d["min_required"] == 4
    assert tr.seed_consistency([R(0.0, -0.01, 0.01)] * 5)["n_positive"] == 0  # 點估計 0 不算正
    assert tr.seed_consistency([R(0.01, 0.0, 0.02)])["ok"] is False  # 只有 1 個種子（G）不夠 4 個


def test_screen_decision_all_branches():
    ok_folds = [R(0.01, 0.0, 0.02)] * 4
    sd = lambda pooled, folds, seeds, band=0.0048: tr.screen_decision(pooled, folds, seeds, band)  # noqa: E731
    assert sd(R(0.01, 0.002, 0.02), ok_folds, seeds_rel(5))["pass"]
    assert sd(R(0.01, 0.002, 0.02), ok_folds, seeds_rel(4))["pass"]
    assert not sd(R(0.01, -0.001, 0.02), ok_folds, seeds_rel(5))["pass"]  # 下界 ≤ 0
    d = sd(R(0.01, 0.002, 0.02), ok_folds, seeds_rel(3))
    assert not d["pass"] and not d["seeds_ok"] and d["seeds_positive"] == 3
    assert sd(R(0.002, 0.001, 0.003), ok_folds, seeds_rel(5), 0.0048)["pass"]  # 雜訊帶只當參考，不再是門檻
    one_bad = [R(-0.02, -0.03, -0.01)] + ok_folds[:3]
    two_bad = [R(-0.02, -0.03, -0.01)] * 2 + ok_folds[:2]
    assert sd(R(0.01, 0.002, 0.02), one_bad, seeds_rel(5))["pass"]
    d = sd(R(0.01, 0.002, 0.02), two_bad, seeds_rel(5))
    assert not d["pass"] and d["n_worse_folds"] == 2 and not d["worse_folds_ok"] and d["noise_band_reference"] == 0.0048
    assert tr.n_worse_folds([R(-0.01, -0.02, 0.001)]) == 0  # 區間含 0 不算較差


def test_family_pick_keeps_best_w_level_and_order():
    p = {"E": {"pass": True, "pooled_value": 0.01}, "W52": {"pass": True, "pooled_value": 0.004}, "W104": {"pass": True, "pooled_value": 0.006}, "F": {"pass": False, "pooled_value": 0.02}, "O2": {"pass": True, "pooled_value": 0.001}}
    assert tr.family_pick(p) == ["E", "W104", "O2"]
    p["W104"]["pass"] = False
    assert tr.family_pick(p) == ["E", "W52", "O2"]
    assert tr.family_pick({"E": {"pass": False, "pooled_value": 0.0}}) == []


def _est(point, sd, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    return fm.Est(point, point + sd * rng.normal(size=n))


def test_confirm_decision_bonferroni_widens_the_interval_and_branches():
    e = _est(0.01, 0.0045)
    folds = [R(0.01, 0.0, 0.02)] * 4
    d1, d6 = tr.confirm_decision(e, folds, seeds_rel(5), 1), tr.confirm_decision(e, folds, seeds_rel(5), 6)
    assert d6["level"] == pytest.approx(1 - 0.05 / 6) and d6["lo_bonferroni"] < d1["lo_bonferroni"]
    assert d1["lo_bonferroni"] == pytest.approx(tr.est_ci(e, 0.95)[0])
    assert d1["adopt"] and not d6["adopt"]  # m=6 的校正後下界 ≤ 0
    strong = _est(0.02, 0.001)
    assert tr.confirm_decision(strong, folds, seeds_rel(4), 1, 0.0019)["adopt"]
    d = tr.confirm_decision(strong, folds, seeds_rel(3), 1)
    assert not d["adopt"] and not d["seeds_ok"]  # 種子不一致
    assert tr.confirm_decision(_est(0.002, 0.0003), folds, seeds_rel(5), 1, 0.0019)["adopt"]  # 雜訊帶不再是門檻
    bad = [R(-0.02, -0.03, -0.01)] * 2 + folds[:2]
    assert not tr.confirm_decision(strong, bad, seeds_rel(5), 1)["adopt"]
    assert tr.confirm_decision(strong, bad[:1] + folds[:3], seeds_rel(5), 1)["adopt"]


def test_recipe_codes_and_2022_gate_and_verdict_words():
    c = {"E": {"adopt": True}, "R": {"adopt": False}, "F": {"adopt": True}, "G": {"adopt": True}}
    assert tr.recipe_codes(c) == ["E", "F"]  # G 不計入；照 LEVER_ORDER
    assert tr.gate_2022(R(0.012, 0.004, 0.02))["may_run_2022"]
    assert not tr.gate_2022(R(0.009, 0.004, 0.02))["may_run_2022"] and not tr.gate_2022(R(0.02, -0.001, 0.04))["may_run_2022"]
    assert tr.final_verdict(R(0.012, 0.004, 0.02)) == "成功" and tr.final_verdict(R(0.005, 0.001, 0.009)) == "未達門檻"
    assert tr.final_verdict(R(0.01, -0.002, 0.02)) == "無法判定" and tr.final_verdict(R(-0.01, -0.02, -0.001)) == "較差"


def test_noise_band_is_max_abs_of_alternative_seeds():
    assert tr.noise_band([0.001, -0.004, 0.002, 0.003]) == 0.004


def test_compare_equals_tune_paired_rel_and_reps_shared():
    rng = np.random.default_rng(0)
    cl = rng.integers(0, 200, 3000)
    a = rng.gamma(2, 2, 3000)
    b = a * (0.97 + 0.02 * rng.random(3000))
    c = tr.compare(cl, a, b, 300)
    ref = ft.paired_rel(cl, a, b, 300)
    assert c.d()["rel"] == ref["rel"] and c.d()["gain"] == ref["gain"]
    assert tr.compare(cl, a, b, 300, boot=fm.Boot(cl, 300)).d() == c.d()


def test_stage_shares_split_gate_and_sum_to_one():
    n = 500
    rng = np.random.default_rng(0)
    base = {"week": np.arange(n), f"gate3_model": np.where(rng.random(n) < 0.7, -0.3, np.nan)}
    for s in tr.STAGES:
        base[f"lp_{s}_model"] = np.where(rng.random(n) < 0.8, -rng.random(n), np.nan)
    base["lp_S3_model"] = np.where(np.isnan(base["gate3_model"]), np.nan, base["lp_S3_model"])
    base["lp_S3_model"] = np.where(np.isnan(base["lp_S3_model"]), -1.0, base["lp_S3_model"]) * ~np.isnan(base["gate3_model"]) + 0.0
    sh = tr.stage_shares(base)
    assert sum(sh["share"].values()) == pytest.approx(1.0, abs=1e-4)
    assert sh["S3_split"]["gate_nats"] + sh["S3_split"]["within_nats"] == pytest.approx(sh["nats_per_row"]["S3"], abs=1e-4)


def test_week_bucket_table_buckets_cover_all_rows():
    rng = np.random.default_rng(0)
    arrs = []
    for f in range(2):
        n = 1500
        a = {"week": rng.integers(100, 113, n), "cluster": rng.integers(0, 300, n)}
        for s in tr.STAGES:
            a[f"lp_{s}_model"] = -rng.random(n)
            a[f"lp_{s}_L1"] = -rng.random(n) - 0.1
        arrs.append(a)
    t = tr.week_bucket_table(arrs, 100)
    assert set(t) == {"1-4", "5-8", "9-13"} and sum(v["rows"] for v in t.values()) == 3000


def test_cache_roundtrip_and_alignment(tmp_path):
    p = tmp_path / "x" / "a.npz"
    tr.save_npz(p, {"lp": np.array([np.nan, -1.0])}, {"seconds": 1.5, "rounds": [3]})
    a, i = tr.load_npz(p)
    assert np.isnan(a["lp"][0]) and i["rounds"] == [3]
    fc = tr.FoldCtx("q", None, np.array([2, 5, 9]), np.array([2, 3, 5, 9]), 0, np.zeros(1), np.zeros(1), {}, lambda p: None)
    assert np.array_equal(fc.align(np.array([5, 9]), np.array([1.0, 2.0])), [np.nan, 1.0, 2.0], equal_nan=True)
    with pytest.raises(AssertionError):
        fc.align(np.array([4]), np.array([1.0]))


# ---------------------------------------------------------------------------------------------
# 被固定設定截斷的揭露、買進次數的查詢、結果檔的暫存位置
# ---------------------------------------------------------------------------------------------


def test_censor_flags_use_the_extended_edges():
    n = len(tr.TEMPS_EXT)
    assert tr.censor_flags("S3", {"temperature_idx": 0, "rounds": [10]}) == ["temperature_at_grid_edge"]
    assert tr.censor_flags("S5", {"temperature_idx": n - 1, "rounds": [10]}) == ["temperature_at_grid_edge"]
    assert tr.censor_flags("S3", {"temperature_idx": 4, "rounds": [10]}) == []  # 原 9 格的邊界（第 4 格）在延伸格點內部，不再算貼邊
    assert tr.censor_flags("S3", {"temperature_idx": 8, "rounds": [tr.ROUNDS_RANK]}) == ["rounds_at_cap"]
    assert tr.censor_flags("S5", {"temperature_idx": 8, "rounds": [tr.ROUNDS_RANK]}) == []  # 2,000 對 GBM（上限 3,000）不算撞上限
    assert tr.censor_flags("S2", {"rounds": [tr.ROUNDS_GBM], "rounds_new": [3]}) == ["rounds_at_cap"]
    assert tr.censor_flags("S3", {"temperature_idx": 3, "rounds": [30], "rounds_new": [40]}) == []


def test_extended_grid_contains_the_original_nine_and_keeps_the_ratio():
    assert len(tr.TEMPS_EXT) == 17 and len(tr.TEMPS_BASE) == 9
    assert tr.TEMPS_BASE == tuple(fj.TEMPS)
    assert np.allclose(tr.TEMPS_EXT[4:13], tr.TEMPS_BASE) and tr.TEMPS_EXT[4:13] == tr.TEMPS_BASE
    r = np.array(tr.TEMPS_EXT[1:]) / np.array(tr.TEMPS_EXT[:-1])
    assert np.allclose(r, 64.0 ** (1 / 8))
    assert tr.TEMPS_EXT[0] == pytest.approx(0.0625 / 64.0 ** 0.5) and tr.TEMPS_EXT[-1] == pytest.approx(4 * 64.0 ** 0.5)
    assert (tr.ROUNDS_RANK, tr.ROUNDS_GBM) == (2000, 3000) and tr.ROUNDS_RANK > fn.RANK_ROUNDS and tr.ROUNDS_GBM > fm.GBM_ROUNDS


def test_ext_grid_swaps_only_inside_and_restores_even_on_error():
    orig = fj.TEMPS
    with tr.ext_grid():
        assert fj.TEMPS is tr.TEMPS_EXT
        # fj 的函式在呼叫時讀全域變數：延伸格點下 pair_stats 的 logz 有 17 欄
        st = fj.pair_stats(np.array([0, 0, 1, 1]), 2, np.array([True, False, False, True]), np.array([0.1, 0.2, 0.3, 0.4]), {})
        assert st["logz"].shape == (2, 17)
    assert fj.TEMPS is orig and len(fj.TEMPS) == 9
    with pytest.raises(RuntimeError):
        with tr.ext_grid():
            raise RuntimeError("boom")
    assert fj.TEMPS is orig


def test_extended_grid_calibration_equals_the_original_when_the_optimum_is_inside():
    rng = np.random.default_rng(0)
    n_units, k = 300, 12
    u = np.repeat(np.arange(n_units), k)
    s = rng.normal(size=n_units * k)
    truth = np.zeros(n_units * k, bool)
    truth[np.arange(n_units) * k + rng.integers(0, k, n_units)] = True
    s = s + 1.5 * truth  # 真值分數較高
    st0 = fj.pair_stats(u, n_units, truth, s, {})
    j0 = fj.softmax_pick(st0["s_true"], st0["logz"], st0["in_set"])
    with tr.ext_grid():
        st1 = fj.pair_stats(u, n_units, truth, s, {})
        j1 = fj.softmax_pick(st1["s_true"], st1["logz"], st1["in_set"])
        lp1 = fj.softmax_lp(st1["s_true"], st1["logz"], j1)
    assert 0 < j0 < 8 and j1 == j0 + 4  # 最佳溫度在原格點內部：延伸格點選到同一個溫度（位置平移 4）
    assert np.array_equal(lp1, fj.softmax_lp(st0["s_true"], st0["logz"], j0))


def test_raised_round_caps_do_not_change_an_early_stopped_model():
    X, y = _toy_multi()
    names = [f"f{i}" for i in range(6)]
    b0, it0 = fm.fit_gbm(X[:3000], y[:3000], X[3000:], y[3000:], names, objective="multiclass", num_class=3)
    assert it0 + fm.GBM_PATIENCE < fm.GBM_ROUNDS  # 早停在舊上限之前就發生，所以新上限不會改變結果
    r = tr.train_one("multi", tr.Data(X[:3000], y[:3000], X[3000:], y[3000:], names, num_class=3), fm.SEED)
    assert r["orig"][1] == it0 and np.array_equal(r["orig"][0].predict(X, num_iteration=it0), b0.predict(X, num_iteration=it0))


def test_c1_prior_buy_count_from_pair_index_never_counts_the_target_week():
    # PairIndex.query(cid, asset, t) 數到第 t 週（含）；目標週是 t + 1，所以不能算進去
    cid = np.array([0, 0, 0, 1])
    asset = np.array([5, 5, 5, 5])
    week = np.array([3, 7, 8, 7])
    pi = fn.PairIndex(cid, asset, week, 10, 30)
    n, last = pi.query(np.array([0, 0, 0, 1]), np.array([5, 5, 5, 5]), np.array([2, 6, 7, 6]))
    assert list(n) == [0, 1, 2, 0] and list(last)[1:3] == [3, 7]  # 第 7 週當原點：數到第 7 週的買進，第 8 週（目標週）不算
    f = tr.c1_features(np.array([0]), np.array([7]), np.array([5]), np.array([2]), np.array([0, 1, 2, 0, 1, 1]), np.ones((10, 30), bool), n[2:3],
                       tr.CatMedian(np.array([0]), np.array([1]), np.array([8]), np.array([500.0]), 30))
    assert f[0, tr.C1_NAMES.index("c1_nbuy_asset")] == 2 and np.isnan(f[0, tr.C1_NAMES.index("c1_cat_median_amt")])  # 第 8 週的買進金額不能進第 7 週的特徵


def test_write_key_uses_outputs_tmp_and_keeps_other_keys(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "OUT_DIR", tmp_path / "out")
    dest = tmp_path / "docs" / "r.json"
    tr.write_key(dest, "a", {"x": 1})
    tr.write_key(dest, "b", {"y": 2})
    assert tr.read_json(dest) == {"a": {"x": 1}, "b": {"y": 2}}
    assert not list((tmp_path / "docs").glob("*.tmp")) and not list((tmp_path / "docs").glob("*.part"))


# ---------------------------------------------------------------------------------------------
# M1：多種子配對比較
# ---------------------------------------------------------------------------------------------


def _lps(rng, n, shift=0.0, nan_s6=0.3):
    d = {s: -rng.gamma(2.0, 0.5, n) + shift for s in tr.STAGES}
    d["S6"] = np.where(rng.random(n) < nan_s6, np.nan, d["S6"])
    return d


def _stock(n, rng):
    st = {"cluster": rng.integers(0, 60, n), "week": rng.integers(0, 13, n)}
    for s in tr.STAGES:
        st[f"lp_{s}_model"] = -rng.gamma(2.0, 0.5, n)
        st[f"lp_{s}_L1"] = st[f"lp_{s}_model"] - 0.2
    st["lp_S6_model"][::3] = np.nan
    st["lp_S6_L1"][::3] = np.nan
    return st


def test_make_pair_averages_nll_over_seeds_before_comparing():
    rng = np.random.default_rng(0)
    n = 400
    stock = _stock(n, rng)
    base = [_lps(np.random.default_rng(10 + k), n) for k in range(5)]
    for b in base:
        b["S6"] = np.where(np.isnan(stock["lp_S6_model"]), np.nan, np.nan_to_num(b["S6"], nan=-1.0))
    arm = [{s: v + 0.05 for s, v in b.items()} for b in base]  # 每個種子都好 0.05 nats（每個適用階段）
    pr = tr.make_pair(stock, base, arm)
    nb = np.stack([tr.joint_nll(b) for b in base])
    assert np.allclose(pr["base"], nb.mean(0)) and pr["base_k"].shape == (5, n) and pr["arm_k"].shape == (5, n)
    assert np.allclose(pr["base"] - pr["arm"], 0.05 * np.where(np.isnan(stock["lp_S6_model"]), 4, 5))
    assert np.allclose(pr["ref_base0"], tr.joint_nll({s: stock[f"lp_{s}_model"] for s in tr.STAGES}))
    cp = tr.compare_pair(pr, 100)
    assert len(cp["per_seed"]) == 5 and all(x["value"] > 0 for x in cp["per_seed"]) and cp["joint"]["rel"]["value"] > 0
    assert "vs_BASE_original_seed" in cp and tr.seed_consistency(cp["per_seed"])["ok"]
    # 沒受影響的階段兩邊同一份：差為 0（不出現在逐階段的結果裡）
    arm2 = [{**b, "S3": b["S3"] + 0.1} for b in base]
    cp2 = tr.compare_pair(tr.make_pair(stock, base, arm2), 100)
    assert set(cp2["stages"]) == {"S3"}


def test_ensemble_arm_is_compared_with_each_single_seed_and_the_baseline_mean():
    rng = np.random.default_rng(1)
    n = 500
    stock = _stock(n, rng)
    base = [{s: stock[f"lp_{s}_model"] - 0.02 * k for s in tr.STAGES} for k in range(5)]  # 種子 k 越大越差
    ens = [{s: stock[f"lp_{s}_model"] for s in tr.STAGES}]  # 集成 = 最好的那個水準
    pr = tr.make_pair(stock, base, ens)
    assert pr["arm_k"].shape == (1, n) and pr["base_k"].shape == (5, n)
    cp = tr.compare_pair(pr, 100)
    assert len(cp["per_seed"]) == 5  # 逐種子 = 集成 vs 單一種子 k
    vals = [x["value"] for x in cp["per_seed"]]
    assert vals[0] == pytest.approx(0.0) and all(v > 0 for v in vals[1:]) and vals == sorted(vals)
    assert cp["joint"]["rel"]["value"] > 0  # 主要估計 = 集成 vs 5 個基準的平均


def test_pool_pairs_concatenates_2d_seed_arrays_along_rows():
    rng = np.random.default_rng(2)
    a = tr.make_pair(_stock(100, rng), [_lps(rng, 100)] * 5, [_lps(rng, 100)] * 5)
    b = tr.make_pair(_stock(70, rng), [_lps(rng, 70)] * 5, [_lps(rng, 70)] * 5)
    pp = tr.pool_pairs([a, b])
    assert pp["base_k"].shape == (5, 170) and pp["base"].shape == (170,) and pp["cluster"].shape == (170,)


def test_lever_stage_set_ignores_the_seed_and_baseline_has_none():
    assert tr.lever_stage_set(tr.Spec(seeds=(3,))) == ()
    assert tr.lever_stage_set(tr.spec_of(["O2"])) == ("S3",)
    assert tr.lever_stage_set(dataclasses_replace(tr.spec_of(["C2"]), seeds=(4,))) == ("S5", "S6")
    assert tr.lever_stage_set(tr.spec_of(["E"])) == () and set(tr.affected_stages(tr.spec_of(["E"]))) == set(tr.STAGES)  # E 是集成（multi_arm 另外處理），種子欄位本身不算「槓桿影響的階段」


def dataclasses_replace(spec, **kw):
    import dataclasses
    return dataclasses.replace(spec, **kw)


def test_recipe_with_E_runs_ensemble_of_the_other_levers():
    spec = tr.spec_of(["E", "F", "O2"])
    assert spec.seeds == tr.SEED_OFFSETS and spec.feat_f and spec.s3_obj == "softmax"
    rest = tr.spec_of([c for c in ["E", "F", "O2"] if c != "E"])
    assert rest.seeds == (0,) and tr.lever_stage_set(rest) == ("S2", "S3", "S4", "S6")


def test_two_stage_adoption_flow_on_fake_arms():
    """篩選 → 家族只留一個 → 確認（Bonferroni 的 m 是進確認的個數）→ 配方 → 2022 門檻。"""
    screen = {
        "E": tr.screen_decision(R(0.012, 0.006, 0.018), [R(0.01, 0.0, 0.02)] * 4, seeds_rel(5), 0.0048),
        "W52": tr.screen_decision(R(0.004, 0.001, 0.007), [R(0.004, 0.0, 0.008)] * 4, seeds_rel(4), 0.0048),
        "W104": tr.screen_decision(R(0.006, 0.002, 0.01), [R(0.006, 0.0, 0.01)] * 4, seeds_rel(5), 0.0048),
        "F": tr.screen_decision(R(0.02, 0.01, 0.03), [R(0.02, 0.0, 0.04)] * 4, seeds_rel(2), 0.0048),  # 種子不一致
        "O2": tr.screen_decision(R(0.003, -0.001, 0.007), [R(0.003, 0.0, 0.006)] * 4, seeds_rel(5), 0.0048),  # 下界 ≤ 0
    }
    for c, d in screen.items():
        d["pooled_value"] = {"E": 0.012, "W52": 0.004, "W104": 0.006, "F": 0.02, "O2": 0.003}[c]
    carry = tr.family_pick(screen)
    assert carry == ["E", "W104"]
    conf = {c: {"adopt": tr.confirm_decision(_est(v, 0.002, seed=i), [R(0.01, 0.0, 0.02)] * 4, seeds_rel(5), len(carry))["adopt"]} for i, (c, v) in enumerate([("E", 0.012), ("W104", 0.0005)])}
    assert conf == {"E": {"adopt": True}, "W104": {"adopt": False}}
    assert tr.recipe_codes(conf) == ["E"]
    assert tr.gate_2022(R(0.0121, 0.004, 0.02))["may_run_2022"]


def test_assert_fit_masks_blocks_test_dh_and_late_rows():
    """2022 年路徑的擬合遮罩防護：訓練、校準不得含測試期、DH、2021-12-31 之後的列；評估遮罩不檢查。"""
    import types

    n = 6
    jd = types.SimpleNamespace(split1=np.array([0, 0, 1, 1, 2, 2]), is_dh=np.array([False, True, False, False, False, True]),
                               t_end=pd.to_datetime(["2020-01-05", "2020-01-05", "2021-10-03", "2022-01-02", "2022-03-06", "2022-03-06"]))

    def per(a, c, ev):
        mk = lambda ix: np.isin(np.arange(n), ix)  # noqa: E731
        return fj.Period("t", mk(a), mk(c), mk(ev), False)
    tr.assert_fit_masks(per([0], [2], [4, 5]), jd)  # 評估遮罩含測試期與 DH：允許
    for a, c in (([0, 4], [2]), ([0, 1], [2]), ([0], [2, 3]), ([0], [5])):
        with pytest.raises(AssertionError):
            tr.assert_fit_masks(per(a, c, [4]), jd)


def _fake_figure_json():
    """給 levers_svg 的假結果：11 個槓桿（其中 O1 超出刻度）、7 個進確認、5 個採用。"""
    est = lambda v: {"value": v, "lo": v - 0.002, "hi": v + 0.002}  # noqa: E731
    pooled = lambda v: {"joint": {"rel": est(v)}}  # noqa: E731
    vals = {"E": 0.0044, "R": 0.0052, "W52": -0.0051, "W104": 0.0014, "T52": -0.0119, "O1": -0.0683, "O2": 0.0067, "O3": 0.0005, "C1": 0.0034, "C2": 0.0002, "F": 0.0088}
    carry = ["E", "R", "O2", "O3", "C1", "C2", "F"]
    dev = {"screen": {"arms": {c: {"pooled": pooled(v)} for c, v in vals.items()}, "carry_to_confirm": carry},
           "confirm": {"arms": {c: {"pooled": pooled(0.003)} for c in carry}, "adopted": ["E", "R", "O3", "C1", "F"]},
           "recipe": {"arm": {"pooled": pooled(0.0248)}}}
    final = {"main": {"recipe_vs_baseline_seedmean": {"rel": est(0.0324)}}}
    return dev, final


def test_levers_svg_is_valid_and_has_all_lever_names():
    """圖的測試：假 JSON → 合法的 SVG（可被 XML 解析）、含 11 個槓桿的白話名稱與兩列配方；超出刻度的槓桿畫箭頭、不把刻度壓扁。"""
    import xml.etree.ElementTree as ET

    dev, final = _fake_figure_json()
    svg = tr.levers_svg(dev, final)
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    for name in tr.LEVER_PLAIN.values():
        assert name in svg
    assert "配方（2021 確認折）" in svg and "配方（2022 年，只跑一次）" in svg
    assert "超出刻度" in svg and "-6.83%" in svg  # O1 用箭頭加數字標示
    assert svg.count("<circle") >= 11 + 7  # 11 個篩選標記 + 7 個確認標記（圖例另計）
    # 所有座標都在畫布內
    W, H = float(root.get("width")), float(root.get("height"))
    for el in root.iter():
        for k in ("x", "x1", "x2", "cx"):
            if el.get(k):
                assert -1 <= float(el.get(k)) <= W + 1
        for k in ("y", "y1", "y2", "cy"):
            if el.get(k):
                assert -1 <= float(el.get(k)) <= H + 1

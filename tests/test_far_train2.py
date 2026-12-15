"""scripts/experiments/far_train2.py（聯合模型訓練做法研究第二輪）的測試。全部用合成資料，不連網；需要 lightgbm、scikit-learn 的測試先 importorskip。
涵蓋：N1（完整候選集的訓練集與 p1_train_set 一致、早停的 feval 與獨立計算的 NLL 一致）、N2（候選內機率和為 1、沒有候選的類型機率 0、類型只依第 t 週以前的資訊、
每個類型各自的溫度、退化成單一類型時等於不分類型的 softmax）、N3（防偷看、涵蓋率、固定種子可重現、DH 的買進不在矩陣裡）、N4（假 scorer 走通、檔案不存在時跳過）、
M1／M2（機率合法、一次 partial_fit 是一個 epoch、早停與還原最佳權重）、K（2019 年的聖週、復活節星期一、12/25 落在正確的目標週）、
防護斷言（DH、2021-12-31 之後、2022、擬合遮罩）各路徑、錨點比較、規則函式、標籤與第一輪相容。
"""

from __future__ import annotations

import sys
import types
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import far_train2 as t2  # noqa: E402  （先 import：它先設好 BLAS 執行緒上限）

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

pytest.importorskip("lightgbm")
pytest.importorskip("sklearn")
import far_joint as fj  # noqa: E402
import far_joint_tune as ft  # noqa: E402
import far_models as fm  # noqa: E402
import far_next as fn  # noqa: E402
import far_panel as fp  # noqa: E402
import far_train as tr  # noqa: E402
from test_far_joint import build_world, tx_frame  # noqa: E402
from test_far_joint_tune import Stub  # noqa: E402

TS = pd.Timestamp
START = TS("2018-01-01")


# ---------------------------------------------------------------------------------------------
# Spec、標籤、槓桿對應
# ---------------------------------------------------------------------------------------------


def test_base2_tags_equal_first_round_tags_so_members_and_caches_are_reused():
    b = t2.base2()
    assert t2.stage_tag2("S3", b) == tr.stage_tag("S3", t2.as_spec(b)) == "retrain-True"
    assert t2.stage_tag2("S4", b) == "retrain-True_F-True_C1-True"
    assert t2.stage_tag2("S5", b) == "retrain-True_obj-softmax"
    assert t2.stage_tag2("S2", t2.base2((3,))) == "seeds-3_retrain-True_F-True"
    # 第一輪的配方（含 E）也和第一輪的標籤一致
    r1 = t2.spec2_of(list(t2.RECIPE1_CODES), on_base2=False)
    assert t2.stage_tag2("S3", r1) == "seeds-0+1+2+3+4_retrain-True"
    assert t2.stage_tag2("S4", r1) == "seeds-0+1+2+3+4_retrain-True_F-True_C1-True"
    assert t2.stage_tag2("S3", t2.Spec2()) == "default"


def test_each_lever_affects_exactly_the_registered_stages():
    for c in t2.LEVER_ORDER2:
        assert set(t2.affected2(t2.spec2_of([c]), t2.base2())) == set(t2.LEVER_STAGES2[c]), c
    assert t2.affected2(t2.base2(), t2.base2()) == ()
    assert t2.affected2(t2.spec2_of(["E"]), t2.base2()) == ()  # affected2 不看種子；E（集成）另走 multi_arm2 的集成路徑，影響全部階段
    assert set(t2.LEVER_STAGES2["E"]) == set(t2.STAGES)


def test_members_are_shared_when_only_n2_is_on_and_not_when_the_ranker_changes():
    b = t2.base2()
    assert t2.stage_tag2("S3", t2.spec2_of(["N2"]), member=True) == t2.stage_tag2("S3", b, member=True) == "retrain-True"
    assert t2.stage_tag2("S3", t2.spec2_of(["N2"])) != t2.stage_tag2("S3", b)
    for c in ("N1", "N3", "N4f"):
        assert t2.stage_tag2("S3", t2.spec2_of([c]), member=True) != "retrain-True"
    assert t2.stage_tag2("S2", t2.spec2_of(["M1"])) != t2.stage_tag2("S2", t2.spec2_of(["M2"])) != t2.stage_tag2("S2", t2.spec2_of(["K"]))
    assert t2.stage_tag2("S5", t2.spec2_of(["M1", "K", "N1"])) == t2.stage_tag2("S5", b)  # S5 不受第二輪任何槓桿影響


def test_spec2_of_rejects_exclusive_unknown_and_stacks_compatible():
    for a, b in (("N4s", "N1"), ("N4s", "N2"), ("N4s", "N3"), ("N4s", "N4f"), ("M1", "M2")):
        with pytest.raises(ValueError):
            t2.spec2_of([a, b])
    with pytest.raises(KeyError):
        t2.spec2_of(["X"])
    s = t2.spec2_of(["E", "N1", "N2", "N3", "N4f", "M1", "K"])
    assert s.seeds == tr.SEED_OFFSETS and s.n1 and s.n2 and s.n3 and s.n4f and s.m1 and s.kcal and not s.n4s and not s.m2
    assert s.retrain and s.c1 and s.feat_f and s.s5_obj == "softmax"  # BASE2 在底下


def test_fake_scorer_tag_never_collides_with_real_scorer_cache():
    real = t2.stage_tag2("S3", t2.spec2_of(["N4f"]))
    with t2.injected_scorer(t2.fake_scorer_loader, "fakeseq"):
        fake = t2.stage_tag2("S3", t2.spec2_of(["N4f"]))
        fake_s = t2.stage_tag2("S3", t2.spec2_of(["N4s"]))
        assert t2.stage_tag2("S3", t2.base2()) == "retrain-True"  # 沒用 scorer 的臂不受影響
    assert fake != real and "fakeseq" in fake and "fakeseq" in fake_s
    assert t2.SCORER_TAG == "" and t2.stage_tag2("S3", t2.spec2_of(["N4f"])) == real  # 離開後還原


# ---------------------------------------------------------------------------------------------
# N1：完整候選集的訓練集與早停
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def world():
    return build_world()


@pytest.fixture(scope="module")
def p1w(world):
    return fj.RowP1(world.ctx, world)


def test_n1_full_candidate_training_set_equals_p1_train_set_when_sampling_covers_all_candidates(world, p1w):
    jd, p1 = world, p1w
    rows = np.flatnonzero(jd.out.has_buy & (jd.split1 >= 0))
    assert len(rows) > 3
    X, y, g, ug = t2.train_set2(p1, rows, fj.N_BACK, fj.SEED, t2.FULL_NEG)
    X0, y0, g0 = fn.p1_train_set(p1, rows, fj.N_BACK, "A", fj.SEED, neg=t2.FULL_NEG)
    assert np.array_equal(X, X0, equal_nan=True) and np.array_equal(y, y0) and np.array_equal(g, g0)
    cm = p1.tabs.candidate_matrix(fj.N_BACK, p1.ctx.price)
    assert np.array_equal(g, cm.sum(0)[jd.week[ug]])  # 每個單位用全部候選
    assert (np.add.reduceat(y, np.r_[0, np.cumsum(g)[:-1]]) == 1).all()


def test_train_set2_without_extras_equals_first_round_sampler(world, p1w):
    jd, p1 = world, p1w
    rows = np.flatnonzero(jd.out.has_buy & (jd.split1 >= 0))
    a = t2.train_set2(p1, rows, fj.N_BACK, fj.SEED, 3)
    b = tr.p1_train_set_x(p1, rows, fj.N_BACK, fj.SEED, 3)
    for x, y in zip(a, b):
        assert np.array_equal(x, y, equal_nan=True)
    assert a[0].shape[1] == len(fn.P1_FEATURES)


class _Ex(t2.Extras):
    names = ["e1", "e2"]

    def feats(self, sub, u, a, role):
        return np.column_stack([a.astype(np.float32), np.full(len(a), {"train": 1.0, "cal": 2.0, "ev": 3.0, "ev_union": 4.0}[role], np.float32)])


def test_train_set2_appends_extra_features_aligned_with_pairs(world, p1w):
    jd, p1 = world, p1w
    rows = np.flatnonzero(jd.out.has_buy & (jd.split1 >= 0))
    X, y, g, ug = t2.train_set2(p1, rows, fj.N_BACK, fj.SEED, t2.FULL_NEG, _Ex(), "cal")
    X0 = t2.train_set2(p1, rows, fj.N_BACK, fj.SEED, t2.FULL_NEG)[0]
    assert X.shape[1] == X0.shape[1] + 2 and np.array_equal(X[:, :-2], X0, equal_nan=True) and (X[:, -1] == 2.0).all()
    # 額外特徵 1 = 資產編號：正例那一列的資產就是主要買進的那一檔
    pos = np.flatnonzero(y == 1)
    unit_of = np.repeat(ug, g)
    assert (X[pos, -2] == jd.out.buy_prim[unit_of[pos]]).all()


def _brute_nll_min_t(scores, y, sizes, temps):
    best, start = np.inf, 0
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    for T in temps:
        tot, n = 0.0, 0
        for s0, k in zip(starts, sizes):
            s, yy = scores[s0:s0 + k] / T, y[s0:s0 + k]
            if yy.sum() == 0:
                continue
            lz = np.log(np.exp(s - s.max()).sum()) + s.max()
            tot += -(yy / yy.sum() * (s - lz)).sum()
            n += 1
        best = min(best, tot / n)
    return best


def test_n1_feval_matches_independent_nll_minimised_over_temperatures():
    rng = np.random.default_rng(0)
    sizes = rng.integers(2, 30, 60)
    n = int(sizes.sum())
    y = np.zeros(n)
    for s0, k in zip(np.r_[0, np.cumsum(sizes)[:-1]], sizes):
        if rng.random() < 0.9:  # 有些群沒有正例：不計入
            y[s0 + rng.integers(0, k)] = 1
    sc = rng.normal(size=n) * 3
    name, val, higher = t2.make_feval_min_t(y, sizes)(sc, None)
    assert name == "softmax_nll_minT" and higher is False
    assert val == pytest.approx(_brute_nll_min_t(sc, y, sizes, tr.TEMPS_EXT), abs=1e-9)
    # 格點取最小：只給一個溫度時就是那個溫度的 NLL
    assert t2.make_feval_min_t(y, sizes, (2.0,))(sc, None)[1] == pytest.approx(_brute_nll_min_t(sc, y, sizes, (2.0,)), abs=1e-9)


def test_n1_trains_lambdarank_on_full_groups_and_early_stops_on_the_softmax_nll():
    rng = np.random.default_rng(1)
    sizes = np.full(400, 12)
    X = rng.normal(size=(int(sizes.sum()), 4)).astype(np.float32)
    y = np.zeros(len(X), np.int8)
    for s0 in np.r_[0, np.cumsum(sizes)[:-1]]:
        y[s0 + int(np.argmax(X[s0:s0 + 12, 0] + 0.7 * rng.normal(size=12)))] = 1
    d = tr.Data(X[:3000], y[:3000], X[3000:], y[3000:], list("abcd"), None, sizes[:250], sizes[250:])
    r = t2.train_rank_full(d, 42, True)
    b, it = r["orig"]
    assert it >= 1 and r["new"][1] == tr.retrain_rounds(it, 3000, len(X) - 3000)
    val = t2.make_feval_min_t(d.yva, d.gva)(b.predict(d.Xva, num_iteration=it), None)[1]
    assert val < np.log(12)  # 比均勻好
    assert it == b.best_iteration


# ---------------------------------------------------------------------------------------------
# N2：類型閘 + 類型內選擇
# ---------------------------------------------------------------------------------------------


def _make_units(rng, n_units=40):
    """合成的選項集：每個單位 4–25 個候選，隨機類型與分數，正例在候選內（少數單位正例不在候選內）。"""
    us, ss, tt, truth = [], [], [], []
    for u in range(n_units):
        k = int(rng.integers(4, 25))
        t = rng.integers(0, 3, k)
        if rng.random() < 0.3:
            t[:] = rng.choice(3)  # 有些單位只有一種類型
        s = rng.normal(size=k) * 2
        tr_ = np.zeros(k, bool)
        if rng.random() < 0.85:
            tr_[rng.integers(0, k)] = True
        us.append(np.full(k, u))
        ss.append(s)
        tt.append(t)
        truth.append(tr_)
    return np.concatenate(us), np.concatenate(ss), np.concatenate(tt), np.concatenate(truth)


def _stats(u, s, t, truth, n_units):
    st = fj.pair_stats(u, n_units, truth, s, {})
    st.update(t2.typed_stats(u, n_units, truth, s, t, tuple(fj.TEMPS)))
    return st


def test_n2_probabilities_sum_to_one_and_zero_for_types_without_candidates():
    rng = np.random.default_rng(0)
    for _ in range(30):
        k = int(rng.integers(3, 20))
        pt = rng.integers(0, 3, k)
        pt[:2] = [0, 0]  # 保證至少有 type 0
        sc = rng.normal(size=k)
        n_c = np.bincount(pt, minlength=3)
        Pg = fj.floor_mix(rng.dirichlet(np.ones(3))[None, :])
        p_type = t2.type_probs(Pg, n_c[None, :])[0]
        probs = t2.typed_asset_probs(sc, pt, p_type, np.array([0.5, 1.0, 2.0]))
        assert probs.sum() == pytest.approx(1.0) and (probs > 0).all()
        for c in range(3):
            if n_c[c] == 0:
                assert p_type[c] == 0.0 and probs[pt == c].sum() == 0.0
            else:
                assert probs[pt == c].sum() == pytest.approx(p_type[c])  # 類型的質量 = 閘的機率


def test_n2_type_probs_renormalise_over_available_types_only():
    Pg = np.array([[0.5, 0.3, 0.2], [0.5, 0.3, 0.2], [0.1, 0.1, 0.8]])
    n_c = np.array([[2, 0, 5], [0, 0, 0], [1, 1, 0]])
    P = t2.type_probs(Pg, n_c)
    assert np.allclose(P[0], [0.5 / 0.7, 0, 0.2 / 0.7]) and np.allclose(P[1], 1 / 3) and np.allclose(P[2], [0.5, 0.5, 0.0])
    assert np.allclose(P.sum(1), 1.0)


def test_n2_closed_form_log_probability_equals_the_definition_and_each_type_has_its_own_temperature():
    rng = np.random.default_rng(3)
    with tr.ext_grid():
        u, s, t, truth = _make_units(rng, 60)
        n = 60
        st = _stats(u, s, t, truth, n)
        temps = np.asarray(fj.TEMPS)
        cal = np.arange(40)
        jT = t2.pick_type_temps(st, cal, temps)
        ev = np.arange(40, 60)
        Pg = fj.floor_mix(rng.dirichlet(np.ones(3), size=n))
        p_type = t2.type_probs(Pg, st["n_c"])
        lp = t2.typed_within(st, ev, jT, temps, p_type[ev])
        for i, unit in enumerate(ev):
            if not st["in_set"][unit]:
                assert lp[i] == 0.0
                continue
            m = u == unit
            probs = t2.typed_asset_probs(s[m], t[m], p_type[unit], temps[jT])
            assert lp[i] == pytest.approx(np.log(probs[truth[m]][0]), abs=1e-9)
        # 溫度各自挑：造一個「類型 0 的分數很有資訊、類型 1 的分數是純雜訊」的世界，兩個類型選到不同的格點（有資訊的選較小的溫度、雜訊的選最大的溫度）
        u2, s2, t2_, tr2 = [], [], [], []
        for unit in range(300):
            k = 12
            ty = np.repeat([0, 1], k // 2)
            sc = rng.normal(size=k)
            in0 = rng.random() < 0.5
            pick = rng.integers(0, k // 2) + (0 if in0 else k // 2)
            if in0:
                sc[pick] += 6.0  # 類型 0：正例的分數遠高於同類型的其他檔
            tt_ = np.zeros(k, bool)
            tt_[pick] = True
            u2.append(np.full(k, unit)); s2.append(sc); t2_.append(ty); tr2.append(tt_)
        st2 = _stats(np.concatenate(u2), np.concatenate(s2), np.concatenate(t2_), np.concatenate(tr2), 300)
        j2 = t2.pick_type_temps(st2, np.arange(300), temps)
        assert j2[0] != j2[1] and temps[j2[0]] < temps[j2[1]] and j2[1] == len(temps) - 1 and j2[2] == len(temps) // 2  # 類型 2 沒有單位 → 中間那格


def test_n2_with_a_single_type_and_a_certain_gate_reduces_to_the_untyped_softmax():
    rng = np.random.default_rng(5)
    with tr.ext_grid():
        u, s, _t, truth = _make_units(rng, 50)
        t = np.zeros(len(u), np.int64)  # 全部同一個類型
        st = _stats(u, s, t, truth, 50)
        temps = np.asarray(fj.TEMPS)
        cal, ev = np.arange(25), np.arange(25, 50)
        jT = t2.pick_type_temps(st, cal, temps)
        j_untyped = fj.softmax_pick(st["s_true"][cal], st["logz"][cal], st["in_set"][cal] & (st["n_cand"][cal] > 0))
        assert jT[0] == j_untyped
        p_type = np.tile([1.0, 0.0, 0.0], (len(ev), 1))
        lp = t2.typed_within(st, ev, jT, temps, p_type)
        ins = st["in_set"][ev]
        want = np.where(ins, fj.softmax_lp(np.where(ins, st["s_true"][ev], 0.0), st["logz"][ev], j_untyped), 0.0)
        assert np.allclose(lp, want, atol=1e-9)


def test_typed_stats_matches_brute_force_per_type_log_sum_exp():
    rng = np.random.default_rng(2)
    u, s, t, truth = _make_units(rng, 25)
    temps = (0.5, 1.0, 3.0)
    r = t2.typed_stats(u, 25, truth, s, t, temps)
    for unit in range(25):
        for c in range(3):
            m = (u == unit) & (t == c)
            assert r["n_c"][unit, c] == m.sum()
            for j, T in enumerate(temps):
                want = np.log(np.exp(s[m] / T).sum()) if m.any() else -np.inf
                assert r["tlogz"][unit, c, j] == pytest.approx(want, abs=1e-9) or (np.isinf(want) and np.isinf(r["tlogz"][unit, c, j]))
        tm = (u == unit) & truth
        assert r["ttype"][unit] == (t[tm][0] if tm.any() else -1)


def test_pair_types_definition():
    held = np.array([1, 1, 0, 0, 0.0])
    lnb = np.array([0.0, 0.7, 0.7, 0.0, 1.2])
    assert list(t2.pair_types(held, lnb)) == [0, 0, 1, 2, 1]  # 持有 > 買過 > 從沒買過（持有但沒買進過 = 持有）


def test_cum_type_counts_do_not_peek_after_week_t():
    rng = np.random.default_rng(0)
    n_c, W = 7, 40
    ec, ew, et = rng.integers(0, n_c, 300), rng.integers(1, W, 300), rng.integers(0, 3, 300)
    full = t2.cum_type_counts(ec, ew, et, n_c, W)
    for t in (5, 17, 30):
        keep = ew <= t
        part = t2.cum_type_counts(ec[keep], ew[keep], et[keep], n_c, W)
        assert np.array_equal(full[:, :, t], part[:, :, t])  # 刪掉第 t 週之後的事件，到第 t 週的累計不變
    # 獨立的算法
    for c in range(n_c):
        for ty in range(3):
            assert full[c, ty, 20] == ((ec == c) & (et == ty) & (ew <= 20)).sum()


def test_type_store_matches_brute_force_on_the_synthetic_world(world, p1w):
    jd, p1 = world, p1w
    ts = t2.TypeStore.build(jd, p1)
    tx = tx_frame()
    tx = tx[tx["date"] != fp.Config().open_date]
    isins = jd.ctx.isins
    cmap = dict(zip(jd.ctx.customers["customerID"], jd.ctx.customers["cid"]))
    tx = tx.assign(cid=tx["customerID"].map(cmap), a=tx["ISIN"].map({v: i for i, v in enumerate(isins)}), wk=fp.week_of(tx["date"], START))
    cm = p1.tabs.candidate_matrix(fj.N_BACK, p1.ctx.price)
    n_checked = 0
    for r in np.flatnonzero(jd.out.has_buy):
        c, t = int(jd.cid[r]), int(jd.week[r])
        a = int(jd.out.buy_prim[r])
        cands = np.flatnonzero(cm[:, t])
        typ = []
        for x in cands:
            held = jd.H.find(np.array([c]), np.array([t]), np.array([x]))[0] >= 0
            nb = ((tx["cid"] == c) & (tx["a"] == x) & (tx["transactionType"] == "Buy") & (tx["wk"] <= t)).sum()
            typ.append(0 if held else (1 if nb > 0 else 2))
        typ = np.array(typ)
        assert list(ts.n_c[r]) == list(np.bincount(typ, minlength=3))
        assert ts.ttype[r] == (typ[list(cands).index(a)] if a in cands else -1)
        # 到第 t 週的累計買進：事件週 ≤ t 的買進事件（去重到 資產 × 週），依事件當時（原點週 w − 1）的類型
        ev = tx[(tx["cid"] == c) & (tx["transactionType"] == "Buy") & (tx["wk"] <= t) & (tx["wk"] >= 1)].drop_duplicates(["a", "wk"])
        cum = [0, 0, 0]
        for _i, e in ev.iterrows():
            held = jd.H.find(np.array([c]), np.array([int(e["wk"]) - 1]), np.array([int(e["a"])]))[0] >= 0
            nb = tx[(tx["cid"] == c) & (tx["a"] == e["a"]) & (tx["transactionType"] == "Buy") & (tx["wk"] <= e["wk"] - 1)]["wk"].nunique()
            cum[0 if held else (1 if nb > 0 else 2)] += 1
        assert list(ts.cum[r]) == cum
        n_checked += 1
    assert n_checked > 5


def test_type_store_features_are_causal_when_the_future_is_cut():
    full = build_world()
    cut = pd.Timestamp("2018-08-15")
    part = build_world("2018-08-15", cut)
    L = fp.last_full_week(cut, START)
    p1f, p1p = fj.RowP1(full.ctx, full), fj.RowP1(part.ctx, part)
    tf, tp = t2.TypeStore.build(full, p1f), t2.TypeStore.build(part, p1p)
    kf = {(int(c), int(w)): i for i, (c, w) in enumerate(zip(full.cid, full.week))}
    rows_p = np.array([i for i in range(part.n) if part.week[i] <= L - 2 and part.out.has_buy[i]])
    rows_f = np.array([kf[(int(part.cid[i]), int(part.week[i]))] for i in rows_p])
    assert len(rows_p) > 5
    assert np.array_equal(tf.n_c[rows_f], tp.n_c[rows_p]) and np.array_equal(tf.cum[rows_f], tp.cum[rows_p]) and np.array_equal(tf.ttype[rows_f], tp.ttype[rows_p])


def test_gate_features_use_only_registered_columns_and_no_kyc(world, p1w):
    ts = t2.TypeStore.build(world, p1w)
    rows = np.flatnonzero(world.out.has_buy)
    X = ts.gate_x(world, rows)
    names = [*fm.BEH, *t2.GATE_EXTRA]
    assert X.shape == (len(rows), len(names))
    fj.feature_names_ok(names)


def test_fit_gate_refuses_dh_test_and_late_rows_before_training():
    n = 8
    out = types.SimpleNamespace(has_buy=np.ones(n, bool))
    jd = types.SimpleNamespace(out=out, is_dh=np.array([0, 1, 0, 0, 0, 0, 0, 0], bool), split1=np.zeros(n, int), t_end=pd.to_datetime(["2020-03-01"] * n), beh=np.zeros((n, len(fm.BEH)), np.float32))
    ts = t2.TypeStore(np.ones((n, 3), np.int16), np.zeros(n, np.int8), np.zeros((n, 3), np.float32))
    mk = lambda ix: np.isin(np.arange(n), ix)  # noqa: E731
    fc = types.SimpleNamespace(per=fj.Period("x", mk([0, 1, 2]), mk([3, 4]), mk([5]), False))
    with pytest.raises(AssertionError, match="DH"):
        t2.fit_gate(ts, jd, fc, t2.base2())
    jd.is_dh[:] = False
    jd.t_end = pd.to_datetime(["2020-03-01"] * 4 + ["2022-01-09"] * 4)
    with pytest.raises(AssertionError, match="2021-12-31"):
        t2.fit_gate(ts, jd, fc, t2.base2())
    jd.t_end = pd.to_datetime(["2020-03-01"] * n)
    jd.split1 = np.array([0, 0, 0, 2, 1, 1, 1, 1])
    with pytest.raises(AssertionError, match="測試期"):
        t2.fit_gate(ts, jd, fc, t2.base2())


# ---------------------------------------------------------------------------------------------
# N3：協同過濾向量特徵
# ---------------------------------------------------------------------------------------------


def make_cf_world(seed=0, n_cust=60, n_assets=25, W=80, n_dh=10):
    rng = np.random.default_rng(seed)
    cid, week = np.repeat(np.arange(n_cust), W), np.tile(np.arange(W), n_cust)
    dh_c = np.arange(n_cust) >= n_cust - n_dh
    taste = rng.integers(0, 3, n_cust)
    ec, ea, ew = [], [], []
    for c in range(n_cust):
        for w in range(1, W):
            if rng.random() < 0.15:
                ea.append(int(rng.choice(np.arange(n_assets)[np.arange(n_assets) % 3 == taste[c]]) if rng.random() < 0.8 else rng.integers(0, n_assets)))
                ec.append(c)
                ew.append(w)
    jd = types.SimpleNamespace(cid=cid, week=week, is_dh=dh_c[cid], split1=np.zeros(len(cid), int), t_end=fp.week_end(week + 1, START), A=n_assets, W=W,
                               ctx=types.SimpleNamespace(customers=list(range(n_cust)), is_dh=dh_c), cfg=fp.Config())
    ev = (np.array(ec), np.array(ea), np.array(ew))
    train = (week <= 59) & ~jd.is_dh
    cal = (week >= 60) & (week <= 69) & ~jd.is_dh
    return jd, ev, train, cal


def _pairs(jd, rows, n_assets):
    sub = np.asarray(rows)
    return sub, np.repeat(np.arange(len(sub)), n_assets), np.tile(np.arange(n_assets), len(sub))


def _ref_cf(model, ev, c, tt, aa):
    """獨立的暴力算法：客戶 c 到第 tt 週為止買過的（矩陣裡出現過的）資產 B；u = Σ V[b]；score = u · V[a]；相似度 = 去掉 a 之後 B 與 a 的餘弦的最大值與平均值。"""
    B = sorted({int(x) for x in ev[1][(ev[0] == c) & (ev[2] <= tt)] if model.seen[x]})
    if not B or not model.seen[aa]:
        return [np.nan] * 3
    V = model.V.astype(np.float64)
    Vn = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
    score = float(V[B].sum(0) @ V[aa])
    others = [b for b in B if b != aa]
    if not others:
        return [score, np.nan, np.nan]
    sims = [float(Vn[b] @ Vn[aa]) for b in others]
    return [score, max(sims), float(np.mean(sims))]


def test_n3_features_do_not_peek_after_week_t_in_every_role():
    jd, ev, train, cal = make_cf_world()
    base = t2.CFExtra(jd, None, train, cal, True, events=ev)
    ok = ~jd.is_dh
    n_nonnan = 0
    for role, t in (("train", 2), ("train", 15), ("train", 25), ("train", 45), ("train", 58), ("cal", 62), ("ev", 66), ("ev_union", 72)):
        rows = np.flatnonzero((jd.week == t) & ok)
        sub, u, a = _pairs(jd, rows, jd.A)
        f_full = base.feats(sub, u, a, role)
        keep = ev[2] <= t
        cut = t2.CFExtra(jd, None, train, cal, True, events=(ev[0][keep], ev[1][keep], ev[2][keep]))
        f_cut = cut.feats(sub, u, a, role)
        assert np.array_equal(f_full, f_cut, equal_nan=True), (role, t)  # 刪掉第 t 週之後的買進，第 t 週列的特徵不變
        n_nonnan += int(np.isfinite(f_full[:, 0]).sum())
    assert n_nonnan > 0
    sub, u, a = _pairs(jd, np.flatnonzero((jd.week == 2) & ok), jd.A)
    assert np.isnan(base.feats(sub, u, a, "train")).all()  # 最早一塊沒有資產因子


def test_n3_training_row_features_exclude_the_rows_own_target_week_purchase():
    jd, ev, train, cal = make_cf_world(1)
    base = t2.CFExtra(jd, None, train, cal, False, events=ev)
    t = 40
    rows = np.flatnonzero((jd.week == t) & ~jd.is_dh)
    sub, u, a = _pairs(jd, rows, jd.A)
    f0 = base.feats(sub, u, a, "train")
    drop = ev[2] == t + 1  # 這些列的目標週（事件週 = t + 1）的買進
    cut = t2.CFExtra(jd, None, train, cal, False, events=(ev[0][~drop], ev[1][~drop], ev[2][~drop]))
    assert np.array_equal(f0, cut.feats(sub, u, a, "train"), equal_nan=True)


def test_n3_fold_in_matches_a_brute_force_reference_and_excludes_the_candidate_itself():
    jd, ev, train, cal = make_cf_world(5)
    ex = t2.CFExtra(jd, None, train, cal, False, events=ev)
    rows = np.flatnonzero((jd.week == 66) & ~jd.is_dh)[:12]
    sub, u, a = _pairs(jd, rows, jd.A)
    f = ex.feats(sub, u, a, "cal")
    bought_self = 0
    for i in range(len(u)):
        c = int(jd.cid[sub[u[i]]])
        want = _ref_cf(ex.full, ev, c, 66, int(a[i]))
        assert np.allclose(f[i], want, atol=1e-4, equal_nan=True), (i, f[i], want)
        bought_self += int(int(a[i]) in {int(x) for x in ev[1][(ev[0] == c) & (ev[2] <= 66)]})
    assert bought_self > 0  # 有候選本身就是客戶買過的資產的對（自己被拿掉，所以相似度不會因為自己而等於 1）
    # 買過的集合只有候選自己 → 相似度 NaN、cf_score 照算；候選不是它 → 相似度 = 與那一檔的餘弦
    m = t2.FoldInModel(ev[0][ev[2] <= 59], ev[1][ev[2] <= 59], 60, jd.A)
    s0 = int(np.flatnonzero(m.seen)[0])
    s1 = int(np.flatnonzero(m.seen)[1])
    hist = t2.HistIndex((np.array([59]), np.array([s0]), np.array([5])), jd.W, jd.A)
    Xb = hist.bought(np.array([59]), np.array([20]), m.seen)
    r = m.pair_feats(Xb, np.zeros(2, int), np.array([s0, s1]))
    assert np.isfinite(r[0, 0]) and np.isnan(r[0, 1:]).all()
    assert np.isfinite(r[1]).all() and r[1, 1] == pytest.approx(float(m.cos[s0, s1]), abs=1e-5) and r[1, 2] == pytest.approx(r[1, 1], abs=1e-6)


def test_n3_dh_customers_get_their_own_vector_from_their_own_history_but_never_enter_the_fit():
    jd, ev, train, cal = make_cf_world(2)
    ex = t2.CFExtra(jd, None, train, cal, True, events=ev)
    dh_c = jd.ctx.is_dh
    assert dh_c[ev[0]].any()
    for e in (ex.events_train, ex.events_union):
        assert not dh_c[e[0]].any() and len(e[0]) > 0  # DH 的買進不進資產因子的擬合
    dh_rows = np.flatnonzero(jd.is_dh & (jd.week == 65))
    sub, u, a = _pairs(jd, dh_rows, jd.A)
    for role in ("cal", "ev", "ev_union"):
        f = ex.feats(sub, u, a, role)
        assert np.isfinite(f[:, 0]).mean() > 0.5  # 不再是結構性 NaN
    f = ex.feats(sub, u, a, "cal")
    for i in range(0, len(u), 7):
        want = _ref_cf(ex.full, ev, int(jd.cid[sub[u[i]]]), 65, int(a[i]))
        assert np.allclose(f[i], want, atol=1e-4, equal_nan=True)  # DH 的向量 = 用他自己到第 t 週為止的買進
    # 拿掉 DH 的全部買進，非 DH 列的特徵不變（DH 的買進只影響他自己）
    keep = ~dh_c[ev[0]]
    ex2 = t2.CFExtra(jd, None, train, cal, True, events=(ev[0][keep], ev[1][keep], ev[2][keep]))
    nd = np.flatnonzero(~jd.is_dh & (jd.week == 65))
    s2, u2, a2 = _pairs(jd, nd, jd.A)
    assert np.array_equal(ex.feats(s2, u2, a2, "cal"), ex2.feats(s2, u2, a2, "cal"), equal_nan=True)
    with pytest.raises(AssertionError, match="DH"):
        t2.CFExtra(jd, None, train | jd.is_dh, cal, False, events=ev)
    with pytest.raises(AssertionError, match="DH"):
        t2.assert_event_clean(np.array([jd.ctx.customers[-1]]), np.array([5]), jd)
    with pytest.raises(AssertionError, match="2021-12-31"):
        t2.assert_event_clean(np.array([0]), np.array([210]), jd)  # 2022 年的事件
    t2.assert_event_clean(np.array([0]), np.array([5]), jd)


def test_n3_coverage_reproducible_with_fixed_seed_and_nan_rules():
    jd, ev, train, cal = make_cf_world(3)
    a1 = t2.CFExtra(jd, None, train, cal, False, events=ev)
    a2 = t2.CFExtra(jd, None, train, cal, False, events=ev)
    rows = np.flatnonzero((jd.week == 65) & ~jd.is_dh)
    sub, u, a = _pairs(jd, rows, jd.A)
    f1, f2 = a1.feats(sub, u, a, "cal"), a2.feats(sub, u, a, "cal")
    assert np.array_equal(f1, f2, equal_nan=True)  # 固定種子可重現
    cov = a1.coverage()
    assert 0.5 < cov["cf_coverage_cal"] <= 1.0
    sub_t, u_t, a_t = _pairs(jd, np.flatnonzero(np.isin(jd.week, (2, 17)) & ~jd.is_dh), jd.A)
    a1.feats(sub_t, u_t, a_t, "train")
    assert 0.0 < a1.coverage()["cf_coverage_train"] < cov["cf_coverage_cal"]  # 最早一塊沒有資產因子，涵蓋率較低
    m = t2.FoldInModel(np.array([0, 0, 1, 1, 2]), np.array([0, 1, 1, 2, 2]), 5, 6)
    hist = t2.HistIndex((np.array([0, 3]), np.array([5, 0]), np.array([1, 1])), 10, 6)  # 客戶 0 只買過沒出現的資產 5；客戶 3 買過資產 0
    Xb = hist.bought(np.array([0, 3, 4]), np.array([5, 5, 5]), m.seen)
    f = m.pair_feats(Xb, np.array([0, 1, 1, 2]), np.array([0, 1, 5, 1]))
    assert np.isnan(f[0]).all()  # 客戶 0：沒有（矩陣裡出現過的）買進
    assert np.isfinite(f[1, 0]) and np.isnan(f[2]).all() and np.isnan(f[3]).all()  # 候選 5 沒出現過 → NaN；客戶 4 沒歷史 → NaN


def test_n3_cosine_features_are_bounded_and_mean_le_max():
    jd, ev, train, cal = make_cf_world(4)
    ex = t2.CFExtra(jd, None, train, cal, False, events=ev)
    rows = np.flatnonzero((jd.week == 65) & ~jd.is_dh)
    sub, u, a = _pairs(jd, rows, jd.A)
    f = ex.feats(sub, u, a, "cal")
    ok = np.isfinite(f[:, 1])
    assert ok.any() and (f[ok, 1] <= 1.0 + 1e-5).all() and (f[ok, 1] >= -1.0 - 1e-5).all() and (f[ok, 2] <= f[ok, 1] + 1e-5).all()


# ---------------------------------------------------------------------------------------------
# N4：序列模型分數（假的 scorer 注入）
# ---------------------------------------------------------------------------------------------


def test_n4_fake_scorer_flows_through_seq_extra_and_missing_files_are_skipped():
    with t2.injected_scorer(t2.fake_scorer_loader, "fakeseq"):
        ex = t2.SeqExtra("2021Q4", True, True)
        sub, u, a = np.array([5, 9]), np.array([0, 0, 1, 1]), np.array([3, 4, 3, 4])
        f_cal, f_ev = ex.feats(sub, u, a, "cal"), ex.feats(sub, u, a, "ev_union")
        assert f_cal.shape == (4, 1) and np.isfinite(f_cal).all() and not np.array_equal(f_cal, f_ev)  # 重訓的 scorer 與未重訓的不同
        assert ex.coverage()["seq_coverage_cal"] == 1.0
        assert t2.scorer_available("2021Q4", True)

    def missing(fold, retrain, quick):
        raise FileNotFoundError("沒有分數檔")

    with t2.injected_scorer(missing, ""):
        assert not t2.scorer_available("2021Q4", True)
        ok, skipped = t2.arms_available(["N1", "N4f", "N4s", "K"], ("2020Q1",), True)
        assert ok == ["N1", "K"] and set(skipped) == {"N4f", "N4s"}


def test_default_loader_raises_file_not_found_when_module_or_files_are_missing(monkeypatch):
    def boom(name):
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(t2.importlib, "import_module", boom)
    with pytest.raises(FileNotFoundError):
        t2.default_scorer_loader("2021Q4", False, True)


# ---------------------------------------------------------------------------------------------
# M1／M2：MLP
# ---------------------------------------------------------------------------------------------


def test_fit_epochs_early_stopping_and_best_state():
    losses = iter([5.0, 4.0, 3.0, 3.5, 3.4, 3.6, 2.0, 1.0])
    state = {"ep": 0}

    def step():
        state["ep"] += 1

    best, hist, snap = t2.fit_epochs(step, lambda: next(losses), lambda: state["ep"], patience=3, max_epochs=60)
    assert best == 3 and snap == 3 and len(hist) == 6 and state["ep"] == 6  # 連續 3 個沒刷新就停（第 4、5、6 個 epoch）
    best, hist, snap = t2.fit_epochs(lambda: None, iter(np.linspace(5, 1, 100)).__next__, lambda: "s", patience=3, max_epochs=7)
    assert best == 7 and len(hist) == 7  # 一路進步 → 跑到上限
    best, hist, _ = t2.fit_epochs(lambda: None, lambda: 1.0, lambda: 0, patience=2, max_epochs=60)
    assert best == 1 and len(hist) == 3  # 第一個 epoch 之後都沒進步


def test_one_partial_fit_call_is_one_epoch():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1000, 5)).astype(np.float32)
    y = (X[:, 0] > 0).astype(int)
    clf = t2._new_mlp(0)
    clf.partial_fit(X, y, classes=np.arange(2))
    assert clf.t_ == len(X)  # 看過全部樣本一次
    clf.partial_fit(X, y, classes=np.arange(2))
    assert clf.t_ == 2 * len(X)


def _toy_tab(n=3000, k=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6)).astype(np.float32)
    y = np.argmax(X[:, :k] + rng.normal(size=(n, k)), axis=1).astype(np.int64)
    return X, y


def test_train_mlp_restores_best_epoch_weights_and_retrain_uses_best_epoch_count():
    X, y = _toy_tab(4000)
    names = [f"f{i}" for i in range(6)]
    r = t2.train_mlp(X[:3000], y[:3000], X[3000:], y[3000:], names, 3, 7, True)
    best_ep = r["orig"][1]
    assert best_ep == int(np.argmin(r["losses"])) + 1 and len(r["losses"]) <= t2.MLP_MAX_EPOCHS
    P = r["orig"][0].predict(X[3000:])
    assert t2._logloss(P, y[3000:]) == pytest.approx(min(r["losses"]), abs=1e-6)  # 還原的是最佳 epoch 的權重，不是最後一個 epoch
    assert r["new"][1] == best_ep and r["new"][0] is not r["orig"][0]
    assert np.allclose(P.sum(1), 1.0) and (P >= 0).all()
    # 同一個種子可重現
    r2 = t2.train_mlp(X[:3000], y[:3000], X[3000:], y[3000:], names, 3, 7, False)
    assert np.array_equal(r2["orig"][0].predict(X[3000:]), P)


class _TabStub:
    def __init__(self, n=6000, seed=0):
        rng = np.random.default_rng(seed)
        self.week = rng.integers(0, 120, n)
        self.cluster = rng.integers(0, 400, n)
        self.n = n


@pytest.mark.parametrize("flags", [dict(m1=True), dict(m2=True), dict()])
def test_m1_m2_stage_probabilities_are_valid_and_fit_fn_is_restored(flags):
    jd = _TabStub()
    rng = np.random.default_rng(1)
    X = rng.normal(size=(jd.n, 8)).astype(np.float32)
    X[:40, 2] = np.nan
    y = np.argmax(X[:, :3] + 0.3 * rng.normal(size=(jd.n, 3)), axis=1).astype(np.int64)
    names = [f"f{i}" for i in range(8)]
    per = fj.Period("stub", jd.week < 80, (jd.week >= 80) & (jd.week < 100), jd.week >= 100, False)
    pop = np.ones(jd.n, bool)
    pr = np.flatnonzero(per.ev)
    orig = fm.fit_gbm
    cap: dict = {}
    spec = t2.Spec2(seeds=(0, 1), retrain=True, **flags)
    with t2.patched_tab_fit2(spec, cap):
        r = fj.tab_stage("S2", jd, per, lambda rr: X[rr], names, y, pop, None, 3, pr)
    assert fm.fit_gbm is orig  # 離開後還原
    tr.check_probs(r["P"]["model"])
    assert r["P"]["model"].shape == (len(pr), 3) and len(cap["rounds"]) == 2 and not r["info"]["dropped"]
    # 與 GBM 基準的差：M1／M2 的機率不同於純 GBM
    if flags:
        with t2.patched_tab_fit2(t2.Spec2(seeds=(0, 1), retrain=True), {}):
            g = fj.tab_stage("S2", jd, per, lambda rr: X[rr], names, y, pop, None, 3, pr)
        assert not np.allclose(g["P"]["model"], r["P"]["model"])


def test_m2_blend_is_the_equal_average_of_gbm_and_mlp_probabilities():
    X, y = _toy_tab(2000)
    names = [f"f{i}" for i in range(6)]
    g = tr.train_one("multi", tr.Data(X[:1500], y[:1500], X[1500:], y[1500:], names, None, None, None, 3), fm.SEED, False)
    m = t2.train_mlp(X[:1500], y[:1500], X[1500:], y[1500:], names, 3, fm.SEED, False)
    gp, mp = t2.GbmProb(g["orig"][0], g["orig"][1], 3), m["orig"][0]
    bl = t2.Blend([gp, mp])
    assert np.allclose(bl.predict(X[1500:]), 0.5 * gp.predict(X[1500:]) + 0.5 * mp.predict(X[1500:]))
    assert np.allclose(bl.predict(X).sum(1), 1.0)
    # 旗標全關：GBM 的預測與直接用 booster 逐位相等
    assert np.array_equal(gp.predict(X), g["orig"][0].predict(X, num_iteration=g["orig"][1]).reshape(len(X), 3))


# ---------------------------------------------------------------------------------------------
# K：日曆特徵
# ---------------------------------------------------------------------------------------------


def _wk(d: date) -> int:
    return (pd.Timestamp(d) - START).days // 7


def test_calendar_features_2019_holy_week_easter_monday_and_christmas():
    cal = t2.calendar_matrix(130, START)
    col = {n: cal[:, i] for i, n in enumerate(t2.K_NAMES)}
    # 東正教復活節 2019-04-28（週日）：聖週 = 4/22–4/28（含耶穌受難日 4/26），復活節星期一 = 4/29（下一週）
    holy, emon, xmas, ny = _wk(date(2019, 4, 24)), _wk(date(2019, 4, 29)), _wk(date(2019, 12, 25)), _wk(date(2019, 1, 1))
    assert holy + 1 == emon and _wk(date(2019, 4, 22)) == holy == _wk(date(2019, 4, 28))
    in2019 = np.array([_wk(date(2019, 1, 1)) <= w <= _wk(date(2019, 12, 31)) for w in range(130)])
    assert col["k_holy_week"][holy] == 1 and col["k_holy_week"][in2019].sum() == 1  # 2019 年只有一個聖週
    assert col["k_easter_monday"][emon] == 1 and col["k_easter_monday"][in2019].sum() == 1 and col["k_easter_monday"][holy] == 0
    assert col["k_holy_week"][emon] == 0
    assert col["k_xmas_newyear"][xmas] == 1 and col["k_xmas_newyear"][ny] == 1 and col["k_xmas_newyear"][xmas - 1] == 0
    assert col["k_open_days"][holy] == 4 and col["k_has_holiday"][holy] == 1  # 受難日是平日假日
    assert col["k_open_days"][emon] == 3  # 復活節星期一 + 5/1 勞動節都在這一週
    assert col["k_open_days"][_wk(date(2019, 6, 5))] == 5 and col["k_has_holiday"][_wk(date(2019, 6, 5))] == 0
    # 12 月最後兩週、1 月前兩週、8 月：週四的日期決定（剛好各兩週與五週）
    assert col["k_dec_last2"][in2019].sum() == 2 and col["k_dec_last2"][_wk(date(2019, 12, 19))] == 1 and col["k_dec_last2"][_wk(date(2019, 12, 26))] == 1
    assert col["k_jan_first2"][_wk(date(2019, 1, 3))] == 1 and col["k_jan_first2"][_wk(date(2019, 1, 10))] == 1
    assert col["k_aug"][in2019].sum() == 5 and col["k_aug"][_wk(date(2019, 8, 15))] == 1
    # 月底週、季底週
    assert col["k_month_end"][_wk(date(2019, 5, 31))] == 1 and col["k_quarter_end"][_wk(date(2019, 6, 30))] == 1 and col["k_quarter_end"][_wk(date(2019, 5, 31))] == 0


def test_calendar_features_are_pure_date_arithmetic_and_aligned_with_the_panels_target_week():
    a, b = t2.calendar_matrix(100, START), t2.calendar_matrix(160, START)
    assert np.array_equal(a, b[:100])  # 不依賴未來（只有日期算術）
    store = t2.CalStore(100, START)
    for t in (0, 10, 55, 98):  # 原點週 t 的列 → 目標週 t + 1
        assert np.array_equal(store.feats(np.array([t]))[0], store.mat[t + 1])
        assert pd.Timestamp(START + pd.Timedelta(days=7 * (t + 1))) == fp.week_start(t + 1, START)[0]  # 和 JointData.t_start 的算法一致
    cal = t2.calendar_matrix(130, START)
    assert cal.shape == (130, len(t2.K_NAMES)) and set(np.unique(cal)) <= {0.0, 1.0, 2.0, 3.0, 4.0, 5.0}


def test_tab_arm2_k_features_are_appended_to_s2_s4_s6_only_by_the_flag():
    assert t2.spec2_of(["K"]).kcal and not t2.base2().kcal
    assert set(t2.LEVER_STAGES2["K"]) == {"S2", "S4", "S6"} and len(t2.K_NAMES) == 10
    fj.feature_names_ok(t2.K_NAMES)


# ---------------------------------------------------------------------------------------------
# 防護：DH、2021-12-31 之後、2022 年、擬合遮罩
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("q", ft.TUNE_FOLDS)
def test_final_dh_period_evaluates_only_on_dh_and_fits_without_dh(q):
    s = Stub()
    per, dh = t2.period_final_dh(s, q)
    assert per.ev.sum() > 0 and s.is_dh[per.ev].all()
    for m in (per.train, per.cal):
        assert m.sum() > 0 and not s.is_dh[m].any() and (s.t_end[m] <= t2.LAST_ALLOWED).all() and not (s.split1[m] == 2).any()
    assert (s.t_end[per.ev] <= t2.LAST_ALLOWED).all() and not (s.split1[per.ev] == 2).any()
    main = ft.period_fold_tune(s, q)  # 訓練與校準遮罩與一般的折相同（它們本來就不含 DH）
    assert np.array_equal(per.train, main.train) and np.array_equal(per.cal, main.cal)
    assert not np.any(per.ev & main.ev)


def test_final_dh_period_with_fake_mask_removes_the_fake_customers_from_fitting():
    s = Stub()
    fake = (~s.is_dh) & (s.cluster % 5 == 0)
    per, dh = t2.period_final_dh(s, "2021Q2", fake)
    assert fake[per.ev].all() and not s.is_dh[per.ev].any()  # 演練：評估列是假 DH，不是真 DH
    assert not fake[per.train].any() and not fake[per.cal].any() and not s.is_dh[per.train].any()


@pytest.mark.parametrize("q", ["2019Q4", "2022Q1", "2022Q4"])
def test_final_dh_period_refuses_quarters_outside_2020_2021(q):
    with pytest.raises(AssertionError):
        t2.period_final_dh(Stub(), q)
    with pytest.raises(AssertionError):
        t2.make_fold2(Stub(), q, {})


def test_guard2_main_path_forbids_dh_late_and_test_rows_in_every_mask():
    s = Stub()
    per = ft.period_fold_tune(s, "2021Q4")
    t2.guard2(per, s)
    n = s.n
    late = (s.t_end > pd.Timestamp("2022-01-31")) & ~s.is_dh
    assert late.any() and s.is_dh.any() and (s.split1 == 2).any()
    for nm in ("train", "cal", "ev"):
        for extra, msg in ((s.is_dh, "DH"), (late, "2021-12-31"), ((s.split1 == 2) & ~s.is_dh, "測試期")):
            masks = {k: getattr(per, k) for k in ("train", "cal", "ev")}
            masks[nm] = masks[nm] | extra
            with pytest.raises(AssertionError):
                t2.guard2(fj.Period("bad", masks["train"], masks["cal"], masks["ev"], False, ft.STEP1_END), s)


def test_guard2_final_dh_path_relaxes_only_the_evaluation_mask():
    s = Stub()
    per, dh = t2.period_final_dh(s, "2021Q4")
    t2.guard2(per, s, s.is_dh)
    late = (s.t_end > t2.LAST_ALLOWED) & (s.split1 != 2)  # 跨過 2021 年底的窗口（不是測試期，但目標週結束日晚於 2021-12-31）
    assert (late & s.is_dh).any() and (late & ~s.is_dh).any()
    split2 = s.split1 == 2
    base = dict(train=per.train, cal=per.cal, ev=per.ev)

    def run(**over):
        m = {**base, **over}
        t2.guard2(fj.Period("bad", m["train"], m["cal"], m["ev"], False, ft.STEP1_END), s, s.is_dh)

    for nm in ("train", "cal"):
        with pytest.raises(AssertionError, match="DH"):
            run(**{nm: base[nm] | (s.is_dh & ~per.ev)})  # 擬合與校準：DH 仍然禁止
    with pytest.raises(AssertionError, match="2021-12-31"):
        run(ev=base["ev"] | (late & s.is_dh))  # 評估也不得超過 2021-12-31
    with pytest.raises(AssertionError, match="測試期"):
        run(ev=base["ev"] | (split2 & s.is_dh))
    with pytest.raises(AssertionError, match="DH"):
        run(ev=base["ev"] | ((~s.is_dh) & (s.cluster == 1) & (s.split1 != 2) & (s.t_end <= t2.LAST_ALLOWED)))  # 評估列必須全是 DH
    with pytest.raises(AssertionError):
        run(ev=np.zeros(s.n, bool))  # 沒有評估列也不行
    with pytest.raises(AssertionError, match="2021-12-31"):
        run(train=base["train"] | (late & ~s.is_dh))
    # 假 DH 的演練：假遮罩的列不得出現在擬合遮罩
    fake = (~s.is_dh) & (s.cluster % 5 == 0)
    per2, _ = t2.period_final_dh(s, "2021Q4", fake)
    t2.guard2(per2, s, fake)
    with pytest.raises(AssertionError, match="假遮罩"):
        t2.guard2(fj.Period("bad", per2.train | (fake & (s.week < 10)), per2.cal, per2.ev, False, ft.STEP1_END), s, fake)


def test_assert_fit_and_eval_mask_direct():
    n = 6
    jd = types.SimpleNamespace(split1=np.array([0, 0, 1, 1, 2, 2]), is_dh=np.array([False, True, False, False, False, True]),
                               t_end=pd.to_datetime(["2020-01-05", "2020-01-05", "2021-10-03", "2022-01-02", "2022-03-06", "2022-03-06"]))
    mk = lambda ix: np.isin(np.arange(n), ix)  # noqa: E731
    t2.assert_fit_mask(mk([0, 2]), jd)
    for ix in ([1], [3], [4], [5]):
        with pytest.raises(AssertionError):
            t2.assert_fit_mask(mk(ix), jd)
    t2.assert_eval_mask(mk([0, 2]), jd)
    for ix in ([1], [3], [4]):
        with pytest.raises(AssertionError):
            t2.assert_eval_mask(mk(ix), jd)
    t2.assert_eval_mask(mk([1]), jd, dh_mask=jd.is_dh)  # final-dh：DH 列可以評估
    with pytest.raises(AssertionError):
        t2.assert_eval_mask(mk([5]), jd, dh_mask=jd.is_dh)  # 但 DH 的測試期（2022）列仍然不行


def test_source_never_uses_the_2022_test_period():
    src = (Path(t2.__file__)).read_text(encoding="utf-8")
    assert "period_main(" not in src and 'check_period(per, jd, "test")' not in src and "fj.period_fold(" not in src
    assert "tr.write_key(" not in src and "tr.dev_path(" not in src and "tr.part_test_like(" not in src  # 不碰第一輪的結果檔
    assert t2.FOLDS == ft.TUNE_FOLDS and t2.LAST_ALLOWED == pd.Timestamp("2021-12-31")


def test_main_refusals():
    with pytest.raises(SystemExit):
        t2.main(["--part", "screen"])  # 階段 B 要 --registered
    with pytest.raises(SystemExit):
        t2.main(["--part", "final-dh", "--recipe", "E,N2"])  # 沒有 --confirm-final
    with pytest.raises(SystemExit):
        t2.main(["--part", "final-dh", "--recipe", "E,N2", "--confirm-final", "--registered", "--quick"])  # 真的 DH 不能 quick
    with pytest.raises(SystemExit):
        t2.main(["--part", "final-dh", "--confirm-final", "--registered"])  # 沒有 --recipe
    with pytest.raises(SystemExit):
        t2.main(["--part", "rehearse-dh"])  # 演練只能 --quick（假遮罩）
    with pytest.raises(AssertionError):
        t2.main(["--part", "anchor", "--folds", "2022Q1"])  # 不再動用 2022


def test_dh_paths_share_models_only_for_real_dh_and_never_for_the_fake_rehearsal():
    p = tr.Paths(True, root=t2.OUT_DIR2)
    d = t2.dh_paths(p)
    assert d.models == p.models and d.cache != p.cache and d.cache.parent.name == "dh"
    f = t2.dh_paths(p, "dh_rehearse", share_models=False)  # 演練：假 DH 被從訓練拿掉，成員不能和主要折共用
    assert f.models != p.models and f.models.parent == f.root and f.cache.parent.name == "dh_rehearse"
    assert t2.OUT_DIR2.name == "far_train2" and t2.OUT_DIR2 != tr.OUT_DIR


def test_first_round_reuse_restores_patched_functions_and_import_is_read_only(tmp_path):
    og = (tr.get_member, tr.run_base)
    with t2.first_round_reuse():
        assert tr.get_member is not og[0]
    assert (tr.get_member, tr.run_base) == og
    with pytest.raises(RuntimeError):
        with t2.first_round_reuse():
            raise RuntimeError("x")
    assert (tr.get_member, tr.run_base) == og
    # 複製方向：舊 → 新；舊的檔案內容不變
    old, new = tmp_path / "old.txt", tmp_path / "sub" / "new.txt"
    old.write_text("a")
    assert t2._copy_if_missing(old, new) and new.read_text() == "a"
    old.write_text("b")
    t2._copy_if_missing(old, new)
    assert new.read_text() == "a" and not t2._copy_if_missing(tmp_path / "none", tmp_path / "x")


# ---------------------------------------------------------------------------------------------
# 規則函式、錨點
# ---------------------------------------------------------------------------------------------


def test_anchor_check_within_and_outside_tolerance():
    ref = {"value": 0.024818, "lo": 0.023341, "hi": 0.026319}
    ok = t2.anchor_check(0.0249, 0.0234, 0.0263, ref)
    assert ok["ok"] and ok["tolerance"] == 2e-4
    assert not t2.anchor_check(0.0252, 0.0234, 0.0263, ref)["ok"]  # 值差 0.034 個百分點
    assert not t2.anchor_check(0.0248, 0.0234, 0.0268, ref)["ok"]  # 上界差太多
    assert t2.anchor_check(ref["value"], ref["lo"], ref["hi"], ref)["diffs"] == {"value": 0.0, "lo": 0.0, "hi": 0.0}


def test_family_pick2_and_recipe_candidates_follow_the_registered_rules():
    R = lambda v: {"pass": True, "pooled_value": v}  # noqa: E731
    assert t2.family_pick2({"M1": R(0.004), "M2": R(0.006), "K": R(0.001), "N2": {"pass": False, "pooled_value": 0.01}}) == ["M2", "K"]
    assert t2.family_pick2({"N4s": R(0.01), "N2": R(0.005)}) == ["N2", "N4s"]  # N4s 與 N2 都進確認（互斥留到配方階段）
    assert t2.recipe_candidates(["N2", "K"]) == [["N2", "K", "E"]]
    assert t2.recipe_candidates(["N4s", "M1"]) == [["N4s", "M1", "E"]]
    two = t2.recipe_candidates(["N1", "N4s", "M1", "K"])
    assert two == [["N1", "M1", "K", "E"], ["N4s", "M1", "K", "E"]]  # (a) 去掉 N4s；(b) 只留 N4s 與不在 S3 族的槓桿
    assert all(x not in two[1] for x in t2.S3_COMPAT) and "N4s" not in two[0]
    for cand in two:
        t2.spec2_of([c for c in cand if c != "E"])  # 候選都是合法的（沒有互斥）
    assert t2.recipe_candidates([]) == [["E"]]


def test_dh_verdict_words():
    R = lambda v, lo, hi: {"value": v, "lo": lo, "hi": hi}  # noqa: E731
    assert t2.dh_verdict(R(0.004, 0.002, 0.006)) == "成功"
    assert t2.dh_verdict(R(0.001, -0.001, 0.003)) == "無法判定"
    assert t2.dh_verdict(R(-0.004, -0.006, -0.002)) == "較差"


def test_snapshot_of_registered_constants():
    assert t2.CF_K == 32 and t2.CF_BLOCKS == 4 and t2.MLP_HIDDEN == (64, 32) and t2.MLP_PATIENCE == 5 and t2.MLP_MAX_EPOCHS == 60
    assert t2.RECIPE1_CODES == ("E", "R", "O3", "C1", "F") and t2.SEED_OFFSETS == (0, 1, 2, 3, 4)
    assert t2.ANCHOR_TOL == 2e-4 and len(tr.TEMPS_EXT) == 17
    assert t2.LEVER_ORDER2 == ("N1", "N2", "N3", "N4f", "N4s", "M1", "M2", "K")
    b = t2.base2()
    assert (b.retrain, b.s5_obj, b.c1, b.feat_f, b.seeds) == (True, "softmax", True, True, (0,))


# ---------------------------------------------------------------------------------------------
# 階段 B 的流程（用合成的配對結果走過篩選、確認；不訓練）與耗時估計
# ---------------------------------------------------------------------------------------------


def _fake_pairs(effect, folds, n=1500, seed=0, per_seed_noise=0.002):
    rng = np.random.default_rng(seed)
    out = []
    for fi, _q in enumerate(folds):
        cl = rng.integers(0, 150, n) + 1000 * fi
        stock = {"cluster": cl, "week": rng.integers(0, 13, n)}
        base_list = []
        for s in range(5):
            d = {st: -rng.gamma(2.0, 0.3, n) for st in t2.STAGES}
            base_list.append(d)
        for st in t2.STAGES:
            stock[f"lp_{st}_L1"] = base_list[0][st] - 0.3
            stock[f"lp_{st}_model"] = base_list[0][st]
        arm_list = [{**b, "S3": b["S3"] + effect + rng.normal(0, per_seed_noise, n)} for b in base_list]
        out.append(tr.make_pair(stock, base_list, arm_list))
    return out


def test_screen_and_confirm_flow_with_synthetic_pairs(monkeypatch, tmp_path):
    effects = {"N1": 0.05, "N2": 0.0, "K": -0.05, "M1": 0.03, "M2": 0.06}
    env = types.SimpleNamespace(reps=200, paths=tr.Paths(True, root=tmp_path), quick=True)

    def fake_run_pairs(env_, codes, folds, ref=None, tag=""):
        return _fake_pairs(effects[codes[0]], folds, seed=list(effects).index(codes[0]) + 1)  # 固定種子（字串的 hash 每次執行不同，會讓測試不穩）

    monkeypatch.setattr(t2, "run_pairs2", fake_run_pairs)
    monkeypatch.setattr(t2, "lever_row2", lambda rep, *a, **k: rep)
    written = {}
    monkeypatch.setattr(t2, "write_key2", lambda path, key, value: written.__setitem__(key, value))

    def missing(fold, retrain, quick):
        raise FileNotFoundError("沒有分數檔")

    with t2.injected_scorer(missing, ""):
        res = t2.part_screen(env, ["N1", "N2", "N4f", "N4s", "K", "M1", "M2"], t2.SCREEN_FOLDS, tmp_path / "dev.json")
    assert set(res["skipped"]) == {"N4f", "N4s"} and set(res["arms"]) == {"N1", "N2", "K", "M1", "M2"}
    dec = {c: res["arms"][c]["decision"]["pass"] for c in res["arms"]}
    assert dec["N1"] and dec["M1"] and dec["M2"] and not dec["N2"] and not dec["K"]
    assert res["carry_to_confirm"] == ["N1", "M2"]  # M1／M2 同族只帶點估計最好的一個（M2），照 LEVER_ORDER2 排序
    assert written["screen"] is res
    # 確認：進確認的 m = 2；Bonferroni 後仍成功的採用
    monkeypatch.setattr(tr, "read_json", lambda p: {"screen": {"carry_to_confirm": res["carry_to_confirm"]}})
    conf = t2.part_confirm(env, tmp_path / "dev.json", None, t2.CONFIRM_FOLDS)
    assert conf["m"] == 2 and conf["adopted"] == ["N1", "M2"] and written["confirm"] is conf
    assert all(conf["arms"][c]["decision"]["level"] == pytest.approx(1 - 0.05 / 2) for c in conf["arms"])


def test_timing_estimates_scale_base2_seconds_by_the_quick_ratio(tmp_path):
    import json

    paths = tr.Paths(False, root=tmp_path)
    for q in t2.FOLDS:
        for st in t2.STAGES:
            for k in t2.SEED_OFFSETS:
                info = {"seconds": 10.0, "member_seconds": [30.0] if st in ("S3", "S5") else [], "members_cached": [True] if st in ("S3", "S5") else []}
                tr.save_npz(t2.stage_path2(paths, q, st, t2.base2((k,))), {"lp": np.zeros(3)}, info)
    base_q = {"S2": 1.0, "S3": 4.0, "S4": 1.0, "S5": 4.0, "S6": 1.0}
    arms = {"N1": {"affected": ["S3"], "stage_seconds_total": {"S3": 5 * 8.0}}, "M1": {"affected": ["S2", "S4", "S6"], "stage_seconds_total": {"S2": 10.0, "S4": 5.0, "S6": 5.0}}}
    smoke = tmp_path / "smoke.json"
    smoke.write_text(json.dumps({"smoke": {"folds": {"2021Q4": {"arms": arms, "base2_stage_seconds_total": base_q}}}}), encoding="utf-8")
    est = t2.timing_estimates(paths, smoke)
    assert t2.stage_total_seconds({"seconds": 10.0, "member_seconds": [30.0], "members_cached": [True]}) == 40.0
    assert t2.stage_total_seconds({"seconds": 10.0, "member_seconds": [30.0], "members_cached": [False]}) == 10.0  # 成員是這次訓練的：秒數已含訓練
    # N1：BASE2 的 S3 = 40 秒／種子／折，冒煙比值 8 ÷ 4 = 2，× 5 個種子 × 4 折 = 1,600
    assert est["arms"]["N1"]["screen_seconds"] == 1600 and est["arms"]["N1"]["confirm_seconds"] == 1600
    assert est["arms"]["M1"]["per_fold_seed_ratio_vs_base2"] == {"S2": 2.0, "S4": 1.0, "S6": 1.0}
    assert est["arms"]["M1"]["screen_seconds"] == int((10 * 2 + 10 * 1 + 10 * 1) * 5 * 4)


def test_locked_models_are_l3_for_the_tabular_stages_like_the_folds_choice():
    """final-dh 的 LOCKED 臂沿用 fj.LOCKED 的 L2／L3 選擇；八折 BASE 都選 L3。LOCKED 若不是 L3，DH 的臂就不是篩選過的模型。"""
    assert [fj.LOCKED[s]["model"] for s in ("S2", "S4", "S6")] == ["L3", "L3", "L3"]


def test_scorer_fingerprint_invalidates_n4_members(tmp_path, monkeypatch):
    # 注入的 scorer：指紋 = 標籤；真的 scorer 的指紋函式在沒有模組時是 'none'
    with t2.injected_scorer(t2.fake_scorer_loader, "fakeseq"):
        assert t2.SCORER_FINGERPRINT("2021Q4", True) == "fakeseq"
    monkeypatch.setattr(t2.importlib, "import_module", lambda name: (_ for _ in ()).throw(ModuleNotFoundError(name)))
    assert t2.default_fingerprint("2021Q4", True) == "none"
    # 成員：指紋相同 → 從快取載入；指紋不同 → 重訓
    paths = tr.Paths(True, root=tmp_path)
    X, y = _toy_tab(600)
    calls = []

    def build():
        calls.append(1)
        d = tr.Data(X[:400], (y[:400] > 0).astype(np.int8), X[400:], (y[400:] > 0).astype(np.int8), list("abcdef"), None, np.full(40, 10), np.full(20, 10))
        return tr.train_one("lambdarank", d, 1, False)

    spec1 = t2.spec2_of(["N4f"])
    t2.get_member2(paths, "2021Q4", "S3", spec1, build, "fp-A")
    assert len(calls) == 1 and t2.get_member2(paths, "2021Q4", "S3", spec1, build, "fp-A")["cached"] and len(calls) == 1
    t2.get_member2(paths, "2021Q4", "S3", spec1, build, "fp-B")
    assert len(calls) == 2  # 分數檔重訓過（指紋變了）→ 成員作廢重訓


def test_mlp_epoch_cap_is_disclosed_like_the_other_censoring_flags():
    assert t2.censor_flags2("S2", {"mlp_epochs": [12, 60], "rounds": [60]}) == ["mlp_at_epoch_cap"]
    assert t2.censor_flags2("S2", {"mlp_epochs": [12, 30], "rounds": [30]}) == []
    assert "rounds_at_cap" in t2.censor_flags2("S3", {"rounds": [tr.ROUNDS_RANK]})


def test_n4s_has_no_seed_dependence_so_seeds_and_ensemble_share_one_cache():
    a = t2.stage_tag2("S3", t2.Spec2(seeds=(3,), retrain=True, n4s=True))
    b = t2.stage_tag2("S3", t2.Spec2(seeds=t2.SEED_OFFSETS, retrain=True, n4s=True))
    assert a == b == t2.stage_tag2("S3", t2.Spec2(retrain=True, n4s=True)) == "retrain-True_N4s-True"
    assert t2.stage_tag2("S3", t2.Spec2(seeds=(3,), retrain=True, n4f=True)) != t2.stage_tag2("S3", t2.Spec2(retrain=True, n4f=True))  # N4f 有 GBM，種子不同


def test_per_fold_rel_is_computed_fold_by_fold_with_unequal_row_counts():
    rng = np.random.default_rng(0)
    by = {}
    for q, n, eff in (("2020Q1", 300, 0.2), ("2020Q2", 120, -0.2), ("2021Q4", 777, 0.0)):
        r1 = rng.gamma(2.0, 2.0, n)
        by[q] = {"cluster": rng.integers(0, 40, n), "r1": r1, "r2": r1 * (1 - eff * 0.1) + rng.normal(0, 0.01, n)}
    out = t2.per_fold_rel(by, 100)
    assert list(out) == ["2020Q1", "2020Q2", "2021Q4"]
    assert out["2020Q1"]["value"] > 0.015 > -0.015 > out["2020Q2"]["value"] and abs(out["2021Q4"]["value"]) < 0.01


def test_n4s_fills_missing_scores_with_the_units_lowest_score_and_never_leaves_nan():
    u = np.array([0, 0, 0, 1, 1, 2, 2, 2])
    s = np.array([1.0, np.nan, -2.0, np.nan, np.nan, 0.5, 3.0, np.nan], np.float32)
    f = t2.fill_missing_scores(s, u)
    assert np.isfinite(f).all() and list(f) == [1.0, -2.0, -2.0, 0.0, 0.0, 0.5, 3.0, 0.5]  # 缺的 = 該單位最低分；整個單位都沒有 = 0（均勻）
    assert np.array_equal(t2.fill_missing_scores(np.array([1.0, 2.0]), np.array([0, 0])), [1.0, 2.0])


def test_no_reuse_stops_copying_first_round_members_and_base(tmp_path, monkeypatch):
    """演練（假 DH）用 no_reuse()：第一輪的成員是含假 DH 客戶的訓練遮罩訓練的，不能複製進演練的目錄。"""
    old, new = tr.Paths(True, root=tmp_path / "old"), tr.Paths(True, root=tmp_path / "new")
    for f in tr._member_files(old, "2021Q4", "S3", "retrain-True"):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("x")
    old_base = tr.base_path(old, "2021Q4")
    old_base.parent.mkdir(parents=True, exist_ok=True)
    old_base.write_text("b")
    monkeypatch.setattr(t2, "old_paths", lambda paths: old)
    with t2.no_reuse():
        assert t2.REUSE_FIRST_ROUND is False
        t2.import_member(new, "2021Q4", "S3", "retrain-True")
        t2.import_base(new, "2021Q4")
    assert t2.REUSE_FIRST_ROUND is True
    assert not any(f.exists() for f in tr._member_files(new, "2021Q4", "S3", "retrain-True")) and not tr.base_path(new, "2021Q4").exists()
    t2.import_member(new, "2021Q4", "S3", "retrain-True")  # 一般路徑照舊會複製
    t2.import_base(new, "2021Q4")
    assert all(f.exists() for f in tr._member_files(new, "2021Q4", "S3", "retrain-True")) and tr.base_path(new, "2021Q4").exists()


def test_n4s_decisions_ignore_the_seed_rule_but_keep_lower_bound_and_worse_folds():
    R = lambda v, lo, hi: {"value": v, "lo": lo, "hi": hi}  # noqa: E731
    folds_ok = [R(0.01, 0.002, 0.02)] * 4
    seeds_bad = [R(-0.001, None, None)] * 5  # 逐種子全不為正（N4s 五個種子相同）
    assert t2.screen_decision2("N4s", R(0.01, 0.004, 0.016), folds_ok, seeds_bad)["pass"]  # 只看下界 > 0 與較差的折
    assert not t2.screen_decision2("N1", R(0.01, 0.004, 0.016), folds_ok, seeds_bad)["pass"]  # 其他槓桿照舊要種子一致
    assert not t2.screen_decision2("N4s", R(0.01, -0.001, 0.016), folds_ok, seeds_bad)["pass"]
    worse = [R(-0.02, -0.03, -0.01)] * 2 + folds_ok[:2]
    assert not t2.screen_decision2("N4s", R(0.01, 0.004, 0.016), worse, seeds_bad)["pass"]  # 較差的折 2 個 > 1
    est = tr.fm.Est(0.01, np.random.default_rng(0).normal(0.01, 0.002, 400)) if hasattr(tr.fm, "Est") else None
    d = t2.confirm_decision2("N4s", est, folds_ok, seeds_bad, 3)
    assert d["adopt"] and d["seeds_ok"] is None and not t2.confirm_decision2("N1", est, folds_ok, seeds_bad, 3)["adopt"]


def test_confirm_reports_n4s_even_when_it_did_not_pass_screening_but_never_adopts_it(monkeypatch, tmp_path):
    env = types.SimpleNamespace(reps=200, paths=tr.Paths(True, root=tmp_path), quick=True)
    effects = {"N1": 0.05, "N4s": 0.06}
    monkeypatch.setattr(t2, "run_pairs2", lambda env_, codes, folds, ref=None, tag="": _fake_pairs(effects[codes[0]], folds, seed=3))
    monkeypatch.setattr(t2, "lever_row2", lambda rep, *a, **k: rep)
    written = {}
    monkeypatch.setattr(t2, "write_key2", lambda path, key, value: written.__setitem__(key, value))
    monkeypatch.setattr(tr, "read_json", lambda p: {"screen": {"carry_to_confirm": ["N1"], "report_only_in_confirm": ["N4s"]}})
    conf = t2.part_confirm(env, tmp_path / "dev.json", None, t2.CONFIRM_FOLDS)
    assert conf["report_only"] == ["N4s"] and "N4s" in conf["arms"] and conf["arms"]["N4s"]["decision"]["report_only"]
    assert conf["adopted"] == ["N1"] and conf["m"] == 1

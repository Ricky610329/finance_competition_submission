"""scripts/experiments/far_derived2.py（滾動折上重算導出的銀行指標：原模型 vs 配方）的測試。全部用合成資料，不連網；需要 lightgbm、scikit-learn 的測試先 importorskip。
涵蓋：DH 與 2022 年的防護（擬合、校準、評估遮罩與 R 的擬合遮罩）、gate_stage 的 pred_rows 必須含校準列、配方的 S4 不帶 C1 而 S2 帶 F、
機率合法（p_buy、p_sell 在 [0, 1]、pfund + pbond ≤ 1、桶期望數加總等於權重和）、導出機率的公式與 fj.derive_indicators 一致、判定函式各分支、錨點比較函式、
S3 成員模型只讀第一輪的目錄、表格階段的種子集成與 tr.patched_tab_fit 相同、八折併起來的統計（偏薄的專用模型不下判定）、SVG 可解析且文字在畫布內、命令列的拒絕。
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")
pytest.importorskip("sklearn")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import far_derived2 as dv  # noqa: E402
import far_joint as fj  # noqa: E402
import far_joint_tune as ft  # noqa: E402
import far_ladder as fl  # noqa: E402
import far_models as fm  # noqa: E402
import far_panel as fp  # noqa: E402
import far_train as tr  # noqa: E402
from test_far_joint_tune import Stub  # noqa: E402

TS = pd.Timestamp


# ---------------------------------------------------------------------------------------------
# 防護：DH 與 2022 年
# ---------------------------------------------------------------------------------------------


def test_assert_clean_mask_refuses_dh_test_period_and_late_rows():
    s = Stub()
    dv.assert_clean_mask(~s.is_dh & (s.split1 != 2) & (s.t_end <= dv.LAST_ALLOWED), s, "ok")
    with pytest.raises(AssertionError):
        dv.assert_clean_mask(s.is_dh, s, "dh")
    with pytest.raises(AssertionError):
        dv.assert_clean_mask((s.split1 == 2) & ~s.is_dh, s, "test")
    with pytest.raises(AssertionError):
        dv.assert_clean_mask((s.t_end > TS("2022-01-31")) & ~s.is_dh, s, "late")


@pytest.mark.parametrize("q", dv.FOLDS)
def test_make_period_masks_are_clean_and_disjoint_for_every_fold(q):
    s = Stub()
    per = dv.make_period(s, q)
    for m in (per.train, per.cal, per.ev, per.train | per.cal):
        assert m.sum() > 0 and not s.is_dh[m].any() and not (s.split1[m] == 2).any() and (s.t_end[m] <= dv.LAST_ALLOWED).all()
    assert not (per.ev & (per.train | per.cal)).any() and not (per.train & per.cal).any()


def test_make_period_refuses_2022_folds():
    s = Stub()
    for q in ("2022Q1", "2022Q4"):
        with pytest.raises(AssertionError):
            dv.make_period(s, q)


def test_guard_period_refuses_dh_in_any_mask_and_overlap_and_late_rows():
    s = Stub()
    per = ft.period_fold_tune(s, "2021Q2")
    dv.guard_period(per, s)
    late = (s.t_end > TS("2022-01-31")) & ~s.is_dh
    for nm in ("train", "cal", "ev"):
        bad_dh = {"train": per.train, "cal": per.cal, "ev": per.ev}
        bad_dh[nm] = bad_dh[nm] | s.is_dh
        with pytest.raises(AssertionError):
            dv.guard_period(fj.Period("bad", bad_dh["train"], bad_dh["cal"], bad_dh["ev"], False, ft.STEP1_END), s)
        bad_late = {"train": per.train, "cal": per.cal, "ev": per.ev}
        bad_late[nm] = bad_late[nm] | late
        with pytest.raises(AssertionError):
            dv.guard_period(fj.Period("bad", bad_late["train"], bad_late["cal"], bad_late["ev"], False, ft.STEP1_END), s)
    with pytest.raises(AssertionError):  # 評估遮罩不得被校準看到
        dv.guard_period(fj.Period("bad", per.train, per.cal | per.ev, per.ev, False, ft.STEP1_END), s)


def test_guard_rows_refuses_dh_rows():
    s = Stub()
    per = ft.period_fold_tune(s, "2020Q4")
    dv.guard_rows(np.flatnonzero(per.ev), s, "ok")
    with pytest.raises(AssertionError):
        dv.guard_rows(np.flatnonzero(s.is_dh)[:5], s, "dh")


# ---------------------------------------------------------------------------------------------
# gate_stage 的 pred_rows 必須含校準列（docs/far-gate.md 第 5 節）
# ---------------------------------------------------------------------------------------------


def test_gate_pred_rows_must_contain_calibration_rows():
    s = Stub()
    per = ft.period_fold_tune(s, "2021Q1")
    ev, cal = np.flatnonzero(per.ev), np.flatnonzero(per.cal)
    dv.assert_gate_covers_cal({"pred_rows": np.union1d(ev, cal)}, per)
    with pytest.raises(AssertionError):
        dv.assert_gate_covers_cal({"pred_rows": ev}, per)  # 之前兩個研究的錯誤呼叫
    with pytest.raises(AssertionError):
        dv.assert_gate_covers_cal({"pred_rows": cal}, per)


# ---------------------------------------------------------------------------------------------
# 配方的特徵：S4 不帶 C1、S2 帶 F
# ---------------------------------------------------------------------------------------------


def _fake_world(n=200, seed=0):
    rng = np.random.default_rng(seed)
    jd = SimpleNamespace(beh=rng.normal(size=(n, len(fm.BEH))).astype(np.float32), own=rng.normal(size=(n, len(fp.OWN_HISTORY))).astype(np.float32), amt_feat=rng.normal(size=(n, len(fl.AMT))).astype(np.float32),
                         y_class=rng.integers(0, 3, n), out=SimpleNamespace(has_buy=rng.random(n) < 0.5))
    fc = SimpleNamespace(y4=rng.integers(0, 5, n), q="2020Q1")
    fs = SimpleNamespace(f_feats=lambda r: np.arange(len(r) * len(tr.F_NAMES), dtype=np.float32).reshape(len(r), len(tr.F_NAMES)))
    return jd, fc, fs


def test_recipe_s4_has_no_c1_features_and_refuses_c1():
    jd, fc, fs = _fake_world()
    xfn, names, y, pop, K = dv.tab_inputs("S4", jd, fc, fs, feat_f=True)
    assert not any(nm.startswith("c1_") for nm in names) and not set(names) & set(tr.C1_NAMES)
    assert names[-len(tr.F_NAMES):] == tr.F_NAMES and K == fj.S4_BINS and xfn(np.arange(7)).shape == (7, len(names))
    assert np.array_equal(y, fc.y4) and np.array_equal(pop, jd.out.has_buy)
    with pytest.raises(AssertionError):
        dv.tab_inputs("S4", jd, fc, fs, feat_f=True, c1=True)


def test_recipe_s2_has_f_features_and_no_c_features():
    jd, fc, fs = _fake_world()
    xfn, names, y, pop, K = dv.tab_inputs("S2", jd, fc, fs, feat_f=True)
    assert names[-len(tr.F_NAMES):] == tr.F_NAMES and not any(nm.startswith(("c1_", "c2_")) for nm in names) and K == 3
    assert names[:len(fm.BEH) + len(fp.OWN_HISTORY)] == [*fm.BEH, *fp.OWN_HISTORY]
    X = xfn(np.arange(9))
    assert X.shape == (9, len(names)) and np.array_equal(X[:, -len(tr.F_NAMES):], fs.f_feats(np.arange(9)))
    _x, names0, *_ = dv.tab_inputs("S2", jd, fc, fs, feat_f=False)
    assert names0 == [*fm.BEH, *fp.OWN_HISTORY]


def test_s4_features_pass_the_kyc_filter():
    jd, fc, fs = _fake_world()
    for st in ("S2", "S4"):
        fj.feature_names_ok(dv.tab_inputs(st, jd, fc, fs, feat_f=True)[1])


# ---------------------------------------------------------------------------------------------
# 種子集成與 R：capture_fit 與 tr.patched_tab_fit 相同；orig 與 new 分開
# ---------------------------------------------------------------------------------------------


def _toy_multi(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4)).astype(np.float32)
    y = np.digitize(X[:, 0] + 0.5 * rng.normal(size=n), [-0.4, 0.4])
    return X, y


def test_capture_fit_equals_patched_tab_fit_and_restores():
    X, y = _toy_multi()
    Xtr, ytr, Xva, yva = X[:2000], y[:2000], X[2000:], y[2000:]
    names = [f"f{i}" for i in range(4)]
    orig_fit = fm.fit_gbm
    cap: dict = {}
    with dv.capture_fit((0, 1), True, cap):
        sc, it = fm.fit_gbm(Xtr, ytr, Xva, yva, names, objective="multiclass", num_class=3)
    assert fm.fit_gbm is orig_fit
    cap2: dict = {}
    with tr.patched_tab_fit(tr.Spec(seeds=(0, 1), retrain=True), cap2, None, None):
        sc2, it2 = fm.fit_gbm(Xtr, ytr, Xva, yva, names, objective="multiclass", num_class=3)
    assert fm.fit_gbm is orig_fit and it == it2
    assert np.allclose(sc.predict(Xva), sc2.predict(Xva), atol=1e-12)
    assert cap["rounds"] == cap2["rounds"] and cap["rounds_new"] == cap2["rounds_new"]
    # R：重訓的集成（new）與未重訓的集成（orig）不同；沒有 R 時兩者相同
    assert not np.allclose(cap["orig"].predict(Xva), cap["new"].predict(Xva))
    cap3: dict = {}
    with dv.capture_fit((0,), False, cap3):
        fm.fit_gbm(Xtr, ytr, Xva, yva, names, objective="multiclass", num_class=3)
    assert np.allclose(cap3["orig"].predict(Xva), cap3["new"].predict(Xva))


def test_capture_fit_restores_on_error_and_refuses_non_multiclass():
    orig_fit = fm.fit_gbm
    with pytest.raises(AssertionError):
        with dv.capture_fit((0,), True, {}):
            fm.fit_gbm(np.zeros((4, 2)), np.zeros(4), np.zeros((4, 2)), np.zeros(4), ["a", "b"], objective="binary")
    assert fm.fit_gbm is orig_fit


# ---------------------------------------------------------------------------------------------
# 機率合法與 D3 的桶期望數
# ---------------------------------------------------------------------------------------------


def _arm(n=50, seed=0):
    rng = np.random.default_rng(seed)
    pf, pb = rng.uniform(0, 0.4, n), rng.uniform(0, 0.4, n)
    cf = rng.dirichlet([1, 1, 1], n)
    arm = {"p_buy": rng.uniform(0, 1, n), "p_sell": rng.uniform(0, 1, n), "pfund": pf, "pbond": pb, "cf_fund": cf[:, 1], "cf_bond": cf[:, 2], "e_amt": rng.uniform(100, 5000, n), "e_amt_mean": rng.uniform(100, 5000, n)}
    return arm, np.arange(n)


def test_check_arm_accepts_valid_and_rejects_each_violation():
    arm, rows = _arm()
    out = dv.check_arm(arm, rows)
    assert out["max_pfund_plus_pbond"] <= 1 and out["max_p_buy"] <= 1
    for key, val in (("p_buy", 1.2), ("p_sell", -0.1), ("pfund", 0.7), ("e_amt_mean", -5.0), ("p_buy", np.nan)):
        bad = {k: v.copy() for k, v in arm.items()}
        bad[key][3] = val
        if key == "pfund":
            bad["pbond"][3] = 0.7
        with pytest.raises(AssertionError):
            dv.check_arm(bad, rows)


def test_expand_and_arm_full_roundtrip():
    arrays = {"rows": np.array([2, 5, 7])}
    for k in dv.ARM_FIELDS:
        arrays[k] = np.array([0.1, 0.2, 0.3])
    full = dv.arm_full(arrays, 10)
    assert np.isnan(full["p_buy"][[0, 1, 3]]).all() and np.array_equal(full["p_buy"][[2, 5, 7]], [0.1, 0.2, 0.3])


def _bucket_inputs(seed=0, rows=300, groups=6, J=5, NB=fj.TOP_ASSETS + 3, cand=8):
    rng = np.random.default_rng(seed)
    g = rng.integers(0, groups, rows)
    w = rng.uniform(0, 1, rows)
    p_in = rng.dirichlet(np.ones(cand), rows)  # 每列對候選的 softmax
    bucket = rng.integers(0, NB - 3, cand)  # 每檔資產的桶（只用到前 20 桶）
    j, q = 3, 0.2
    shares = np.array([0.5, 0.2, 0.3])
    bsum = np.zeros((groups, J, NB))
    for r in range(rows):
        for a in range(cand):
            bsum[g[r], j, bucket[a]] += w[r] * p_in[r, a]
    return bsum, j, q, shares, w, g, groups, p_in, bucket


def test_bucket_expected_matches_brute_force_and_mass_equals_weight_sum():
    bsum, j, q, shares, w, g, groups, p_in, bucket = _bucket_inputs()
    exp_b = dv.bucket_expected(bsum, j, q, shares, w, g, groups)
    brute = np.zeros_like(exp_b)
    for r in range(len(w)):
        for a in range(p_in.shape[1]):
            brute[g[r], bucket[a]] += (1 - q) * w[r] * p_in[r, a]
        for c in range(3):
            brute[g[r], fj.TOP_ASSETS + c] += q * shares[c] * w[r]
    assert np.allclose(exp_b, brute)
    dv.check_bucket_mass(exp_b, w, g, groups, q, np.zeros(len(w)))
    assert np.allclose(exp_b.sum(1), np.bincount(g, weights=w, minlength=groups))  # 桶期望數加總 = 權重和
    with pytest.raises(AssertionError):
        dv.check_bucket_mass(exp_b * 1.01, w, g, groups, q, np.zeros(len(w)))


def test_bucket_mass_with_rows_without_candidates_loses_only_the_inside_mass():
    bsum, j, q, shares, w, g, groups, p_in, bucket = _bucket_inputs(seed=1)
    nocand = np.zeros(len(w))
    nocand[:40] = 1.0
    bsum2 = np.zeros_like(bsum)
    for r in range(40, len(w)):
        for a in range(p_in.shape[1]):
            bsum2[g[r], j, bucket[a]] += w[r] * p_in[r, a]
    exp_b = dv.bucket_expected(bsum2, j, q, shares, w, g, groups)
    dv.check_bucket_mass(exp_b, w, g, groups, q, nocand)


# ---------------------------------------------------------------------------------------------
# 導出機率的公式
# ---------------------------------------------------------------------------------------------


def test_derive_arm_matches_fj_derive_indicators_and_the_formula():
    arm, rows = _arm(40)
    pt = np.random.default_rng(1).uniform(0, 0.2, 40)
    d = dv.derive_arm(pt, arm)
    ref = fj.derive_indicators(pt, arm["p_buy"], arm["p_sell"], arm["pfund"], arm["pbond"])
    for k in ("D1", "D2", "D5"):
        assert np.array_equal(d[k], ref[k])
    assert np.allclose(d["D5"], pt * arm["p_sell"]) and np.allclose(d["D1"], pt * arm["p_buy"] * arm["pfund"]) and np.allclose(d["D2"], pt * arm["p_buy"] * arm["pbond"])
    assert (d["D5"] <= pt + 1e-12).all() and (d["D1"] + d["D2"] <= pt + 1e-12).all()


def test_derive_rule_gate_equals_fj_gate_derived_arms():
    n = 60
    arm, _ = _arm(n)
    rng = np.random.default_rng(2)
    pt = rng.uniform(0, 0.2, n)
    P = rng.dirichlet(np.ones(4), n)
    pred = np.arange(n)
    mine = dv.derive_rule_gate(pt, arm, P, pred, n)
    cond = {"cf_fund": arm["cf_fund"], "cf_bond": arm["cf_bond"], "p_buy": arm["p_buy"], "gate_stage": {"pred_rows": pred, "P": {"rule": P, "model": P}}}
    ref = fj.gate_derived_arms(cond, SimpleNamespace(n=n), pt)
    assert np.allclose(mine["D1"], ref["D1"]["derived_learned_gate_rule"]) and np.allclose(mine["D2"], ref["D2"]["derived_learned_gate_rule"])
    assert (mine["D1"] <= pt + 1e-12).all()


# ---------------------------------------------------------------------------------------------
# 判定函式各分支
# ---------------------------------------------------------------------------------------------


def E(v, lo, hi):
    return {"value": v, "lo": lo, "hi": hi}


def test_gain_word_branches():
    assert dv.gain_word(E(0.01, 0.002, 0.02)) == "較好"
    assert dv.gain_word(E(-0.01, -0.02, -0.001)) == "較差"
    assert dv.gain_word(E(0.001, -0.01, 0.01)) == "無法判定"
    assert dv.gain_word(E(0.0, 0.0, 0.01)) == "無法判定"  # 下界剛好 0 不算排除 0
    assert dv.gain_word({"value": None, "lo": None, "hi": None}) == "無法判定"


def test_primary_verdict_branches_and_words():
    ok = dv.primary_verdict(E(0.008, 0.005, 0.011))
    assert ok["word"] == "成功" and ok["follows"] is True
    bad = dv.primary_verdict(E(-0.004, -0.007, -0.001))
    assert bad["word"] == "較差" and bad["follows"] is False
    unk = dv.primary_verdict(E(0.0004, -0.001, 0.002))
    assert unk["word"] == "無法判定" and unk["follows"] is False
    assert dv.primary_verdict(E(0.0, 0.0, 0.002))["word"] == "無法判定"
    assert dv.primary_verdict({"value": None, "lo": None, "hi": None})["word"] == "無法判定"
    words = {ok["word"], bad["word"], unk["word"]}
    assert words <= {"成功", "未達門檻", "無法判定", "較差"}


def test_agg_registered_word_branches():
    assert dv.agg_registered_word(E(0.15, 0.1, 0.2), E(0.05, 0.01, 0.09), True)["word"] == "成功"
    assert dv.agg_registered_word(E(0.05, 0.01, 0.09), E(0.02, 0.005, 0.04), True)["word"] == "未達門檻"  # 贏但不夠 10%
    assert dv.agg_registered_word(E(0.15, 0.1, 0.2), E(0.05, 0.01, 0.09), False)["word"] == "未達門檻"  # 沒贏過常數基線
    assert dv.agg_registered_word(E(0.01, -0.1, 0.1), E(0.0, -0.05, 0.05), True)["word"] == "無法判定"
    assert dv.agg_registered_word(E(-0.2, -0.3, -0.1), E(-0.1, -0.2, -0.05), False)["word"] == "較差"


def test_judged_thin_rule():
    assert dv.judged_thin(None) is True
    assert dv.judged_thin({"train_events": 190, "train_clusters": 165}) is True
    assert dv.judged_thin({"train_events": 580, "train_clusters": 90}) is True
    assert dv.judged_thin({"train_events": 580, "train_clusters": 492}) is False
    assert dv.judged_thin({"train_events": 300, "train_clusters": 100}) is False


def test_ni_label_words_come_from_phase6():
    for cap, ll, want in (((1, -1, 3), (0.01, -0.01, 0.02), "non_inferior"), ((-7, -9, -5), (-0.5, -0.6, -0.4), "inferior"), ((0.0, -6.0, 6.0), (0.0, -0.1, 0.1), "inconclusive")):
        cmp = {"capture10_gain_pp": E(*cap), "logloss_gain_rel": E(*ll)}
        assert fj.ni_label(cmp)["label"] == want


# ---------------------------------------------------------------------------------------------
# 錨點比較函式
# ---------------------------------------------------------------------------------------------


def test_anchor_phase6_tolerance_and_json_and_task_values():
    ok = dv.anchor_phase6("2020Q1", 0.0405, {"2020Q1": 0.040512})
    assert ok["ok"] and abs(ok["diff_pp_vs_json"]) < 0.05 and ok["task_value"] == 0.0405
    off = dv.anchor_phase6("2020Q1", 0.0405 + 0.0006, {"2020Q1": 0.0405})
    assert off["ok"] is False and off["ok_vs_json"] is False
    only_task = dv.anchor_phase6("2021Q4", 0.1109, None)
    assert only_task["ok"] and "far_joint_json" not in only_task
    assert dv.anchor_phase6("2021Q4", 0.1109 + 0.0009, None)["ok"] is False
    assert set(dv.PHASE6_FOLD_REF) == set(dv.FOLDS) and dv.PHASE6_FOLD_REF["2021Q4"] == 0.1109


def test_max_abs_diff_branches():
    a = np.array([0.1, np.nan, -2.0])
    assert dv.max_abs_diff(a, a.copy())["ok"] and dv.max_abs_diff(a, a.copy())["max_abs_diff"] == 0.0
    assert dv.max_abs_diff(a, np.array([0.1, 0.0, -2.0]))["ok"] is False  # NaN 位置不同
    assert dv.max_abs_diff(a, a[:2])["ok"] is False
    b = a.copy()
    b[0] += 1e-3
    assert dv.max_abs_diff(a, b)["ok"] is False
    c = a.copy()
    c[0] += 1e-6
    assert dv.max_abs_diff(a, c)["ok"] is True


def test_joint_rel_point_matches_manual_computation():
    rng = np.random.default_rng(0)
    n = 300
    lp = {}
    for s in fj.STAGES[1:]:
        lp[f"{s}_L1"] = -rng.uniform(0.5, 2.0, n)
        lp[f"{s}_model"] = lp[f"{s}_L1"] + rng.uniform(0, 0.2, n)
    rel = dv.joint_rel_point(lp)
    l1 = -sum(lp[f"{s}_L1"] for s in fj.STAGES[1:])
    mo = -sum(lp[f"{s}_model"] for s in fj.STAGES[1:])
    assert rel == pytest.approx((l1.mean() - mo.mean()) / l1.mean())
    assert rel > 0


def _rec(**kw):
    base = {"anchors": {"orig_vs_phase6_json": {"ok": True}, "orig_vs_base_cache": {"ok": True}, "recipe": {s: {"ok": True} for s in ("S2", "S3", "S4")}, "aggregate_crosscheck": {"ok": True}}}
    a = base["anchors"]
    for k, v in kw.items():
        if k in ("S2", "S3", "S4"):
            a["recipe"][k] = {"ok": v}
        else:
            a[k] = {"ok": v}
    return base


def test_anchors_ok_lists_failures_and_treats_missing_cache_as_not_failed():
    assert dv.anchors_ok(_rec()) == []
    assert dv.anchors_ok(_rec(S3=None)) == []  # 找不到快取：不算失敗（另外揭露）
    assert len(dv.anchors_ok(_rec(S2=False, orig_vs_phase6_json=False, aggregate_crosscheck=False))) == 3
    assert any("BASE" in m for m in dv.anchors_ok(_rec(orig_vs_base_cache=False)))
    r = _rec()
    r["anchors"]["recipe"]["S4_F"] = {"ok": False}
    assert dv.anchors_ok(r) == ["配方臂的 S4_F 與快取（或重算）不一致"]
    r["anchors"]["recipe"]["S4_F"] = {"ok": None}
    assert dv.anchors_ok(r) == []


# ---------------------------------------------------------------------------------------------
# S3 成員模型：第一輪的目錄只讀
# ---------------------------------------------------------------------------------------------


def _fake_s3_world(n=2400, seed=0):
    rng = np.random.default_rng(seed)
    has_buy = rng.random(n) < 0.8
    cluster = rng.integers(0, 600, n)
    per = SimpleNamespace(train=np.arange(n) < 1600, cal=(np.arange(n) >= 1600) & (np.arange(n) < 2000), ev=np.arange(n) >= 2000)
    jd = SimpleNamespace(out=SimpleNamespace(has_buy=has_buy), cluster=cluster, n=n)
    return jd, per


def test_s3_members_read_first_round_when_complete_and_write_only_to_own(tmp_path, monkeypatch):
    jd, per = _fake_s3_world()
    paths = dv.Paths(quick=True, root=tmp_path / "own", first_round=tmp_path / "first")
    q = "2020Q4"
    calls = []

    def fake_get_member(p, qq, stage, spec1, build):
        calls.append((p.models, spec1.seeds, spec1.retrain))
        return {"orig": ("o", 1), "new": ("n", 2), "n_tr": 1, "n_va": 1, "seconds": 0.0}

    monkeypatch.setattr(tr, "get_member", fake_get_member)
    fc = SimpleNamespace(q=q)
    # 第一輪沒有任何檔案 → 一律走自己的目錄
    dv.s3_members(jd, None, fc, per, paths, (0, 1))
    assert all(c[0] == paths.own.models for c in calls) and len(calls) == 2
    # 第一輪的檔案齊全（種子 0）→ 種子 0 走第一輪（只載入）、種子 1 仍走自己的
    calls.clear()
    for f in tr._member_files(paths.first, q, "S3", tr.stage_tag("S3", tr.Spec(seeds=(0,), retrain=True))):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("x")
    out = dv.s3_members(jd, None, fc, per, paths, (0, 1))
    assert calls[0][0] == paths.first.models and calls[1][0] == paths.own.models
    assert [m["from_first_round"] for m in out] == [True, False] and all(c[2] for c in calls)
    assert paths.first.models != paths.own.models and "far_derived2" not in str(paths.first.models)


def test_s3_members_refuse_thin_training():
    jd, per = _fake_s3_world()
    paths = dv.Paths(quick=True)
    thin = SimpleNamespace(train=np.zeros(jd.n, bool), cal=per.cal, ev=per.ev)
    with pytest.raises(tr.StageDropped):
        dv.s3_members(jd, None, SimpleNamespace(q="2020Q4"), thin, paths, (0,))


def test_orig_arm_refuses_to_run_inside_the_extended_grid():
    with tr.ext_grid():
        with pytest.raises(AssertionError):
            dv.orig_arm(None, None, None, None)  # 原模型臂必須用階段 6 的 9 格溫度
    assert tuple(fj.TEMPS) == tuple(tr.TEMPS_BASE)


def test_merge_stats_concatenates_rows_and_keeps_only_the_evaluation_bucket_sums():
    st_cal = {"n_cand": np.array([3, 4]), "in_set": np.array([True, False]), "logz": np.ones((2, 5))}
    bsum = np.arange(12.0).reshape(2, 3, 2)
    st_ev = {"n_cand": np.array([5]), "in_set": np.array([True]), "logz": np.zeros((1, 5)), "bsum": bsum}
    m = dv.merge_stats(st_cal, st_ev)
    assert np.array_equal(m["n_cand"], [3, 4, 5]) and m["logz"].shape == (3, 5) and np.array_equal(m["bsum"], bsum)
    assert "bsum" not in dv.merge_stats(st_cal, {k: v for k, v in st_ev.items() if k != "bsum"})


# ---------------------------------------------------------------------------------------------
# 八折併起來的統計（合成）
# ---------------------------------------------------------------------------------------------


def _fake_parts(thin_d1=True, n=900, seed=0, folds=("2020Q1", "2020Q2", "2021Q4")):
    rng = np.random.default_rng(seed)
    parts, infos, aggs = [], {}, []
    for fi, q in enumerate(folds):
        a: dict = {}
        for D, rate in (("D5", 0.2), ("D1", 0.02), ("D2", 0.03)):
            y = (rng.random(n) < rate).astype(np.int8)
            cl = rng.integers(0, 300, n)
            wk = np.repeat(np.arange(fi * 13, fi * 13 + 13), n // 13 + 1)[:n]
            base = np.clip(rate * (0.7 + 0.6 * rng.random(n)), 1e-4, 0.9)
            a.update({f"{D}_y": y, f"{D}_cluster": cl, f"{D}_week": wk, f"{D}_orig": base, f"{D}_recipe": np.clip(base * (1 + 0.1 * (y - rate)), 1e-4, 0.95), f"{D}_ded_p": base, f"{D}_ded_raw": base + 0.01 * rng.random(n)})
            for arm in ("orig", "recipe"):
                a[f"{D}_{arm}_rc"] = a[f"{D}_{arm}"]
                if D in ("D1", "D2"):
                    a[f"{D}_{arm}_rule"] = np.clip(a[f"{D}_{arm}"] * 1.1, 1e-4, 0.95)
        parts.append(a)
        infos[q] = {"ded": {"D5": {"train_events": 5000, "train_clusters": 900}, "D1": {"train_events": 190 if thin_d1 else 900, "train_clusters": 150 if thin_d1 else 400}, "D2": {"train_events": 120 if fi == 0 else 700, "train_clusters": 80 if fi == 0 else 400}}}
        wk_u = np.arange(fi * 13, fi * 13 + 13)
        g = {"weeks": wk_u, "D3_act": rng.uniform(20, 40, 13), "D4_act": rng.uniform(1e5, 2e5, 13)}
        for arm in ("orig", "recipe"):
            g.update({f"{arm}_D3_ae": rng.uniform(5, 15, 13), f"{arm}_D3_pred": rng.uniform(20, 40, 13), f"{arm}_D4mean_ae": rng.uniform(5e4, 1e5, 13), f"{arm}_D4mean_pred": rng.uniform(1e5, 2e5, 13), f"{arm}_D4med_ae": rng.uniform(5e4, 1e5, 13), f"{arm}_D4med_pred": rng.uniform(1e5, 2e5, 13)})
        for s in (*dv.SERIES3, "best_by_cal"):
            g[f"D3_ae_{s}"], g[f"D4_ae_{s}"] = rng.uniform(5, 15, 13), rng.uniform(5e4, 1e5, 13)
        aggs.append(g)
    return parts, infos, aggs


def test_indicator_stats_thin_dedicated_is_descriptive_and_judged_folds_are_separate():
    parts, infos, _ = _fake_parts()
    d1 = dv.indicator_stats("D1", parts, infos, 60)
    assert d1["judged"] is False and d1["verdict_vs_dedicated"] == "descriptive_not_judged"
    assert d1["vs_dedicated_all_with_dedicated"]["arms"]["orig"]["label_if_judged"] in ("non_inferior", "inferior", "inconclusive")
    assert d1["dedicated_folds"]["judged"] == [] and all(v["thin_training"] for v in d1["dedicated_training"].values())
    d5 = dv.indicator_stats("D5", parts, infos, 60)
    assert d5["judged"] is True and set(d5["verdict_vs_dedicated"].values()) <= {"non_inferior", "inferior", "inconclusive"}
    d2 = dv.indicator_stats("D2", parts, infos, 60)  # 第一折偏薄、其餘兩折夠格 → 在夠格的兩折上判定
    assert d2["dedicated_folds"]["judged"] == ["2020Q2", "2021Q4"] and d2["judged"] is True
    assert d2["vs_dedicated_judged_folds"]["events"] < d2["vs_dedicated_all_with_dedicated"]["events"]
    # 配對比較用全部三折的列
    assert d5["rows"] == sum(len(p["D5_y"]) for p in parts) and "recipe_minus_orig_rule_gate" in d2 and "recipe_minus_orig_rule_gate" not in d5


def test_indicator_stats_missing_dedicated_model_is_skipped():
    parts, infos, _ = _fake_parts()
    infos["2020Q1"]["ded"]["D5"] = None
    parts[0]["D5_ded_p"] = np.full(len(parts[0]["D5_y"]), np.nan)
    parts[0]["D5_ded_raw"] = parts[0]["D5_ded_p"]
    d5 = dv.indicator_stats("D5", parts, infos, 40)
    assert d5["dedicated_folds"]["missing"] == ["2020Q1"] and "2020Q1" not in d5["dedicated_folds"]["with_dedicated"]
    assert d5["vs_dedicated_all_with_dedicated"]["rows"] < d5["rows"]


def test_agg_pool_structure_pairs_and_words():
    _, _, aggs = _fake_parts()
    out = dv.agg_pool(aggs, 80)
    assert out["weeks"] == 39
    for tag in ("D3", "D4_mean", "D4_median_v1"):
        a = out[tag]
        assert set(a["wape"]) == {"orig", "recipe", *dv.SERIES3, "best_by_cal"} and a["recipe_minus_orig"]["word"] in ("較好", "較差", "無法判定")
        assert a["vs_baselines"]["orig"]["registered_rule"]["word"] in ("成功", "未達門檻", "無法判定", "較差")
        assert a["recipe_minus_orig"]["gain_wape"]["value"] == pytest.approx(a["wape"]["orig"]["value"] - a["wape"]["recipe"]["value"], abs=2e-6)
    with pytest.raises(AssertionError):
        dv.agg_pool([aggs[0], aggs[0]], 20)  # 評估週重疊


def _fake_res():
    parts, infos, aggs = _fake_parts()
    ind = {D: dv.indicator_stats(D, parts, infos, 50) for D in dv.IND}
    for D in dv.IND:
        ind[D]["per_fold"] = dv.per_fold_primary(D, parts, infos, 30)
    agg = dv.agg_pool(aggs, 50)
    res = {"config": {"folds": list(infos), "reps": 50, "quick": True}, "pooled": {"indicators": ind, "aggregates": agg},
           "verdicts": {"derived_follows_D5": dv.primary_verdict(ind["D5"]["recipe_minus_orig"]["logloss_gain_rel"]), "D3_recipe_vs_orig": agg["D3"]["recipe_minus_orig"]["word"], "D4_recipe_vs_orig": agg["D4_mean"]["recipe_minus_orig"]["word"],
                        "D4_median_v1_recipe_vs_orig": agg["D4_median_v1"]["recipe_minus_orig"]["word"]}}
    return res


def test_tables_render_and_update_doc_between_markers(tmp_path):
    res = _fake_res()
    md = dv.build_tables(res)
    for key in ("R.1", "R.2", "R.3", "R.4", "D5", "D3", "D4"):
        assert key in md
    doc = tmp_path / "d.md"
    doc.write_text(f"前文\n{dv.BEGIN_MARK}\n舊的\n{dv.END_MARK}\n後文\n", encoding="utf-8")
    assert dv.update_doc(md, doc) is True
    s = doc.read_text(encoding="utf-8")
    assert "舊的" not in s and s.startswith("前文") and s.rstrip().endswith("後文") and "R.1" in s
    doc2 = tmp_path / "e.md"
    doc2.write_text("沒有標記", encoding="utf-8")
    assert dv.update_doc(md, doc2) is False and doc2.read_text(encoding="utf-8") == "沒有標記"


# ---------------------------------------------------------------------------------------------
# SVG
# ---------------------------------------------------------------------------------------------


def test_indicators_svg_parses_is_narrow_and_text_stays_inside_canvas():
    import xml.etree.ElementTree as ET

    res = _fake_res()
    svg = dv.indicators_svg(res)
    root = ET.fromstring(svg)
    W, H = float(root.get("width")), float(root.get("height"))
    assert W <= dv.SVG_MAX_W <= 950 and root.get("viewBox") == f"0 0 {int(W)} {int(H)}"
    ext = dv.svg_text_extents(svg)
    assert len(ext) > 20
    for txt, left, right in ext:
        assert left >= 0 and right <= W, f"文字超出畫布：{txt}（{left:.0f}–{right:.0f}，寬 {W:.0f}）"
    ns = "{http://www.w3.org/2000/svg}"
    for el in root.iter(ns + "circle"):
        assert 0 <= float(el.get("cx")) <= W and 0 <= float(el.get("cy")) <= H
    for el in root.iter(ns + "line"):
        assert 0 <= float(el.get("x1")) <= W and 0 <= float(el.get("x2")) <= W
    assert sum(1 for _ in root.iter(ns + "circle")) >= 5 * 2  # 五個指標、至少兩個點


def test_shell_svg_parses_and_stays_inside_canvas():
    import xml.etree.ElementTree as ET

    svg = dv.shell_svg()
    root = ET.fromstring(svg)
    W = float(root.get("width"))
    assert W <= 950
    for txt, left, right in dv.svg_text_extents(svg):
        assert left >= 0 and right <= W, txt


# ---------------------------------------------------------------------------------------------
# 命令列與常數
# ---------------------------------------------------------------------------------------------


def test_folds_are_the_eight_2020_2021_folds_and_seeds_are_the_five():
    assert dv.FOLDS == ft.TUNE_FOLDS == tr.FOLDS and len(dv.FOLDS) == 8 and all(q.startswith(("2020", "2021")) for q in dv.FOLDS)
    assert dv.SEEDS == (0, 1, 2, 3, 4) and dv.QUICK_FOLDS == ("2020Q4", "2021Q4")
    assert dv.IND == ("D5", "D1", "D2") and dv.LAST_ALLOWED == TS("2021-12-31")
    assert "只有 D4 用到 S4" in dv.AUDIT_TEXT["D4"] and "S3" not in dv.AUDIT_TEXT["D5"].split("；")[0]


def test_main_refuses_without_registered_smoke_without_quick_and_2022_folds():
    with pytest.raises(SystemExit):
        dv.main(["--part", "run"])  # 完整資料需要 --registered
    with pytest.raises(SystemExit):
        dv.main(["--part", "smoke"])  # 冒煙只能 --quick
    with pytest.raises(AssertionError):
        dv.main(["--part", "run", "--registered", "--folds", "2022Q1"])
    with pytest.raises(AssertionError):
        dv.main(["--part", "assemble", "--folds", "2022Q4"])


def test_threads_cap_is_five():
    assert dv.THREADS == 5 and fm.GBM_PARAMS["num_threads"] == 5


def test_primary_verdict_magnitude_threshold():
    """修訂：下界 > 0 且點估計 ≥ 0.5% 才是成功；下界 > 0 但點估計不到 0.5% 是未達門檻。"""
    assert dv.primary_verdict(E(0.006, 0.004, 0.008))["word"] == "成功"
    small = dv.primary_verdict(E(0.004, 0.001, 0.007))
    assert small["word"] == "未達門檻" and small["follows"] is True
    assert dv.primary_verdict(E(-0.004, -0.007, -0.001))["word"] == "較差"
    assert dv.primary_verdict(E(0.004, -0.001, 0.009))["word"] == "無法判定"

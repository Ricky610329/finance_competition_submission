"""scripts/experiments/far_joint_tune.py（階段 6 延伸：AutoML 式調參）的測試。全部用合成資料；需要 lightgbm、optuna 的測試先 importorskip。
涵蓋：第一步的遮罩防護（不得有 DH、測試期、2021-12-31 之後；折只到 2021Q4）、驗證期依群分半、參數注入（預設 = 階段 6 逐位相等、離開一定還原、認不得的呼叫丟錯）、
搜尋空間與事先登錄的剪枝規則、Optuna 研究（第 0 號 = 近 LOCKED、續跑不重跑、剪枝）、B 半沒進任何擬合、判定詞（區間含 0 絕不寫較差或輸）、採用規則、
第二步的安全閘（沒有 --confirm-final、搭配 --quick、TUNED 空的一律拒絕；先寫暫存檔、成功才搬）、SVG 圖、折的彙總。
"""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import far_joint as fj  # noqa: E402
import far_joint_tune as ft  # noqa: E402
import far_ladder as fl  # noqa: E402
import far_models as fm  # noqa: E402
import far_next as fn  # noqa: E402
import far_panel as fp  # noqa: E402

TS = pd.Timestamp
START = TS("2018-01-01")


class Stub:
    """period_tune、period_fold_tune、assert_step1 需要的最小欄位（週 0..254 涵蓋到 2022-11）。"""

    def __init__(self, n=30_000, seed=0):
        rng = np.random.default_rng(seed)
        wk_ = rng.integers(0, 255, n)
        self.n = n
        self.week = wk_
        self.t_start = fp.week_start(wk_ + 1, START)
        self.t_end = fp.week_end(wk_ + 1, START)
        self.is_dh = rng.random(n) < 0.2
        self.split1 = fp.window_split(wk_ + 1, wk_ + 1, fp.Config(), 255)
        self.cluster = rng.integers(0, 400, n)
        self.cid = np.zeros(n, int)


# ---------------------------------------------------------------------------------------------
# 遮罩防護
# ---------------------------------------------------------------------------------------------


def test_step1_main_period_never_touches_dh_test_or_after_2021():
    s = Stub()
    per = ft.period_tune(s)
    for nm in ("train", "cal", "ev"):
        m = getattr(per, nm)
        assert m.sum() > 0
        assert not s.is_dh[m].any() and not (s.split1[m] == 2).any() and not (s.t_end[m] > ft.STEP1_END).any()
    assert per.crossfit and np.array_equal(per.cal, per.ev)


@pytest.mark.parametrize("q", ft.TUNE_FOLDS)
def test_step1_folds_use_only_the_past_and_no_dh(q):
    s = Stub()
    per = ft.period_fold_tune(s, q)
    qs, qe = fj.quarter_bounds(q)
    ps, pe = fj.quarter_bounds(fj.prev_quarter(q))
    assert (s.t_end[per.train] < ps).all() and (s.t_start[per.cal] >= ps).all() and (s.t_end[per.cal] <= pe).all()
    assert (s.t_start[per.ev] >= qs).all() and (s.t_end[per.ev] <= qe).all()
    for m in (per.train, per.cal, per.ev):
        assert not s.is_dh[m].any() and (s.t_end[m] <= ft.STEP1_END).all() and not (s.split1[m] == 2).any()
    assert per.train.sum() > 0 and per.cal.sum() > 0 and per.ev.sum() > 0


@pytest.mark.parametrize("q", ["2019Q4", "2022Q1", "2022Q2", "2022Q4", "2023Q1"])
def test_step1_folds_refuse_quarters_outside_2020_2021(q):
    with pytest.raises(AssertionError):
        ft.period_fold_tune(Stub(), q)


def test_assert_step1_catches_dh_test_rows_and_late_target_weeks():
    s = Stub()
    base = ft.period_tune(s)
    ok = fj.Period("ok", base.train, base.cal, base.ev, True, ft.STEP1_END)
    ft.assert_step1(ok, s)
    with_dh = base.ev | (s.is_dh & (s.split1 == 1))
    with pytest.raises(AssertionError):
        ft.assert_step1(fj.Period("dh", base.train, base.cal, with_dh, True, ft.STEP1_END), s)
    test_rows = base.ev | (s.split1 == 2) & ~s.is_dh
    with pytest.raises(AssertionError):
        ft.assert_step1(fj.Period("t", base.train, base.cal, test_rows, True, ft.STEP1_END), s)
    late = base.cal | ((s.t_end > ft.STEP1_END) & ~s.is_dh & (s.split1 != 2))
    if late.sum() > base.cal.sum():
        with pytest.raises(AssertionError):
            ft.assert_step1(fj.Period("late", base.train, late, base.ev, True, ft.STEP1_END), s)


def test_clean_and_overlap_folds_partition_the_eight_folds():
    assert ft.TUNE_FOLDS == ("2020Q1", "2020Q2", "2020Q3", "2020Q4", "2021Q1", "2021Q2", "2021Q3", "2021Q4")
    assert ft.CLEAN_FOLDS + ft.OVERLAP_FOLDS == ft.TUNE_FOLDS
    assert not any(q.startswith("2022") for q in ft.TUNE_FOLDS)
    # 重疊的兩折測試季就在驗證期（2021H2）裡
    s = Stub()
    for q in ft.OVERLAP_FOLDS:
        per = ft.period_fold_tune(s, q)
        assert (s.split1[per.ev] == 1).all()
    for q in ft.CLEAN_FOLDS:
        per = ft.period_fold_tune(s, q)
        assert (s.split1[per.ev] != 1).all()


# ---------------------------------------------------------------------------------------------
# 驗證期分半
# ---------------------------------------------------------------------------------------------


def test_split_halves_by_cluster_is_disjoint_deterministic_and_balanced():
    s = Stub()
    per = ft.period_tune(s)
    a = ft.split_halves(s.cluster, per.cal)
    b = per.cal & ~a
    assert a.sum() > 0 and b.sum() > 0 and not (a & ~per.cal).any()
    assert not set(s.cluster[a]) & set(s.cluster[b])  # 同一個群不會同時在兩半
    assert abs(len(set(s.cluster[a])) - len(set(s.cluster[b]))) <= 1
    assert abs(a.sum() / per.cal.sum() - 0.5) < 0.15
    assert np.array_equal(a, ft.split_halves(s.cluster, per.cal))
    assert not np.array_equal(a, ft.split_halves(s.cluster, per.cal, seed=1))


# ---------------------------------------------------------------------------------------------
# 參數注入
# ---------------------------------------------------------------------------------------------


def test_stage_key_dispatch_and_unknown_call_raises():
    assert ft.stage_key(fj.S5_NAMES, "binary", None) == "S5"
    assert ft.stage_key(list(fm.BEH), "binary", None) == "S1"
    assert ft.stage_key([*fm.BEH, *fp.OWN_HISTORY], "multiclass", 3) == "S2"
    assert ft.stage_key([*fm.BEH, *fl.AMT], "multiclass", 5) == "S4"
    assert ft.stage_key(fj.S5_NAMES, "multiclass", 3) == "S6"
    assert ft.stage_key(fj.S3GATE_NAMES, "multiclass", 4) == "G"
    with pytest.raises(KeyError):
        ft.stage_key(["a", "b"], "multiclass", 3)
    with pytest.raises(KeyError):
        ft.stage_key(fj.S5_NAMES, "multiclass", 7)


def test_scoped_params_applies_overrides_and_always_restores(monkeypatch):
    seen = []

    def spy(X_tr, y_tr, X_va, y_va, names, objective="binary", num_class=None, w_tr=None, w_va=None):
        seen.append((dict(fm.GBM_PARAMS), ft.stage_key(names, objective, num_class)))
        return "booster", 1
    monkeypatch.setattr(fm, "fit_gbm", spy)
    before_g, before_r = dict(fm.GBM_PARAMS), dict(fn.RANK_PARAMS)
    orig_rank = fn.fit_ranker

    with ft.scoped_params({"S2": {"num_leaves": 9, "lambda_l1": 0.5, "junk": 1}}):
        assert fm.fit_gbm is not spy and fn.fit_ranker is not orig_rank
        fm.fit_gbm(None, None, None, None, [*fm.BEH, *fp.OWN_HISTORY], "multiclass", 3)
        fm.fit_gbm(None, None, None, None, fj.S5_NAMES, "binary", None)
        with pytest.raises(KeyError):  # 認不得的呼叫不默默用預設
            fm.fit_gbm(None, None, None, None, ["x"], "binary", None)
    assert seen[0][0]["num_leaves"] == 9 and seen[0][0]["lambda_l1"] == 0.5 and "junk" not in seen[0][0]
    assert seen[1][0]["num_leaves"] == before_g["num_leaves"]  # 沒有指定的階段 = 預設
    assert fm.fit_gbm is spy and fn.fit_ranker is orig_rank
    assert dict(fm.GBM_PARAMS) == before_g and dict(fn.RANK_PARAMS) == before_r

    with pytest.raises(RuntimeError):  # 例外離開也要還原
        with ft.scoped_params({"S2": {"num_leaves": 5}}):
            fm.GBM_PARAMS["num_leaves"] = 5
            raise RuntimeError("boom")
    assert dict(fm.GBM_PARAMS) == before_g and fm.fit_gbm is spy


def synth_multiclass(n=1500, d=5, k=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    y = np.digitize(X[:, 0] * 1.5 + rng.normal(size=n), [-0.5, 0.8][: k - 1]).astype(np.int64)
    return X, y


def test_train_booster_with_no_override_equals_phase6_fit_gbm_bit_for_bit():
    pytest.importorskip("lightgbm")
    X, y = synth_multiclass()
    names = list("abcde")
    b0, i0 = fm.fit_gbm(X[:1000], y[:1000], X[1000:], y[1000:], names, objective="multiclass", num_class=3)
    b1, i1 = ft.train_booster({}, X[:1000], y[:1000], X[1000:], y[1000:], names, "multiclass", 3)
    assert i0 == i1 and np.array_equal(b0.predict(X[1000:], num_iteration=i0), b1.predict(X[1000:], num_iteration=i1))
    # 二元
    yb = (y > 0).astype(np.int8)
    c0, j0 = fm.fit_gbm(X[:1000], yb[:1000], X[1000:], yb[1000:], names)
    c1, j1 = ft.train_booster({}, X[:1000], yb[:1000], X[1000:], yb[1000:], names, "binary")
    assert j0 == j1 and np.array_equal(c0.predict(X[1000:], num_iteration=j0), c1.predict(X[1000:], num_iteration=j1))


def test_train_booster_ranker_with_no_override_equals_fit_ranker():
    pytest.importorskip("lightgbm")
    rng = np.random.default_rng(1)
    nu, per = 120, 12
    X = rng.normal(size=(nu * per, 4)).astype(np.float32)
    y = np.zeros(nu * per, np.int8)
    y[rng.integers(0, per, nu) + np.arange(nu) * per] = 1
    X[:, 0] += y * 1.5
    g = np.full(nu, per)
    cut = 90 * per
    names = list("abcd")
    b0, i0 = fn.fit_ranker(X[:cut], y[:cut], g[:90], X[cut:], y[cut:], g[90:], names)
    b1, i1 = ft.train_booster({}, X[:cut], y[:cut], X[cut:], y[cut:], names, "lambdarank", group_tr=g[:90], group_va=g[90:], ranker=True)
    assert i0 == i1 and np.array_equal(b0.predict(X[cut:], num_iteration=i0), b1.predict(X[cut:], num_iteration=i1))


def test_default_params_through_the_patch_give_identical_tab_stage_probabilities(monkeypatch):
    pytest.importorskip("lightgbm")
    pytest.importorskip("sklearn")
    import test_far_joint as tfj

    monkeypatch.setattr(ft, "stage_key", lambda names, objective, num_class: "S2")  # 合成特徵名稱不在登錄的清單裡
    t = tfj.Tab(3000, 300, seed=3)
    r0 = tfj.tab_run(t, 2000)
    with ft.scoped_params({}):
        r1 = tfj.tab_run(t, 2000)
    for k in r0["P"]:
        assert np.array_equal(r0["P"][k], r1["P"][k])
    assert not r0["info"]["dropped"]
    # 改超參數會改機率；離開後再跑一次又回到預設
    with ft.scoped_params({"S2": {"num_leaves": 4, "min_data_in_leaf": 50}}):
        r2 = tfj.tab_run(t, 2000)
    assert not np.array_equal(r0["P"]["L3"], r2["P"]["L3"])
    r3 = tfj.tab_run(t, 2000)
    assert np.array_equal(r0["P"]["model"], r3["P"]["model"])


# ---------------------------------------------------------------------------------------------
# 搜尋空間與剪枝規則
# ---------------------------------------------------------------------------------------------


def test_registered_search_space_and_budgets_are_consistent():
    assert set(ft.SPACE) == set(ft.STAGES_TUNE) == set(ft.BUDGET) == set(ft.NEAR_LOCKED)
    for s, sp in ft.SPACE.items():
        assert tuple(sp) == ft.HP_NAMES  # 每個階段同樣七個超參數
        for name, (lo, hi, lg) in sp.items():
            assert lo < hi and (lo > 0 or not lg)
    assert "learning_rate" not in ft.HP_NAMES and ft.FIXED_LR == fm.GBM_PARAMS["learning_rate"] == 0.05  # 學習率固定
    assert fm.GBM_PARAMS["bagging_freq"] == 1


def test_infeasible_cells_are_those_that_cannot_grow_the_leaves():
    assert ft.infeasible({"num_leaves": 127, "min_data_in_leaf": 400}, 40_000)
    assert not ft.infeasible({"num_leaves": 63, "min_data_in_leaf": 200}, 40_000)
    assert not ft.infeasible({"num_leaves": 255, "min_data_in_leaf": 3000}, 3_000_000)


def test_near_locked_trial_lies_inside_every_search_space():
    for s in ft.STAGES_TUNE:
        p = ft.near_locked(s)
        for k, (lo, hi, _) in ft.SPACE[s].items():
            assert lo <= p[k] <= hi, (s, k)


def test_verdict_words_and_interval_containing_zero_is_never_worse():
    f = ft.verdict_word
    assert f({"value": 0.012, "lo": 0.004, "hi": 0.02}, 0.005) == "成功"
    assert f({"value": 0.003, "lo": 0.001, "hi": 0.005}, 0.005) == "未達門檻"
    assert f({"value": -0.01, "lo": -0.02, "hi": -0.001}, 0.005) == "較差"
    assert f({"value": -0.01, "lo": -0.03, "hi": 0.004}, 0.005) == "無法判定"  # 區間含 0 → 不是較差
    assert f({"value": 0.02, "lo": -0.001, "hi": 0.04}, 0.005) == "無法判定"  # 點估計過門檻但下界 ≤ 0
    assert {f({"value": v, "lo": lo, "hi": hi}, 0.01) for v, lo, hi in [(0.02, 0.01, 0.03), (0.005, 0.001, 0.01), (-0.05, -0.08, -0.01), (0.0, -0.01, 0.01)]} == {"成功", "未達門檻", "較差", "無法判定"}


def test_adoption_rule_requires_lower_bound_above_zero_and_gate_tier_ties_go_to_simpler():
    assert ft.adopt_rule({"value": 0.004, "lo": 0.0005, "hi": 0.008})
    assert not ft.adopt_rule({"value": 0.004, "lo": -0.0005, "hi": 0.008})
    assert not ft.adopt_rule({"value": 0.0, "lo": 0.0, "hi": 0.0})
    assert ft.pick_gate_tier({"constant": 0.7, "rule": 0.56, "model": 0.5}) == "model"
    assert ft.pick_gate_tier({"constant": 0.7, "rule": 0.5, "model": 0.5}) == "rule"
    assert ft.pick_gate_tier({"constant": 0.5, "rule": 0.5, "model": 0.5}) == "constant"


def test_paired_rel_sign_and_interval():
    rng = np.random.default_rng(0)
    cl = rng.integers(0, 200, 4000)
    base = rng.exponential(1.0, 4000)
    r = ft.paired_rel(cl, base, base * 0.9, 300)
    assert r["rel"]["value"] == pytest.approx(0.1, abs=1e-9) and r["rel"]["lo"] > 0 and r["gain"]["value"] > 0
    r2 = ft.paired_rel(cl, base, base * 1.1, 300)
    assert r2["rel"]["value"] < 0 and r2["rel"]["hi"] < 0


# ---------------------------------------------------------------------------------------------
# Optuna 研究（合成資料）
# ---------------------------------------------------------------------------------------------


def make_tab_task(n=60_000, seed=0):
    X, y = synth_multiclass(n, 5, 3, seed)
    cl = np.random.default_rng(seed).integers(0, 300, n)
    a, b = np.arange(n) < 50_000, (np.arange(n) >= 50_000) & (np.arange(n) < 55_000)
    c = np.arange(n) >= 55_000
    return ft.TabTask("S2", list("abcde"), 3, X[a], y[a], X[b], y[b], X[c], y[c], cl[b], cl[c])


def test_tab_task_scores_are_floored_probabilities_nll():
    pytest.importorskip("lightgbm")
    t = make_tab_task()
    bst, it = t.fit({})
    ev = t.evaluate(bst, it)
    assert set(ev) == {"A", "B"} and len(ev["A"]) == len(t.yA) and len(ev["B"]) == len(t.yB)
    assert np.isfinite(ev["A"]).all() and (ev["A"] > 0).all()
    assert ev["A"].mean() < np.log(3)  # 比亂猜好


def test_study_runs_prunes_resumes_and_enqueues_near_locked_first(tmp_path):
    pytest.importorskip("lightgbm")
    pytest.importorskip("optuna")
    t = make_tab_task()
    url = ft.sqlite_url(tmp_path / "o.db")
    study = ft.run_study(t, "S2", 8, url)
    assert len(study.trials) == 8
    p0 = study.trials[0].params
    nl = ft.near_locked("S2")
    assert p0["num_leaves"] == nl["num_leaves"] and p0["min_data_in_leaf"] == nl["min_data_in_leaf"] and p0["lambda_l2"] == 10.0
    states = {t_.state.name for t_ in study.trials}
    assert states <= {"COMPLETE", "PRUNED"} and "COMPLETE" in states
    tab = ft.trials_table(study)
    assert len(tab) == 8 and tab[0]["number"] == 0
    # 續跑：預算相同就不再增加；預算增加才補
    again = ft.run_study(t, "S2", 8, url)
    assert len(again.trials) == 8
    more = ft.run_study(t, "S2", 10, url)
    assert len(more.trials) == 10
    imp = ft.importance(more)
    assert imp["n_total"] == 10 and set(imp) >= {"n_complete", "reliable"}


def test_infeasible_trials_are_recorded_as_pruned_and_not_trained(tmp_path, monkeypatch):
    pytest.importorskip("optuna")
    t = make_tab_task()
    t.n_train = 1  # 所有格子都不可行

    def boom(*a, **k):
        raise AssertionError("不可行的格子不該訓練")
    monkeypatch.setattr(t, "fit", boom)
    study = ft.run_study(t, "S2", 5, None)
    assert len(study.trials) == 5 and all(t_.state.name == "PRUNED" and t_.user_attrs.get("infeasible") for t_ in study.trials)


# ---------------------------------------------------------------------------------------------
# B 半沒進任何擬合
# ---------------------------------------------------------------------------------------------


class FakeChoice(ft.ChoiceTask):
    """合成的選項集型任務：每個單位 8 個候選分數，結果在選項集內（或 OTHER）。"""

    def __init__(self, seed=0, n=400):
        rng = np.random.default_rng(seed)
        self.n = n
        self.cand = 8
        self.u = np.repeat(np.arange(n), self.cand)
        self.score = rng.normal(size=n * self.cand)
        self.true_pos = rng.integers(0, self.cand, n)
        self.is_other = rng.random(n) < 0.2
        self.truth = np.zeros(n * self.cand, bool)
        self.truth[(np.arange(n) * self.cand + self.true_pos)[~self.is_other]] = True
        isA = np.arange(n) < n // 2
        week = rng.integers(0, 30, n)
        cat = rng.integers(0, 3, n)
        super().__init__("FAKE", np.arange(n), isA, week, cat, 3, 30, None, rng.integers(0, 50, n))

    def pair_stats(self, bst, it):
        return fj.pair_stats(self.u, self.n, self.truth, self.score, {})


def test_choice_task_b_half_is_calibrated_only_on_a_and_a_is_crossfit():
    t = FakeChoice()
    ev = t.evaluate(None, 0)
    assert len(ev["A"]) == len(t.posA) and len(ev["B"]) == len(t.posB) and np.isfinite(ev["A"]).all() and np.isfinite(ev["B"]).all() and (ev["B"] > 0).all()
    # B 的結果改掉，A 的數字不變（B 沒進校準）
    t2 = FakeChoice()
    flip = t2.posB
    t2.is_other = t2.is_other.copy()
    t2.truth = t2.truth.copy()
    for i in flip[:50]:
        t2.truth[i * t2.cand:(i + 1) * t2.cand] = False  # 把這些 B 單位的結果改成 OTHER
    ev2 = t2.evaluate(None, 0)
    assert np.array_equal(ev["A"], ev2["A"]) and not np.array_equal(ev["B"], ev2["B"])
    # 只算 A
    assert set(t.evaluate(None, 0, ("A",))) == {"A"}


# ---------------------------------------------------------------------------------------------
# 第二步的安全閘
# ---------------------------------------------------------------------------------------------


def run_cli(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["far_joint_tune.py", *argv])
    return ft.main()


def test_test_part_refuses_without_confirmation_with_quick_or_with_empty_tuned(monkeypatch):
    monkeypatch.setattr(ft, "TUNED", {"params": {"S2": {"num_leaves": 9}}, "gate_tier": "rule"})
    for argv in (("--part", "test"), ("--part", "test", "--confirm-final", "--quick"), ("--part", "test", "--quick")):
        with pytest.raises(SystemExit):
            run_cli(monkeypatch, *argv)
    monkeypatch.setattr(ft, "TUNED", {})
    with pytest.raises(SystemExit):
        run_cli(monkeypatch, "--part", "test", "--confirm-final")


def test_test_part_passes_the_gates_then_loads_data(monkeypatch):
    monkeypatch.setattr(ft, "TUNED", {"params": {}, "gate_tier": "constant"})

    class Reached(Exception):
        pass

    def stop(quick):
        raise Reached()
    monkeypatch.setattr(ft, "load_data", stop)
    with pytest.raises(Reached):
        run_cli(monkeypatch, "--part", "test", "--confirm-final")


def test_test_part_writes_temp_then_moves_and_failure_leaves_no_final_file(monkeypatch, tmp_path):
    monkeypatch.setattr(ft, "TUNED", {"params": {}, "gate_tier": "constant"})
    monkeypatch.setattr(ft, "TUNE_DIR", tmp_path / "outputs")
    monkeypatch.setattr(ft, "OUT_TEST", tmp_path / "docs" / "far_joint_tune.json")
    monkeypatch.setattr(ft, "load_data", lambda quick: (None, None))
    monkeypatch.setattr(fj, "peak_memory_gb", lambda: 1.0)
    seen_tmp = []

    def fail(*a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(ft, "part_test_like", fail)
    with pytest.raises(RuntimeError):
        run_cli(monkeypatch, "--part", "test", "--confirm-final")
    assert not ft.OUT_TEST.exists()

    def ok(jd, p1, quick, reps, real_test):
        seen_tmp.append(real_test)
        return {"config": {}, "main": {"x": 1}}
    monkeypatch.setattr(ft, "part_test_like", ok)
    run_cli(monkeypatch, "--part", "test", "--confirm-final")
    assert seen_tmp == [True] and ft.OUT_TEST.exists() and not (ft.TUNE_DIR / "far_joint_tune_test.tmp.json").exists()
    assert json.loads(ft.OUT_TEST.read_text(encoding="utf-8"))["main"]["x"] == 1


def test_rehearse_uses_the_validation_period_without_dh(monkeypatch):
    """rehearse 走第二步的程式路徑，但期間遮罩通過第一步的防護（不含 DH、不含測試期）。"""
    s = Stub()
    captured = {}

    def fake_eval(jd, p1, per, params, tier, reps, with_dh):
        captured.update(per=per, with_dh=with_dh)
        return {}
    monkeypatch.setattr(ft, "eval_joint", fake_eval)
    ft.part_test_like(s, None, True, 10, real_test=False)
    per = captured["per"]
    assert captured["with_dh"] is False
    ft.assert_step1(per, s)
    assert not per.crossfit and np.array_equal(per.cal, per.ev)


def test_tuned_default_is_empty_until_step1_is_frozen_or_has_the_expected_keys():
    if ft.TUNED:
        assert set(ft.TUNED) == {"params", "gate_tier"} and ft.TUNED["gate_tier"] in ("constant", "rule", "model")
        for s, p in ft.TUNED["params"].items():
            assert s in ft.STAGES_TUNE and set(p) <= set(ft.HP_NAMES)


# ---------------------------------------------------------------------------------------------
# 閘的組合、折的彙總、圖
# ---------------------------------------------------------------------------------------------


def test_lp_with_gate_replaces_only_the_gate_term():
    n = 6
    in_cand = np.array([True, True, False, False, False, False])
    lp3_model = np.array([-3.0, -2.5, -1.2, np.nan, np.nan, np.nan])
    gate3 = np.array([np.log(0.8), np.log(0.8), np.log(0.2), np.nan, np.nan, np.nan])
    cond = {"lp": {s: {t: np.full(n, np.nan) for t in fj.TIERS} for s in fj.STAGES[1:]}, "gate3": {"L1": gate3, "model": gate3, "L0": gate3}, "in_cand": in_cand}
    cond["lp"]["S3"]["model"] = lp3_model
    cond["lp"]["S3"]["L1"] = lp3_model.copy()
    cond["lp"]["S3"]["L0"] = lp3_model.copy()
    P = np.array([[0.9, 0.04, 0.01, 0.05], [0.6, 0.1, 0.1, 0.2], [0.5, 0.2, 0.1, 0.2]])
    y = np.array([0, 0, 3, -1, -1, -1])
    gs = {"y": y, "pred_rows": np.array([0, 1, 2]), "P": {"rule": P}}
    out = ft.lp_with_gate(cond, gs, "rule", n)
    assert out["S3"]["model"][0] == pytest.approx(np.log(0.9) + (-3.0 - np.log(0.8)))  # 候選內：換閘、保留候選內
    assert out["S3"]["model"][1] == pytest.approx(np.log(0.6) + (-2.5 - np.log(0.8)))
    assert out["S3"]["model"][2] == pytest.approx(np.log(0.2))  # OTHER：直接是閘給的 OTHER_bond
    assert np.array_equal(out["S3"]["L0"], cond["lp"]["S3"]["L0"], equal_nan=True)  # L0 不動


def fake_fold_arrays(n=600, seed=0, gain=0.05):
    rng = np.random.default_rng(seed)
    a = {"cluster": rng.integers(0, 80, n), "week": rng.integers(0, 13, n)}
    base = rng.exponential(4.0, n)
    a["locked"], a["tuned"], a["rule"], a["L0"] = base, base * (1 - gain), base * 1.1, base * 1.5
    for s in fj.STAGES[1:]:
        a[f"locked_{s}"], a[f"tuned_{s}"], a[f"rule_{s}"] = base / 5, base / 5 * (1 - gain), base / 5 * 1.1
    a["locked_S6"] = np.where(rng.random(n) < 0.1, np.nan, a["locked_S6"])
    a["tuned_S6"], a["rule_S6"] = np.where(np.isnan(a["locked_S6"]), np.nan, a["tuned_S6"]), np.where(np.isnan(a["locked_S6"]), np.nan, a["rule_S6"])
    return a


def test_fold_summary_and_pooling_run_and_report_the_gain():
    arrs = [fake_fold_arrays(seed=i) for i in range(3)]
    row = ft.fold_summary_row(arrs[0], 200)
    assert row["tuned_vs_locked"]["rel"]["value"] == pytest.approx(0.05, abs=1e-9) and row["verdict_tuned_vs_locked"] == "成功"
    assert row["locked_vs_rule"]["rel"]["value"] > 0 and set(row["stages"]) == set(fj.STAGES[1:])
    pooled = ft.pool(arrs, 200)
    assert pooled["folds"] == 3 and pooled["rows"] == 1800 and pooled["tuned_vs_locked"]["rel"]["lo"] > 0


def test_phase6_fold_check_reads_only_the_step1_quarters(tmp_path, monkeypatch):
    p = tmp_path / "far_joint.json"
    p.write_text(json.dumps({"rolling_folds": {"folds": [{"quarter": "2020Q1", "joint": {"model_vs_rule": {"rel": {"value": 0.04}}}}, {"quarter": "2022Q1", "joint": {"model_vs_rule": {"rel": {"value": 0.99}}}}]}}), encoding="utf-8")
    monkeypatch.setattr(ft, "PHASE6_JSON", p)
    chk = ft.phase6_fold_check({"2020Q1": {"locked_vs_rule": {"rel": {"value": 0.0401}}}})
    assert chk["2020Q1"]["phase6"] == 0.04 and chk["2020Q1"]["diff"] == pytest.approx(0.0001)
    assert "2022Q1" not in chk


def fake_cur():
    cur = {}
    for i, s in enumerate(ft.STAGES_TUNE[:5]):
        cur[f"search_{s}"] = {"importance": {"n_complete": 30 + i, "n_total": 60, "reliable": True, "importance": {h: 1 / len(ft.HP_NAMES) + (0.1 if j == i else 0) for j, h in enumerate(ft.HP_NAMES)}},
                              "best": {"adopt": i % 2 == 0, "B_vs_locked": {"rel": {"value": 0.004 * (i - 1), "lo": 0.004 * (i - 1) - 0.003, "hi": 0.004 * (i - 1) + 0.003}}}}
    return cur


def test_heatmap_svg_is_well_formed_self_contained_and_handles_missing_stages():
    svg = ft.heatmap_svg(fake_cur(), ft.STAGES_TUNE, ft.HP_NAMES, ft.STAGE_LABEL)
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    assert "http://" not in svg.replace("http://www.w3.org/2000/svg", "") and "<image" not in svg and "href" not in svg and "<script" not in svg
    assert "完成 30／60" in svg and "未跑" in svg and "採用" in svg
    for h in ft.HP_NAMES:
        assert ft.HP_LABEL[h] in svg
    assert ET.fromstring(ft.heatmap_svg({}, ft.STAGES_TUNE, ft.HP_NAMES, ft.STAGE_LABEL)) is not None  # 全空也能畫

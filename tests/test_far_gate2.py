"""scripts/experiments/far_gate2.py（學習式 OTHER 閘的保護機制）的測試。全部用合成資料與假的 gate_stage，不連網、不訓練 GBM；需要 lightgbm、scikit-learn、scipy（import far_train 會用到）。
涵蓋：四個候選與判定（含 P-learned）、平滑目標的位移（缺類別時有限、目標被重現、不缺類別時等同 shift_fit）、滾動視窗只含已實現的列（把未來的結果改掉，第 t 週的位移與 P-const 不變）、視窗長度與邊界、shift_fit 的滾動包裝（先驗突然改變後平均機率跟上、對基底的常數位移不變）、
P-const 的平滑與每列機率和為 1（與 fj.other_gate、fj.gate_market 對照）、P-mix 機率和為 1、四類機率都 > 0（地板）、列數不足不校正、擬合失敗不校正、
判定規則各分支、DH 與 2022 的斷言（含管線：改掉 DH 的標籤，非 DH 評估列的閘不變；eval_gate_on 沒有 allow_dh 就拒絕）、CLI 防護、SVG 圖。
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")
pytest.importorskip("sklearn")
pytest.importorskip("scipy")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import far_gate2 as g2  # noqa: E402
import far_joint as fj  # noqa: E402
import far_joint_tune as ft  # noqa: E402
import far_panel as fp  # noqa: E402

TS = pd.Timestamp
START = TS("2018-01-01")


def softmax_rows(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


# ---------------------------------------------------------------------------------------------
# 純函式：視窗、P-const、P-roll、P-mix
# ---------------------------------------------------------------------------------------------


def synth_pool(weeks=range(0, 80), per_week=60, seed=0, shift_week=None, p_before=(0.9, 0.04, 0.03, 0.03), p_after=(0.6, 0.15, 0.12, 0.13)):
    """每週 per_week 列；模型的對數機率是固定的 p_before；實際標籤在 shift_week 之後換成 p_after。"""
    rng = np.random.default_rng(seed)
    wk = np.repeat(np.array(list(weeks)), per_week)
    p = np.where((wk >= (shift_week if shift_week is not None else 10**9))[:, None], np.array(p_after), np.array(p_before))
    cum = p.cumsum(1)
    y = (rng.random(len(wk))[:, None] > cum).sum(1).clip(0, 3)
    logp = np.tile(np.log(np.array(p_before)), (len(wk), 1))
    t_end = fp.week_end(wk + 1, START)
    return wk, y, logp, t_end


def test_window_slices_cover_exactly_the_previous_13_origin_weeks():
    wk = np.repeat(np.arange(0, 40), 3)
    lo, hi = g2.window_slices(wk, np.array([20, 5, 0]))
    assert set(wk[lo[0]:hi[0]]) == set(range(7, 20))  # t = 20：原點週 7 到 19，不含 20
    assert set(wk[lo[1]:hi[1]]) == set(range(0, 5))
    assert hi[2] == lo[2]  # t = 0：沒有過去


def test_pool_window_asserts_realized_dates():
    wk, y, logp, t_end = synth_pool(weeks=range(0, 30), per_week=5)
    pool = g2.Pool(wk, y, logp, t_end)
    t = 20
    ok_start = fp.week_start(t + 1, START)[0]  # 第 t 週的目標週開始日
    pool.window(t, t_start_t=ok_start)  # 已實現：目標週結束日 < 開始日
    with pytest.raises(AssertionError):
        pool.window(t, t_start_t=fp.week_start(t, START)[0])  # 開始日往前挪一週：視窗最後一週的結束日不早於它
    # 視窗最後一個原點週 s = t − 1 的目標週結束日正好是第 t 週目標週開始日的前一天
    assert pool.t_end[pool.window(t)].max() + pd.Timedelta(days=1) == ok_start


def test_roll_shift_uses_only_realized_weeks_future_changes_nothing():
    wk, y, logp, t_end = synth_pool(shift_week=40, seed=1)
    t_arr = np.arange(30, 60)
    base = g2.roll_shifts(g2.Pool(wk, y, logp, t_end), t_arr)
    t0 = 45
    y2, logp2 = y.copy(), logp.copy()
    fut = wk >= t0  # 把第 t0 週（含）以後的結果與模型輸出全部改掉
    y2[fut] = (y2[fut] + 1) % 4
    logp2[fut] = np.log(softmax_rows(np.random.default_rng(9).normal(size=(fut.sum(), 4))))
    alt = g2.roll_shifts(g2.Pool(wk, y2, logp2, t_end), t_arr)
    before = t_arr <= t0
    assert np.array_equal(base["b"][before], alt["b"][before]) and np.array_equal(base["counts"][before], alt["counts"][before])
    assert not np.array_equal(base["b"][~before], alt["b"][~before])  # 第 t0 + 1 週以後的視窗看得到被改掉的週
    c0 = g2.const_probs(g2.Pool(wk, y, logp, t_end).counts(t_arr))
    c1 = g2.const_probs(g2.Pool(wk, y2, logp2, t_end).counts(t_arr))
    assert np.array_equal(c0[before], c1[before])


def test_roll_catches_up_after_prior_shift():
    wk, y, logp, t_end = synth_pool(weeks=range(0, 90), per_week=200, shift_week=40, seed=3)
    t_arr = np.arange(30, 75)
    r = g2.roll_shifts(g2.Pool(wk, y, logp, t_end), t_arr)
    assert r["corrected"].all()
    true_after = 1 - 0.6
    p_unc = np.exp(logp[0])
    mean_other_unc = 1 - p_unc[0]  # 未校正：永遠預測 10%
    sel = lambda t: np.flatnonzero(t_arr == t)[0]  # noqa: E731
    # 直接用位移表：第 t 週的預測 = shift_apply(logp, b_t)
    other = np.array([1 - fj.shift_apply(logp[:1], r["b"][i])[0, 0] for i in range(len(t_arr))])
    assert abs(other[sel(35)] - 0.10) < 0.02  # 先驗改變之前：和原本相同
    assert abs(other[sel(40)] - 0.10) < 0.03  # 剛改變：還沒跟上（視窗只有已實現的週）
    assert other[sel(53)] > 0.30  # 13 週後視窗全在新的先驗裡：接近 40%
    assert abs(other[sel(70)] - true_after) < 0.04
    assert abs(other[sel(70)] - true_after) < abs(mean_other_unc - true_after) / 3


def test_roll_is_invariant_to_a_constant_shift_of_the_base_log_probs():
    wk, y, logp, t_end = synth_pool(seed=4)
    t_arr = np.arange(30, 45)
    off = np.array([0.0, 1.3, -0.7, 2.1])
    P1 = g2.apply_roll(logp[:15], np.full(15, 33), t_arr, g2.roll_shifts(g2.Pool(wk, y, logp, t_end), t_arr)["b"])
    P2 = g2.apply_roll(logp[:15] + off, np.full(15, 33), t_arr, g2.roll_shifts(g2.Pool(wk, y, logp + off, t_end), t_arr)["b"])
    assert np.allclose(P1, P2, atol=1e-5)  # 滾動截距吃掉了基底的（例如校準期的）截距，所以對校準的 bug 不敏感


def test_roll_does_not_correct_when_window_has_fewer_than_50_rows(monkeypatch):
    wk, y, logp, t_end = synth_pool(weeks=range(0, 40), per_week=3)  # 視窗 13 週 × 3 = 39 列 < 50
    t_arr = np.arange(20, 30)
    r = g2.roll_shifts(g2.Pool(wk, y, logp, t_end), t_arr)
    assert (r["n"] == 39).all() and not r["corrected"].any() and (r["b"] == 0).all()
    wk, y, logp, t_end = synth_pool(weeks=range(0, 40), per_week=4)  # 52 列 ≥ 50
    r = g2.roll_shifts(g2.Pool(wk, y, logp, t_end), t_arr)
    assert r["corrected"].all()
    r = g2.roll_shifts(g2.Pool(wk, y, logp, t_end), t_arr, min_rows=53)
    assert not r["corrected"].any()


def test_roll_falls_back_to_no_correction_if_the_fit_is_not_finite(monkeypatch):
    wk, y, logp, t_end = synth_pool(per_week=20)
    monkeypatch.setattr(g2, "shift_fit_target", lambda lp, tg: np.array([0.0, np.nan, 0.0, 0.0]))
    r = g2.roll_shifts(g2.Pool(wk, y, logp, t_end), np.arange(30, 33))
    assert r["failed"].all() and not r["corrected"].any() and (r["b"] == 0).all()


def test_roll_shift_is_finite_and_reproduces_the_smoothed_target_when_a_class_is_absent():
    rng = np.random.default_rng(5)
    wk = np.repeat(np.arange(0, 30), 40)
    y = rng.choice(3, size=len(wk), p=[0.9, 0.07, 0.03])  # 第 3 類（OTHER_bond）在視窗內完全沒出現
    logp = np.log(softmax_rows(rng.normal(size=(len(wk), 4))))
    pool = g2.Pool(wk, y, logp)
    r = g2.roll_shifts(pool, np.array([25]))
    assert r["absent"][0] == 1 and r["corrected"][0] and np.isfinite(r["b"]).all()
    assert r["b"][0, 3] > -20  # 舊的 shift_fit 會往負無限跑（冒煙看到 −65）；平滑後的目標讓位移有限
    sl = pool.window(25)
    tgt = g2.smoothed_target(np.bincount(pool.y[sl], minlength=4)[None, :])[0]
    mean_p = fj.shift_apply(pool.logp[sl], r["b"][0]).mean(0)
    assert np.allclose(mean_p, tgt, atol=1e-6) and tgt[3] > 0  # 目標比例被重現
    P = g2.apply_roll(logp[:50], np.full(50, 25), np.array([25]), r["b"])
    g2.check_gate_probs(P)
    assert (P > 0).all() and P.min() >= fj.EPS_FLOOR * (1 - 1e-9)


def test_shift_fit_target_equals_shift_fit_when_no_class_is_absent_and_no_pseudo_counts():
    rng = np.random.default_rng(11)
    n = 3000
    logp = np.log(softmax_rows(rng.normal(size=(n, 4)) * 1.5))
    y = rng.choice(4, size=n, p=[0.6, 0.15, 0.15, 0.1])
    b_old = fj.shift_fit(logp, y)
    b_new = g2.shift_fit_target(logp, np.bincount(y, minlength=4) / n)  # 偽計數 0：目標 = 經驗比例
    assert np.allclose(b_old, b_new, atol=1e-3)
    assert np.allclose(fj.shift_apply(logp, b_new).mean(0), np.bincount(y, minlength=4) / n, atol=1e-8)


def test_smoothed_target_is_the_pre_floor_constant_gate_and_sums_to_one():
    c = np.array([[0, 0, 0, 0], [100, 0, 0, 0], [0, 5, 0, 0], [50, 10, 20, 5]])
    t = g2.smoothed_target(c)
    assert np.allclose(t.sum(1), 1.0) and (t > 0).all()
    assert np.allclose(g2.const_probs(c), fj.floor_mix(t))


def test_apply_roll_requires_the_weeks_to_be_in_the_table():
    with pytest.raises(AssertionError):
        g2.apply_roll(np.zeros((2, 4)), np.array([3, 99]), np.array([3, 4]), np.zeros((2, 4)))


def test_const_probs_match_the_registered_constant_gate_formula():
    rng = np.random.default_rng(6)
    y = rng.choice(4, size=500, p=[0.7, 0.1, 0.15, 0.05])
    q, sh = fj.other_gate(y > 0, y - 1, 3)
    want = fj.floor_mix(np.r_[1.0 - q, q * sh])
    got = g2.const_probs(np.bincount(y, minlength=4)[None, :])[0]
    assert np.allclose(got, want, atol=1e-12)


def test_const_probs_smoothing_and_row_sums():
    c = np.array([[0, 0, 0, 0], [100, 0, 0, 0], [0, 5, 0, 0], [50, 10, 20, 5]])
    P = g2.const_probs(c)
    g2.check_gate_probs(P)
    assert np.allclose(P.sum(1), 1.0) and (P > 0).all()
    assert np.allclose(P[0], fj.floor_mix(np.array([0.5, 0.5 / 3, 0.5 / 3, 0.5 / 3])))  # 沒有任何列：q = 0.5、份額平分
    assert P[1, 1] > 0 and P[2, 3] > 0  # 缺席的類別因為 +0.5 而 > 0


def test_const_counts_match_gate_market_window_and_columns():
    rng = np.random.default_rng(7)
    n, W = 4000, 60
    week = rng.integers(0, W, n)
    is_dh = rng.random(n) < 0.2
    y = np.where(rng.random(n) < 0.6, rng.choice(4, size=n, p=[0.8, 0.08, 0.08, 0.04]), -1)
    jd = SimpleNamespace(week=week, is_dh=is_dh)
    gm = fj.gate_market(jd, y, W)
    m = (y >= 0) & ~is_dh
    pool = g2.Pool(week[m], y[m])
    cnt = pool.counts(np.arange(W))
    tot = cnt.sum(1)
    ok = tot > 0
    assert np.allclose(gm[ok, :3], (cnt[:, 1:] / np.maximum(tot, 1)[:, None])[ok], atol=1e-6)  # 同一個視窗：原點週 t − 13 到 t − 1，非 DH
    assert np.allclose(np.log1p(tot), gm[:, 3], atol=1e-5)


def test_mix_probs_sum_to_one_and_stay_positive():
    rng = np.random.default_rng(8)
    a = fj.floor_mix(softmax_rows(rng.normal(size=(100, 4)) * 3))
    b = g2.const_probs(rng.integers(0, 30, size=(100, 4)))
    m = g2.mix_probs(a, b)
    g2.check_gate_probs(m)
    assert np.allclose(m, 0.5 * a + 0.5 * b)
    assert np.allclose(g2.mix_probs(a, b, 1.0), a)


def test_check_gate_probs_rejects_bad_input():
    good = np.full((3, 4), 0.25)
    g2.check_gate_probs(good)
    for bad in (good * 0.9, np.where(np.eye(3, 4) > 0, 1.0, 0.0), np.full((3, 4), np.nan), good[:, :3]):
        with pytest.raises(AssertionError):
            g2.check_gate_probs(bad)


# ---------------------------------------------------------------------------------------------
# 判定規則
# ---------------------------------------------------------------------------------------------


def st(worst, pooled, lo):
    return {"worst_fold_rel": worst, "pooled_rel": pooled, "vs_rule_lo": lo}


def test_four_candidates_and_learned_seen_is_descriptive_only():
    assert g2.CANDS == ("P-learned", "P-roll", "P-const", "P-mix") and "learned_seen" in g2.REFS
    assert set(g2.TIER_KEY) == set(g2.CANDS) and "learned_seen" not in g2.TIER_KEY.values()
    assert set(g2.ARMS) == {"constant", "rule", "learned_seen", "learned", "p_roll", "p_const", "p_mix"}


def test_decide_none_passes_recommends_rule():
    d = g2.decide({"P-roll": st(-0.01, 0.02, 0.01), "P-const": st(0.0, 0.003, -0.002), "P-mix": st(-0.02, 0.0, -0.01)})
    assert d["recommended"] == "rule" and d["pass_both"] == []
    assert not d["candidates"]["P-roll"]["safe"] and d["candidates"]["P-roll"]["useful"]
    assert d["candidates"]["P-const"]["safe"] and not d["candidates"]["P-const"]["useful"]


def test_decide_picks_the_largest_pooled_gain_among_those_passing_both():
    d = g2.decide({"P-roll": st(-0.001, 0.02, 0.004), "P-const": st(0.0, 0.03, 0.01), "P-mix": st(-0.2, 0.05, 0.02)})  # P-mix 最大但不安全
    assert d["pass_both"] == ["P-roll", "P-const"] and d["recommended"] == "P-const"
    d = g2.decide({"P-roll": st(0.0, 0.04, 0.001), "P-const": st(0.0, 0.03, 0.01), "P-mix": st(0.0, 0.01, 0.01)})
    assert d["recommended"] == "P-roll"


def test_decide_boundaries_safe_inclusive_useful_strict_and_tie_order():
    d = g2.decide({"P-roll": st(-0.005, 0.01, 1e-9)})
    assert d["candidates"]["P-roll"]["safe"] and d["candidates"]["P-roll"]["useful"] and d["recommended"] == "P-roll"
    d = g2.decide({"P-roll": st(-0.005000001, 0.01, 0.1)})
    assert not d["candidates"]["P-roll"]["safe"]
    d = g2.decide({"P-roll": st(0.0, 0.01, 0.0)})
    assert not d["candidates"]["P-roll"]["useful"] and d["recommended"] == "rule"  # 下界 = 0 不算有用
    d = g2.decide({"P-const": st(0.0, 0.02, 0.01), "P-roll": st(0.0, 0.02, 0.01)})
    assert d["recommended"] == "P-roll"  # 平手：照 CANDS 的次序
    d = g2.decide({"P-learned": st(0.0, 0.02, 0.01), "P-roll": st(0.0, 0.02, 0.01), "P-mix": st(0.0, 0.02, 0.01)})
    assert d["recommended"] == "P-learned"
    d = g2.decide({"P-learned": st(-0.065, 0.03, 0.02), "P-roll": st(0.0, 0.02, 0.01)})  # 學習式（正確呼叫）也要過安全規則
    assert d["recommended"] == "P-roll" and not d["candidates"]["P-learned"]["safe"]
    assert "只看方向" in d["cap"]


# ---------------------------------------------------------------------------------------------
# DH 與 2022 的斷言
# ---------------------------------------------------------------------------------------------


class Stub:
    """一個小面板：200 位客戶 × 週 0..254（2018-01 到 2022-11）；20% 的客戶是 DH；每列有 60% 的機率有買進。標籤隨機。"""

    def __init__(self, seed=0, n_cust=200):
        rng = np.random.default_rng(seed)
        W = 255
        self.cid = np.repeat(np.arange(n_cust), W)
        self.week = np.tile(np.arange(W), n_cust)
        self.n = len(self.cid)
        self.t_start = fp.week_start(self.week + 1, START)
        self.t_end = fp.week_end(self.week + 1, START)
        dh_c = rng.random(n_cust) < 0.2
        self.is_dh = dh_c[self.cid]
        self.split1 = fp.window_split(self.week + 1, self.week + 1, fp.Config(), W)
        self.cluster = self.cid % 40
        self.y = np.where(rng.random(self.n) < 0.6, rng.choice(4, size=self.n, p=[0.75, 0.1, 0.1, 0.05]), -1)
        self.R = rng.normal(size=(self.n, 4))  # 假的學習式閘分數（與標籤無關）


def install_fakes(monkeypatch, jd):
    """假的 fj.gate_labels 與 fj.gate_stage：機率只由列決定，與 pred_rows 的組成無關，所以標籤改變時學習式閘不動。"""
    monkeypatch.setattr(fj, "gate_labels", lambda j, p1: (j.y, None))
    calls = []

    def fake_gate_stage(j, p1, per, pred_rows, locked=None):
        calls.append(np.asarray(pred_rows).copy())
        model = fj.floor_mix(softmax_rows(j.R[pred_rows]))
        const = np.tile(fj.floor_mix(np.array([0.8, 0.1, 0.06, 0.04])), (len(pred_rows), 1))
        rule = fj.floor_mix(softmax_rows(j.R[pred_rows] * 0.1))
        return {"P": {"constant": const, "rule": rule, "model": model}, "y": j.y, "pred_rows": pred_rows, "info": {"gbm_rounds": 7, "dropped_model": False, "cal_nll_by_tier": {}}, "best": "model"}
    monkeypatch.setattr(fj, "gate_stage", fake_gate_stage)
    return calls


FOLD = "2020Q4"


def test_assert_rows_ok_blocks_dh_and_2022():
    s = Stub()
    dh = np.flatnonzero(s.is_dh)[:5]
    nd = np.flatnonzero(~s.is_dh)[:5]
    g2.assert_rows_ok(s, nd, "x")
    with pytest.raises(AssertionError, match="DH"):
        g2.assert_rows_ok(s, dh, "x")
    g2.assert_rows_ok(s, dh, "x", allow_dh=True)
    late = np.flatnonzero((~s.is_dh) & (s.t_end > ft.STEP1_END))[:5]
    assert len(late) > 0
    with pytest.raises(AssertionError, match="2022"):
        g2.assert_rows_ok(s, late, "x")
    with pytest.raises(AssertionError, match="2022"):
        g2.assert_rows_ok(s, late, "x", allow_dh=True)  # allow_dh 不放行 2022 年


def test_assert_fit_per_blocks_dh_and_2022_in_fit_masks():
    s = Stub()
    per = ft.period_fold_tune(s, FOLD)
    g2.assert_fit_per(s, per)
    bad_dh = fj.Period("bad", per.train | s.is_dh, per.cal, per.ev, False, ft.STEP1_END)
    with pytest.raises(AssertionError):
        g2.assert_fit_per(s, bad_dh)
    bad_late = fj.Period("bad", per.train, per.cal | (~s.is_dh & (s.t_end > ft.STEP1_END)), per.ev, False, None)
    with pytest.raises(AssertionError):
        g2.assert_fit_per(s, bad_late)


def test_folds_after_2021_are_refused():
    s = Stub()
    with pytest.raises(AssertionError):
        ft.period_fold_tune(s, "2022Q1")
    with pytest.raises(AssertionError):
        g2.main(["--part", "run", "--quick", "--folds", "2022Q1"])


def eval_mask(s, fold=FOLD, dh=False):
    qs, qe = fj.quarter_bounds(fold)
    return (s.t_start >= qs) & (s.t_end <= qe) & (s.is_dh == dh)


def test_fold_gates_pool_and_fit_never_see_dh_changing_dh_labels_changes_nothing(monkeypatch):
    s = Stub(seed=1)
    calls = install_fakes(monkeypatch, s)
    a = g2.fold_gates(s, None, FOLD, eval_mask(s), with_seen=False)
    for P in a["P"].values():
        g2.check_gate_probs(P)
    s2 = Stub(seed=1)
    install_fakes(monkeypatch, s2)
    rng = np.random.default_rng(0)
    s2.y[s2.is_dh] = np.where(rng.random(s2.is_dh.sum()) < 0.9, rng.integers(0, 4, s2.is_dh.sum()), -1)  # 把 DH 的標籤全部改掉
    b = g2.fold_gates(s2, None, FOLD, eval_mask(s2), with_seen=False)
    for k in a["P"]:
        assert np.array_equal(a["P"][k], b["P"][k]), k
    assert not s.is_dh[calls[0]].any()  # 預測列（含校準列、視窗列）沒有 DH


def test_fold_gates_future_labels_do_not_change_earlier_weeks(monkeypatch):
    s = Stub(seed=2)
    install_fakes(monkeypatch, s)
    a = g2.fold_gates(s, None, FOLD, eval_mask(s), with_seen=False)
    t0 = int(np.unique(s.week[a["rows"]])[6])
    s2 = Stub(seed=2)
    install_fakes(monkeypatch, s2)
    s2.y[s2.week >= t0] = np.where(s2.y[s2.week >= t0] >= 0, (s2.y[s2.week >= t0] + 1) % 4, -1)
    b = g2.fold_gates(s2, None, FOLD, eval_mask(s2), with_seen=False)
    early = s.week[a["rows"]] <= t0
    for k in ("p_const", "p_roll", "p_mix"):
        assert np.array_equal(a["P"][k][early], b["P"][k][early]), k
        assert not np.array_equal(a["P"][k][~early], b["P"][k][~early]), k
    assert np.array_equal(a["P"]["learned"], b["P"]["learned"])


def test_fold_gates_all_tiers_valid_and_window_diag_present(monkeypatch):
    s = Stub(seed=3)
    install_fakes(monkeypatch, s)
    g = g2.fold_gates(s, None, FOLD, eval_mask(s), with_seen=True)
    assert set(g["P"]) == {"constant", "rule", "learned", "learned_seen", "p_roll", "p_const", "p_mix"}
    for k, P in g["P"].items():
        assert P.shape == (len(g["rows"]), 4)
        g2.check_gate_probs(P)
    d = g["diag"]
    assert d["corrected"].all() and (d["window_n"] >= g2.MIN_ROWS).all() and d["b"].shape == (len(d["weeks"]), 4)
    assert not (s.is_dh[g["rows"]]).any()


def test_eval_gate_on_requires_allow_dh_and_uses_only_non_dh_windows(monkeypatch):
    s = Stub(seed=4)
    install_fakes(monkeypatch, s)
    dh_mask = eval_mask(s, dh=True)
    with pytest.raises(AssertionError, match="DH"):
        g2.eval_gate_on(s, None, FOLD, "p_roll", dh_mask)
    with pytest.raises(AssertionError, match="DH"):
        g2.eval_gate_on(s, None, FOLD, "p_const", dh_mask | eval_mask(s))  # 只要混了一列 DH 就拒絕
    out = g2.eval_gate_on(s, None, FOLD, "p_roll", dh_mask, allow_dh=True)
    assert s.is_dh[out["rows"]].all() and out["P"].shape == (len(out["rows"]), 4) and np.isfinite(out["gate_nll"]).all()
    # DH 評估列的 P-const／P-roll 只取決於非 DH 的已實現列：改掉 DH 的標籤，DH 列的閘不變（它們自己的標籤只進 gate_nll）
    s2 = Stub(seed=4)
    install_fakes(monkeypatch, s2)
    dh_rows = s2.is_dh & (s2.y >= 0)
    s2.y[dh_rows] = (s2.y[dh_rows] + 1) % 4
    out2 = g2.eval_gate_on(s2, None, FOLD, "p_roll", eval_mask(s2, dh=True), allow_dh=True)
    assert np.array_equal(out["P"], out2["P"]) and not np.array_equal(out["y"], out2["y"])
    # 評估列必須在測試季內；2022 年的列直接拒絕
    with pytest.raises(AssertionError):
        g2.eval_gate_on(s, None, FOLD, "p_roll", eval_mask(s, fold="2021Q4"))
    with pytest.raises(ValueError):
        g2.eval_gate_on(s, None, FOLD, "nope", eval_mask(s))
    late = (~s.is_dh) & (s.t_end > ft.STEP1_END)
    with pytest.raises(AssertionError):
        g2.eval_gate_on(s, None, FOLD, "p_roll", late)


# ---------------------------------------------------------------------------------------------
# CLI 與圖
# ---------------------------------------------------------------------------------------------


def test_summarize_reports_learned_correct_vs_seen_and_a_decision_over_four_candidates():
    rng = np.random.default_rng(12)
    res = {}
    for q in ("2020Q1", "2020Q2", "2021Q1"):
        n = 400
        base = rng.gamma(3, 1.0, n)
        nll = {k: base + rng.normal(0, 0.05, n) for k in g2.ARMS}
        nll["rule"] = base - 0.1
        nll["learned"] = base - 0.2
        nll["learned_seen"] = base + 0.3
        res[q] = {"cluster": rng.integers(0, 50, n), "base_nll": base, "nll": nll, "info": {}}
    out = g2.summarize(res, 100)
    assert set(out["decision"]["candidates"]) == set(g2.CANDS)
    assert out["decision"]["candidates"]["P-learned"]["useful"] and out["decision"]["candidates"]["P-learned"]["safe"]
    assert out["decision"]["recommended"] == "P-learned"
    for q in res:
        assert out["per_fold"][q]["correct_vs_seen"]["rel"]["value"] > 0  # 正確呼叫比錯誤呼叫好（這份合成資料裡）
    assert out["pooled"]["all"]["correct_vs_seen"]["rel"]["lo"] > 0 and "y2020" in out["pooled"] and "y2021" in out["pooled"]


def test_cli_guards():
    with pytest.raises(SystemExit):
        g2.main(["--part", "smoke"])  # smoke 只能搭配 --quick
    with pytest.raises(SystemExit):
        g2.main(["--part", "run"])  # 完整資料需要 --registered


def synth_result():
    tr = []
    for fold, base in (("2020Q1", 0.2), ("2020Q2", 0.05)):
        for w in range(13):
            tr.append({"fold": fold, "week": w, "n": 100, "actual": base + 0.01 * w, "constant": 0.15, "rule": 0.12, "learned": base * 2, "learned_seen": base, "p_roll": base + 0.005 * w, "p_const": 0.1, "p_mix": 0.12})
    return {"tracking": tr}


def test_tracking_svg_is_self_contained_narrow_and_has_each_series():
    svg = g2.tracking_svg(synth_result())
    root = ET.fromstring(svg)
    assert int(root.get("width")) <= 950
    assert svg.count("<polyline") == 5 and "P-roll" in svg and "2020Q2" in svg
    assert "http://" not in svg.replace("http://www.w3.org/2000/svg", "")  # 純 SVG，沒有外部資源
    assert "<script" not in svg and "<image" not in svg


def test_figures_part_reads_only_the_result_json(tmp_path, monkeypatch):
    import json

    src = tmp_path / "far_gate2.json"
    src.write_text(json.dumps(synth_result()), encoding="utf-8")
    monkeypatch.setattr(g2, "OUT_JSON", src)
    monkeypatch.setattr(g2, "FIG_DIR", tmp_path / "fig")
    assert g2.main(["--part", "figures"]) == 0
    assert (tmp_path / "fig" / "tracking.svg").exists()

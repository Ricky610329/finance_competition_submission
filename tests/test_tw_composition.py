"""台灣客群組成加權的測試（合成資料，不打網路）。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import tw_composition as tcomp  # noqa: E402
import tw_crash_2024 as tc  # noqa: E402


def test_mass_uniform_within_band():
    b = [(0, 9, 10.0), (10, 19, 20.0)]
    assert tcomp.mass(b, 0, 19) == pytest.approx(30.0)
    assert tcomp.mass(b, 5, 14) == pytest.approx(5.0 + 10.0)
    assert tcomp.mass(b, 50, 60) == 0.0


@pytest.mark.parametrize("base", ["A_account_2024-03", "B_wholeshare_le30", "C_etf_2025-12"])
def test_age_bands_normalised(base):
    b = tcomp.age_bands(base)
    assert tcomp.mass(b, 0, 100) == pytest.approx(1.0)


def test_base_b_le30_share():
    assert tcomp.mass(tcomp.age_bands("B_wholeshare_le30"), 0, 30) == pytest.approx(tcomp.B_LE30_SHARE)


def test_weights_sum_to_one_and_positive_across_grid():
    sc = tcomp.scenarios()
    assert len(sc) == 27
    for v in sc.values():
        w = v["weights"]
        assert sum(w.values()) == pytest.approx(1.0)
        assert all(x > 0 for x in w.values())
        assert set(w) == set(tcomp.SEGMENTS)


def test_overlay_shares_order_and_values():
    o = tcomp.overlay_shares()
    assert o["dca_low"] < o["dca_central"] < o["dca_high"]
    assert o["social_low"] < o["social_central"] < o["social_high"]
    assert o["dca_central"] == pytest.approx(0.1127, abs=1e-3)
    assert o["social_low"] == pytest.approx(126_401 / 4_246_050)


def test_more_social_share_raises_social_weight():
    lo = tcomp.compute_weights("A_account_2024-03", 0.11, 0.03)
    hi = tcomp.compute_weights("A_account_2024-03", 0.11, 0.15)
    assert hi["social_short"] > lo["social_short"]
    assert hi["young_growth"] < lo["young_growth"]


def test_negative_weight_raises():
    with pytest.raises(ValueError):
        tcomp.compute_weights("A_account_2024-03", 0.5, 0.5)


def _seg_sums(net_by_seg: dict[str, float]) -> dict[str, np.ndarray]:
    out = {}
    for s in tcomp.SEGMENTS:
        row = dict.fromkeys(tc.SUM_COLS, 0.0)
        row.update(pre_n=4.0, pre_any=4.0, pre_ad=40.0, crash_n=2.0, crash_any=2.0, crash_ad=4.0, crash_net=net_by_seg[s],
                   nav_base=100.0, sh_base=10.0, sh_reb=10.0)
        out[s] = np.array([[row[c] for c in tc.SUM_COLS]] * 2)  # 2 位人格，各 2 個代理人天
    return out


def test_equal_weights_matches_pooled_when_segments_identical():
    ss = _seg_sums(dict.fromkeys(tcomp.SEGMENTS, 5.0))
    eq = {s: 0.2 for s in tcomp.SEGMENTS}
    m = tcomp.weighted_metrics(ss, eq)
    pooled = tcomp.pooled_as_run(ss)
    assert m["S2_net_over_nav"] == pytest.approx(pooled["S2_net_over_nav"])
    assert m["S1_count_ratio"] == pytest.approx(pooled["S1_count_ratio"])


def test_weighted_s2_follows_weights():
    net = {"young_growth": -10.0, "mid_dividend": 10.0, "pre_retire": 0.0, "salary_dca": 0.0, "social_short": 0.0}
    ss = _seg_sums(net)
    w_buy = {"young_growth": 0.0, "mid_dividend": 1.0, "pre_retire": 0.0, "salary_dca": 0.0, "social_short": 0.0}
    w_sell = {**w_buy, "young_growth": 1.0, "mid_dividend": 0.0}
    assert tcomp.weighted_metrics(ss, w_buy)["S2_net_over_nav"] > 0
    assert tcomp.weighted_metrics(ss, w_sell)["S2_net_over_nav"] < 0


def test_dollar_weighted_equals_pooled_with_agent_share_weights():
    """人數權重等於各群代理人數比例時，金額加權的 S2 就是原跑法的合併值。"""
    ss = _seg_sums({"young_growth": -4.0, "mid_dividend": 3.0, "pre_retire": -8.0, "salary_dca": 2.0, "social_short": -20.0})
    w = {s: 0.2 for s in tcomp.SEGMENTS}
    assert tcomp.weighted_metrics(ss, w)["S2_dollar_weighted"] == pytest.approx(tcomp.pooled_as_run(ss)["S2_net_over_nav"])


def test_bootstrap_is_deterministic_and_shared_across_weights():
    ss = _seg_sums({"young_growth": -4.0, "mid_dividend": 3.0, "pre_retire": -8.0, "salary_dca": 2.0, "social_short": -20.0})
    wts = {"a": {s: 0.2 for s in tcomp.SEGMENTS}, "b": {"young_growth": 1.0, "mid_dividend": 0.0, "pre_retire": 0.0, "salary_dca": 0.0, "social_short": 0.0}}
    r1 = tcomp.bootstrap_weighted(ss, wts, 50, seed=1)
    r2 = tcomp.bootstrap_weighted(ss, wts, 50, seed=1)
    assert r1["draws"]["a"]["S2_net_over_nav"] == r2["draws"]["a"]["S2_net_over_nav"]
    lo, hi = tcomp.ci(r1["draws"]["a"]["S2_net_over_nav"])
    assert lo <= hi


def test_simplex_and_breakeven():
    ss = _seg_sums({"young_growth": 1.0, "mid_dividend": 2.0, "pre_retire": -3.0, "salary_dca": 2.0, "social_short": -10.0})
    sx = tcomp.simplex_flip(ss, step=0.25)
    assert sx["n_weightings"] == 70  # 5 群、4 格：C(8, 4)
    assert 0 < sx["share_net_sell"] < 1
    w0 = {s: 0.2 for s in tcomp.SEGMENTS}
    be = tcomp.breakeven(ss, w0)
    y = be["pre_retire_weight_flip_when_social0"]
    s2 = sx["segment_S2"]
    assert 0 < y < 1
    # 社群 = 0、屆退 = y、其餘三群按中心比例：S2 應為 0
    assert y * s2["pre_retire"] + (1 - y) * be["others_avg_S2"] == pytest.approx(0.0, abs=1e-12)

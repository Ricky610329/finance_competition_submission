"""scripts/experiments/segments.py 的純函式（不讀 run、不呼叫 API）。"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "experiments" / "segments.py"
_spec = importlib.util.spec_from_file_location("segments_script", _PATH)
seg = importlib.util.module_from_spec(_spec)
sys.modules["segments_script"] = seg
_spec.loader.exec_module(seg)


def test_weighted_corr_basic_and_degenerate():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert seg.weighted_corr(x, 2 * x + 1) == pytest.approx(1.0)
    assert seg.weighted_corr(x, -x) == pytest.approx(-1.0)
    assert np.isnan(seg.weighted_corr(x, np.ones(4)))
    assert np.isnan(seg.weighted_corr([1.0, 2.0], [1.0, 2.0]))  # 少於 3 個點
    # 權重為 0 的點不影響結果
    assert seg.weighted_corr([1, 2, 3, 100], [1, 2, 3, -50], [1, 1, 1, 0]) == pytest.approx(1.0)


def test_shift_metrics_perfect_flat_and_overshoot():
    total = np.array([50.0, 50.0])
    real = np.array([[60.0, 40.0], [40.0, 60.0]])
    perfect = seg.shift_metrics(real, real, total, total, [10, 10])
    assert perfect["corr"] == pytest.approx(1.0) and perfect["err"] == pytest.approx(0.0) and perfect["skill"] == pytest.approx(1.0)
    flat = seg.shift_metrics(real, np.tile(total, (2, 1)), total, total, [10, 10])
    assert flat["skill"] == pytest.approx(0.0) and flat["err"] == pytest.approx(flat["flat"]) and flat["amp"] == pytest.approx(0.0)
    over = seg.shift_metrics(real, np.array([[70.0, 30.0], [30.0, 70.0]]), total, total, [10, 10])
    assert over["corr"] == pytest.approx(1.0) and over["skill"] == pytest.approx(0.0) and over["amp"] == pytest.approx(2.0)


def test_shift_metrics_weights_by_group_size():
    total = np.array([50.0, 50.0])
    real = np.array([[60.0, 40.0], [50.0, 50.0]])
    sim = np.array([[60.0, 40.0], [60.0, 40.0]])  # 第二組錯 10 個百分點
    heavy = seg.shift_metrics(real, sim, total, total, [1, 99])
    light = seg.shift_metrics(real, sim, total, total, [99, 1])
    assert heavy["err"] > light["err"]


def test_standardized_ols_recovers_coefficients():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 3))
    y = 2 * X[:, 0] - 1 * X[:, 1] + 0.0 * X[:, 2] + rng.normal(scale=0.1, size=500)
    beta, r2 = seg.standardized_ols(X, y)
    assert beta[0] > 0.8 and beta[1] < -0.3 and abs(beta[2]) < 0.05
    assert r2 > 0.98
    X2 = np.column_stack([X, np.ones(500)])  # 常數欄位 → 係數 0，不會 NaN
    assert np.isfinite(seg.standardized_ols(X2, y)[0]).all()
    boots = seg.bootstrap_ols(X, y, reps=50, seed=1)
    assert boots.shape == (50, 3) and (boots[:, 0] > 0).all()


def test_boot_diff_and_quantiles():
    y = np.array([1.0] * 50 + [0.0] * 50)
    mask = np.array([True] * 50 + [False] * 50)
    d, lo, hi = seg.boot_diff(y, mask, reps=100)
    assert d == pytest.approx(1.0) and lo == pytest.approx(1.0) and hi == pytest.approx(1.0)
    q = seg.quantile_summary([0.05, 0.1, 0.5, 0.6, 0.9], low=0.05, high=0.5)
    assert q["p50"] == pytest.approx(0.5) and q["share_below_low"] == 0.0 and q["share_at_or_below_low"] == pytest.approx(0.2)
    assert q["share_above_high"] == pytest.approx(0.4)


def test_bimodality_and_eta_squared():
    rng = np.random.default_rng(0)
    two = np.concatenate([rng.normal(0, 0.1, 200), rng.normal(5, 0.1, 200)])
    one = rng.normal(0, 1, 400)
    assert seg.bimodality_coefficient(two) > 0.555 > seg.bimodality_coefficient(one)
    assert np.isnan(seg.bimodality_coefficient([1.0, 1.0, 1.0, 1.0]))
    assert seg.eta_squared([1, 1, 5, 5], ["a", "a", "b", "b"]) == pytest.approx(1.0)
    assert seg.eta_squared([1, 5, 1, 5], ["a", "a", "b", "b"]) == pytest.approx(0.0)


def test_kmeans_silhouette_and_ari():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 0.2, (40, 2)), rng.normal(5, 0.2, (40, 2))])
    truth = np.array([0] * 40 + [1] * 40)
    labels, centers, inertia = seg.kmeans(X, 2, n_init=5, seed=0)
    assert seg.adjusted_rand(truth, labels) == pytest.approx(1.0)  # 標籤順序無關
    assert seg.silhouette(X, labels) > 0.9
    assert seg.silhouette(X, seg.kmeans(X, 4, n_init=5, seed=0)[0]) < seg.silhouette(X, labels)
    assert (seg.assign(X, centers) == labels).all()
    assert inertia < 20
    assert seg.adjusted_rand([0, 0, 1, 1], [0, 1, 0, 1]) <= 0.0


def test_verdict_rule():
    assert seg.verdict_of(0.7, 0.2) == "可信"
    assert seg.verdict_of(0.7, -0.1) == "只看方向"
    assert seg.verdict_of(0.1, 0.3) == "不可信"

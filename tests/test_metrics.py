import math

import pytest

from analysis.metrics import (
    counts,
    effective_options,
    js_divergence,
    normalize,
    ordinal_sd,
    sd_ratio,
    simbench_score,
    tvd,
    wasserstein1,
)

ORDER = ["a", "b", "c"]


def test_normalize_and_counts():
    assert normalize({"a": 1, "b": 3}) == {"a": 0.25, "b": 0.75}
    assert counts(["a", "a", "c"], ORDER) == {"a": 2.0, "b": 0.0, "c": 1.0}
    with pytest.raises(ValueError):
        normalize({"a": 0})


def test_tvd_hand_computed():
    assert tvd({"a": 1}, {"a": 1}) == 0
    assert tvd({"a": 1}, {"b": 1}) == 1
    # p=(.5,.5,0) q=(.2,.3,.5) → ½(.3+.2+.5) = .5
    assert tvd({"a": 50, "b": 50}, {"a": 20, "b": 30, "c": 50}) == pytest.approx(0.5)


def test_js_bounds():
    assert js_divergence({"a": 1}, {"a": 1}) == pytest.approx(0)
    assert js_divergence({"a": 1}, {"b": 1}) == pytest.approx(1)


def test_wasserstein1_ordinal():
    # 全部在 a vs 全部在 c：距離 2 個間距
    assert wasserstein1({"a": 1}, {"c": 1}, ORDER) == pytest.approx(2)
    assert wasserstein1({"a": 1}, {"b": 1}, ORDER) == pytest.approx(1)


def test_simbench_score():
    real = {"a": 0.7, "b": 0.2, "c": 0.1}
    assert simbench_score(real, real, ORDER) == pytest.approx(100)
    uniform = {o: 1 for o in ORDER}
    assert simbench_score(real, uniform, ORDER) == pytest.approx(0)
    assert simbench_score(real, {"c": 1}, ORDER) < 0
    assert math.isnan(simbench_score(uniform, real, ORDER))


def test_dispersion():
    assert effective_options({"a": 1}) == pytest.approx(1)
    assert effective_options({o: 1 for o in ORDER}) == pytest.approx(3)
    assert ordinal_sd({"a": 1, "c": 1}, ORDER) == pytest.approx(1)
    # 「不知道」不在 order 內，不影響 SD
    assert ordinal_sd({"a": 1, "c": 1, "不知道": 5}, ORDER) == pytest.approx(1)
    assert sd_ratio({"a": 1, "c": 1}, {"b": 1}, ORDER) == pytest.approx(0)
    # 全部答「不知道」時沒有可計算的 SD
    assert math.isnan(ordinal_sd({"不知道": 3}, ORDER))

import numpy as np

from survey.bootstrap import RunMatrix
from survey.indicators import Indicator, Question
from survey.phenomena import Phenomenon, simulated_effect, verdict


def _ind(iid: str) -> Indicator:
    q = Question(key="choice", text="t", options=("確定方案", "冒險方案"), ask_options=("確定方案", "冒險方案"))
    return Indicator(iid, iid, "behavioral_econ", {}, {}, (q,), (), "", None)


def test_share_diff_paired_effect():
    ids = [f"P{i:04d}" for i in range(1, 101)]
    gain = RunMatrix(ids, {"choice": np.tile([0.7, 0.3], (100, 1))}, {})
    loss = RunMatrix(ids, {"choice": np.tile([0.3, 0.7], (100, 1))}, {})
    phen = Phenomenon("f", "框架", "framing", ("g", "l"),
                      {"type": "share_diff", "question": "choice", "option": "確定方案", "a": "g", "b": "l"}, {}, "")
    sim = simulated_effect(phen, {"g": gain, "l": loss}, {"g": _ind("g"), "l": _ind("l")}, reps=200)
    assert abs(sim["value"] + 0.4) < 1e-9
    assert sim["lo"] - 1e-9 <= -0.4 <= sim["hi"] + 1e-9
    assert verdict(sim, -0.4).startswith("✓")
    assert verdict(sim, 0.3) == "✗ 方向相反"


def test_mean_diff_and_no_effect():
    ids = [f"P{i:04d}" for i in range(1, 51)]
    rng = np.random.default_rng(0)
    a = RunMatrix(ids, {"choice": rng.dirichlet([1, 1], 50)}, {})
    phen = Phenomenon("m", "m", "anchoring", ("a", "b"),
                      {"type": "mean_diff", "question": "choice", "a": "a", "b": "b"}, {}, "")
    sim = simulated_effect(phen, {"a": a, "b": a}, {"a": _ind("a"), "b": _ind("b")}, reps=100)
    assert abs(sim["value"]) < 1e-12
    assert verdict(sim, 0.2) == "✗ 模擬沒有出現效果"


def test_share_verdict_compares_levels():
    sim = {"value": 0.22, "lo": 0.20, "hi": 0.24}
    assert verdict(sim, 0.41, "share") == "比例偏低 19 個百分點"
    assert verdict(sim, 0.21, "share") == "✓ 比例吻合"

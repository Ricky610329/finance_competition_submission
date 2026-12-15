"""scripts/experiments/survey_baselines.py：熵、技巧、分層、等效樣本數、人格雜訊、判定句與安全檢查（合成資料，不讀真實分布、不呼叫 API）。"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("survey_baselines_script", ROOT / "scripts" / "experiments" / "survey_baselines.py")
sb = importlib.util.module_from_spec(_spec)
sys.modules["survey_baselines_script"] = sb
_spec.loader.exec_module(sb)


# ---- 熵 ----------------------------------------------------------------------------

def test_norm_entropy_bounds_and_scale() -> None:
    assert sb.norm_entropy([1, 1, 1, 1, 1]) == pytest.approx(1.0)
    assert sb.norm_entropy([50, 50]) == pytest.approx(1.0)
    assert sb.norm_entropy([100, 0, 0]) == pytest.approx(0.0)
    assert sb.norm_entropy([20, 30, 50]) == pytest.approx(sb.norm_entropy([0.2, 0.3, 0.5]))  # 與單位無關


def test_norm_entropy_known_value_and_zero_options_count_in_k() -> None:
    expected = (-(0.5 * math.log(0.5) + 2 * 0.25 * math.log(0.25))) / math.log(3)
    assert sb.norm_entropy([0.5, 0.25, 0.25]) == pytest.approx(expected)
    # 選項數 k 含機率為 0 的選項：[50, 50, 0] 的熵是 ln2 / ln3，不是 1
    assert sb.norm_entropy([50, 50, 0]) == pytest.approx(math.log(2) / math.log(3))
    assert math.isnan(sb.norm_entropy([1.0]))
    with pytest.raises(ValueError):
        sb.norm_entropy([0, 0])


# ---- TVD、技巧 ----------------------------------------------------------------------

def test_tvd_and_uniform_tvd() -> None:
    assert sb.tvd_p([70, 30], [60, 40]) == pytest.approx(0.1)
    assert sb.uniform_tvd([70, 30]) == pytest.approx(0.2)
    assert sb.uniform_tvd([25, 25, 25, 25]) == pytest.approx(0.0)


def test_skill_values() -> None:
    real = [70.0, 20.0, 10.0]
    assert sb.skill(sb.tvd_p(real, real), sb.uniform_tvd(real)) == pytest.approx(1.0)  # 完全吻合
    assert sb.skill(sb.uniform_tvd(real), sb.uniform_tvd(real)) == pytest.approx(0.0)  # 和亂猜一樣
    assert sb.skill(0.3, 0.2) == pytest.approx(-0.5)  # 比亂猜差
    assert math.isnan(sb.skill(0.1, 0.0))  # 真實分布就是均勻：基準為 0，不定義


def test_skill_agrees_with_simbench_score_in_analysis_metrics() -> None:
    from analysis.metrics import simbench_score
    real, sim = {"a": 55.0, "b": 30.0, "c": 15.0}, {"a": 40.0, "b": 35.0, "c": 25.0}
    ours = sb.skill(sb.tvd_p(list(real.values()), list(sim.values())), sb.uniform_tvd(list(real.values())))
    assert 100 * ours == pytest.approx(simbench_score(real, sim, list(real)))


def test_ratio_skill_is_stable_when_one_item_is_nearly_uniform() -> None:
    sims, unis = [0.10, 0.10], [0.20, 0.001]
    assert sb.skill(sims[1], unis[1]) < -50  # 單題的技巧爆掉
    assert sb.ratio_skill(sims, unis) == pytest.approx(1 - 0.10 / 0.1005)  # 比值版不會


# ---- 分層 ---------------------------------------------------------------------------

def test_tertiles_26_split_9_9_8_and_order() -> None:
    ent = {f"i{k:02d}": k / 100 for k in range(26)}
    labels = sb.assign_tertiles(ent)
    counts = {s: sum(v == s for v in labels.values()) for s in sb.STRATA}
    assert counts == {"low": 9, "mid": 9, "high": 8}
    assert all(labels[f"i{k:02d}"] == "low" for k in range(9))
    assert all(labels[f"i{k:02d}"] == "high" for k in range(18, 26))


def test_tertiles_tie_break_by_id_and_small_n() -> None:
    labels = sb.assign_tertiles({"b": 0.5, "a": 0.5, "c": 0.5, "d": 0.9, "e": 0.1, "f": 0.7, "g": 0.2})
    assert sum(v == "low" for v in labels.values()) == 3 and sum(v == "mid" for v in labels.values()) == 2
    assert labels["e"] == "low" and labels["g"] == "low" and labels["a"] == "low"  # 0.1、0.2、同熵 0.5 中 id 最小
    assert labels["d"] == "high"


def test_tertiles_ignore_values_other_than_rank() -> None:
    a = sb.assign_tertiles({"x": 0.1, "y": 0.2, "z": 0.3})
    b = sb.assign_tertiles({"x": 0.001, "y": 0.5, "z": 0.99})
    assert a == b == {"x": "low", "y": "mid", "z": "high"}


# ---- 題目、題組、層的彙總 ------------------------------------------------------------

def test_question_record_hand_computed() -> None:
    rec = sb.question_record("q", [70, 30], [60, 40])
    assert rec["tvd_sim"] == pytest.approx(0.1) and rec["tvd_uniform"] == pytest.approx(0.2)
    assert rec["abs_err_sum_pp"] == pytest.approx(20.0)  # |60−70| + |40−30|
    assert rec["uniform_abs_err_sum_pp"] == pytest.approx(40.0)  # |50−70| + |50−30|
    assert rec["tvd_sim_to_uniform"] == pytest.approx(0.1)
    assert rec["entropy_real"] > rec["entropy_sim"] or rec["entropy_real"] < rec["entropy_sim"]


def test_item_and_stratum_stats_pool_options_like_the_headline() -> None:
    # 題組 A：兩題（2 選項、3 選項）；題組 B：一題（2 選項）
    a = sb.item_summary([sb.question_record("q1", [70, 30], [60, 40]), sb.question_record("q2", [50, 30, 20], [40, 30, 30])])
    b = sb.item_summary([sb.question_record("q1", [90, 10], [70, 30])])
    assert a["n_options"] == 5 and b["n_options"] == 2
    s = sb.stratum_stats([a, b])
    assert s["options"] == 7
    # 平均絕對誤差 = 所有選項的 |差| 合計 / 選項數（每個選項各算一次，二選一的兩個選項各算）
    assert s["mae_sim_pp"] == pytest.approx((20 + 20 + 40) / 7)
    assert s["tvd_sim"] == pytest.approx(np.mean([a["tvd_sim"], b["tvd_sim"]]))  # 題組 TVD 的平均（和 README 總表同定義）
    assert s["skill_ratio"] == pytest.approx(1 - s["tvd_sim"] / s["tvd_uniform"])


# ---- 等效樣本數 ----------------------------------------------------------------------

def test_expected_tvd_exact_matches_brute_force_binomial_sum() -> None:
    p = np.array([0.5, 0.3, 0.2])
    for n in (1, 2, 7, 25, 120):
        k = np.arange(n + 1)
        brute = 0.5 * sum((binom.pmf(k, n, pi) * np.abs(k / n - pi)).sum() for pi in p)
        assert sb.expected_tvd_exact(p, n) == pytest.approx(brute, rel=1e-9)


def test_expected_tvd_exact_n_equals_1_closed_form() -> None:
    p = np.array([0.6, 0.3, 0.1])
    assert sb.expected_tvd_exact(p, 1) == pytest.approx(float((p * (1 - p)).sum()))  # 一個人 → TVD = 1 − p_他選的那項


def test_expected_tvd_mc_agrees_with_exact() -> None:
    p = np.array([0.45, 0.35, 0.15, 0.05])
    for n in (10, 80, 500):
        mc = sb.expected_tvd_mc(p, n, 20000, np.random.default_rng(1))
        assert mc == pytest.approx(sb.expected_tvd_exact(p, n), rel=0.03)


def test_expected_tvd_decreases_with_n_roughly_like_inverse_sqrt() -> None:
    p = [0.5, 0.3, 0.2]
    ratio = sb.expected_tvd_exact(p, 100) / sb.expected_tvd_exact(p, 400)
    assert ratio == pytest.approx(2.0, rel=0.08)


@pytest.mark.parametrize("n0", [8, 40, 250, 1500])
def test_equivalent_n_recovers_known_n(n0: int) -> None:
    ps = [[0.5, 0.3, 0.2], [0.8, 0.2]]
    target = float(np.mean([sb.expected_tvd_exact(p, n0) for p in ps]))
    res = sb.equivalent_n(ps, target, reps=6000, seed=3)
    assert res["censored"] is None
    assert res["n_star"] == pytest.approx(n0, rel=0.12)


def test_equivalent_n_is_deterministic_and_censors_at_bounds() -> None:
    ps = [[0.5, 0.5]]
    assert sb.equivalent_n(ps, 0.05, reps=500, seed=9) == sb.equivalent_n(ps, 0.05, reps=500, seed=9)
    worse_than_one_person = sb.equivalent_n(ps, 0.9, reps=500, seed=1)
    assert worse_than_one_person["censored"] == "lower" and worse_than_one_person["n_star"] == sb.N_MIN
    better_than_cap = sb.equivalent_n(ps, 1e-6, reps=200, seed=1, n_max=2000)
    assert better_than_cap["censored"] == "upper" and better_than_cap["n_star"] == 2000


# ---- 重抽 -----------------------------------------------------------------------------

def test_cluster_bootstrap_is_seeded_and_resamples_families() -> None:
    fams = ["a", "a", "b", "c", "d"]
    values = np.array([1.0, 3.0, 2.0, 10.0, 4.0])
    f = lambda idx: float(values[idx].mean())  # noqa: E731
    r1, r2 = sb.cluster_bootstrap(fams, f, 500, 7), sb.cluster_bootstrap(fams, f, 500, 7)
    assert r1 == r2
    assert r1["point"] == pytest.approx(values.mean())
    assert r1["lo"] < r1["point"] < r1["hi"] and r1["valid_draws"] == 500


def test_cluster_bootstrap_skips_nan_draws() -> None:
    res = sb.cluster_bootstrap(["a", "b"], lambda idx: math.nan if len(set(idx)) < 2 else 1.0, 200, 1)
    assert res["valid_draws"] < 200 and res["lo"] == 1.0


def test_persona_noise_zero_when_all_personas_agree() -> None:
    probs = {"q": np.tile([0.6, 0.4], (50, 1))}
    out = sb.persona_noise(probs, {"q": np.array([0.5, 0.5])}, reps=50, seed=0, curve_reps=10)
    assert out["tvd_sim"] == pytest.approx(0.1) and out["boot_sd"] == pytest.approx(0.0, abs=1e-12) and out["floor"] == pytest.approx(0.0, abs=1e-12)
    assert all(v["tvd_mean"] == pytest.approx(0.1) for v in out["curve"].values())


def test_persona_noise_is_variance_not_bias_when_personas_scatter_around_the_truth() -> None:
    rng = np.random.default_rng(0)
    n = 400
    p1 = rng.beta(2, 2, n)
    probs = {"q": np.column_stack([p1, 1 - p1])}
    truth = probs["q"].mean(axis=0)
    out = sb.persona_noise(probs, {"q": truth}, reps=300, seed=1, curve_reps=100)
    assert out["tvd_sim"] == pytest.approx(0.0, abs=1e-12)  # 模擬平均剛好等於真實
    assert out["floor"] > 0 and out["boot_mean"] > 0  # 只剩人格抽樣雜訊
    # 人格越少雜訊越大
    assert out["curve"]["0.125"]["tvd_mean"] > out["curve"]["0.5"]["tvd_mean"] > out["curve"]["1"]["tvd_mean"]


def test_persona_noise_floor_is_small_relative_to_a_large_bias() -> None:
    rng = np.random.default_rng(2)
    n = 300
    p1 = np.clip(rng.normal(0.62, 0.15, n), 0.01, 0.99)
    probs = {"q": np.column_stack([p1, 1 - p1])}
    out = sb.persona_noise(probs, {"q": np.array([0.3, 0.7])}, reps=300, seed=1, curve_reps=50)
    assert out["floor_ratio"] < 0.25  # 偏誤約 0.3，雜訊約 0.01
    assert out["curve"]["0.5"]["tvd_mean"] == pytest.approx(out["curve"]["1"]["tvd_mean"], rel=0.1)  # 人格少一半，誤差幾乎不變


def test_weighted_tvd_matches_survey_bootstrap_metrics(tmp_path: Path) -> None:
    from survey.bootstrap import RunMatrix, metrics
    from survey.indicators import Indicator, Question
    pd.DataFrame({"question": ["q"] * 3, "group_type": ["total"] * 3, "group": ["總計"] * 3,
                  "option": ["a", "b", "c"], "pct": [50.0, 30.0, 20.0]}).to_csv(tmp_path / "targets.csv", index=False)
    q = Question("q", "?", ("a", "b", "c"), ("a", "b", "c"))
    ind = Indicator("t", "t", "other", {}, {}, (q,), (), "", tmp_path)
    rng = np.random.default_rng(0)
    probs = rng.dirichlet([1, 1, 1], 40)
    w = rng.integers(0, 4, 40).astype(float)
    mine = sb._tvd_weighted(probs, w, sb.as_prob(sb.real_vec(ind, q)))
    theirs = metrics(RunMatrix([str(i) for i in range(40)], {"q": probs}, {}), ind, w)["total_tvd"]
    assert mine == pytest.approx(theirs)


# ---- 判定句 --------------------------------------------------------------------------

def _ci(lo: float, hi: float) -> dict:
    return {"point": (lo + hi) / 2, "lo": lo, "hi": hi}


def test_g3_skill_verdicts() -> None:
    mono = {"low": 0.6, "mid": 0.5, "high": 0.2}
    assert sb.verdict_g3_skill(_ci(0.1, 0.5), _ci(0.02, 0.1), mono)["code"] == "S1a"
    assert sb.verdict_g3_skill(_ci(0.1, 0.5), _ci(-0.05, 0.1), mono)["code"] == "S1b"
    assert sb.verdict_g3_skill(_ci(-0.5, -0.1), _ci(-0.05, 0.1), {"low": 0.2, "mid": 0.5, "high": 0.6})["code"] == "S1c"
    assert sb.verdict_g3_skill(_ci(-0.1, 0.5), _ci(0.02, 0.1), mono)["code"] == "S1d"  # 區間含 0
    assert sb.verdict_g3_skill(_ci(0.1, 0.5), _ci(0.02, 0.1), {"low": 0.6, "mid": 0.1, "high": 0.2})["code"] == "S1d"  # 不單調
    assert sb.verdict_g3_skill(_ci(-0.1, 0.5), _ci(0.02, 0.1), mono)["judgement"] == "無法判定"


def test_prev_wave_verdict_needs_both_intervals() -> None:
    assert sb.verdict_prev_wave(_ci(-0.05, -0.01), _ci(-0.06, -0.001))["judgement"] == "成功"
    assert sb.verdict_prev_wave(_ci(-0.05, -0.01), _ci(-0.06, 0.01))["judgement"] == "無法判定"
    assert sb.verdict_prev_wave(_ci(0.01, 0.05), _ci(0.002, 0.06))["judgement"] == "較差"
    assert sb.verdict_prev_wave(_ci(-0.01, 0.05), _ci(0.002, 0.06))["judgement"] == "無法判定"


def test_x3_and_bias_verdicts() -> None:
    assert sb.verdict_x3(_ci(20, 280))["side"] == "below" and sb.verdict_x3(_ci(20, 280))["judgement"] == "描述"
    assert sb.verdict_x3(_ci(300, 900))["side"] == "at_least"
    assert sb.verdict_x3(_ci(100, 500))["judgement"] == "無法判定"
    assert sb.verdict_bias({f"i{k}": 0.1 for k in range(26)})["bias_dominated"] is True
    assert sb.verdict_bias({f"i{k}": (0.1 if k < 20 else 0.5) for k in range(26)})["bias_dominated"] is False  # 只有 20 個
    assert sb.verdict_bias({f"i{k}": (0.1 if k < 21 else 0.5) for k in range(26)})["bias_dominated"] is True  # 剛好 21 個


def test_verdict_words_are_within_the_allowed_set() -> None:
    allowed = {"成功", "未達門檻", "無法判定", "較差", "描述"}
    for v in (sb.verdict_g3_skill(_ci(0, 1), _ci(0, 1), {"low": 1, "mid": 1, "high": 1}), sb.verdict_prev_wave(_ci(0, 1), _ci(0, 1)),
              sb.verdict_x3(_ci(1, 2)), sb.verdict_bias({"a": 1.0})):
        assert v["judgement"] in allowed
        assert "贏" not in v["sentence"] and "輸" not in v["sentence"]


# ---- 上一波資格與安全檢查 ----------------------------------------------------------------

def test_previous_wave_ids_and_locked_series_are_excluded() -> None:
    assert sb.previous_wave("cci_2026_08") == "cci_2026_07"
    assert sb.previous_wave("cci_2026_01") == "cci_2025_12"
    assert sb.previous_wave("party_id_2025") is None
    for locked in ("cci_2023_05", "cci_2023_01"):
        st = sb.prev_wave_status(locked)
        assert not st["qualifies"] and "鎖定" in st["reason"]
    assert not sb.prev_wave_status("cci_2024_01")["qualifies"]  # 前一個月是鎖定的 2023-12
    assert not sb.prev_wave_status("tongdu_2025")["qualifies"]
    assert not sb.prev_wave_status("cci_2026_04")["qualifies"]  # 2026-03 不在資料夾


def test_previous_wave_eligible_set_is_registered_one() -> None:
    eligible = [i for i in ("cci_2026_08", "cci_2026_09", "cci_2026_10") if sb.prev_wave_status(i)["qualifies"]]
    assert eligible == ["cci_2026_08", "cci_2026_09", "cci_2026_10"]
    assert sb.repeated_series_outside_cci() == []


def test_script_never_imports_the_runner_entry_point() -> None:
    assert not hasattr(sb, "run")  # 只匯入 build_items、check_reusable；沒有可以打 API 的 run
    src = (ROOT / "scripts" / "experiments" / "survey_baselines.py").read_text(encoding="utf-8")
    assert "import run" not in src and ", run" not in src.split("from survey.runner import")[1].splitlines()[0]


def test_missing_runs_are_reported_and_block(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(sb, "OUTPUTS", tmp_path)
    rows = sb.inventory("tw-adult-v2", [], 300)
    problems = sb.run_problems(rows)
    assert len(rows) == 26 and len(problems) == 26 and "API" in problems[0]
    assert not any(r["reusable"] for r in rows)


def test_dry_run_does_not_compute_statistics_or_write(monkeypatch, capsys) -> None:
    def boom(*a, **k):
        raise AssertionError("dry-run 不應該算任何統計量")
    for name in ("evaluate", "item_questions", "g3", "x3", "persona_noise", "equivalent_n", "prev_wave"):
        monkeypatch.setattr(sb, name, boom)
    before = sb.OUT.exists() and sb.OUT.stat().st_mtime
    monkeypatch.setattr(sys, "argv", ["survey_baselines.py", "--dry-run"])
    sb.main()
    out = capsys.readouterr().out
    assert "題組 26，選項 239" in out
    assert "entropy" not in out and "TVD" not in out
    assert (sb.OUT.exists() and sb.OUT.stat().st_mtime) == before


# ---- 第二階段的流程：用合成資料走一遍（不碰真實分布）---------------------------------------------

def _synthetic_indicator(tmp_path: Path, ind_id: str, dists: dict[str, list[float]]):
    from survey.indicators import Indicator, Question
    folder = tmp_path / ind_id
    folder.mkdir()
    rows = [(k, "total", "總計", f"o{j}", v) for k, d in dists.items() for j, v in enumerate(d)]
    pd.DataFrame(rows, columns=["question", "group_type", "group", "option", "pct"]).to_csv(folder / "targets.csv", index=False)
    qs = tuple(Question(k, "?", tuple(f"o{j}" for j in range(len(d))), tuple(f"o{j}" for j in range(len(d)))) for k, d in dists.items())
    return Indicator(ind_id, ind_id, "economy", {}, {}, qs, (), "", folder)


def _fake_items(count: int = 26, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    items = []
    for i in range(count):
        qs = []
        for j in range(int(rng.integers(1, 4))):
            k = int(rng.integers(2, 7))
            real = rng.dirichlet(np.ones(k) * rng.uniform(0.3, 3)) * 100
            sim = 0.7 * real + 0.3 * rng.dirichlet(np.ones(k)) * 100
            qs.append(sb.question_record(f"q{j}", real, sim))
        item = {"id": f"item{i:02d}", "family": "cci" if i < 3 else f"item{i:02d}", "group": ["金融", "生活與社會", "政治"][i % 3], **sb.item_summary(qs)}
        items.append(item)
    return items


def test_g3_pipeline_on_synthetic_items(monkeypatch) -> None:
    monkeypatch.setattr(sb, "B_FAMILY", 200)
    items = _fake_items()
    out = sb.g3(items)
    assert [out["strata"][s]["item_sets"] for s in sb.STRATA] == [9, 9, 8]
    assert sum(out["strata"][s]["options"] for s in sb.STRATA) == out["overall"]["options"]
    lo_ent = out["strata"]["low"]["entropy_range"]
    hi_ent = out["strata"]["high"]["entropy_range"]
    assert lo_ent[1] <= hi_ent[0]  # 低層的熵都不高於高層
    assert out["verdict"]["code"] in {"S1a", "S1b", "S1c", "S1d"}
    assert out["skill_gap_low_minus_high"]["point"] == pytest.approx(out["strata"]["low"]["skill_ratio"] - out["strata"]["high"]["skill_ratio"])


def test_x3_pipeline_on_synthetic_items(monkeypatch) -> None:
    monkeypatch.setattr(sb, "B_FAMILY", 200)
    monkeypatch.setattr(sb, "MC_REPS", 400)
    items = _fake_items(count=6)
    for i, label in zip(items, ["low", "low", "mid", "mid", "high", "high"]):
        i["stratum"] = label
    reals = {i["id"]: [[0.5, 0.3, 0.2]] for i in items}
    for i in items:
        i["tvd_sim"] = float(sb.expected_tvd_exact([0.5, 0.3, 0.2], 60))
    out = sb.x3(items, reals)
    assert all(abs(v["n_star"] - 60) <= 12 for v in out["per_item"].values())
    assert set(out["by_domain_group"]) == {"金融", "生活與社會", "政治"}
    assert out["by_entropy_stratum"]["low"]["item_sets"] == 2
    assert out["verdict"]["side"] == "below"  # 中位數約 60 < 300


def test_prev_wave_pipeline_on_synthetic_waves(monkeypatch, tmp_path: Path) -> None:
    from survey.bootstrap import RunMatrix
    months = ["cci_2026_04", "cci_2026_05", "cci_2026_06", "cci_2026_07", "cci_2026_08"]
    rng = np.random.default_rng(0)
    base = {"a": np.array([50.0, 30.0, 20.0]), "b": np.array([20.0, 80.0])}
    inds = {m: _synthetic_indicator(tmp_path, m, {k: list(v + rng.normal(0, 0.5, len(v))) for k, v in base.items()}) for m in months}
    monkeypatch.setattr(sb, "load_indicator", lambda i: inds[i])
    monkeypatch.setattr(sb, "CCI_2026", months)
    monkeypatch.setattr(sb, "B_PREV", 200)
    monkeypatch.setattr(sb, "B_PREV_MONTH", 50)
    monkeypatch.setattr(sb, "B_FAMILY", 200)
    # 模擬：每位人格 = 偏離真實的固定分布加雜訊
    ids = [f"p{i}" for i in range(60)]
    probs = {"a": np.clip(np.tile([0.2, 0.3, 0.5], (60, 1)) + rng.normal(0, 0.02, (60, 3)), 0.01, None),
             "b": np.clip(np.tile([0.5, 0.5], (60, 1)) + rng.normal(0, 0.02, (60, 2)), 0.01, None)}
    probs = {k: v / v.sum(axis=1, keepdims=True) for k, v in probs.items()}
    matrices = {"cci_2026_08": RunMatrix(ids, probs, {})}
    tables = {"cci_2026_08": {"sim": {k: list(100 * v.mean(axis=0)) for k, v in probs.items()}}}
    rows = [{"id": "cci_2026_08", "prev_wave": {"qualifies": True, "prev": "cci_2026_07"}}]
    out = sb.prev_wave(rows, {}, tables, matrices)
    assert out["item_sets"] == ["cci_2026_08"] and len(out["pairs"]) == 2
    pooled = out["pooled"]
    assert pooled["options"] == 5
    # 上一波幾乎等於真實（雜訊 0.5 個百分點），模擬偏離很多 → 模擬較差，兩個區間都在 0 以上
    assert pooled["tvd_prev"] < 0.02 < pooled["tvd_sim"]
    assert out["verdict"]["judgement"] in {"較差", "無法判定"}
    assert pooled["delta_persona_paired"]["lo"] > 0
    assert out["monthly_paired_bootstrap"]["cci_2026_08"]["delta"] == pytest.approx(pooled["tvd_sim"] - pooled["tvd_prev"])
    # 氣候基準只用其他月份（不含自己）
    assert pooled["tvd_climatology"] < 0.05


def test_main_phase2_end_to_end_on_synthetic_runs(monkeypatch, tmp_path: Path, capsys) -> None:
    """階段二的 main() 全流程：合成指標與合成 run，真的呼叫 evaluate 與 run_matrix，檢查閘門與輸出的欄位。"""
    import json
    rng = np.random.default_rng(5)
    persona_ids = [f"P{i:03d}" for i in range(40)]
    people_list = [{"persona_id": pid} for pid in persona_ids]
    shapes = {"cci": {"a": [50.0, 30.0, 20.0], "b": [20.0, 80.0]}}
    months = ["cci_2026_04", "cci_2026_05", "cci_2026_06", "cci_2026_07", "cci_2026_08"]
    targets = {m: {k: list(np.array(v) + rng.normal(0, 0.5, len(v))) for k, v in shapes["cci"].items()} for m in months}
    others = {f"other_{i}": {"q": list(rng.dirichlet(np.ones(3 + i % 3)) * 100)} for i in range(6)}
    (tmp_path / "ind").mkdir()
    inds = {m: _synthetic_indicator(tmp_path / "ind", m, d) for m, d in (targets | others).items()}
    item_ids = ["cci_2026_06", "cci_2026_07", "cci_2026_08", *others]
    rows, sim_abs, uni_abs, n_options = [], 0.0, 0.0, 0
    for iid in item_ids:
        ind = inds[iid]
        run_dir = tmp_path / "runs" / iid
        run_dir.mkdir(parents=True)
        lines, mean = [], {}
        per_q = {q.key: np.clip(np.array([ind.targets[(q.key, "total", "總計")][o] for o in q.ask_options]) / 100
                                + rng.normal(0, 0.05, (40, len(q.ask_options))), 0.01, None) for q in ind.questions}
        per_q = {k: v / v.sum(axis=1, keepdims=True) for k, v in per_q.items()}
        for i, pid in enumerate(persona_ids):
            lines.append(json.dumps({"persona_id": pid, "answer": {q.key: {o: float(per_q[q.key][i, j]) for j, o in enumerate(q.ask_options)} for q in ind.questions}}))
        (run_dir / "responses.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (run_dir / "run.json").write_text(json.dumps({"failures": {}}), encoding="utf-8")
        for q in ind.questions:
            real = np.array([ind.targets[(q.key, "total", "總計")][o] for o in q.ask_options])
            real = 100 * real / real.sum()
            sim = 100 * (per_q[q.key] / per_q[q.key].sum(axis=1, keepdims=True)).mean(axis=0)
            sim_abs += float(np.abs(sim - real).sum())
            uni_abs += float(np.abs(100 / len(real) - real).sum())
            n_options += len(real)
        qualifies = iid.startswith("cci_")
        rows.append({"id": iid, "domain": "economy", "group": "金融" if qualifies else "生活與社會", "role": "x", "family": sb.family(iid),
                     "run_id": iid, "run_dir": str(run_dir), "primary_questions": len(ind.questions), "options": 0, "has_run_json": True,
                     "has_responses": True, "responses": 40, "failures": 0, "reusable": True, "problem": None,
                     "prev_wave": {"qualifies": qualifies, "prev": sb.previous_wave(iid) if qualifies else None, "reason": ""}})
    monkeypatch.setattr(sb, "inventory", lambda *a, **k: rows)
    monkeypatch.setattr(sb, "structure_problems", lambda r: [])
    monkeypatch.setattr(sb, "load_indicator", lambda i: inds[i])
    monkeypatch.setattr(sb, "active_set_id", lambda: "synthetic")
    monkeypatch.setattr(sb, "load_persona_set", lambda sid: people_list)
    monkeypatch.setattr(sb, "CCI_2026", months)
    monkeypatch.setattr(sb, "EXPECTED", {"items": len(item_ids), "options": n_options, "sim_mae_pp": round(sim_abs / n_options, 1),
                                         "uniform_mae_pp": round(uni_abs / n_options, 1)})
    for name, value in (("B_FAMILY", 100), ("B_PERSONA", 30), ("B_PREV", 40), ("B_PREV_MONTH", 15), ("MC_REPS", 300)):
        monkeypatch.setattr(sb, name, value)
    out = tmp_path / "result.json"
    monkeypatch.setattr(sys, "argv", ["survey_baselines.py", "--out", str(out)])
    assert sb.main() == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    assert {"registration", "seed", "gate", "items", "g3", "prev_wave", "x3", "persona_noise"} <= set(result)
    assert len(result["items"]) == len(item_ids) and result["gate"]["items"] == len(item_ids)
    assert [result["g3"]["strata"][s]["item_sets"] for s in sb.STRATA] == [3, 3, 3]
    assert result["prev_wave"]["item_sets"] == ["cci_2026_06", "cci_2026_07", "cci_2026_08"] and len(result["prev_wave"]["pairs"]) == 6
    assert set(result["x3"]["per_item"]) == set(item_ids) and result["x3"]["verdict"]["judgement"] in {"描述", "無法判定"}
    assert set(result["persona_noise"]["per_item"]) == set(item_ids)
    assert "NaN" not in out.read_text(encoding="utf-8")  # 缺值寫成 null，JSON 才合法


def test_main_stops_without_writing_when_the_headline_is_not_reproduced(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(sys, "argv", ["survey_baselines.py", "--out", str(tmp_path / "x.json")])
    monkeypatch.setattr(sb, "load_persona_set", lambda sid: [])
    monkeypatch.setattr(sb, "inventory", lambda *a, **k: [{"id": "x", "problem": "run 不存在或不完整（會需要新的 API 呼叫）", "prev_wave": {"qualifies": False}, "group": "金融", "role": "",
                                                            "primary_questions": 1, "options": 2, "responses": None, "failures": None, "reusable": False, "run_id": "x"}])
    monkeypatch.setattr(sb, "structure_problems", lambda r: [])
    assert sb.main() == 2  # 有問題就停，不算任何東西
    assert not (tmp_path / "x.json").exists()

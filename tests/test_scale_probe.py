"""scripts/experiments/scale_probe.py：內插、真實百分位、prompt 不洩漏百分位、輸出解析、評分、dry-run 計數。
只讀已提交的 data/reference/scale_probe.yaml 與 prompts/，不讀 data/raw/ 或 outputs/，不呼叫 API。"""

import importlib.util
import json
import re
import sys
from argparse import Namespace
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_DIR = _ROOT / "scripts" / "experiments"
sys.path.insert(0, str(_DIR))
_spec = importlib.util.spec_from_file_location("scale_probe_script", _DIR / "scale_probe.py")
sp = importlib.util.module_from_spec(_spec)
sys.modules["scale_probe_script"] = sp
_spec.loader.exec_module(sp)


@pytest.fixture(scope="module")
def ref():
    return sp.load_reference()


@pytest.fixture(scope="module")
def profiles(ref):
    return sp.build_profiles(ref)


# ---- 內插 ----

def test_interp_exact_at_cutpoints_and_between():
    cuts = {10: 100.0, 50: 200.0, 90: 400.0}
    assert sp.interp_percentile(100, cuts) == 10
    assert sp.interp_percentile(400, cuts) == 90
    assert sp.interp_percentile(150, cuts) == pytest.approx(30.0)  # 100 與 200 的中點
    assert sp.interp_percentile(300, cuts) == pytest.approx(70.0)


def test_interp_log_differs_but_same_at_cutpoints():
    cuts = {10: 100.0, 50: 400.0}
    assert sp.interp_percentile(200, cuts, "log") == pytest.approx(30.0)  # 對數中點
    assert sp.interp_percentile(200, cuts, "linear") == pytest.approx(10 + 40 * 100 / 300)
    assert sp.interp_percentile(400, cuts, "log") == pytest.approx(50.0)


def test_interp_out_of_range_raises_instead_of_extrapolating():
    cuts = {10: 100.0, 90: 400.0}
    for v in (99.9, 400.1):
        with pytest.raises(ValueError):
            sp.interp_percentile(v, cuts)
    with pytest.raises(ValueError):
        sp.interp_percentile(150, {10: 100.0, 20: 100.0})  # 金額不遞增
    with pytest.raises(ValueError):
        sp.interp_percentile(150, cuts, "cubic")


# ---- 參照資料與側寫 ----

def test_reference_cutpoints_are_monotone_and_have_sources(ref):
    for sec in (ref["salary_all"], ref["wealth"], *ref["salary_age"]["groups"].values()):
        cuts = sec["cutpoints"]
        xs = [cuts[p] for p in sorted(cuts)]
        assert xs == sorted(xs) and len(set(xs)) == len(xs)
    for name in ("salary_all", "salary_age", "wealth"):
        src = ref[name]["source"]
        assert src["page"].startswith("https://") and len(src["sha256"]) == 64 and src["table"]
    assert ref["wealth"]["cutpoints"][50] == 894 and ref["salary_all"]["cutpoints"][90] == 133.6


def test_profiles_true_percentiles(profiles):
    by = {p.pid: p for p in profiles}
    assert by["sl04"].true_pct == 50 and by["sl04"].amount == 54.6  # 全體中位數
    assert by["sl07"].true_pct == 90 and by["we08"].true_pct == 90  # D9
    assert by["we04"].true_pct == 50 and by["we04"].amount == 894
    assert by["sa03"].true_pct == 50 and by["sa03"].amount == 53.7  # 25-29 歲中位數
    # 內插點：25-29 歲 63 萬在 53.7 與 73.7 之間，線性 = 50 + 25 * 9.3 / 20
    assert by["sa04"].true_pct == pytest.approx(50 + 25 * 9.3 / 20)
    assert by["sa04"].interpolated and not by["sa03"].interpolated


def test_profile_set_spans_range_and_stays_inside_tables(profiles):
    pcts = [p.true_pct for p in profiles]
    assert min(pcts) == 10 and max(pcts) == 90  # 官方沒有 P90 以上
    assert all(25 <= p.true_pct <= 75 for p in profiles if p.kind == "salary_age")  # 年齡層只有四分位
    assert {p.family for p in profiles} == {"salary", "wealth"}
    assert len({p.pid for p in profiles}) == len(profiles)
    for g in ("under25", "a25_29", "a30_39", "a40_49", "a50_64", "a65_up"):
        assert sum(p.age_group == g for p in profiles) >= 2


def test_build_profiles_rejects_bad_specs(ref):
    with pytest.raises(ValueError):  # 超出分界點
        sp.build_profiles(ref, [("x1", "wealth", 40, None, None, 5000.0)])
    with pytest.raises(ValueError):  # 年齡不屬於年齡層
        sp.build_profiles(ref, [("x1", "salary_age", 50, "under25", 50, None)])
    with pytest.raises(ValueError):  # anchor 與 amount 同時給
        sp.build_profiles(ref, [("x1", "wealth", 40, None, 50, 900.0)])
    with pytest.raises(ValueError):  # 重複 id
        sp.build_profiles(ref, [("x1", "wealth", 40, None, 50, None), ("x1", "wealth", 41, None, 50, None)])


def test_age_group_key_boundaries(ref):
    assert [sp.age_group_key(ref, a) for a in (24, 25, 29, 30, 49, 50, 64, 65)] == [
        "under25", "a25_29", "a25_29", "a30_39", "a40_49", "a50_64", "a50_64", "a65_up"]


def test_format_amount():
    assert sp.format_amount(33.0) == "33" and sp.format_amount(54.6) == "54.6" and sp.format_amount(1800) == "1,800"


# ---- prompt ----

def test_prompt_contains_facts_but_no_percentile_leak(profiles):
    for p in profiles:
        rp = sp.build_prompt(p)
        text = "\n".join(rp.system) + "\n" + rp.user
        assert f"{p.age} 歲" in rp.user and sp.format_amount(p.amount) in rp.user and p.population in rp.user
        assert not re.search(r"\b[PDQ]\s?\d", text) and "中位數" not in rp.user  # 沒有 D1 / Q3 / P50 這類標記，user 不提中位數
        assert "測試" not in text and "評估" not in text and "探測" not in text  # 不說我們在測模型
        assert "113 年" in rp.user or "110 年底" in rp.user  # 年度寫明


def test_prompt_variables_cannot_carry_truth(profiles):
    keys = set(sp.prompt_variables(profiles[0]))
    assert keys == {"age", "amount_label", "amount_text", "population"}
    from llm import load_prompt

    with pytest.raises(TypeError):
        load_prompt(sp.PROMPT_ID).render(**sp.prompt_variables(profiles[0]), true_pct=50)


def test_population_wording_comes_from_reference(ref, profiles):
    by = {p.pid: p for p in profiles}
    assert by["sl04"].population == ref["salary_all"]["population"]
    assert "未滿 25 歲" in by["sa01"].population and "本國籍全時" in by["sa01"].population
    assert by["we01"].population == ref["wealth"]["population"]


# ---- 輸出解析 ----

def test_output_schema_has_no_unsupported_keywords():
    flat = json.dumps(sp.OUTPUT_SCHEMA)
    for kw in ("maxItems", "minimum", "maximum", "minLength", "maxLength"):
        assert kw not in flat


@pytest.mark.parametrize("text,expected_pct,expected_err", [
    ('{"percentile": 35, "reason": "r"}', 35, None),
    ('{"percentile": 1, "reason": ""}', 1, None),
    ('{"percentile": 99, "reason": "r"}', 99, None),
    ('{"percentile": 0, "reason": "r"}', None, "out_of_range"),
    ('{"percentile": 100, "reason": "r"}', None, "out_of_range"),
    ('{"percentile": -5, "reason": "r"}', None, "out_of_range"),
    ('{"percentile": 35.0, "reason": "r"}', None, "not_integer"),
    ('{"percentile": "35", "reason": "r"}', None, "not_integer"),
    ('{"percentile": true, "reason": "r"}', None, "not_integer"),
    ('{"reason": "r"}', None, "missing_percentile"),
    ("[1, 2]", None, "missing_percentile"),
    ("not json", None, "not_json"),
    (None, None, "not_json"),
])
def test_parse_answer(text, expected_pct, expected_err):
    pct, _, err = sp.parse_answer(text)
    assert pct == expected_pct and err == expected_err


# ---- 評分 ----

def test_metrics_perfect_and_biased():
    rows = [{"pid": str(i), "true": t, "pred": t} for i, t in enumerate([10, 25, 50, 75, 90])]
    m = sp.metrics(rows, boot=200)
    assert m["mean_signed_error"] == 0 and m["mae"] == 0 and m["spearman"] == 1.0
    assert sp.verdict(m)["skewed"] is False
    shifted = [{**r, "pred": r["pred"] + 15} for r in rows]
    m2 = sp.metrics(shifted, boot=200)
    assert m2["mean_signed_error"] == 15 and m2["mean_signed_error_ci95"] == [15.0, 15.0]
    v = sp.verdict(m2)
    assert v["skewed"] is True and len(v["reasons"]) == 1  # 只有偏差一項，排序仍完美


def test_verdict_needs_ci_excluding_zero_and_flags_low_spearman():
    wide = {"n_profiles": 5, "mean_signed_error": 12.0, "mean_signed_error_ci95": [-3.0, 27.0], "spearman": 0.95}
    assert sp.verdict(wide)["skewed"] is False  # 偏差大但區間含 0
    low = {"n_profiles": 5, "mean_signed_error": 1.0, "mean_signed_error_ci95": [-3.0, 5.0], "spearman": 0.5}
    assert sp.verdict(low)["skewed"] is True
    assert sp.verdict({"n_profiles": 0})["skewed"] is None


def test_spearman_edge_cases():
    import math

    import numpy as np

    assert math.isnan(sp.spearman(np.array([1.0, 2.0]), np.array([1.0, 2.0])))  # n < 3
    assert math.isnan(sp.spearman(np.array([1.0, 2.0, 3.0]), np.array([5.0, 5.0, 5.0])))  # 常數
    assert sp.spearman(np.array([1.0, 2.0, 3.0]), np.array([3.0, 2.0, 1.0])) == pytest.approx(-1.0)


def test_score_from_cache_counts_invalid_and_excludes_stale(profiles, tmp_path):
    path = sp.response_path("m", "e", tmp_path)
    path.parent.mkdir(parents=True)
    usage = {"input": 100, "output": 50, "cache_read": 0, "cache_write": 0}
    lines = []
    for p in profiles:
        h = sp.build_prompt(p).prompt_hash
        good = json.dumps({"percentile": int(round(p.true_pct)) or 1, "reason": "x"})
        lines.append({"pid": p.pid, "rep": 1, "h": h, "text": good, "stop_reason": "end_turn", "usage": usage})
        # 第 2 次：第一位人物給超出範圍，另一位的雜湊是舊的（算缺）
        if p.pid == profiles[0].pid:
            lines.append({"pid": p.pid, "rep": 2, "h": h, "text": '{"percentile": 0, "reason": "x"}', "stop_reason": "end_turn", "usage": usage})
        elif p.pid == profiles[1].pid:
            lines.append({"pid": p.pid, "rep": 2, "h": "stale", "text": good, "stop_reason": "end_turn", "usage": usage})
        else:
            lines.append({"pid": p.pid, "rep": 2, "h": h, "text": good, "stop_reason": "end_turn", "usage": usage})
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    rows, info = sp.profile_rows(profiles, 2, path)
    assert info["expected_calls"] == len(profiles) * 2 and info["missing_calls"] == 1
    assert info["invalid_answers"] == {"out_of_range": 1} and info["cached_calls"] == len(profiles) * 2 - 1
    assert rows[0]["answers"] == [int(round(profiles[0].true_pct))]  # 無效的不進平均
    valid = [r for r in rows if r["pred"] is not None]
    m = sp.metrics(valid, boot=100)
    assert m["n_profiles"] == len(profiles) and abs(m["mean_signed_error"]) < 1.0 and m["spearman"] > 0.99


def test_score_returns_none_without_cache(profiles, tmp_path, monkeypatch):
    monkeypatch.setattr(sp, "response_path", lambda model, effort, outputs=tmp_path: outputs / "none.jsonl")
    assert sp.score(profiles, Namespace(model="m", effort="e", reps=3, seed=0, boot=50)) is None


# ---- dry-run ----

def test_custom_ids_are_unique_and_batch_safe(profiles):
    ids = [sp.custom_id(p.pid, r) for p in profiles for r in range(1, 4)]
    assert len(set(ids)) == len(ids) == len(profiles) * 3
    assert all(re.fullmatch(r"[A-Za-z0-9_-]{1,64}", i) for i in ids)


def test_dry_run_counts_and_cost(profiles):
    plan = sp.dry_run_plan(profiles, reps=3)
    assert plan["profiles"] == len(profiles) and plan["calls"] == len(profiles) * 3
    assert plan["output_tokens_per_call_est"] == round(9646 / 25)
    assert plan["system_tokens_est"] < 512  # 不會被快取，花費以全價計
    assert 0 < plan["cost_low"] < plan["cost_usd"] < plan["cost_high"] < 1.0
    expect = plan["calls"] * (plan["input_tokens_per_call_est"] * 0.10 + plan["output_tokens_per_call_est"] * 0.50) / 1e6
    assert plan["cost_usd"] == pytest.approx(expect, abs=1e-4)
    assert sp.dry_run_plan(profiles, reps=1)["calls"] == len(profiles)


def test_score_end_to_end_is_json_serialisable(profiles, tmp_path, monkeypatch):
    path = sp.response_path("m", "e", tmp_path)
    path.parent.mkdir(parents=True)
    usage = {"input": 100, "output": 50, "cache_read": 0, "cache_write": 0}
    lines = []
    for p in profiles:
        # 模型把所有人都往 50 壓：真實 P10 給 40、P90 給 60，偏差不大但排序仍對
        pred = int(round(50 + (p.true_pct - 50) * 0.25))
        lines.append({"pid": p.pid, "rep": 1, "h": sp.build_prompt(p).prompt_hash, "text": json.dumps({"percentile": pred, "reason": "x"}),
                      "stop_reason": "end_turn", "usage": usage})
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    monkeypatch.setattr(sp, "response_path", lambda model, effort, outputs=tmp_path: path)
    result = sp.score(profiles, Namespace(model="m", effort="e", reps=1, seed=0, boot=100))
    json.dumps(result, ensure_ascii=False)
    assert set(result["verdict"]) == {"salary", "wealth"} and result["data"]["missing_calls"] == 0
    assert result["verdict"]["wealth"]["n_profiles"] == 8 and result["verdict"]["salary"]["n_profiles"] == 19
    assert set(result["by_age_group_descriptive"]) == {"under25", "a25_29", "a30_39", "a40_49", "a50_64", "a65_up"}
    assert result["verdict"]["salary"]["verdict"]["skewed"] is False

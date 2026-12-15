"""劑量反應研究（docs/dose-response.md）的測試：情境展開、有版本號的說明句、分類規則、配對比較、花費估計、合成資料的整條分析。
全部用合成資料：不讀 outputs/、不打網路、不花錢。
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from llm import load_prompt
from survey.dose_response import Rules, analyze_arm, classify, compare_arms, slope_per_doubling, span_doublings
from survey.indicators import SCENARIOS_DIR, load_indicator
from survey.scenarios import expand

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))
import dose_response as dr  # noqa: E402

LEVELS = [1500, 2100, 3000, 4200, 6000, 8500, 12000]
NOTE = load_prompt("survey/scenario/random_assignment_note").render(item="年金保險每月領的金額").user


@pytest.fixture()
def dose_dir(tmp_path):
    """把真正的 scenario.yaml 複製到暫存資料夾再展開，不動 data/scenarios/ 裡已提交的條件檔。"""
    (tmp_path / "retire_income_dose").mkdir()
    shutil.copy(SCENARIOS_DIR / "retire_income_dose" / "scenario.yaml", tmp_path / "retire_income_dose" / "scenario.yaml")
    return tmp_path


def _choice(base: Path, cid: str) -> str:
    spec = yaml.safe_load((base / "retire_income_dose" / "conditions" / cid / "spec.yaml").read_text(encoding="utf-8"))
    return next(q["text"] for q in spec["questions"] if q["key"] == "choice")


# ---------------------------------------------------------------------------------------------
# 情境展開與說明句
# ---------------------------------------------------------------------------------------------


def test_expand_gives_7_levels_by_2_assignments(dose_dir):
    conditions = expand("retire_income_dose", dose_dir)
    assert len(conditions) == 14
    assert {c.factors["annuity_monthly"] for c in conditions} == set(LEVELS)
    assert {c.factors["etf_yield"] for c in conditions} == {5}  # 另一個因子固定
    assert {c.factors["assignment"] for c in conditions} == {"plain", "random"}
    assert conditions[0].id == "sc_dose_a1500_e0005_plain" and conditions[-1].id == "sc_dose_a12000_e0005_random"


def test_levels_are_log_spaced_and_span_three_doublings():
    ratios = [b / a for a, b in zip(LEVELS, LEVELS[1:])]
    assert all(1.38 <= r <= 1.45 for r in ratios)  # 每級約 ×√2
    assert span_doublings(LEVELS) == pytest.approx(3.0)
    with pytest.raises(ValueError):
        span_doublings([1500, 1500, 3000])


def test_note_only_in_random_arm_and_comes_first(dose_dir):
    expand("retire_income_dose", dose_dir)
    plain, random = _choice(dose_dir, "sc_dose_a4200_e0005_plain"), _choice(dose_dir, "sc_dose_a4200_e0005_random")
    assert NOTE.startswith("（研究說明：") and "隨機指派" in NOTE and "年金保險每月領的金額" in NOTE
    assert "其他條件" not in NOTE  # 只說隨機指派這一件事，不順便說其他條件固定
    assert NOTE not in plain
    assert random == NOTE + plain  # 兩組只差這一句，其他逐字相同
    assert "每月領 4,200 元" in plain and "約配息 4,200 元" in plain  # 年金給付剛好等於 ETF 5% 的預期月配息


def test_spec_records_prompt_version_and_hash(dose_dir):
    expand("retire_income_dose", dose_dir)
    spec = yaml.safe_load((dose_dir / "retire_income_dose" / "conditions" / "sc_dose_a3000_e0005_random" / "spec.yaml").read_text(encoding="utf-8"))
    rec = spec["scenario"]["prompts"]["random_note"]
    assert rec["id"] == "survey/scenario/random_assignment_note"
    assert rec["versions"] == {"survey/scenario/random_assignment_note.user": 1}
    assert rec["variables"] == {"item": "年金保險每月領的金額"}
    assert rec["hash"] == load_prompt("survey/scenario/random_assignment_note").render(item="年金保險每月領的金額").prompt_hash


def test_plain_arm_matches_frozen_old_scenario_text(dose_dir):
    """plain 組在 3,000 與 6,000 元的題目，和凍結的 retire_income_product（e0005）逐字相同：重現檢查才有意義。"""
    expand("retire_income_dose", dose_dir)
    for level in (3000, 6000):
        old = load_indicator(f"sc_retire_a{level}_e0005")
        old_text = {q.key: q.text for q in old.questions}
        new = yaml.safe_load((dose_dir / "retire_income_dose" / "conditions" / f"sc_dose_a{level}_e0005_plain" / "spec.yaml").read_text(encoding="utf-8"))
        assert {q["key"]: q["text"] for q in new["questions"]} == old_text


def test_committed_conditions_are_in_sync_with_scenario(dose_dir):
    """已提交的 14 個條件檔和現在的 scenario.yaml 與說明句一致（改了模板或 prompt 卻沒重新展開會在這裡擋下）。"""
    expand("retire_income_dose", dose_dir)
    for cond in (dose_dir / "retire_income_dose" / "conditions").iterdir():
        committed = SCENARIOS_DIR / "retire_income_dose" / "conditions" / cond.name / "spec.yaml"
        assert committed.read_text(encoding="utf-8") == (cond / "spec.yaml").read_text(encoding="utf-8")


def test_old_scenario_expansion_is_unchanged(tmp_path):
    """舊情境沒有 prompts 鍵：展開結果不多出任何欄位，已凍結的條件檔不會被改寫。"""
    (tmp_path / "retire_income_product").mkdir()
    shutil.copy(SCENARIOS_DIR / "retire_income_product" / "scenario.yaml", tmp_path / "retire_income_product" / "scenario.yaml")
    expand("retire_income_product", tmp_path)
    for cond in (tmp_path / "retire_income_product" / "conditions").iterdir():
        frozen = SCENARIOS_DIR / "retire_income_product" / "conditions" / cond.name / "spec.yaml"
        assert frozen.read_text(encoding="utf-8") == (cond / "spec.yaml").read_text(encoding="utf-8")
        assert "prompts" not in yaml.safe_load(frozen.read_text(encoding="utf-8"))["scenario"]


# ---------------------------------------------------------------------------------------------
# 分類規則（手算的合成曲線）
# ---------------------------------------------------------------------------------------------


def _persona_matrix(shape_pct, n=200, noise=0.03, seed=1):
    """每位人格 = 該水準的平均比例 + 人格自己的固定偏移 + 小雜訊；各水準的平均就是 shape_pct。"""
    rng = np.random.default_rng(seed)
    base = np.asarray(shape_pct, dtype=float) / 100
    offset = rng.normal(0, 0.05, (n, 1))
    eps = rng.normal(0, noise, (n, len(base)))
    p = np.clip(base + offset + eps, 0, 1)
    return p - p.mean(axis=0) + base  # 讓各水準的平均剛好是設定值


def test_slope_per_doubling_hand_computed():
    assert slope_per_doubling([100, 200, 400], np.array([0.10, 0.12, 0.14])) == pytest.approx(2.0)  # 每加倍 +2 pp
    assert slope_per_doubling([100, 200, 400], np.array([0.2, 0.2, 0.2])) == pytest.approx(0.0)


@pytest.mark.parametrize("shape,label", [
    ([20.0, 20.2, 20.4, 20.3, 20.6, 20.5, 20.8], "flat"),  # 和現有 8 個 run 相同的「幾乎不動」：總變化 0.8 pp
    ([10, 14, 18, 22, 26, 30, 34], "monotone"),  # 對數線性上升 24 pp，每級 4 pp（最大跳升占 17%）
    ([10, 10.5, 11, 28, 28.5, 29, 29.5], "step"),  # 一次跳 17 pp，占總變化 19.5 的 87%
    ([10, 16, 22, 28, 22, 16, 10], "non_monotone"),  # 倒 U：頭尾相同但全距 18 pp，不能被當成持平（Gui & Toubia 的形狀）
])
def test_classification(shape, label):
    res = analyze_arm(_persona_matrix(shape), LEVELS, Rules(reps=500))
    assert res["label"] == label


def test_flat_uses_range_not_endpoints():
    """頭尾一樣、中間隆起 6 pp：全距 < X，還是持平；隆起到 18 pp 才算非單調。"""
    assert analyze_arm(_persona_matrix([20, 22, 24, 26, 24, 22, 20]), LEVELS, Rules(reps=500))["label"] == "flat"
    assert analyze_arm(_persona_matrix([20, 25, 30, 38, 30, 25, 20]), LEVELS, Rules(reps=500))["label"] == "non_monotone"


def test_few_levels_do_not_split_step_from_monotone():
    """4 水準只有 3 個間隔，均勻上升時每個間隔就占 33%，Y = 50% 分不開：只報「上升」。"""
    four = [1500, 3000, 6000, 12000]
    assert analyze_arm(_persona_matrix([10, 12, 30, 32]), four, Rules(reps=500))["label"] == "rising"
    assert analyze_arm(_persona_matrix([10, 20, 30, 40]), four, Rules(reps=500))["label"] == "rising"
    assert analyze_arm(_persona_matrix([20, 20.5, 21, 21.2]), four, Rules(reps=500))["label"] == "flat"
    assert analyze_arm(_persona_matrix([40, 30, 20, 10]), four, Rules(reps=500))["label"] == "reverse"
    assert analyze_arm(_persona_matrix([10, 30, 10, 30]), four, Rules(reps=500))["label"] == "non_monotone"


def test_hump_with_endpoint_gap_is_non_monotone():
    res = analyze_arm(_persona_matrix([10, 18, 26, 34, 30, 26, 22]), LEVELS, Rules(reps=500))
    assert res["label"] == "non_monotone" and res["reversals"] == 3


def test_falling_curve_is_reverse():
    assert analyze_arm(_persona_matrix([34, 30, 26, 22, 18, 14, 10]), LEVELS, Rules(reps=500))["label"] == "reverse"


def test_small_dips_within_noise_allowance_stay_monotone():
    """相鄰水準掉 1.5 pp（< τ = 2 pp）算雜訊，不改成非單調。"""
    res = analyze_arm(_persona_matrix([10, 14, 18, 16.5, 22, 26, 30]), LEVELS, Rules(reps=500))
    assert res["label"] == "monotone" and res["reversals"] == 0


def test_classify_boundaries():
    rules = Rules()  # 6 個間隔才分階梯與單調
    ci_pos, ci_zero = [0.5, 3.0], [-0.5, 3.0]
    six = [10 / 6] * 6
    assert classify(9.9, 9.9, ci_pos, six, 1.0, rules)["label"] == "flat"  # 全距 9.9 < X
    assert classify(10.0, 10.0, ci_zero, six, 1.0, rules)["label"] == "flat"  # 全距剛好 X，但斜率區間含 0
    assert classify(10.0, 10.0, ci_pos, six, 1.0, rules)["label"] == "monotone"
    assert classify(10.0, 10.0, ci_pos, [0, 0, 5, 5, 0, 0], 1.0, rules)["label"] == "step"  # 剛好 50%
    assert classify(10.0, 10.0, ci_pos, [0, 0, 4.9, 5.1, 0, 0], 1.0, rules)["label"] == "step"  # 最大跳升 51%
    assert classify(10.0, 10.0, ci_pos, [0.2, 0.2, 4.8, 4.8, 0, 0], 1.0, rules)["label"] == "monotone"  # 48%
    assert classify(10.0, 10.0, ci_pos, [0, 0, 5, 5, 0, 0], -0.2, rules)["label"] == "monotone"  # 跳升的區間含 0 不算階梯
    assert classify(10.0, 10.0, ci_pos, [-2.1, 6, 6.1, 0, 0, 0], 1.0, rules)["label"] == "non_monotone"
    assert classify(10.0, 10.0, ci_pos, [-2.0, 6, 6, 0, 0, 0], 1.0, rules)["label"] != "non_monotone"  # 剛好 τ 不算
    assert classify(18.0, 0.0, ci_pos, [6, 6, 6, -6, -6, -6], 1.0, rules)["label"] == "non_monotone"  # 倒 U：頭尾相同也不是持平
    assert classify(10.0, -10.0, ci_pos, [-1.7] * 6, 1.0, rules)["label"] == "reverse"
    assert classify(10.0, 10.0, ci_pos, [3.3, 3.3, 3.4], 1.0, rules)["label"] == "rising"  # 只有 3 個間隔


# ---------------------------------------------------------------------------------------------
# 說明隨機指派的比較（配對）
# ---------------------------------------------------------------------------------------------


def test_compare_arms_verdicts():
    rules = Rules(reps=500)
    flat = _persona_matrix([20] * 7, seed=1)
    steep = _persona_matrix([10, 14, 18, 22, 26, 30, 34], seed=1)  # 同一個 seed → 同一批人格偏移，配對
    cmp = compare_arms(flat, steep, LEVELS, rules)
    assert cmp["verdict"] == "成功" and cmp["delta"]["diff"] == pytest.approx(24.0) and cmp["delta"]["ci"][0] > 0
    assert compare_arms(steep, flat, LEVELS, rules)["verdict"] == "較差"
    assert compare_arms(flat, flat, LEVELS, rules)["verdict"] == "未達門檻"
    small = _persona_matrix([20, 20.5, 21, 21.5, 22, 22.5, 23], seed=1)
    assert compare_arms(flat, small, LEVELS, rules)["verdict"] == "未達門檻"  # 區間不含 0，但總變化只多 3 pp < 5 pp


def test_compare_arms_is_undetermined_when_too_noisy():
    rng = np.random.default_rng(0)
    a, b = rng.uniform(0, 1, (12, 7)), rng.uniform(0, 1, (12, 7))
    assert compare_arms(a, b, LEVELS, Rules(reps=500))["verdict"] == "無法判定"


def test_compare_arms_requires_same_shape():
    with pytest.raises(ValueError):
        compare_arms(np.zeros((10, 7)), np.zeros((9, 7)), LEVELS)


def test_bootstrap_is_reproducible():
    p = _persona_matrix([10, 14, 18, 22, 26, 30, 34])
    assert analyze_arm(p, LEVELS, Rules(reps=300)) == analyze_arm(p, LEVELS, Rules(reps=300))


# ---------------------------------------------------------------------------------------------
# 花費估計與施測腳本
# ---------------------------------------------------------------------------------------------


def test_call_cost_hand_computed():
    tok = {"input": 1000, "cache_read": 2000, "cache_write": 0, "output": 400}
    # Haiku：1000×0.10 + 2000×0.01 + 400×0.50 = 100 + 20 + 200 = 320（每百萬 tokens 美元 × tokens）→ 0.00032
    assert dr.call_cost(dr.HAIKU, tok, batch=False) == pytest.approx(0.00032)
    assert dr.call_cost(dr.HAIKU, tok, batch=True) == pytest.approx(0.00016)  # Batch 五折
    # Sonnet：1000×2 + 2000×0.10 + 400×10 = 2000 + 200 + 4000 = 6200 → 0.0062
    assert dr.call_cost(dr.SONNET, tok, batch=False) == pytest.approx(0.0062)


def test_stage_designs_fit_the_registered_budget():
    primary = [dr.STAGES[n] for n in ("pilot", "pilot_sonnet", "haiku", "sonnet", "haiku_high")]
    assert sum(s.cap_usd for s in primary) <= 12.0  # 本研究在共用 30 美元上限中最多 12 美元
    assert dr.STAGES["sonnet_small"].cap_usd < dr.STAGES["sonnet"].cap_usd  # 後備方案更省
    assert dr.STAGES["haiku"].levels == LEVELS and dr.STAGES["sonnet"].levels == [1500, 3000, 6000, 12000]
    assert set(dr.STAGES["sonnet"].levels) <= set(dr.STAGES["haiku"].levels)  # Sonnet 的水準是 Haiku 的子集
    assert dr.STAGES["sonnet"].model == dr.SONNET and dr.STAGES["haiku"].model == dr.HAIKU


def test_run_ids_are_distinct_per_model_and_condition():
    ids = set()
    for name in ("haiku", "sonnet", "haiku_high"):
        stage = dr.STAGES[name]
        for c in dr.stage_conditions(stage):
            ids.add(dr.stage_config(stage, c, "tw-adult-v2").run_id)
    assert len(ids) == 14 + 8 + 8  # 不同模型、檔位、人格數的 run 不會互相沿用


def test_run_refuses_when_worst_case_exceeds_cap(monkeypatch, capsys):
    monkeypatch.setitem(dr.STAGES, "haiku", dr.Stage(dr.HAIKU, "medium", LEVELS, 300, 0.01, "測試用的超低上限"))
    called = []
    monkeypatch.setattr(dr, "run", lambda *a, **k: called.append(1))
    code = dr.cmd_run(type("A", (), {"stage": "haiku", "execute": True, "workers": 1})())
    assert code == 2 and not called and "拒絕執行" in capsys.readouterr().out


def _fake_pilot_sonnet(tmp_path, per_call):
    """為 pilot_sonnet 的各條件寫 run.json 與 responses.jsonl，每個條件 8 人，每次呼叫的用量為 per_call。"""
    stage = dr.STAGES["pilot_sonnet"]
    for c in dr.stage_conditions(stage):
        run_dir = tmp_path / dr.stage_config(stage, c, "tw-adult-v2").run_id
        run_dir.mkdir(parents=True)
        (run_dir / "responses.jsonl").write_text("\n".join(json.dumps({"persona_id": f"P{i}"}) for i in range(8)) + "\n", encoding="utf-8")
        (run_dir / "run.json").write_text(json.dumps({"usage": {k: v * 8 for k, v in per_call.items()}, "failures": {}}), encoding="utf-8")


def test_sonnet_needs_a_measured_pilot_before_it_can_run(tmp_path):
    ok, message, _ = dr.gate("sonnet", 118, "tw-adult-v2", tmp_path)
    assert not ok and "pilot_sonnet" in message


def test_sonnet_gate_uses_measured_cost_not_assumed_tokens(tmp_path):
    # 實測每次輸出 800 tokens、無快取：Batch 每次 (1333×2 + 800×10)/2 美元 ×1e-6 = 0.005333；× 944 次 × 1.3 ≈ 6.5 < 8.30
    _fake_pilot_sonnet(tmp_path, {"input": 1333, "output": 800, "cache_read": 0, "cache_write": 0})
    ok, message, projected = dr.gate("sonnet", 118, "tw-adult-v2", tmp_path)
    assert ok and projected == pytest.approx(944 * 0.005333 * 1.3, rel=1e-2), message
    # 實測輸出 1,500 tokens：每次 0.008833 × 944 × 1.3 ≈ 10.8 > 8.30 → 拒絕並建議後備方案
    shutil.rmtree(tmp_path)
    tmp_path.mkdir()
    _fake_pilot_sonnet(tmp_path, {"input": 1333, "output": 1500, "cache_read": 0, "cache_write": 0})
    ok, message, _ = dr.gate("sonnet", 118, "tw-adult-v2", tmp_path)
    assert not ok and "sonnet_small" in message


def test_pilot_choice_shares_cannot_be_analysed():
    with pytest.raises(SystemExit):  # argparse 的 choices 不含 pilot：選擇比例不看
        sys.argv = ["dose_response.py", "analyze", "--stage", "pilot"]
        dr.main()


def test_run_without_execute_makes_no_calls(monkeypatch, capsys):
    called = []
    monkeypatch.setattr(dr, "run", lambda *a, **k: called.append(1))
    assert dr.cmd_run(type("A", (), {"stage": "pilot", "execute": False, "workers": 1})()) == 0
    assert not called and "不呼叫 API" in capsys.readouterr().out


def test_plan_renders_prompts_without_calling_api(monkeypatch, capsys):
    monkeypatch.setattr(dr, "run", lambda *a, **k: pytest.fail("plan 不該呼叫 run"))
    assert dr.cmd_plan(type("A", (), {"show_prompt": True, "level": 4200})()) == 0
    out = capsys.readouterr().out
    assert out.count("（研究說明：") == 1  # 只有 random 組有
    assert "sc_dose_a4200_e0005_plain" in out and "sc_dose_a4200_e0005_random" in out


# ---------------------------------------------------------------------------------------------
# 合成資料：從 responses.jsonl 讀回、分析整條流程
# ---------------------------------------------------------------------------------------------


def _fake_outputs(tmp_path, stage, shares_by_arm, n=120, seed=3):
    """為每個條件寫一份假的 responses.jsonl。shares_by_arm[arm][level] 是平均選年金比例（0–1）。"""
    rng = np.random.default_rng(seed)
    offsets = rng.normal(0, 0.05, n)
    people = {f"P{i:04d}": {"persona_id": f"P{i:04d}", "age": 25 + i % 45, "sex": "女", "education": "大畢", "labor_status": "就業", "marital": "未婚"}
              for i in range(n)}
    for c in dr.stage_conditions(stage):
        cfg = dr.stage_config(stage, c, "tw-adult-v2")
        run_dir = tmp_path / cfg.run_id
        run_dir.mkdir(parents=True)
        mean = shares_by_arm[c.factors["assignment"]][c.factors["annuity_monthly"]]
        lines = []
        for i, pid in enumerate(people):
            a = float(np.clip(mean + offsets[i], 0.01, 0.9))
            dist = {"定期存款": 50 * (1 - a), "月配息 ETF": 20 * (1 - a), "年金保險": 100 * a, "三種都不選": 30 * (1 - a)}
            lines.append(json.dumps({"persona_id": pid, "answer": {"existing": {"有": 30, "沒有": 60, "不確定": 10}, "choice": dist}, "stop_reason": "end_turn"}))
        (run_dir / "responses.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return people


def test_end_to_end_on_synthetic_runs(tmp_path):
    stage = dr.STAGES["haiku"]
    flat = {lv: 0.20 for lv in LEVELS}
    rising = {lv: 0.10 + 0.04 * i for i, lv in enumerate(LEVELS)}  # 對數線性：10% 到 34%
    people = _fake_outputs(tmp_path, stage, {"plain": flat, "random": rising})
    mats = dr.load_arm_matrices(stage, people, "tw-adult-v2", outputs=tmp_path)
    assert mats["plain"]["年金保險"].shape == (len(people), 7)
    res = dr.analyze_stage(stage, mats, people, Rules(reps=300))
    assert res["arms"]["plain"]["label"] == "flat" and res["arms"]["random"]["label"] == "monotone"
    assert res["disclosure_effect"]["verdict"] == "成功"
    assert res["arms"]["random"]["sensitivity_labels"]["X10_Y50%"] == "單調"  # 敏感度表裡登錄的門檻那一格和主分類一致
    assert res["arms"]["plain"]["sensitivity_labels"]["X5_Y40%"] == "持平"
    assert set(res["arms"]["plain"]["options_pct"]) == set(dr.OPTIONS)
    totals = [sum(res["arms"]["plain"]["options_pct"][o][j] for o in dr.OPTIONS) for j in range(7)]
    assert totals == pytest.approx([100.0] * 7)  # 各水準的選項分布加總為 100


def test_missing_run_stops_with_a_clear_message(tmp_path):
    with pytest.raises(SystemExit, match="缺少 run"):
        dr.load_arm_matrices(dr.STAGES["haiku"], {}, "tw-adult-v2", outputs=tmp_path)

import json
from pathlib import Path

import pytest
import yaml

from survey.evaluate import compare, load_answers, simulated, summarize
from survey.indicators import INDICATORS_DIR, GroupDef, load_indicator, validate_indicator
from survey.runner import NONE_BASELINE_CALLS, RunConfig, build_items, respondents, schema, survey_period

NARRATIVE = {
    "occupation": "會計", "household": "與先生和兩個孩子同住", "daily_life": "上班族", "information_sources": "看電視新聞",
    "health": "大致健康", "values_social": "重視家庭", "savings_spending": "每月存一點", "insurance": "有醫療險",
    "debt": "有房貸", "investing": "只有定存", "narrative": "她是一位會計。",
}
PERSONA = {
    "persona_id": "P0001", "sex": "女", "age": 45, "age5": "45-49", "cci_age": "40-49", "county": "臺中市",
    "marital": "有偶_不同性別", "education": "大畢", "cci_education": "大專及以上", "labor_status": "就業",
    "narrative": NARRATIVE,
}
needs_cci = pytest.mark.skipif(not (INDICATORS_DIR / "cci_2026_10" / "spec.yaml").exists(), reason="需要 CCI 指標檔")


@needs_cci
def test_cci_indicator_valid_and_dont_know_offered_only_where_real():
    ind = load_indicator("cci_2026_10")
    assert validate_indicator(ind) == []
    q = {q.key: q for q in ind.questions}
    assert "不知道" in q["stock"].ask_options and "不知道" in q["price"].ask_options
    assert "不知道" not in q["family"].ask_options and "不知道" in q["family"].options
    assert not q["stock"].primary and q["economy"].primary
    assert survey_period(ind) == "2026 年 10 月"


def test_group_labels():
    age = GroupDef("age", "age", {"20-29": (20, 29), "60+": (60, 200)}, is_bins=True)
    edu = GroupDef("education", "education", {"大專及以上": ("大畢", "碩畢", "博畢")})
    assert age.label_of({"age": 25}) == "20-29" and age.label_of({"age": 45}) is None
    assert edu.label_of({"education": "碩畢"}) == "大專及以上"


def _write_indicator(root: Path, total_pct=(60.0, 40.0)) -> None:
    folder = root / "toy"
    folder.mkdir(parents=True)
    spec = {
        "id": "toy", "domain": "life", "survey": {"mode": "web", "period": "2025", "age_min": 30,
                                                 "population_filter": {"labor_status": ["就業"]}},
        "questions": [{"key": "q", "text": "滿意嗎？", "options": ["滿意", "不滿意"], "ordinal": True}],
        "groups": {"sex": {"field": "sex", "map": {"男": ["男"], "女": ["女"]}}},
    }
    (folder / "spec.yaml").write_text(yaml.safe_dump(spec, allow_unicode=True), encoding="utf-8")
    rows = ["question,group_type,group,option,pct", f"q,total,總計,滿意,{total_pct[0]}", f"q,total,總計,不滿意,{total_pct[1]}",
            "q,sex,男,滿意,50", "q,sex,男,不滿意,50", "q,sex,女,滿意,70", "q,sex,女,不滿意,30"]
    (folder / "targets.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_validate_detects_bad_sum(tmp_path):
    _write_indicator(tmp_path, total_pct=(60.0, 30.0))
    problems = validate_indicator(load_indicator("toy", tmp_path))
    assert any("加總" in p for p in problems)


def test_eligibility_and_evaluation(tmp_path):
    _write_indicator(tmp_path)
    ind = load_indicator("toy", tmp_path)
    young = {**PERSONA, "persona_id": "P0002", "age": 25}
    retired = {**PERSONA, "persona_id": "P0003", "labor_status": "非勞動力"}
    man = {**PERSONA, "persona_id": "P0004", "sex": "男"}
    assert [p["persona_id"] for p in respondents([PERSONA, young, retired, man], ind, None)] == ["P0001", "P0004"]

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    lines = [{"persona_id": "P0001", "answer": {"q": {"滿意": 80, "不滿意": 20}}},
             {"persona_id": "P0004", "answer": {"q": {"滿意": 40, "不滿意": 60}}}]
    (run_dir / "responses.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines), encoding="utf-8")
    personas = {p["persona_id"]: p for p in (PERSONA, man)}
    table = compare(simulated(load_answers(run_dir, ind), personas, ind), ind)
    total = table[table["group_type"] == "total"].iloc[0]
    assert total["sim:滿意"] == pytest.approx(60.0)
    summary = summarize(table, ind)
    assert summary["total_tvd"] == pytest.approx(0.0)
    # 真實：男 −10、女 +10；模擬：男 −20、女 +20 → 位移誤差 0.1，「各組用全體分布」基準 0.1
    assert summary["group_shift_err"] == pytest.approx(0.1)
    assert summary["group_shift_err_flat_baseline"] == pytest.approx(0.1)


@needs_cci
@pytest.mark.parametrize("condition", ["fields", "narrative"])
def test_build_items_shares_system_prompt(condition):
    other = {**PERSONA, "persona_id": "P0002", "county": "花蓮縣"}
    items, _ = build_items([PERSONA, other], RunConfig(indicator="cci_2026_10", persona_set="t", condition=condition))
    system, user = items["P0001"]
    assert len(system) == 3 and "電話" in system[1] and "[economy]" in system[2]
    assert "臺中市" in user and "大學畢業" in user
    assert ("有醫療險" in user) == (condition == "narrative")
    # 所有受訪者共用的 system 必須完全相同，才能命中快取
    assert items["P0001"][0] == items["P0002"][0]


def test_paired_bootstrap(tmp_path):
    from survey.bootstrap import paired_bootstrap, run_matrix

    _write_indicator(tmp_path)
    ind = load_indicator("toy", tmp_path)
    people = {f"P{i:04d}": {**PERSONA, "persona_id": f"P{i:04d}", "sex": "男" if i % 2 else "女"} for i in range(1, 41)}

    def write(name: str, good: bool) -> Path:
        folder = tmp_path / name
        folder.mkdir()
        lines = []
        for pid, p in people.items():
            sat = (70 if p["sex"] == "女" else 50) if good else 60
            lines.append(json.dumps({"persona_id": pid, "answer": {"q": {"滿意": sat, "不滿意": 100 - sat}}}, ensure_ascii=False))
        (folder / "responses.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return folder

    flat, good = run_matrix(write("flat", False), ind, people), run_matrix(write("good", True), ind, people)
    same = paired_bootstrap(flat, flat, ind, reps=50)
    assert same["total_tvd"]["delta"] == pytest.approx(0) and same["group_shift_err"]["hi"] == pytest.approx(0)
    better = paired_bootstrap(flat, good, ind, reps=50)
    # 有男女差異的設定，組間位移誤差應明顯較小
    assert better["group_shift_err"]["hi"] < 0


@needs_cci
@pytest.mark.parametrize("frame", ["roleplay", "observer", "peer", "pollster"])
def test_frames_share_system_and_self_aware(frame):
    other = {**PERSONA, "persona_id": "P0002", "county": "花蓮縣"}
    config = RunConfig(indicator="cci_2026_10", persona_set="t", frame=frame, self_aware=True)
    items, _ = build_items([PERSONA, other], config)
    system, user = items["P0001"]
    assert items["P0001"][0] == items["P0002"][0]
    assert "self_assessment" in system[-1] and "家庭財富" in system[-1]
    assert "臺中市" in user and "有醫療險" in user
    assert list(schema(load_indicator("cci_2026_10"), "distribution", True)["properties"])[0] == "self_assessment"
    assert config.run_id.endswith(f"f-{frame}_sa")


@needs_cci
def test_layer_blocks_inserted(tmp_path, monkeypatch):
    from memory import layers
    from survey import runner as survey_runner

    months = [f"2024-{m:02d}" for m in range(9, 13)] + [f"2025-{m:02d}" for m in range(1, 13)] + [f"2026-{m:02d}" for m in range(1, 11)]
    stream = {"memories": [{"month": mo, "kind": "general", "scope": "personal", "text": f"記憶{mo}"} for mo in months],
              "long_term": "長期看法"}
    traits = {t: 50 for t in ("financial_attention", "optimism", "political_interest", "health_concern", "social_trust",
                              "information_exposure")} | {"rationale": "r"}
    layers.freeze_layer("t", "memory-x", {"P0001": stream}, {}, base_dir=tmp_path)
    layers.freeze_layer("t", "traits-x", {"P0001": traits}, {}, base_dir=tmp_path)
    monkeypatch.setattr(survey_runner, "load_layer", lambda s, lid: layers.load_layer(s, lid, base_dir=tmp_path))
    config = RunConfig(indicator="cci_2026_10", persona_set="t", frame="roleplay", traits_layer="traits-x", memory_layer="memory-x")
    items, info = build_items([PERSONA], config)
    user = items["P0001"][1]
    assert "第 50 百分位" in user and "記憶2026-09" in user and "記憶2024-10" in user
    assert "記憶2026-10" not in user and "記憶2024-09" not in user  # 只取受訪月份之前的 24 個月
    assert "長期看法" not in user and user.rstrip().endswith("請依序回答每一題。")
    assert "survey/blocks/memory.user" in info["prompt_versions"]


@needs_cci
def test_teacher_examples_in_system_and_excluded(tmp_path, monkeypatch):
    from survey import runner as survey_runner

    monkeypatch.setattr(survey_runner, "OUTPUTS", tmp_path)
    people = [{**PERSONA, "persona_id": f"P{i:04d}", "age": 20 + i} for i in range(1, 21)]
    ind = load_indicator("cci_2026_10")
    teacher = RunConfig(indicator="cci_2026_10", persona_set="t", n=300, frame="roleplay", model="claude-sonnet-5-5")
    folder = tmp_path / teacher.run_id
    folder.mkdir()
    answer = {q.key: {o: 100 // len(q.ask_options) for o in q.ask_options} for q in ind.questions}
    (folder / "responses.jsonl").write_text(
        "".join(json.dumps({"persona_id": p["persona_id"], "answer": answer}, ensure_ascii=False) + "\n" for p in people),
        encoding="utf-8")
    config = RunConfig(indicator="cci_2026_10", persona_set="t", n=300, frame="roleplay", teacher="claude-sonnet-5-5", teacher_k=4)
    items, info = build_items(people, config)
    assert len(info["teacher_ids"]) == 4 and not set(info["teacher_ids"]) & set(items)
    assert len(items) == 16
    system = next(iter(items.values()))[0]
    assert len(system) == 4 and "範例 4" in system[-1] and "[economy]" in system[-1]
    assert config.run_id.endswith("t-claude-sonnet-5-5-k4")


@needs_cci
def test_group_frame_items():
    items, info = build_items([PERSONA], RunConfig(indicator="cci_2026_10", persona_set="t", frame="group"))
    ind = load_indicator("cci_2026_10")
    cells = 1 + sum(len(g.labels) for g in ind.groups)
    assert len(items) == cells * 5 and set(info["group_items"]) == set(items)
    assert any("20-29 歲" in user for _, user in items.values())


@needs_cci
def test_none_baseline_and_schema():
    items, _ = build_items([PERSONA], RunConfig(indicator="cci_2026_10", persona_set="t", condition="none"))
    assert len(items) == NONE_BASELINE_CALLS and len({u for _, u in items.values()}) == 1
    ind = load_indicator("cci_2026_10")
    assert schema(ind, "choice")["properties"]["stock"]["enum"] == ["是", "不是", "不知道"]
    assert schema(ind, "distribution")["properties"]["family"]["required"] == ["好很多", "稍好", "不變", "稍壞", "壞很多"]

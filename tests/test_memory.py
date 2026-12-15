import json

import pytest

from llm.client import LLMResult
from memory import generate as gen
from memory.layers import LayerError, freeze_layer, load_layer


def test_months_and_financial_count():
    assert gen.months_between("2024-11", "2025-02") == ["2024-11", "2024-12", "2025-01", "2025-02"]
    assert gen.financial_count(1, 24) == round(24 * 0.1)
    assert gen.financial_count(99, 24) == round(24 * 0.8)
    assert gen.financial_count(1, 24) < gen.financial_count(50, 24) < gen.financial_count(99, 24)


def test_anchors_respect_region_window_and_cutoff():
    taipei = gen.anchors_for({"county": "臺北市"}, "2024-01", "2026-10")
    hualien = gen.anchors_for({"county": "花蓮縣"}, "2024-01", "2026-10")
    assert any("花蓮" in a["title"] for a in hualien)
    assert not any("花蓮地震（0403）" == a["title"] for a in taipei)
    assert all(a["date"][:7] <= gen.KNOWLEDGE_CUTOFF for a in hualien)


def test_run_caches_results(tmp_path, monkeypatch):
    calls = []

    def fake_complete_many(items, **kwargs):
        calls.append(sorted(items))
        return {pid: LLMResult(json.dumps({"x": 1}), "m", "end_turn", 1, 1, 0, 0) for pid in items}

    monkeypatch.setattr(gen, "complete_many", fake_complete_many)
    items = {"P0001": (("sys",), "u1"), "P0002": (("sys",), "u2")}
    cache = tmp_path / "c.jsonl"
    done, problems, _ = gen._run(items, {}, lambda pid, d: [], cache=cache)
    assert set(done) == {"P0001", "P0002"} and not problems
    done, _, _ = gen._run(items, {}, lambda pid, d: [], cache=cache)
    assert len(calls) == 1 and set(done) == {"P0001", "P0002"}
    # prompt 改了就不沿用快取
    gen._run({"P0001": (("sys",), "changed")}, {}, lambda pid, d: [], cache=cache)
    assert calls[-1] == ["P0001"]


def _item(kind, scope, text, age=(20, 90), labor=(), roles=(), regions=(), salience=2):
    return {"kind": kind, "scope": scope, "text": text, "salience": salience,
            "audience": {"age_min": age[0], "age_max": age[1], "labor_status": list(labor), "roles": list(roles), "regions": list(regions)}}


def test_bank_select_eligibility_and_variable_counts():
    from memory.bank import select

    persona = {"persona_id": "P0001", "age": 30, "labor_status": "就業", "county": "臺北市"}
    bank = {f"2026-{m:02d}": [
        _item("financial", "personal", f"年終{m}", labor=["就業"]),
        _item("general", "personal", f"考試{m}", roles=["學生"]),
        _item("general", "public", f"花蓮颱風{m}", regions=["花蓮縣"]),
        _item("financial", "public", f"退休金{m}", age=(65, 90)),
        *[_item("general", "personal", f"日常{m}-{k}") for k in range(30)],
    ] for m in range(1, 7)}
    months = list(bank)
    traits = {"financial_attention": 80, "information_exposure": 50}
    picked = select(persona, traits, {"受僱上班族"}, bank, months, rate=1.5)
    texts = " ".join(m["text"] for m in picked)
    assert "考試" not in texts and "花蓮颱風" not in texts and "退休金" not in texts
    counts = [sum(m["month"] == mo for m in picked) for mo in months]
    assert max(counts) <= 4
    assert select(persona, traits, {"受僱上班族"}, bank, months, rate=1.5) == picked  # 種子固定可重現
    many = select(persona, traits, set(), bank, months, rate=3.0)
    assert len(many) > len(select(persona, traits, set(), bank, months, rate=0.5))


def test_bank_is_append_only(tmp_path):
    from memory.bank import freeze_bank, load_bank

    freeze_bank("b", {"2026-04": [_item("general", "personal", "a")]}, {"batch": 1}, base_dir=tmp_path)
    freeze_bank("b", {"2026-05": [_item("general", "personal", "b")]}, {"batch": 2}, base_dir=tmp_path)
    assert sorted(load_bank("b", base_dir=tmp_path)) == ["2026-04", "2026-05"]
    with pytest.raises(FileExistsError):
        freeze_bank("b", {"2026-05": [_item("general", "personal", "c")]}, {}, base_dir=tmp_path)


def test_layer_freeze_roundtrip(tmp_path):
    freeze_layer("s", "l", {"P0002": {"a": 2}, "P0001": {"a": 1}}, {"k": "v"}, base_dir=tmp_path)
    assert load_layer("s", "l", base_dir=tmp_path) == {"P0001": {"a": 1}, "P0002": {"a": 2}}
    path = tmp_path / "s" / "l" / "records.jsonl"
    path.write_text(path.read_text(encoding="utf-8").replace("1", "9"), encoding="utf-8")
    with pytest.raises(LayerError):
        load_layer("s", "l", base_dir=tmp_path)

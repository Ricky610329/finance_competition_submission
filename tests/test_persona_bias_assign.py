"""scripts/experiments/persona_bias_assign.py：選人、prompt、驗證、快取與重試、dry-run、凍結。

全部用假的 complete_many 與 tmp_path：不呼叫 API、不寫 data/layers 與 outputs。
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_DIR = _ROOT / "scripts" / "experiments"
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_DIR))
_spec = importlib.util.spec_from_file_location("persona_bias_assign_script", _DIR / "persona_bias_assign.py")
pb = importlib.util.module_from_spec(_spec)
sys.modules["persona_bias_assign_script"] = pb
_spec.loader.exec_module(pb)

from llm import PartialFailure  # noqa: E402
from llm.client import LLMResult  # noqa: E402
from memory.layers import LayerError, load_layer  # noqa: E402

NARRATIVE = {
    "occupation": "軟體工程師", "household": "與伴侶同住", "daily_life": "上班下班", "information_sources": "PTT",
    "health": "良好", "values_social": "重視自由", "savings_spending": "每月儲蓄", "insurance": "有醫療險",
    "debt": "有房貸", "investing": "買美股 ETF", "narrative": "這是一位三十五歲的工程師，平常投資美股 ETF。",
}


def persona(pid):
    return {"persona_id": pid, "sex": "男", "age": 30 + int(pid[1:]), "county": "臺北市", "marital": "已婚（有配偶）", "education": "大畢",
            "labor_status": "就業", "narrative": dict(NARRATIVE)}


def life_record(investing):
    return {"cell": "x", "income": "5 到 8 萬元", "investing": investing, "savings_or_property": True, "home_owner": True,
            "mortgage": True, "consumer_debt": False, "minor_children": True, "caregiving": False, "commercial_insurance": True,
            "reimbursement_medical": True, "vehicle": True}


PERSONAS = [persona(f"P{i:04d}") for i in range(1, 6)]
LIFE = {"P0001": life_record(True), "P0002": life_record(False), "P0003": life_record(True), "P0004": life_record(False),
        "P0005": life_record(True)}


def good_json(level=0):
    return json.dumps({k: {"level": level, "reason": f"{k} 的理由"} for k in pb.KEYS}, ensure_ascii=False)


def result(text, model="claude-haiku-5-5-20260101", stop="end_turn"):
    return LLMResult(text=text, model=model, stop_reason=stop, input_tokens=1000, output_tokens=500, cache_read_tokens=0, cache_write_tokens=0)


class FakeLLM:
    """依序為每位人格回覆；texts[pid] 是一串依序的回應文字（用完後重複最後一個）。"""

    def __init__(self, texts=None):
        self.texts = texts or {}
        self.calls = []

    def __call__(self, items, **kw):
        self.calls.append((sorted(items), kw))
        out = {}
        for pid in items:
            seq = self.texts.get(pid, [good_json()])
            n = sum(pid in c[0] for c in self.calls) - 1
            out[pid] = result(seq[min(n, len(seq) - 1)])
        return out


# ---- 選人 -----------------------------------------------------------------------------------


def test_select_only_investing_and_pilot():
    sel = pb.select_investing(PERSONAS, LIFE)
    assert [p["persona_id"] for p in sel] == ["P0001", "P0003", "P0005"]
    assert [p["persona_id"] for p in pb.select_investing(PERSONAS, LIFE, 2)] == ["P0001", "P0003"]


# ---- prompt ---------------------------------------------------------------------------------


def test_prompt_renders_with_all_keys_and_facts():
    rp = pb.build_prompts([PERSONAS[0]], LIFE)["P0001"]
    system = "\n".join(rp.system)
    for key in pb.KEYS:
        assert key in system, key
    assert "−2" in system and "+2" in system
    assert "軟體工程師" in rp.user and "31 歲" in rp.user and "5 到 8 萬元" in rp.user and "房貸" in rp.user
    assert "研究目的" not in system and "比對" not in system and "校準" not in system  # 不提研究目的、不提會和什麼比對
    assert rp.versions["persona_bias/assign.system"] == 1


def test_prompt_hash_differs_per_persona():
    prompts = pb.build_prompts(PERSONAS[:3], LIFE)
    assert len({rp.prompt_hash for rp in prompts.values()}) == 3


# ---- 驗證 -----------------------------------------------------------------------------------


def test_validate_accepts_good_json():
    rec, why = pb.validate(good_json(1))
    assert why == ""
    assert set(rec["levels"]) == set(pb.TENDENCIES) and len(rec["levels"]) == 9
    assert rec["activity"] == 1 and rec["amount"] == 1
    assert set(rec["reasons"]) == set(pb.KEYS)
    assert all(isinstance(v, int) for v in rec["levels"].values())


@pytest.mark.parametrize("mutate", [
    lambda d: d["panic"].update(level=3),
    lambda d: d["panic"].update(level=-3),
    lambda d: d["panic"].update(level=1.5),
    lambda d: d["panic"].update(level="1"),
    lambda d: d["panic"].update(level=True),
    lambda d: d.pop("momentum"),
    lambda d: d.pop("amount"),
    lambda d: d["herding"].update(reason=""),
    lambda d: d.update(herding=2),
])
def test_validate_rejects_bad(mutate):
    d = json.loads(good_json())
    mutate(d)
    rec, why = pb.validate(json.dumps(d))
    assert rec is None and why


def test_validate_rejects_non_json():
    assert pb.validate("not json")[0] is None
    assert pb.validate("[1, 2]")[0] is None


# ---- 呼叫、快取、重試 -----------------------------------------------------------------------


def test_run_caches_and_does_not_recall(tmp_path):
    prompts = pb.build_prompts(pb.select_investing(PERSONAS, LIFE), LIFE)
    fake = FakeLLM()
    out = pb.run(prompts, complete_fn=fake, cache_dir=tmp_path, live=True)
    assert not out["failed"] and len(out["records"]) == 3 and out["models_used"] == ["claude-haiku-5-5-20260101"]
    assert len(fake.calls) == 1
    kw = fake.calls[0][1]
    assert kw["model"] == "claude-haiku-5-5" and kw["settings"].anthropic_effort == "high" and kw["output_schema"] is not None
    again = pb.run(prompts, complete_fn=fake, cache_dir=tmp_path, live=True)
    assert len(fake.calls) == 1 and again["calls"] == 0 and len(again["records"]) == 3


def test_invalid_retries_once_then_fails(tmp_path):
    prompts = pb.build_prompts(pb.select_investing(PERSONAS, LIFE), LIFE)
    bad = json.dumps({k: {"level": 9, "reason": "x"} for k in pb.KEYS})
    fake = FakeLLM({"P0001": [bad, good_json(2)], "P0003": [bad, bad]})
    out = pb.run(prompts, complete_fn=fake, cache_dir=tmp_path, live=True)
    assert len(fake.calls) == 2 and fake.calls[1][0] == ["P0001", "P0003"]  # 第二輪只重試壞的
    assert set(out["records"]) == {"P0001", "P0005"}
    assert set(out["failed"]) == {"P0003"}
    assert pb.validate(out["records"]["P0001"]["text"])[0]["activity"] == 2


def test_partial_failure_is_reported(tmp_path):
    prompts = pb.build_prompts(pb.select_investing(PERSONAS, LIFE), LIFE)

    def flaky(items, **kw):
        good = {pid: result(good_json()) for pid in items if pid != "P0005"}
        raise PartialFailure(good, {"P0005": "boom"})

    out = pb.run(prompts, complete_fn=flaky, cache_dir=tmp_path, live=True)
    assert set(out["failed"]) == {"P0005"} and len(out["records"]) == 2


def test_not_live_makes_no_calls(tmp_path):
    prompts = pb.build_prompts(pb.select_investing(PERSONAS, LIFE), LIFE)
    fake = FakeLLM()
    out = pb.run(prompts, complete_fn=fake, cache_dir=tmp_path, live=False)
    assert fake.calls == [] and out["records"] == {} and len(out["missing"]) == 3


# ---- dry-run --------------------------------------------------------------------------------


def test_dry_run_makes_no_client_calls_and_prints_estimate(monkeypatch, capsys):
    import personas.store as store
    import memory.layers as layers

    monkeypatch.setattr(store, "load_persona_set", lambda *_a, **_k: PERSONAS)
    monkeypatch.setattr(layers, "load_layer", lambda *_a, **_k: LIFE)
    monkeypatch.setattr(pb, "load_cached", lambda *a, **k: None)
    fake = FakeLLM()
    assert pb.main([], complete_fn=fake) == 0
    assert pb.main(["--pilot", "2"], complete_fn=fake) == 0  # 沒有 --confirm 仍然只是 dry-run
    assert fake.calls == []
    out = capsys.readouterr().out
    assert "investing=True 有 3 人" in out and "估計 $" in out and "pilot 10" in out


def test_estimate_scales_with_n():
    prompts = pb.build_prompts(pb.select_investing(PERSONAS, LIFE), LIFE)
    e3 = pb.estimate(prompts)
    e1 = pb.estimate({k: v for k, v in list(prompts.items())[:1]})
    assert e3["n"] == 3 and e1["n"] == 1 and e3["cost"]["total"] > e1["cost"]["total"] > 0


# ---- 資料層 ---------------------------------------------------------------------------------


def test_freeze_writes_manifest_and_refuses_overwrite(tmp_path):
    prompts = pb.build_prompts(pb.select_investing(PERSONAS, LIFE), LIFE)
    out = pb.run(prompts, complete_fn=FakeLLM({"P0003": [good_json(-1)]}), cache_dir=tmp_path / "cache", live=True)
    path = pb.freeze(prompts, out["records"], base_dir=tmp_path / "layers")
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["model_used"] == ["claude-haiku-5-5-20260101"] and manifest["requested_model"] == "claude-haiku-5-5"
    assert manifest["prompt_versions"] == {"persona_bias/assign.system": 1, "persona_bias/assign.user": 1}
    assert manifest["n"] == 3 and len(manifest["records_sha256"]) == 64 and manifest["effort"] == "high"
    layer = load_layer(pb.PERSONA_SET, pb.LAYER_ID, base_dir=tmp_path / "layers")  # 同時驗證 sha256
    assert set(layer) == {"P0001", "P0003", "P0005"}
    rec = layer["P0003"]
    assert set(rec) == {"levels", "activity", "amount", "reasons"}
    assert set(rec["levels"]) == set(pb.TENDENCIES) and rec["levels"]["panic"] == -1 and rec["activity"] == -1
    assert set(rec["reasons"]) == set(pb.KEYS)
    with pytest.raises(LayerError):
        pb.freeze(prompts, out["records"], base_dir=tmp_path / "layers")


def test_freeze_refuses_incomplete(tmp_path):
    prompts = pb.build_prompts(pb.select_investing(PERSONAS, LIFE), LIFE)
    out = pb.run(prompts, complete_fn=FakeLLM(), cache_dir=tmp_path / "cache", live=True)
    out["records"].pop("P0005")
    with pytest.raises(RuntimeError):
        pb.freeze(prompts, out["records"], base_dir=tmp_path / "layers")
    assert not (tmp_path / "layers").exists()


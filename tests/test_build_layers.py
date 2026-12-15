"""scripts/build_layers.py：manifest 記錄實際用的模型，且資料夾已存在時在呼叫 API 之前就停下（全部用假的生成函式，不打網路）。"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_layers as bl  # noqa: E402

PERSONAS = [{"persona_id": f"P{i}"} for i in range(5)]


@pytest.fixture
def env(tmp_path, monkeypatch):
    """假的人格集與生成函式；freeze_layer 照實寫到暫存資料夾，讓測試讀得到 manifest。"""
    calls = []

    def fake_traits(personas, cache=None, model=None):
        calls.append({"n": len(personas), "model": model})
        return {p["persona_id"]: {"x": 1} for p in personas}, {}, {"input": 1, "output": 1}

    monkeypatch.setattr(bl, "active_set_id", lambda: "tw-test")
    monkeypatch.setattr(bl, "load_persona_set", lambda _set: list(PERSONAS))
    monkeypatch.setattr(bl.gen, "generate_traits", fake_traits)
    monkeypatch.setattr(bl, "LAYERS_DIR", tmp_path)
    real_freeze = bl.freeze_layer
    monkeypatch.setattr(bl, "freeze_layer", lambda *a, **kw: real_freeze(*a, base_dir=tmp_path, **kw))
    for name in ("ANTHROPIC_MODEL", "ANTHROPIC_EFFORT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(bl.sys.stdout, "reconfigure", lambda **kw: None, raising=False)

    def run(*argv):
        monkeypatch.setattr(sys, "argv", ["build_layers.py", *argv])
        return bl.main()

    return type("Env", (), {"tmp": tmp_path, "calls": calls, "run": staticmethod(run)})


def _manifest(env, layer_id):
    return json.loads((env.tmp / "tw-test" / layer_id / "manifest.json").read_text(encoding="utf-8"))


def test_manifest_records_model_passed_with_dash_dash_model(env, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-haiku-5-5")  # .env 是 Haiku，但這次明講用 Sonnet
    assert env.run("traits", "--model", "claude-sonnet-5-5", "--layer-suffix", "s", "--limit", "3") == 0
    assert env.calls == [{"n": 3, "model": "claude-sonnet-5-5"}]
    assert _manifest(env, "traits-v1-s-n3")["model"] == "claude-sonnet-5-5"


def test_manifest_falls_back_to_env_model_without_dash_dash_model(env, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-haiku-5-5")
    assert env.run("traits") == 0
    assert env.calls == [{"n": 5, "model": None}]
    assert _manifest(env, "traits-v1")["model"] == "claude-haiku-5-5"


def test_existing_layer_folder_stops_before_any_api_call(env):
    (env.tmp / "tw-test" / "traits-v1-s-n3").mkdir(parents=True)
    with pytest.raises(SystemExit, match="已存在"):
        env.run("traits", "--model", "claude-sonnet-5-5", "--layer-suffix", "s", "--limit", "3")
    assert env.calls == []  # 還沒呼叫生成函式（沒花錢）


def test_layer_ids_match_what_each_branch_freezes():
    ns = lambda layer, **kw: type("A", (), {"layer": layer, "version": "v1", "name": "", "period": "2026-10", **kw})  # noqa: E731
    assert bl._layer_id(ns("traits"), "-s-n300") == "traits-v1-s-n300"
    assert bl._layer_id(ns("life", name="life-v2"), "") == "life-v2"
    assert bl._layer_id(ns("life"), "-n20") == "life-v1-n20"
    assert bl._layer_id(ns("recent"), "") == "recent-v1-2026-10"
    assert bl._layer_id(ns("memory"), "") == "memory-v1" and bl._layer_id(ns("holdings"), "") == "holdings-v1"


def test_model_flag_is_rejected_for_layers_that_ignore_it(env):
    with pytest.raises(SystemExit) as exc:
        env.run("industry", "--model", "claude-sonnet-5-5")
    assert exc.value.code == 2

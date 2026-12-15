"""run() 的快取、失敗補跑、原子寫入與 frame 管線的檢查；全部用假的 complete_many，不打網路。"""

import json
from types import SimpleNamespace as NS

import pytest

from llm.client import LLMResult, PartialFailure
from survey import runner
from survey.indicators import INDICATORS_DIR
from survey.runner import RunConfig, run

CONFIG = RunConfig(indicator="fake_ind", persona_set="t")
ITEMS = {"p1": ("系統", "u1"), "p2": ("系統", "u2"), "p3": ("系統", "u3")}


def _result(text='{"q": "a"}', out=5):
    return LLMResult(text=text, model="claude-haiku-5-5", stop_reason="end_turn", input_tokens=10, output_tokens=out,
                     cache_read_tokens=3, cache_write_tokens=1)


class FakeLLM:
    """取代 runner.complete_many：記下每次收到的 items 與 batch_state；failing 裡的人回報失敗，bad_json 裡的人回壞 JSON。"""

    def __init__(self, failing=(), bad_json=()):
        self.calls, self.batch_states = [], []
        self.failing, self.bad_json = set(failing), set(bad_json)

    def __call__(self, items, **kwargs):
        self.calls.append(sorted(items))
        self.batch_states.append(kwargs.get("batch_state"))
        results = {pid: _result("壞掉的輸出" if pid in self.bad_json else '{"q": "a"}') for pid in items if pid not in self.failing}
        failures = {pid: "errored: boom" for pid in items if pid in self.failing}
        if failures:
            raise PartialFailure(results, failures)
        return results


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "OUTPUTS", tmp_path)
    monkeypatch.setattr(runner, "build_items", lambda personas, config: (dict(ITEMS), {"prompt_versions": "{}", "prompt_digest": "d1"}))
    monkeypatch.setattr(runner, "load_indicator", lambda _id: NS(id=_id, questions=[]))
    llm = FakeLLM()
    monkeypatch.setattr(runner, "complete_many", llm)
    return NS(tmp=tmp_path, llm=llm, out=tmp_path / CONFIG.run_id, monkeypatch=monkeypatch)


def _meta(env):
    return json.loads((env.out / "run.json").read_text(encoding="utf-8"))


def _ids(env):
    return sorted(json.loads(line)["persona_id"] for line in (env.out / "responses.jsonl").read_text(encoding="utf-8").splitlines())


def test_fresh_run_writes_both_files_and_passes_batch_state(env):
    assert run([], CONFIG) == env.out
    assert _ids(env) == ["p1", "p2", "p3"]
    meta = _meta(env)
    assert meta["failures"] == {} and meta["usage"] == {"input": 30, "output": 15, "cache_read": 9, "cache_write": 3}
    assert not list(env.out.glob("*.tmp")) and not (env.out / "batch.json").exists()
    assert env.llm.batch_states == [env.out / "batch.json"]


def test_completed_run_is_reused_without_calling_api(env):
    run([], CONFIG)
    run([], CONFIG)
    assert len(env.llm.calls) == 1


def test_changed_prompt_digest_raises(env):
    run([], CONFIG)
    env.monkeypatch.setattr(runner, "build_items", lambda p, c: (dict(ITEMS), {"prompt_versions": "{}", "prompt_digest": "d2"}))
    with pytest.raises(RuntimeError, match="prompt 已改版"):
        run([], CONFIG)


def test_failures_warn_but_do_not_retry_by_default(env, capsys):
    env.llm.failing = {"p2"}
    run([], CONFIG)
    assert _meta(env)["failures"] == {"p2": "errored: boom"} and _ids(env) == ["p1", "p3"]
    env.llm.failing = set()
    run([], CONFIG)  # 沿用：只警告
    err = capsys.readouterr().err
    assert "1 筆失敗" in err and CONFIG.run_id in err and "--retry-failures" in err
    assert len(env.llm.calls) == 1 and _ids(env) == ["p1", "p3"]


def test_retry_failures_resends_only_failed_and_accumulates_usage(env):
    env.llm.failing = {"p2", "p3"}
    run([], CONFIG)
    first = _meta(env)
    assert first["usage"]["input"] == 10 and set(first["failures"]) == {"p2", "p3"}
    env.llm.failing = {"p3"}  # 補跑時 p2 成功、p3 還是失敗
    run([], CONFIG, retry_failures=True)
    assert env.llm.calls[1] == ["p2", "p3"]
    meta = _meta(env)
    assert _ids(env) == ["p1", "p2"] and set(meta["failures"]) == {"p3"}
    assert meta["usage"] == {"input": 20, "output": 10, "cache_read": 6, "cache_write": 2}
    assert meta["retries"] == 1
    env.llm.failing = set()
    run([], CONFIG, retry_failures=True)
    assert env.llm.calls[2] == ["p3"]  # 只送還在失敗名單的人
    assert _ids(env) == ["p1", "p2", "p3"] and _meta(env)["failures"] == {}
    run([], CONFIG, retry_failures=True)
    assert len(env.llm.calls) == 3  # 沒有失敗就不再呼叫


def test_retry_without_failures_does_nothing(env):
    run([], CONFIG)
    run([], CONFIG, retry_failures=True)
    assert len(env.llm.calls) == 1


def test_invalid_json_counts_as_failure_and_can_be_retried(env):
    env.llm.bad_json = {"p1"}
    run([], CONFIG)
    assert set(_meta(env)["failures"]) == {"p1"} and _ids(env) == ["p2", "p3"]
    env.llm.bad_json = set()
    run([], CONFIG, retry_failures=True)
    assert _ids(env) == ["p1", "p2", "p3"] and _meta(env)["failures"] == {}


def test_retry_does_not_duplicate_rows_after_interrupted_update(env):
    """上次補跑寫完 responses.jsonl、還沒更新 run.json 就中斷：responses 裡已有 p2，再補跑不能重複。"""
    env.llm.failing = {"p2"}
    run([], CONFIG)
    with (env.out / "responses.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"persona_id": "p2", "answer": {"q": "a"}, "stop_reason": "end_turn"}) + "\n")
    env.llm.failing = set()
    run([], CONFIG, retry_failures=True)
    assert _ids(env) == ["p1", "p2", "p3"]


def test_half_written_folder_is_redone(env, capsys):
    env.out.mkdir(parents=True)
    (env.out / "responses.jsonl").write_text('{"persona_id": "stale", "answer": {}}\n', encoding="utf-8")
    run([], CONFIG)
    assert "半套" in capsys.readouterr().err
    assert _ids(env) == ["p1", "p2", "p3"] and (env.out / "run.json").exists()


def test_crash_before_run_json_leaves_run_incomplete(env, capsys):
    real_replace = runner.os.replace

    def crash_on_meta(src, dst):
        if str(dst).endswith("run.json"):
            raise OSError("模擬寫 run.json 時中斷")
        return real_replace(src, dst)

    env.monkeypatch.setattr(runner.os, "replace", crash_on_meta)
    with pytest.raises(OSError):
        run([], CONFIG)
    assert (env.out / "responses.jsonl").exists() and not (env.out / "run.json").exists()
    env.monkeypatch.setattr(runner.os, "replace", real_replace)
    run([], CONFIG)  # 下次視為未完成，重來
    assert "半套" in capsys.readouterr().err and (env.out / "run.json").exists() and len(env.llm.calls) == 2


def test_api_exception_leaves_no_files_and_keeps_batch_state(env):
    def boom(items, **kwargs):
        kwargs["batch_state"].parent.mkdir(parents=True, exist_ok=True)
        kwargs["batch_state"].write_text("{}", encoding="utf-8")  # 模擬已送出 batch 才中斷
        raise KeyboardInterrupt

    env.monkeypatch.setattr(runner, "complete_many", boom)
    with pytest.raises(KeyboardInterrupt):
        run([], CONFIG)
    assert not (env.out / "responses.jsonl").exists() and not (env.out / "run.json").exists()
    assert (env.out / "batch.json").exists()
    env.monkeypatch.setattr(runner, "complete_many", env.llm)
    run([], CONFIG)
    assert not (env.out / "batch.json").exists() and (env.out / "run.json").exists()  # 完成後清掉


def test_batch_json_only_folder_is_not_treated_as_half_written(env, capsys):
    env.out.mkdir(parents=True)
    (env.out / "batch.json").write_text("{}", encoding="utf-8")
    run([], CONFIG)
    assert "半套" not in capsys.readouterr().err


# ---- 沿用前要核對模型、檔位、provider、max_tokens ----

@pytest.fixture
def clean_llm_env(monkeypatch):
    for name in ("LLM_PROVIDER", "ANTHROPIC_MODEL", "ANTHROPIC_EFFORT", "OPENAI_MODEL", "OPENAI_REASONING_EFFORT"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_new_run_records_effective_llm_settings(env, clean_llm_env):
    clean_llm_env.setenv("ANTHROPIC_EFFORT", "high")  # 來自 .env、config 沒明講
    run([], CONFIG)
    assert _meta(env)["llm"] == {"provider": "anthropic", "model": "claude-haiku-5-5", "effort": "high", "max_tokens": 4000}


def test_explicit_config_overrides_env_in_recorded_llm(env, clean_llm_env):
    config = RunConfig(indicator="fake_ind", persona_set="t", provider="openai", model="m1", effort="medium", tag="x")
    run([], config)
    llm = json.loads((env.tmp / config.run_id / "run.json").read_text(encoding="utf-8"))["llm"]
    assert llm == {"provider": "openai", "model": "m1", "effort": "medium", "max_tokens": 4000}


@pytest.mark.parametrize("name, value, key", [("ANTHROPIC_EFFORT", "high", "effort"), ("ANTHROPIC_MODEL", "claude-sonnet-5-5", "model"),
                                              ("LLM_PROVIDER", "ollama", "provider")])
def test_reuse_raises_when_env_changed_since_run(env, clean_llm_env, name, value, key):
    run([], CONFIG)
    clean_llm_env.setenv(name, value)
    with pytest.raises(RuntimeError, match=f"{key}：run.json 記錄"):
        run([], CONFIG)
    assert len(env.llm.calls) == 1


def test_reuse_raises_when_max_tokens_changed(env, clean_llm_env):
    run([], CONFIG)
    with pytest.raises(RuntimeError, match="max_tokens"):
        run([], CONFIG, max_tokens=8000)


def test_reuse_raises_also_with_retry_failures(env, clean_llm_env):
    env.llm.failing = {"p2"}
    run([], CONFIG)
    clean_llm_env.setenv("ANTHROPIC_EFFORT", "high")
    with pytest.raises(RuntimeError, match="換 --tag"):
        run([], CONFIG, retry_failures=True)
    assert len(env.llm.calls) == 1


def test_legacy_run_without_llm_field_is_reused_silently(env, clean_llm_env):
    run([], CONFIG)
    meta = _meta(env)
    del meta["llm"]
    (env.out / "run.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    clean_llm_env.setenv("ANTHROPIC_EFFORT", "high")
    assert run([], CONFIG, max_tokens=8000) == env.out
    assert len(env.llm.calls) == 1


def test_check_reusable_skips_unset_prompt_digest_and_max_tokens(env, clean_llm_env):
    run([], CONFIG)
    runner.check_reusable(env.out, CONFIG)  # 一致
    runner.check_reusable(env.out, CONFIG, prompt_digest="d1", max_tokens=4000)
    runner.check_reusable(env.out, CONFIG, max_tokens=None)
    with pytest.raises(RuntimeError, match="prompt 已改版"):
        runner.check_reusable(env.out, CONFIG, prompt_digest="d2")
    runner.check_reusable(env.tmp / "沒有這個 run", CONFIG, prompt_digest="d2")  # 沒有 run.json：沒東西可比


def test_ablate_needs_run_checks_reused_runs(env, clean_llm_env):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))
    import ablate

    env.monkeypatch.setattr(ablate, "OUTPUTS", env.tmp)
    assert ablate._needs_run(CONFIG, False, "d1") is True  # 還沒跑過
    run([], CONFIG)
    assert ablate._needs_run(CONFIG, False, "d1") is False  # 一致：沿用
    with pytest.raises(RuntimeError, match="prompt 已改版"):
        ablate._needs_run(CONFIG, False, "d2")
    clean_llm_env.setenv("ANTHROPIC_EFFORT", "high")
    with pytest.raises(RuntimeError, match="effort：run.json 記錄"):
        ablate._needs_run(CONFIG, False, "d1")


# ---- frame 管線與 condition="none" ----

needs_cci = pytest.mark.skipif(not (INDICATORS_DIR / "cci_2026_10" / "spec.yaml").exists(), reason="需要 CCI 指標檔")


def test_frame_pipeline_rejects_condition_none():
    config = RunConfig(indicator="cci_2026_10", persona_set="t", frame="roleplay", condition="none")
    with pytest.raises(ValueError, match="不支援 condition='none'"):
        runner._build_frame_items([], config, None, [])  # 在讀指標前就擋下


@needs_cci
def test_build_items_rejects_none_with_frame_but_old_pipeline_still_works():
    persona = {"persona_id": "P0001"}
    with pytest.raises(ValueError, match='frame=""'):
        runner.build_items([persona], RunConfig(indicator="cci_2026_10", persona_set="t", frame="observer", condition="none"))
    items, _ = runner.build_items([persona], RunConfig(indicator="cci_2026_10", persona_set="t", condition="none"))
    assert len(items) == runner.NONE_BASELINE_CALLS


# ---- 既有 run 的 run_id 與 prompt 摘要不能變 ----

SPOT_CHECK = ["cci_2026_10", "party_id_2025", "mohw_elderly_insurance_2022", "tfls_savings_2024", "nhis_health_2021"]


@pytest.mark.parametrize("indicator_id", SPOT_CHECK)
def test_existing_runs_keep_run_id_and_prompt_digest(indicator_id):
    from personas.store import active_set_id, load_persona_set
    from survey.indicators import load_indicator
    from survey.routing import config_for

    real_outputs = runner.ROOT / "outputs" / "survey"
    if not real_outputs.exists():
        pytest.skip("沒有 outputs/survey")
    try:
        set_id = active_set_id()
        personas = load_persona_set(set_id)
        config = config_for(load_indicator(indicator_id), set_id, 300)
    except Exception as exc:  # 資料不在本機
        pytest.skip(f"資料不在：{exc}")
    folder = real_outputs / config.run_id
    if not (folder / "run.json").exists():
        pytest.skip(f"沒有既有 run {config.run_id}")
    saved = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    assert saved["config"]["run_id"] == config.run_id
    assert runner.build_items(personas, config)[1]["prompt_digest"] == saved["prompt_digest"]

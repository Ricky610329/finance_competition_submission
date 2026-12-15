import pytest

from llm.client import _anthropic_params, BATCH_CACHE_TTL
from llm.config import Settings, get_settings, use_batch


def test_defaults_without_env():
    s = get_settings({})
    assert s.provider == "anthropic"
    assert s.anthropic_model == "claude-haiku-5-5"
    assert s.openai_model == "gpt-5.6-luna"
    assert s.anthropic_effort == "low"
    assert s.openai_reasoning_effort == "low"
    assert s.prompt_cache is True
    assert s.anthropic_batch_haiku is False


def test_env_overrides():
    s = get_settings({"LLM_PROVIDER": "OpenAI", "PROMPT_CACHE": "false", "LLM_MAX_CONCURRENCY": "8"})
    assert s.provider == "openai"
    assert s.prompt_cache is False
    assert s.max_concurrency == 8


def test_invalid_values_rejected():
    with pytest.raises(ValueError):
        get_settings({"LLM_PROVIDER": "gemini"})
    with pytest.raises(ValueError):
        get_settings({"ANTHROPIC_CACHE_TTL": "10m"})


@pytest.mark.parametrize(
    ("model", "batch_haiku", "expected"),
    [
        ("claude-haiku-5-5", False, False),
        ("claude-haiku-5-5", True, True),
        ("claude-sonnet-5-5", False, True),
        ("claude-opus-5-5", False, True),
        ("gpt-5.6-luna", True, False),
    ],
)
def test_use_batch(model, batch_haiku, expected):
    assert use_batch(model, Settings(anthropic_batch_haiku=batch_haiku)) is expected


def _params(system, settings=Settings(), cache_ttl="5m"):
    return _anthropic_params(
        system, "問題", model="claude-haiku-5-5", max_tokens=1024, settings=settings, cache_ttl=cache_ttl
    )


def test_anthropic_params_cache_and_effort():
    p = _params("固定背景")
    assert p["output_config"] == {"effort": "low"}
    assert p["system"] == [{"type": "text", "text": "固定背景", "cache_control": {"type": "ephemeral", "ttl": "5m"}}]
    assert p["messages"] == [{"role": "user", "content": "問題"}]
    for key in ("temperature", "top_p", "top_k", "thinking"):
        assert key not in p


def test_anthropic_params_segments_each_cached():
    p = _params(["共用背景", "", "人格"], cache_ttl=BATCH_CACHE_TTL)
    assert [b["text"] for b in p["system"]] == ["共用背景", "人格"]
    assert all(b["cache_control"]["ttl"] == "1h" for b in p["system"])


def test_anthropic_params_output_schema():
    schema = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}
    p = _anthropic_params(
        "背景", "問題", model="claude-haiku-5-5", max_tokens=1024, settings=Settings(), cache_ttl="5m",
        output_schema=schema,
    )
    assert p["output_config"] == {"effort": "low", "format": {"type": "json_schema", "schema": schema}}
    assert "format" not in _params("背景")["output_config"]


def test_anthropic_params_cache_off_and_breakpoint_limit():
    p = _params("背景", settings=Settings(prompt_cache=False))
    assert "cache_control" not in p["system"][0]
    assert "system" not in _params("")
    with pytest.raises(ValueError):
        _params(["a", "b", "c", "d", "e"])


def test_batch_large_opt_out():
    # Sonnet / Opus 預設走 Batch；ANTHROPIC_BATCH_LARGE=false 改成直接呼叫（2026-11-16）
    assert use_batch("claude-sonnet-5-5", Settings()) is True
    assert use_batch("claude-sonnet-5-5", Settings(anthropic_batch_large=False)) is False
    assert use_batch("claude-opus-5-5", Settings(anthropic_batch_large=False)) is False
    assert get_settings({"ANTHROPIC_BATCH_LARGE": "false"}).anthropic_batch_large is False

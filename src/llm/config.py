"""讀取 .env 設定，並決定哪些模型走 Batches API。"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

from dotenv import load_dotenv

# 不覆寫已存在的環境變數
load_dotenv()

PROVIDERS = ("anthropic", "openai", "ollama")
ANTHROPIC_CACHE_TTLS = ("5m", "1h")


@dataclass(frozen=True)
class Settings:
    provider: str = "anthropic"
    anthropic_model: str = "claude-haiku-5-5"
    openai_model: str = "gpt-5.6-luna"
    anthropic_effort: str = "low"
    openai_reasoning_effort: str = "low"
    prompt_cache: bool = True
    anthropic_cache_ttl: str = "5m"
    anthropic_batch_haiku: bool = False
    anthropic_batch_large: bool = True  # Sonnet / Opus 預設走 Batch；ANTHROPIC_BATCH_LARGE=false 改成直接呼叫（2026-11-16）
    max_concurrency: int = 4
    # 本機 Ollama（弱模型對比用）：沒有推理檔位、沒有快取
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b"
    ollama_max_concurrency: int = 2
    ollama_timeout: float = 300.0
    ollama_num_ctx: int = 16384  # Ollama 預設的上下文較短，超過會悄悄截斷提示；Twin 的完整問答約 12k tokens


def _get(env: Mapping[str, str], name: str, default: str) -> str:
    value = env.get(name, "").strip()
    return value or default


def _get_bool(env: Mapping[str, str], name: str, default: bool) -> bool:
    value = env.get(name, "").strip().lower()
    if not value:
        return default
    return value in ("1", "true", "yes", "on")


def get_settings(env: Mapping[str, str] | None = None) -> Settings:
    """從環境變數（預設 os.environ，已載入 .env）組出 Settings。"""
    env = os.environ if env is None else env
    d = Settings()
    settings = Settings(
        provider=_get(env, "LLM_PROVIDER", d.provider).lower(),
        anthropic_model=_get(env, "ANTHROPIC_MODEL", d.anthropic_model),
        openai_model=_get(env, "OPENAI_MODEL", d.openai_model),
        anthropic_effort=_get(env, "ANTHROPIC_EFFORT", d.anthropic_effort),
        openai_reasoning_effort=_get(env, "OPENAI_REASONING_EFFORT", d.openai_reasoning_effort),
        prompt_cache=_get_bool(env, "PROMPT_CACHE", d.prompt_cache),
        anthropic_cache_ttl=_get(env, "ANTHROPIC_CACHE_TTL", d.anthropic_cache_ttl),
        anthropic_batch_haiku=_get_bool(env, "ANTHROPIC_BATCH_HAIKU", d.anthropic_batch_haiku),
        anthropic_batch_large=_get_bool(env, "ANTHROPIC_BATCH_LARGE", d.anthropic_batch_large),
        max_concurrency=int(_get(env, "LLM_MAX_CONCURRENCY", str(d.max_concurrency))),
        ollama_host=_get(env, "OLLAMA_HOST", d.ollama_host).rstrip("/"),
        ollama_model=_get(env, "OLLAMA_MODEL", d.ollama_model),
        ollama_max_concurrency=int(_get(env, "OLLAMA_MAX_CONCURRENCY", str(d.ollama_max_concurrency))),
        ollama_timeout=float(_get(env, "OLLAMA_TIMEOUT", str(d.ollama_timeout))),
        ollama_num_ctx=int(_get(env, "OLLAMA_NUM_CTX", str(d.ollama_num_ctx))),
    )
    if settings.provider not in PROVIDERS:
        raise ValueError(f"LLM_PROVIDER 必須是 {PROVIDERS} 之一，收到 {settings.provider!r}")
    if settings.anthropic_cache_ttl not in ANTHROPIC_CACHE_TTLS:
        raise ValueError(
            f"ANTHROPIC_CACHE_TTL 必須是 {ANTHROPIC_CACHE_TTLS} 之一，收到 {settings.anthropic_cache_ttl!r}"
        )
    return settings


def use_batch(model: str, settings: Settings | None = None) -> bool:
    """Sonnet / Opus 預設走 Batches API（ANTHROPIC_BATCH_LARGE=false 可關）；Haiku 看 ANTHROPIC_BATCH_HAIKU；其他（GPT）不走。"""
    settings = settings or get_settings()
    if model.startswith(("claude-sonnet-", "claude-opus-")):
        return settings.anthropic_batch_large
    if model.startswith("claude-haiku-"):
        return settings.anthropic_batch_haiku
    return False

"""Claude / GPT 呼叫的薄包裝層。

快取前綴原則：固定內容（共用背景、人格）放 system，每次變動的內容放 user；
system 裡不要放時間戳、亂數或順序不固定的清單。前綴太短不會被快取：
Haiku 5.5 要 >= 512 tokens，GPT-5.6 要 >= 1024 tokens。

system 可以是字串或多段字串。Claude 端每段是一個 text block，各自帶 cache_control，
所以共用背景、人格可以分段各自命中快取（最多 4 段）。
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import anthropic
import openai
import requests
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

from .config import Settings, get_settings, use_batch

logger = logging.getLogger(__name__)

System = str | Sequence[str]

MAX_CACHE_BREAKPOINTS = 4
# 組織有同時請求數上限；高並行時 429 交給 SDK 依 retry-after 退避重試
MAX_RETRIES = 8
# 批次內請求並行且順序不定，快取命中是盡力而為，官方建議用 1h TTL
BATCH_CACHE_TTL = "1h"
MAX_BATCH_REQUESTS = 100_000
# 批次結果在建立後保留 29 天，超過就取不回來，續取時視為過期、重新送出
BATCH_RESULT_TTL = timedelta(days=29)
BATCH_STATE_VERSION = 1


class RefusalError(RuntimeError):
    """模型以 stop_reason == "refusal" 拒答（Haiku 沒有 server-side fallback）。"""


class PartialFailure(RuntimeError):
    """complete_many 中有部分項目失敗；成功的結果仍在 results。"""

    def __init__(self, results: dict[str, LLMResult], failures: dict[str, str]):
        super().__init__(f"{len(failures)} 個項目失敗：{sorted(failures)[:5]}")
        self.results = results
        self.failures = failures


@dataclass(frozen=True)
class LLMResult:
    text: str
    model: str
    stop_reason: str | None
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int


# 依序使用的 Anthropic API key：前一把額度用完（credit balance too low）時自動換下一把
API_KEY_VARS = ("ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY_FALLBACK")
_key_lock = threading.Lock()
_key_index = 0


def _api_keys() -> list[str]:
    return [os.environ[name] for name in API_KEY_VARS if os.environ.get(name)]


@lru_cache(maxsize=None)
def _anthropic_client_for(index: int) -> anthropic.Anthropic:
    keys = _api_keys()
    return anthropic.Anthropic(api_key=keys[index] if keys else None, max_retries=MAX_RETRIES)


def _anthropic_client() -> anthropic.Anthropic:
    return _anthropic_client_for(_key_index)


def _out_of_credit(exc: Exception) -> bool:
    return isinstance(exc, anthropic.APIStatusError) and (exc.status_code == 402 or "credit balance" in str(exc).lower())


def _switch_key(failed_index: int) -> bool:
    """額度用完時換下一把 key；回傳換完之後是否有不同的 key 可以重試。"""
    global _key_index
    with _key_lock:
        if _key_index == failed_index and failed_index + 1 < len(_api_keys()):
            _key_index = failed_index + 1
            logger.warning("API key %s 額度用完，改用 %s", API_KEY_VARS[failed_index], API_KEY_VARS[_key_index])
        return _key_index != failed_index


def _with_key_fallback(call):
    """call(client) 遇到額度用完時換下一把 key 重試；回傳 (結果, 使用的 client)。"""
    while True:
        index, client = _key_index, _anthropic_client()
        try:
            return call(client), client
        except anthropic.APIStatusError as exc:
            if not (_out_of_credit(exc) and _switch_key(index)):
                raise


@lru_cache(maxsize=1)
def _openai_client() -> openai.OpenAI:
    return openai.OpenAI(max_retries=MAX_RETRIES)


@lru_cache(maxsize=1)
def _slots() -> threading.BoundedSemaphore:
    """整個程序共用的同時請求數上限（LLM_MAX_CONCURRENCY）；多組實驗同時跑時也不會超過組織上限。"""
    return threading.BoundedSemaphore(get_settings().max_concurrency)


_ollama_slots_cache: dict[int, threading.BoundedSemaphore] = {}
_ollama_slots_lock = threading.Lock()


def _ollama_slots(settings: Settings) -> threading.BoundedSemaphore:
    """Ollama 的同時請求數上限（OLLAMA_MAX_CONCURRENCY）；本機算力有限，與雲端的上限分開。"""
    with _ollama_slots_lock:
        return _ollama_slots_cache.setdefault(
            settings.ollama_max_concurrency, threading.BoundedSemaphore(settings.ollama_max_concurrency)
        )


def _segments(system: System) -> list[str]:
    segments = [system] if isinstance(system, str) else list(system)
    # 空的 text block 會被 API 拒絕
    return [s for s in segments if s.strip()]


def _anthropic_params(
    system: System,
    user: str,
    *,
    model: str,
    max_tokens: int,
    settings: Settings,
    cache_ttl: str,
    output_schema: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    segments = _segments(system)
    if settings.prompt_cache and len(segments) > MAX_CACHE_BREAKPOINTS:
        raise ValueError(f"system 最多 {MAX_CACHE_BREAKPOINTS} 段（cache breakpoint 上限），收到 {len(segments)} 段")
    blocks = []
    for text in segments:
        block: dict[str, Any] = {"type": "text", "text": text}
        if settings.prompt_cache:
            block["cache_control"] = {"type": "ephemeral", "ttl": cache_ttl}
        blocks.append(block)
    # Haiku 5.5 不接受 temperature；thinking 預設 adaptive，深度交給 effort 控制
    params: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": user}],
        "output_config": {"effort": settings.anthropic_effort},
    }
    if output_schema is not None:
        # structured outputs：回應的 text block 保證是符合 schema 的 JSON
        params["output_config"]["format"] = {"type": "json_schema", "schema": dict(output_schema)}
    if blocks:
        params["system"] = blocks
    return params


def _anthropic_result(message: anthropic.types.Message) -> LLMResult:
    if message.stop_reason == "refusal":
        raise RefusalError(f"{message.model} 拒答：{message.stop_details}")
    # 回應可能以 thinking block 開頭，只取 text block
    text = "".join(block.text for block in message.content if block.type == "text")
    usage = message.usage
    return LLMResult(
        text=text,
        model=message.model,
        stop_reason=message.stop_reason,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_read_tokens=usage.cache_read_input_tokens or 0,
        cache_write_tokens=usage.cache_creation_input_tokens or 0,
    )


def _openai_complete(
    system: System,
    user: str,
    *,
    model: str,
    max_tokens: int,
    settings: Settings,
    output_schema: Mapping[str, Any] | None = None,
) -> LLMResult:
    kwargs: dict[str, Any] = {
        "model": model,
        "input": user,
        "reasoning": {"effort": settings.openai_reasoning_effort},
        "max_output_tokens": max_tokens,
    }
    if output_schema is not None:
        kwargs["text"] = {"format": {"type": "json_schema", "name": "answer", "schema": dict(output_schema), "strict": True}}
    instructions = "\n\n".join(_segments(system))
    if instructions:
        kwargs["instructions"] = instructions
    if not settings.prompt_cache:
        # explicit 模式且不放 breakpoint = 不使用快取；開啟時用預設的 implicit 模式
        kwargs["prompt_cache_options"] = {"mode": "explicit"}
    response = _openai_client().responses.create(**kwargs)

    usage = response.usage
    details = usage.input_tokens_details if usage else None
    if response.status == "incomplete" and response.incomplete_details:
        stop_reason = response.incomplete_details.reason
    else:
        stop_reason = response.status
    return LLMResult(
        text=response.output_text,
        model=response.model,
        stop_reason=stop_reason,
        input_tokens=usage.input_tokens if usage else 0,
        output_tokens=usage.output_tokens if usage else 0,
        cache_read_tokens=details.cached_tokens if details else 0,
        cache_write_tokens=details.cache_write_tokens if details else 0,
    )


def _ollama_complete(
    system: System,
    user: str,
    *,
    model: str,
    max_tokens: int,
    settings: Settings,
    output_schema: Mapping[str, Any] | None = None,
    temperature: float | None = None,
) -> LLMResult:
    """Ollama 原生 POST /api/chat（非串流）。沒有推理檔位，effort 設定直接忽略。"""
    messages = []
    instructions = "\n\n".join(_segments(system))
    if instructions:
        messages.append({"role": "system", "content": instructions})
    messages.append({"role": "user", "content": user})
    options: dict[str, Any] = {"num_predict": max_tokens, "num_ctx": settings.ollama_num_ctx}
    if temperature is not None:
        options["temperature"] = temperature
    body: dict[str, Any] = {"model": model, "messages": messages, "stream": False, "options": options}
    if output_schema is not None:
        body["format"] = dict(output_schema)
    url = f"{settings.ollama_host}/api/chat"
    try:
        with _ollama_slots(settings):
            response = requests.post(url, json=body, timeout=settings.ollama_timeout)
    except requests.ConnectionError as exc:
        raise ConnectionError(f"連不上 Ollama（{settings.ollama_host}）。請先啟動 Ollama：ollama serve") from exc
    except requests.Timeout as exc:
        raise TimeoutError(f"Ollama 回應逾時（{settings.ollama_timeout:g} 秒，可調高 OLLAMA_TIMEOUT）") from exc
    if response.status_code == 404:
        raise RuntimeError(f"Ollama 找不到模型 {model!r}。請先下載：ollama pull {model}")
    if response.status_code != 200:
        raise RuntimeError(f"Ollama 回應 {response.status_code}：{response.text[:200]}")
    data = response.json()
    return LLMResult(
        text=(data.get("message") or {}).get("content", ""),
        model=data.get("model", model),
        stop_reason=data.get("done_reason"),
        input_tokens=data.get("prompt_eval_count", 0) or 0,
        output_tokens=data.get("eval_count", 0) or 0,
        cache_read_tokens=0,
        cache_write_tokens=0,
    )


def complete(
    system: System,
    user: str,
    *,
    provider: str | None = None,
    model: str | None = None,
    max_tokens: int = 16000,
    settings: Settings | None = None,
    output_schema: Mapping[str, Any] | None = None,
) -> LLMResult:
    """單次直接呼叫（不走 batch）。provider / model 未指定時用 .env 的設定。

    output_schema 是 JSON Schema；有給時 result.text 是符合 schema 的 JSON 字串。
    """
    settings = settings or get_settings()
    provider = provider or settings.provider
    if provider == "anthropic":
        params = _anthropic_params(
            system,
            user,
            model=model or settings.anthropic_model,
            max_tokens=max_tokens,
            settings=settings,
            cache_ttl=settings.anthropic_cache_ttl,
            output_schema=output_schema,
        )
        with _slots():
            message, _ = _with_key_fallback(lambda client: client.messages.create(**params))
        return _anthropic_result(message)
    if provider == "openai":
        with _slots():
            return _openai_complete(
                system, user, model=model or settings.openai_model, max_tokens=max_tokens, settings=settings,
                output_schema=output_schema,
            )
    if provider == "ollama":
        return _ollama_complete(
            system, user, model=model or settings.ollama_model, max_tokens=max_tokens, settings=settings,
            output_schema=output_schema,
        )
    raise ValueError(f"未知的 provider：{provider!r}")


def complete_many(
    items: Mapping[str, tuple[System, str]],
    *,
    provider: str | None = None,
    model: str | None = None,
    max_tokens: int = 16000,
    settings: Settings | None = None,
    output_schema: Mapping[str, Any] | None = None,
    poll_interval: float = 30.0,
    batch_state: Path | None = None,
) -> dict[str, LLMResult]:
    """大量呼叫，依 use_batch() 分流：Sonnet / Opus（或開啟開關的 Haiku）走 Batches API，其餘並行直接呼叫。

    items 的 key 是 custom_id（批次要求 1-64 個英數、底線或連字號）。
    任一項目失敗時拋出 PartialFailure，成功的結果在 exc.results。

    batch_state：只在實際走 Batches API 時使用。送出批次後立刻把 batch id、custom_id 對照與建立時間寫進這個檔；
    程序中斷後用同一個檔重跑，若請求內容相同且批次還沒過期（建立後 29 天內），就續取該批次而不重送、不重複計費。
    直接呼叫（非 batch）不讀也不寫這個檔。
    """
    settings = settings or get_settings()
    provider = provider or settings.provider
    if provider == "anthropic":
        model = model or settings.anthropic_model
        if use_batch(model, settings):
            return _anthropic_batch(
                items,
                model=model,
                max_tokens=max_tokens,
                settings=settings,
                output_schema=output_schema,
                poll_interval=poll_interval,
                batch_state=batch_state,
            )

    workers = settings.ollama_max_concurrency if provider == "ollama" else settings.max_concurrency
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            custom_id: pool.submit(
                complete,
                system,
                user,
                provider=provider,
                model=model,
                max_tokens=max_tokens,
                settings=settings,
                output_schema=output_schema,
            )
            for custom_id, (system, user) in items.items()
        }
    results: dict[str, LLMResult] = {}
    failures: dict[str, str] = {}
    for custom_id, future in futures.items():
        try:
            results[custom_id] = future.result()
        except Exception as exc:  # SDK 已重試過 429 / 5xx，這裡只收集
            failures[custom_id] = f"{type(exc).__name__}: {exc}"
    if failures:
        raise PartialFailure(results, failures)
    return results


def _client_for_key_index(index: int) -> anthropic.Anthropic:
    """續取批次要用建立它的那把 key（批次屬於建立時的 workspace / key）。"""
    return _anthropic_client() if index == _key_index else _anthropic_client_for(index)


def _read_batch_state(path: Path, digest: str) -> list[dict[str, Any]]:
    """讀出先前送出的批次紀錄；檔案不存在、壞掉或請求內容已不同時回傳空清單（重新送出）。"""
    if not path.exists():
        return []
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
        batches = state["batches"]
        if state["version"] != BATCH_STATE_VERSION:
            raise KeyError("version")
    except (json.JSONDecodeError, KeyError, TypeError):
        logger.warning("batch 狀態檔 %s 無法讀取，忽略並重新送出", path)
        return []
    if state.get("digest") != digest:
        logger.warning("batch 狀態檔 %s 的請求內容與這次不同（prompt、模型或題目變了），忽略並重新送出", path)
        return []
    return batches


def _write_batch_state(path: Path, digest: str, model: str, batches: list[dict[str, Any]]) -> None:
    """原子寫入（暫存檔再 rename），中斷時不會留下半截的 JSON。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {"version": BATCH_STATE_VERSION, "model": model, "digest": digest, "batches": batches}
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _resume_batch(entry: Mapping[str, Any], keys: list[str]) -> tuple[anthropic.Anthropic, str] | None:
    """檢查一筆紀錄的批次是否還能續取；可以就回傳 (client, batch id)，否則回傳 None。"""
    if entry.get("keys") != keys:
        return None
    try:
        created = datetime.fromisoformat(entry["created_at"])
    except (KeyError, ValueError):
        return None
    if datetime.now(timezone.utc) - created > BATCH_RESULT_TTL:
        logger.warning("batch %s 建立於 %s，已超過結果保留期限，重新送出", entry.get("id"), entry["created_at"])
        return None
    client = _client_for_key_index(int(entry.get("key_index", 0)))
    try:
        client.messages.batches.retrieve(entry["id"])
    except anthropic.NotFoundError:
        logger.warning("batch %s 在伺服器上找不到，重新送出", entry["id"])
        return None
    return client, entry["id"]


def _anthropic_batch(
    items: Mapping[str, tuple[System, str]],
    *,
    model: str,
    max_tokens: int,
    settings: Settings,
    output_schema: Mapping[str, Any] | None,
    poll_interval: float,
    batch_state: Path | None = None,
) -> dict[str, LLMResult]:
    requests = [
        Request(
            custom_id=custom_id,
            params=MessageCreateParamsNonStreaming(
                **_anthropic_params(
                    system,
                    user,
                    model=model,
                    max_tokens=max_tokens,
                    settings=settings,
                    cache_ttl=BATCH_CACHE_TTL,
                    output_schema=output_schema,
                )
            ),
        )
        for custom_id, (system, user) in items.items()
    ]
    digest = hashlib.sha256(json.dumps(requests, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()
    saved = _read_batch_state(batch_state, digest) if batch_state else []
    batches = []  # (建立它的 client, batch id)：查詢與取結果要用同一把 key
    records: list[dict[str, Any]] = []  # 寫進狀態檔的紀錄
    for index, start in enumerate(range(0, len(requests), MAX_BATCH_REQUESTS)):
        chunk = requests[start : start + MAX_BATCH_REQUESTS]
        keys = [r["custom_id"] for r in chunk]
        # 前面的批次都續取成功才能續取後面的；一旦有一個不能用，之後的紀錄全部作廢
        resumed = _resume_batch(saved[index], keys) if index == len(records) and index < len(saved) else None
        if resumed:
            logger.info("續取 batch %s（%d 筆），不重新送出", resumed[1], len(chunk))
            batches.append(resumed)
            records.append(saved[index])
            continue
        batch, client = _with_key_fallback(lambda c: c.messages.batches.create(requests=chunk))
        logger.info("建立 batch %s（%d 筆）", batch.id, batch.request_counts.processing)
        batches.append((client, batch.id))
        records.append({"id": batch.id, "key_index": _key_index, "created_at": datetime.now(timezone.utc).isoformat(),
                        "keys": keys})
        if batch_state:  # 送出後立刻記下來：之後任何時間點中斷，都能憑 batch id 取回已計費的結果
            _write_batch_state(batch_state, digest, model, records)

    results: dict[str, LLMResult] = {}
    failures: dict[str, str] = {}
    for client, batch_id in batches:
        while client.messages.batches.retrieve(batch_id).processing_status != "ended":
            time.sleep(poll_interval)
        # 結果順序不定，一律用 custom_id 對應
        for entry in client.messages.batches.results(batch_id):
            outcome = entry.result
            if outcome.type == "succeeded":
                try:
                    results[entry.custom_id] = _anthropic_result(outcome.message)
                except RefusalError as exc:
                    failures[entry.custom_id] = str(exc)
            elif outcome.type == "errored":
                failures[entry.custom_id] = f"errored: {outcome.error.error.type}: {outcome.error.error.message}"
            else:
                failures[entry.custom_id] = outcome.type
    if failures:
        raise PartialFailure(results, failures)
    return results

"""生成人格之上的資料層：特質（traits）、逐月長期記憶（memory）、短期近況（recent）。

全部由 LLM 依凍結的人格生成（f(x) by LLM）；真實事件時間線只當錨點。
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from llm import PartialFailure, complete_many, load_prompt
from personas.narrative import CARD_FIELDS, display_fields

ROOT = Path(__file__).resolve().parents[2]
EVENTS = ROOT / "data" / "events" / "life_events.yaml"
KNOWLEDGE_CUTOFF = "2026-06"  # Claude Haiku 5.5 的訓練資料截止月份；之後只寫個人記憶

TRAITS = ("financial_attention", "optimism", "political_interest", "health_concern", "social_trust", "information_exposure")
TRAITS_SCHEMA = {
    "type": "object",
    "properties": {"rationale": {"type": "string"}, **{t: {"type": "integer"} for t in TRAITS}},
    "required": ["rationale", *TRAITS],
    "additionalProperties": False,
}
STREAM_SCHEMA = {
    "type": "object",
    "properties": {
        "memories": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "month": {"type": "string"},
                    "kind": {"type": "string", "enum": ["financial", "general"]},
                    "scope": {"type": "string", "enum": ["public", "personal"]},
                    "text": {"type": "string"},
                },
                "required": ["month", "kind", "scope", "text"],
                "additionalProperties": False,
            },
        },
        "long_term": {"type": "string"},
    },
    "required": ["memories", "long_term"],
    "additionalProperties": False,
}
RECENT_SCHEMA = {
    "type": "object",
    "properties": {"recent_events": {"type": "array", "items": {"type": "string"}}, "mood": {"type": "string"}},
    "required": ["recent_events", "mood"],
    "additionalProperties": False,
}


def months_between(start: str, end: str) -> list[str]:
    y, m = map(int, start.split("-"))
    out = []
    while f"{y:04d}-{m:02d}" <= end:
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def financial_count(attention: int, n_months: int, low: float = 0.1, high: float = 0.8) -> int:
    """金融記憶的件數：金融在意程度百分等級 1 → low 比例，99 → high 比例（low/high 為超參數）。"""
    share = low + (high - low) * (max(1, min(99, attention)) - 1) / 98
    return round(n_months * share)


def anchors_for(persona: Mapping[str, Any], start: str, end: str, cutoff: str = KNOWLEDGE_CUTOFF) -> list[dict[str, str]]:
    events = yaml.safe_load(EVENTS.read_text(encoding="utf-8"))
    out = []
    for e in events:
        month = str(e["date"])[:7]
        if not (start <= month <= min(end, cutoff)):
            continue
        if e["scope"] == "regional" and persona["county"] not in (e.get("regions") or []):
            continue
        out.append({"date": str(e["date"]), "title": e["title"], "facts": " ".join(str(e["facts"]).split())})
    return out


def _card(narrative: Mapping[str, str]) -> list[tuple[str, str]]:
    return [(label, narrative[key]) for key, label in CARD_FIELDS.items() if narrative.get(key)]


def _run(items: dict[str, tuple], schema: dict, check: Callable[[str, dict], list[str]], retries: int = 2,
         max_tokens: int = 6000, cache: Path | None = None, model: str | None = None, settings: Any = None,
         ) -> tuple[dict[str, dict], dict[str, str], dict[str, int]]:
    """呼叫並檢查；不合格的重跑，最多 retries 次。回傳 (結果, 仍失敗的原因, usage)。

    cache：合格結果逐筆追加到這個 jsonl（以 persona_id 與 prompt 內容的 hash 為鍵），重跑時直接沿用。
    """
    done: dict[str, dict] = {}
    problems: dict[str, str] = {}
    usage = {"input": 0, "output": 0, "cache_read": 0, "calls": 0}
    keys = {pid: hashlib.sha256(json.dumps(items[pid], ensure_ascii=False).encode()).hexdigest() for pid in items}
    if cache and cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if keys.get(row["persona_id"]) == row["key"]:
                done[row["persona_id"]] = row["data"]
    pending = {pid: item for pid, item in items.items() if pid not in done}
    for _ in range(retries + 1):
        if not pending:
            break
        try:
            results, failures = complete_many(pending, model=model, output_schema=schema, max_tokens=max_tokens, settings=settings), {}
        except PartialFailure as exc:
            results, failures = exc.results, dict(exc.failures)
        problems = dict(failures)
        for pid, r in results.items():
            usage["input"] += r.input_tokens
            usage["output"] += r.output_tokens
            usage["cache_read"] += r.cache_read_tokens
            usage["calls"] += 1
            try:
                data = json.loads(r.text)
            except json.JSONDecodeError as exc:
                problems[pid] = f"JSON 解析失敗：{exc}"
                continue
            issues = check(pid, data)
            if issues:
                problems[pid] = "; ".join(issues)
            else:
                done[pid] = data
                if cache:
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    with cache.open("a", encoding="utf-8", newline="\n") as f:
                        f.write(json.dumps({"persona_id": pid, "key": keys[pid], "data": data}, ensure_ascii=False) + "\n")
        pending = {pid: items[pid] for pid in problems}
    return done, problems, usage


def generate_traits(personas: Sequence[Mapping[str, Any]], cache: Path | None = None, model: str | None = None):
    prompt = load_prompt("memory/traits")
    items = {}
    for p in personas:
        rp = prompt.render(persona=display_fields(p), narrative=p["narrative"], card=_card(p["narrative"]))
        items[p["persona_id"]] = (rp.system, rp.user)

    def check(_pid: str, data: dict) -> list[str]:
        return [f"{t} 超出 1–99" for t in TRAITS if not 1 <= data[t] <= 99]

    return _run(items, TRAITS_SCHEMA, check, max_tokens=2000, cache=cache, model=model)


def generate_streams(personas: Sequence[Mapping[str, Any]], traits: Mapping[str, Mapping[str, Any]], start: str, end: str,
                     low: float = 0.1, high: float = 0.8, cutoff: str = KNOWLEDGE_CUTOFF, cache: Path | None = None):
    prompt = load_prompt("memory/stream")
    months = months_between(start, end)
    by_id = {p["persona_id"]: p for p in personas}
    targets, items = {}, {}
    for p in personas:
        target = financial_count(traits[p["persona_id"]]["financial_attention"], len(months), low, high)
        targets[p["persona_id"]] = target
        rp = prompt.render(knowledge_cutoff=cutoff, persona=display_fields(p), narrative=p["narrative"],
                           traits=traits[p["persona_id"]], months=months, financial_count=target,
                           anchors=anchors_for(p, start, end, cutoff))
        items[p["persona_id"]] = (rp.system, rp.user)

    def check(pid: str, data: dict) -> list[str]:
        issues = []
        got = [m["month"] for m in data["memories"]]
        if got != months:
            issues.append(f"月份不符（{len(got)} 件）")
        fin = sum(m["kind"] == "financial" for m in data["memories"])
        if abs(fin - targets[pid]) > 2:
            issues.append(f"financial {fin} 件，應為 {targets[pid]}")
        late_public = [m["month"] for m in data["memories"] if m["scope"] == "public" and m["month"] > cutoff]
        if late_public:
            issues.append(f"截止日後出現公共事件 {late_public}")
        return issues

    done, problems, usage = _run(items, STREAM_SCHEMA, check, cache=cache)
    for pid in done:
        done[pid]["financial_target"] = targets[pid]
    return done, problems, usage, {"months": months, "low": low, "high": high, "cutoff": cutoff, "n_people": len(by_id)}


def generate_recent(personas: Sequence[Mapping[str, Any]], streams: Mapping[str, Mapping[str, Any]], period: str, as_of: str,
                    last_k: int = 3, cache: Path | None = None):
    """period 例如 2026-10；as_of 為給模型看的時點描述，例如「2026 年 10 月中旬」。"""
    prompt = load_prompt("memory/recent")
    items = {}
    for p in personas:
        memories = [m for m in streams.get(p["persona_id"], {}).get("memories", []) if m["month"] < period][-last_k:]
        rp = prompt.render(persona=display_fields(p), narrative=p["narrative"], as_of=as_of, last_memories=memories)
        items[p["persona_id"]] = (rp.system, rp.user)

    def check(_pid: str, data: dict) -> list[str]:
        return [] if 1 <= len(data["recent_events"]) <= 4 else [f"近況 {len(data['recent_events'])} 件"]

    return _run(items, RECENT_SCHEMA, check, max_tokens=2000, cache=cache)

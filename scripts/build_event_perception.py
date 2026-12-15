"""外部事件的感知層：每則事件一次 Haiku 呼叫，改寫成一般民眾接觸到的版本，並判斷一般家庭會不會注意（data/events/perception/<名稱>.json）。

只能追加：已經有的事件不重做，要改就出新名稱。施測時 RunConfig.events_perception=<名稱>。

uv run python scripts/build_event_perception.py --events shocks,recent_events_2026,life_events --since 2025-01-01 --name perceived-v1
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import replace

from llm import get_settings, load_prompt
from memory.events import AUDIENCES, CHANNELS, PERCEPTION_DIR, events_for
from memory.generate import _run

EFFORT = "high"
DIGITS = re.compile(r"[0-9０-９]")


def schema() -> dict:
    version = {"type": "object", "additionalProperties": False, "required": ["channel", "text"],
               "properties": {"channel": {"type": "string", "enum": list(CHANNELS)}, "text": {"type": "string"}}}
    return {"type": "object", "additionalProperties": False, "required": ["household_salience", "audiences", "versions"],
            "properties": {"household_salience": {"type": "integer", "enum": [1, 2, 3]},
                           "audiences": {"type": "array", "items": {"type": "string", "enum": list(AUDIENCES)}},
                           "versions": {"type": "array", "items": version}}}


def check(_: str, data: dict) -> list[str]:
    issues = []
    texts = [v["text"] for v in data["versions"]]
    if len(texts) != 3:
        issues.append(f"版本數 {len(texts)}，應為 3")
    issues += [f"有阿拉伯數字：{t}" for t in texts if DIGITS.search(t)]
    issues += [f"超過 40 字：{t}" for t in texts if len(t) > 40]
    if len({v["channel"] for v in data["versions"]}) == 1:
        issues.append("三個版本的管道都一樣")
    return issues


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", required=True, help="事件規格，例如 shocks,recent_events_2026")
    parser.add_argument("--since", default="", help="只處理這天以後的事件（YYYY-MM-DD）")
    parser.add_argument("--name", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    path = PERCEPTION_DIR / f"{args.name}.json"
    prompt = load_prompt("memory/event_perception")
    versions = {t.id: t.version for t in prompt.templates}
    store = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"model": "", "effort": EFFORT, "prompt_versions": versions, "events": {}}
    if store["prompt_versions"] != versions:
        raise SystemExit(f"{path.name} 是用 prompt {store['prompt_versions']} 產生的，現在是 {versions}；請用新名稱")
    todo = [e for e in events_for(args.events) if str(e["date"]) >= args.since and e["id"] not in store["events"]]
    print(f"{len(store['events'])} 則已有；要新做 {len(todo)} 則")
    if args.dry_run or not todo:
        return 0
    items = {}
    for e in todo:
        facts = e.get("facts") or ""
        rp = prompt.render(audiences=list(AUDIENCES), channels=list(CHANNELS), date=str(e["date"]), title=e["title"],
                           facts=" ".join(facts) if isinstance(facts, list) else str(facts).strip())
        items[e["id"]] = (rp.system, rp.user)
    settings = replace(get_settings(), anthropic_effort=EFFORT)
    done, problems, usage = _run(items, schema(), check, settings=settings, max_tokens=4000)
    for e in todo:
        if e["id"] in done:
            store["events"][e["id"]] = done[e["id"]]
            d = done[e["id"]]
            print(f"{e['id']:<40} 注意度 {d['household_salience']}  對象 {'、'.join(d['audiences']) or '—'}")
            for v in d["versions"]:
                print(f"    （{v['channel']}）{v['text']}")
    store["model"] = settings.anthropic_model
    store["events"] = dict(sorted(store["events"].items()))
    PERCEPTION_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(store, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"寫入 {path}；呼叫 {usage['calls']} 次，輸入 {usage['input']:,}、輸出 {usage['output']:,} tokens")
    for k, why in problems.items():
        print(f"仍不合格：{k}：{why}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

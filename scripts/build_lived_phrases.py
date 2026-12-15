"""生活經驗層：每個（項目、等級）用 Haiku 寫三種一般人的說法，存成 data/lived/phrases-<版本>.json。和月份無關，只做一次。

uv run python scripts/build_lived_phrases.py [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import replace
from pathlib import Path

import yaml

from llm import get_settings, load_prompt
from memory.generate import _run

ROOT = Path(__file__).resolve().parents[1]
RULES = ROOT / "configs" / "lived_rules.yaml"
DIGITS = re.compile(r"[0-9０-９%％]")
# 每句都要講到項目本身（避免「股票帳戶差不多」被寫成便當價錢）
KEYWORDS = {
    "food": ("菜", "便當", "外食", "吃", "餐", "市場", "超市"), "vegetable": ("菜",), "fuel": ("油",), "rent": ("租",),
    "job_hours": ("班", "工作", "公司", "忙", "案子", "報告"), "job_wage": ("薪",), "furlough": ("無薪假", "減班", "排班", "停工"),
    "stock": ("股",), "mortgage": ("房貸",),
}


def check(key: str, data: dict) -> list[str]:
    texts = data["phrases"]
    issues = [] if len(texts) == 3 else [f"說法數 {len(texts)}，應為 3"]
    words = KEYWORDS[key.split("|", 1)[0]]
    issues += [f"沒有講到項目本身：{t}" for t in texts if not any(w in t for w in words)]
    issues += [f"有數字：{t}" for t in texts if DIGITS.search(t)]
    return issues + [f"超過 30 字：{t}" for t in texts if len(t) > 30]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    rules = yaml.safe_load(RULES.read_text(encoding="utf-8"))
    out = ROOT / "data" / "lived" / f"phrases-{rules['version']}.json"
    prompt = load_prompt("memory/lived_phrase")
    items = {}
    for key, item in rules["items"].items():
        for _, level in item["levels"]:
            if level:
                rp = prompt.render(label=item["label"], level=level)
                items[f"{key}|{level}"] = (rp.system, rp.user)
    print(f"{len(items)} 個（項目、等級）")
    if args.dry_run:
        return 0
    schema = {"type": "object", "additionalProperties": False, "required": ["phrases"],
              "properties": {"phrases": {"type": "array", "items": {"type": "string"}}}}
    done, problems, usage = _run(items, schema, check, settings=replace(get_settings(), anthropic_effort="high"), max_tokens=3000)
    phrases: dict[str, dict[str, list[str]]] = {}
    for k in items:
        if k in done:
            key, level = k.split("|", 1)
            phrases.setdefault(key, {})[level] = done[k]["phrases"]
            print(f"{key:<10} {level:<14} " + " ／ ".join(done[k]["phrases"]))
    for k, why in problems.items():
        print(f"仍不合格：{k}：{why}")
    if problems:
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"version": rules["version"], "model": get_settings().anthropic_model,
                               "prompt_versions": {t.id: t.version for t in prompt.templates}, "phrases": phrases},
                              ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"寫入 {out}；呼叫 {usage['calls']} 次")
    return 0


if __name__ == "__main__":
    sys.exit(main())

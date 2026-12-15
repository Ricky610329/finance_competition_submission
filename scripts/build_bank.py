"""建立記憶池（每個真實月份一池候選記憶）與角色層。

uv run python scripts/build_bank.py bank --start 2019-01 --end 2026-10 --model claude-sonnet-5-5
uv run python scripts/build_bank.py bank --pilot-month 2025-04 --model claude-sonnet-5-5   # 試跑一個月
uv run python scripts/build_bank.py roles
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from llm import get_settings, load_prompt
from memory import bank as mb
from memory.generate import months_between
from memory.layers import freeze_layer
from personas.store import active_set_id, load_persona_set

ROOT = Path(__file__).resolve().parents[1]


def _versions(prompt_id: str) -> dict[str, int]:
    return {t.id: t.version for t in load_prompt(prompt_id).templates}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["bank", "roles"])
    parser.add_argument("--start", default="2019-01")
    parser.add_argument("--end", default="2026-10")
    parser.add_argument("--model", default=None)
    parser.add_argument("--pilot-month", default="")
    parser.add_argument("--version", default="v1")
    args = parser.parse_args()
    cache_dir = ROOT / "outputs" / "layers_build"

    if args.what == "roles":
        set_id = active_set_id()
        done, problems, usage = mb.generate_roles(load_persona_set(set_id), cache=cache_dir / set_id / f"roles-{args.version}.jsonl")
        print(f"完成 {len(done)}，問題 {len(problems)}；usage {usage}")
        if problems:
            return 1
        folder = freeze_layer(set_id, f"roles-{args.version}", done,
                              {"roles": list(mb.ROLES), "prompt_versions": _versions("memory/roles"),
                               "model": get_settings().anthropic_model, "usage": usage})
        print(f"凍結完成：{folder}")
        return 0

    months = [args.pilot_month] if args.pilot_month else months_between(args.start, args.end)
    # 快取在同一個檔案：之後補月份或重跑時，已生成的批次直接沿用
    cache = cache_dir / "bank" / f"bank-{args.version}.jsonl"
    by_month, problems, usage = mb.generate_bank(months, model=args.model, cache=cache)
    for month in months:
        items = by_month.get(month, [])
        count = lambda key, value: sum(i[key] == value for i in items)
        print(f"{month}：{len(items)} 則（public {count('scope', 'public')}、financial {count('kind', 'financial')}）")
    print(f"問題 {len(problems)}：{list(problems.items())[:5]}；usage {usage}")
    if args.pilot_month or problems:
        return 0 if args.pilot_month else 1
    folder = mb.freeze_bank(f"bank-{args.version}", by_month,
                            {"model": args.model or get_settings().anthropic_model, "cutoff": mb.KNOWLEDGE_CUTOFF,
                             "roles_match": "all" if load_prompt("memory/bank").system[-1].version >= 2 else "any",
                             "prompt_versions": _versions("memory/bank"), "usage": usage})
    print(f"凍結完成：{folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

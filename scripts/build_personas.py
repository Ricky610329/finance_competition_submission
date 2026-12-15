"""建立並凍結人格集：官方邊際抽樣 → 量化驗證 → LLM 繁中敘事 → 一致性與多樣性檢查 → 凍結。

uv run python scripts/build_personas.py --structured-only   # 只抽樣與驗證，不呼叫 LLM
uv run python scripts/build_personas.py --pilot 50           # 敘事試跑，結果寫到 outputs/，不凍結
uv run python scripts/build_personas.py                      # 全部生成並凍結成 data/personas/<set_id>/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from llm import get_settings, load_prompt
from personas import narrative as nar
from personas.sampler import SamplerConfig, sample_personas
from personas.store import CONFIG_PATH, freeze
from personas.validate import target_population, validate_personas

ROOT = Path(__file__).resolve().parents[1]
CURATED = ROOT / "data" / "curated"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261107)
    parser.add_argument("--set-id", default="tw-adult-v2")
    parser.add_argument("--structured-only", action="store_true")
    parser.add_argument("--pilot", type=int, default=0)
    args = parser.parse_args()

    joint = pd.read_parquet(CURATED / "joint_20plus.parquet")
    single_age = pd.read_parquet(CURATED / "single_age.parquet")
    labor = pd.read_parquet(CURATED / "labor_status.parquet")
    config = SamplerConfig(n=args.n, seed=args.seed)
    personas = sample_personas(joint, single_age, labor, config)
    validation = validate_personas(personas, target_population(joint, labor))
    print(json.dumps(validation, ensure_ascii=False, indent=2))
    if not validation["passed"]:
        print("結構化欄位驗證未通過")
        return 1
    records = personas.to_dict("records")
    if args.structured_only:
        return 0

    if args.pilot:
        sample = records[: args.pilot]
        narratives, results, failures = nar.generate(sample)
        out = ROOT / "outputs" / "personas_pilot" / args.set_id
        out.mkdir(parents=True, exist_ok=True)
        with (out / "narratives.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for p in sample:
                f.write(json.dumps({**p, "narrative": narratives.get(p["persona_id"])}, ensure_ascii=False) + "\n")
        problems = {pid: nar.consistency_problems(p, narratives[pid]) for p in sample if (pid := p["persona_id"]) in narratives}
        print("失敗：", failures)
        print("矛盾：", {k: v for k, v in problems.items() if v})
        print("多樣性：", nar.diversity(narratives))
        print("usage：", sum(r.input_tokens for r in results.values()), sum(r.output_tokens for r in results.values()),
              sum(r.cache_read_tokens for r in results.values()))
        print(f"寫入 {out / 'narratives.jsonl'}")
        return 0

    narratives, usage = nar.generate_all(records, ROOT / "outputs" / "personas_build" / args.set_id / "narratives_cache.jsonl")
    missing = [r["persona_id"] for r in records if r["persona_id"] not in narratives]
    if missing:
        print(f"{len(missing)} 位人格沒有合格的敘事，不凍結：{missing[:10]}")
        return 1
    validation["narrative_diversity"] = nar.diversity(narratives)
    for r in records:
        r["narrative"] = narratives[r["persona_id"]]

    settings = get_settings()
    lock = ROOT / "configs" / "sources.lock.json"
    manifest = {
        "sampler": config.to_dict(),
        "sources_lock_sha256": hashlib.sha256(lock.read_bytes().replace(b"\r\n", b"\n")).hexdigest() if lock.exists() else None,
        "narrative_prompt_versions": dict(load_prompt(nar.PROMPT_ID).render(persona=nar.display_fields(records[0]), attributes=[]).versions),
        "narrative_model": settings.anthropic_model,
        "narrative_effort": settings.anthropic_effort,
        "narrative_usage": usage,
    }
    folder = freeze(args.set_id, records, manifest=manifest, validation=validation)
    CONFIG_PATH.write_text(f"# 所有實驗讀這份凍結的人格集\nactive: {args.set_id}\n", encoding="utf-8", newline="\n")
    print(f"凍結完成：{folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""通用的開關對照：任選指標，比較「現行路由」與「改了某些設定」的結果（同一批人格配對 bootstrap）。

實驗 8（持有狀態層）、實驗 10（生活知識層）都用這支重現；也可以用來對特定幾個金融指標做針對性的調整。
沒跑過的設定會呼叫 API（先用 --dry-run 看會跑哪些）。

uv run python scripts/experiments/ablate.py --variant life_layer=life-v2 holdings_layer= --out docs/experiments/life_v2.json
uv run python scripts/experiments/ablate.py --indicators mohw_elderly_insurance_2022 tfls_insurance_2024 \\
    --base holdings_layer= --variant holdings_layer=holdings-v1 --out docs/experiments/holdings_v1.json
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import yaml

from personas.store import active_set_id, load_persona_set
from survey.bootstrap import paired_bootstrap, run_matrix
from survey.evaluate import evaluate
from survey.indicators import list_indicators, load_indicator
from survey.routing import ROUTING, config_for
from survey.runner import DEFAULT_MAX_TOKENS, OUTPUTS, RunConfig, build_items, check_reusable, run

ROOT = Path(__file__).resolve().parents[2]


def _overrides(pairs: list[str]) -> dict:
    types = {f.name: f.type for f in fields(RunConfig)}
    out = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        if key not in types:
            raise SystemExit(f"RunConfig 沒有欄位 {key}")
        kind = types[key]
        out[key] = (value == "true" if kind == "bool" else int(value) if kind in ("int", "int | None") and value
                    else None if kind == "int | None" else float(value) if kind == "float"
                    else tuple(v for v in value.split(",") if v) if kind.startswith("tuple") else value)
    return out


def _role(indicator_id: str) -> str:
    protocol = (yaml.safe_load(ROUTING.read_text(encoding="utf-8")) or {}).get("protocol") or {}
    return "dev" if indicator_id in (protocol.get("dev") or []) else "heldout" if indicator_id in (protocol.get("heldout") or []) else "new"


def _needs_run(config, retry_failures: bool, prompt_digest: str | None = None) -> bool:
    """run.json 存在才算完成；加 --retry-failures 時，有失敗紀錄的已完成 run 也要過一次 run()。

    沿用已完成的 run 前，先和 run() 用同一套檢查（prompt 摘要、模型、檔位、provider、max_tokens）；
    不一致就拋錯，不會悄悄拿舊設定的答案來打分數。
    """
    meta_path = OUTPUTS / config.run_id / "run.json"
    if not meta_path.exists():
        return True
    check_reusable(OUTPUTS / config.run_id, config, prompt_digest=prompt_digest, max_tokens=DEFAULT_MAX_TOKENS)
    return retry_failures and bool(json.loads(meta_path.read_text(encoding="utf-8")).get("failures"))


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser()
    parser.add_argument("--indicators", nargs="+", default=None, help="預設全部指標")
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--base", nargs="*", default=[], help="對照組在現行路由上改的設定，例如 life_layer=")
    parser.add_argument("--variant", nargs="+", required=True, help="實驗組在對照組上改的設定，例如 life_layer=life-v2 holdings_layer=")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", default="")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--retry-failures", action="store_true", help="已完成的 run 若有失敗的人，只重送失敗者（預設只警告）")
    args = parser.parse_args()

    set_id = active_set_id()
    personas = load_persona_set(set_id)
    people = {p["persona_id"]: p for p in personas}
    base_set, variant_set = _overrides(args.base), _overrides(args.variant)
    pairs, same, digests = {}, set(), {}
    for i in args.indicators or list_indicators():
        a = replace(config_for(load_indicator(i), set_id, args.n), **base_set)
        b = replace(a, **variant_set)
        pairs[i] = (a, b)
        digests[a.run_id], digests[b.run_id] = (build_items(personas, c)[1]["prompt_digest"] for c in (a, b))
        # 兩組送出的提示完全相同（例如篩選後沒有任何相關的生活事實）：不重跑，直接視為沒有差異
        if digests[a.run_id] == digests[b.run_id]:
            same.add(i)
    todo = [c for i, pair in pairs.items() for c in (pair[:1] if i in same else pair)
            if _needs_run(c, args.retry_failures, digests[c.run_id])]
    print(f"提示與對照組完全相同、不重跑：{sorted(same)}")
    print(f"{len(pairs)} 個指標；需要新跑 {len(todo)} 個 run：", *[c.run_id for c in todo], sep="\n  ")
    if args.dry_run:
        return 0
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(lambda c: run(personas, c, retry_failures=args.retry_failures), todo))

    rows = []
    for i, (a, b) in pairs.items():
        ind = load_indicator(i)
        _, sa = evaluate(OUTPUTS / a.run_id, people, ind)
        if i in same:
            sb, d = sa, {"delta": 0.0, "lo": 0.0, "hi": 0.0}
        else:
            _, sb = evaluate(OUTPUTS / b.run_id, people, ind)
            d = paired_bootstrap(run_matrix(OUTPUTS / a.run_id, ind, people), run_matrix(OUTPUTS / b.run_id, ind, people), ind)["total_tvd"]
        rows.append({"id": i, "role": _role(i), "domain": ind.domain, "base": sa["total_tvd"], "variant": sb["total_tvd"],
                     "delta": d["delta"], "lo": d["lo"], "hi": d["hi"], "same_prompt": i in same,
                     "base_run": a.run_id, "variant_run": a.run_id if i in same else b.run_id})
        mark = "✓" if d["hi"] < 0 else "✗" if d["lo"] > 0 else " "
        print(f"{i:<32} {rows[-1]['role']:<8} {sa['total_tvd']:.3f} → {sb['total_tvd']:.3f} {mark} Δ {d['delta']:+.3f} [{d['lo']:+.3f},{d['hi']:+.3f}]")
    summary = {}
    for role in ("dev", "heldout", "new"):
        sub = [r for r in rows if r["role"] == role]
        if sub:
            summary[role] = {"n": len(sub), "base": float(np.mean([r["base"] for r in sub])), "variant": float(np.mean([r["variant"] for r in sub])),
                             "better": sum(r["hi"] < 0 for r in sub), "worse": sum(r["lo"] > 0 for r in sub)}
            s = summary[role]
            print(f"{role}：{s['n']} 個，平均 TVD {s['base']:.3f} → {s['variant']:.3f}；顯著變好 {s['better']}、顯著變差 {s['worse']}")
    if args.out:
        out = ROOT / args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"base": base_set, "variant": variant_set, "n": args.n, "summary": summary, "rows": rows},
                                  ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(f"寫入 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

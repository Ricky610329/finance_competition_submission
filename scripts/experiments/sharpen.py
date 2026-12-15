"""實驗 9：彙總前先銳化（每人各選項的可能性做 p^(1/T) 再正規化）。只讀已完成的 run，不呼叫 API。

uv run python scripts/experiments/sharpen.py --base life_layer= --out docs/experiments/sharpen.json
（--base 在現行路由上改設定；實驗 9 當時的路由沒有生活知識層，所以用 life_layer= 重現）
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np

from ablate import _overrides, _role
from personas.store import active_set_id, load_persona_set
from survey.evaluate import evaluate
from survey.indicators import list_indicators, load_indicator
from survey.routing import config_for
from survey.runner import OUTPUTS

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--temps", type=float, nargs="+", default=[1.0, 0.7, 0.5, 0.3])
    parser.add_argument("--base", nargs="*", default=[])
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    set_id = active_set_id()
    people = {p["persona_id"]: p for p in load_persona_set(set_id)}
    base = _overrides(args.base)
    rows = []
    for i in list_indicators():
        ind = load_indicator(i)
        cfg = replace(config_for(ind, set_id, args.n), **base)
        if not (OUTPUTS / cfg.run_id / "responses.jsonl").exists():
            print("缺少", cfg.run_id)
            continue
        tvd = {str(t): evaluate(OUTPUTS / cfg.run_id, people, ind, temperature=t)[1]["total_tvd"] for t in args.temps}
        rows.append({"id": i, "role": _role(i), "tvd": tvd})
        print(f"{i:<32} " + "  ".join(f"T{t}:{v:.3f}" for t, v in tvd.items()))
    summary = {role: {t: float(np.mean([r["tvd"][str(t)] for r in rows if r["role"] == role])) for t in args.temps}
               for role in ("dev", "heldout", "new") if any(r["role"] == role for r in rows)}
    for role, by_t in summary.items():
        print(role, "  ".join(f"T{t}:{v:.3f}" for t, v in by_t.items()))
    if args.out:
        (ROOT / args.out).write_text(json.dumps({"base": base, "summary": summary, "rows": rows}, ensure_ascii=False, indent=1) + "\n",
                                     encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

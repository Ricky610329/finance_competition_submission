"""邊界測試：把人格放進某種當下狀態（data/states/states.yaml），看決策怎麼移動，和「狀態正常」的同一批人配對比較。

每個條件的水準：有序題用選項序號的期望值（1 起算），二元題用第一個選項的機率；
各現象（data/indicators/phenomena.yaml）的效果量也在每個狀態下重算。沒跑過的條件會呼叫 API（Haiku medium）。

uv run python scripts/experiments/boundary.py --conditions be_risk_gain be_loss_aversion_mixed be_present_bias_now be_present_bias_future \\
    --out docs/experiments/boundary_r1.json
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from personas.store import active_set_id, load_persona_set
from survey.bootstrap import run_matrix
from survey.indicators import load_indicator
from survey.phenomena import load_phenomena, simulated_effect
from survey.runner import OUTPUTS, RunConfig, run

ROOT = Path(__file__).resolve().parents[2]
STATES = ROOT / "data" / "states" / "states.yaml"


def level(m, ind) -> tuple[str, dict[str, float]]:
    """每位人格在主要題目上的水準：有序題＝選項序號期望值，二元／名目題＝第一個選項的機率。"""
    q = next(q for q in ind.questions if q.primary)
    probs = m.probs[q.key] / m.probs[q.key].sum(axis=1, keepdims=True)
    if q.ordinal:
        values = probs @ np.arange(1, probs.shape[1] + 1)
        label = f"{q.key}：選項序號期望值（1＝{q.ask_options[0]}，{probs.shape[1]}＝{q.ask_options[-1]}）"
    else:
        values = probs[:, 0]
        label = f"{q.key}：選「{q.ask_options[0]}」的機率"
    return label, dict(zip(m.ids, values))


def paired(a: dict[str, float], b: dict[str, float], reps: int = 1000, seed: int = 0) -> dict[str, float]:
    ids = sorted(set(a) & set(b))
    d = np.array([b[i] - a[i] for i in ids])
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (reps, len(d)))].mean(axis=1)
    return {"delta": float(d.mean()), "lo": float(np.percentile(boots, 2.5)), "hi": float(np.percentile(boots, 97.5)), "n": len(ids)}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser()
    parser.add_argument("--states", nargs="+", default=None, help="預設全部狀態")
    parser.add_argument("--conditions", nargs="+", required=True)
    parser.add_argument("--n", type=int, default=150)
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    set_id = active_set_id()
    personas = load_persona_set(set_id)
    people = {p["persona_id"]: p for p in personas}
    states = args.states or list(yaml.safe_load(STATES.read_text(encoding="utf-8")))
    if "control" not in states:
        states = ["control", *states]
    cfg = lambda c, s: RunConfig(indicator=c, persona_set=set_id, n=args.n, frame="roleplay", effort=args.effort, state=s)
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(lambda pair: run(personas, cfg(*pair)), [(c, s) for c in args.conditions for s in states]))

    inds = {c: load_indicator(c) for c in args.conditions}
    mats = {(c, s): run_matrix(OUTPUTS / cfg(c, s).run_id, inds[c], people) for c in args.conditions for s in states}
    levels, out = {}, {"n": args.n, "effort": args.effort, "conditions": {}, "phenomena": {}}
    for c in args.conditions:
        rows = {}
        for s in states:
            label, levels[(c, s)] = level(mats[(c, s)], inds[c])
            rows[s] = {"mean": float(np.mean(list(levels[(c, s)].values())))}
            if s != "control":
                rows[s] |= paired(levels[(c, "control")], levels[(c, s)])
        out["conditions"][c] = {"measure": label, "states": rows}
        print(f"\n{c}｜{label}")
        for s, r in rows.items():
            mark = "" if s == "control" else ("↑" if r["lo"] > 0 else "↓" if r["hi"] < 0 else "·")
            extra = "" if s == "control" else f"  Δ {r['delta']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}] {mark}"
            print(f"  {s:<14} {r['mean']:.3f}{extra}")
    for ph in load_phenomena():
        if not set(ph.conditions) <= set(args.conditions) or len(ph.conditions) < 2:
            continue
        human = (ph.human.get("twin2k500") or {}).get("value")
        eff = {s: simulated_effect(ph, {c: mats[(c, s)] for c in ph.conditions}, {c: inds[c] for c in ph.conditions}) for s in states}
        out["phenomena"][ph.id] = {"name": ph.name, "human": human, "states": eff}
        print(f"\n{ph.name}（人類 {human}）：" + "  ".join(f"{s} {e['value']:+.2f}" for s, e in eff.items()))
    if args.out:
        (ROOT / args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

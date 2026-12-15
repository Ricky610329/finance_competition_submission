"""選擇型情境（docs/scenarios/applications.md）的分析：每個條件下所有選項的比例，依年齡與「目前已有」拆開，加上對比因子的配對差。

和 run_scenario.py 用同樣的 RunConfig（roleplay、effort、生活知識層），只讀已完成的 run，不呼叫 API。

uv run python scripts/experiments/scenario_choices.py card_rebate_choice [--n 300]
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

from personas.store import active_set_id, load_persona_set
from survey.bootstrap import run_matrix
from survey.indicators import load_indicator
from survey.runner import OUTPUTS, RunConfig
from survey.scenarios import expand, load_scenario, mean_ci, option_share

ROOT = Path(__file__).resolve().parents[2]
AGE_BANDS = [("20–34 歲", 20, 34), ("35–49 歲", 35, 49), ("50 歲以上", 50, 200)]


def shares(scenario_id: str, n: int, effort: str, life_layer: str) -> tuple[dict, list[dict]]:
    sc = load_scenario(scenario_id)
    a = sc["analysis"]
    options = a.get("show_options") or a["accept"]
    set_id = active_set_id()
    people = {p["persona_id"]: p for p in load_persona_set(set_id)}
    rows = []
    for c in expand(scenario_id):
        cfg = RunConfig(indicator=c.id, persona_set=set_id, n=n, frame="roleplay", effort=effort, life_layer=life_layer)
        run_dir = OUTPUTS / cfg.run_id
        if not (run_dir / "responses.jsonl").exists():
            raise SystemExit(f"缺少 run：{cfg.run_id}")
        ind = load_indicator(c.id)
        m = run_matrix(run_dir, ind, people)
        per_opt = {o: option_share(m, ind, a["question"], [o]) for o in options}
        hold = option_share(m, ind, a["holding_question"], [a["holding_option"]]) if a.get("holding_question") else {}
        for pid in m.ids:
            rows.append({"persona_id": pid, "age": people[pid]["age"], **c.factors, "hold": hold.get(pid, np.nan),
                         **{f"opt:{o}": per_opt[o][pid] for o in options}})
    return sc, rows


def summarize(sc: dict, rows: list[dict]) -> dict:
    a = sc["analysis"]
    options = a.get("show_options") or a["accept"]
    curve, contrast = a["curve"], a.get("contrast")
    levels = sc["factors"][curve]
    out = {"options": options, "curve": curve, "contrast": contrast, "by_level": [], "by_age": [], "contrast_effect": []}
    for lv in levels:
        sub = [r for r in rows if r[curve] == lv]
        out["by_level"].append({"level": lv, "n": len({r["persona_id"] for r in sub}),
                                **{o: mean_ci([r[f"opt:{o}"] for r in sub]) for o in options}})
        for name, lo, hi in AGE_BANDS:
            band = [r for r in sub if lo <= r["age"] <= hi]
            if band:
                out["by_age"].append({"level": lv, "age": name, "n": len({r["persona_id"] for r in band}),
                                      **{o: float(np.mean([r[f"opt:{o}"] for r in band])) for o in options}})
    if contrast:
        first, second = sc["factors"][contrast][:2]
        for lv in levels:
            by_pid = {}
            for r in rows:
                if r[curve] == lv:
                    by_pid.setdefault(r["persona_id"], {})[r[contrast]] = r[f"opt:{options[0]}"]
            diffs = [d[second] - d[first] for d in by_pid.values() if first in d and second in d]
            out["contrast_effect"].append({"level": lv, "option": options[0], "first": first, "second": second, "diff": mean_ci(diffs)})
    held = [r["hold"] for r in rows if not np.isnan(r["hold"])]
    out["holding_share"] = float(np.mean(held)) if held else None
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario")
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--life-layer", default="life-v2")
    args = parser.parse_args()
    sc, rows = shares(args.scenario, args.n, args.effort, args.life_layer)
    res = summarize(sc, rows)
    pct = lambda v: f"{100 * v[0]:4.1f}%"  # noqa: E731
    print(f"{sc['title']}（{res['curve']}）")
    print("水準 | n | " + " | ".join(res["options"]))
    for r in res["by_level"]:
        print(f"{r['level']} | {r['n']} | " + " | ".join(pct(r[o]) for o in res["options"]))
    for r in res["contrast_effect"]:
        d = r["diff"]
        print(f"對比 {r['second']} − {r['first']}（{r['option']}）@{r['level']}：{100 * d[0]:+.1f} [{100 * d[1]:+.1f}, {100 * d[2]:+.1f}] 個百分點")
    if res["holding_share"] is not None:
        print(f"自報目前已有：{100 * res['holding_share']:.1f}%")
    out = ROOT / "docs" / "experiments" / f"scenario_{args.scenario}.json"
    out.write_text(json.dumps({"scenario": args.scenario, "n": args.n, **res}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

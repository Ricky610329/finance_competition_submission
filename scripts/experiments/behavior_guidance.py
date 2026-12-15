"""行為經濟：能不能用提示叫模型「變笨」。

- 作答指示 own_knowledge（請用這個人自己的知識作答）：Linda、紅杉樹錨定、非洲錨定，加 Allais 當對照組；
- 去熟悉化：Linda 換成台灣人物與職業（be_conj_defam_*，人類對照沿用 Linda）。
新條件用前 150 人，和原本 300 人 run 中的同一批人配對比較；倍數＝模擬效果 ÷ 人類效果。
沒跑過的條件會呼叫 API（Haiku medium）。

uv run python scripts/experiments/behavior_guidance.py --out docs/experiments/behavior_guidance.json
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from personas.store import active_set_id, load_persona_set
from survey.bootstrap import RunMatrix, run_matrix
from survey.indicators import load_indicator
from survey.phenomena import load_phenomena, simulated_effect
from survey.runner import OUTPUTS, RunConfig, run

ROOT = Path(__file__).resolve().parents[2]
GUIDED = ["conjunction_fallacy_linda", "anchoring_redwood", "anchoring_africa", "allais_common_consequence"]
DEFAM = {"conjunction_fallacy_linda": ["be_conj_defam_single", "be_conj_defam_conjunction"]}


def _subset(m: RunMatrix, ids: list[str]) -> RunMatrix:
    idx = [m.ids.index(x) for x in ids]
    return RunMatrix(list(ids), {k: v[idx] for k, v in m.probs.items()}, {k: v[idx] for k, v in m.labels.items()})


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=150)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    set_id = active_set_id()
    personas = load_persona_set(set_id)
    people = {p["persona_id"]: p for p in personas}
    phens = {p.id: p for p in load_phenomena()}
    cfg = lambda i, n=300, g=(): RunConfig(indicator=i, persona_set=set_id, n=n, frame="roleplay", effort="medium", guidance=g)
    jobs = [cfg(c, args.n, ("own_knowledge",)) for pid in GUIDED for c in phens[pid].conditions]
    jobs += [cfg(c, args.n) for conds in DEFAM.values() for c in conds]
    with ThreadPoolExecutor(10) as pool:
        list(pool.map(lambda c: run(personas, c), jobs))

    rows = []
    for pid in GUIDED:
        ph = phens[pid]
        human = (ph.human.get("twin2k500") or {}).get("value")
        inds = {c: load_indicator(c) for c in ph.conditions}
        guided = {c: run_matrix(OUTPUTS / cfg(c, args.n, ("own_knowledge",)).run_id, inds[c], people) for c in ph.conditions}
        ids = sorted(set.intersection(*[set(m.ids) for m in guided.values()]))
        base = {c: _subset(run_matrix(OUTPUTS / cfg(c).run_id, inds[c], people), ids) for c in ph.conditions}
        row = {"id": pid, "name": ph.name, "human": human, "n": len(ids),
               "base": simulated_effect(ph, base, inds)["value"] / human, "guide": simulated_effect(ph, guided, inds)["value"] / human,
               "defam": None}
        if pid in DEFAM:
            dc = DEFAM[pid]
            dph = replace(ph, conditions=dc, effect={**ph.effect, "a": dc[0], "b": dc[1]})
            dinds = {c: load_indicator(c) for c in dc}
            dm = {c: run_matrix(OUTPUTS / cfg(c, args.n).run_id, dinds[c], people) for c in dc}
            row["defam"] = simulated_effect(dph, dm, dinds)["value"] / human
        rows.append(row)
        print(f"{ph.name}：原本 {row['base']:.2f}×、加作答指示 {row['guide']:.2f}×" + (f"、換人物 {row['defam']:.2f}×" if row["defam"] is not None else ""))
    if args.out:
        (ROOT / args.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

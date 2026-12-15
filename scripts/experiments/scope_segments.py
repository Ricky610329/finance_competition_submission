"""知識範圍實驗（docs/knowledge-scope.md）的客群效度：A 身分標籤（現行路由）、B 加知識範圍、C 加知識範圍並拿掉教育標籤。

逐指標 × 主要題目 × 組別類型算「各組相對全體的位移」的相關、誤差與放大倍數（同 segments.py），
再依組別類型彙總；B − A、C − A 的合併技巧差以指標家族為單位配對重抽。只讀已完成的 run，不呼叫 API。

uv run python scripts/experiments/scope_segments.py --indicators ... --out docs/experiments/scope_segments.json
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from segments import MIN_GROUP_N, _family, shift_metrics, summarize_validity
from personas.store import active_set_id, load_persona_set
from survey.evaluate import evaluate
from survey.indicators import TOTAL, load_indicator
from survey.routing import config_for
from survey.runner import OUTPUTS

ROOT = Path(__file__).resolve().parents[2]
CONDITIONS = {"A": {}, "B": {"scope": "edu-v1"}, "C": {"scope": "edu-v1", "omit_education": True}}
DIMS = ("education", "age", "sex")


def rows_for(ind_id: str, cfg, people) -> list[dict]:
    ind = load_indicator(ind_id)
    run_dir = OUTPUTS / cfg.run_id
    table, _ = evaluate(run_dir, people, ind)
    answered = {json.loads(line)["persona_id"] for line in (run_dir / "responses.jsonl").read_text(encoding="utf-8").splitlines()}
    out = []
    for g in ind.groups:
        if g.group_type not in DIMS:
            continue
        counts = pd.Series([g.label_of(people[pid]) for pid in answered]).value_counts()
        for q in ind.questions:
            if not q.primary:
                continue
            rows_q = table[table["question"] == q.key]
            base = rows_q[rows_q["group_type"] == TOTAL[0]]
            grp = rows_q[(rows_q["group_type"] == g.group_type) & rows_q["group"].map(lambda x: counts.get(x, 0) >= MIN_GROUP_N)]
            if base.empty or len(grp) < 2:
                continue
            cr, cs = [f"real:{o}" for o in q.ask_options], [f"sim:{o}" for o in q.ask_options]
            m = shift_metrics(grp[cr].to_numpy(), grp[cs].to_numpy(), base[cr].to_numpy()[0], base[cs].to_numpy()[0],
                              [counts[x] for x in grp["group"]])
            out.append({"indicator": ind_id, "family": _family(ind_id), "domain": ind.domain, "question": q.key,
                        "group_type": g.group_type, **m})
    return out


def paired_skill_diff(a: pd.DataFrame, b: pd.DataFrame, reps: int = 2000, seed: int = 0) -> dict:
    """以指標家族為單位配對重抽：合併技巧（1 − 平均誤差 ÷ 平均基準誤差）的差。"""
    fa = a.groupby("family")[["err", "flat"]].mean()
    fb = b.groupby("family")[["err", "flat"]].mean().loc[fa.index]
    skill = lambda f, i: 1 - f["err"].to_numpy()[i].mean() / f["flat"].to_numpy()[i].mean()  # noqa: E731
    n = len(fa)
    rng = np.random.default_rng(seed)
    boots = [skill(fb, i) - skill(fa, i) for i in (rng.integers(0, n, n) for _ in range(reps))]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"diff": float(skill(fb, np.arange(n)) - skill(fa, np.arange(n))), "ci": [float(lo), float(hi)], "families": n}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser()
    parser.add_argument("--indicators", nargs="+", required=True)
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--out", default="docs/experiments/scope_segments.json")
    args = parser.parse_args()
    set_id = active_set_id()
    people = {p["persona_id"]: p for p in load_persona_set(set_id)}
    frames = {}
    for name, over in CONDITIONS.items():
        rows = []
        for i in args.indicators:
            cfg = replace(config_for(load_indicator(i), set_id, args.n), **over)
            if not (OUTPUTS / cfg.run_id / "responses.jsonl").exists():
                raise SystemExit(f"缺少 run：{cfg.run_id}")
            rows += rows_for(i, cfg, people)
        frames[name] = pd.DataFrame(rows)
    result = {"conditions": CONDITIONS, "indicators": args.indicators, "summary": {}, "paired": {}}
    for name, df in frames.items():
        result["summary"][name] = summarize_validity(df.to_dict("records"))
        for s in result["summary"][name]:
            print(f"{name} {s['group_type']:<10} 指標 {s['indicators']:>2}  平均相關 {s['mean_corr']:+.2f}  技巧 {s['pooled_skill']:+.2f} "
                  f"[{s['skill_ci'][0]:+.2f}, {s['skill_ci'][1]:+.2f}]  放大 {s['mean_amp']:.2f}  {s['verdict']}")
    for dim in DIMS:
        a = frames["A"][frames["A"]["group_type"] == dim]
        for name in ("B", "C"):
            d = paired_skill_diff(a, frames[name][frames[name]["group_type"] == dim])
            result["paired"][f"{name}-A:{dim}"] = d
            print(f"{name} − A {dim:<10} 技巧差 {d['diff']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]")
    (ROOT / args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

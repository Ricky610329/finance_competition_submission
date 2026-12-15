"""事後分層加權（raking）的檢驗：把每個指標的受訪人格調到該指標母體的年齡 × 性別 × 教育結構，比較加權前後的全體 TVD。

母體結構來自官方人口表（data/curated/joint_20plus.parquet）；母體只限就業者的指標，再乘上勞動力調查的就業比例。
只讀已完成的 run（依 configs/routing.yaml），不呼叫 API。

uv run python scripts/experiments/poststrat.py [--n 300]
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from personas.store import active_set_id, load_persona_set
from survey.evaluate import load_answers
from survey.indicators import TOTAL, list_indicators, load_indicator
from survey.routing import config_for
from survey.runner import OUTPUTS, respondents

ROOT = Path(__file__).resolve().parents[2]
CURATED = ROOT / "data" / "curated"
AGE_BANDS = [(20, 29), (30, 39), (40, 49), (50, 59), (60, 69), (70, 200)]
EDU = {"國小畢以下": "國中以下", "國中畢": "國中以下", "高中畢": "高中職", "專畢": "大專以上", "大畢": "大專以上", "碩畢": "大專以上", "博畢": "大專以上"}


def _band(age: int) -> str:
    lo, hi = next((lo, hi) for lo, hi in AGE_BANDS if lo <= age <= hi)
    return f"{lo}-{hi}"


def population_margins(ind, joint: pd.DataFrame, labor: pd.DataFrame) -> dict[str, dict[str, float]]:
    """指標母體的年齡、性別、教育邊際（比例）。"""
    df = joint.copy()
    df["age_lo"] = df["age5"].str.extract(r"(\d+)").astype(int)
    lo, hi = ind.survey.get("age_min") or 20, ind.survey.get("age_max") or 200
    df = df[(df["age_lo"] >= lo) & (df["age_lo"] <= hi)]
    if (ind.survey.get("population_filter") or {}).get("labor_status") == ["就業"]:
        emp = labor[labor["status"] == "就業"].copy()
        emp["lo"] = emp["age_group"].str.extract(r"(\d+)").astype(int)

        def share(row):
            cand = emp[(emp["sex"] == row["sex"]) & (emp["lo"] <= row["age_lo"])]
            return float(cand.sort_values("lo").iloc[-1]["share"]) if len(cand) else 0.0

        keys = df[["sex", "age_lo"]].drop_duplicates()
        keys["share"] = keys.apply(share, axis=1)
        df = df.merge(keys, on=["sex", "age_lo"])
        df["count"] = df["count"] * df["share"]
    df["band"] = df["age_lo"].map(lambda a: _band(max(a, 20)))
    df["edu3"] = df["education"].map(EDU)
    total = df["count"].sum()
    return {dim: (df.groupby(col)["count"].sum() / total).to_dict() for dim, col in (("age", "band"), ("sex", "sex"), ("edu", "edu3"))}


def rake(people: list[dict], margins: dict[str, dict[str, float]], iters: int = 50) -> np.ndarray:
    keys = {"age": [_band(p["age"]) for p in people], "sex": [p["sex"] for p in people], "edu": [EDU[p["education"]] for p in people]}
    w = np.ones(len(people))
    for _ in range(iters):
        for dim, target in margins.items():
            labels = np.array(keys[dim])
            for label, share in target.items():
                mask = labels == label
                if mask.any() and share > 0:
                    w[mask] *= share * w.sum() / w[mask].sum()
    return w / w.mean()


def total_tvd(answers: pd.DataFrame, ind, weights: dict[str, float]) -> float:
    targets = ind.targets
    tvds = []
    for q in ind.questions:
        if not q.primary:
            continue
        real = targets[(q.key, *TOTAL)]
        real_sum = sum(real.get(o, 0.0) for o in q.ask_options)
        rows = answers[answers["question"] == q.key]
        sim = {o: float((rows["weight"] * rows["persona_id"].map(weights))[rows["option"] == o].sum()) for o in q.ask_options}
        sim_sum = sum(sim.values())
        tvds.append(0.5 * sum(abs(sim[o] / sim_sum - real.get(o, 0.0) / real_sum) for o in q.ask_options))
    return float(np.mean(tvds))


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--out", default="docs/experiments/poststrat.json")
    args = parser.parse_args()
    set_id = active_set_id()
    personas = load_persona_set(set_id)
    joint, labor = pd.read_parquet(CURATED / "joint_20plus.parquet"), pd.read_parquet(CURATED / "labor_status.parquet")
    rows = []
    for i in list_indicators():
        ind = load_indicator(i)
        cfg = config_for(ind, set_id, args.n)
        if cfg.frame == "group":
            continue
        answers = load_answers(OUTPUTS / cfg.run_id, ind)
        people = [p for p in respondents(personas, ind, args.n) if p["persona_id"] in set(answers["persona_id"])]
        w = rake(people, population_margins(ind, joint, labor))
        flat = {p["persona_id"]: 1.0 for p in people}
        raked = {p["persona_id"]: float(x) for p, x in zip(people, w)}
        rows.append({"id": i, "n": len(people), "unweighted": total_tvd(answers, ind, flat), "weighted": total_tvd(answers, ind, raked),
                     "max_weight": float(w.max()), "min_weight": float(w.min())})
        r = rows[-1]
        print(f"{i:<32} n={r['n']:<4} TVD {r['unweighted']:.3f} → {r['weighted']:.3f}  權重 {r['min_weight']:.2f}–{r['max_weight']:.2f}")
    print(f"平均 TVD {np.mean([r['unweighted'] for r in rows]):.4f} → {np.mean([r['weighted'] for r in rows]):.4f}；"
          f"變好 {sum(r['weighted'] < r['unweighted'] - 0.002 for r in rows)}、變差 {sum(r['weighted'] > r['unweighted'] + 0.002 for r in rows)}")
    out = ROOT / args.out
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"寫入 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

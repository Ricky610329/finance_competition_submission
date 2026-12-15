"""階段 4：歷史事件研究。每個事件窗用同一批人格跑三組：
- 事件前月份（不加事件）
- 事件後月份，不加事件（只換調查月份）
- 事件後月份，加入衝擊事件（data/events/shocks.yaml，每個人都注意到）
比較 CCI 各分項指數的模擬變化與真實變化（事件後 − 事件前）。沒跑過的 run 會呼叫 API。

施測前寫好的標準：加入事件後，模擬變化與真實變化的相關 ≥ 0.4，而且高於只換月份。
另外（事後探索）比較各年齡、教育、性別組相對全體的變化：真實與模擬是否一致。

uv run python scripts/experiments/event_study.py --out docs/experiments/event_study.json
uv run python scripts/experiments/event_study.py --variant guidance=lay_expectations --out docs/experiments/event_study_lay.json
uv run python scripts/experiments/event_study.py --variant events_perception=perceived-v1 events_all=false --out docs/experiments/event_study_perceived.json
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from ablate import _overrides
from personas.store import active_set_id, load_persona_set
from survey.evaluate import evaluate
from survey.indicators import TOTAL, load_indicator
from survey.routing import config_for
from survey.runner import OUTPUTS, build_items, run

ROOT = Path(__file__).resolve().parents[2]
# (名稱, 事件前, 事件後, 衝擊事件, 事件後月份的調查開始日)
WINDOWS = [
    ("2025 關稅", "cci_2025_03", "cci_2025_04", "shocks@us_tariffs_2025_04+taiex_crash_2025_04", 18),
    ("2024 台股崩跌", "cci_2024_07", "cci_2024_08", "shocks@taiex_crash_2024_08", 18),
    ("2020 疫情", "cci_2020_02", "cci_2020_03", "shocks@covid_crash_2020_03", 19),
    ("2021 三級警戒", "cci_2021_05", "cci_2021_06", "shocks@covid_level3_2021_05", 18),
]


MIN_GROUP_N = 15  # 模擬人數少於這個數的組不納入


def indices(cfg, people) -> dict[tuple[str, str, str], tuple[float, float]]:
    """(題目, 組別類型, 組別) → (真實指數, 模擬指數)；只留模擬人數夠的組。"""
    ind = load_indicator(cfg.indicator)
    run_dir = OUTPUTS / cfg.run_id
    table, _ = evaluate(run_dir, people, ind)
    answered = {json.loads(line)["persona_id"] for line in (run_dir / "responses.jsonl").read_text(encoding="utf-8").splitlines()}
    counts = Counter((g.group_type, g.label_of(people[pid])) for g in ind.groups for pid in answered)
    return {(r["question"], r["group_type"], r["group"]): (float(r["index_real"]), float(r["index_sim"])) for _, r in table.iterrows()
            if not np.isnan(r["index_real"]) and (r["group_type"] == TOTAL[0] or counts.get((r["group_type"], r["group"]), 0) >= MIN_GROUP_N)}


def group_summary(cells: list[dict]) -> dict[str, dict]:
    """各組相對全體的變化（組變化 − 全體變化），真實 vs 模擬（加入事件）；skill＝1 − 誤差 ÷「各組都跟全體一樣」的誤差。"""
    out = {}
    for gt in sorted({c["group_type"] for c in cells}):
        sub = [c for c in cells if c["group_type"] == gt]
        real, sim = np.array([c["real_rel"] for c in sub]), np.array([c["sim_rel"] for c in sub])
        flat = float(np.abs(real).mean())
        out[gt] = {"cells": len(sub), "real_size": flat, "sim_size": float(np.abs(sim).mean()), "corr": float(np.corrcoef(real, sim)[0, 1]),
                   "skill": 1.0 - float(np.abs(sim - real).mean()) / flat}
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--variant", nargs="*", default=[], help="三組都套用的 RunConfig 覆寫，例如 guidance=lay_expectations")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    set_id = active_set_id()
    personas = load_persona_set(set_id)
    people = {p["persona_id"]: p for p in personas}
    variant = _overrides(args.variant)
    plans = []
    for name, before, after, shock, day in WINDOWS:
        b = replace(config_for(load_indicator(before), set_id, args.n), **variant)
        a0 = replace(config_for(load_indicator(after), set_id, args.n), **variant)
        # 事件後月份往前一個月起算，加到調查開始前一天；預設每個人都注意到（變體可以改，例如 events_all=false）
        a1 = replace(replace(a0, events=shock, events_months=1, events_all=True, events_cutoff_day=day - 1), **variant)
        plans.append((name, b, a0, a1))
    # 事件可能全落在時間窗外（例如事件日等於電訪第一天），這時「加入事件」只是重跑，要標出來
    sample = personas[: args.n]
    empty = [name for name, _, a0, a1 in plans if build_items(sample, a0)[1]["prompt_digest"] == build_items(sample, a1)[1]["prompt_digest"]]
    for name in empty:
        print(f"注意：{name} 的事件都不在時間窗內，加入事件與只換月份的提示相同")
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda c: run(personas, c), [c for _, *cfgs in plans for c in cfgs]))

    rows, cells = [], []
    for name, b, a0, a1 in plans:
        ib, i0, i1 = indices(b, people), indices(a0, people), indices(a1, people)
        change = {k: (i0[k][0] - ib[k][0], i0[k][1] - ib[k][1], i1[k][1] - ib[k][1]) for k in ib if k in i0 and k in i1}
        for (q, gt, g), (real, month, event) in change.items():
            if gt == TOTAL[0]:
                rows.append({"window": name, "question": q, "real_change": real, "sim_change_month_only": month, "sim_change_with_event": event})
            elif (q, *TOTAL) in change:
                tr, _, te = change[(q, *TOTAL)]
                cells.append({"window": name, "question": q, "group_type": gt, "group": g, "real_rel": real - tr, "sim_rel": event - te})
    real = np.array([r["real_change"] for r in rows])
    summary = {}
    for key in ("sim_change_month_only", "sim_change_with_event"):
        sim = np.array([r[key] for r in rows])
        moved = np.abs(real) >= 1.0
        summary[key] = {"corr": float(np.corrcoef(real, sim)[0, 1]), "same_direction": int((np.sign(real[moved]) == np.sign(sim[moved])).sum()),
                        "moved": int(moved.sum()), "sd": float(sim.std())}
    summary["real_sd"] = float(real.std())
    for name, *_ in plans:
        sub = [r for r in rows if r["window"] == name]
        print(f"\n{name}")
        for r in sub:
            print(f"  {r['question']:<13} 真實 {r['real_change']:+6.1f}  只換月份 {r['sim_change_month_only']:+6.1f}  加入事件 {r['sim_change_with_event']:+6.1f}")
    groups = group_summary(cells)
    print("\n", json.dumps(summary, ensure_ascii=False))
    print("各組相對全體的變化：", json.dumps(groups, ensure_ascii=False))
    if args.out:
        (ROOT / args.out).write_text(json.dumps({"windows": [w[0] for w in WINDOWS], "windows_without_events": empty, "summary": summary, "rows": rows, "groups": groups},
                                                ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

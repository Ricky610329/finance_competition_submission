"""行為經濟學現象的重製：每個實驗條件都施測同一批人格，計算模擬效果量並與人類結果比較。

uv run python scripts/run_phenomena.py --n 300 --effort medium [--out docs/behavioral-econ/medium.md]
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from analysis.charts import ratio_dots
from personas.store import active_set_id, load_persona_set
from survey.bootstrap import run_matrix
from survey.indicators import load_indicator
from survey.phenomena import load_phenomena, simulated_effect, verdict
from survey.runner import OUTPUTS, RunConfig, run


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--model", default="")
    parser.add_argument("--persona-set", default=None)
    parser.add_argument("--memory-layer", default="")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--out", default="")
    parser.add_argument("--chart", default="", help="效果倍數圖（PNG）的輸出路徑")
    args = parser.parse_args()

    set_id = args.persona_set or active_set_id()
    people_list = load_persona_set(set_id)
    people = {p["persona_id"]: p for p in people_list}
    phenomena = load_phenomena()
    indicator_ids = sorted({c for p in phenomena for c in p.conditions})
    configs = {i: RunConfig(indicator=i, persona_set=set_id, n=args.n, frame="roleplay", effort=args.effort,
                            model=args.model, memory_layer=args.memory_layer) for i in indicator_ids}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda cfg: run(people_list, cfg), configs.values()))
    indicators = {i: load_indicator(i) for i in indicator_ids}
    mats = {i: run_matrix(OUTPUTS / cfg.run_id, indicators[i], people) for i, cfg in configs.items()}

    lines = [
        f"# 行為經濟學現象重製（人格集 `{set_id}`，n={args.n}，effort {args.effort}{'，' + args.model if args.model else ''}）",
        "",
        "效果量單位是比例點（0.10 = 10 個百分點）或有序選項的平均位置差；模擬值附 95% 配對 bootstrap 區間。",
        "人類對照：Twin-2K-500（美國成年人）與文獻。判讀看模擬效果的方向與幅度。",
        "",
        "| 現象 | 偏誤 | 效果定義 | 模擬（95% 區間） | Twin-2K-500 人類 | 判讀 | 文獻值 |",
        "|---|---|---|---|---|---|---|",
    ]
    chart = ([], [], [], [])
    bases = Counter(p.name.split("（")[0] for p in phenomena)  # 同名的現象（例如兩題錨定）保留括號說明
    for phen in phenomena:
        sim = simulated_effect(phen, mats, indicators)
        human = (phen.human.get("twin2k500") or {}).get("value")
        lit = "；".join(f"{x['source']}: {x['value']}" for x in phen.human.get("literature") or []) or "—"
        eff = phen.effect
        definition = (f"{eff.get('option', '平均位置')}：{eff['b']} − {eff['a']}" if eff["type"] != "share"
                      else f"{eff['option']} 的比例")
        lines.append(f"| {phen.name} | {phen.bias} | {definition} | {sim['value']:+.3f} [{sim['lo']:+.3f}, {sim['hi']:+.3f}] "
                     f"| {human if human is not None else '—'} | {verdict(sim, human, phen.effect['type'])} | {lit} |")
        if human and eff["type"] != "share":
            for store, value in zip(chart, (phen.name if bases[phen.name.split("（")[0]] > 1 else phen.name.split("（")[0], sim["value"] / human, sim["lo"] / human, sim["hi"] / human)):
                store.append(value)
        print(f"{phen.id:<32} sim {sim['value']:+.3f} [{sim['lo']:+.3f},{sim['hi']:+.3f}]  human {human}  {verdict(sim, human, phen.effect['type'])}")
    if args.chart:
        ratio_dots(Path(args.chart), *chart, "行為經濟學效果：模擬 vs 人類",
                   f"{len(chart[0])} 個有實驗操弄的現象；人類為 Twin-2K-500；模擬為 {args.n} 位人格，"
                   f"{args.model or 'claude-haiku-5-5'} {args.effort}；橫線為 95% 區間")
        lines.insert(4, f"![效果倍數]({Path(args.chart).name})\n")
    if args.out:
        Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        print(f"寫入 {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""情境模擬：把情境模板展開成條件，同一批人格逐條件作答，輸出接受度曲線、呈現方式的配對效果與各客群拆分。

uv run python scripts/run_scenario.py med_reimb_pricing --n 300 --effort medium --life-layer life-v2 --out docs/scenarios/med_reimb_pricing.md --chart docs/scenarios/med_reimb_pricing.png
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.charts import curve_chart
from memory.layers import load_layer
from memory.life import INCOME_BANDS
from personas.store import active_set_id, load_persona_set
from survey.runner import OUTPUTS, RunConfig, run
from survey.scenarios import acceptance_frame, arc_elasticity, expand, load_scenario, mean_ci, segment_of


def _fmt(m: tuple[float, float, float], pct: bool = True) -> str:
    k = 100 if pct else 1
    return f"{k * m[0]:.1f} [{k * m[1]:.1f}, {k * m[2]:.1f}]"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario")
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--model", default="")
    parser.add_argument("--persona-set", default=None)
    parser.add_argument("--memory-layer", default="")
    parser.add_argument("--holdings-layer", default="", help="持有狀態層，例如 holdings-v1（保險、儲蓄改用抽樣）")
    parser.add_argument("--life-layer", default="", help="生活知識層，例如 life-v2（收入、住房、貸款等；客群多一個「收入」切分）")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--out", default="")
    parser.add_argument("--chart", default="", help="接受度曲線圖（PNG）的輸出路徑")
    args = parser.parse_args()

    sc = load_scenario(args.scenario)
    an = sc["analysis"]
    conditions = expand(args.scenario)
    set_id = args.persona_set or active_set_id()
    people_list = load_persona_set(set_id)
    people = {p["persona_id"]: p for p in people_list}
    configs = {c.id: RunConfig(indicator=c.id, persona_set=set_id, n=args.n, frame="roleplay", effort=args.effort,
                               model=args.model, memory_layer=args.memory_layer, holdings_layer=args.holdings_layer,
                               life_layer=args.life_layer)
               for c in conditions}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda cfg: run(people_list, cfg), configs.values()))

    df = acceptance_frame(conditions, {cid: OUTPUTS / cfg.run_id for cid, cfg in configs.items()}, an, people)
    ids = sorted(df["persona_id"].unique())

    curve, contrast = an["curve"], an["contrast"]
    prices, levels = sc["factors"][curve], sc["factors"][contrast]
    base = levels[0]
    name = {lv: an.get("labels", {}).get(lv, lv) for lv in levels}
    wide = {lv: df[df[contrast] == lv].pivot(index="persona_id", columns=curve, values="accept").loc[ids] for lv in levels}
    top_wide = {lv: df[df[contrast] == lv].pivot(index="persona_id", columns=curve, values="top").loc[ids] for lv in levels}

    model = args.model or "claude-haiku-5-5"
    lines = [
        f"# 情境模擬：{sc['title']}",
        "",
        f"人格集 `{set_id}` 前 {args.n} 位中符合母體（{sc['survey']['population']}）的 **{len(ids)} 人**；{model}，effort {args.effort}"
        f"{'，記憶 ' + args.memory_layer if args.memory_layer else ''}。每人在 {len(conditions)} 個條件下各作答一次（每次呼叫獨立、沒有記憶），"
        "條件之間是配對比較。接受度＝「" + "」＋「".join(an["accept"]) + "」的機率。中括號是 95% bootstrap 區間（以人格為單位重抽）。",
        "",
        "> 這是沒有真實目標值的情境，可信度見文末。數字適合拿來**比較**（價位之間、呈現方式之間、客群之間的相對高低），"
        "絕對水準需要用真實的轉換資料校準。",
        "",
        f"## 1. 接受度曲線（{curve} 以每月保費表示）",
        "",
        "| 每月保費 | " + " | ".join(f"接受度 %（{name[lv]}）" for lv in levels) + f" | 「{an['accept'][0]}」%（{name[base]}） |",
        "|---|" + "---|" * (len(levels) + 1),
    ]
    for p in prices:
        cells = [_fmt(mean_ci(wide[lv][p])) for lv in levels]
        lines.append(f"| {p:,} | " + " | ".join(cells) + f" | {_fmt(mean_ci(top_wide[base][p]))} |")

    lines += ["", f"## 2. 呈現方式的效果（{name[levels[1]]} − {name[base]}，同一人配對，百分點）", "",
              "| 每月保費 | 差異 [95% 區間] |", "|---|---|"]
    for p in prices:
        lines.append(f"| {p:,} | {_fmt(mean_ci(wide[levels[1]][p] - wide[base][p]))} |")

    means = [wide[base][p].mean() for p in prices]
    lines += ["", f"## 3. 價格彈性（{name[base]}，相鄰價位的弧彈性）", "", "| 價位區間 | 接受度變化（百分點） | 弧彈性 |", "|---|---|---|"]
    for (p1, q1), (p2, q2) in zip(zip(prices, means), zip(prices[1:], means[1:])):
        lines.append(f"| {p1:,} → {p2:,} | {100 * (q2 - q1):+.1f} | {arc_elasticity(p1, p2, q1, q2):.2f} |")
    per_person = wide[base][prices].to_numpy()
    drop = per_person[:, 0] - per_person[:, -1]
    nonincreasing = (np.diff(per_person, axis=1) <= 0.05).all(axis=1)
    lines += ["", f"- 個人層級：{100 * (drop > 0.05).mean():.0f}% 的人在最高價的接受度明顯低於最低價（差 > 5 個百分點），"
              f"{100 * (drop < -0.05).mean():.0f}% 反而較高；{100 * nonincreasing.mean():.0f}% 的人整條曲線不隨價格上升（容許 5 個百分點的雜訊）。"]

    hold = df.groupby("persona_id")["hold"].mean().loc[ids]
    seg = pd.DataFrame([segment_of(people[pid]) for pid in ids], index=ids)
    if an.get("holding_question"):
        seg["目前已有"] = np.where(hold >= 0.5, "已有", "沒有")
    if args.life_layer:
        life = load_layer(set_id, args.life_layer)
        seg["收入"] = [life[pid]["income"] for pid in ids]
    lo_p, hi_p = prices[0], prices[-1]
    lines += ["", f"## 4. 各客群的接受度（{name[base]}，%）", "",
              f"敏感度＝每月 {lo_p:,} 元與 {hi_p:,} 元的接受度差（百分點），越大代表對價格越敏感。", "",
              "| 切分 | 客群 | 人數 | " + " | ".join(f"{p:,}" for p in prices) + " | 敏感度 |",
              "|---|---|---|" + "---|" * (len(prices) + 1)]
    for col in seg.columns:
        groups = seg.groupby(col).groups
        for label in [b for b in INCOME_BANDS if b in groups] if col == "收入" else list(groups):
            members = groups[label]
            sub = wide[base].loc[list(members)]
            cells = " | ".join(f"{100 * sub[p].mean():.0f}" for p in prices)
            sens = mean_ci(sub[lo_p] - sub[hi_p])
            lines.append(f"| {col} | {label} | {len(members)} | {cells} | {_fmt(sens)} |")
    if an.get("holding_question"):
        lines += ["", f"自認「目前已有」實支實付的比例：{100 * (hold >= 0.5).mean():.0f}%。"]

    lines += [
        "",
        "## 可信度（依目前的校準證據）",
        "",
        "| 輸出 | 可信度 | 根據 |",
        "|---|---|---|",
        "| 價格方向與彈性 | 較可信 | 18 個行為經濟學現象中，有實驗操弄的 13 個有 11 個方向正確（`docs/behavioral-econ/`）；弧彈性落在補充型醫療險文獻的範圍（約 −0.13 到 −0.7） |",
        "| 呈現方式（月繳／年繳）的效果 | 抓不到 | 模擬的效果幅度多半只有人類的 0.1 到 0.6 倍；人類實驗中「每天多少錢」對「每年多少錢」差到 24.5% 對 9.9%（Atlas & Bartels 2018） |",
        "| 絕對接受率 | 需要校準 | 「會不會買新保單」沒有真實資料；有一兩個真實價位的轉換率就能定住整條曲線的水準。接受度應當作購買意向，不是購買率 |",
        "| 客群之間的差異 | 參考用 | CCI 的組間結構誤差仍未勝過「各組都用全體分布」的基準 |",
        "| 「目前已有」的比例 | 較合理 | 用持有狀態層或生活知識層時，由 Haiku 估的人口格子持有率抽樣，老人商保 TVD 0.049；實支實付本身沒有公開的持有率可以對照 |",
    ]
    if args.chart:
        curve_chart(Path(args.chart), prices, {name[lv]: [mean_ci(wide[lv][p]) for p in prices] for lv in levels},
               f"{sc['title']}：接受度（{'＋'.join(an['accept'])}）",
               f"{len(ids)} 位模擬受訪者，每人每個條件各答一次；色帶為 95% 區間；{model.replace('claude-', '')} {args.effort}",
               "每月保費（元；年繳呈現時題目顯示的是 12 倍的年保費）")
        lines.insert(lines.index(f"## 1. 接受度曲線（{curve} 以每月保費表示）") + 1, f"\n![接受度曲線]({Path(args.chart).name})")
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

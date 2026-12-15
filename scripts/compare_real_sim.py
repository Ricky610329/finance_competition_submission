"""真實調查 vs 模擬的對照報告：每個指標依 configs/routing.yaml 的設定施測，逐題、逐選項、逐組別並列真實與模擬分布，附圖。

uv run python scripts/compare_real_sim.py --out docs/real-vs-sim/README.md            # 全部人格（1,000 人）
uv run python scripts/compare_real_sim.py --dry-run                                  # 只列出每個指標的設定
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from analysis.charts import calibration_scatter, paired_bars
from personas.store import active_set_id, load_persona_set
from survey.evaluate import evaluate
from survey.indicators import TOTAL, list_indicators, load_indicator
from survey.routing import ROUTING, config_for
from survey.runner import OUTPUTS, run

MODE_LABEL = {"phone": "電話", "face_to_face": "面訪", "web": "網路", "mixed": "混合", "self_administered": "自填"}
GROUP_LABEL = {"sex": "性別", "age": "年齡", "education": "教育", "county": "縣市", "labor_status": "就業"}
ROLES = ["開發集（調參用）", "保留集（驗證過）", "全新（未調參）"]


def _role(indicator_id: str) -> str:
    protocol = (yaml.safe_load(ROUTING.read_text(encoding="utf-8")) or {}).get("protocol") or {}
    if indicator_id in (protocol.get("dev") or []):
        return ROLES[0]
    if indicator_id in (protocol.get("heldout") or []):
        return ROLES[1]
    return ROLES[2]


def library_indicators() -> list[str]:
    """真實 vs 模擬的指標庫。CCI 只算協議裡的月份；其他月份是階段 4 事件研究用的，結果在 docs/stage4-events.md。"""
    return [i for i in list_indicators() if not i.startswith("cci_") or _role(i) != ROLES[2]]


def _setting(cfg) -> str:
    parts = [f"effort {cfg.effort}"]
    if cfg.life_layer:
        parts.append(f"記憶三模組（生活知識 {cfg.life_layer}＋記憶池 {cfg.memory_layer}）" if cfg.memory_layer else f"生活知識 {cfg.life_layer}")
    elif cfg.memory_layer:
        parts.append(f"記憶池 {cfg.memory_layer}")
    if cfg.holdings_layer:
        parts.append(f"持有狀態層 {cfg.holdings_layer}")
    if cfg.teacher:
        parts.append("Sonnet 示範")
    return "＋".join(parts)


def _short(text: str, k: int = 20) -> str:
    """圖上的小標題：去掉「請問您認為」之類的開頭與括號內的選項說明，再截短。"""
    for prefix in ("請問您認為", "請問您覺得", "請問您", "請問", "一般來說，"):
        if text.startswith(prefix):
            text = text[len(prefix):]
            break
    text = text.split("（")[0] or text
    return text if len(text) <= k else text[:k] + "…"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--persona-set", default=None)
    parser.add_argument("--n", type=int, default=None, help="只用前 n 位人格（預設全部）")
    parser.add_argument("--indicators", nargs="+", default=None)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--out", default="docs/real-vs-sim/README.md")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--retry-failures", action="store_true", help="已完成的 run 若有失敗的人，只重送失敗者（預設只警告）")
    args = parser.parse_args()

    set_id = args.persona_set or active_set_id()
    people_list = load_persona_set(set_id)
    people = {p["persona_id"]: p for p in people_list}
    inds = {i: load_indicator(i) for i in (args.indicators or library_indicators())}
    configs = {i: config_for(ind, set_id, args.n) for i, ind in inds.items()}
    for i, cfg in configs.items():
        print(f"{i:<32} {_setting(cfg):<36} {cfg.run_id}")
    if args.dry_run:
        return 0

    def _run(item):
        i, cfg = item
        try:
            return i, run(people_list, cfg, retry_failures=args.retry_failures), None
        except Exception as exc:  # 個別指標失敗時照樣產生其餘報告
            return i, None, f"{type(exc).__name__}: {exc}"

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(_run, configs.items()))
    failed = {i: err for i, _, err in results if err}

    out = Path(args.out)
    chart_dir = out.parent
    rows, sections, scatter = [], [], ([], [], [], [])
    by_role: dict[str, list] = {r: [] for r in ROLES}
    for i, run_dir, err in sorted(results, key=lambda r: (ROLES.index(_role(r[0])), r[0])):
        if err:
            continue
        ind, cfg = inds[i], configs[i]
        table, summary = evaluate(run_dir, people, ind)
        meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        n_sim = sum(1 for _ in (run_dir / "responses.jsonl").open(encoding="utf-8"))
        total = table[table["group_type"] == TOTAL[0]].set_index("question")
        gaps, panels = [], []
        lines = [f'<a id="{ind.id}"></a>', "", f"### {ind.title}（`{ind.id}`）", "",
                 f"- 真實：{ind.source.get('organization', '')}，{MODE_LABEL.get(ind.mode, ind.mode)}調查，"
                 f"{ind.survey.get('population', '')}，期間 {ind.period}" + (f"，n={ind.survey['n']:,}" if ind.survey.get("n") else ""),
                 f"- 模擬：{n_sim:,} 位人格，{meta.get('model')}，{_setting(cfg)}",
                 "", f"![{ind.id}]({ind.id}.png)", ""]
        for q in ind.questions:
            row = total.loc[q.key]
            real = [row[f"real:{o}"] for o in q.ask_options]
            sim = [row[f"sim:{o}"] for o in q.ask_options]
            if q.primary:
                panels.append((f"[{q.key}]\n{_short(q.text, 16)}", list(q.ask_options), real, sim))
                for o, r, s in zip(q.ask_options, real, sim):
                    gaps.append(abs(s - r))
                    scatter[0].append(r), scatter[1].append(s), scatter[2].append(f"{ind.title[:8]}：{o}" if sum(x.primary for x in ind.questions) == 1
                                      else f"{ind.title[:6]}｜{q.key}：{o}")
                    scatter[3].append(_role(i))
            lines += [f"**[{q.key}]** {q.text}" + ("" if q.primary else "（不納入主分數）"), "",
                      "| 選項 | 真實 % | 模擬 % | 差（百分點） |", "|---|---|---|---|"]
            lines += [f"| {o} | {r:.1f} | {s:.1f} | {s - r:+.1f} |" for o, r, s in zip(q.ask_options, real, sim)]
            extra = f"TVD {row['tvd']:.3f}"
            if not np.isnan(row["index_real"]):
                extra += f"；官方指數：真實 {row['index_real']:.1f}、模擬 {row['index_sim']:.1f}"
            lines += ["", extra, ""]
            groups = table[(table["question"] == q.key) & (table["group_type"] != TOTAL[0])]
            if q.primary and len(groups):
                lines += [f"各組（選項順序：{'／'.join(q.ask_options)}）", "", "| 組別 | 真實 % | 模擬 % | TVD |", "|---|---|---|---|"]
                for _, g in groups.iterrows():
                    rd = "／".join(f"{g[f'real:{o}']:.0f}" for o in q.ask_options)
                    sd = "／".join(f"{g[f'sim:{o}']:.0f}" for o in q.ask_options)
                    lines.append(f"| {GROUP_LABEL.get(g['group_type'], g['group_type'])}：{g['group']} | {rd} | {sd} | {g['tvd']:.3f} |")
                lines.append("")
        paired_bars(chart_dir / f"{ind.id}.png", panels, f"{ind.title}：真實 vs 模擬",
                    f"真實：{ind.source.get('organization', '')}；模擬：{n_sim:,} 位人格，{_setting(cfg)}")
        shift = summary.get("group_shift_err")
        by_role[_role(i)].append(summary["total_tvd"])
        rows.append(f"| [{ind.title}](#{ind.id}) | {_role(i)[:2]} | {ind.domain} | {ind.source.get('organization', '')} | {ind.period} "
                    f"| {MODE_LABEL.get(ind.mode, ind.mode)} | {_setting(cfg)} | **{summary['total_tvd']:.3f}** | {summary['total_simbench']:.0f} "
                    f"| {np.mean(gaps):.1f} | "
                    + (f"{shift:.3f} / {summary['group_shift_err_flat_baseline']:.3f}" if shift is not None else "—") + " |")
        sections.append("\n".join(lines))

    real, sim, labels, roles = scatter
    corr = float(np.corrcoef(real, sim)[0, 1])
    mae = float(np.mean(np.abs(np.array(sim) - np.array(real))))
    calibration_scatter(chart_dir / "overview.png", real, sim, labels, "真實調查 vs 模擬：所有指標的所有選項",
                        f"{len(real)} 個選項（{len(rows)} 個指標、全體受訪者）；相關 r = {corr:.2f}，平均絕對誤差 {mae:.1f} 個百分點",
                        groups=roles, group_order=ROLES)
    role_rows = []
    for role in ROLES:
        idx = [k for k, r in enumerate(roles) if r == role]
        if len(idx) < 3:
            continue
        rr, ss = np.array(real)[idx], np.array(sim)[idx]
        role_rows.append(f"| {role} | {len(by_role[role])} | {len(idx)} | {np.corrcoef(rr, ss)[0, 1]:.2f} | {np.mean(np.abs(ss - rr)):.1f} "
                         f"| {np.mean(by_role[role]):.3f} |")
    header = [
        "# 真實調查 vs 模擬",
        "",
        f"人格集 `{set_id}`（{'前 ' + str(args.n) + ' 位' if args.n else '全部'}）。每個指標依 `configs/routing.yaml` 的設定施測："
        "預設 Haiku effort high；經濟類（CCI）用記憶三模組；政治題 medium＋Sonnet 示範；保險題 medium；保險、儲蓄題加持有狀態層。",
        "模擬分布是每位人格「各選項可能性」的平均；只在實際提供給受訪者的選項上比較，真實分布排除其他選項後重新正規化。",
        "",
        "![總覽](overview.png)",
        "",
        "各指標的偏誤分析與系統要改的地方見 [findings.md](findings.md)。",
        "",
        f"所有指標、所有選項合計：相關 **r = {corr:.2f}**，平均絕對誤差 **{mae:.1f} 個百分點**。",
        "",
        "依實驗協議中的角色分開看。「全新」指標的施測設定沒有依它們調整過（都用預設設定），最接近系統遇到新題目時的表現。"
        "但它們不是盲測：7 個中有 6 個在 2026-11-07 路由定案前就施測過，之後的實驗 9 到 11 也看過它們在其他設定下的結果（docs/real-vs-sim/findings.md）：",
        "",
        "| 角色 | 指標數 | 選項數 | 相關 r | 平均絕對誤差（百分點） | 平均 TVD |",
        "|---|---|---|---|---|---|",
        *role_rows,
        "",
        "## 總表",
        "",
        "TVD：0 為完全吻合，1 為完全不重疊。SimBench：100 為完全吻合，0 等於均勻亂猜。"
        "平均絕對誤差是各選項 |模擬 − 真實| 的平均。組間位移誤差是各組相對全體的位移，比較模擬與真實的差距；"
        "斜線後的數字是「各組都用全體分布」的基準，模擬值比基準小，才代表分得出客群差異。",
        "",
        "| 指標 | 角色 | 領域 | 真實資料來源 | 期間 | 調查方式 | 模擬設定 | TVD | SimBench | 平均絕對誤差（百分點） | 組間位移誤差 / 基準 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
        *rows,
        "",
    ]
    if failed:
        header += ["沒有完成的指標：", "", *[f"- `{i}`：{err}" for i, err in failed.items()], ""]
    header += ["## 各指標", ""]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(header) + "\n" + "\n\n".join(sections) + "\n", encoding="utf-8", newline="\n")
    print(f"寫入 {out}（{len(rows)} 個指標；r={corr:.2f}，MAE={mae:.1f}）")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

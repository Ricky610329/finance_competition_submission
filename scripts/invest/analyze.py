"""多日投資模擬的指標：處分效果、交易頻率與報酬、信心、損益後的行為、客群分化、可重複性、不合格率、記憶失真率。

uv run python scripts/invest/analyze.py outputs/invest/<run_id>                 # 單一 run → metrics.json、analysis.md
uv run python scripts/invest/analyze.py <run_dir> <run_dir> ... --compare      # 多個 run 並排（參數影響、種子之間）
uv run python scripts/invest/analyze.py <run_dir> --out docs/invest/xxx.md     # 另存一份報告

只讀已完成的輸出，不呼叫模型。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from invest import OUTPUTS
from invest.metrics import analyze, compare_runs


def _f(x, pct: bool = False, digits: int = 3) -> str:
    if x is None:
        return "—"
    return f"{100 * x:.1f}%" if pct else f"{x:.{digits}f}"


def md_table(df) -> str:
    def cell(x):
        return _f(x) if isinstance(x, float) else "—" if x is None else str(x)
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    rows = ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def report(res: dict) -> str:
    o = res["overall"]
    d = o["disposition"]
    lines = [
        f"# 多日投資模擬：{res['run_id']}",
        "",
        f"> **重點**",
        f"> - 代理人：{res['agent_kind']}；狀態 {res['status']}，{res['days']} 天。",
        f"> - 處分效果 PGR − PLR = {_f(d['diff'])}（95% 區間 {_f(d['lo'])} 到 {_f(d['hi'])}；PGR {_f(d['PGR'])}、PLR {_f(d['PLR'])}）。",
        f"> - 交易頻率 {_f(o['trade_freq'], True)}（有成交的日子）；不合格率 {_f(o['invalid']['rate'], True)}；"
        f"記憶失真率 {_f(res['memory_distortion']['rate'], True)}。",
        "",
        "## 各客群",
        "",
        "| 客群 | 人數 | PGR − PLR [95% 區間] | PGR | PLR | 交易頻率 | 每 20 日周轉率 | 淨報酬 | 一路持有 | 相對持有 | 成本拖累 | 平均信心 | 不合格率 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for sid, s in [("全體", {"name": "全體", **o}), *res["segments"].items()]:
        sd = s["disposition"]
        lines.append(
            f"| {s['name']} | {s['agents']} | {_f(sd['diff'])} [{_f(sd['lo'])}, {_f(sd['hi'])}] | {_f(sd['PGR'])} | {_f(sd['PLR'])} "
            f"| {_f(s['trade_freq'], True)} | {_f(s['turnover_20d'])} | {_f(s['net_return'], True)} | {_f(s['passive_return'], True)} "
            f"| {_f(s['excess_vs_passive'], True)} | {_f(s['cost_drag'], True)} | {_f(s['mean_confidence'], digits=1)} "
            f"| {_f(s['invalid']['rate'], True)} |")
    lines += [
        "",
        "## 交易、信心與報酬（全體；Spearman 相關）",
        "",
        "| 關係 | 相關 | 文獻方向 |",
        "|---|---|---|",
        f"| 交易頻率 vs 相對一路持有的報酬（代理人層級） | {_f(o['corr_trades_excess'])} | 負（Barber 與 Odean 2000） |",
        f"| 決策信心 vs 之後 5 天的報酬（每筆成交） | {_f(o['corr_conf_fwd'])} | 接近 0 或負（過度自信） |",
        f"| 平均信心 vs 交易頻率（代理人層級） | {_f(o['corr_conf_tradefreq'])} | 正（過度自信 → 多交易） |",
        "",
        "## 賺錢或虧錢之後（過去 5 天帳戶報酬 > +1% 或 < −1%，之後 5 天）",
        "",
        "| 客群 | 狀態 | 樣本 | 之後的交易頻率 | 之後股票占比的變化 |",
        "|---|---|---|---|---|",
    ]
    for sid, s in [("全體", {"name": "全體", **o}), *res["segments"].items()]:
        for state in ("gain", "flat", "loss"):
            a = s["after_pnl"].get(state)
            if a:
                label = {"gain": "賺錢後", "flat": "持平", "loss": "虧錢後"}[state]
                lines.append(f"| {s['name']} | {label} | {a['n']} | {_f(a['trade_freq_next'], True)} | {_f(a['equity_change_next'], True)} |")
    eff = res["segment_effects"]
    lines += ["", "## 客群之間的分化（代理人指標對客群的 R²）", "", "| 指標 | R² |", "|---|---|"]
    lines += [f"| {k} | {_f(v)} |" for k, v in eff.items()]
    inv = o["invalid"]
    lines += ["", "## 不合格輸出與記憶", "",
              f"- 不合格：{inv['invalid']} / {inv['decisions']}（{_f(inv['rate'], True)}）；原因：{json.dumps(inv['reasons'], ensure_ascii=False)}",
              f"- 反思：{res['memory_distortion']['reflections']} 次（不合格 {res['memory_distortion']['invalid_reflections']}）；"
              f"檢查 {res['memory_distortion']['lessons_checked']} 條，和帳本不一致 {res['memory_distortion']['lessons_mismatched']} 條"]
    if res["reproducibility"]:
        lines += ["", "## 可重複性（重複之間的標準差）", "", "| 客群 | 重複數 | 交易頻率 SD | 淨報酬 SD | PGR − PLR SD |", "|---|---|---|---|---|"]
        for seg, r in res["reproducibility"].items():
            if isinstance(r, dict):
                lines.append(f"| {seg} | {r['reps']} | {_f(r['trade_freq_sd'], True)} | {_f(r['net_return_sd'], True)} | {_f(r['disposition_diff_sd'])} |")
        if "_persona_trade_freq_corr_rep0_rep1" in res["reproducibility"]:
            lines.append(f"\n同一人格在重複 0 與 1 的交易頻率相關：{_f(res['reproducibility']['_persona_trade_freq_corr_rep0_rep1'])}")
    if res["usage"]:
        lines += ["", f"用量：{json.dumps(res['usage'])}"]
    return "\n".join(lines) + "\n"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run 資料夾或 run_id")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    dirs = [Path(r) if Path(r).exists() else OUTPUTS / r for r in args.runs]
    results = []
    for d in dirs:
        res = analyze(d, n_boot=args.boot)
        (d / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        text = report(res)
        (d / "analysis.md").write_text(text, encoding="utf-8", newline="\n")
        results.append(res)
        if not args.compare:
            print(text)
    if args.compare:
        table = compare_runs(results)
        text = "# 多個 run 的比較\n\n" + md_table(table) + "\n"
        print(text)
        if args.out:
            Path(args.out).write_text(text, encoding="utf-8", newline="\n")
    elif args.out:
        Path(args.out).write_text(report(results[-1]), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

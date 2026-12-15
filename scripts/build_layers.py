"""建立人格之上的資料層並凍結（人格集本身不動）。

uv run python scripts/build_layers.py traits [--pilot 20]
uv run python scripts/build_layers.py memory --start 2024-09 --end 2026-10 [--pilot 20]
uv run python scripts/build_layers.py recent --period 2026-10 --as-of "2026 年 10 月中旬" [--pilot 20]
uv run python scripts/build_layers.py holdings [--pilot 20]   # 保險、儲蓄的持有狀態（格子持有率 → 抽樣）
uv run python scripts/build_layers.py life [--pilot 20]       # 生活知識（記憶模組一）：收入、住房、貸款、交通、子女、照顧、投資＋持有狀態
uv run python scripts/build_layers.py industry [--pilot 20]   # 行業（生活經驗層用）：就業者依職業描述歸到行業大類
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from llm import get_settings, load_prompt
from memory import generate as gen
from memory import holdings as hold
from memory import industry as ind
from memory import life as lf
from memory.layers import LAYERS_DIR, freeze_layer, load_layer
from personas.store import active_set_id, load_persona_set

ROOT = Path(__file__).resolve().parents[1]


def _versions(*prompt_ids: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for pid in prompt_ids:
        prompt = load_prompt(pid)
        for t in prompt.templates:
            out[t.id] = t.version
    return out


# 這些層的生成函式不吃 --model，指定了也不會生效；與其悄悄忽略，不如直接擋下
LAYERS_WITHOUT_MODEL = ("memory", "recent", "industry")


def _layer_id(args: argparse.Namespace, suffix: str) -> str:
    """這次要凍結的層名稱（要在呼叫 API 之前就知道，才能先檢查資料夾是否已存在）。"""
    v = args.version
    return {"traits": f"traits-{v}{suffix}", "industry": f"industry-{v}{suffix}", "holdings": f"holdings-{v}{suffix}",
            "life": args.name or f"life-{v}{suffix}", "memory": f"memory-{v}{suffix}",
            "recent": f"recent-{v}{suffix}-{args.period}"}[args.layer]


def _ensure_free(set_id: str, layer_id: str, pilot: int) -> None:
    """凍結的資料夾已存在就在花錢之前停下來（freeze_layer 只在最後才擋，那時 API 費用已經付了）；試跑不凍結，不檢查。"""
    folder = LAYERS_DIR / set_id / layer_id
    if not pilot and folder.exists():
        raise SystemExit(f"{folder} 已存在；資料層凍結後不覆寫。要重做請換 --layer-suffix 或 --version，未呼叫 API")


def _finish(set_id: str, layer_id: str, done: dict, problems: dict, usage: dict, manifest: dict, pilot: int,
            model: str | None = None) -> int:
    print(f"完成 {len(done)}，仍有問題 {len(problems)}：{list(problems.items())[:5]}")
    print(f"usage：{usage}")
    if pilot:
        out = ROOT / "outputs" / "layers_pilot" / set_id / f"{layer_id}.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps({"persona_id": k, **v}, ensure_ascii=False) + "\n" for k, v in done.items()),
                       encoding="utf-8", newline="\n")
        print(f"試跑結果寫入 {out}")
        return 0
    if problems:
        print("有人格沒有合格的結果，不凍結")
        return 1
    settings = get_settings()
    # model：實際送出請求用的模型（--model 優先，沒指定才是 .env 的）；manifest 自帶的 model（例如沿用舊格子）蓋過這裡
    folder = freeze_layer(set_id, layer_id, done, {"model": model or settings.anthropic_model, "effort": settings.anthropic_effort,
                                                    **manifest, "usage": usage})
    print(f"凍結完成：{folder}")
    return 0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("layer", choices=["traits", "memory", "recent", "holdings", "life", "industry"])
    parser.add_argument("--pilot", type=int, default=0)
    parser.add_argument("--start", default="2024-09")
    parser.add_argument("--end", default="2026-10")
    parser.add_argument("--low", type=float, default=0.1, help="金融在意程度百分等級最低時的金融記憶比例")
    parser.add_argument("--high", type=float, default=0.8, help="金融在意程度百分等級最高時的金融記憶比例")
    parser.add_argument("--period", default="2026-10")
    parser.add_argument("--as-of", default="2026 年 10 月中旬")
    parser.add_argument("--version", default="v1")
    parser.add_argument("--limit", type=int, default=0, help="只做前 N 位（開發子樣本），凍結成 <layer>-nN")
    parser.add_argument("--model", default=None, help="生成用的模型（例如用 Sonnet 產生特質，再給 Haiku 使用）")
    parser.add_argument("--layer-suffix", default="", help="附加在層名稱後，例如 s 代表 Sonnet 版")
    parser.add_argument("--reps", type=int, default=3, help="持有狀態層、生活知識層：每個人口格子問幾次取平均")
    parser.add_argument("--holdings", default="holdings-v1", help="生活知識層沿用的持有狀態層")
    parser.add_argument("--cells-from", default="", help="生活知識層：沿用另一個已凍結層的格子比例（不再呼叫 API），例如 life-v1")
    parser.add_argument("--targets", default="", help="生活知識層：水準校準的官方數字，例如 configs/life_targets.yaml")
    parser.add_argument("--name", default="", help="生活知識層：凍結時的層名稱（預設 life-<version>），例如 life-v2；特質層仍用 traits-<version>")
    parser.add_argument("--rho", type=float, default=0.4, help="持有狀態層：持有與「對金錢的在意程度」的相關（高斯 copula）")
    parser.add_argument("--effort", default="high", help="持有狀態層估計格子持有率用的推理檔位")
    args = parser.parse_args()
    if args.model and args.layer in LAYERS_WITHOUT_MODEL:
        parser.error(f"{args.layer} 層不吃 --model（生成函式固定用 .env 的模型）；請改 .env 的 ANTHROPIC_MODEL，或不要加 --model")

    set_id = active_set_id()
    personas = load_persona_set(set_id)
    if args.pilot:
        personas = personas[: args.pilot]
    elif args.limit:
        personas = personas[: args.limit]
    variant = f"-{args.layer_suffix}" if args.layer_suffix else ""
    suffix = variant + (f"-n{args.limit}" if args.limit else "")

    _ensure_free(set_id, _layer_id(args, suffix), args.pilot)  # 在任何 API 呼叫之前

    def cache(layer_id: str) -> Path | None:
        # 試跑不寫快取；開發子樣本與全體共用同一份快取，前 N 位的結果完全一致
        return None if args.pilot else ROOT / "outputs" / "layers_build" / set_id / f"{layer_id}.jsonl"

    if args.layer == "traits":
        done, problems, usage = gen.generate_traits(personas, cache=cache(f"traits-{args.version}{variant}"), model=args.model)
        return _finish(set_id, f"traits-{args.version}{suffix}", done, problems, usage,
                       {"prompt_versions": _versions("memory/traits")}, args.pilot, model=args.model)

    if args.layer == "industry":
        done, problems, usage = ind.classify(personas, cache=cache(f"industry-{args.version}"), effort=args.effort)
        counts = {}
        for r in done.values():
            counts[r["industry"]] = counts.get(r["industry"], 0) + 1
        for k, v in sorted(counts.items(), key=lambda kv: -kv[1]):
            print(f"{ind.INDUSTRIES.get(k, '沒有工作')}：{v}")
        return _finish(set_id, f"industry-{args.version}{suffix}", done, problems, usage,
                       {"industries": ind.INDUSTRIES, "effort": args.effort, "prompt_versions": _versions("memory/industry")}, args.pilot)

    traits = load_layer(set_id, f"traits-{args.version}")
    if args.layer == "holdings":
        cells = list({hold.cell_key(c): c for c in map(hold.cell_of, personas)}.values())
        rates, problems, usage = hold.estimate_cells(cells, reps=args.reps, effort=args.effort, model=args.model,
                                                     cache=cache(f"holdings-{args.version}-cells"))
        done = {} if problems else hold.sample_holdings(personas, rates, traits, rho=args.rho)
        for h in hold.HOLDINGS:
            share = sum(r[h] for r in done.values()) / max(len(done), 1)
            print(f"{h}：{100 * share:.0f}%（{len(cells)} 個格子）")
        return _finish(set_id, f"holdings-{args.version}{suffix}", done, problems, usage,
                       {"cells": rates, "reps": args.reps, "rho": args.rho, "effort": args.effort,
                        "traits_layer": f"traits-{args.version}", "prompt_versions": _versions("memory/holdings")}, args.pilot,
                       model=args.model)
    if args.layer == "life":
        holdings = load_layer(set_id, args.holdings)
        cells = list({lf.cell_key(c): c for c in map(lf.cell_of, personas)}.values())
        if args.cells_from:
            source = json.loads((ROOT / "data" / "layers" / set_id / args.cells_from / "manifest.json").read_text(encoding="utf-8"))
            rates, problems, usage = source["cells"], {}, {}
            estimated = {"cells_from": args.cells_from, "reps": source["reps"], "effort": source["effort"],
                         "model": source.get("model"), "estimate_prompt_versions": source["prompt_versions"]}
        else:
            rates, problems, usage = lf.estimate_cells(cells, reps=args.reps, effort=args.effort, model=args.model,
                                                       cache=cache(f"life-{args.version}-cells"))
            estimated = {"reps": args.reps, "effort": args.effort}
        raw, calibration = rates, {}
        if args.targets and not problems:
            targets = yaml.safe_load((ROOT / args.targets).read_text(encoding="utf-8"))
            rates, deltas = lf.calibrate(rates, load_persona_set(set_id), targets)
            calibration = {"targets": targets, "deltas": deltas, "targets_file": args.targets}
        done = {} if problems else lf.sample_life(personas, rates, traits, holdings)
        for f in lf.NEW_FACTS:
            print(f"{f.key}：{100 * sum(r[f.key] for r in done.values()) / max(len(done), 1):.0f}%")
        for band in lf.INCOME_BANDS:
            print(f"收入 {band}：{100 * sum(r['income'] == band for r in done.values()) / max(len(done), 1):.0f}%")
        print(f"{len(cells)} 個格子")
        return _finish(set_id, args.name or f"life-{args.version}{suffix}", done, problems, usage,
                       {"cells": rates, **({"cells_raw": raw} if calibration else {}), **estimated, "calibration": calibration,
                        "holdings_layer": args.holdings,
                        "income_bands": list(lf.INCOME_BANDS), "income_rho": lf.INCOME_RHO,
                        "attention_rho": {f.key: f.attention_rho for f in lf.NEW_FACTS if f.attention_rho},
                        "traits_layer": f"traits-{args.version}", "prompt_versions": _versions("memory/life")}, args.pilot,
                       model=args.model)
    if args.layer == "memory":
        done, problems, usage, info = gen.generate_streams(personas, traits, args.start, args.end, args.low, args.high,
                                                           cache=cache(f"memory-{args.version}"))
        return _finish(set_id, f"memory-{args.version}{suffix}", done, problems, usage,
                       {**info, "traits_layer": f"traits-{args.version}", "prompt_versions": _versions("memory/stream")}, args.pilot)

    streams = load_layer(set_id, f"memory-{args.version}{suffix}")
    done, problems, usage = gen.generate_recent(personas, streams, args.period, args.as_of,
                                                cache=cache(f"recent-{args.version}-{args.period}"))
    return _finish(set_id, f"recent-{args.version}{suffix}-{args.period}", done, problems, usage,
                   {"period": args.period, "as_of": args.as_of, "memory_layer": f"memory-{args.version}{suffix}",
                    "prompt_versions": _versions("memory/recent")}, args.pilot)


if __name__ == "__main__":
    sys.exit(main())

"""多日投資模擬：逐日決策 → 帳本 → 記憶，輸出到 outputs/invest/<run_id>/（可續跑）。

uv run python scripts/invest/run.py --agent mock --days 60                          # 假代理人（不呼叫模型）
uv run python scripts/invest/run.py --agent mock --days 60 --mock disposition=0     # 關掉處分傾向
uv run python scripts/invest/run.py --agent llm --dry-run                           # Haiku 花費估計（不呼叫模型）
uv run python scripts/invest/run.py --agent llm --show-prompt                       # 印出第 1 天第 1 位的 prompt（不呼叫模型）
uv run python scripts/invest/run.py --agent llm --effort medium --confirm           # 真的呼叫 Haiku（要 --confirm）
uv run python scripts/invest/run.py --agent llm --provider ollama --model qwen2.5:7b --confirm   # 本機 Ollama

--agent llm 沒有 --confirm 時只印花費估計就結束，避免誤觸 API。
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from invest.sim import SimConfig, Simulation, _r5, estimate


def parse_mock(items: list[str]) -> tuple[tuple[str, float], ...]:
    out = []
    for item in items:
        key, _, value = item.partition("=")
        if not value:
            raise SystemExit(f"--mock 要寫成 key=value，收到 {item!r}")
        out.append((key.strip(), float(value)))
    return tuple(sorted(out))


def build_config(args: argparse.Namespace) -> SimConfig:
    return SimConfig(
        segments=args.segments, market=args.market, days=args.days, market_seed=args.market_seed, seed=args.seed,
        agents_per_segment=args.per_segment, reps=args.reps, agent=args.agent, provider=args.provider, model=args.model,
        effort=args.effort, memory=args.memory, mask=not args.no_mask, reflect_every=args.reflect_every,
        retrieve_k=args.k, policy=args.policy, fill=args.fill, mock=parse_mock(args.mock), tag=args.tag,
        style=args.style, tendencies=args.tendencies,
    )


def print_estimate(config: SimConfig, out_tokens: int | None) -> dict:
    est = estimate(config, output_tokens=out_tokens)
    d, r = est["decide"], est["reflect"]
    print(f"run_id：{est['run_id']}")
    print(f"provider：{est['provider']}　model：{est['model'] or '（.env 預設）'}　代理人 {est['agents']} 位 × {est['days']} 天")
    print(f"決策呼叫 {d['calls']:,} 次：system 約 {d['system_tokens']} tokens（{'會' if est['system_cached'] else '不會'}命中快取），"
          f"user 平均 {d['user_tokens_mean']:,}、最多 {d.get('user_tokens_max', 0):,} tokens")
    print(f"反思呼叫 {r['calls']:,} 次")
    print(f"輸入合計約 {d['input_tokens'] + r['input_tokens']:,} tokens，輸出合計約 {d['output_tokens'] + r['output_tokens']:,} tokens"
          f"（每次 {est['output_tokens_per_call']}，含推理）")
    print(f"估計花費：{est['cost_usd']:.2f} 美元　{est['note']}")
    return est


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", choices=["mock", "llm"], default="mock")
    ap.add_argument("--provider", default="", help="anthropic | openai | ollama；空白 = .env 的預設")
    ap.add_argument("--model", default="")
    ap.add_argument("--effort", default="", help="low | medium | high")
    ap.add_argument("--market", default="synthetic_cycle")
    ap.add_argument("--segments", default="segments")
    ap.add_argument("--days", type=int, default=0, help="0 = 行情設定的全部天數")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--market-seed", type=int, default=-1)
    ap.add_argument("--per-segment", type=int, default=0, help="每群幾位；0 = 客群設定的預設")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--memory", choices=["none", "ledger", "full"], default="full")
    ap.add_argument("--no-mask", action="store_true", help="不遮蔽名稱、日期與新聞（消融對照）")
    ap.add_argument("--reflect-every", type=int, default=10)
    ap.add_argument("--k", type=int, default=3, help="每天檢索幾則過去事件")
    ap.add_argument("--policy", choices=["day", "order"], default="day")
    ap.add_argument("--fill", choices=["", "close", "next_close"], default="")
    ap.add_argument("--mock", action="append", default=[], help="MockAgent 參數覆寫，例如 disposition=0")
    ap.add_argument("--style", choices=["", "intuitive"], default="", help="intuitive：決策 prompt 加「跟著直覺，不必完整分析」")
    ap.add_argument("--tendencies", action="store_true", help="人格卡加客群傾向的白話描述（可控性測試，不算重現）")
    ap.add_argument("--tag", default="")
    ap.add_argument("--until", type=int, default=0, help="只跑到第幾天（測試續跑用）")
    ap.add_argument("--dry-run", action="store_true", help="只估呼叫次數、tokens 與花費")
    ap.add_argument("--out-tokens", type=int, default=0, help="估計用的每次輸出 tokens（覆寫預設）")
    ap.add_argument("--show-prompt", action="store_true", help="印出第 1 天第 1 位代理人的 prompt（不呼叫模型）")
    ap.add_argument("--confirm", action="store_true", help="--agent llm 時真的呼叫模型")
    args = ap.parse_args()
    config = build_config(args)

    if args.show_prompt:
        sim = Simulation(config, write=False)
        sim._init_state()
        info = sim.market.day_info(1, config.mask)
        ctx = sim._context(sim.agents[0], 1, info, sim.market.prices_on(1), [], 0.0, _r5(info))
        rp = sim.builder.decide(ctx)
        print("\n\n----- system -----\n".join(("----- system -----",) + rp.system))
        print("\n----- user -----\n" + rp.user)
        print(f"\nprompt 版本：{json.dumps(rp.versions, ensure_ascii=False)}")
        return 0
    if args.dry_run or (config.agent == "llm" and not args.confirm):
        print_estimate(replace(config, agent="llm"), args.out_tokens or None)
        if config.agent == "llm" and not args.dry_run:
            print("\n沒有加 --confirm，不呼叫模型。確認花費後加上 --confirm 再跑。")
        return 0

    sim = Simulation(config)
    out = sim.run(until=args.until or None)
    meta = json.loads((Path(out) / "run.json").read_text(encoding="utf-8"))
    print(f"{meta['run_id']}：{meta['status']}，完成 {meta['days_done']}/{meta['days']} 天，代理人 {len(meta['agents'])} 位")
    print(f"輸出：{out}")
    if meta["usage"]:
        print(f"用量：{meta['usage']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

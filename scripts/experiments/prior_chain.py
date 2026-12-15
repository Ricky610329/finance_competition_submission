"""先驗資訊實驗的施測驅動（docs/events-prior.md）：P1（母體先驗）、P1E（母體先驗加當月事件）、P2（自己的先驗，逐月接力）。

所有施測都走這支，因為它有預算守則（上限 --cap，預設 15 美元，是這個實驗的硬上限）：
- 施測前：已花的（outputs 裡所有這個實驗的 run 依用量重算）加上這次所有待跑 run 的估計（含餘裕）超過上限就拒絕。
- 施測後：輸出 token 超過估計的 1.5 倍、或失敗超過 5%，停下來（P2 是逐月，下一個月不會開始）。
先用 --dry-run：不呼叫 API，列出會跑哪些 run、哪些沿用、提示和 P0 差在哪裡（附渲染範例）和估計花費。

uv run python scripts/experiments/prior_chain.py --arm pop --dry-run                                   # P1
uv run python scripts/experiments/prior_chain.py --arm pop --extra events=recent_events_2026 --reuse-p1 --dry-run   # P1E
uv run python scripts/experiments/prior_chain.py --arm own --dry-run                                   # P2
uv run python scripts/experiments/prior_chain.py --arm pop --extra events=recent_events_2026 --model claude-sonnet-5-5 --n 100 --dry-run   # Sonnet P1E
"""

from __future__ import annotations

import argparse
import difflib
import json
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from ablate import _overrides
from llm.config import use_batch
from personas.store import active_set_id, load_persona_set
from survey.indicators import load_indicator
from survey.prior import load_own_answers, own_prior_source, previous_indicator_id
from survey.routing import config_for
from survey.runner import DEFAULT_MAX_TOKENS, OUTPUTS, RunConfig, build_items, check_reusable, effective_llm, run

ROOT = Path(__file__).resolve().parents[2]
MONTHS = [f"cci_2026_{m:02d}" for m in range(4, 11)]  # 種子月（04）加 05 到 10
# 價格（美元／百萬 tokens）。Haiku：CLAUDE.md「模型與花費」；Sonnet 5.5：scripts/experiments/far_agent2.py 的 PRICES（輸入 2.00、輸出 10.00、
# 快取讀取＝輸入價 × 0.05）。快取寫入：直接呼叫 1.25 倍輸入價、Batch 2.0 倍（1 小時 TTL），和 far_agent2.cost_usd 一致；Batch 全部再五折
PRICES = {"haiku": {"input": 0.10, "output": 0.50, "cache_read": 0.01}, "sonnet": {"input": 2.00, "output": 10.00, "cache_read": 0.10}}
BATCH_DISCOUNT = 0.5
TOKENS_PER_CHAR = 1.16  # 由 2026-06 P0 實測校準：未快取輸入 1,336 token／次 ÷ user 平均 1,156 字（含少量 system 尾段，所以略偏高）
# 輸出（思考）token 相對 P0 的增加：(估計, 餘裕)。只有先驗：0%、+10%。有事件的月份：+10%、+20%
# （4B 的事件臂相對沒有事件，輸出是 1.04 到 1.18 倍；見 docs/events-prior.md 花費估計）
OUTPUT_GROWTH = {"prior": (0.0, 0.10), "events": (0.10, 0.20)}
SONNET_OUTPUT_FACTOR = 1.5  # Sonnet 在 effort high 的思考量沒有實測；餘裕情境另乘 1.5（只用在守則，不是預期值）
CAP_USD = 15.0  # G1 的硬上限。G1 與另一個實驗（X2）共用 30 美元的總上限不變：X2 只花了約 3.7 美元（份額 12），G1 的份額由 10 提到 15
STOP_OUTPUT_RATIO = 1.5  # 實際輸出 token 超過估計的幾倍就停
STOP_FAILURE_RATE = 0.05


def base_config(indicator: str, set_id: str, n: int, base: dict, model: str) -> RunConfig:
    cfg = replace(config_for(load_indicator(indicator), set_id, n), **base)
    return replace(cfg, model=model) if model else cfg


def arm_config(cfg: RunConfig, arm: str, seed: str, extra: dict | None = None) -> RunConfig:
    cfg = replace(cfg, prior="pop") if arm == "pop" else replace(cfg, prior="own", prior_seed=seed)
    return replace(cfg, **extra) if extra else cfg


# ---------------------------------------------------------------- 花費

def model_key(model: str) -> str:
    if model.startswith("claude-haiku"):
        return "haiku"
    if model.startswith("claude-sonnet"):
        return "sonnet"
    raise ValueError(f"{model!r} 沒有價格（只登錄 Haiku 與 Sonnet）；不要用 Opus 施測")


def cost_usd(usage: dict, key: str, batch: bool) -> float:
    p = PRICES[key]
    write = p["input"] * (2.0 if batch else 1.25)
    base = (usage["input"] * p["input"] + usage["cache_read"] * p["cache_read"] + usage["cache_write"] * write + usage["output"] * p["output"]) / 1e6
    return base * (BATCH_DISCOUNT if batch else 1.0)


def estimate_usage(per_call: dict, calls: int, extra_input_per_call: float, output_growth: float, output_factor: float = 1.0) -> dict:
    """依 P0 每次呼叫的用量估一個 run：先驗（與事件）多出來的未快取輸入，加上輸出的增加。"""
    usage = {k: v * calls for k, v in per_call.items()}
    usage["input"] += extra_input_per_call * calls
    usage["output"] *= (1 + output_growth) * output_factor
    return usage


def ledger_usd(outputs: Path | None = None) -> float:
    """這個實驗已花的錢：outputs 裡 run_id 含 _PR-（有先驗）的 run，依 run.json 的用量重算。
    run.json 的 batch 欄位記錄當時有沒有走 Batch；沒有這個欄位的舊 run：Haiku 照直接呼叫算（上界），Sonnet 依現在的 .env。"""
    total = 0.0
    outputs = outputs or OUTPUTS  # 呼叫時才取（測試會換掉 OUTPUTS）
    for folder in outputs.glob("cci_2026_*_PR-*"):
        meta = folder / "run.json"
        if not meta.exists():
            continue
        saved = json.loads(meta.read_text(encoding="utf-8"))
        model = saved.get("model") or (saved.get("llm") or {}).get("model") or ""
        key = model_key(model)
        batch = saved["batch"] if "batch" in saved else (key == "sonnet" and use_batch(model))  # 舊的 run.json 沒記錄：Haiku 當作直接呼叫（上界）
        total += cost_usd(saved["usage"], key, batch=batch)
    return total


def model_parity(cfg: RunConfig, p0_cfg: RunConfig, model_flag: str) -> tuple[str, bool]:
    """新的 run 這次實際會用的模型與檔位，和 P0 當時用的比。P0 的 run.json 只記 model（舊格式沒有 llm 欄位）。跨模型檢查（指定 --model）不比。"""
    now = effective_llm(cfg)
    text = f"{now['provider']}／{now['model']}／effort {now['effort']}"
    meta = OUTPUTS / p0_cfg.run_id / "run.json"
    if model_flag or not meta.exists():
        return f"這次會用：{text}（跨模型檢查，不和 P0 比）" if model_flag else f"這次會用：{text}（P0 沒有 run.json，無法比）", True
    saved = json.loads(meta.read_text(encoding="utf-8"))
    recorded = saved.get("llm") or {}
    old_model = recorded.get("model") or saved.get("model")
    ok = old_model == now["model"] and (not recorded.get("effort") or recorded["effort"] == now["effort"])
    return f"這次會用：{text}；P0 當時：{old_model}" + ("，相同" if ok else "，**不同：P0 與先驗臂不能比，先改 .env 的 ANTHROPIC_MODEL 或 --model**"), ok


def _done(cfg: RunConfig) -> bool:
    return (OUTPUTS / cfg.run_id / "run.json").exists()


def _preview(people: list[dict], p0: RunConfig, cfg: RunConfig, stand_in: dict | None, pid: str | None = None) -> None:
    """渲染一位人格：system 是否和 P0 相同、user 差在哪裡。"""
    items0, info0 = build_items(people, p0)
    items1, info1 = build_items(people, cfg, prior_answers=stand_in)
    pid = pid or next(iter(items1))
    (sys0, user0), (sys1, user1) = items0[pid], items1[pid]
    print(f"  system 和 P0 相同：{sys0 == sys1}；prompt digest 和 P0 不同：{info0['prompt_digest'] != info1['prompt_digest']}；受訪者 {len(items1)} 位（P0 {len(items0)}）")
    print(f"  --- {pid} 的 user 和 P0 的差異（+ 是新增的行）---")
    lines = [l for l in difflib.unified_diff(user0.splitlines(), user1.splitlines(), lineterm="", n=1) if not l.startswith(("---", "+++"))]
    for line in lines[:34]:
        print("  " + line)
    if len(lines) > 34:
        print(f"  …（其餘 {len(lines) - 34} 行省略）")


def plan_month(people, m: str, p0: RunConfig, cfg: RunConfig, stand_in: dict | None, args) -> dict:
    """一個月的計畫：要不要新跑、沿用誰、有沒有事件、多出多少輸入、估計用量（只用 Haiku 的 P0 當參考）。"""
    items_p0, _ = build_items(people, p0)
    items, info = build_items(people, cfg, prior_answers=stand_in)
    extra_chars = sum(len(items[p][1]) - len(items_p0[p][1]) for p in items) / max(len(items), 1)
    reuse = None
    has_events = False
    if cfg.events:
        plain = replace(cfg, events="")  # 同一個月、同一個先驗、沒有事件
        _, info_plain = build_items(people, plain, prior_answers=stand_in)
        has_events = info_plain["prompt_digest"] != info["prompt_digest"]
        if not has_events and args.reuse_p1:
            reuse = plain  # 視窗裡沒有事件：提示和 P1 完全相同，沿用 P1 的 run
    return {"month": m, "cfg": cfg, "items": len(items), "has_events": has_events, "reuse": reuse, "extra_in": extra_chars * TOKENS_PER_CHAR,
            "digest": info["prompt_digest"]}


def estimates(plan: dict, ref: tuple[dict, int] | None, model: str) -> dict | None:
    """(估計, 含餘裕) 兩種用量與美元。沒有參考用量就回傳 None。"""
    if ref is None:
        return None
    ref_usage, ref_calls = ref
    per_call = {k: v / ref_calls for k, v in ref_usage.items()}
    key = model_key(model)
    batch = use_batch(model)
    grow_nom, grow_margin = OUTPUT_GROWTH["events" if plan["has_events"] else "prior"]
    factor = SONNET_OUTPUT_FACTOR if key == "sonnet" else 1.0
    nominal = estimate_usage(per_call, plan["items"], plan["extra_in"], grow_nom)
    margin = estimate_usage(per_call, plan["items"], plan["extra_in"], grow_margin, factor)
    return {"nominal": nominal, "margin": margin, "usd_nominal": cost_usd(nominal, key, batch), "usd_margin": cost_usd(margin, key, batch),
            "key": key, "batch": batch}


def calibrate(ests: dict, cfgs: dict, pending: list[str], factor: float | None = None) -> float | None:
    """同一批裡已經跑完的月份（先導）有實際用量時，用實際輸出 ÷ 估計輸出校正還沒跑的月份：只看成本，不看答案。
    校正後，餘裕情境 = 校正後估計的輸出再加一成。回傳校正係數（沒有已完成的月份就回傳 None）。
    factor：直接指定係數（改用較小的 n 之後，沿用先導量到的係數；係數是比例，和 n 無關）。"""
    if factor is None:
        done = [m for m in ests if ests[m] and _done(cfgs[m])]
        if not done or not pending:
            return None
        actual = sum(json.loads((OUTPUTS / cfgs[m].run_id / "run.json").read_text(encoding="utf-8"))["usage"]["output"] for m in done)
        factor = actual / sum(ests[m]["nominal"]["output"] for m in done)
    for m in pending:
        e = ests[m]
        e["nominal"] = {**e["nominal"], "output": e["nominal"]["output"] * factor}
        e["margin"] = {**e["nominal"], "output": e["nominal"]["output"] * 1.10}
        e["usd_nominal"] = cost_usd(e["nominal"], e["key"], e["batch"])
        e["usd_margin"] = cost_usd(e["margin"], e["key"], e["batch"])
    return factor


def check_stop_rules(cfg: RunConfig, est: dict | None) -> str | None:
    """跑完一個 run 之後的停止規則：失敗率與輸出 token。回傳要停的理由，沒事回傳 None。"""
    saved = json.loads((OUTPUTS / cfg.run_id / "run.json").read_text(encoding="utf-8"))
    calls = sum(1 for _ in (OUTPUTS / cfg.run_id / "responses.jsonl").open(encoding="utf-8")) + len(saved.get("failures") or {})
    if calls and len(saved.get("failures") or {}) / calls > STOP_FAILURE_RATE:
        return f"{cfg.run_id}：失敗 {len(saved['failures'])}/{calls}，超過 {STOP_FAILURE_RATE:.0%}"
    if est and saved["usage"]["output"] > STOP_OUTPUT_RATIO * est["nominal"]["output"]:
        return f"{cfg.run_id}：輸出 {saved['usage']['output']:,} token，超過估計 {est['nominal']['output']:,.0f} 的 {STOP_OUTPUT_RATIO} 倍"
    return None


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=["pop", "own"], required=True, help="pop＝P1 母體先驗（加 --extra events=… 就是 P1E）；own＝P2 自己的先驗（逐月接力）")
    parser.add_argument("--months", nargs="+", default=None, help="依時間排序的指標 id。預設：own 是 04 到 10（04 是種子月，用 P0 的輸出）；pop 是 05 到 10（04 的上個月 2026-03 沒有指標）")
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--model", default="", help="空字串＝.env 預設（Haiku）；Sonnet 例如 claude-sonnet-5-5")
    parser.add_argument("--base", nargs="*", default=["memory_layer="], help="對照組（P0）在現行路由上改的設定；預設不放記憶池，和 4B 一致，08 到 10 月的設定才和 04 到 07 月相同")
    parser.add_argument("--extra", nargs="*", default=[], help="先驗臂額外的設定，例如 events=recent_events_2026（P1E）")
    parser.add_argument("--reuse-p1", action="store_true", help="P1E：視窗裡沒有事件的月份，提示和 P1 完全相同，沿用 P1 的 run，不另外施測")
    parser.add_argument("--cap", type=float, default=CAP_USD, help="這個實驗的硬上限（美元）")
    parser.add_argument("--fallback-n", type=int, default=0, help="先導之後，依先導實際花費推算 --n 放不進上限時，其餘月份自動改用這個較小的 n（只看成本，不看答案）；0＝不改")
    parser.add_argument("--workers", type=int, default=6, help="pop 的月份彼此獨立，可以同時送")
    parser.add_argument("--retry-failures", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    set_id = active_set_id()
    people = load_persona_set(set_id)
    base, extra = _overrides(args.base), _overrides(args.extra)
    months = args.months or (MONTHS if args.arm == "own" else MONTHS[1:])
    seed = months[0] if args.arm == "own" else ""
    todo_months = months[1:] if args.arm == "own" else months  # pop 的每個月都跑；own 的種子月不跑（它的輸出就是 P0）
    p0 = {m: base_config(m, set_id, args.n, base, args.model) for m in months}
    cfgs = {m: arm_config(p0[m], args.arm, seed, extra) for m in todo_months}

    if args.arm == "own":  # 種子月要有 P0 的輸出，鏈才接得起來
        if not _done(p0[seed]):
            print(f"種子月 {seed} 沒有 P0 的施測：{p0[seed].run_id}", file=sys.stderr)
            return 1
        for m in todo_months:  # 上游的設定要和 own_prior_source 推出來的一致：種子月的上游是 P0，其餘是上個月的 P2
            prev = previous_indicator_id(load_indicator(m))
            if prev not in months:
                print(f"{m} 的上個月 {prev} 不在 --months 裡，鏈是斷的", file=sys.stderr)
                return 1
            assert own_prior_source(cfgs[m]).run_id == (p0[seed] if prev == seed else cfgs[prev]).run_id
    stand_in = load_own_answers(OUTPUTS / own_prior_source(cfgs[todo_months[0]]).run_id) if args.arm == "own" else None

    print(f"arm={args.arm}  模型={args.model or '.env 預設'}  n={args.n}  對照組設定={base}  額外設定={extra or '無'}")
    parity_text, parity_ok = model_parity(cfgs[todo_months[0]], p0[todo_months[0]], args.model)
    print(parity_text)
    if not parity_ok and not args.dry_run:
        return 1

    # 用量參考：Haiku、n=300 的 P0（Sonnet 與 n 較小的沒有同設定的 P0）
    ref = None
    for m in todo_months:
        ref_dir = OUTPUTS / base_config(m, set_id, 300, base, "").run_id
        if (ref_dir / "run.json").exists():
            ref = (json.loads((ref_dir / "run.json").read_text(encoding="utf-8"))["usage"], sum(1 for _ in (ref_dir / "responses.jsonl").open(encoding="utf-8")))
            break
    model = effective_llm(cfgs[todo_months[0]])["model"]
    if args.fallback_n:  # 上次因為放不進上限已經改用較小 n 跑完的月份：算作完成
        for m in todo_months:
            fb = replace(cfgs[m], n=args.fallback_n)
            if not _done(cfgs[m]) and _done(fb):
                cfgs[m], p0[m] = fb, replace(p0[m], n=args.fallback_n)

    def make_plan(cfgs_n: dict, p0_n: dict):
        plans_n = {m: plan_month(people, m, p0_n[m], cfgs_n[m], stand_in, args) for m in todo_months}
        return plans_n, {m: estimates(plans_n[m], ref, model) for m in todo_months}

    def pending_of(cfgs_n: dict, plans_n: dict) -> list[str]:
        return [m for m in todo_months if not _done(cfgs_n[m]) and plans_n[m]["reuse"] is None]

    plans, ests = make_plan(cfgs, p0)
    pending = pending_of(cfgs, plans)
    factor = calibrate(ests, cfgs, pending)
    if factor is not None:
        print(f"依已完成的月份校正輸出 token：實際 ÷ 估計 = {factor:.2f}（只用成本，不看答案）")
    spent = ledger_usd()
    margin_now = sum(ests[m]["usd_margin"] for m in pending) if ref is not None else 0.0
    if args.fallback_n and 0 < args.fallback_n < args.n and pending and factor is not None and spent + margin_now > args.cap:
        # 先導的實際花費推算：n 放不進上限 → 其餘月份改用 fallback_n（已完成的先導月份不動；決定只看成本）
        fb_p0 = {m: replace(p0[m], n=args.fallback_n) for m in todo_months}
        fb_cfgs = {m: replace(cfgs[m], n=args.fallback_n) for m in todo_months}
        fb_plans, fb_ests = make_plan(fb_cfgs, fb_p0)
        for m in pending:
            cfgs[m], p0[m], plans[m], ests[m] = fb_cfgs[m], fb_p0[m], fb_plans[m], fb_ests[m]
        pending = pending_of(cfgs, plans)
        calibrate(ests, cfgs, pending, factor=factor)
        print(f"先導推算：已花 {spent:.2f} ＋ n={args.n} 其餘月份含餘裕 {margin_now:.2f} ＞ 上限 {args.cap:.2f}；"
              f"其餘 {len(pending)} 個月自動改用 n={args.fallback_n}（只看成本，不看答案）")
    total_nom = total_margin = 0.0
    for m in todo_months:
        plan, est = plans[m], ests[m]
        if plan["reuse"] is not None:
            state = f"沿用 P1（視窗裡沒有事件，提示相同）：{plan['reuse'].run_id}"
        elif _done(cfgs[m]):
            state = "已完成（沿用）"
        else:
            waiting = args.arm == "own" and not _done(own_prior_source(cfgs[m]))
            state = "要新跑" + ("（等上游月份施測完）" if waiting else "")
        note = "；有事件" if plan["has_events"] else ""
        cost = f"；估計 {est['usd_nominal']:.2f}、含餘裕 {est['usd_margin']:.2f} 美元（{'Batch' if est['batch'] else '直接呼叫'}）" if est and m in pending else ""
        print(f"{m}: {state}{note}；每次多出約 {plan['extra_in']:.0f} 個輸入 token{cost}\n  {cfgs[m].run_id}")
        if est and m in pending:
            total_nom += est["usd_nominal"]
            total_margin += est["usd_margin"]
    print(f"\n待跑 {len(pending)} 個 run；估計合計 {total_nom:.2f} 美元、含餘裕 {total_margin:.2f} 美元；已花（這個實驗，上界）{spent:.2f}；上限 {args.cap:.2f}"
          f"；跑完後最壞 {spent + total_margin:.2f}")

    if args.dry_run:
        first = next((m for m in todo_months if plans[m]["has_events"]), todo_months[0])
        print(f"\n渲染範例（{first}）")
        _preview(people, p0[first], cfgs[first], stand_in)
        if args.arm == "own" and len(todo_months) > 1:
            print(f"\n渲染範例（{todo_months[1]}；上游尚未施測，先驗用種子月輸出示意）")
            _preview(people, p0[todo_months[1]], cfgs[todo_months[1]], stand_in)
        if ref is None:
            print("沒有 P0 的用量可參考，無法估花費")
        elif ests[todo_months[0]]["key"] == "sonnet":
            print("\nSonnet 的 token 量以 Haiku 同設定為參考（輸出的餘裕情境另乘 %.1f）：" % SONNET_OUTPUT_FACTOR)
            for k in ("input", "output", "cache_read", "cache_write"):
                print(f"  {k}: 估計 {sum(ests[m]['nominal'][k] for m in pending):,.0f}；含餘裕 {sum(ests[m]['margin'][k] for m in pending):,.0f}")
        return 0

    if ref is None:
        print("沒有 P0 的用量可參考，無法做預算檢查，不施測", file=sys.stderr)
        return 3
    if spent + total_margin > args.cap:
        print(f"超過上限：已花 {spent:.2f} ＋ 這次含餘裕 {total_margin:.2f} ＞ {args.cap:.2f}。不施測；縮小範圍（--months、--n）或放掉 Sonnet", file=sys.stderr)
        return 3
    for m in pending:  # 已完成的 run 若 prompt 已改版會在這裡拋錯，而不是悄悄沿用
        check_reusable(OUTPUTS / cfgs[m].run_id, cfgs[m], max_tokens=DEFAULT_MAX_TOKENS)

    stop = None
    if args.arm == "pop":
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(lambda m: run(people, cfgs[m], retry_failures=args.retry_failures), pending))
        for m in pending:
            stop = stop or check_stop_rules(cfgs[m], ests[m])
    else:
        for m in todo_months:  # 依月份順序：上個月完成才輪到這個月
            if m in pending:
                run(people, cfgs[m], retry_failures=args.retry_failures)
                print(f"{m} 完成", flush=True)
                stop = check_stop_rules(cfgs[m], ests[m])
                if stop:
                    break
    print(f"已花（這個實驗，上界）{ledger_usd():.2f} 美元，上限 {args.cap:.2f}")
    if stop:
        print(f"停止規則觸發：{stop}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""劑量反應研究（事先登錄：docs/dose-response.md）：年金每月給付 7 個水準 × 有沒有「隨機指派說明」。

三個子命令。plan 與 analyze 都不呼叫 API；run 要明確加 --execute 才會花錢。

uv run python scripts/experiments/dose_response.py plan [--stage haiku] [--show-prompt]   # 條件、渲染的提示、花費估計
uv run python scripts/experiments/dose_response.py run --stage pilot --execute              # 小批次：只檢查格式與花費，不分析
uv run python scripts/experiments/dose_response.py run --stage haiku --execute              # 主實驗（Haiku、7 水準 × 2、前 300 位人格）
uv run python scripts/experiments/dose_response.py run --stage sonnet --execute             # 跨模型（Sonnet、4 水準 × 2、前 150 位人格）
uv run python scripts/experiments/dose_response.py analyze --stage haiku                    # 只讀已完成的 run → docs/experiments/dose_response.json

階段與花費上限在 STAGES；run 在送出前用保守估計（悲觀欄）檢查，超過上限就拒絕。
同一個 run_id 與同樣的提示會沿用既有結果，不重複花錢（survey.runner.run 的規則）。
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from llm.config import get_settings, use_batch
from personas.store import active_set_id, load_persona_set
from survey.bootstrap import run_matrix
from survey.dose_response import Rules, analyze_arm, compare_arms, option_distribution, span_doublings
from survey.indicators import load_indicator
from survey.runner import OUTPUTS, RunConfig, build_items, respondents, run
from survey.scenarios import Condition, expand, load_scenario, option_share, segment_of

ROOT = Path(__file__).resolve().parents[2]
RESULT = ROOT / "docs" / "experiments" / "dose_response.json"
SCENARIO = "retire_income_dose"
OLD_SCENARIO = "retire_income_product"  # 舊情境（凍結）：重現檢查用
LIFE_LAYER = "life-v2"  # 與 retire_income_product 的 run 相同（run_scenario.py 的慣用設定）
HAIKU, SONNET = "claude-haiku-5-5", "claude-sonnet-5-5"
ARMS = ("plain", "random")
ALL_LEVELS = [1500, 2100, 3000, 4200, 6000, 8500, 12000]
DOUBLINGS = [1500, 3000, 6000, 12000]
OPTIONS = ["定期存款", "月配息 ETF", "年金保險", "三種都不選"]


@dataclass(frozen=True)
class Stage:
    model: str
    effort: str
    levels: list[int]
    n: int  # RunConfig.n：取前 n 位人格再依母體（25–70 歲）篩選
    cap_usd: float  # 登錄的花費上限（docs/dose-response.md 第 4 節）；run 用悲觀估計檢查（Sonnet 改用 pilot_sonnet 的實測，見 gate）
    role: str


STAGES: dict[str, Stage] = {
    "pilot": Stage(HAIKU, "medium", [1500, 12000], 20, 0.10, "只檢查格式、渲染與每次呼叫花費；不分析、不調整任何提示或門檻"),
    "pilot_sonnet": Stage(SONNET, "medium", [1500, 12000], 10, 0.32, "Sonnet 小批次：量每次呼叫的輸出 tokens，決定正式跑 sonnet 還是後備的 sonnet_small；不分析"),
    "haiku": Stage(HAIKU, "medium", ALL_LEVELS, 300, 2.00, "主實驗：7 水準 × 2 說明方式，前 300 位人格（母體內約 235 人）"),
    "sonnet": Stage(SONNET, "medium", DOUBLINGS, 150, 8.30, "跨模型：4 水準 × 2，前 150 位人格（母體內約 118 人），走 Batch"),
    "haiku_high": Stage(HAIKU, "high", DOUBLINGS, 150, 1.20, "次要：推理檔位 high（4 水準 × 2、同一批 150 位），檢查「持平」是不是 medium 檔位造成的；有餘裕才跑"),
    "sonnet_small": Stage(SONNET, "medium", [1500, 4200, 12000], 100, 4.50, "後備：Sonnet 預算不夠時改跑 3 水準 × 2、前 100 位人格（母體內約 78 人）"),
}

# 每次呼叫的 token：retire_income_product 的 8 個 Haiku medium run（各 235 人）實測，輸入 1,333、快取讀取 1,588–1,613、輸出 396–412
TOKENS = {
    ("haiku", "medium"): {"point": {"input": 1333, "cache_read": 1600, "cache_write": 5, "output": 405},
                          "worst": {"input": 2946, "cache_read": 0, "cache_write": 0, "output": 600}},
    # high：src/invest/sim.py 記的 Haiku high 過去 55,779 次呼叫平均 1,145 輸出（不是這個任務，是假設）
    ("haiku", "high"): {"point": {"input": 1333, "cache_read": 1600, "cache_write": 5, "output": 1150},
                        "worst": {"input": 2946, "cache_read": 0, "cache_write": 0, "output": 1700}},
    # Sonnet medium：沒有這個任務的實測；CCI 題的 Sonnet medium run 每次輸出 891–967，取 800 為點估、1,100 為悲觀（高過 CCI 的最大值 14%）
    ("sonnet", "medium"): {"point": {"input": 1333, "cache_read": 1600, "cache_write": 5, "output": 800},
                           "worst": {"input": 2946, "cache_read": 0, "cache_write": 0, "output": 1100}},
}
# 美元／每百萬 tokens。Haiku 見 CLAUDE.md；Sonnet 5.5 不在 src/llm 裡，取 scripts/experiments/far_agent2.py 的 PRICES（來源：docs/far-trans-agent2.md 第 217 行）
PRICES = {"haiku": {"input": 0.10, "output": 0.50, "cache_read": 0.01}, "sonnet": {"input": 2.00, "output": 10.00, "cache_read": 0.10}}


def model_key(model: str) -> str:
    return "sonnet" if "sonnet" in model else "haiku"


def call_cost(model: str, tokens: dict[str, int], batch: bool) -> float:
    """一次呼叫的美元。直接呼叫的快取寫入 1.25 倍輸入價；Batch 全部五折、快取寫入用 1 小時 TTL（2 倍，保守）。"""
    p = PRICES[model_key(model)]
    write = 2.0 if batch else 1.25
    base = (tokens["input"] * p["input"] + tokens["cache_read"] * p["cache_read"] + tokens["cache_write"] * p["input"] * write
            + tokens["output"] * p["output"]) / 1e6
    return base * (0.5 if batch else 1.0)


def stage_conditions(stage: Stage) -> list[Condition]:
    return [c for c in expand(SCENARIO) if c.factors["annuity_monthly"] in stage.levels]


def stage_config(stage: Stage, condition: Condition, set_id: str) -> RunConfig:
    return RunConfig(indicator=condition.id, persona_set=set_id, n=stage.n, frame="roleplay", effort=stage.effort,
                     model="" if stage.model == HAIKU else stage.model, life_layer=LIFE_LAYER)


def eligible_count(stage: Stage, people: list[dict[str, Any]]) -> int:
    ind = load_indicator(stage_conditions(stage)[0].id)
    return len(respondents(people, ind, stage.n))


def estimate(stage: Stage, n_resp: int) -> dict[str, Any]:
    calls = len(stage_conditions(stage)) * n_resp
    tok = TOKENS[(model_key(stage.model), stage.effort)]
    return {"calls": calls, "direct_point": calls * call_cost(stage.model, tok["point"], False),
            "batch_point": calls * call_cost(stage.model, tok["point"], True),
            "direct_worst": calls * call_cost(stage.model, tok["worst"], False),
            "batch_worst": calls * call_cost(stage.model, tok["worst"], True)}


def uses_batch(stage: Stage) -> bool:
    return use_batch(stage.model, get_settings())


# ---------------------------------------------------------------------------------------------
# plan：不呼叫 API
# ---------------------------------------------------------------------------------------------


def cmd_plan(args: argparse.Namespace) -> int:
    set_id = active_set_id()
    people = load_persona_set(set_id)
    sc = load_scenario(SCENARIO)
    print(f"情境 {SCENARIO}：{len(expand(SCENARIO))} 個條件；因子 {json.dumps(sc['factors'], ensure_ascii=False)}\n")
    print("| 階段 | 模型 | 檔位 | 水準 | 人格數 | 條件 | 呼叫 | 直接（點）| Batch（點）| 直接（悲觀）| Batch（悲觀）| 上限 | 這次會走 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    total = {"direct_point": 0.0, "batch_point": 0.0, "direct_worst": 0.0, "batch_worst": 0.0}
    planned = {"point": 0.0, "worst": 0.0}  # 依每個階段實際會走的方式（Sonnet 預設 Batch、Haiku 看 .env）
    for name, stage in STAGES.items():
        if name.startswith("pilot"):
            continue
        n_resp = eligible_count(stage, people)
        e = estimate(stage, n_resp)
        if name != "sonnet_small":  # 後備方案不和主方案相加
            for k in total:
                total[k] += e[k]
            mode = "batch" if uses_batch(stage) else "direct"
            planned["point"] += e[f"{mode}_point"]
            planned["worst"] += e[f"{mode}_worst"]
        print(f"| {name} | {stage.model.replace('claude-', '')} | {stage.effort} | {len(stage.levels)} | {n_resp} | {len(stage_conditions(stage))} | "
              f"{e['calls']:,} | {e['direct_point']:.2f} | {e['batch_point']:.2f} | {e['direct_worst']:.2f} | {e['batch_worst']:.2f} | {stage.cap_usd:.2f} | "
              f"{'Batch' if uses_batch(stage) else '直接呼叫'} |")
    print(f"| 合計（haiku＋sonnet＋haiku_high；不含 pilot 與後備） | | | | | | | {total['direct_point']:.2f} | {total['batch_point']:.2f} | {total['direct_worst']:.2f} | {total['batch_worst']:.2f} | {sum(st.cap_usd for n, st in STAGES.items() if n != 'sonnet_small'):.2f}（含兩個 pilot） | |")
    pilots = {}
    for name in ("pilot", "pilot_sonnet"):
        st = STAGES[name]
        e = estimate(st, eligible_count(st, people))
        mode = "batch" if uses_batch(st) else "direct"
        pilots[name] = (e[f"{mode}_point"], e[f"{mode}_worst"])
        print(f"\n{name}：{e['calls']} 次呼叫，{'Batch' if mode == 'batch' else '直接呼叫'}，約 {pilots[name][0]:.3f}、悲觀 {pilots[name][1]:.3f} 美元。", end="")
    print(f"\n依「這次會走」的方式：兩個 pilot＋haiku＋sonnet＋haiku_high 合計點估計 {planned['point'] + sum(v[0] for v in pilots.values()):.2f}、"
          f"悲觀 {planned['worst'] + sum(v[1] for v in pilots.values()):.2f} 美元（預算 12.00）。")
    if args.show_prompt:
        show_prompt(people, set_id, args.level)
    return 0


def show_prompt(people: list[dict[str, Any]], set_id: str, level: int) -> None:
    """第一位母體內的人格，在指定給付水準下，沒有說明與有說明的提示（只渲染，不呼叫 API）。"""
    stage = STAGES["haiku"]
    for arm in ARMS:
        cond = next(c for c in stage_conditions(stage) if c.factors["annuity_monthly"] == level and c.factors["assignment"] == arm)
        cfg = stage_config(stage, cond, set_id)
        items, info = build_items(people, cfg)
        pid = next(iter(items))
        system, user = items[pid]
        print(f"\n{'=' * 20} {cond.id}（人格 {pid}）{'=' * 20}")
        print(f"[system 共 {len(system)} 段，{sum(map(len, system)):,} 字元；以下是最後一段＝問卷本體]\n{system[-1]}")
        print(f"\n[user：{len(user):,} 字元]\n{user}")
        print(f"\nprompt_digest {info['prompt_digest'][:16]}…  versions {info['prompt_versions']}")


# ---------------------------------------------------------------------------------------------
# run：花錢
# ---------------------------------------------------------------------------------------------


SAFETY = 1.3  # 用 pilot 實測的每次呼叫花費推正式階段時的安全倍數（pilot 人少、快取命中低，實測偏保守；輸出長度的波動另外靠這個倍數吸收）
PILOT_FOR = {"sonnet": "pilot_sonnet", "sonnet_small": "pilot_sonnet"}  # Sonnet 沒有這個任務的歷史用量：正式階段的花費上限用 pilot 的實測檢查


def measured_per_call(pilot: str, set_id: str, outputs: Path = OUTPUTS) -> dict[str, float] | None:
    """pilot 各條件 run.json 的用量 ÷ 呼叫數（作答 + 失敗）；有任何條件還沒跑完就回 None。"""
    usage = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
    calls = 0
    for c in stage_conditions(STAGES[pilot]):
        run_dir = outputs / stage_config(STAGES[pilot], c, set_id).run_id
        if not (run_dir / "run.json").exists():
            return None
        meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        calls += len((run_dir / "responses.jsonl").read_text(encoding="utf-8").splitlines()) + len(meta.get("failures") or {})
        for k in usage:
            usage[k] += meta["usage"].get(k, 0)
    return {k: v / calls for k, v in usage.items()} if calls else None


def gate(name: str, n_resp: int, set_id: str, outputs: Path = OUTPUTS) -> tuple[bool, str, float]:
    """花費檢查，回傳 (通過, 說明, 這次用來比較的預估美元)。

    Haiku：用悲觀的 token 假設（沒有快取、輸出 600 或 1,700）。
    Sonnet 正式階段：沒有這個任務的歷史用量，必須先有 pilot_sonnet 的實測；每次呼叫實測花費 × 呼叫數 × SAFETY 超過上限就拒絕（改跑後備的 sonnet_small）。
    """
    stage = STAGES[name]
    e = estimate(stage, n_resp)
    if name in PILOT_FOR:
        per_call = measured_per_call(PILOT_FOR[name], set_id, outputs)
        if per_call is None:
            return False, f"{name} 需要先跑完 {PILOT_FOR[name]}（量 Sonnet 每次呼叫的實際 tokens），再決定能不能跑", float("nan")
        projected = e["calls"] * call_cost(stage.model, per_call, uses_batch(stage)) * SAFETY
        detail = f"{PILOT_FOR[name]} 實測每次呼叫 {({k: round(v) for k, v in per_call.items()})}，× {e['calls']:,} 次 × 安全倍數 {SAFETY}"
        if projected > stage.cap_usd:
            fallback = "；請改跑後備的 sonnet_small" if name == "sonnet" else ""
            return False, f"{detail} ≈ {projected:.2f} 美元，超過上限 {stage.cap_usd:.2f}{fallback}", projected
        return True, f"{detail} ≈ {projected:.2f} 美元，在上限 {stage.cap_usd:.2f} 內", projected
    worst = e["batch_worst"] if uses_batch(stage) else e["direct_worst"]
    point = e["batch_point"] if uses_batch(stage) else e["direct_point"]
    detail = f"{e['calls']:,} 次呼叫，{'Batch' if uses_batch(stage) else '直接呼叫'}；估計 {point:.2f} 美元（悲觀 {worst:.2f}），上限 {stage.cap_usd:.2f}"
    if worst > stage.cap_usd:
        return False, f"{detail}；悲觀估計超過登錄的上限", worst
    return True, detail, worst


def cmd_run(args: argparse.Namespace) -> int:
    stage = STAGES[args.stage]
    set_id = active_set_id()
    people = load_persona_set(set_id)
    n_resp = eligible_count(stage, people)
    e = estimate(stage, n_resp)
    ok, message, _ = gate(args.stage, n_resp, set_id)
    print(f"階段 {args.stage}：{message}")
    if not ok:
        print("拒絕執行。要縮小設計請先改 docs/dose-response.md。")
        return 2
    if not args.execute:
        print("沒有加 --execute，不呼叫 API。")
        return 0
    configs = {c.id: stage_config(stage, c, set_id) for c in stage_conditions(stage)}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda cfg: run(people, cfg), configs.values()))
    usage = {k: 0 for k in ("input", "output", "cache_read", "cache_write")}
    for cfg in configs.values():
        for k, v in json.loads((OUTPUTS / cfg.run_id / "run.json").read_text(encoding="utf-8"))["usage"].items():
            usage[k] += v
    calls = max(e["calls"], 1)
    per_call = {k: v / calls for k, v in usage.items()}
    spent = calls * call_cost(stage.model, per_call, uses_batch(stage))
    print(f"完成。用量 {usage}；每次呼叫 {({k: round(v) for k, v in per_call.items()})}；依價格表約 {spent:.3f} 美元。請把實際花費記進 docs/memo.md。")
    return 0


# ---------------------------------------------------------------------------------------------
# analyze：只讀已完成的 run
# ---------------------------------------------------------------------------------------------


def load_arm_matrices(stage: Stage, people: dict[str, dict[str, Any]], set_id: str, outputs: Path = OUTPUTS) -> dict[str, Any]:
    """每個說明方式：選年金的機率矩陣 (人格, 水準) 與各選項的矩陣。只保留所有條件都有作答的人格，才能配對。"""
    conditions = stage_conditions(stage)
    per_cond: dict[str, dict[str, dict[str, float]]] = {}
    for c in conditions:
        cfg = stage_config(stage, c, set_id)
        run_dir = outputs / cfg.run_id
        if not (run_dir / "responses.jsonl").exists():
            raise SystemExit(f"缺少 run：{cfg.run_id}")
        ind = load_indicator(c.id)
        m = run_matrix(run_dir, ind, people)
        per_cond[c.id] = {o: option_share(m, ind, "choice", [o]) for o in OPTIONS}
    ids = sorted(set.intersection(*(set(v[OPTIONS[0]]) for v in per_cond.values())))
    out: dict[str, Any] = {"ids": ids}
    for arm in ARMS:
        cols = [c for lv in stage.levels for c in conditions if c.factors["annuity_monthly"] == lv and c.factors["assignment"] == arm]
        out[arm] = {o: np.array([[per_cond[c.id][o][pid] for c in cols] for pid in ids]) for o in OPTIONS}
    return out


def analyze_stage(stage: Stage, mats: dict[str, Any], people: dict[str, dict[str, Any]], rules: Rules) -> dict[str, Any]:
    levels = stage.levels
    span_doublings(levels)
    res: dict[str, Any] = {"n_personas": len(mats["ids"]), "levels": levels, "model": stage.model, "effort": stage.effort, "arms": {}}
    for arm in ARMS:
        a = analyze_arm(mats[arm]["年金保險"], levels, rules)
        a["options_pct"] = option_distribution(mats[arm])
        bands: dict[str, list[int]] = {}
        for i, pid in enumerate(mats["ids"]):
            bands.setdefault(segment_of(people[pid])["年齡"], []).append(i)
        a["delta_by_age_pp"] = {b: float(100 * (mats[arm]["年金保險"][ix, -1] - mats[arm]["年金保險"][ix, 0]).mean()) for b, ix in sorted(bands.items())}
        a["sensitivity_labels"] = {f"X{x:g}_Y{y:.0%}": analyze_arm(mats[arm]["年金保險"], levels, replace(rules, flat_pp=x, step_frac=y))["label_zh"]
                                   for x in (5.0, 10.0, 15.0) for y in (0.4, 0.5, 0.6)}  # 只是敏感度檢查，登錄的門檻是 X10_Y50%
        a["persona_level"] = {"frac_rise_over_5pp": float(np.mean(mats[arm]["年金保險"][:, -1] - mats[arm]["年金保險"][:, 0] > 0.05))}
        res["arms"][arm] = a
    res["disclosure_effect"] = compare_arms(mats["plain"]["年金保險"], mats["random"]["年金保險"], levels, rules)
    return res


def print_stage(name: str, res: dict[str, Any]) -> None:
    print(f"\n## {name}：{res['model']} {res['effort']}，{res['n_personas']} 位人格\n")
    print("| 給付（元） | " + " | ".join(f"{lv:,}" for lv in res["levels"]) + " | 斜率（pp／加倍）[95%] | 總變化（pp）[95%] | 分類 |")
    print("|---|" + "---|" * (len(res["levels"]) + 3))
    for arm, a in res["arms"].items():
        shares = " | ".join(f"{s:.1f}" for s in a["share_pct"])
        print(f"| 選年金 %（{arm}） | {shares} | {a['slope_pp_per_doubling']:+.2f} [{a['slope_ci'][0]:+.2f}, {a['slope_ci'][1]:+.2f}] | "
              f"{a['delta_pp']:+.1f} [{a['delta_ci'][0]:+.1f}, {a['delta_ci'][1]:+.1f}] | {a['label_zh']}（全距 {a['range_pp']:.1f} pp；最大跳升占 {a['jump_frac']:.0%}） |")
    d = res["disclosure_effect"]
    print(f"\n說明隨機指派 − 沒有說明（配對）：斜率差 {d['slope']['diff']:+.2f} [{d['slope']['ci'][0]:+.2f}, {d['slope']['ci'][1]:+.2f}] pp／加倍；"
          f"總變化差 {d['delta']['diff']:+.1f} [{d['delta']['ci'][0]:+.1f}, {d['delta']['ci'][1]:+.1f}] pp；判定：{d['verdict']}")


def replication_check(mats: dict[str, Any], people: dict[str, dict[str, Any]], set_id: str, levels: list[int]) -> dict[str, Any] | None:
    """plain 組在 3,000 與 6,000 元，和舊情境 retire_income_product（e0005）的同一批人格比較；只是描述，不做判定。"""
    out: dict[str, Any] = {}
    for lv in (3000, 6000):
        if lv not in levels:
            continue
        old = next((c for c in expand(OLD_SCENARIO) if c.factors["annuity_monthly"] == lv and c.factors["etf_yield"] == 5), None)
        cfg = RunConfig(indicator=old.id, persona_set=set_id, n=300, frame="roleplay", effort="medium", life_layer=LIFE_LAYER)
        if not (OUTPUTS / cfg.run_id / "responses.jsonl").exists():
            return None
        ind = load_indicator(old.id)
        shares = option_share(run_matrix(OUTPUTS / cfg.run_id, ind, people), ind, "choice", ["年金保險"])
        ids = mats["ids"]
        new = mats["plain"]["年金保險"][:, levels.index(lv)]
        old_v = np.array([shares[p] for p in ids])
        out[str(lv)] = {"old_pct": float(100 * old_v.mean()), "new_pct": float(100 * new.mean()), "paired_diff_pp": float(100 * (new - old_v).mean())}
    return out or None


def cmd_analyze(args: argparse.Namespace) -> int:
    stage = STAGES[args.stage]
    set_id = active_set_id()
    people = {p["persona_id"]: p for p in load_persona_set(set_id)}
    rules = Rules()
    mats = load_arm_matrices(stage, people, set_id)
    res = analyze_stage(stage, mats, people, rules)
    if args.stage == "haiku":
        res["replication_old_scenario"] = replication_check(mats, people, set_id, stage.levels)
    if model_key(stage.model) == "sonnet":  # 同一批人格、同樣的水準，Haiku 的結果放在一起讀
        h = STAGES["haiku"]
        hm = load_arm_matrices(h, people, set_id)
        keep = [i for i, pid in enumerate(hm["ids"]) if pid in set(mats["ids"])]
        cols = [h.levels.index(lv) for lv in stage.levels]
        same = {"ids": [hm["ids"][i] for i in keep], **{arm: {o: hm[arm][o][np.ix_(keep, cols)] for o in OPTIONS} for arm in ARMS}}
        res["haiku_same_subset"] = analyze_stage(Stage(h.model, h.effort, stage.levels, stage.n, h.cap_usd, "同一批人格"), same, people, rules)
        if same["ids"] == mats["ids"]:
            res["sonnet_minus_haiku"] = {arm: compare_arms(same[arm]["年金保險"], mats[arm]["年金保險"], stage.levels, rules, judge=False) for arm in ARMS}
        print_stage("haiku 同一批人格、同樣水準", res["haiku_same_subset"])
    print_stage(args.stage, res)
    store = json.loads(RESULT.read_text(encoding="utf-8")) if RESULT.exists() else {}
    store[args.stage] = res
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(store, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"\n寫入 {RESULT.relative_to(ROOT)}")
    return 0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_plan = sub.add_parser("plan", help="條件、花費估計、渲染的提示（不呼叫 API）")
    p_plan.add_argument("--show-prompt", action="store_true")
    p_plan.add_argument("--level", type=int, default=4200, choices=ALL_LEVELS)
    p_run = sub.add_parser("run", help="施測（要加 --execute 才會呼叫 API）")
    p_run.add_argument("--stage", required=True, choices=list(STAGES))
    p_run.add_argument("--execute", action="store_true")
    p_run.add_argument("--workers", type=int, default=7)
    p_an = sub.add_parser("analyze", help="讀已完成的 run，分類曲線形狀並比較有無說明（不呼叫 API）")
    p_an.add_argument("--stage", required=True, choices=[s for s in STAGES if not s.startswith("pilot")])  # pilot 的選擇比例不看、不分析
    args = parser.parse_args()
    return {"plan": cmd_plan, "run": cmd_run, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())

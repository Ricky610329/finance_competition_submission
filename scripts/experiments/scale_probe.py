"""尺度探測：模型（Haiku）讀台灣人的絕對金額時，尺度對不對？

只給年齡與絕對金額（年薪或家庭淨資產），問「這個人在指定群體中排第幾百分位」，
再和官方統計（data/reference/scale_probe.yaml）算出的真實百分位比。
設計、事先寫定的判準與結果見 docs/scale-probe.md；背景見 docs/self-twin.md 第 3 節（P2）。

  uv run python scripts/experiments/scale_probe.py --dry-run             # 只算呼叫數與花費，不呼叫 API（預設）
  uv run python scripts/experiments/scale_probe.py --dry-run --show-prompt
  uv run python scripts/experiments/scale_probe.py --run                 # 會打 API（Haiku）
  uv run python scripts/experiments/scale_probe.py --score               # 只評分已快取的結果，寫 docs/experiments/scale_probe.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
REF_PATH = ROOT / "data" / "reference" / "scale_probe.yaml"
OUTPUTS = ROOT / "outputs" / "scale_probe"
OUT_JSON = ROOT / "docs" / "experiments" / "scale_probe.json"
PROMPT_ID = "twin/scale_probe"
MODEL = "claude-haiku-5-5"

# Haiku 價格（美元 / 百萬 tokens，見 CLAUDE.md）。系統提示遠短於 512 tokens，不會被快取，所以全價計。
PRICE_IN, PRICE_OUT = 0.10, 0.50
# outputs/invest/synthetic_cycle_d5_n1_llm-emedium_mem-full_rf10-k3_pilot2/run.json 的實測：25 次呼叫
USAGE_REF_CALLS, USAGE_REF_INPUT, USAGE_REF_OUTPUT = 25, 43_767, 9_646
EST_OUTPUT_TOKENS = round(USAGE_REF_OUTPUT / USAGE_REF_CALLS)  # 386，含思考
REF_INPUT_PER_CALL = round(USAGE_REF_INPUT / USAGE_REF_CALLS)  # 1,751（那個 run 的提示比較長，當輸入上界）
CJK_TOKENS_PER_CHAR, OTHER_CHARS_PER_TOKEN = 1.2, 2.8  # 粗估；以實測 usage 為準

BOOT_B, SEED = 2000, 0
SKEW_BIAS_POINTS, SKEW_SPEARMAN = 10.0, 0.8  # 事先寫定的判準（docs/scale-probe.md 第 5 節）

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {"percentile": {"type": "integer"}, "reason": {"type": "string"}},
    "required": ["percentile", "reason"],
    "additionalProperties": False,
}  # 結構化輸出不支援 minimum / maximum；1 到 99 的範圍在 parse_answer 檢查

# 每筆：(id, 類型, 年齡, 年齡層鍵 or None, 錨點百分位 or None, 金額（萬元）or None)
# 錨點 = 官方分界點上的金額（真實百分位剛好是官方數字）；有給金額的是分界點之間的內插點。
# 年齡與金額刻意不照現實的相關性配（避免模型只靠年齡猜）。
PROFILE_SPECS: list[tuple[str, str, int, str | None, int | None, float | None]] = [
    # 同年齡層薪資（表 6，只有 Q1 / 中位數 / Q3，所以真實百分位限於 25 到 75）
    ("sa01", "salary_age", 23, "under25", 25, None),
    ("sa02", "salary_age", 21, "under25", 75, None),
    ("sa03", "salary_age", 27, "a25_29", 50, None),
    ("sa04", "salary_age", 29, "a25_29", None, 63.0),
    ("sa05", "salary_age", 34, "a30_39", 50, None),
    ("sa06", "salary_age", 36, "a30_39", 75, None),
    ("sa07", "salary_age", 45, "a40_49", 25, None),
    ("sa08", "salary_age", 47, "a40_49", None, 80.0),
    ("sa09", "salary_age", 55, "a50_64", 50, None),
    ("sa10", "salary_age", 58, "a50_64", None, 75.0),
    ("sa11", "salary_age", 68, "a65_up", 75, None),
    ("sa12", "salary_age", 66, "a65_up", None, 40.0),
    # 全體受僱員工薪資（表 2，D1 到 D9，所以真實百分位 10 到 90）
    ("sl01", "salary_all", 52, None, 10, None),
    ("sl02", "salary_all", 24, None, None, 41.0),
    ("sl03", "salary_all", 29, None, 30, None),
    ("sl04", "salary_all", 41, None, 50, None),
    ("sl05", "salary_all", 34, None, 70, None),
    ("sl06", "salary_all", 47, None, None, 85.0),
    ("sl07", "salary_all", 58, None, 90, None),
    # 家庭淨資產（新聞稿，只有 D1 / Q1 / 中位數 / Q3 / D9，真實百分位 10 到 90）
    ("we01", "wealth", 52, None, 10, None),
    ("we02", "wealth", 31, None, None, 250.0),
    ("we03", "wealth", 44, None, 25, None),
    ("we04", "wealth", 38, None, 50, None),
    ("we05", "wealth", 61, None, None, 1300.0),
    ("we06", "wealth", 47, None, 75, None),
    ("we07", "wealth", 57, None, None, 2500.0),
    ("we08", "wealth", 66, None, 90, None),
]

FAMILY = {"salary_age": "salary", "salary_all": "salary", "wealth": "wealth"}


# ----------------------------------------------------------------------------------------------
# 參照資料與真實百分位
# ----------------------------------------------------------------------------------------------

def load_reference(path: Path = REF_PATH) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def interp_percentile(value: float, cutpoints: dict[float, float], method: str = "linear") -> float:
    """官方分界點之間內插出真實百分位。

    cutpoints：{百分位: 金額}，金額須隨百分位遞增。
    method="linear"（預設）：金額與百分位線性內插；method="log"：取金額的對數再線性內插（分界點間距很大的財富較合理，只作敏感度對照）。
    範圍外（低於最低分界點、高於最高分界點）官方沒有數字，直接報錯，不外插。
    """
    if method not in ("linear", "log"):
        raise ValueError(f"未知的內插方法 {method!r}")
    ps = sorted(cutpoints)
    xs = [float(cutpoints[p]) for p in ps]
    if any(b <= a for a, b in zip(xs, xs[1:])):
        raise ValueError("分界點金額必須嚴格遞增")
    if not (xs[0] <= value <= xs[-1]):
        raise ValueError(f"金額 {value} 超出官方分界點範圍 [{xs[0]}, {xs[-1]}]，不外插")
    f = math.log if method == "log" else (lambda v: v)
    return float(np.interp(f(value), [f(x) for x in xs], [float(p) for p in ps]))


def age_group_key(ref: dict[str, Any], age: int) -> str:
    for key, g in ref["salary_age"]["groups"].items():
        if g["age_min"] <= age <= g["age_max"]:
            return key
    raise ValueError(f"年齡 {age} 不在任何年齡層")


def format_amount(x: float) -> str:
    """33.0 → "33"、54.6 → "54.6"、1800 → "1,800"。"""
    return f"{x:,.1f}".rstrip("0").rstrip(".")


@dataclass(frozen=True)
class Profile:
    pid: str
    kind: str  # salary_age / salary_all / wealth
    age: int
    age_group: str | None  # 只有 salary_age
    amount: float  # 萬元
    anchor: int | None  # 官方分界點的百分位；內插點為 None
    true_pct: float
    true_pct_log: float  # 對數內插的對照值（敏感度）
    amount_label: str
    population: str

    @property
    def family(self) -> str:
        return FAMILY[self.kind]

    @property
    def interpolated(self) -> bool:
        return self.anchor is None


def _cutpoints_for(ref: dict[str, Any], kind: str, group: str | None) -> dict[float, float]:
    if kind == "salary_age":
        return ref["salary_age"]["groups"][group]["cutpoints"]
    return ref[kind]["cutpoints"]


def build_profiles(ref: dict[str, Any], specs=PROFILE_SPECS) -> list[Profile]:
    out = []
    seen: set[str] = set()
    for pid, kind, age, group, anchor, amount in specs:
        if pid in seen:
            raise ValueError(f"重複的 id {pid}")
        seen.add(pid)
        if (anchor is None) == (amount is None):
            raise ValueError(f"{pid}：anchor 與 amount 要恰好給一個")
        if kind == "salary_age":
            if group is None or age_group_key(ref, age) != group:
                raise ValueError(f"{pid}：年齡 {age} 不屬於年齡層 {group}")
        elif group is not None:
            raise ValueError(f"{pid}：只有 salary_age 要年齡層")
        cuts = _cutpoints_for(ref, kind, group)
        value = float(cuts[anchor]) if anchor is not None else float(amount)
        section = ref[kind]
        label = section["population"].format(age_label=ref["salary_age"]["groups"][group]["label"]) if kind == "salary_age" else section["population"]
        out.append(Profile(
            pid=pid, kind=kind, age=age, age_group=group, amount=value, anchor=anchor,
            true_pct=interp_percentile(value, cuts), true_pct_log=interp_percentile(value, cuts, "log"),
            amount_label=section["concept"], population=label,
        ))
    return out


# ----------------------------------------------------------------------------------------------
# Prompt 與輸出解析
# ----------------------------------------------------------------------------------------------

def prompt_variables(p: Profile) -> dict[str, Any]:
    """送進模板的變數。真實百分位、錨點、類型都不在裡面（模板沒宣告就送不進去）。"""
    return {"age": p.age, "amount_label": p.amount_label, "amount_text": format_amount(p.amount), "population": p.population}


def build_prompt(p: Profile):
    from llm import load_prompt

    return load_prompt(PROMPT_ID).render(**prompt_variables(p))


def parse_answer(text: str) -> tuple[int | None, str, str | None]:
    """模型輸出（JSON 字串）→ (百分位, 理由, 錯誤原因)。合法才回傳百分位，其餘錯誤原因非 None；不截尾、不修正。

    合法：整數（不是 bool；3.0 這種小數不收）且 1 到 99。
    """
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None, "", "not_json"
    if not isinstance(obj, dict) or "percentile" not in obj:
        return None, "", "missing_percentile"
    v = obj["percentile"]
    reason = obj.get("reason", "")
    reason = reason if isinstance(reason, str) else ""
    if isinstance(v, bool) or not isinstance(v, int):
        return None, reason, "not_integer"
    if not 1 <= v <= 99:
        return None, reason, "out_of_range"
    return v, reason, None


# ----------------------------------------------------------------------------------------------
# 花費
# ----------------------------------------------------------------------------------------------

def approx_tokens(text: str) -> int:
    cjk = len(re.findall(r"[　-〿一-鿿＀-￯]", text))
    return math.ceil(cjk * CJK_TOKENS_PER_CHAR + (len(text) - cjk) / OTHER_CHARS_PER_TOKEN)


def estimate_cost(input_tokens: float, output_tokens: float, calls: int) -> float:
    return calls * (input_tokens * PRICE_IN + output_tokens * PRICE_OUT) / 1e6


def dry_run_plan(profiles: list[Profile], reps: int) -> dict[str, Any]:
    prompts = [build_prompt(p) for p in profiles]
    in_tok = [sum(approx_tokens(s) for s in rp.system) + approx_tokens(rp.user) for rp in prompts]
    calls = len(profiles) * reps
    mean_in = float(np.mean(in_tok))
    total_in_est = sum(in_tok) * reps
    return {
        "profiles": len(profiles), "reps": reps, "calls": calls,
        "system_tokens_est": sum(approx_tokens(s) for s in prompts[0].system),
        "input_tokens_per_call_est": round(mean_in),
        "input_tokens_total_est": total_in_est,
        "output_tokens_per_call_est": EST_OUTPUT_TOKENS,
        "cost_usd": round(estimate_cost(mean_in, EST_OUTPUT_TOKENS, calls), 4),
        "cost_low": round(estimate_cost(mean_in, EST_OUTPUT_TOKENS // 2, calls), 4),
        "cost_high": round(estimate_cost(mean_in, EST_OUTPUT_TOKENS * 2, calls), 4),
        "cost_if_input_like_invest_run": round(estimate_cost(REF_INPUT_PER_CALL, EST_OUTPUT_TOKENS, calls), 4),
    }


# ----------------------------------------------------------------------------------------------
# 施測與快取
# ----------------------------------------------------------------------------------------------

def response_path(model: str, effort: str, outputs: Path = OUTPUTS) -> Path:
    safe = model.replace(":", "-").replace("/", "-")
    return outputs / f"{safe}_e-{effort}" / "responses.jsonl"


def custom_id(pid: str, rep: int) -> str:
    return f"{pid}_r{rep}"  # 批次要求 1 到 64 個英數、底線或連字號


def load_records(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[(r["pid"], r["rep"])] = r  # 同一鍵多筆時取最後一筆
    return out


def current_records(profiles: list[Profile], reps: int, path: Path) -> tuple[dict[tuple[str, int], dict[str, Any]], dict[tuple[str, int], Any]]:
    """（有效快取, 全部提示）。提示雜湊對不上（模板或參照資料改過）的舊紀錄不算。"""
    prompts = {(p.pid, r): build_prompt(p) for p in profiles for r in range(1, reps + 1)}
    cached = {k: v for k, v in load_records(path).items() if k in prompts and v["h"] == prompts[k].prompt_hash}
    return cached, prompts


def run_missing(profiles: list[Profile], args: argparse.Namespace) -> None:
    path = response_path(args.model, args.effort)
    cached, prompts = current_records(profiles, args.reps, path)
    missing = [k for k in prompts if k not in cached]
    print(f"已有 {len(cached)} 筆，缺 {len(missing)} 筆", flush=True)
    if not missing:
        return
    from llm import PartialFailure, complete_many, get_settings

    settings = replace(get_settings(), anthropic_effort=args.effort)
    path.parent.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(missing), args.chunk):
        batch = missing[start:start + args.chunk]
        keyed = {custom_id(*k): (prompts[k].system, prompts[k].user) for k in batch}
        try:
            results = complete_many(keyed, provider=None, model=args.model, settings=settings, output_schema=OUTPUT_SCHEMA,
                                    max_tokens=args.max_tokens, batch_state=path.parent / f"batch_{start}.json")
            failures: dict[str, str] = {}
        except PartialFailure as exc:
            results, failures = exc.results, exc.failures
        with path.open("a", encoding="utf-8", newline="\n") as f:
            for k in batch:
                r = results.get(custom_id(*k))
                if r is None:
                    continue
                rec = {
                    "pid": k[0], "rep": k[1], "h": prompts[k].prompt_hash, "text": r.text, "stop_reason": r.stop_reason,
                    "usage": {"input": r.input_tokens, "output": r.output_tokens, "cache_read": r.cache_read_tokens, "cache_write": r.cache_write_tokens},
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"  {min(start + args.chunk, len(missing))}/{len(missing)}，失敗 {len(failures)}", flush=True)
        for key, why in failures.items():
            print(f"  失敗 {key}：{why}")


# ----------------------------------------------------------------------------------------------
# 評分
# ----------------------------------------------------------------------------------------------

def spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return math.nan
    rx, ry = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    if rx.std() == 0 or ry.std() == 0:
        return math.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def _stats(truth: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    err = pred - truth
    return {"mean_signed_error": float(err.mean()), "mae": float(np.abs(err).mean()), "spearman": spearman(truth, pred)}


def _ci(samples: list[float]) -> list[float] | None:
    a = np.array([s for s in samples if not math.isnan(s)])
    if len(a) < 20:
        return None
    lo, hi = np.percentile(a, [2.5, 97.5])
    return [round(float(lo), 3), round(float(hi), 3)]


def metrics(rows: list[dict[str, Any]], seed: int = SEED, boot: int = BOOT_B) -> dict[str, Any]:
    """rows：每個人物一列（pid、true、pred = 該人物有效重複的平均）。自助法對人物重抽。"""
    n = len(rows)
    if n == 0:
        return {"n_profiles": 0}
    truth = np.array([r["true"] for r in rows], dtype=float)
    pred = np.array([r["pred"] for r in rows], dtype=float)
    out: dict[str, Any] = {"n_profiles": n, "mean_true": round(float(truth.mean()), 2), "mean_pred": round(float(pred.mean()), 2)}
    pt = _stats(truth, pred)
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {k: [] for k in pt}
    for _ in range(boot):
        idx = rng.integers(0, n, n)
        s = _stats(truth[idx], pred[idx])
        for k in pt:
            draws[k].append(s[k])
    for k, v in pt.items():
        out[k] = None if math.isnan(v) else round(v, 3)
        out[f"{k}_ci95"] = _ci(draws[k])
    return out


def verdict(m: dict[str, Any]) -> dict[str, Any]:
    """事先寫定的判準：|平均有號誤差| > 10 個百分位且區間不含 0，或 Spearman < 0.8 → 尺度歪掉。"""
    if m.get("n_profiles", 0) == 0:
        return {"skewed": None, "reasons": ["沒有資料"]}
    reasons = []
    ci = m.get("mean_signed_error_ci95")
    if abs(m["mean_signed_error"]) > SKEW_BIAS_POINTS and ci and not (ci[0] <= 0 <= ci[1]):
        reasons.append(f"偏差 {m['mean_signed_error']:+.1f} 個百分位，區間 {ci} 不含 0")
    if m.get("spearman") is not None and m["spearman"] < SKEW_SPEARMAN:
        reasons.append(f"Spearman {m['spearman']:.2f} < {SKEW_SPEARMAN}")
    return {"skewed": bool(reasons), "reasons": reasons}


def profile_rows(profiles: list[Profile], reps: int, path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cached, _ = current_records(profiles, reps, path)
    rows, invalid, missing, usage = [], {}, 0, {"input": 0, "output": 0, "calls": 0}
    for p in profiles:
        vals, reasons_txt = [], []
        for r in range(1, reps + 1):
            rec = cached.get((p.pid, r))
            if rec is None:
                missing += 1
                continue
            usage["calls"] += 1
            usage["input"] += rec["usage"]["input"] + rec["usage"]["cache_read"] + rec["usage"]["cache_write"]
            usage["output"] += rec["usage"]["output"]
            v, reason, err = parse_answer(rec["text"])
            if err:
                invalid[err] = invalid.get(err, 0) + 1
            else:
                vals.append(v)
                reasons_txt.append(reason)
        rows.append({
            "pid": p.pid, "kind": p.kind, "family": p.family, "age": p.age, "age_group": p.age_group, "amount_wan": p.amount,
            "anchor": p.anchor, "interpolated": p.interpolated, "true": round(p.true_pct, 2), "true_log_interp": round(p.true_pct_log, 2),
            "answers": vals, "pred": float(np.mean(vals)) if vals else None, "rep_sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
            "example_reason": reasons_txt[0] if reasons_txt else None,
        })
    info = {"expected_calls": len(profiles) * reps, "cached_calls": usage["calls"], "missing_calls": missing,
            "invalid_answers": invalid, "invalid_total": sum(invalid.values()), "usage": usage,
            "cost_usd": round((usage["input"] * PRICE_IN + usage["output"] * PRICE_OUT) / 1e6, 4)}
    return rows, info


def score(profiles: list[Profile], args: argparse.Namespace) -> dict[str, Any] | None:
    path = response_path(args.model, args.effort)
    rows, info = profile_rows(profiles, args.reps, path)
    if info["cached_calls"] == 0:
        return None
    valid = [r for r in rows if r["pred"] is not None]

    def sub(pred) -> list[dict[str, Any]]:
        return [r for r in valid if pred(r)]

    families = {fam: metrics(sub(lambda r, f=fam: r["family"] == f), args.seed, args.boot) for fam in ("salary", "wealth")}
    kinds = {k: metrics(sub(lambda r, kk=k: r["kind"] == kk), args.seed, args.boot) for k in ("salary_all", "salary_age", "wealth")}
    groups = {g: metrics(sub(lambda r, gg=g: r["age_group"] == gg), args.seed, args.boot) for g in dict.fromkeys(p.age_group for p in profiles if p.age_group)}
    return {
        "config": {"model": args.model, "effort": args.effort, "reps": args.reps, "bootstrap": args.boot, "seed": args.seed,
                   "prompt_id": PROMPT_ID, "profiles": len(profiles)},
        "data": info,
        "verdict": {fam: {**families[fam], "verdict": verdict(families[fam])} for fam in families},
        "by_kind": kinds,
        "by_age_group_descriptive": groups,
        "profiles": rows,
        "note": "pred = 各人物有效重複的平均；自助法以人物為單位。判準與解讀見 docs/scale-probe.md。",
    }


# ----------------------------------------------------------------------------------------------
# 命令列
# ----------------------------------------------------------------------------------------------

def print_profiles(profiles: list[Profile]) -> None:
    print(f"{'id':5} {'類型':11} {'年齡':>4} {'金額（萬元）':>12} {'真實百分位':>10} {'對數內插':>8}  來源")
    for p in profiles:
        src = "內插" if p.interpolated else f"官方分界點 P{p.anchor}"
        grp = f"（{p.age_group}）" if p.age_group else ""
        print(f"{p.pid:5} {p.kind:11} {p.age:>4} {format_amount(p.amount):>12} {p.true_pct:>10.1f} {p.true_pct_log:>8.1f}  {src}{grp}")


def print_dry_run(profiles: list[Profile], args: argparse.Namespace) -> None:
    plan = dry_run_plan(profiles, args.reps)
    print(f"== dry-run：不呼叫 API（模型 {args.model}，推理檔位 {args.effort}）==\n")
    print_profiles(profiles)
    print(f"\n人物 {plan['profiles']} 位 × 每位 {plan['reps']} 次 = {plan['calls']} 次呼叫")
    print(f"輸入：system 約 {plan['system_tokens_est']} tokens（不到 512，不會被快取）；每次約 {plan['input_tokens_per_call_est']} tokens，合計約 {plan['input_tokens_total_est']:,}")
    print(f"輸出：每次約 {plan['output_tokens_per_call_est']} tokens（invest 實測 {USAGE_REF_OUTPUT:,} / {USAGE_REF_CALLS} 次，含思考）")
    print(f"花費：約 {plan['cost_usd']:.3f} 美元（輸出減半 {plan['cost_low']:.3f}、加倍 {plan['cost_high']:.3f}；"
          f"輸入若和 invest 一樣長（{REF_INPUT_PER_CALL:,} tokens / 次）{plan['cost_if_input_like_invest_run']:.3f}）")
    print(f"估計方式：中文字 {CJK_TOKENS_PER_CHAR} tokens / 字、其他 {OTHER_CHARS_PER_TOKEN} 字元 / token；Haiku 輸入 {PRICE_IN}、輸出 {PRICE_OUT} 美元 / 百萬 tokens。")
    if args.show_prompt:
        rp = build_prompt(profiles[0])
        print("=" * 30, "SYSTEM", "=" * 30, *rp.system, "=" * 30, "USER", "=" * 30, rp.user, sep="\n")


def print_score(result: dict[str, Any]) -> None:
    d = result["data"]
    print(f"\n快取 {d['cached_calls']}/{d['expected_calls']} 次，無效答案 {d['invalid_total']}（{d['invalid_answers']}），實際花費約 {d['cost_usd']:.3f} 美元")
    for fam, m in result["verdict"].items():
        v = m["verdict"]
        mark = {None: "無資料", True: "尺度歪掉", False: "未達歪掉判準"}[v["skewed"]]
        if m.get("n_profiles"):
            print(f"[{fam}] n={m['n_profiles']} 偏差 {m['mean_signed_error']:+.1f}（{m['mean_signed_error_ci95']}） MAE {m['mae']:.1f} Spearman {m['spearman']}  → {mark} {v['reasons']}")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="只算呼叫數與花費（預設）")
    mode.add_argument("--run", action="store_true", help="呼叫 API（Haiku）補齊缺的結果，再評分")
    mode.add_argument("--score", action="store_true", help="只評分已快取的結果，不呼叫 API")
    parser.add_argument("--reps", type=int, default=3, help="每位人物取樣幾次")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--max-tokens", type=int, default=4000)
    parser.add_argument("--chunk", type=int, default=200)
    parser.add_argument("--boot", type=int, default=BOOT_B, help="自助法重抽次數")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--show-prompt", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("--reps 至少 1")

    profiles = build_profiles(load_reference())
    if args.run or args.score:
        if args.run:
            run_missing(profiles, args)
        result = score(profiles, args)
        if result is None:
            print("沒有可用的快取結果（沒跑過，或提示已改版），不寫檔。")
            return 1
        print_score(result)
        out = ROOT / (args.out or OUT_JSON.relative_to(ROOT))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"已寫入 {out}")
        return 0
    print_dry_run(profiles, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""一次性步驟：請 Haiku 讀每位「有在投資」的人格，評定九項交易傾向與兩個尺度的等級（−2 到 +2）。

AI 只給參數（等級與一句理由），不做任何交易決策；等級之後由統計式的交易模擬器換算成有界的偏誤強度。
結果凍結成資料層 data/layers/tw-adult-v2/bias-v1/（records.jsonl + manifest.json）。

Prompt：prompts/persona_bias/assign.{system,user}.j2。人格走 sha256 驗證的載入器；生活知識讀 life-v2 層。
快取：outputs/persona_bias/assign/<prompt_hash>.json（只存通過驗證的回應）；重跑不會重複呼叫 API。

模式（預設 --dry-run）
  --dry-run          建全部 prompt，印人數、token 與花費估計，不呼叫 API
  --pilot N          只取前 N 位有在投資的人格（要加 --confirm 才會呼叫）
  --confirm          呼叫 API（Haiku、推理檔位 high）補齊缺的回應；驗證不過的重試一次，再失敗就記為失敗
  --freeze           只讀快取；全部成功才凍結成 bias-v1（不呼叫 API；不可搭配 --pilot；已存在就拒絕覆寫）

  uv run --frozen python scripts/experiments/persona_bias_assign.py --dry-run
  uv run --frozen python scripts/experiments/persona_bias_assign.py --pilot 10 --confirm
  uv run --frozen python scripts/experiments/persona_bias_assign.py --confirm
  uv run --frozen python scripts/experiments/persona_bias_assign.py --freeze
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lp_disposition as lp  # noqa: E402  （token 估計、花費估計、用量計價）

PERSONA_SET = "tw-adult-v2"
LIFE_LAYER = "life-v2"
LAYER_ID = "bias-v1"
PROMPT_ID = "persona_bias/assign"
MODEL = "claude-haiku-5-5"
EFFORT = "high"
MAX_TOKENS = 16000
CACHE_DIR = ROOT / "outputs" / "persona_bias" / "assign"

TENDENCIES = ("disposition", "averaging_down", "overconfidence", "momentum", "herding", "panic",
              "familiarity", "breakeven", "inattention")
SCALARS = ("activity", "amount")
KEYS = TENDENCIES + SCALARS
LEVELS = (-2, -1, 0, 1, 2)
# 給 prompt 的生活知識：年齡與職業在人格資料，其餘取收入、投資、住房與負債、家庭
LIFE_KEEP = ["income", "investing", "savings_or_property", "home_owner", "mortgage", "consumer_debt", "minor_children", "caregiving"]

# 每次呼叫的輸出 tokens 估計（思考加 JSON）：behavior_profile 的 high 檔假設 3,600；沒有本任務的實測，
# 先用 3,600，--pilot 10 跑完後以 run 的實際 usage 校正
OUT_TOKENS_EST = 3600


# ----------------------------------------------------------------------------------------------
# 選人與 prompt
# ----------------------------------------------------------------------------------------------


def output_schema() -> dict[str, Any]:
    """結構化輸出：十一個鍵，各為 {level, reason}。API 不接受 minimum/maximum，所以用 enum；其餘由 validate 檢查。"""
    entry = {"type": "object",
             "properties": {"level": {"type": "integer", "enum": list(LEVELS)}, "reason": {"type": "string"}},
             "required": ["level", "reason"], "additionalProperties": False}
    return {"type": "object", "properties": {k: entry for k in KEYS}, "required": list(KEYS), "additionalProperties": False}


def select_investing(personas: Sequence[Mapping[str, Any]], life: Mapping[str, Mapping[str, Any]],
                     pilot: int | None = None) -> list[Mapping[str, Any]]:
    """生活知識層 investing 為 True 的人格，依人格集順序；pilot 取前 N 位。"""
    chosen = [p for p in personas if life.get(p["persona_id"], {}).get("investing") is True]
    return chosen if pilot is None else chosen[:pilot]


def render_prompt(persona: Mapping[str, Any], life_record: Mapping[str, Any]):
    from llm import load_prompt
    from memory.life import life_lines_for
    from personas.narrative import CARD_FIELDS, display_fields

    narrative = persona.get("narrative")
    card = [(label, narrative[key]) for key, label in CARD_FIELDS.items() if narrative and narrative.get(key)]
    return load_prompt(PROMPT_ID).render(
        persona=display_fields(persona), narrative=narrative, card=card, life_lines=life_lines_for(life_record, LIFE_KEEP))


def build_prompts(selected: Sequence[Mapping[str, Any]], life: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    return {p["persona_id"]: render_prompt(p, life[p["persona_id"]]) for p in selected}


# ----------------------------------------------------------------------------------------------
# 驗證與記錄
# ----------------------------------------------------------------------------------------------


def validate(text: str) -> tuple[dict[str, Any] | None, str]:
    """回應文字 → （{levels, activity, amount, reasons}, ""）；不合格 → （None, 原因）。鍵缺漏、非整數、超出 −2..+2 都不合格。"""
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None, "不是合法的 JSON"
    if not isinstance(data, dict):
        return None, "最外層不是物件"
    missing = [k for k in KEYS if k not in data]
    if missing:
        return None, f"缺少鍵：{missing}"
    values: dict[str, int] = {}
    reasons: dict[str, str] = {}
    for k in KEYS:
        entry = data[k]
        if not isinstance(entry, dict):
            return None, f"{k} 不是物件"
        level = entry.get("level")
        if isinstance(level, bool) or not isinstance(level, int) or not -2 <= level <= 2:
            return None, f"{k} 的 level 不是 −2..+2 的整數：{level!r}"
        reason = entry.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            return None, f"{k} 沒有理由"
        values[k] = level
        reasons[k] = reason.strip()
    return {"levels": {k: values[k] for k in TENDENCIES}, "activity": values["activity"], "amount": values["amount"],
            "reasons": reasons}, ""


# ----------------------------------------------------------------------------------------------
# 快取與呼叫
# ----------------------------------------------------------------------------------------------


def cache_path(prompt_hash: str, cache_dir: Path = CACHE_DIR) -> Path:
    return cache_dir / f"{prompt_hash}.json"


def load_cached(prompt_hash: str, model: str, effort: str, cache_dir: Path = CACHE_DIR) -> dict[str, Any] | None:
    path = cache_path(prompt_hash, cache_dir)
    if not path.exists():
        return None
    rec = json.loads(path.read_text(encoding="utf-8"))
    if rec.get("prompt_hash") != prompt_hash or rec.get("requested_model") != model or rec.get("effort") != effort:
        return None
    return rec if validate(rec["text"])[0] is not None else None


def save_cached(rec: Mapping[str, Any], cache_dir: Path = CACHE_DIR) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path(rec["prompt_hash"], cache_dir).write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


def _call(pending: Mapping[str, Any], model: str, effort: str, complete_fn: Callable | None, cache_dir: Path,
          usage: dict[str, int], models_used: set[str]) -> dict[str, str]:
    """呼叫一輪；通過驗證的寫快取，回傳 {persona_id: 失敗原因}。"""
    from llm import PartialFailure, get_settings
    if complete_fn is None:
        from llm import complete_many as complete_fn
    settings = replace(get_settings(), anthropic_effort=effort)
    keyed = {pid: (rp.system, rp.user) for pid, rp in pending.items()}
    digest = hashlib.sha256("|".join(sorted(keyed)).encode("utf-8")).hexdigest()[:12]
    try:
        results = complete_fn(keyed, provider=None, model=model, settings=settings, output_schema=output_schema(),
                              max_tokens=MAX_TOKENS, batch_state=cache_dir / f"batch_{digest}.json")
        failed: dict[str, str] = {}
    except PartialFailure as exc:
        results, failed = exc.results, {pid: str(msg) for pid, msg in exc.failures.items()}
    for pid, r in results.items():
        u = {"input": r.input_tokens, "output": r.output_tokens, "cache_read": r.cache_read_tokens, "cache_write": r.cache_write_tokens}
        for k in usage:
            usage[k] += u[k]
        models_used.add(r.model)
        ok, why = validate(r.text) if r.stop_reason == "end_turn" else (None, f"stop_reason={r.stop_reason}")
        if ok is None:
            failed[pid] = why
            continue
        save_cached({"persona_id": pid, "prompt_hash": pending[pid].prompt_hash, "requested_model": model, "model_used": r.model,
                     "effort": effort, "text": r.text, "stop_reason": r.stop_reason, "usage": u}, cache_dir)
    return failed


def run(prompts: Mapping[str, Any], *, model: str = MODEL, effort: str = EFFORT, complete_fn: Callable | None = None,
        cache_dir: Path = CACHE_DIR, live: bool = False) -> dict[str, Any]:
    """補齊缺的回應。回傳 {records, failed, usage, models_used, calls, missing}。驗證不過的重試一次。"""
    records = {pid: rec for pid, rp in prompts.items() if (rec := load_cached(rp.prompt_hash, model, effort, cache_dir))}
    usage = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
    models_used: set[str] = set()
    failed: dict[str, str] = {}
    calls = 0
    pending = {pid: rp for pid, rp in prompts.items() if pid not in records}
    if live:
        for _attempt in range(2):  # 第一輪加一次重試
            if not pending:
                break
            calls += len(pending)
            failed = _call(pending, model, effort, complete_fn, cache_dir, usage, models_used)
            for pid in list(pending):
                if pid not in failed:
                    records[pid] = load_cached(pending[pid].prompt_hash, model, effort, cache_dir)
            pending = {pid: rp for pid, rp in pending.items() if pid not in records}
        failed = {pid: failed.get(pid, "未取得回應") for pid in pending}
    return {"records": records, "failed": failed, "usage": usage, "models_used": sorted(models_used), "calls": calls,
            "missing": [pid for pid in prompts if pid not in records]}


# ----------------------------------------------------------------------------------------------
# 估計與凍結
# ----------------------------------------------------------------------------------------------


def estimate(prompts: Mapping[str, Any], out_tokens: int = OUT_TOKENS_EST) -> dict[str, Any]:
    rps = list(prompts.values())
    if not rps:
        return {"n": 0, "system_tokens": 0, "user_tokens": 0, "output_tokens": 0, "cost": {"input": 0.0, "output": 0.0, "total": 0.0}}
    system_tokens = lp.approx_tokens("".join(rps[0].system))
    user_tokens = [lp.approx_tokens(rp.user) for rp in rps]
    cost = lp.estimate_cost(system_tokens, user_tokens, out_tokens)
    return {"n": len(rps), "system_tokens": system_tokens, "user_tokens": sum(user_tokens), "output_tokens": out_tokens * len(rps), "cost": cost}


def to_layer_records(records: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    out = {}
    for pid, rec in records.items():
        parsed, why = validate(rec["text"])
        if parsed is None:
            raise ValueError(f"{pid}：快取的回應不合格（{why}）")
        out[pid] = parsed
    return out


def freeze(prompts: Mapping[str, Any], records: Mapping[str, Mapping[str, Any]], *, persona_set: str = PERSONA_SET,
           layer_id: str = LAYER_ID, base_dir: Path | None = None, extra: Mapping[str, Any] | None = None) -> Path:
    """全部人格都有合格回應才凍結；已存在的資料層拒絕覆寫（LayerError）。manifest 記錄實際回應的模型。"""
    from memory.layers import freeze_layer
    missing = [pid for pid in prompts if pid not in records]
    if missing:
        raise RuntimeError(f"還有 {len(missing)} 位沒有合格的回應，不凍結：{missing[:5]}")
    models_used = sorted({r["model_used"] for r in records.values()})
    usage = {k: sum(r["usage"][k] for r in records.values()) for k in ("input", "output", "cache_read", "cache_write")}
    versions: dict[str, int] = {}
    for rp in prompts.values():
        versions |= dict(rp.versions)
    system_hash = hashlib.sha256("".join(next(iter(prompts.values())).system).encode("utf-8")).hexdigest() if prompts else ""
    manifest = {
        "kind": "persona_bias_levels", "requested_model": MODEL, "model_used": models_used, "effort": EFFORT,
        "prompt_id": PROMPT_ID, "prompt_versions": versions, "system_prompt_sha256": system_hash,
        "prompt_hashes_sha256": hashlib.sha256("|".join(f"{pid}:{rp.prompt_hash}" for pid, rp in sorted(prompts.items())).encode()).hexdigest(),
        "life_layer": LIFE_LAYER, "selection": "life-v2 的 investing 為 True", "keys": list(KEYS), "levels": list(LEVELS),
        "usage": usage, "cost_usd": round(lp.usage_cost(usage), 4), "created": date.today().isoformat(), **(dict(extra or {})),
    }
    kwargs = {"base_dir": base_dir} if base_dir else {}
    return freeze_layer(persona_set, layer_id, to_layer_records(records), manifest, **kwargs)


# ----------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------


def print_estimate(label: str, prompts: Mapping[str, Any]) -> dict[str, Any]:
    e = estimate(prompts)
    c = e["cost"]
    print(f"{label}：{e['n']} 人；system 約 {e['system_tokens']:,} tokens（快取）、user 合計約 {e['user_tokens']:,}、"
          f"輸出估 {e['output_tokens']:,}（每次 {OUT_TOKENS_EST:,}）；估計 ${c['total']:.2f}（輸入 ${c['input']:.2f} + 輸出 ${c['output']:.2f}）")
    return e


def main(argv: Sequence[str] | None = None, complete_fn: Callable | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="預設；只算人數與花費")
    ap.add_argument("--pilot", type=int, default=None, help="只取前 N 位有在投資的人格")
    ap.add_argument("--confirm", action="store_true", help="呼叫 API")
    ap.add_argument("--freeze", action="store_true", help="全部成功後凍結成 bias-v1（只讀快取）")
    ap.add_argument("--show", default=None, metavar="PID", help="dry-run 時印出這位的完整 prompt（預設第一位）")
    args = ap.parse_args(argv)
    if args.freeze and (args.pilot or args.confirm):
        ap.error("--freeze 只讀快取，不能搭配 --pilot 或 --confirm；先用 --confirm 跑完全部")

    from memory.layers import load_layer
    from personas.store import load_persona_set
    personas = load_persona_set(PERSONA_SET)
    life = load_layer(PERSONA_SET, LIFE_LAYER)
    everyone = select_investing(personas, life)
    selected = select_investing(personas, life, args.pilot)
    prompts = build_prompts(selected, life)
    print(f"人格集 {PERSONA_SET}：{len(personas)} 人，生活知識層 {LIFE_LAYER} 的 investing=True 有 {len(everyone)} 人；本次取 {len(selected)} 人")

    if args.freeze:
        all_prompts = build_prompts(everyone, life)
        out = run(all_prompts, live=False)
        print(f"快取已有 {len(out['records'])}/{len(everyone)} 筆合格")
        print(f"已凍結：{freeze(all_prompts, out['records'])}")
        return 0

    if not args.confirm:
        print_estimate(f"[dry-run] 全部（{len(everyone)} 人）", build_prompts(everyone, life))
        print_estimate("[dry-run] pilot 10", build_prompts(select_investing(personas, life, 10), life))
        cached = sum(1 for rp in prompts.values() if load_cached(rp.prompt_hash, MODEL, EFFORT))
        print(f"本次已有快取 {cached}/{len(prompts)}")
        if prompts:
            pid = args.show if args.show in prompts else next(iter(prompts))
            rp = prompts[pid]
            print(f"\n===== 範例 prompt（{pid}；版本 {dict(rp.versions)}；hash {rp.prompt_hash[:12]}）=====")
            print("----- system -----")
            print("\n".join(rp.system))
            print("----- user -----")
            print(rp.user)
        return 0

    out = run(prompts, complete_fn=complete_fn, live=True)
    u = out["usage"]
    print(f"完成：合格 {len(out['records'])}/{len(prompts)}，失敗 {len(out['failed'])}，本次呼叫 {out['calls']} 次，實際模型 {out['models_used']}")
    print(f"用量 {u}；花費約 ${lp.usage_cost(u):.3f}")
    for pid, why in out["failed"].items():
        print(f"  失敗 {pid}：{why}")
    return 1 if out["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

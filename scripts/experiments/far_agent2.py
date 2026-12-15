"""FAR-Trans 階段 8：代理人「修改完整模型」（AE 臂）與跨模型一致性（Sonnet）。
設計與事先登錄的規則：docs/far-trans-agent2.md。階段 7 的程式（far_agent.py 與其他 far_*.py）只 import、不修改；階段 7 的 PINNED、模板、快取、結果都不動。

    uv run python scripts/experiments/far_agent2.py --stage plan                                  # 離線：prompt 長度與花費估計（0 美元）
    uv run python scripts/experiments/far_agent2.py --stage subset                                # 離線：寫定 Sonnet 的 200 列子樣本（只用列編號）
    uv run python scripts/experiments/far_agent2.py --model haiku --stage pilot|val               # 付費（驗證期；Haiku 上限 3 美元）
    uv run python scripts/experiments/far_agent2.py --model haiku --stage test --confirm-final    # 付費、2022 一次
    uv run python scripts/experiments/far_agent2.py --model sonnet --stage pilot                  # 付費、Batch、驗證期 10 次呼叫
    uv run python scripts/experiments/far_agent2.py --model sonnet --stage test --confirm-final   # 付費、Batch、2022 一次（Sonnet 上限 7 美元）

AE 臂 = 代理人看到和 AM 臂同樣的客戶資料，加上完整模型分布（每階段最大的項目＋其餘質量），輸出稀疏的倍數修改；
最終分布 = M_full（階段 6 校準、未截斷）乘上修改後重新正規化，再走和所有臂一樣的地板與計分器。「沒有修改」精確等於 M_full。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import far_agent as fa  # noqa: E402  （階段 7：格式、計分、剖析、bootstrap；只 import）

ROOT = fa.ROOT
OUT_DIR2 = ROOT / "outputs" / "far_agent2"
OUT_JSON_H = ROOT / "docs" / "experiments" / "far_agent2_haiku.json"
OUT_JSON_S = ROOT / "docs" / "experiments" / "far_agent2_sonnet.json"
Q3_ITEMS = tuple(f"bin{i}" for i in range(1, 6))  # AE 的 Q3 項目名稱（和 prompt 一致）
_NO_LEDGER = OUT_DIR2 / "_unused_ledger.jsonl"  # 唯讀重建時的假帳本路徑；沒有待呼叫的項目就不會寫入
PROMPT_ID_EDIT = "far_agent/edit"
MODELS = {"haiku": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-5"}
EFFORT = "high"
MAX_TOKENS = 16000
STAGES5 = fa.STAGES5
QKEY = {"S2": "Q1", "S3": "Q2", "S4": "Q3", "S5": "Q4", "S6": "Q5"}  # 輸出 JSON 的鍵（和 prompt 的問題編號一致）
OTHER_BUY = tuple(fa.OTHER_BUY)
OTHER_SELL = fa.OTHER_SELL
S6_NAMES = tuple(fa.S6_NAMES)

# ---- 登錄的規格（改任何一個，spec_digest 就變，PINNED 不符就拒絕）----
FACTORS = {"x0.25": 0.25, "x0.5": 0.5, "x0.75": 0.75, "x1.5": 1.5, "x2": 2.0, "x4": 4.0}
MAX_EDITS = {"S2": 2, "S3": 5, "S4": 2, "S5": 3, "S6": 3}  # 每階段最多幾個修改（依列出次序取前面的有效修改）
DISPLAY_TOP = {"S3": 15, "S5": 10}  # 模型區塊逐項顯示的個數；其餘合併成「其他」
SHRINK_GRID = (1.0, 0.75, 0.5, 0.25, 0.0)  # 次要分析：修改的收縮 factor**λ；平手取格點裡先出現的（較大的 λ）
SUBSET_SEED, SUBSET_LADDER = 20261120, (400, 300, 200, 150)  # Sonnet 子樣本：種子與依 pilot 花費決定 N 的階梯（修訂 B1：原本 200／150／125／100；pilot 比估計便宜約一半）
EQUIV_MARGIN = 0.05  # 跨模型一致性的等效界線（相對 ±5%）
MARGIN = 0.02  # 階段 7 的實務門檻
INVALID_NOTE = 0.05  # 整列無效率超過這個值，解讀要加註
CAPS = {"h_step1": 0.7, "h_step2": 2.3, "s_step1": 0.5, "s_step2": 8.0}  # 每步驟上限（美元）
PART_CAP = {"haiku": 3.0, "sonnet": 8.5}  # 每個模型跨步驟的總上限（美元）
STEP_MODEL = {"h_step1": "haiku", "h_step2": "haiku", "s_step1": "sonnet", "s_step2": "sonnet"}
SAFETY = 1.2  # 用 pilot 的平均花費決定 N 時的安全倍數
BATCH_CHUNK_ROWS = 25  # Sonnet 測試：先送前 25 列（50 次呼叫），看實際花費，再送其餘

PRICES = {  # 每百萬 tokens 美元；cr = 快取讀取占輸入價的比例（Sonnet 5.5 的快取讀取 0.10 美元）
    "haiku": {"inp": 0.10, "out": 0.50, "cr": 0.10},
    "sonnet": {"inp": 2.00, "out": 10.00, "cr": 0.05},
}

# 釘死的常數（第一步結束時填入；--stage test 與現況不符就拒絕）
PINNED2: dict[str, Any] = {
    "edit_template_digest": "66ca13bffb45295eb87bacba7ca2a601f8304f087c828b71e97ff69732eced0f",
    "spec_digest": "9c7ad8671c8b4ac46b49bb629f00a33a8e80deb310534c533146cfade35eba1a",
    "subset_sha256": "0f90a40aca269ee90243789754a9573877592a2824a23b8dc18888a4627baa57",
    "shrink_lambda": 0.75,  # 2026-11-20 Haiku 驗證期 300 列擬合（outputs/far_agent2/report_h_val.json 的 shrink_fit）；test 階段要求已填
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------
# 規格摘要與模板雜湊
# ---------------------------------------------------------------------------------------------


def edit_template_digest() -> str:
    h = hashlib.sha256()
    for n in ("edit.system.j2", "edit.user.j2"):
        h.update((ROOT / "prompts" / "far_agent" / n).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def spec_digest() -> str:
    spec = {"factors": FACTORS, "max_edits": MAX_EDITS, "display_top": DISPLAY_TOP, "shrink_grid": SHRINK_GRID, "subset": [SUBSET_SEED, SUBSET_LADDER], "equiv": EQUIV_MARGIN,
            "margin": MARGIN, "qkey": QKEY, "caps": CAPS, "part_cap": PART_CAP, "effort": EFFORT, "max_tokens": MAX_TOKENS, "models": MODELS, "safety": SAFETY, "chunk": BATCH_CHUNK_ROWS, "cand_header_ae": CAND_HEADER_AE}
    return fa.sha256_json(spec)


# ---------------------------------------------------------------------------------------------
# 完整模型分布的顯示（AE 的 prompt）
# ---------------------------------------------------------------------------------------------


def shown_s3(row: dict[str, Any]) -> set[int]:
    nc = len(row["cands"])
    return {int(i) for i in fa.top_order(np.asarray(row["tiers"]["M"]["S3"][:nc], np.float64), DISPLAY_TOP["S3"])}


def shown_s5(row: dict[str, Any]) -> list[int]:
    nh = len(row["hold"])
    if not nh:
        return []
    return [int(i) for i in fa.top_order(np.asarray(row["tiers"]["M"]["S5"][:nh], np.float64), DISPLAY_TOP["S5"])]


def block_model_full(row: dict[str, Any], desc: dict[str, str]) -> str:
    """AE 臂看到的完整模型估計：每階段最大的項目逐項列出，其餘候選（持股）給總質量與其中最大的一個。只依 M 層的向量，不讀 truth。"""
    t = row["tiers"]["M"]
    nc, nh = len(row["cands"]), len(row["hold"])
    p = fa.fmt_p
    lines = ["A statistical model, fitted on the past trading of other customers of the bank, gives these complete estimates for week +1 for this customer. They are estimates, not facts.",
             "Q1: " + ", ".join(f"{n} {p(x)}" for n, x in zip(fa.S2_NAMES, t["S2"]))]
    p3 = np.asarray(t["S3"], np.float64)
    pc, oth = p3[:nc], p3[nc:]
    sh3 = sorted(shown_s3(row), key=lambda i: (-pc[i], i))
    rest_idx = [i for i in range(nc) if i not in set(sh3)]
    txt = "Q2 (main purchase, if the customer buys): " + "; ".join(f"{row['cands'][i]} [{desc.get(row['cands'][i], '?')}] {p(pc[i])}" for i in sh3)
    if rest_idx:
        txt += f"; {len(rest_idx)} further candidate assets (\"other_candidates\") share {p(pc[rest_idx].sum())} together, none of them above {pc[rest_idx].max():.4f}"
    txt += "; " + "; ".join(f"{n} {p(x)}" for n, x in zip(OTHER_BUY, oth))
    lines.append(txt)
    lines.append("Q3 (amount, if the customer buys): " + ", ".join(f"bin{i + 1} {p(x)}" for i, x in enumerate(t["S4"])))
    if nh:
        p5 = np.asarray(t["S5"], np.float64)
        ph, sell = p5[:nh], float(p5[nh])
        sh5 = shown_s5(row)
        rest5 = [i for i in range(nh) if i not in set(sh5)]
        txt = "Q4 (main sale, if the customer sells): " + "; ".join(f"{row['hold'][i]} {p(ph[i])}" for i in sh5)
        if rest5:
            txt += f"; {len(rest5)} further positions (\"other_holdings\") share {p(ph[rest5].sum())} together"
        txt += f"; {OTHER_SELL} {p(sell)}"
        lines.append(txt)
        s6 = np.asarray(t["S6"], np.float64).reshape(nh, 3)
        txt = "Q5 (share sold, if that position is the main sale): " + "; ".join(f"{row['hold'][i]}: " + ", ".join(f"{n} {p(x)}" for n, x in zip(S6_NAMES, s6[i])) for i in sh5)
        if rest5:
            txt += "; other_holdings (average over the positions not shown): " + ", ".join(f"{n} {p(x)}" for n, x in zip(S6_NAMES, s6[rest5].mean(0)))
        lines.append(txt)
    else:
        lines.append("Q4 and Q5: the customer holds no positions, so OTHER_SELL is 1 and Q4 and Q5 cannot be edited.")
    return "\n".join(lines)


CAND_HEADER_AE = ("{n_cand} candidate assets in total; the {shown} listed below are the ones most relevant to this customer. In Q2 you may edit these and the assets that the model's list shows. "
                  "\"Popularity\" = number of bank customers who bought the asset in the last 4 weeks.")


def block_candidates_ae(c: dict[str, Any]) -> str:
    """AE 的候選清單區塊：逐檔的行和階段 7 的 block_candidates 逐位元相同，只換標頭那一句（階段 7 的標頭說「只能點名這些」，和 AE 允許修改模型前 15 名矛盾）。"""
    body = fa.block_candidates(c).split("\n", 1)[1]
    return CAND_HEADER_AE.format(n_cand=c["n_cand"], shown=len(c["cands"])) + "\n" + body


def render_edit_prompt(row: dict[str, Any], meta: dict[str, Any]):
    from llm import load_prompt

    c = row["ctx"]
    return load_prompt(PROMPT_ID_EDIT).render(activity=fa.block_activity(c), orders=fa.block_orders(c), holdings=fa.block_holdings(c), own_history=fa.block_own_history(c, meta["bins_eur"]),
                                              market=fa.block_market(c), candidates=block_candidates_ae(c), bins=fa.block_bins(meta["bins_eur"]), model_block=block_model_full(row, meta["asset_desc"]))


def render_prompt2(row: dict[str, Any], arm: str, meta: dict[str, Any]):
    """A = 階段 7 的 A 臂（forecast v1，原封不動）；AE = 本階段的修改臂。"""
    if arm == "A":
        return fa.render_prompt(row, "A", meta)
    if arm == "AE":
        return render_edit_prompt(row, meta)
    raise ValueError(arm)


# ---------------------------------------------------------------------------------------------
# 輸出格式、剖析與套用修改
# ---------------------------------------------------------------------------------------------


def edit_schema() -> dict[str, Any]:
    """只用型別與 enum（API 的結構化輸出不接受 maxItems、minimum 等）；筆數上限由剖析器強制。"""
    fac = {"type": "string", "enum": list(FACTORS)}
    entry = {"type": "object", "properties": {"item": {"type": "string"}, "factor": fac}, "required": ["item", "factor"], "additionalProperties": False}
    entry6 = {"type": "object", "properties": {"item": {"type": "string"}, "share": {"type": "string", "enum": list(S6_NAMES)}, "factor": fac}, "required": ["item", "share", "factor"], "additionalProperties": False}
    props = {QKEY[s]: {"type": "array", "items": entry6 if s == "S6" else entry} for s in STAGES5}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def schema_for(arm: str) -> dict[str, Any]:
    return fa.output_schema() if arm == "A" else edit_schema()


def allowed_items(row: dict[str, Any]) -> dict[str, set[str]]:
    """每個階段可以修改的項目（只含 prompt 看得到的）。"""
    ctx_c = {a["code"] for a in row["ctx"]["cands"]}
    sh3 = {row["cands"][i] for i in shown_s3(row)}
    ctx_h = {h["code"] for h in row["ctx"]["holdings"]}
    sh5 = {row["hold"][i] for i in shown_s5(row)}
    hold = set(row["hold"])
    s5 = ((sh5 | ctx_h) & hold) | {"other_holdings", OTHER_SELL}
    return {"S2": set(fa.S2_NAMES), "S3": ((sh3 | ctx_c) & set(row["cands"])) | {"other_candidates", *OTHER_BUY}, "S4": set(Q3_ITEMS),
            "S5": s5 if hold else set(), "S6": (((sh5 | ctx_h) & hold) | {"other_holdings"}) if hold else set()}



def empty_edits() -> dict[str, list]:
    return {s: [] for s in STAGES5}


def parse_edit_response(text: str, row: dict[str, Any]) -> tuple[dict[str, list] | None, dict[str, Any]]:
    """回應文字 → ({階段: [(item, share, 倍數標籤)]}, 紀錄)。None = 整列無效（不是 JSON 物件，或五個階段都不是陣列）。
    登錄的規則：不在清單的項目、倍數不在 enum、S6 的 share 不合法 → 該項忽略並記錄；同一個 item（S6：item＋share）重複 → 第一個算、其餘忽略；
    有效的修改依列出次序取前 MAX_EDITS[階段] 個，其餘忽略並記錄；階段不是陣列 → 該階段無修改；沒有持股時 Q4、Q5 的修改忽略。"""
    info: dict[str, Any] = {"json_ok": False, "fence": False, "stages_invalid": [], "unknown_items": 0, "duplicate_items": 0, "bad_factor": 0, "bad_share": 0, "malformed": 0, "excess_edits": 0, "ignored_no_holdings": 0}
    body, info["fence"] = fa.strip_fence(text or "")
    try:
        obj = json.loads(body)
        if not isinstance(obj, dict):
            raise ValueError("不是物件")
    except ValueError:
        return None, info
    info["json_ok"] = True
    allowed = allowed_items(row)
    nh = len(row["hold"])
    edits = empty_edits()
    for s in STAGES5:
        d = obj.get(QKEY[s])
        if not isinstance(d, list):
            info["stages_invalid"].append(s)
            continue
        if s in ("S5", "S6") and nh == 0:
            info["ignored_no_holdings"] += len(d)
            continue
        seen: set[Any] = set()
        kept: list[tuple[str, str | None, str]] = []
        for e in d:
            if not isinstance(e, dict) or not isinstance(e.get("item"), str) or not isinstance(e.get("factor"), str):
                info["malformed"] += 1
                continue
            item, fac = e["item"], e["factor"]
            if fac not in FACTORS:
                info["bad_factor"] += 1
                continue
            share = None
            if s == "S6":
                share = e.get("share")
                if share not in S6_NAMES:
                    info["bad_share"] += 1
                    continue
            if item not in allowed[s]:
                info["unknown_items"] += 1
                continue
            key = (item, share)
            if key in seen:
                info["duplicate_items"] += 1
                continue
            seen.add(key)
            kept.append((item, share, fac))
        if len(kept) > MAX_EDITS[s]:
            info["excess_edits"] += len(kept) - MAX_EDITS[s]
            kept = kept[:MAX_EDITS[s]]
        edits[s] = kept
    if len(info["stages_invalid"]) == len(STAGES5):
        return None, info
    return edits, info


def _renorm(v: np.ndarray) -> np.ndarray:
    return v / v.sum()


def apply_edits(row: dict[str, Any], edits: dict[str, list], lam: float = 1.0, tier: str = "M") -> dict[str, Any]:
    """完整向量（未截斷）× 倍數 ** lam，再正規化。沒有修改的階段原封不動（同一個物件）：「無修改」精確等於 M_full。
    「其他」群組：乘在沒有逐項顯示、也沒有被單獨點名的項目上，保留模型在這些項目之間的相對形狀。"""
    base = fa.full_vecs(row, tier)
    out: dict[str, Any] = dict(base)
    if lam == 0.0:  # 完全收縮 = 沒有修改，位元相同（不經過重新正規化）
        return out
    nc, nh = len(row["cands"]), len(row["hold"])

    def f(label: str) -> float:
        return FACTORS[label] ** lam

    es = edits.get("S2") or []
    if es:
        v = np.array(base["S2"], np.float64)
        for item, _, lab in es:
            v[fa.S2_NAMES.index(item)] *= f(lab)
        out["S2"] = _renorm(v)
    es = edits.get("S4") or []
    if es:
        v = np.array(base["S4"], np.float64)
        for item, _, lab in es:
            v[int(item[3:]) - 1] *= f(lab)
        out["S4"] = _renorm(v)
    es = edits.get("S3") or []
    if es:
        v = np.array(base["S3"], np.float64)
        pos = {c: i for i, c in enumerate(row["cands"])}
        named = {item for item, _, _ in es if item in pos}
        shown = shown_s3(row)
        for item, _, lab in es:
            if item in pos:
                v[pos[item]] *= f(lab)
            elif item in OTHER_BUY:
                v[nc + OTHER_BUY.index(item)] *= f(lab)
            elif item == "other_candidates":
                for i in range(nc):
                    if i not in shown and row["cands"][i] not in named:
                        v[i] *= f(lab)
        out["S3"] = _renorm(v)
    es = edits.get("S5") or []
    if es and nh:
        v = np.array(base["S5"], np.float64)
        pos = {c: i for i, c in enumerate(row["hold"])}
        named = {item for item, _, _ in es if item in pos}
        shown = set(shown_s5(row))
        for item, _, lab in es:
            if item in pos:
                v[pos[item]] *= f(lab)
            elif item == OTHER_SELL:
                v[nh] *= f(lab)
            elif item == "other_holdings":
                for i in range(nh):
                    if i not in shown and row["hold"][i] not in named:
                        v[i] *= f(lab)
        out["S5"] = _renorm(v)
    es = edits.get("S6") or []
    if es and nh:
        m = np.array(base["S6"], np.float64).copy()
        pos = {c: i for i, c in enumerate(row["hold"])}
        named = {item for item, _, _ in es if item in pos}
        shown = set(shown_s5(row))
        touched: set[int] = set()
        for item, share, lab in es:
            j = S6_NAMES.index(share)
            if item in pos:
                m[pos[item], j] *= f(lab)
                touched.add(pos[item])
            elif item == "other_holdings":
                for i in range(nh):
                    if i not in shown and row["hold"][i] not in named:
                        m[i, j] *= f(lab)
                        touched.add(i)
        for i in touched:
            m[i] = _renorm(m[i])
        out["S6"] = m
    return out


def edit_scores(row: dict[str, Any], edits: dict[str, list], lam: float = 1.0) -> dict[str, float]:
    return fa.score_vectors(row, apply_edits(row, edits, lam))


def kl_from_full(row: dict[str, Any], vecs: dict[str, Any]) -> dict[str, float]:
    """KL(M_full ‖ 編輯後)，逐階段（兩邊都加地板、正規化；nats）。S6 取每檔持股的平均。"""
    base = fa.full_vecs(row, "M")
    res = {s: fa.kl_stage(base[s], vecs[s]) for s in ("S2", "S3", "S4")}
    if row["hold"]:
        res["S5"] = fa.kl_stage(base["S5"], vecs["S5"])
        res["S6"] = float(np.mean([fa.kl_stage(a, b) for a, b in zip(base["S6"], vecs["S6"])]))
    return res


# ---------------------------------------------------------------------------------------------
# 花費、快取、帳本
# ---------------------------------------------------------------------------------------------


def cost_usd(usage: dict[str, int], model_key: str, batch: bool) -> float:
    """依模型的價格算一次呼叫。Batch：全部五折，快取寫入用 1 小時 TTL（輸入價的 2 倍，批次內的快取是盡力而為）；直接呼叫：5 分鐘 TTL（1.25 倍）。"""
    p = PRICES[model_key]
    write = 2.0 if batch else 1.25
    base = (usage["input"] * p["inp"] + usage["cache_read"] * p["inp"] * p["cr"] + usage["cache_write"] * p["inp"] * write + usage["output"] * p["out"]) / 1e6
    return base * (0.5 if batch else 1.0)


class SpendCapReached(fa.SpendCapReached):
    pass


def ckey(model_key: str, prompt_hash: str, arm: str, attempt: int) -> str:
    """快取鍵含模型：同一個 prompt 在 Haiku 與 Sonnet 的回應不會互相取代（階段 7 的鍵沒有模型）。"""
    return f"{model_key}|{prompt_hash}|{arm}|a{attempt}"


def check_cap(ledger: fa.Ledger, step: str, projected: float) -> None:
    model_key = STEP_MODEL[step]
    spent_step = ledger.spent(step)
    spent_part = sum(r["cost"] for r in ledger.rows if STEP_MODEL.get(r["step"]) == model_key)
    if spent_step + projected > CAPS[step]:
        raise SpendCapReached(f"{step} 已花 {spent_step:.3f} 美元，下一批預估再花 {projected:.3f}，會超過步驟上限 {CAPS[step]:.2f}")
    if spent_part + projected > PART_CAP[model_key]:
        raise SpendCapReached(f"{model_key} 累計 {spent_part:.3f} 美元，下一批預估再花 {projected:.3f}，會超過總上限 {PART_CAP[model_key]:.2f}")


# ---------------------------------------------------------------------------------------------
# 呼叫：Haiku 直接呼叫、Sonnet Batch、替身
# ---------------------------------------------------------------------------------------------


def live_call2(prompt, arm: str, model_key: str) -> dict[str, Any]:
    """直接呼叫（Haiku）。結構化輸出、effort high。"""
    import llm

    settings = replace(llm.get_settings(), anthropic_effort=EFFORT)
    t0 = time.time()
    try:
        r = llm.complete(list(prompt.system), prompt.user, model=MODELS[model_key], max_tokens=MAX_TOKENS, settings=settings, output_schema=schema_for(arm))
    except llm.RefusalError:
        return {"text": "", "stop_reason": "refusal", "seconds": round(time.time() - t0, 2), "usage": {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}}
    return {"text": r.text, "stop_reason": r.stop_reason, "seconds": round(time.time() - t0, 2),
            "usage": {"input": r.input_tokens, "output": r.output_tokens, "cache_read": r.cache_read_tokens, "cache_write": r.cache_write_tokens}}


def batch_settings():
    """Sonnet 一定走 Batch：即使 .env 設了 ANTHROPIC_BATCH_LARGE=false 也強制開（否則 complete_many 會直接呼叫，花兩倍）。"""
    import llm
    from llm.config import use_batch

    s = replace(llm.get_settings(), anthropic_effort=EFFORT, anthropic_batch_large=True)
    assert use_batch(MODELS["sonnet"], s), "Sonnet 沒有走 Batch"
    return s


def live_batch(items: dict[str, tuple[tuple[str, ...], str]], arm: str, state_path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """一批 Sonnet 請求（Batches API）。回傳 ({custom_id: 紀錄}, {custom_id: 失敗訊息})；成功的結果即使有部分失敗也回傳。"""
    import llm

    try:
        res = llm.complete_many(items, model=MODELS["sonnet"], max_tokens=MAX_TOKENS, settings=batch_settings(), output_schema=schema_for(arm), poll_interval=30.0, batch_state=state_path)
        failures: dict[str, str] = {}
    except llm.PartialFailure as exc:
        res, failures = exc.results, exc.failures
    out = {cid: {"text": r.text, "stop_reason": r.stop_reason, "seconds": 0.0, "usage": {"input": r.input_tokens, "output": r.output_tokens, "cache_read": r.cache_read_tokens, "cache_write": r.cache_write_tokens}}
           for cid, r in res.items()}
    return out, failures


def mock_edit_json(row: dict[str, Any], rng: np.random.Generator, agent: str) -> dict[str, Any]:
    """替身代理人：none = 全部不修改；random = 隨機的有效修改；junk = 隨機修改外加壞項目（未知項目、壞倍數、重複、超額）。"""
    out: dict[str, Any] = {QKEY[s]: [] for s in STAGES5}
    if agent == "none":
        return out
    allowed = allowed_items(row)
    labels = list(FACTORS)
    for s in STAGES5:
        items = sorted(allowed[s])
        if not items:
            continue
        n = int(rng.integers(0, MAX_EDITS[s] + 2 if agent == "junk" else MAX_EDITS[s] + 1))
        for _ in range(n):
            e = {"item": str(rng.choice(items)), "factor": str(rng.choice(labels))}
            if s == "S6":
                e["share"] = str(rng.choice(list(S6_NAMES)))
            out[QKEY[s]].append(e)
        if agent == "junk" and out[QKEY[s]]:
            out[QKEY[s]].append({"item": "NOPE", "factor": "x2", **({"share": "full"} if s == "S6" else {})})
            out[QKEY[s]].append({**out[QKEY[s]][0], "factor": "x9"})
            out[QKEY[s]].append(dict(out[QKEY[s]][0]))
    return out


def mock_call2(prompt, row: dict[str, Any], arm: str, attempt: int, agent: str) -> dict[str, Any]:
    seed = int(hashlib.sha256(f"{prompt.prompt_hash}|{arm}|{attempt}|{agent}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    out = fa.mock_json(row, "A", rng) if arm == "A" else mock_edit_json(row, rng, agent)
    return {"text": json.dumps(out), "stop_reason": "end_turn", "seconds": 0.0, "usage": {"input": 4000, "output": 1500, "cache_read": 0, "cache_write": 0}}


@dataclass
class Result:
    payload: Any  # A：桶格式預測；AE：{階段: [(item, share, 倍數標籤)]}
    info: dict[str, Any]


def parse_record(arm: str, rec: dict[str, Any], row: dict[str, Any]) -> tuple[Any, dict[str, Any], bool]:
    if arm == "A":
        parsed, info = fa.parse_response(rec["text"], row, fa.allowed_codes(row, "A"))
        valid = info["json_ok"] and any(parsed[s] is not None for s in STAGES5 if not (s == "S6" and not row["hold"]))
        return parsed, info, valid
    edits, info = parse_edit_response(rec["text"], row)
    return edits, info, edits is not None


def run_arm2(rows: list[dict[str, Any]], arm: str, model_key: str, meta: dict[str, Any], cache: fa.Cache, ledger: fa.Ledger, step: str, mode: str, workers: int = 6,
             chunk: int = 16, mock_agent: str = "none", est_call: float | None = None, batch_dir: Path | None = None) -> dict[int, Result]:
    """對每一列呼叫（或讀快取）、剖析、必要時重試一次。仍無效：A → L0（階段 7 同）；AE → 無修改（= M_full）。
    mode：direct（Haiku）、batch（Sonnet）、mock（替身）。回應依「模型＋prompt 雜湊＋臂＋嘗試次序」快取；相同 prompt 只呼叫一次。"""
    prompts = {r["id"]: render_prompt2(r, arm, meta) for r in rows}
    by_id = {r["id"]: r for r in rows}
    state: dict[int, dict[str, Any]] = {}

    def parse_cached(rid: int, attempt: int):
        rec = cache.data.get(ckey(model_key, prompts[rid].prompt_hash, arm, attempt))
        if rec is None:
            return None
        payload, info, valid = parse_record(arm, rec, by_id[rid])
        info["stop_reason"] = rec.get("stop_reason")
        return {"payload": payload, "info": info, "attempts": attempt + 1, "valid": valid}

    def store(r: dict[str, Any], attempt: int, res: dict[str, Any]) -> None:
        p = prompts[r["id"]]
        cache.put({"key": ckey(model_key, p.prompt_hash, arm, attempt), "row": r["id"], "arm": arm, "model": model_key, "attempt": attempt, **res})
        cost = 0.0 if mode == "mock" else cost_usd(res["usage"], model_key, mode == "batch")
        ledger.add({"step": step, "row": r["id"], "arm": arm, "model": model_key, "attempt": attempt, "cost": cost, "usage": res["usage"], "seconds": res["seconds"], "stop_reason": res["stop_reason"]})

    for attempt in (0, 1):
        pending: list[dict[str, Any]] = []
        groups: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            rid = r["id"]
            if attempt == 1 and (rid not in state or state[rid]["valid"]):
                continue
            got = parse_cached(rid, attempt)
            if got is not None:
                state[rid] = got
                continue
            k = ckey(model_key, prompts[rid].prompt_hash, arm, attempt)
            if k in groups:
                groups[k].append(r)
            else:
                groups[k] = [r]
                pending.append(r)
        avg = est_call if est_call is not None else (ledger.spent(step) / max(1, sum(1 for x in ledger.rows if x["step"] == step)) if ledger.rows else 0.01)
        failures: list[tuple[int, str]] = []
        if mode == "batch":
            if pending:
                check_cap(ledger, step, max(avg, 0.005) * len(pending))
                items = {f"{arm}-{prompts[r['id']].prompt_hash[:24]}-a{attempt}": (prompts[r["id"]].system, prompts[r["id"]].user) for r in pending}
                state_path = (batch_dir or OUT_DIR2 / "batch") / f"{step}_{arm}_{hashlib.sha256(''.join(sorted(items)).encode()).hexdigest()[:10]}.json"
                done_recs, fails = live_batch(items, arm, state_path)
                for r in pending:
                    cid = f"{arm}-{prompts[r['id']].prompt_hash[:24]}-a{attempt}"
                    if cid in done_recs:
                        store(r, attempt, done_recs[cid])
                    elif "拒答" in fails.get(cid, ""):  # 拒答 = 一次無效的嘗試；用量未知，記 0
                        store(r, attempt, {"text": "", "stop_reason": "refusal", "seconds": 0.0, "usage": {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}})
                    else:
                        failures.append((r["id"], fails.get(cid, "missing")))
        else:
            for c0 in range(0, len(pending), chunk):
                batch = pending[c0:c0 + chunk]
                if mode != "mock":
                    check_cap(ledger, step, max(avg, 0.005) * len(batch) * 1.5)

                def one(r):
                    p = prompts[r["id"]]
                    return mock_call2(p, r, arm, attempt, mock_agent) if mode == "mock" else live_call2(p, arm, model_key)

                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futs = {pool.submit(one, r): r for r in batch}
                    for fut in as_completed(futs):
                        r = futs[fut]
                        try:
                            res = fut.result()
                        except Exception as exc:  # noqa: BLE001
                            failures.append((r["id"], f"{type(exc).__name__}: {exc}"))
                            continue
                        store(r, attempt, res)
                avg = ledger.spent(step) / max(1, sum(1 for x in ledger.rows if x["step"] == step))
        for r0 in pending:
            k = ckey(model_key, prompts[r0["id"]].prompt_hash, arm, attempt)
            for r in groups[k]:
                got = parse_cached(r["id"], attempt)
                if got is not None:
                    state[r["id"]] = got
        if failures:
            raise fa.CallFailures(f"{len(failures)} 個呼叫失敗（已快取的成功結果保留；重跑同一個指令續跑）：{failures[:3]}")
    results: dict[int, Result] = {}
    for r in rows:
        st = state[r["id"]]
        if arm == "A":
            if st["valid"]:
                fc, fb = fa.assemble_forecast(st["payload"], r, meta)
            else:
                fc, fb = fa.l0_forecast(r, meta), list(STAGES5)
            results[r["id"]] = Result(fc, {**st["info"], "attempts": st["attempts"], "row_invalid": not st["valid"], "fallback_stages": fb})
        else:
            ed = st["payload"] if st["valid"] else empty_edits()
            results[r["id"]] = Result(ed, {**st["info"], "attempts": st["attempts"], "row_invalid": not st["valid"], "fallback_stages": [] if st["valid"] else list(STAGES5)})
    return results


# ---------------------------------------------------------------------------------------------
# 階段 7 的結果（唯讀，只從快取重建；絕不呼叫 API）
# ---------------------------------------------------------------------------------------------


@contextmanager
def no_live_calls():
    g = globals()
    orig = (fa.live_call, g["live_call2"], g["live_batch"])

    def boom(*a, **k):
        raise RuntimeError("唯讀地重建結果時不得呼叫 API（快取缺項）")
    fa.live_call, g["live_call2"], g["live_batch"] = boom, boom, boom
    try:
        yield
    finally:
        fa.live_call, g["live_call2"], g["live_batch"] = orig


def load_phase7(rows: list[dict[str, Any]], arm: str, meta: dict[str, Any], cache_path: Path | None = None) -> dict[int, fa.RunResult]:
    """階段 7 的 A／AM 臂在這些列上的結果（階段 7 的 cache.jsonl，唯讀）。每一列的第 0 次回應都必須在快取裡，否則報錯。"""
    cache = fa.Cache(cache_path or (fa.OUT_DIR / "cache.jsonl"))
    miss = [r["id"] for r in rows if fa.call_key(fa.render_prompt(r, arm, meta).prompt_hash, arm, 0) not in cache.data]
    if miss:
        raise RuntimeError(f"階段 7 的快取缺 {len(miss)} 列（{arm}）：{miss[:5]}")
    ledger = fa.Ledger(_NO_LEDGER)
    with no_live_calls():
        return fa.run_arm_rows(rows, arm, meta, cache, ledger, "step2", mock=False, workers=1)


# ---------------------------------------------------------------------------------------------
# 比較與判定
# ---------------------------------------------------------------------------------------------


def verdict_equivalence(c: dict[str, Any], margin: float = EQUIV_MARGIN) -> dict[str, str]:
    """跨模型一致性（雙邊）：區間完全在 ±margin 之內 = 一致；完全在 +margin 之上或 −margin 之下 = 不一致；其餘 = 無法判定。"""
    lo, hi = c["rel_ci"]
    if lo > -margin and hi < margin:
        return {"label": "一致"}
    if lo > margin or hi < -margin:
        return {"label": "不一致"}
    return {"label": "無法判定"}


def interpret_ae(c: dict[str, Any], edit_row_share: float | None = None, invalid_rate: float | None = None) -> dict[str, Any]:
    """AE 對 M_full 的解讀規則（施測前寫定）。判定用階段 7 H2 系列的 verdict_integration；成功再依點估計是否 ≥ 2% 分「實質」或「小」。"""
    v = fa.verdict_integration(c, MARGIN)["verdict"]
    material = v == "成功" and c["rel"] >= MARGIN
    text = {"成功": ("代理人的修改加了有實質大小（點估計 ≥ 2%）的資訊" if material else "代理人的修改帶來可辨認、但小於 2% 的增益"),
            "未達門檻": "AE ≈ M_full：修改沒有傷害，但也沒有可辨認的資訊（代理人沒有加東西）",
            "無法判定": "無法判定：區間跨過 −2% 界線，不能說代理人有加或沒加資訊",
            "較差": "修改有害：代理人把模型改壞了"}[v]
    if edit_row_share is not None and edit_row_share < 0.10:
        text += f"；只有 {edit_row_share:.1%} 的列有任何修改，結果主要來自極少數列"
    if invalid_rate is not None and invalid_rate > INVALID_NOTE:
        text += f"；整列無效率 {invalid_rate:.1%}（> {INVALID_NOTE:.0%}），無效列的差被設為 0"
    return {"verdict": v, "material": bool(material), "text": text}


def edit_stats(rows: list[dict[str, Any]], res: dict[int, Result], lam: float = 1.0) -> dict[str, Any]:
    """修改的頻率、方向、每階段的對數似然變化（相對 M_full）、KL。"""
    out: dict[str, Any] = {}
    any_edit = 0
    for s in STAGES5:
        app = [r for r in rows if (s in ("S2", "S3", "S4") or r["hold"])]
        n_ed = n_up = n_down = n_tot = 0
        deltas = []
        for r in app:
            es = res[r["id"]].payload[s]
            if es:
                n_ed += 1
                n_tot += len(es)
                n_up += sum(FACTORS[lab] > 1 for _, _, lab in es)
                n_down += sum(FACTORS[lab] < 1 for _, _, lab in es)
                if r["truth"][s] is not None:
                    base = fa.tier_scores(r, "M", truncated=False)
                    new = edit_scores(r, res[r["id"]].payload, lam)
                    deltas.append(new[s] - base[s])
        out[s] = {"rows": len(app), "rows_with_edit": n_ed, "edit_rate": n_ed / max(1, len(app)), "edits_total": n_tot, "mean_edits_per_edited_row": n_tot / max(1, n_ed),
                  "share_up": n_up / max(1, n_tot), "share_down": n_down / max(1, n_tot), "edited_rows_scored": len(deltas),
                  "mean_logp_change_on_edited_rows": float(np.mean(deltas)) if deltas else None, "share_edited_rows_improved": float(np.mean([d > 0 for d in deltas])) if deltas else None}
    for r in rows:
        any_edit += any(res[r["id"]].payload[s] for s in STAGES5)
    out["any_stage"] = {"rows_with_any_edit": any_edit, "rate": any_edit / max(1, len(rows))}
    kl: dict[str, list[float]] = {s: [] for s in STAGES5}
    for r in rows:
        for s, v in kl_from_full(r, apply_edits(r, res[r["id"]].payload, lam)).items():
            kl[s].append(v)
    out["kl_from_Mfull"] = {s: {"mean": float(np.mean(v)), "n": len(v)} for s, v in kl.items() if v}
    return out


def invalid_edit_report(res: dict[int, Result], rows: list[dict[str, Any]]) -> dict[str, Any]:
    infos = [res[r["id"]].info for r in rows]
    n = len(infos)
    keys = ("unknown_items", "duplicate_items", "bad_factor", "bad_share", "malformed", "excess_edits", "ignored_no_holdings")
    return {"n": n, "row_invalid_rate": sum(i["row_invalid"] for i in infos) / n, "retried_rate": sum(i["attempts"] > 1 for i in infos) / n,
            "stage_invalid_counts": {s: sum(s in i["stages_invalid"] for i in infos) for s in STAGES5}, **{k + "_total": sum(i[k] for i in infos) for k in keys},
            "fenced_rows": sum(bool(i.get("fence")) for i in infos), "max_tokens_stops": sum(i.get("stop_reason") == "max_tokens" for i in infos)}


def fit_shrink(rows: list[dict[str, Any]], res: dict[int, Result]) -> dict[str, Any]:
    """單一全域的 λ ∈ SHRINK_GRID：驗證期列上平均條件對數似然最大者；平手取格點裡先出現的（較大的 λ）。"""
    table = {}
    for lam in SHRINK_GRID:
        table[str(lam)] = float(np.mean([edit_scores(r, res[r["id"]].payload, lam)["cond"] for r in rows]))
    best, best_ll = SHRINK_GRID[0], -math.inf
    for lam in SHRINK_GRID:
        if table[str(lam)] > best_ll + 1e-12:
            best, best_ll = lam, table[str(lam)]
    return {"lambda": best, "mean_cond_logp_by_lambda": table}


def cmp_entry(ref: list[dict[str, float]], new: list[dict[str, float]], reps: int, kind: str) -> dict[str, Any]:
    c = fa.compare_arms(ref, new, reps)
    c["verdict"] = fa.verdict_integration(c["cond"], MARGIN) if kind == "integration" else fa.verdict_superiority(c["cond"], MARGIN)
    if kind == "equivalence":
        c["equivalence"] = verdict_equivalence(c["cond"])
    return c


def mean_nll(sc: list[dict[str, float]]) -> float:
    return float(fa.cond_nll(sc).mean())


def build_report_ae(rows: list[dict[str, Any]], ae: dict[int, Result], lam: float | None, ph7: dict[str, dict[int, fa.RunResult]] | None, reps: int = fa.REPS) -> dict[str, Any]:
    """Part 1：AE 對 M_full（原始分數，標題）；次要：收縮後的 AE、AE 對階段 7 的 AM（原始與校準後）。ph7 = {"AM": 結果, "A": 結果}（可省略）。"""
    mfull = [fa.tier_scores(r, "M", truncated=False) for r in rows]
    ae_sc = [edit_scores(r, ae[r["id"]].payload) for r in rows]
    comps: dict[str, Any] = {"HE1_AE_vs_Mfull": cmp_entry(mfull, ae_sc, reps, "integration")}
    stats = edit_stats(rows, ae)
    inv = invalid_edit_report(ae, rows)
    comps["HE1_AE_vs_Mfull"]["interpretation"] = interpret_ae(comps["HE1_AE_vs_Mfull"]["cond"], stats["any_stage"]["rate"], inv["row_invalid_rate"])
    means = {"M_full": mean_nll(mfull), "AE": mean_nll(ae_sc)}
    sec: dict[str, Any] = {}
    if lam is not None:
        sh = [edit_scores(r, ae[r["id"]].payload, lam) for r in rows]
        sec["AEshrunk_vs_Mfull"] = cmp_entry(mfull, sh, reps, "integration")
        means["AE_shrunk"] = mean_nll(sh)
    if ph7 is not None:
        am_raw = fa.scores_of(rows, [ph7["AM"][r["id"]].forecast for r in rows])
        am_cal = fa.scores_of(rows, [ph7["AM"][r["id"]].forecast for r in rows], fa.PINNED["calibration"]["AM"])
        sec["AE_vs_AMraw"] = cmp_entry(am_raw, ae_sc, reps, "integration")
        sec["AE_vs_AMcal"] = cmp_entry(am_cal, ae_sc, reps, "integration")
        sec["AMraw_vs_Mfull"] = cmp_entry(mfull, am_raw, reps, "integration")
        means.update({"AM_raw": mean_nll(am_raw), "AM_cal": mean_nll(am_cal)})
    per_stage = {k: {s: float(np.nanmean(fa.stage_nll(v, s))) for s in STAGES5} for k, v in (("M_full", mfull), ("AE", ae_sc))}
    return {"n_rows": len(rows), "cond_nll": means, "per_stage_nll": per_stage, "comparisons": comps, "secondary": sec, "edit_stats": stats, "invalid": inv, "shrink_lambda_used": lam}


def build_report_sonnet(rows: list[dict[str, Any]], s_a: dict[int, Result], s_ae: dict[int, Result], h_a: dict[int, Result], h_ae: dict[int, Result], lam: float | None,
                        reps: int = fa.REPS) -> dict[str, Any]:
    """Part 2：Sonnet 與 Haiku 在同一批列上（全部原始分數；Haiku 的校準參數與 λ 當次要）。"""
    mfull = [fa.tier_scores(r, "M", truncated=False) for r in rows]
    r_raw = [fa.tier_scores(r, "R", truncated=True) for r in rows]
    cal = fa.PINNED["calibration"]
    r_cal = fa.scores_of(rows, [fa.truncate_tier(r, "R") for r in rows], cal["R"])
    ha = fa.scores_of(rows, [h_a[r["id"]].payload for r in rows])
    sa = fa.scores_of(rows, [s_a[r["id"]].payload for r in rows])
    hae = [edit_scores(r, h_ae[r["id"]].payload) for r in rows]
    sae = [edit_scores(r, s_ae[r["id"]].payload) for r in rows]
    comps = {"P1_SonnetA_vs_R": cmp_entry(r_raw, sa, reps, "superiority"), "P2_SonnetAE_vs_Mfull": cmp_entry(mfull, sae, reps, "integration"),
             "P3_SonnetA_vs_HaikuA": cmp_entry(ha, sa, reps, "equivalence"), "P4_SonnetAE_vs_HaikuAE": cmp_entry(hae, sae, reps, "equivalence")}
    comps["P2_SonnetAE_vs_Mfull"]["interpretation"] = interpret_ae(comps["P2_SonnetAE_vs_Mfull"]["cond"], invalid_rate=invalid_edit_report(s_ae, rows)["row_invalid_rate"])
    replic = {"HaikuA_vs_R": cmp_entry(r_raw, ha, reps, "superiority"), "HaikuAE_vs_Mfull": cmp_entry(mfull, hae, reps, "integration")}
    sec: dict[str, Any] = {"SonnetA_cal_vs_Rcal": cmp_entry(r_cal, fa.scores_of(rows, [s_a[r["id"]].payload for r in rows], cal["A"]), reps, "superiority"),
                           "HaikuA_cal_vs_Rcal": cmp_entry(r_cal, fa.scores_of(rows, [h_a[r["id"]].payload for r in rows], cal["A"]), reps, "superiority")}
    if lam is not None:
        sec["SonnetAEshrunk_vs_Mfull"] = cmp_entry(mfull, [edit_scores(r, s_ae[r["id"]].payload, lam) for r in rows], reps, "integration")
        sec["HaikuAEshrunk_vs_Mfull"] = cmp_entry(mfull, [edit_scores(r, h_ae[r["id"]].payload, lam) for r in rows], reps, "integration")
    means = {"R": mean_nll(r_raw), "M_full": mean_nll(mfull), "Haiku_A": mean_nll(ha), "Sonnet_A": mean_nll(sa), "Haiku_AE": mean_nll(hae), "Sonnet_AE": mean_nll(sae)}
    cons = {k: comps[k]["equivalence"]["label"] for k in ("P3_SonnetA_vs_HaikuA", "P4_SonnetAE_vs_HaikuAE")}
    same_sign = {"A_vs_R": bool(np.sign(comps["P1_SonnetA_vs_R"]["cond"]["diff"]) == np.sign(replic["HaikuA_vs_R"]["cond"]["diff"])),
                 "AE_vs_Mfull": bool(np.sign(comps["P2_SonnetAE_vs_Mfull"]["cond"]["diff"]) == np.sign(replic["HaikuAE_vs_Mfull"]["cond"]["diff"]))}
    return {"n_rows": len(rows), "cond_nll": means, "comparisons": comps, "haiku_replication_same_rows": replic, "secondary": sec, "consistency_labels": cons, "same_sign_as_haiku": same_sign,
            "edit_stats": {"Sonnet_AE": edit_stats(rows, s_ae), "Haiku_AE": edit_stats(rows, h_ae)},
            "invalid": {"Sonnet_AE": invalid_edit_report(s_ae, rows), "Haiku_AE": invalid_edit_report(h_ae, rows),
                        "Sonnet_A": fa.invalid_report({r["id"]: fa.RunResult(s_a[r["id"]].payload, s_a[r["id"]].info) for r in rows}, rows)}}


def power_table(sd: float, ns=(100, 125, 150, 200, 1000), ref_mean: float = 3.65) -> dict[str, Any]:
    return {str(n): {"halfwidth_nats": fa.half_width(sd, n), "halfwidth_rel": fa.half_width(sd, n) / ref_mean} for n in ns}


# ---------------------------------------------------------------------------------------------
# 子樣本（Sonnet）、規劃、階段閘
# ---------------------------------------------------------------------------------------------


def draw_subset(ids: list[int], seed: int = SUBSET_SEED, n: int = max(SUBSET_LADDER)) -> list[int]:
    """釘死的 1,000 列（每群一列）裡，依固定種子的隨機排列取前 n 個（有序；較小的 N = 前綴）。只用列編號。"""
    srt = sorted(int(i) for i in ids)
    perm = np.random.default_rng(seed).permutation(len(srt))
    return [srt[i] for i in perm[:n]]


def subset_payload(ids: list[int], parent_sha: str) -> dict[str, Any]:
    sub = draw_subset(ids)
    return {"seed": SUBSET_SEED, "n": len(sub), "ids": sub, "ladder": list(SUBSET_LADDER), "parent_sample_sha256": parent_sha, "sha256": fa.sha256_json({"seed": SUBSET_SEED, "ids": sub, "parent": parent_sha})}


def choose_n(per_call_pair: float, pilot_spend: float, cap_total: float = PART_CAP["sonnet"], ladder=SUBSET_LADDER) -> int | None:
    """登錄的規則：最大的 N，使 SAFETY × N × (A 與 AE 的每列花費之和) + pilot 已花 ≤ Sonnet 總上限；都不行 → None（不施測）。"""
    for n in sorted(ladder, reverse=True):
        if SAFETY * n * per_call_pair + pilot_spend <= cap_total:
            return n
    return None


def check_pinned2(subset: dict[str, Any] | None = None, for_haiku_test: bool = False) -> list[str]:
    errs = []
    if PINNED2["edit_template_digest"] != edit_template_digest():
        errs.append("edit 模板雜湊與釘死的值不同")
    if PINNED2["spec_digest"] != spec_digest():
        errs.append("規格（倍數、筆數、顯示、上限等）與釘死的值不同")
    if subset is not None and PINNED2["subset_sha256"] != subset.get("sha256"):
        errs.append("Sonnet 子樣本雜湊與釘死的值不同")
    if for_haiku_test and PINNED2["shrink_lambda"] is None:
        errs.append("shrink_lambda 還是空的：Haiku 驗證期（--stage val）擬合後要先填進 PINNED2，才能施測 2022")
    return errs


def plan_report(rows: list[dict[str, Any]], meta: dict[str, Any], n_rows: int = 50) -> dict[str, Any]:
    """離線規劃：在驗證期的列上渲染 A 與 AE 的 prompt，用階段 7 實測的 A 輸入 tokens 當換算，估計每次呼叫的花費與 N 的取捨。0 美元。"""
    rows = rows[:n_rows]
    chars = {a: float(np.mean([len("".join(p.system)) + len(p.user) for p in (render_prompt2(r, a, meta) for r in rows)])) for a in ("A", "AE")}
    sys_chars = {a: len("".join(render_prompt2(rows[0], a, meta).system)) for a in ("A", "AE")}
    tok_per_char = 5308.0 / chars["A"]  # 階段 7 驗證期實測：A 臂平均輸入 5,308 tokens（含快取讀取）
    tin = {a: chars[a] * tok_per_char for a in chars}
    tout = {"low": 1800.0, "mid": 2300.0, "high": 3000.0}  # 階段 7：A 2,364、AM 2,271；AE 的輸出較短但推理量未知，給範圍
    cache_hit = 0.47  # 階段 7 的快取讀取占輸入 tokens 的比例（2,474／5,662）；Batch 內是盡力而為，Sonnet 另算 0 與此值兩種
    out: dict[str, Any] = {"prompt_chars_mean": chars, "system_chars": sys_chars, "input_tokens_est": tin, "output_tokens_scenarios": tout}
    tbl: dict[str, Any] = {}
    for mk, batch in (("haiku", False), ("sonnet", True)):
        for sc, to in tout.items():
            for hit_name, hit in (("hit0", 0.0), ("hit47", cache_hit)):
                c = {}
                for a in ("A", "AE"):
                    u = {"input": int(tin[a] * (1 - hit)), "cache_read": int(tin[a] * hit), "cache_write": 0, "output": int(to)}
                    c[a] = cost_usd(u, mk, batch)
                tbl[f"{mk}|out_{sc}|{hit_name}"] = {"A": c["A"], "AE": c["AE"], "pair": c["A"] + c["AE"]}
    out["cost_per_call"] = tbl
    return out


def make_mode(model_key: str, mock: bool) -> str:
    return "mock" if mock else ("batch" if model_key == "sonnet" else "direct")


def load_rows(stage: str, n: int, ids: list[int] | None = None):
    """pilot／val：驗證期（斷言沒有 split 2）；test：釘死的 2022 樣本（可再依 ids 取子集並保持順序）。"""
    meta, rows, smp = fa.select_rows(stage if stage != "val" else "val", n, False)
    if ids is not None:
        by = {r["id"]: r for r in rows}
        rows = [by[i] for i in ids]
    return meta, rows, smp


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows 管線預設不是 UTF-8
    ap = argparse.ArgumentParser(description="FAR-Trans 階段 8：AE 臂與跨模型一致性（docs/far-trans-agent2.md）")
    ap.add_argument("--stage", choices=("plan", "subset", "pilot", "val", "test"), required=True)
    ap.add_argument("--model", choices=tuple(MODELS), default="haiku")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--confirm-final", action="store_true")
    ap.add_argument("--mock", action="store_true", help="不打 API 的替身；--mock-agent 選 none／random／junk")
    ap.add_argument("--mock-agent", choices=("none", "random", "junk"), default="none")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--reps", type=int, default=fa.REPS)
    args = ap.parse_args()
    if args.stage == "test" and not args.confirm_final:
        ap.error("--stage test 需要 --confirm-final")
    if args.stage == "test" and args.mock and fa.OUT_DIR.resolve() == fa.DEFAULT_OUT_DIR.resolve():
        ap.error("--stage test --mock 不能讀真實的 2022 檔；測試請用假資料")
    if args.stage in ("val",) and args.model != "haiku":
        ap.error("val 階段只給 Haiku（收縮 λ 的擬合）")
    os.environ["LLM_MAX_CONCURRENCY"] = str(args.workers)
    OUT_DIR2.mkdir(parents=True, exist_ok=True)
    suffix = "_mock" if args.mock else ""
    if args.stage == "subset":
        smp = json.loads((fa.OUT_DIR / "sample_test.json").read_text(encoding="utf-8"))
        payload = subset_payload(smp["ids"], smp["sha256"])
        path = OUT_DIR2 / "subset_sonnet.json"
        path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        print(f"子樣本：{payload['n']} 列，sha256 {payload['sha256']}（只用列編號；沒有讀任何結果）")
        return 0
    if args.stage == "plan":
        meta, rows, _ = fa.select_rows("val", 300, False)
        out = plan_report(rows, meta)
        (OUT_DIR2 / "plan.json").write_text(json.dumps(fa.jf(out), indent=1), encoding="utf-8")
        print(json.dumps(fa.jf(out), indent=1))
        return 0
    mk = args.model
    mode = make_mode(mk, args.mock)
    ledger = fa.Ledger(OUT_DIR2 / f"ledger{suffix}.jsonl")
    cache = fa.Cache(OUT_DIR2 / f"cache{suffix}.jsonl")
    step = {("haiku", "pilot"): "h_step1", ("haiku", "val"): "h_step1", ("haiku", "test"): "h_step2", ("sonnet", "pilot"): "s_step1", ("sonnet", "test"): "s_step2"}[(mk, args.stage)]
    arms = ("AE",) if mk == "haiku" else ("A", "AE")
    if args.stage == "test":
        smp = json.loads((fa.OUT_DIR / "sample_test.json").read_text(encoding="utf-8"))
        errs = fa.check_pinned(smp, fa.OUT_DIR / "export_test.jsonl.gz", fa.OUT_DIR / "ctx_test.json") + check_pinned2(None, for_haiku_test=(mk == "haiku"))
        subset = None
        if mk == "sonnet":
            sp = OUT_DIR2 / "subset_sonnet.json"
            subset = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
            errs += check_pinned2(subset)
            if subset and subset.get("sha256") != fa.sha256_json({"seed": subset["seed"], "ids": subset["ids"], "parent": subset["parent_sample_sha256"]}):
                errs.append("子樣本檔的 ids 和它自己的 sha256 不符")
            if subset and subset.get("parent_sample_sha256") != smp.get("sha256"):
                errs.append("子樣本的母樣本雜湊與 sample_test.json 不符")
        if errs and not args.mock:
            for e in errs:
                print("拒絕：" + e)
            return 2
    if args.stage == "test" and not args.mock and args.n is not None and (mk == "haiku" or args.n not in SUBSET_LADDER):
        print("拒絕：正式的 2022 測試不接受任意 --n（Haiku 是釘死的 1,000 列；Sonnet 只能是階梯 " + str(SUBSET_LADDER) + " 的值）")
        return 2
    n = args.n if args.n is not None else {"pilot": 30 if mk == "haiku" else 5, "val": 300, "test": 1000}[args.stage]
    if args.stage == "test" and mk == "sonnet":
        # 依 pilot 的實際花費決定 N（登錄的階梯）
        pil = [x for x in ledger.rows if x["step"] == "s_step1" and x["cost"] > 0]
        by_arm = {a: [x["cost"] for x in pil if x["arm"] == a] for a in ("A", "AE")}
        if not args.mock:
            if min(len(v) for v in by_arm.values()) < 3:
                print("拒絕：Sonnet pilot 的呼叫太少（每臂至少 3 次），沒有可用的花費估計")
                return 2
            pair = float(np.mean(by_arm["A"]) + np.mean(by_arm["AE"]))
            n_sel = choose_n(pair, ledger.spent("s_step1"))
            if n_sel is None:
                print(f"拒絕：以 pilot 的每列花費 {pair:.4f} 美元，連最小的 N = {min(SUBSET_LADDER)} 都超過 Sonnet 總上限 {PART_CAP['sonnet']:.2f} 美元；請協調者決定")
                return 3
            n = n_sel if args.n is None else min(args.n, n_sel)
            log(f"pilot 每列（A＋AE）{pair:.4f} 美元 → N = {n}")
    meta, rows, smp_rows = fa.select_rows("pilot" if args.stage == "pilot" else ("val" if args.stage == "val" else "test"), n if args.stage != "test" or mk == "haiku" else 10**9, False)
    if args.stage == "test" and mk == "sonnet":
        by = {r["id"]: r for r in rows}
        ids = subset["ids"][:n] if subset else [r["id"] for r in rows][:n]
        rows = [by[i] for i in ids]
        assert len({r["cluster"] for r in rows}) == len(rows), "子樣本有重複的群"
    h_ae = h_a = None
    if mk == "sonnet" and args.stage == "test" and not args.mock:  # 花錢之前先確認 Haiku 的 AE（本階段）與 A（階段 7）都在快取裡（唯讀，缺項就拒絕）
        try:
            with no_live_calls():
                h_ae = run_arm2(rows, "AE", "haiku", meta, cache, fa.Ledger(_NO_LEDGER), "h_step2", "direct", 1)
            h_a = {k: Result(v.forecast, v.info) for k, v in load_phase7(rows, "A", meta).items()}
        except (RuntimeError, fa.CallFailures) as exc:
            print(f"拒絕：Sonnet 測試需要 Haiku 的 AE 結果（先跑 Haiku 的 --stage test）與階段 7 的 A 結果都已在快取：{exc}")
            return 2
    log(f"{mk} {args.stage}：{len(rows)} 列 × {len(arms)} 臂；模式 {mode}；步驟 {step} 上限 {CAPS[step]:.2f} 美元（已花 {ledger.spent(step):.3f}）")
    est = None
    if mk == "sonnet" and not args.mock:  # Batch：沒有 pilot 的估計時，用規劃表的保守值
        pil = [x["cost"] for x in ledger.rows if x["step"] == "s_step1" and x["cost"] > 0]
        est = float(np.mean(pil)) if pil else 0.02
    results: dict[str, dict[int, Result]] = {}
    try:
        chunks = [rows] if not (mk == "sonnet" and args.stage == "test") else [rows[:BATCH_CHUNK_ROWS], rows[BATCH_CHUNK_ROWS:]]
        for ci, ch in enumerate(chunks):
            if not ch:
                continue
            for a in arms:
                part = run_arm2(ch, a, mk, meta, cache, ledger, step, mode, args.workers, mock_agent=args.mock_agent, est_call=est)
                results.setdefault(a, {}).update(part)
            if ci == 0 and len(chunks) > 1 and chunks[1] and not args.mock:  # 第一批之後用實際花費重估整批
                ids0 = {r["id"] for r in chunks[0]}
                done = float(sum(x["cost"] for x in ledger.rows if x["step"] == step and x["row"] in ids0))  # 只算第一批的列（重跑時後面的批次已在帳本裡，不能混進來）
                proj = done / len(chunks[0]) * len(rows) * 1.1
                if proj > CAPS[step]:
                    alt = choose_n(done / len(chunks[0]), ledger.spent("s_step1"))
                    print(f"花費上限：前 {len(chunks[0])} 列花 {done:.3f} 美元，整批預估 {proj:.3f} 超過步驟上限 {CAPS[step]:.2f}；停止（已快取的結果保留）。"
                          f"登錄的規則：改用階梯裡下一個滿足者重跑（用實際每列花費重算的結果：{alt}），指令加 --n {alt}（前綴，已快取的不重付）")
                    return 3
    except fa.SpendCapReached as exc:
        print(f"花費上限：{exc}")
        return 3
    except fa.CallFailures as exc:
        print(f"呼叫失敗：{exc}")
        return 4
    cost = fa.cost_report(ledger, step)
    lam = PINNED2["shrink_lambda"]
    if mk == "haiku":
        ph7 = None
        if not args.mock:
            try:
                ph7 = {"AM": load_phase7(rows, "AM", meta)}
            except RuntimeError as exc:
                log(f"階段 7 的 AM 結果不完整，略過 AE 對 AM 的次要比較：{exc}")
        if args.stage == "val":
            fit = fit_shrink(rows, results["AE"])
            lam = fit["lambda"]
        rep = build_report_ae(rows, results["AE"], lam, ph7, args.reps)
        if args.stage == "val":
            rep["shrink_fit"] = fit
        rep["cost"], rep["stage"] = cost, args.stage
        if args.stage != "test":
            rep["not_evidence"] = "驗證期的數字，不是證據"
        name = f"report_h_{args.stage}{suffix}.json" if args.stage != "test" else f"far_agent2_haiku_test{suffix}.tmp.json"
        (OUT_DIR2 / name).write_text(json.dumps(fa.jf(rep), ensure_ascii=False, indent=1), encoding="utf-8")
        print_ae_summary(rep, f"{args.stage}{'（驗證期，不是證據）' if args.stage != 'test' else '（2022 樣本）'}")
        print(f"花費：{json.dumps(fa.jf(cost), ensure_ascii=False)}")
        if args.stage == "test" and not args.mock:  # 先寫暫存檔，成功才搬到 docs
            OUT_JSON_H.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(OUT_DIR2 / name), str(OUT_JSON_H))
            log(f"完成：{OUT_JSON_H}")
        return 0
    # ---- Sonnet ----
    if args.stage == "pilot":
        rep = {"stage": "pilot", "cost": cost, "n_rows": len(rows), "not_evidence": "驗證期的數字，不是證據",
               "invalid": {"AE": invalid_edit_report(results["AE"], rows)}, "edit_stats": edit_stats(rows, results["AE"])}
        (OUT_DIR2 / f"report_s_pilot{suffix}.json").write_text(json.dumps(fa.jf(rep), ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"Sonnet pilot：{json.dumps(fa.jf(cost), ensure_ascii=False)}")
        return 0
    # Haiku 的 AE（本階段）與 A（階段 7）在這些列上的結果：唯讀地從快取重建，缺項就報錯、不呼叫 API
    if args.mock:
        h_ae = run_arm2(rows, "AE", "haiku", meta, cache, ledger, "h_step2", "mock", 1, mock_agent=args.mock_agent)
        h_a = run_arm2(rows, "A", "haiku", meta, cache, ledger, "h_step2", "mock", 1)
    rep = build_report_sonnet(rows, results["A"], results["AE"], h_a, h_ae, lam, args.reps)
    rep["cost"], rep["stage"], rep["n_chosen"] = cost, "test", len(rows)
    name = f"far_agent2_sonnet_test{suffix}.tmp.json"
    (OUT_DIR2 / name).write_text(json.dumps(fa.jf(rep), ensure_ascii=False, indent=1), encoding="utf-8")
    print_sonnet_summary(rep)
    if not args.mock:
        OUT_JSON_S.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(OUT_DIR2 / name), str(OUT_JSON_S))
        log(f"完成：{OUT_JSON_S}")
    return 0


def print_ae_summary(rep: dict[str, Any], label: str) -> None:
    print(f"\n===== AE {label}：{rep['n_rows']} 列 =====")
    print("條件負對數似然：" + "、".join(f"{k} {v:.3f}" for k, v in rep["cond_nll"].items()))
    for name, c in {**rep["comparisons"], **rep["secondary"]}.items():
        cc = c["cond"]
        print(f"{name}：差 {cc['diff']:+.3f} [{cc['diff_ci'][0]:+.3f}, {cc['diff_ci'][1]:+.3f}]；相對 {cc['rel'] * 100:+.1f}% [{cc['rel_ci'][0] * 100:+.1f}, {cc['rel_ci'][1] * 100:+.1f}] → {c['verdict']['verdict']}；sd {cc['sd_diff']:.3f}")
    if "interpretation" in rep["comparisons"]["HE1_AE_vs_Mfull"]:
        print("解讀：" + rep["comparisons"]["HE1_AE_vs_Mfull"]["interpretation"]["text"])
    es = rep["edit_stats"]
    print("修改率（有修改的列／適用列）：" + "、".join(f"{s} {es[s]['edit_rate']:.1%}" for s in STAGES5) + f"；任一階段 {es['any_stage']['rate']:.1%}")
    print("KL(M_full ‖ AE)：" + "、".join(f"{s} {v['mean']:.4f}" for s, v in es["kl_from_Mfull"].items()))
    print(f"無效：{json.dumps(fa.jf(rep['invalid']), ensure_ascii=False)}")


def print_sonnet_summary(rep: dict[str, Any]) -> None:
    print(f"\n===== Sonnet 跨模型一致性：{rep['n_rows']} 列 =====")
    print("條件負對數似然：" + "、".join(f"{k} {v:.3f}" for k, v in rep["cond_nll"].items()))
    for name, c in {**rep["comparisons"], **rep["haiku_replication_same_rows"]}.items():
        cc = c["cond"]
        lab = c.get("equivalence", {}).get("label", "")
        print(f"{name}：相對 {cc['rel'] * 100:+.1f}% [{cc['rel_ci'][0] * 100:+.1f}, {cc['rel_ci'][1] * 100:+.1f}] → {c['verdict']['verdict']} {lab}")
    print(f"一致性標籤：{rep['consistency_labels']}；與 Haiku 同號：{rep['same_sign_as_haiku']}")


if __name__ == "__main__":
    sys.exit(main())

"""記憶池（memory bank）：每個真實月份一池候選記憶，由 f(x) 依人格組合成個人的逐月記憶。

- 記憶池綁在真實月份上（data/memory_bank/<bank_id>/），與人格無關，可重複使用；
  給定任一時點（時光機），取該時點之前 N 個月、每月一則。
- f(x)：先依年齡、勞動狀態、角色、縣市篩選適用的記憶，再以
  權重 = 顯著程度 × 金融在意程度（決定金融／一般）× 資訊接觸頻率（決定公共／個人）抽一則，種子固定可重現。
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from llm import load_prompt
from personas.narrative import CARD_FIELDS, display_fields

from .generate import EVENTS, KNOWLEDGE_CUTOFF, _run

ROOT = Path(__file__).resolve().parents[2]
BANK_DIR = ROOT / "data" / "memory_bank"
ROLES = (
    "學生", "受僱上班族", "自營或家族事業", "務農", "退休", "家管", "求職中", "家有未成年子女",
    "照顧長輩或病人", "有房貸", "租屋", "有投資股票或基金", "有商業保險", "有車或機車",
)
LABOR = ("就業", "失業", "非勞動力")

ROLES_SCHEMA = {
    "type": "object",
    "properties": {"roles": {"type": "array", "items": {"type": "string", "enum": list(ROLES)}}},
    "required": ["roles"],
    "additionalProperties": False,
}
BANK_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": ["financial", "general"]},
                    "scope": {"type": "string", "enum": ["public", "personal"]},
                    "text": {"type": "string"},
                    "audience": {
                        "type": "object",
                        "properties": {
                            "age_min": {"type": "integer"},
                            "age_max": {"type": "integer"},
                            "labor_status": {"type": "array", "items": {"type": "string", "enum": list(LABOR)}},
                            "roles": {"type": "array", "items": {"type": "string", "enum": list(ROLES)}},
                            "regions": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["age_min", "age_max", "labor_status", "roles", "regions"],
                        "additionalProperties": False,
                    },
                    "salience": {"type": "integer"},
                },
                "required": ["kind", "scope", "text", "audience", "salience"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}


def _anchors(month: str) -> list[dict[str, str]]:
    events = yaml.safe_load(EVENTS.read_text(encoding="utf-8"))
    return [{"date": str(e["date"]), "title": e["title"], "facts": " ".join(str(e["facts"]).split())}
            for e in events if str(e["date"])[:7] == month]


# 每個月分批生成，每批聚焦一類人，讓記憶池涵蓋各種生活處境；第 0 批專寫公共事件（截止日後略過）
PUBLIC_FOCUS = "這個月的公共事件（政策、物價與市場、天災、重大社會新聞），從不同族群的感受分別描述"
PERSONAL_FOCI = (
    "學生與剛出社會的年輕人",
    "各種產業與職位的受僱上班族",
    "自營、家族事業、攤商與務農的人",
    "退休族與長輩",
    "家庭生活：家有小孩、照顧長輩或病人、家管",
    "各種財務處境：有房貸、租屋、有負債、有投資或完全沒投資、求職中或收入不穩",
)


def generate_bank(months: Sequence[str], *, model: str | None = None, public_count: int = 25, personal_count: int = 30,
                  cutoff: str = KNOWLEDGE_CUTOFF, cache: Path | None = None):
    """回傳 ({month: [items]}, 問題, usage)；每月 = 公共一批 + 個人六批。"""
    prompt = load_prompt("memory/bank")
    items, wanted = {}, {}
    for month in months:
        batches = ([(PUBLIC_FOCUS, public_count, 0)] if month <= cutoff else []) + [(f, 0, personal_count) for f in PERSONAL_FOCI]
        for idx, (focus, n_public, n_personal) in enumerate(batches):
            key = f"{month}_{idx}"
            wanted[key] = (n_public, n_personal, month)
            rp = prompt.render(knowledge_cutoff=cutoff, roles=ROLES, month=month, focus=focus, public_count=n_public,
                               personal_count=n_personal, anchors=_anchors(month) if n_public else [])
            items[key] = (rp.system, rp.user)

    def check(key: str, data: dict) -> list[str]:
        n_public, n_personal, month = wanted[key]
        issues = []
        pub = sum(i["scope"] == "public" for i in data["items"])
        per = len(data["items"]) - pub
        if month > cutoff and pub:
            issues.append(f"截止日後有 {pub} 則公共記憶")
        # 公共記憶不設下限：模型對接近知識截止日的月份沒把握時寧可少寫，不要編造
        if per < 0.7 * n_personal:
            issues.append(f"數量不足：public {pub}、personal {per}")
        if any(not 1 <= i["salience"] <= 3 or i["audience"]["age_min"] > i["audience"]["age_max"] for i in data["items"]):
            issues.append("salience 或年齡範圍不合法")
        return issues

    # Sonnet 會自動走 batch
    done, problems, usage = _run(items, BANK_SCHEMA, check, max_tokens=16000, cache=cache, model=model)
    by_month: dict[str, list[dict]] = {}
    for key in sorted(done):
        by_month.setdefault(wanted[key][2], []).extend(done[key]["items"])
    return by_month, problems, usage


def generate_roles(personas: Sequence[Mapping[str, Any]], cache: Path | None = None):
    prompt = load_prompt("memory/roles")
    items = {}
    for p in personas:
        card = [(label, p["narrative"][key]) for key, label in CARD_FIELDS.items() if p["narrative"].get(key)]
        rp = prompt.render(roles=ROLES, persona=display_fields(p), narrative=p["narrative"], card=card)
        items[p["persona_id"]] = (rp.system, rp.user)
    return _run(items, ROLES_SCHEMA, lambda pid, d: [], max_tokens=2000, cache=cache)


def freeze_bank(bank_id: str, months: dict[str, list[dict]], manifest: dict[str, Any], base_dir: Path = BANK_DIR) -> Path:
    """凍結記憶池；只能追加新月份，已凍結的月份內容不能改（重複利用的前提）。"""
    out = base_dir / bank_id
    existing = load_bank(bank_id, base_dir) if out.exists() else {}
    overlap = sorted(set(existing) & set(months))
    if overlap:
        raise FileExistsError(f"{bank_id} 已有這些月份，不能覆寫：{overlap}")
    merged = existing | months
    out.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps({"month": m, "items": merged[m]}, ensure_ascii=False, sort_keys=True) + "\n" for m in sorted(merged))
    (out / "bank.jsonl").write_text(text, encoding="utf-8", newline="\n")
    previous = json.loads((out / "manifest.json").read_text(encoding="utf-8")).get("batches", []) if existing else []
    batch = {**manifest, "months": sorted(months)}
    meta = {"bank_id": bank_id, "months": sorted(merged), "sha256": hashlib.sha256(text.encode()).hexdigest(),
            "batches": previous + [batch]}
    (out / "manifest.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return out


def bank_requires_all_roles(bank_id: str, base_dir: Path = BANK_DIR) -> bool:
    """bank-v2 起的記憶池以 roles_match=all 凍結：roles 是記憶成立必須具備的所有角色。"""
    meta = json.loads((base_dir / bank_id / "manifest.json").read_text(encoding="utf-8"))
    return all(b.get("roles_match") == "all" for b in meta.get("batches", []))


def load_bank(bank_id: str, base_dir: Path = BANK_DIR) -> dict[str, list[dict]]:
    folder = base_dir / bank_id
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    text = (folder / "bank.jsonl").read_text(encoding="utf-8").replace("\r\n", "\n")
    if hashlib.sha256(text.encode()).hexdigest() != meta["sha256"]:
        raise ValueError(f"記憶池 {bank_id} 內容與 manifest 不符")
    return {row["month"]: row["items"] for row in map(json.loads, text.splitlines()) if row}


def eligible(item: Mapping[str, Any], persona: Mapping[str, Any], roles: set[str], require_all_roles: bool = False) -> bool:
    """require_all_roles：bank-v2 起 roles 表示「記憶成立必須具備的所有角色」，要全部符合；v1 只要符合其一。"""
    aud = item["audience"]
    if not aud["age_min"] <= persona["age"] <= aud["age_max"]:
        return False
    if aud["labor_status"] and persona["labor_status"] not in aud["labor_status"]:
        return False
    needed = set(aud["roles"])
    if needed and not (needed <= roles if require_all_roles else roles & needed):
        return False
    return not aud["regions"] or persona["county"] in aud["regions"]


def select(persona: Mapping[str, Any], traits: Mapping[str, Any], roles: set[str], bank: Mapping[str, list[dict]],
           months: Sequence[str], rate: float = 1.5, cap: int = 4, seed: int = 0,
           require_all_roles: bool = False) -> list[dict[str, str]]:
    """f(x)：每則適用的記憶各自以機率 p_i = rate × w_i / Σw 被記得，所以每月件數不固定（可能 0、1、2…，上限 cap）。

    w_i = 顯著程度 × 金融權重（金融在意程度百分等級 / 50；一般記憶用 2 − 該值）× 公共權重（資訊接觸百分等級 / 50）。
    """
    fin = traits["financial_attention"] / 50.0  # 百分等級 50 → 權重 1
    pub = traits["information_exposure"] / 50.0
    out = []
    for month in months:
        pool = [i for i in bank.get(month, []) if eligible(i, persona, roles, require_all_roles)]
        if not pool:
            continue
        w = np.array([i["salience"] * (fin if i["kind"] == "financial" else 2.0 - fin) * (pub if i["scope"] == "public" else 1.0)
                      for i in pool], dtype=float)
        w = np.clip(w, 1e-6, None)
        p = np.clip(rate * w / w.sum(), 0.0, 1.0)
        key = int(hashlib.sha256(f"{seed}|{persona['persona_id']}|{month}".encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(key)
        picked = [i for i, keep in zip(pool, rng.random(len(pool)) < p) if keep]
        if len(picked) > cap:
            picked = [picked[j] for j in sorted(rng.choice(len(picked), cap, replace=False))]
        out.extend({"month": month, "text": i["text"], "kind": i["kind"], "scope": i["scope"]} for i in picked)
    return out

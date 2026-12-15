"""持有狀態層：保險、儲蓄這類「有或沒有」的穩定事實，改用抽樣決定，不讓人格敘事自由發揮。

人格敘事 v2 規定每個人都要寫保險、儲蓄欄位，模型就替多數人編出一張保單（55 歲以上的敘事只有 12% 寫沒有商業保險，
真實是 44%）。這一層分兩步：
1. 由 LLM 估計每個人口格子（年齡 × 性別 × 教育 × 就業）的持有率（f(x) by LLM，問的是格子層級的統計，不看個人敘事）；
2. 依格子持有率替每位人格抽樣；同一格子裡，對金錢越在意（特質層 financial_attention）的人越可能持有（高斯 copula）。
抽到的結果放進受訪者提示（和敘事不一致時以這裡為準），也取代記憶池用的「有商業保險」角色。
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from statistics import NormalDist
from typing import Any

from llm import get_settings, load_prompt

from .generate import _run

HOLDINGS = ("commercial_insurance", "reimbursement_medical", "savings_or_property")
HOLDINGS_SCHEMA = {
    "type": "object",
    "properties": {"rationale": {"type": "string"}, **{h: {"type": "integer"} for h in HOLDINGS}},
    "required": ["rationale", *HOLDINGS],
    "additionalProperties": False,
}
AGE_BANDS = [(lo, lo + 4) for lo in range(20, 85, 5)] + [(85, 200)]
EDUCATION = {"國小畢以下": "國中以下", "國中畢": "國中以下", "高中畢": "高中職",
             "專畢": "大專以上", "大畢": "大專以上", "碩畢": "大專以上", "博畢": "大專以上"}
INSURANCE_ROLE = "有商業保險"  # 記憶池角色層（roles-v1）裡對應的角色
_NORMAL = NormalDist()


def age_band(age: int) -> str:
    lo, hi = next((lo, hi) for lo, hi in AGE_BANDS if lo <= age <= hi)
    return f"{lo} 歲以上" if hi >= 200 else f"{lo}-{hi} 歲"


def cell_of(persona: Mapping[str, Any]) -> dict[str, str]:
    return {"age": age_band(persona["age"]), "sex": persona["sex"], "education": EDUCATION[persona["education"]],
            "labor": "有工作" if persona["labor_status"] == "就業" else "沒有工作"}


def cell_key(cell: Mapping[str, str]) -> str:
    return "|".join(cell[k] for k in ("age", "sex", "education", "labor"))


def estimate_cells(cells: Sequence[Mapping[str, str]], reps: int = 3, effort: str = "high", cache: Path | None = None,
                   model: str | None = None) -> tuple[dict[str, dict[str, float]], dict[str, str], dict[str, int]]:
    """每個格子問 reps 次，取持有率（0–1）的平均。回傳 (格子 → 持有率, 仍失敗的格子, usage)。"""
    prompt = load_prompt("memory/holdings")
    items = {}
    for cell in cells:
        rp = prompt.render(cell=cell)
        for r in range(reps):
            items[f"{cell_key(cell)}#{r}"] = (rp.system, rp.user + ("" if r == 0 else f"\n（第 {r + 1} 次估計）"))

    def check(_id: str, data: dict) -> list[str]:
        issues = [f"{h} 超出 0–100" for h in HOLDINGS if not 0 <= data[h] <= 100]
        if data["reimbursement_medical"] > data["commercial_insurance"]:
            issues.append("實支實付不能高於商業保險")
        return issues

    settings = replace(get_settings(), anthropic_effort=effort)
    done, problems, usage = _run(items, HOLDINGS_SCHEMA, check, max_tokens=4000, cache=cache, model=model, settings=settings)
    rates: dict[str, dict[str, float]] = {}
    for cell in cells:
        key = cell_key(cell)
        got = [done[k] for k in done if k.split("#")[0] == key]
        if got:
            rates[key] = {h: sum(g[h] for g in got) / len(got) / 100 for h in HOLDINGS}
    failed = {cell_key(c): "沒有合格的估計" for c in cells if cell_key(c) not in rates}
    return rates, failed | {k: v for k, v in problems.items() if k.split("#")[0] in failed}, usage


def _uniform(persona_id: str, name: str, seed: int) -> float:
    h = hashlib.sha256(f"{seed}:{persona_id}:{name}".encode()).digest()
    return (int.from_bytes(h[:8], "big") + 0.5) / 2 ** 64


def _latent(persona_id: str, name: str, attention_pct: float, rho: float, seed: int) -> float:
    """高斯 copula：對金錢的在意程度（百分等級）與獨立雜訊混合後的分位數（0–1）。"""
    z_att = _NORMAL.inv_cdf(min(max(attention_pct / 100, 0.005), 0.995))
    z = rho * z_att + math.sqrt(1 - rho ** 2) * _NORMAL.inv_cdf(_uniform(persona_id, name, seed))
    return _NORMAL.cdf(z)


def sample_holdings(personas: Sequence[Mapping[str, Any]], rates: Mapping[str, Mapping[str, float]],
                    traits: Mapping[str, Mapping[str, Any]], rho: float = 0.4, seed: int = 0) -> dict[str, dict[str, Any]]:
    """依格子持有率替每位人格抽樣。實支實付以「有商業保險」為前提（條件機率＝實支實付率 ÷ 商業保險率）。"""
    out = {}
    for p in personas:
        pid, key = p["persona_id"], cell_key(cell_of(p))
        r = rates[key]
        att = traits[pid]["financial_attention"]
        has_ins = _latent(pid, "commercial_insurance", att, rho, seed) > 1 - r["commercial_insurance"]
        p_reimb = min(1.0, r["reimbursement_medical"] / r["commercial_insurance"]) if r["commercial_insurance"] > 0 else 0.0
        has_reimb = has_ins and _latent(pid, "reimbursement_medical", att, rho, seed) > 1 - p_reimb
        has_savings = _latent(pid, "savings_or_property", att, rho, seed) > 1 - r["savings_or_property"]
        out[pid] = {"cell": key, "commercial_insurance": has_ins, "reimbursement_medical": has_reimb,
                    "savings_or_property": has_savings}
    return out


def memory_roles(roles: set[str], holding: Mapping[str, Any]) -> set[str]:
    """記憶池抽樣用的角色：「有商業保險」改由持有狀態層決定，其他角色沿用。"""
    return (roles - {INSURANCE_ROLE}) | ({INSURANCE_ROLE} if holding["commercial_insurance"] else set())

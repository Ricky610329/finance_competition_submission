"""行業層（生活經驗層用）：依人格的職業與生活描述，歸到主計總處行業大類。只分類就業中的人；其他人歸「沒有工作」。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from llm import get_settings, load_prompt
from memory.generate import _run

# 代碼 → 名稱；代碼和 data/lived/ 的行業 series 對應（見 configs/lived_rules.yaml）
INDUSTRIES = {
    "agriculture": "農林漁牧業",
    "electronics": "製造業：電子零組件、半導體、電腦與光學產品",
    "manufacturing_other": "製造業：其他（金屬、機械、紡織、食品、塑化等）",
    "construction": "營建工程業",
    "wholesale_retail": "批發及零售業",
    "accommodation_food": "住宿及餐飲業",
    "transport_storage": "運輸及倉儲業（含物流、外送、司機）",
    "info_comm": "出版影音及資通訊業（軟體、電信、媒體）",
    "finance_insurance": "金融及保險業",
    "real_estate": "不動產業（仲介、物業管理）",
    "professional": "專業、科學及技術服務業（會計、法律、設計、顧問、研發）",
    "support_services": "支援服務業（保全、清潔、人力派遣、旅行社）",
    "public_admin": "公共行政及國防（公務員、軍人）",
    "education": "教育業（學校、補習班）",
    "health_social": "醫療保健及社會工作服務業（醫院、診所、長照）",
    "arts_recreation": "藝術、娛樂及休閒服務業",
    "other_services": "其他服務業（美髮、修理、宗教團體等）",
}
NOT_EMPLOYED = "not_employed"
EMPLOYED = "就業"


def schema() -> dict:
    return {"type": "object", "additionalProperties": False, "required": ["industry"],
            "properties": {"industry": {"type": "string", "enum": list(INDUSTRIES)}}}


def classify(personas: Sequence[Mapping[str, Any]], cache: Path | None = None, effort: str = "low"):
    """回傳 (records, problems, usage)：records[persona_id] = {"industry": 代碼}。"""
    prompt = load_prompt("memory/industry")
    items = {}
    for p in personas:
        if p["labor_status"] != EMPLOYED:
            continue
        n = p["narrative"]
        rp = prompt.render(industries=list(INDUSTRIES.items()), persona=p, occupation=n.get("occupation", ""),
                           narrative=n.get("narrative", ""))
        items[p["persona_id"]] = (rp.system, rp.user)
    done, problems, usage = _run(items, schema(), lambda _pid, _data: [], cache=cache, max_tokens=2000,
                                 settings=replace(get_settings(), anthropic_effort=effort))
    records = {p["persona_id"]: {"industry": done[p["persona_id"]]["industry"]} if p["persona_id"] in done
               else {"industry": NOT_EMPLOYED} for p in personas if p["persona_id"] in done or p["labor_status"] != EMPLOYED}
    return records, problems, usage

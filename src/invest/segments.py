"""投資客群與代理人挑選。

configs/invest/segments.yaml 的每一群有：
- filter：篩選條件（人格欄位：age、labor_status、資訊來源關鍵字；生活知識層：investing、income）
- design、design_biases：設計邏輯與設計假設的偏誤，只在設定與文件，**不放進 prompt**
- agent：代理人看得到的投資設定
- mock：MockAgent 的參數

代理人的卡片 = 人格基本資料＋生活描述的相關欄位＋生活知識＋該群的投資設定。
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from memory.life import life_lines
from personas.narrative import CARD_FIELDS, display_fields

from . import CONFIGS

# 卡片用到的人格敘事欄位：投資理財由客群設定取代；保險、負債由生活知識層取代
CARD_NARRATIVE = ("occupation", "household", "daily_life", "information_sources", "savings_spending", "values_social")
# 只寫在設定與文件，絕不能送進 prompt 的欄位
PRIVATE_KEYS = ("design", "design_biases", "mock", "filter")


@dataclass(frozen=True)
class Segment:
    id: str
    name: str
    filter: Mapping[str, Any]
    design: Mapping[str, str]
    design_biases: tuple[str, ...]
    agent: Mapping[str, Any]
    mock: Mapping[str, float]


@dataclass(frozen=True)
class AgentSpec:
    agent_id: str
    persona_id: str
    segment: str
    rep: int
    card: Mapping[str, Any]  # 給 prompt 的人格卡（基本資料、生活描述、生活知識）
    setup: Mapping[str, Any]  # 給 prompt 的投資設定
    mock: Mapping[str, float] = field(default_factory=dict)


def load_segments(name_or_path: str = "segments") -> tuple[dict[str, Any], list[Segment]]:
    path = Path(name_or_path)
    if not path.suffix:
        path = CONFIGS / f"{name_or_path}.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    segments = []
    for s in raw["segments"]:
        segments.append(Segment(id=s["id"], name=s["name"], filter=s.get("filter") or {}, design=s.get("design") or {},
                                design_biases=tuple(s.get("design_biases") or ()), agent=s["agent"], mock=s.get("mock") or {}))
    if len({s.id for s in segments}) != len(segments):
        raise ValueError("客群 id 重複")
    meta = {k: v for k, v in raw.items() if k != "segments"}
    return meta, segments


def matches(persona: Mapping[str, Any], life: Mapping[str, Any], flt: Mapping[str, Any]) -> bool:
    if "age" in flt:
        lo, hi = flt["age"]
        if not lo <= persona["age"] <= hi:
            return False
    if "labor_status" in flt and persona["labor_status"] not in flt["labor_status"]:
        return False
    if "investing" in flt and bool(life.get("investing")) != bool(flt["investing"]):
        return False
    if "income" in flt and life.get("income") not in flt["income"]:
        return False
    if "info_keywords" in flt:
        text = persona.get("narrative", {}).get("information_sources", "")
        if not any(k in text for k in flt["info_keywords"]):
            return False
    return True


def select(segments: Sequence[Segment], personas: Sequence[Mapping[str, Any]], life: Mapping[str, Mapping[str, Any]],
           per_segment: int, seed: int) -> list[tuple[Segment, Mapping[str, Any]]]:
    """依清單順序，每群從符合條件的人格中固定種子抽 per_segment 位；挑過的人不再給後面的客群。"""
    taken: set[str] = set()
    out = []
    for seg in segments:
        pool = sorted((p for p in personas if p["persona_id"] not in taken and matches(p, life[p["persona_id"]], seg.filter)),
                      key=lambda p: p["persona_id"])
        if len(pool) < per_segment:
            raise ValueError(f"客群 {seg.id} 只有 {len(pool)} 位符合條件，需要 {per_segment} 位")
        picked = random.Random(f"{seed}-{seg.id}").sample(pool, per_segment)
        for p in sorted(picked, key=lambda p: p["persona_id"]):
            taken.add(p["persona_id"])
            out.append((seg, p))
    return out


def card(persona: Mapping[str, Any], life: Mapping[str, Any]) -> dict[str, Any]:
    p = display_fields(persona)
    narrative = persona.get("narrative", {})
    return {
        "basics": [("年齡", f"{p['age']} 歲"), ("性別", p["sex"]), ("教育程度", p["education"]), ("婚姻", p["marital"]),
                   ("居住地", p["county"])],
        "life_desc": [(CARD_FIELDS[k], narrative[k]) for k in CARD_NARRATIVE if narrative.get(k)],
        "life_facts": life_lines(life),
    }


def setup(seg: Segment) -> dict[str, Any]:
    """代理人看得到的投資設定（不含設計假設與偏誤）。"""
    a = seg.agent
    return {
        "capital": int(a["capital"]),
        "start_holdings": dict(a.get("start_holdings") or {}),
        "experience": a.get("experience", ""),
        "knowledge": a.get("knowledge", ""),
        "risk": a.get("risk", ""),
        "goal": a.get("goal", ""),
        "info_sources": a.get("info_sources", ""),
        "tendency": a.get("tendency", ""),  # 只有 SimConfig.tendencies 時才放進 prompt
        "channels": list(a.get("channels") or ["news"]),
        "inflow": dict(a.get("inflow") or {"amount": 0, "every": 20}),
    }


def build_agents(personas: Sequence[Mapping[str, Any]], life: Mapping[str, Mapping[str, Any]], segments: Sequence[Segment],
                 per_segment: int, seed: int, reps: int = 1) -> list[AgentSpec]:
    """挑代理人並組卡片；重複次數（reps）是同一位代理人的獨立帳本，不是更多投資人。"""
    out = []
    for seg, p in select(segments, personas, life, per_segment, seed):
        for rep in range(reps):
            out.append(AgentSpec(agent_id=f"{p['persona_id']}-r{rep}", persona_id=p["persona_id"], segment=seg.id, rep=rep,
                                 card=card(p, life[p["persona_id"]]), setup=setup(seg), mock=dict(seg.mock)))
    return out

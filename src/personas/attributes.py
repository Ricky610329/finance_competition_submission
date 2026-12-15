"""生活屬性：先由 LLM 估計每個人口格子的條件分布，再依分布替每位人格抽樣（種子固定）。

目的：逐人生成敘事時，模型會替每個人寫出該族群「最典型」的樣子（例如長輩都不上網），
整體就把族群差異誇大。把「分布知識」與「寫個人敘事」拆開，同一格子內的人才會有真實的差異。
屬性刻意不用與外部指標相同的題目，避免直接把驗證答案塞進人格。
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from llm import load_prompt
from memory.generate import _run

# 屬性的題目與選項是 schema（給 LLM 估計分布與抽樣用），不是內容
ATTRIBUTES: dict[str, dict[str, Any]] = {
    "smartphone_use": {"question": "智慧型手機與網路的使用程度",
                       "options": ["幾乎整天都在用", "每天會用一陣子", "偶爾才用", "完全不用"]},
    "chronic_conditions": {"question": "需要長期看診或吃藥的慢性病",
                           "options": ["沒有", "一種", "兩種以上"]},
    "daily_activity": {"question": "日常活動（走路、做家事、出門辦事）是否因身體狀況受限",
                       "options": ["完全不受限", "有點受限", "相當受限"]},
    "main_news_source": {"question": "最主要的新聞來源",
                         "options": ["電視", "網路新聞或入口網站", "LINE 群組或親友轉傳", "YouTube 或社群媒體", "報紙或廣播", "幾乎不看新聞"]},
}
AGE_BANDS = (("20-29", 20, 29), ("30-39", 30, 39), ("40-49", 40, 49), ("50-59", 50, 59), ("60-69", 60, 69),
             ("70-79", 70, 79), ("80 歲以上", 80, 200))
EDU_BANDS = {"國中以下": ("國小畢以下", "國中畢"), "高中職": ("高中畢",), "大專以上": ("專畢", "大畢", "碩畢", "博畢")}

SCHEMA = {
    "type": "object",
    "properties": {
        key: {"type": "object", "properties": {o: {"type": "integer"} for o in a["options"]},
              "required": a["options"], "additionalProperties": False}
        for key, a in ATTRIBUTES.items()
    },
    "required": list(ATTRIBUTES),
    "additionalProperties": False,
}


def cell_of(persona: Mapping[str, Any]) -> str:
    age = next(label for label, lo, hi in AGE_BANDS if lo <= persona["age"] <= hi)
    edu = next(label for label, values in EDU_BANDS.items() if persona["education"] in values)
    return f"{persona['sex']}|{age}|{edu}"


def cells() -> list[dict[str, str]]:
    return [{"key": f"{sex}|{age}|{edu}", "sex": sex, "age_label": f"{age} 歲" if "以上" not in age else age, "edu_label": edu}
            for sex in ("男", "女") for age, _, _ in AGE_BANDS for edu in EDU_BANDS]


def elicit(model: str | None = None, cache=None):
    """回傳 ({cell_key: {attribute: {option: pct}}}, 問題, usage)。"""
    prompt = load_prompt("persona/attributes")
    items, keys = {}, {}
    for i, cell in enumerate(cells()):
        rp = prompt.render(attributes=ATTRIBUTES, cell=cell)
        items[f"C{i:03d}"] = (rp.system, rp.user)
        keys[f"C{i:03d}"] = cell["key"]

    def check(_cid: str, data: dict) -> list[str]:
        return [f"{k} 加總 {sum(v.values())}" for k, v in data.items() if not 90 <= sum(v.values()) <= 110]

    done, problems, usage = _run(items, SCHEMA, check, max_tokens=4000, cache=cache, model=model)
    return {keys[cid]: data for cid, data in done.items()}, problems, usage


def sample(personas: Sequence[Mapping[str, Any]], dists: Mapping[str, Mapping[str, Mapping[str, float]]], seed: int = 0) -> dict[str, dict[str, str]]:
    """依各人所屬格子的條件分布抽屬性；種子由 (seed, persona_id, 屬性) 決定，可重現。"""
    out = {}
    for p in personas:
        dist = dists[cell_of(p)]
        attrs = {}
        for key, attr in ATTRIBUTES.items():
            probs = np.array([max(float(dist[key][o]), 0.0) for o in attr["options"]])
            rng = np.random.default_rng(int(hashlib.sha256(f"{seed}|{p['persona_id']}|{key}".encode()).hexdigest()[:8], 16))
            attrs[key] = attr["options"][int(rng.choice(len(probs), p=probs / probs.sum()))]
        out[p["persona_id"]] = attrs
    return out

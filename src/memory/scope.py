"""知識範圍參照（docs/knowledge-scope.md）：依教育程度與出生年，給 AI「這個人在學校學過與沒學過的內容」。

內容在 data/knowledge/education_scope_prompt-<版本>.json（由 education_scope.yaml 改寫並人工審查）；沒有對應格子的人不給。
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
KNOWLEDGE_DIR = ROOT / "data" / "knowledge"
REFERENCE_YEAR = 2026  # 人格的年齡以 2026 年計


@lru_cache(maxsize=None)
def load_scope(version: str) -> tuple[dict, ...]:
    return tuple(json.loads((KNOWLEDGE_DIR / f"education_scope_prompt-{version}.json").read_text(encoding="utf-8"))["cells"])


def scope_lines(persona: Mapping[str, Any], cells) -> list[str]:
    born = REFERENCE_YEAR - int(persona["age"])
    for c in cells:
        if c["level"] == persona["education"] and c["born"][0] <= born <= c["born"][1]:
            return list(c["lines"])
    return []

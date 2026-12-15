"""依領域路由：決定每個指標用哪一組施測設定（模型、推理檔位、資料層、示範蒸餾）。設定在 configs/routing.yaml。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from memory.bank import load_bank

from .indicators import ROOT, Indicator
from .runner import BANK_MONTHS, RunConfig, _months_before

ROUTING = ROOT / "configs" / "routing.yaml"


def route(ind: Indicator, path: Path = ROUTING) -> dict[str, Any]:
    """回傳這個指標的 RunConfig 欄位。"""
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    fields = dict(raw.get("default") or {})
    monthly = raw.get("monthly") or {}
    if monthly and len(ind.period) == 7:
        bank = load_bank(monthly["memory_layer"])
        if all(m in bank for m in _months_before(ind.period, monthly.get("memory_months") or BANK_MONTHS)):
            fields |= monthly
    fields |= (raw.get("domains") or {}).get(ind.domain) or {}
    fields |= (raw.get("indicators") or {}).get(ind.id) or {}
    return fields


def config_for(ind: Indicator, persona_set: str, n: int | None = None, path: Path = ROUTING) -> RunConfig:
    return RunConfig(indicator=ind.id, persona_set=persona_set, n=n, **route(ind, path))

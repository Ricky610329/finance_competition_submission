"""生活經驗層（docs/lived-experience.md）：把真實的月資料轉成這個人會經歷到的事。

- 規則：configs/lived_rules.yaml（資料 → 等級的門檻，施測前定好）。
- 資料：data/lived/monthly.csv（series, month, value, unit, released）與 taiex_daily.csv（date, close）。
- 說法：data/lived/phrases-<版本>.json，每個（項目、等級）三種說法，依人格種子抽一個。
- 只用「發布日 ≤ 調查開始前一天」的資料；股價用那天以前最後一個收盤。
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Mapping
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
RULES = ROOT / "configs" / "lived_rules.yaml"
LIVED_DIR = ROOT / "data" / "lived"
INDUSTRY_LAYER = "industry-v1"


@lru_cache(maxsize=None)
def load_rules() -> dict:
    return yaml.safe_load(RULES.read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def load_phrases(version: str) -> dict[str, dict[str, list[str]]]:
    return json.loads((LIVED_DIR / f"phrases-{version}.json").read_text(encoding="utf-8"))["phrases"]


@lru_cache(maxsize=None)
def load_monthly(path: Path = LIVED_DIR / "monthly.csv") -> dict[str, dict[str, tuple[float, str]]]:
    """series → month → (value, released)。"""
    out: dict[str, dict[str, tuple[float, str]]] = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["value"] not in ("", None):
                out.setdefault(row["series"], {})[row["month"]] = (float(row["value"]), row["released"])
    return out


@lru_cache(maxsize=None)
def load_taiex(path: Path = LIVED_DIR / "taiex_daily.csv") -> tuple[tuple[str, float], ...]:
    with path.open(encoding="utf-8", newline="") as f:
        return tuple(sorted((r["date"], float(r["close"])) for r in csv.DictReader(f)))


def _shift_month(month: str, k: int) -> str:
    y, m = map(int, month.split("-"))
    i = y * 12 + m - 1 + k
    return f"{i // 12:04d}-{i % 12 + 1:02d}"


def latest_known(series: Mapping[str, tuple[float, str]], cutoff: str) -> str | None:
    """發布日 ≤ cutoff 的最新月份。"""
    known = [m for m, (_, released) in series.items() if released and released <= cutoff]
    return max(known) if known else None


def _close_before(taiex: tuple[tuple[str, float], ...], day: str) -> float | None:
    """day（含）以前最後一個收盤。"""
    prior = [c for d, c in taiex if d <= day]
    return prior[-1] if prior else None


def measure(item: Mapping[str, Any], names: list[str], cutoff: str, monthly=None, taiex=None) -> float | None:
    """依項目的 measure 算出數值；資料不足時回 None。"""
    kind = item["measure"]
    if kind == "taiex_1m":
        taiex = taiex if taiex is not None else load_taiex()
        end = date.fromisoformat(cutoff)
        now, before = _close_before(taiex, cutoff), _close_before(taiex, (end - timedelta(days=30)).isoformat())
        return None if now is None or before is None else 100.0 * (now / before - 1.0)
    monthly = monthly if monthly is not None else load_monthly()
    values = []
    for name in names:
        series = monthly.get(name)
        if not series:
            return None
        m = latest_known(series, cutoff)
        if m is None:
            return None
        v = series[m][0]
        if kind in ("yoy", "level"):
            values.append(v)
            continue
        prev = series.get(_shift_month(m, -12))
        if prev is None:
            return None
        values.append(v - prev[0] if kind == "diff12" else 100.0 * (v / prev[0] - 1.0) if prev[0] else None)
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def level_of(levels: list[list[Any]], x: float) -> str | None:
    """門檻由小到大；x 小於第一個上限就是第一級；上限為 null 的是最後一級。等級名稱為 null 代表「不提」。"""
    for upper, name in levels:
        if upper is None or x < upper:
            return name
    return None


def _eligible(item: Mapping[str, Any], persona: Mapping[str, Any], life: Mapping[str, Any], industry: str) -> bool:
    who = item["who"]
    if who == "all":
        return True
    if who == "employed":
        return industry not in ("", "not_employed") and (not item.get("industries") or industry in item["industries"])
    return {"vehicle": life.get("vehicle") is True, "renter": life.get("home_owner") is False,
            "investing": life.get("investing") is True, "mortgage": life.get("mortgage") is True}.get(who, False)


def _pick(phrases: list[str], persona_id: str, key: str, period: str, seed: int) -> str:
    h = hashlib.sha256(f"{seed}:{persona_id}:{key}:{period}".encode()).digest()
    return phrases[int.from_bytes(h[:8], "big") % len(phrases)]


def lived_lines(persona: Mapping[str, Any], life: Mapping[str, Any] | None, industry: str, period: str,
                rules: Mapping[str, Any] | None = None, phrases: Mapping[str, Mapping[str, list[str]]] | None = None,
                monthly=None, taiex=None, seed: int = 0) -> list[str]:
    """這個人在調查月份 period 之前感受到的生活經驗（每項至多一句）。"""
    rules = rules or load_rules()
    phrases = phrases or load_phrases(rules["version"])
    cutoff = f"{period}-{int(rules['cutoff_day']):02d}"
    life = life or {}
    lines = []
    for key, item in rules["items"].items():
        if not _eligible(item, persona, life, industry):
            continue
        suffix = rules.get("industry_series", {}).get(industry, "")
        if any("{industry}" in s for s in item["series"]) and not suffix:
            continue
        names = [s.replace("{industry}", suffix) for s in item["series"]]
        x = measure(item, names, cutoff, monthly, taiex)
        if x is None:
            continue
        level = level_of(item["levels"], x)
        if level and level in phrases.get(key, {}):
            lines.append(_pick(phrases[key][level], persona["persona_id"], key, period, seed))
    return lines

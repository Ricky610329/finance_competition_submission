"""外部事件注入（記憶模組二的真實事件來源）：把 data/events/*.yaml 的真實事件，依每個人的資訊接觸程度放進「外部事件」。

- 事件檔格式見 data/events/README.md；選填 salience（1 小、2 中、3 全國大新聞，預設 2）。
- 規格字串：`recent_events_2026`（整個檔）、`life_events@us_reciprocal_tariffs_2025+taiex_record_and_crash_2024`（只放指定事件），
  或用逗號合併多個檔，例如 `life_events,recent_events_2026`。
- 時間窗：調查月份之前 months 個月起，到調查月份的 cutoff_day 日為止（CCI 每月 18–21 日電訪，所以預設 17 日）。
- 注意到的機率：salience 的基準 × √(資訊接觸百分等級 / 50)，以 persona_id 為種子，可重現。
- 區域事件只給該縣市的人；群體事件只給對應群體（年輕人、勞工）。
- 感知層（選用，data/events/perception/<名稱>.json，由 scripts/build_event_perception.py 產生）：
  - 注意到的機率改用「一般家庭會不會注意」（household_salience），事件的特別對象（例如投資人看股市新聞）再加一級。
  - 內文改成一般人接觸到的版本（沒有精確數字、有管道），每人依種子抽一個版本。
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
EVENTS_DIR = ROOT / "data" / "events"
PERCEPTION_DIR = EVENTS_DIR / "perception"
NOTICE_BASE = {1: 0.35, 2: 0.65, 3: 0.95}
CHANNELS = ("電視新聞", "手機新聞通知", "LINE 群組轉傳", "親友同事聊天")
# 事件特別會注意到的人 → 判斷條件（人格、生活知識層的紀錄；沒有生活知識層時只看人格欄位）
AUDIENCES = {
    "有投資股票或基金的人": lambda p, life: bool(life.get("investing")),
    "有房貸的人": lambda p, life: bool(life.get("mortgage")),
    "沒有自有住宅的人": lambda p, life: life.get("home_owner") is False,
    "有汽機車的人": lambda p, life: bool(life.get("vehicle")),
    "有未成年子女的家長": lambda p, life: bool(life.get("minor_children")),
    "上班族與勞工": lambda p, life: p["labor_status"] == "就業",
    "年輕人": lambda p, life: p["age"] < 35,
    "65 歲以上的長輩": lambda p, life: p["age"] >= 65,
}


@lru_cache(maxsize=None)
def load_events(name: str) -> tuple[dict, ...]:
    raw = yaml.safe_load((EVENTS_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
    items = raw["events"] if isinstance(raw, dict) and "events" in raw else raw
    return tuple(items)


@lru_cache(maxsize=None)
def load_perception(name: str) -> dict[str, dict]:
    """事件 id → {household_salience, audiences, versions: [{channel, text}]}。"""
    return json.loads((PERCEPTION_DIR / f"{name}.json").read_text(encoding="utf-8"))["events"]


def audiences_of(persona: Mapping[str, Any], life: Mapping[str, Any] | None) -> set[str]:
    return {a for a, test in AUDIENCES.items() if test(persona, life or {})}


def parse_spec(spec: str) -> tuple[str, tuple[str, ...]]:
    name, _, ids = spec.partition("@")
    return name, tuple(i for i in ids.split("+") if i)


def events_for(spec: str) -> list[dict]:
    if "," in spec:
        return [e for part in spec.split(",") for e in events_for(part)]
    name, ids = parse_spec(spec)
    events = list(load_events(name))
    if ids:
        missing = set(ids) - {e["id"] for e in events}
        if missing:
            raise ValueError(f"{name} 沒有事件 {sorted(missing)}")
        events = [e for e in events if e["id"] in ids]
    return events


def _month_index(ym: str) -> int:
    y, m = map(int, ym[:7].split("-"))
    return y * 12 + m - 1


def _groups_of(persona: Mapping[str, Any]) -> set[str]:
    out = set()
    if persona["age"] < 35:
        out.add("年輕人")
    if persona["labor_status"] == "就業":
        out.add("勞工")
    return out


def _uniform(persona_id: str, event_id: str, seed: int) -> float:
    h = hashlib.sha256(f"{seed}:{persona_id}:{event_id}".encode()).digest()
    return (int.from_bytes(h[:8], "big") + 0.5) / 2 ** 64


def select_events(persona: Mapping[str, Any], traits: Mapping[str, Any], events: list[dict], period: str,
                  months: int = 3, cutoff_day: int = 17, seed: int = 0, notice_all: bool = False,
                  perception: Mapping[str, dict] | None = None, life: Mapping[str, Any] | None = None) -> list[dict[str, str]]:
    """這個人在調查前注意到的事件（依日期排序）：[{month, text}]。notice_all=True 時窗內的事件全部注意到（歷史事件研究用）。

    perception：感知層（load_perception 的結果）；life：這個人的生活知識紀錄，用來判斷事件的特別對象。
    """
    mine = audiences_of(persona, life) if perception is not None else set()
    end = f"{period}-{cutoff_day:02d}"
    first = _month_index(period) - months
    exposure = math.sqrt(max(traits["information_exposure"], 1) / 50)
    out = []
    for e in sorted(events, key=lambda e: str(e["date"])):
        date = str(e["date"])
        if not (first <= _month_index(date) and date <= end):
            continue
        if e.get("scope") == "regional" and persona["county"] not in (e.get("regions") or []):
            continue
        if e.get("scope") == "group" and not (_groups_of(persona) & set(e.get("groups") or [])):
            continue
        seen = perception.get(e["id"]) if perception is not None else None
        if perception is not None and seen is None:
            raise KeyError(f"感知層沒有事件 {e['id']}；請先跑 scripts/build_event_perception.py")
        salience = int(e.get("salience") or 2) if seen is None else min(3, seen["household_salience"] + bool(mine & set(seen["audiences"])))
        p = 1.0 if notice_all else min(1.0, NOTICE_BASE[salience] * exposure)
        if _uniform(persona["persona_id"], e["id"], seed) < p:
            if seen is not None:
                v = seen["versions"][int(_uniform(persona["persona_id"], e["id"] + ":version", seed) * len(seen["versions"]))]
                text = f"（{v['channel']}）{v['text']}"
            else:
                facts = e.get("facts") or []
                text = e["title"] + ("：" + (facts[0] if isinstance(facts, list) else str(facts)) if facts else "")
            out.append({"month": date[:7], "text": text, "scope": "public"})
    return out

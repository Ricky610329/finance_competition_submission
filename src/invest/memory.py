"""跨日記憶：三層，可消融（memory = none | ledger | full）。

| 層 | 內容 | 誰寫 | none | ledger | full |
|---|---|---|---|---|---|
| 帳本狀態 | 現金、持股、成本、損益、淨值走勢 | 程式每天由帳本重新產生 | 只有現金與股數 | ✓ | ✓ |
| 事件紀錄 | 每次下單的內容、理由、信心，以及之後到今天的漲跌 | 程式記錄，結果由行情計算 | ✗ | 只有前一天 | ✓（檢索 k 則） |
| 反思摘要 | 每 K 天由代理人自己寫的幾條經驗，新的取代舊的 | 代理人（另一個 prompt） | ✗ | ✗ | ✓ |

帳本狀態不經 AI 轉述，避免失真；反思摘要由 audit() 對照帳本，不一致就記錄（失真率）。
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .ledger import Ledger
from .market import Market

MEMORY_MODES = ("none", "ledger", "full")
MAX_LESSONS = 5
MAX_LESSON_CHARS = 80
RECENCY_TAU = 20.0  # 檢索的時間衰減（天）
TREND_SCALE = 5.0  # 近 5 日漲跌相差 5 個百分點，相似度降到 1/e
OUTCOMES = ("gain", "loss", "none")
_CODE_IN_TEXT = re.compile(r"標的\s*([A-Z])")


def reflect_schema(codes: Sequence[str], max_lessons: int = MAX_LESSONS) -> dict[str, Any]:
    lesson = {
        "type": "object",
        "properties": {
            "text": {"type": "string"},
            "asset": {"type": "string", "enum": [*codes, "none"]},
            "outcome": {"type": "string", "enum": list(OUTCOMES)},
        },
        "required": ["text", "asset", "outcome"],
        "additionalProperties": False,
    }
    # API 的結構化輸出不支援 maxItems；條數上限在寫入記憶時截斷（MAX_LESSONS）
    return {"type": "object", "properties": {"lessons": {"type": "array", "items": lesson}},
            "required": ["lessons"], "additionalProperties": False}


@dataclass
class AgentMemory:
    events: list[dict[str, Any]] = field(default_factory=list)  # 有下單（含不合格）的日子
    last: dict[str, Any] | None = None  # 最近一次決策（含持有）
    lessons: list[dict[str, Any]] = field(default_factory=list)
    lessons_day: int = 0
    nav_history: list[tuple[int, float]] = field(default_factory=list)
    traded: set[str] = field(default_factory=set)  # 曾經持有或交易過的標的（稽核用）

    def record(self, day: int, decision: Mapping[str, Any], fills: Sequence[Mapping[str, Any]],
               r5: Mapping[str, float]) -> None:
        event = {
            "day": day,
            "fills": [{k: f[k] for k in ("asset", "side", "shares", "price", "gross")} for f in fills],
            "orders": list(decision.get("orders") or []),
            "valid": decision.get("valid", True),
            "reason": decision.get("reason") or "",
            "confidence": decision.get("confidence"),
            "r5": {a: r5[a] for a in {f["asset"] for f in fills} | {o["asset"] for o in decision.get("orders") or []} if a in r5},
        }
        self.last = event
        self.traded |= {f["asset"] for f in fills}
        if event["orders"]:
            self.events.append(event)

    def retrieve(self, today: int, salient: set[str], r5_now: Mapping[str, float], k: int) -> list[dict[str, Any]]:
        """挑 k 則相關的過去事件：同標的、相似的近期走勢、較近的優先。前一次決策另外呈現，不重複挑。"""
        if k <= 0:
            return []
        pool = [e for e in self.events if e["day"] < today and (self.last is None or e["day"] != self.last["day"])]
        scored = []
        for e in pool:
            assets = set(e["r5"])
            same = 1.0 if assets & salient else 0.0
            sim = max((math.exp(-abs(e["r5"][a] - r5_now.get(a, 0.0)) / TREND_SCALE) for a in assets), default=0.0)
            recency = math.exp(-(today - e["day"]) / RECENCY_TAU)
            scored.append((same + sim + recency, e["day"], e))
        scored.sort(key=lambda x: (-x[0], -x[1]))
        return sorted((e for _, _, e in scored[:k]), key=lambda e: e["day"])

    def set_lessons(self, lessons: Sequence[Mapping[str, Any]], day: int) -> dict[str, int]:
        """新的反思取代舊的；超過上限的條數、字數截掉，回傳截掉的數量。"""
        kept, cut_chars = [], 0
        for item in list(lessons)[:MAX_LESSONS]:
            text = str(item.get("text", "")).strip()
            if len(text) > MAX_LESSON_CHARS:
                text, cut_chars = text[:MAX_LESSON_CHARS], cut_chars + 1
            kept.append({"text": text, "asset": item.get("asset", "none"), "outcome": item.get("outcome", "none")})
        self.lessons, self.lessons_day = kept, day
        return {"dropped_items": max(0, len(lessons) - MAX_LESSONS), "truncated": cut_chars}

    def to_dict(self) -> dict[str, Any]:
        return {"events": self.events, "last": self.last, "lessons": self.lessons, "lessons_day": self.lessons_day,
                "nav_history": self.nav_history, "traded": sorted(self.traded)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AgentMemory":
        return cls(events=list(data["events"]), last=data["last"], lessons=list(data["lessons"]),
                   lessons_day=int(data["lessons_day"]), nav_history=[tuple(x) for x in data["nav_history"]],
                   traded=set(data["traded"]))


def event_view(event: Mapping[str, Any], market: Market, today: int, mask: bool = True) -> dict[str, Any]:
    """事件給 prompt 的樣子：哪天做了什麼、理由、之後到今天各標的漲跌（由行情計算）。"""
    since = {a: round(100 * market.ret(a, event["day"], today), 1) for a in sorted(event["r5"])} if today > event["day"] else {}
    return {
        "day": event["day"],
        "label": market.day_info(event["day"], mask)["label"],
        "fills": [{**f, "name": market.asset(f["asset"]).name(mask)} for f in event["fills"]],
        "orders": event["orders"],
        "valid": event["valid"],
        "reason": event["reason"],
        "confidence": event["confidence"],
        "since": [{"name": market.asset(a).name(mask), "pct": pct} for a, pct in since.items()],
    }


def ledger_view(snapshot: Mapping[str, Any], memory: AgentMemory, mode: str, market: Market, mask: bool = True
                ) -> dict[str, Any]:
    """帳本狀態給 prompt 的樣子。none 只有現金與股數；ledger、full 有成本、損益、淨值走勢。"""
    if mode not in MEMORY_MODES:
        raise ValueError(f"memory 必須是 {MEMORY_MODES} 之一，收到 {mode!r}")
    positions = [{"code": a, "name": market.asset(a).name(mask), **p} for a, p in snapshot["positions"].items()]
    view: dict[str, Any] = {"cash": snapshot["cash"], "positions": positions, "detail": mode != "none"}
    if mode == "none":
        return view
    navs = memory.nav_history
    nav5 = next((v for d, v in reversed(navs) if d <= navs[-1][0] - 5), None) if navs else None
    view.update({
        "nav": snapshot["nav"],
        "deposits": snapshot["deposits"],
        "pnl_total": snapshot["pnl_total"],
        "pnl_pct": round(100 * snapshot["pnl_total"] / snapshot["deposits"], 2) if snapshot["deposits"] else 0.0,
        "nav5_pct": round(100 * (snapshot["nav"] / nav5 - 1), 2) if nav5 else None,
        "realized_total": snapshot["realized_total"],
        "costs_total": round(snapshot["fees"] + snapshot["taxes"], 2),
        "dividends": snapshot["dividends"],
    })
    return view


def audit(lessons: Sequence[Mapping[str, Any]], ledger: Ledger, prices: Mapping[str, float], traded: set[str],
          codes: Sequence[str], tolerance: float = 0.001) -> dict[str, Any]:
    """反思和帳本的一致性。檢查：
    - 提到的標的存在、而且曾經持有或交易過；
    - 標記的損益方向（gain / loss）和該標的累計損益（已實現＋未實現）的正負一致；
      |損益| ≤ 累計投入 × tolerance 時視為打平，不判定方向；
    - 文字裡寫的「標的 X」和標記的標的一致。
    """
    checked, mismatches = 0, []
    tol = ledger.deposits * tolerance
    for i, item in enumerate(lessons):
        asset, outcome, text = item.get("asset", "none"), item.get("outcome", "none"), str(item.get("text", ""))
        mentioned = set(_CODE_IN_TEXT.findall(text))
        problems = []
        for code in mentioned:
            if code not in codes:
                problems.append(f"文字提到不存在的標的 {code}")
            elif asset != "none" and code != asset:
                problems.append(f"文字提到標的 {code}，標記為 {asset}")
        if asset != "none":
            if asset not in codes:
                problems.append(f"標記的標的 {asset} 不存在")
            elif asset not in traded:
                problems.append(f"標的 {asset} 從未持有或交易")
            elif outcome in ("gain", "loss"):
                pnl = ledger.asset_pnl(asset, prices[asset])
                if outcome == "gain" and pnl < -tol:
                    problems.append(f"標的 {asset} 標記賺錢，帳本累計 {pnl:.0f}")
                if outcome == "loss" and pnl > tol:
                    problems.append(f"標的 {asset} 標記虧錢，帳本累計 {pnl:.0f}")
        if asset != "none" or mentioned:
            checked += 1
            if problems:
                mismatches.append({"lesson": i, "problems": problems})
    return {"checked": checked, "mismatched": len(mismatches), "mismatches": mismatches}

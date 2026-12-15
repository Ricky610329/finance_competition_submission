"""決策格式（JSON schema）與不合格規則。規則在施測前寫死，測試在 tests/test_invest_decision.py。

決策 = {reason, orders[], confidence}；orders 空的就是持有或觀望。
- 買進：amount ＝ 願意花的總金額（新台幣，含手續費）；fraction 不用（填 0）。
- 賣出：fraction ＝ 賣出持股的比例（0 到 1，1 ＝ 全部）；amount 不用（填 0）。

不合格規則（代碼 → 說明）見 RULES。處理方式：
- policy="day"（預設）：任何一條不合格，當天整筆作廢、視為持有；記錄原因。
- policy="order"：只作廢不合格的那一單，其他照常成交。
執行順序：先賣後買；當天賣出的錢可以當天買（costs.same_day_proceeds）。
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from .ledger import Fill, Ledger

MAX_ORDERS = 5
RULES = {
    "format": "格式錯誤（不是 JSON、缺欄位、型別不對、買賣方向不是 buy 或 sell）",
    "confidence_range": "信心不在 0 到 100",
    "too_many": f"單日超過 {MAX_ORDERS} 筆",
    "unknown_asset": "未知標的",
    "nonpositive": "買進金額或賣出比例不是正數",
    "duplicate": "同一標的同一天重複下單或既買又賣",
    "over_holding": "賣出超過持股（比例大於 1 或沒有持股）",
    "too_small": "金額不足以買進 1 股，或賣出股數為 0",
    "over_cash": "買進金額（含手續費）超過可用現金",
}
DAY_LEVEL = ("format", "confidence_range", "too_many")  # 這幾條一定整筆作廢


def schema(codes: Sequence[str], max_orders: int = MAX_ORDERS) -> dict[str, Any]:
    """結構化輸出的 JSON schema；reason 放第一個，讓模型先寫理由再下單。"""
    order = {
        "type": "object",
        "properties": {
            "asset": {"type": "string", "enum": list(codes)},
            "side": {"type": "string", "enum": ["buy", "sell"]},
            "amount": {"type": "number"},
            "fraction": {"type": "number"},
        },
        "required": ["asset", "side", "amount", "fraction"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "reason": {"type": "string"},
            # API 的結構化輸出不支援 maxItems（2026-11-15 試跑回 400）；筆數上限由 validate 的 too_many 規則檢查
            "orders": {"type": "array", "items": order},
            "confidence": {"type": "integer"},
        },
        "required": ["reason", "orders", "confidence"],
        "additionalProperties": False,
    }


@dataclass(frozen=True)
class Order:
    asset: str
    side: str
    amount: float = 0.0
    fraction: float = 0.0


@dataclass(frozen=True)
class Decision:
    orders: tuple[Order, ...]
    reason: str
    confidence: float


@dataclass
class Verdict:
    decision: Decision | None
    errors: list[dict[str, Any]] = field(default_factory=list)  # [{order, code, message}]；order = -1 表示整筆
    accepted: list[Order] = field(default_factory=list)  # 會成交的單（先賣後買）

    @property
    def valid(self) -> bool:
        return not self.errors

    @property
    def action(self) -> str:
        sides = {o.side for o in self.accepted}
        return "both" if len(sides) == 2 else next(iter(sides)) if sides else "hold"


def _num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def parse(raw: str | Mapping[str, Any] | None) -> tuple[Decision | None, list[dict[str, Any]]]:
    """格式檢查；回傳 (決策, 格式錯誤)。格式錯誤時決策為 None。"""
    def bad(msg: str):
        return None, [{"order": -1, "code": "format", "message": msg}]

    if raw is None:
        return bad("沒有輸出")
    if isinstance(raw, str):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            return bad(f"不是 JSON：{exc.msg}")
    else:
        data = raw
    if not isinstance(data, Mapping):
        return bad("最外層不是物件")
    missing = [k for k in ("reason", "orders", "confidence") if k not in data]
    if missing:
        return bad(f"缺少欄位 {missing}")
    if not isinstance(data["reason"], str) or not isinstance(data["orders"], list) or not _num(data["confidence"]):
        return bad("reason、orders 或 confidence 的型別不對")
    orders = []
    for i, o in enumerate(data["orders"]):
        if not isinstance(o, Mapping) or not isinstance(o.get("asset"), str) or o.get("side") not in ("buy", "sell"):
            return bad(f"第 {i + 1} 筆的 asset 或 side 不對")
        amount, fraction = o.get("amount", 0), o.get("fraction", 0)
        if not _num(amount) or not _num(fraction):
            return bad(f"第 {i + 1} 筆的 amount 或 fraction 不是數字")
        orders.append(Order(o["asset"], o["side"], float(amount), float(fraction)))
    return Decision(tuple(orders), data["reason"], float(data["confidence"])), []


def validate(decision: Decision | None, ledger: Ledger, prices: Mapping[str, float], *, policy: str = "day",
             format_errors: Sequence[Mapping[str, Any]] = (), max_orders: int = MAX_ORDERS) -> Verdict:
    """套用不合格規則（不改帳本）。"""
    if policy not in ("day", "order"):
        raise ValueError(f"policy 必須是 day 或 order，收到 {policy!r}")
    verdict = Verdict(decision, [dict(e) for e in format_errors])
    if decision is None:
        return verdict
    if not 0 <= decision.confidence <= 100:
        verdict.errors.append({"order": -1, "code": "confidence_range", "message": f"信心 {decision.confidence:g}"})
    if len(decision.orders) > max_orders:
        verdict.errors.append({"order": -1, "code": "too_many", "message": f"{len(decision.orders)} 筆"})
    if verdict.errors:
        return verdict

    order_errors: dict[int, dict[str, Any]] = {}

    def flag(i: int, code: str, msg: str) -> None:
        order_errors.setdefault(i, {"order": i, "code": code, "message": msg})

    seen: dict[str, int] = {}
    for i, o in enumerate(decision.orders):
        if o.asset not in prices:
            flag(i, "unknown_asset", o.asset)
            continue
        if o.asset in seen:
            flag(i, "duplicate", f"{o.asset} 已在第 {seen[o.asset] + 1} 筆")
            continue
        seen[o.asset] = i
        size = o.amount if o.side == "buy" else o.fraction
        if size <= 0:
            flag(i, "nonpositive", f"{o.side} {size:g}")

    # 先賣後買：賣出的檢查與試算
    proceeds = 0.0
    sells = [(i, o) for i, o in enumerate(decision.orders) if o.side == "sell" and i not in order_errors]
    buys = [(i, o) for i, o in enumerate(decision.orders) if o.side == "buy" and i not in order_errors]
    for i, o in sells:
        held = ledger.shares(o.asset)
        if o.fraction > 1 + 1e-9 or held == 0:
            flag(i, "over_holding", f"{o.asset} 持股 {held}，比例 {o.fraction:g}")
            continue
        shares = ledger.quote_sell(o.asset, o.fraction)
        if shares <= 0:
            flag(i, "too_small", f"{o.asset} 賣出股數為 0")
            continue
        gross = shares * prices[o.asset]
        proceeds += gross - ledger.costs.fee(gross) - ledger.costs.tax(gross, ledger.kinds[o.asset])
    available = ledger.cash + (proceeds if ledger.costs.same_day_proceeds else 0.0)
    for i, o in buys:
        if o.amount > available + 1e-6:
            flag(i, "over_cash", f"{o.asset} 金額 {o.amount:.0f}，可用 {available:.0f}")
            continue
        shares, _, total = ledger.quote_buy(o.amount, prices[o.asset])
        if shares <= 0:
            flag(i, "too_small", f"{o.asset} 金額 {o.amount:.0f}，價格 {prices[o.asset]:.2f}")
            continue
        available -= total

    verdict.errors.extend(order_errors[i] for i in sorted(order_errors))
    if verdict.errors and policy == "day":
        return verdict
    ok = [(i, o) for i, o in sells + buys if i not in order_errors]
    verdict.accepted = [o for _, o in ok]
    return verdict


def execute(verdict: Verdict, ledger: Ledger, prices: Mapping[str, float]) -> list[Fill]:
    """依驗證結果下單（先賣後買）；回傳成交明細。"""
    fills = []
    for o in verdict.accepted:
        if o.side == "sell":
            fills.append(ledger.sell(o.asset, min(o.fraction, 1.0), prices[o.asset]))
        else:
            fills.append(ledger.buy(o.asset, o.amount, prices[o.asset]))
    return fills


def decision_record(verdict: Verdict) -> dict[str, Any]:
    d = verdict.decision
    return {
        "reason": d.reason if d else None,
        "confidence": d.confidence if d else None,
        "orders": [asdict(o) for o in d.orders] if d else [],
        "valid": verdict.valid,
        "errors": verdict.errors,
        "action": verdict.action,
    }

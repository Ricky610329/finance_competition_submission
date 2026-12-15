"""跨日記憶：檢索、反思的上限、帳本檢視、記憶稽核。"""

import pytest

from invest.ledger import Costs, Ledger
from invest.market import load_market
from invest.memory import MAX_LESSON_CHARS, MAX_LESSONS, AgentMemory, audit, event_view, ledger_view


def ev(day, asset, r5, side="buy"):
    fill = {"asset": asset, "side": side, "shares": 10, "price": 100.0, "gross": 1000.0}
    return day, {"orders": [{"asset": asset, "side": side, "amount": 1000, "fraction": 0}], "valid": True,
                 "reason": f"第 {day} 天", "confidence": 50}, [fill], {asset: r5}


def test_retrieve_prefers_same_asset_similar_trend_recent():
    mem = AgentMemory()
    for args in (ev(1, "A", 5.0), ev(10, "B", -8.0), ev(20, "A", -8.0), ev(25, "C", 0.0), ev(29, "C", 0.0)):
        mem.record(*args)
    # 今天 B 近 5 日 −8%、持有 B：第 10 天的 B 事件同標的又同走勢；第 29 天是前一次決策，不重複挑
    got = mem.retrieve(30, salient={"B"}, r5_now={"A": 0.0, "B": -8.0, "C": 0.0}, k=2)
    days = [e["day"] for e in got]
    assert 10 in days and 29 not in days and len(got) == 2
    assert days == sorted(days)
    assert mem.retrieve(30, {"B"}, {}, k=0) == []


def test_hold_days_are_last_but_not_events():
    mem = AgentMemory()
    mem.record(3, {"orders": [], "valid": True, "reason": "觀望", "confidence": 40}, [], {"A": 0.0})
    assert mem.last["day"] == 3 and mem.events == []


def test_lesson_limits_replace_old():
    mem = AgentMemory()
    mem.set_lessons([{"text": "舊的", "asset": "A", "outcome": "gain"}], day=10)
    many = [{"text": "長" * (MAX_LESSON_CHARS + 20), "asset": "none", "outcome": "none"}] * (MAX_LESSONS + 2)
    info = mem.set_lessons(many, day=20)
    assert len(mem.lessons) == MAX_LESSONS and all(len(x["text"]) == MAX_LESSON_CHARS for x in mem.lessons)
    assert info == {"dropped_items": 2, "truncated": MAX_LESSONS}
    assert mem.lessons_day == 20 and "舊的" not in [x["text"] for x in mem.lessons]


def test_roundtrip():
    mem = AgentMemory(traded={"A"})
    mem.record(*ev(1, "B", 2.0))
    mem.nav_history.append((1, 100.0))
    again = AgentMemory.from_dict(mem.to_dict())
    assert again.to_dict() == mem.to_dict()


def make_ledger():
    led = Ledger(100_000, Costs(), {"A": "etf", "B": "stock", "C": "stock"})
    led.buy("A", 20_000, 100.0)
    led.buy("B", 20_000, 100.0)
    return led


def test_audit_detects_distortion():
    led = make_ledger()
    prices = {"A": 110.0, "B": 80.0, "C": 100.0}  # A 賺、B 賠、C 從未持有
    lessons = [
        {"text": "標的 A 讓我賺了一些", "asset": "A", "outcome": "gain"},  # 一致
        {"text": "標的 B 讓我賺錢", "asset": "B", "outcome": "gain"},  # 方向錯
        {"text": "標的 C 虧了", "asset": "C", "outcome": "loss"},  # 從未持有
        {"text": "標的 A 很穩", "asset": "B", "outcome": "none"},  # 文字和標記不一致
        {"text": "標的 Q 會漲", "asset": "none", "outcome": "none"},  # 不存在的標的
        {"text": "不要追高", "asset": "none", "outcome": "none"},  # 不檢查
    ]
    res = audit(lessons, led, prices, traded={"A", "B"}, codes=("A", "B", "C"))
    assert res["checked"] == 5
    assert [m["lesson"] for m in res["mismatches"]] == [1, 2, 3, 4]


def test_audit_flat_tolerance():
    led = make_ledger()
    prices = {"A": 100.0, "B": 100.0, "C": 100.0}  # 只差手續費，視為打平
    res = audit([{"text": "標的 A 有賺", "asset": "A", "outcome": "gain"}], led, prices, {"A", "B"}, ("A", "B", "C"))
    assert res["mismatched"] == 0


def test_ledger_view_none_hides_cost():
    m = load_market("synthetic_cycle", days=10)
    led = make_ledger()
    snap = led.snapshot(m.prices_on(5))
    mem = AgentMemory(nav_history=[(d, 100_000.0) for d in range(6)])
    none = ledger_view(snap, mem, "none", m)
    assert set(none) == {"cash", "positions", "detail"} and not none["detail"]
    full = ledger_view(snap, mem, "full", m)
    assert full["detail"] and "pnl_total" in full and full["nav5_pct"] is not None
    with pytest.raises(ValueError):
        ledger_view(snap, mem, "everything", m)


def test_event_view_outcome_from_market():
    m = load_market("synthetic_cycle", days=30)
    mem = AgentMemory()
    mem.record(*ev(5, "B", 1.0))
    view = event_view(mem.events[0], m, 20)
    assert view["since"][0]["pct"] == pytest.approx(round(100 * (m.price(20, "B") / m.price(5, "B") - 1), 1))
    assert view["label"] == "第 5 天"

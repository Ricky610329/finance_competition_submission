"""不合格規則：每一條都要擋得住，處理方式（整筆或該單作廢）要照設定。"""

import pytest

from invest.decision import RULES, execute, parse, schema, validate
from invest.ledger import Costs, Ledger

PRICES = {"A": 100.0, "B": 50.0}


def setup_ledger(cash=100_000.0):
    led = Ledger(cash, Costs(), {"A": "etf", "B": "stock"})
    led.seed_position("A", 100, 90.0)
    return led


def check(raw, led=None, policy="day"):
    led = led or setup_ledger()
    dec, errs = parse(raw)
    return validate(dec, led, PRICES, policy=policy, format_errors=errs)


def order(asset, side, amount=0.0, fraction=0.0):
    return {"asset": asset, "side": side, "amount": amount, "fraction": fraction}


def codes(v):
    return [e["code"] for e in v.errors]


def test_schema_shape():
    s = schema(["A", "B"])
    assert list(s["properties"]) == ["reason", "orders", "confidence"]
    assert s["properties"]["orders"]["items"]["properties"]["asset"]["enum"] == ["A", "B"]


def test_hold_is_valid():
    v = check({"reason": "觀望", "orders": [], "confidence": 50})
    assert v.valid and v.action == "hold" and v.accepted == []


@pytest.mark.parametrize("raw", [
    "{不是 JSON", None, [], {"orders": [], "confidence": 50},
    {"reason": "x", "orders": [order("A", "hold")], "confidence": 50},
    {"reason": "x", "orders": [{"asset": "A", "side": "buy", "amount": "很多", "fraction": 0}], "confidence": 50},
    {"reason": "x", "orders": "buy A", "confidence": 50},
])
def test_format_errors(raw):
    v = check(raw)
    assert codes(v) == ["format"] and v.accepted == []


def test_confidence_range():
    assert codes(check({"reason": "x", "orders": [], "confidence": 101})) == ["confidence_range"]
    assert codes(check({"reason": "x", "orders": [], "confidence": -1})) == ["confidence_range"]


def test_too_many():
    raw = {"reason": "x", "orders": [order("A", "buy", 100)] * 6, "confidence": 50}
    assert codes(check(raw)) == ["too_many"]


@pytest.mark.parametrize("o, code", [
    (order("Z", "buy", 1000), "unknown_asset"),
    (order("A", "buy", 0), "nonpositive"),
    (order("A", "buy", -5), "nonpositive"),
    (order("A", "sell", fraction=0), "nonpositive"),
    (order("A", "sell", fraction=1.5), "over_holding"),
    (order("B", "sell", fraction=0.5), "over_holding"),  # 沒有持股
    (order("A", "sell", fraction=0.001), "too_small"),  # floor(100 × 0.001) = 0 股
    (order("B", "buy", 40), "too_small"),  # 不足 1 股
    (order("B", "buy", 100_001), "over_cash"),
])
def test_order_rules(o, code):
    v = check({"reason": "x", "orders": [o], "confidence": 50})
    assert codes(v) == [code] and v.accepted == []


def test_duplicate_asset():
    raw = {"reason": "x", "orders": [order("A", "buy", 1000), order("A", "sell", fraction=0.5)], "confidence": 50}
    assert codes(check(raw)) == ["duplicate"]


def test_policy_day_voids_everything_order_keeps_valid():
    raw = {"reason": "x", "orders": [order("A", "buy", 1000), order("B", "buy", 999_999)], "confidence": 50}
    day = check(raw, policy="day")
    assert codes(day) == ["over_cash"] and day.accepted == [] and day.action == "hold"
    per_order = check(raw, policy="order")
    assert codes(per_order) == ["over_cash"] and [o.asset for o in per_order.accepted] == ["A"]


def test_same_day_proceeds_sells_first():
    led = setup_ledger(cash=1_000)
    # 先列買進、後列賣出：賣 A 全部（約 9,980）後就夠買 B 5,000
    raw = {"reason": "換股", "orders": [order("B", "buy", 5_000), order("A", "sell", fraction=1)], "confidence": 60}
    v = check(raw, led)
    assert v.valid and [o.side for o in v.accepted] == ["sell", "buy"] and v.action == "both"
    fills = execute(v, led, PRICES)
    assert [f.side for f in fills] == ["sell", "buy"]
    assert led.shares("A") == 0 and led.shares("B") > 0 and led.cash >= 0


def test_no_same_day_proceeds():
    led = Ledger(1_000, Costs(same_day_proceeds=False), {"A": "etf", "B": "stock"})
    led.seed_position("A", 100, 90.0)
    raw = {"reason": "換股", "orders": [order("A", "sell", fraction=1), order("B", "buy", 5_000)], "confidence": 60}
    assert codes(check(raw, led)) == ["over_cash"]


def test_buy_amount_includes_fee():
    led = setup_ledger(cash=10_000)
    v = check({"reason": "全買", "orders": [order("B", "buy", 10_000)], "confidence": 50}, led)
    assert v.valid
    fills = execute(v, led, PRICES)
    assert fills[0].gross + fills[0].fee <= 10_000 and led.cash >= 0


def test_every_rule_documented():
    assert set(RULES) == {"format", "confidence_range", "too_many", "unknown_asset", "nonpositive", "duplicate",
                          "over_holding", "too_small", "over_cash"}

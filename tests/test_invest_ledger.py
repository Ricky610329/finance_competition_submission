"""帳本與交易成本（手算的小例子）。"""

import pytest

from invest.ledger import Costs, Ledger, LedgerError, load_costs

KINDS = {"A": "etf", "B": "stock"}


def ledger(cash=100_000.0, **kw):
    return Ledger(cash, Costs(**kw), KINDS)


def test_costs_yaml_defaults():
    c = load_costs()
    assert c.fee_rate == pytest.approx(0.001425)
    assert c.tax_rate == {"stock": 0.003, "etf": 0.001}
    assert c.fill == "close"


def test_buy_fee_and_shares_by_hand():
    led = ledger()
    f = led.buy("A", 10_000, 100.0)
    # 100 股要 10,000 + 手續費 14 > 10,000，所以只能買 99 股：9,900 + floor(9,900 × 0.001425 = 14.1) = 9,914
    assert (f.shares, f.gross, f.fee, f.tax) == (99, 9_900.0, 14.0, 0.0)
    assert led.cash == pytest.approx(90_086.0)
    assert led.positions["A"].avg_cost == pytest.approx(9_914 / 99)
    assert led.fees == 14.0


def test_min_fee():
    led = ledger()
    f = led.buy("B", 200, 100.0)  # 1 股：手續費 floor(0.1425) = 0 → 低消 1 元
    assert (f.shares, f.fee) == (1, 1.0)


def test_fee_discount():
    led = ledger(fee_discount=0.6)
    f = led.buy("B", 100_000, 100.0)
    assert f.fee == pytest.approx(int(f.gross * 0.001425 * 0.6))


def test_sell_partial_realized_by_hand():
    led = ledger()
    led.buy("A", 10_000, 100.0)  # 99 股，成本 9,914
    f = led.sell("A", 0.5, 110.0)
    # 49 股 × 110 = 5,390；手續費 floor(7.68) = 7；ETF 證交稅 floor(5.39) = 5；淨額 5,378
    assert (f.shares, f.gross, f.fee, f.tax, f.cash_delta) == (49, 5_390.0, 7.0, 5.0, 5_378.0)
    basis = 9_914 * 49 / 99
    assert f.realized == pytest.approx(5_378 - basis)
    assert led.positions["A"].shares == 50
    assert led.positions["A"].cost == pytest.approx(9_914 - basis)
    assert led.positions["A"].avg_cost == pytest.approx(9_914 / 99)  # 部分賣出不改變平均成本


def test_stock_tax_and_sell_all():
    led = ledger()
    led.buy("B", 50_000, 100.0)
    shares = led.shares("B")
    f = led.sell("B", 1.0, 90.0)
    assert f.shares == shares
    assert f.tax == float(int(shares * 90 * 0.003))
    assert "B" not in led.positions
    assert led.realized["B"] < 0


def test_ledger_errors():
    led = ledger(cash=1_000)
    with pytest.raises(LedgerError):
        led.buy("A", 2_000, 10.0)  # 超過現金
    with pytest.raises(LedgerError):
        led.buy("A", 50, 100.0)  # 不足 1 股
    with pytest.raises(LedgerError):
        led.sell("A", 0.5, 10.0)  # 沒有持股
    with pytest.raises(LedgerError):
        led.buy("Z", 100, 10.0)


def test_cash_flows_and_snapshot():
    led = ledger(cash=252_000)
    led.seed_position("A", 100, 50.0)
    led.cash -= 5_000
    assert led.accrue_interest(0.01) == pytest.approx(247_000 * 0.01 / 252, abs=1e-4)
    assert led.pay_dividends({"A": 2.0, "B": 1.0}) == pytest.approx(200.0)
    led.deposit(10_000)
    snap = led.snapshot({"A": 60.0, "B": 10.0})
    assert snap["positions"]["A"]["unrealized"] == pytest.approx(1_000.0)
    assert snap["nav"] == pytest.approx(led.cash + 6_000)
    assert snap["deposits"] == pytest.approx(262_000)
    assert snap["pnl_total"] == pytest.approx(snap["nav"] - 262_000)


def test_roundtrip():
    led = ledger()
    led.buy("A", 10_000, 100.0)
    led.sell("A", 0.3, 105.0)
    again = Ledger.from_dict(led.to_dict(), led.costs)
    prices = {"A": 101.0, "B": 1.0}
    assert again.snapshot(prices) == led.snapshot(prices)

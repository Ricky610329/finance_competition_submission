"""帳本：現金、持股（股數、成本）、已實現與未實現損益、交易成本。全部由程式精確計算，不讓 AI 算。

規則（設定在 configs/invest/costs.yaml）：
- 買進：金額是「願意花的總金額（含手續費）」；能買的最多整數股 s 滿足 s × 價格 + 手續費 ≤ 金額。
- 賣出：持股比例 0 到 1；股數 = floor(持股 × 比例)，比例為 1 時全部賣出。
- 成本：持股的總成本含買進手續費；平均成本 = 總成本 ÷ 股數。部分賣出時成本依股數比例扣除。
- 已實現損益 = 賣出淨額（扣手續費與證交稅）− 賣出股數對應的成本。
- 配息直接撥入現金，不調整成本；現金每個交易日依年利率 ÷ 252 計息。
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from . import CONFIGS

EPS = 1e-9
TRADING_DAYS = 252


class LedgerError(ValueError):
    pass


@dataclass(frozen=True)
class Costs:
    fee_rate: float = 0.001425
    fee_discount: float = 1.0
    min_fee: float = 1.0
    rounding: str = "floor"
    tax_rate: Mapping[str, float] = field(default_factory=lambda: {"stock": 0.003, "etf": 0.001})
    fill: str = "close"
    lot_size: int = 1
    same_day_proceeds: bool = True

    def _round(self, x: float) -> float:
        if self.rounding == "floor":
            return float(math.floor(x + EPS))
        if self.rounding == "round":
            return float(round(x))
        return round(x, 4)

    def fee(self, gross: float) -> float:
        if gross <= 0:
            return 0.0
        return max(float(self.min_fee), self._round(gross * self.fee_rate * self.fee_discount))

    def tax(self, gross: float, kind: str) -> float:
        return self._round(gross * float(self.tax_rate[kind])) if gross > 0 else 0.0


def load_costs(path: Path | str | None = None) -> Costs:
    path = Path(path) if path else CONFIGS / "costs.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw.pop("version", None)
    costs = Costs(**raw)
    if costs.fill not in ("close", "next_close"):
        raise ValueError(f"fill 必須是 close 或 next_close，收到 {costs.fill!r}")
    return costs


@dataclass
class Position:
    shares: int = 0
    cost: float = 0.0  # 總成本（含買進手續費）

    @property
    def avg_cost(self) -> float:
        return self.cost / self.shares if self.shares else 0.0


@dataclass(frozen=True)
class Fill:
    asset: str
    side: str
    shares: int
    price: float
    gross: float
    fee: float
    tax: float
    cash_delta: float
    cost_basis: float = 0.0  # 賣出：這些股數對應的成本
    realized: float = 0.0  # 賣出：已實現損益
    avg_cost_before: float = 0.0


class Ledger:
    def __init__(self, cash: float, costs: Costs, kinds: Mapping[str, str]):
        self.costs = costs
        self.kinds = dict(kinds)  # 標的 → etf | stock
        self.cash = float(cash)
        self.positions: dict[str, Position] = {}
        self.realized: dict[str, float] = {}
        self.fees = 0.0
        self.taxes = 0.0
        self.deposits = float(cash)  # 累計投入（起始資金＋之後入帳）
        self.dividends = 0.0
        self.interest = 0.0

    # ---- 試算（不改狀態，給不合格規則用） ----
    def quote_buy(self, amount: float, price: float) -> tuple[int, float, float]:
        """金額（含手續費）能買幾股：回傳 (股數, 手續費, 總花費)。"""
        lot = self.costs.lot_size
        if amount <= 0 or price <= 0:
            return 0, 0.0, 0.0
        shares = int(math.floor(amount / (price * (1 + self.costs.fee_rate * self.costs.fee_discount)) / lot + EPS)) * lot
        while shares > 0 and shares * price + self.costs.fee(shares * price) > amount + EPS:
            shares -= lot
        if shares <= 0:
            return 0, 0.0, 0.0
        gross = shares * price
        fee = self.costs.fee(gross)
        return shares, fee, gross + fee

    def quote_sell(self, asset: str, fraction: float) -> int:
        held = self.shares(asset)
        if fraction >= 1 - EPS:
            return held
        lot = self.costs.lot_size
        return int(math.floor(held * fraction / lot + EPS)) * lot

    def shares(self, asset: str) -> int:
        pos = self.positions.get(asset)
        return pos.shares if pos else 0

    # ---- 交易 ----
    def buy(self, asset: str, amount: float, price: float) -> Fill:
        if asset not in self.kinds:
            raise LedgerError(f"未知標的 {asset}")
        if amount > self.cash + EPS:
            raise LedgerError(f"買進金額 {amount:.0f} 超過可用現金 {self.cash:.0f}")
        shares, fee, total = self.quote_buy(amount, price)
        if shares <= 0:
            raise LedgerError(f"金額 {amount:.0f} 不足以買進 1 股（價格 {price:.2f}）")
        pos = self.positions.setdefault(asset, Position())
        before = pos.avg_cost
        pos.shares += shares
        pos.cost += total
        self.cash = round(self.cash - total, 4)
        self.fees += fee
        return Fill(asset, "buy", shares, price, shares * price, fee, 0.0, -total, avg_cost_before=before)

    def sell(self, asset: str, fraction: float, price: float) -> Fill:
        if asset not in self.kinds:
            raise LedgerError(f"未知標的 {asset}")
        if not 0 < fraction <= 1 + EPS:
            raise LedgerError(f"賣出比例 {fraction} 不在 (0, 1]")
        shares = self.quote_sell(asset, fraction)
        if shares <= 0:
            raise LedgerError(f"賣出股數為 0（持股 {self.shares(asset)}）")
        pos = self.positions[asset]
        gross = shares * price
        fee, tax = self.costs.fee(gross), self.costs.tax(gross, self.kinds[asset])
        net = gross - fee - tax
        before = pos.avg_cost
        basis = pos.cost if shares == pos.shares else pos.cost * shares / pos.shares
        realized = net - basis
        pos.shares -= shares
        pos.cost = 0.0 if pos.shares == 0 else pos.cost - basis
        if pos.shares == 0:
            del self.positions[asset]
        self.cash = round(self.cash + net, 4)
        self.fees += fee
        self.taxes += tax
        self.realized[asset] = self.realized.get(asset, 0.0) + realized
        return Fill(asset, "sell", shares, price, gross, fee, tax, net, basis, realized, before)

    def seed_position(self, asset: str, shares: int, avg_cost: float) -> None:
        """起始持股（模擬開始前就有的部位，不收手續費）。"""
        if shares <= 0:
            return
        pos = self.positions.setdefault(asset, Position())
        pos.shares += shares
        pos.cost += shares * avg_cost

    # ---- 現金流 ----
    def deposit(self, amount: float) -> None:
        self.cash = round(self.cash + amount, 4)
        self.deposits += amount

    def accrue_interest(self, annual_rate: float) -> float:
        got = round(max(self.cash, 0.0) * annual_rate / TRADING_DAYS, 4)
        self.cash = round(self.cash + got, 4)
        self.interest += got
        return got

    def pay_dividends(self, per_share: Mapping[str, float]) -> float:
        got = round(sum(self.shares(a) * cash for a, cash in per_share.items()), 4)
        self.cash = round(self.cash + got, 4)
        self.dividends += got
        return got

    # ---- 查詢 ----
    def nav(self, prices: Mapping[str, float]) -> float:
        return self.cash + sum(p.shares * prices[a] for a, p in self.positions.items())

    def snapshot(self, prices: Mapping[str, float]) -> dict[str, Any]:
        positions = {}
        for a in sorted(self.positions):
            p = self.positions[a]
            value = p.shares * prices[a]
            positions[a] = {"shares": p.shares, "avg_cost": round(p.avg_cost, 4), "price": round(prices[a], 4),
                            "value": round(value, 2), "unrealized": round(value - p.cost, 2),
                            "unrealized_pct": round(100 * (value / p.cost - 1), 2) if p.cost else 0.0}
        nav = self.nav(prices)
        return {
            "cash": round(self.cash, 2), "positions": positions, "nav": round(nav, 2),
            "equity_share": round((nav - self.cash) / nav, 4) if nav > 0 else 0.0,
            "realized": {a: round(v, 2) for a, v in sorted(self.realized.items())},
            "realized_total": round(sum(self.realized.values()), 2),
            "unrealized_total": round(sum(v["unrealized"] for v in positions.values()), 2),
            "fees": round(self.fees, 2), "taxes": round(self.taxes, 2), "deposits": round(self.deposits, 2),
            "dividends": round(self.dividends, 2), "interest": round(self.interest, 2),
            "pnl_total": round(nav - self.deposits, 2),
        }

    def asset_pnl(self, asset: str, price: float) -> float:
        """這個標的累計的損益（已實現＋未實現），記憶稽核用。"""
        pos = self.positions.get(asset)
        unreal = pos.shares * price - pos.cost if pos else 0.0
        return self.realized.get(asset, 0.0) + unreal

    def to_dict(self) -> dict[str, Any]:
        return {"cash": self.cash, "positions": {a: asdict(p) for a, p in self.positions.items()},
                "realized": self.realized, "fees": self.fees, "taxes": self.taxes, "deposits": self.deposits,
                "dividends": self.dividends, "interest": self.interest, "kinds": self.kinds}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], costs: Costs) -> "Ledger":
        led = cls(0.0, costs, data["kinds"])
        led.cash = float(data["cash"])
        led.positions = {a: Position(int(p["shares"]), float(p["cost"])) for a, p in data["positions"].items()}
        led.realized = {a: float(v) for a, v in data["realized"].items()}
        for k in ("fees", "taxes", "deposits", "dividends", "interest"):
            setattr(led, k, float(data[k]))
        return led

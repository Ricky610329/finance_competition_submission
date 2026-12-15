"""行情與外部環境：合成行情（分段幾何布朗運動）或真實行情轉接（日收盤 CSV），產生每日資訊。

- 天數從 1 開始；warmup 是第 1 天之前的天數，只用來算近 5 日、近 20 日走勢。
- 遮蔽（mask=True）：標的叫「標的 A」、日期叫「第 n 天」、新聞用遮蔽版文字；價格一律重設基準（第 0 天 = start_price）。
- mask=False 是消融對照：顯示真實名稱、真實日期（CSV 才有）與不遮蔽的新聞。
- 每則新聞有 channel（news、social、macro），代理人只看得到自己客群的 channel。
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from . import CONFIGS, ROOT

MARKETS_DIR = CONFIGS / "markets"
TRADING_DAYS = 252
CHANNELS = ("news", "social", "macro")


@dataclass(frozen=True)
class Asset:
    code: str
    kind: str  # etf | stock（決定證交稅率）
    masked: str  # 遮蔽版的描述
    real_name: str = ""
    beta: float = 1.0
    idio_vol: float = 0.0
    start_price: float = 100.0
    source: str = ""  # csv ＝ 直接用 CSV 的收盤
    dividend_rate: float = 0.0
    dividend_days: tuple[int, ...] = ()

    def name(self, mask: bool) -> str:
        return f"標的 {self.code}" if mask or not self.real_name else self.real_name


@dataclass
class Market:
    id: str
    assets: tuple[Asset, ...]
    prices: np.ndarray  # (warmup + days + 1, n_assets)；第 0 列是 warmup 的第一天
    volumes: np.ndarray  # 相對成交量，同上
    warmup: int
    days: int
    cash_rate: float
    news: dict[int, list[dict[str, str]]]  # 第 n 天 → [{channel, masked, unmasked}]
    dividends: dict[int, dict[str, float]]  # 第 n 天 → {標的: 每股現金}
    macro: dict[int, dict[str, Any]] | None
    dates: list[str] | None  # 真實日期（CSV 才有），索引同 prices
    phases: list[str]  # 每一天屬於哪一段（只記錄，不給代理人）
    social: dict[str, Any] = field(default_factory=dict)
    seed: int = 0
    config: dict[str, Any] = field(default_factory=dict)

    @property
    def codes(self) -> tuple[str, ...]:
        return tuple(a.code for a in self.assets)

    def asset(self, code: str) -> Asset:
        return next(a for a in self.assets if a.code == code)

    def _row(self, day: int) -> int:
        if not 0 <= day <= self.days:
            raise IndexError(f"第 {day} 天超出行情範圍（0–{self.days}）")
        return self.warmup + day

    def price(self, day: int, code: str) -> float:
        return float(self.prices[self._row(day), self.codes.index(code)])

    def prices_on(self, day: int) -> dict[str, float]:
        return {c: self.price(day, c) for c in self.codes}

    def ret(self, code: str, start: int, end: int) -> float:
        """start 收盤到 end 收盤的報酬（不含配息）。"""
        return self.price(end, code) / self.price(start, code) - 1

    @property
    def forum_off(self) -> bool:
        """討論區關閉的變體（消融）：有 social 設定，但 hot、panic、calm 的句子都是空的。"""
        return bool(self.social) and not any(self.social.get(k) for k in ("hot", "panic", "calm"))

    @property
    def digest(self) -> str:
        body: dict[str, Any] = {"prices": np.round(self.prices, 6).tolist(), "news": self.news, "div": self.dividends}
        if self.forum_off:
            body["social"] = "off"  # 只在討論區關閉時加；既有行情的 digest 不變（續跑、載入舊 run 要比對 digest）
        payload = json.dumps(body, ensure_ascii=False, sort_keys=True, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def day_info(self, day: int, mask: bool = True) -> dict[str, Any]:
        """第 day 天收盤後可以看到的資訊（結構化；文字由 prompts/invest/blocks/day 排版）。"""
        row = self._row(day)
        assets = []
        for i, a in enumerate(self.assets):
            p = self.prices[: row + 1, i]
            vol = self.volumes[max(0, row - 19): row + 1, i]
            high20 = float(p[-20:].max())
            assets.append({
                "code": a.code,
                "name": a.name(mask),
                "desc": a.masked if mask else (a.real_name or a.masked),
                "close": round(float(p[-1]), 2),
                "change_pct": round(100 * (p[-1] / p[-2] - 1), 2),
                "r5_pct": round(100 * (p[-1] / p[-6] - 1), 2),
                "r20_pct": round(100 * (p[-1] / p[-21] - 1), 2),
                "from_high20_pct": round(100 * (p[-1] / high20 - 1), 2),
                "volume": volume_level(float(self.volumes[row, i]) / float(vol.mean())),
            })
        news = [{"channel": n["channel"], "text": n["masked"] if mask else n["unmasked"]} for n in self.news.get(day, [])]
        for code, cash in self.dividends.get(day, {}).items():
            name = self.asset(code).name(mask)
            news.append({"channel": "news", "text": f"{name}今天除息，每股配發現金 {cash:.2f} 元（直接撥入持有人的帳戶）。"})
        social = self._social_line(day)
        if social:
            news.append({"channel": "social", "text": social})
        label = f"第 {day} 天" if mask or not self.dates else self.dates[row]
        return {"day": day, "label": label, "assets": assets, "macro": (self.macro or {}).get(day), "news": news}

    def _social_line(self, day: int) -> str | None:
        if not self.social:
            return None
        row = self._row(day)
        # 社群情緒依大盤（第一個標的）近 5 日漲跌
        r5 = float(self.prices[row, 0] / self.prices[row - 5, 0] - 1)
        mood = "hot" if r5 >= self.social["hot_threshold"] else "panic" if r5 <= self.social["panic_threshold"] else "calm"
        lines = self.social.get(mood) or []
        if not lines:
            return None
        pick = int(hashlib.sha256(f"{self.seed}-{day}-social".encode()).hexdigest(), 16) % len(lines)
        return lines[pick]

    def records(self, mask: bool = True) -> list[dict[str, Any]]:
        """market.jsonl 的內容：每天的價格、成交量、新聞、總經、所屬分段。"""
        out = []
        for day in range(1, self.days + 1):
            info = self.day_info(day, mask)
            out.append({**info, "phase": self.phases[day - 1], "prices": self.prices_on(day),
                        "dividends": self.dividends.get(day, {})})
        return out


def volume_level(ratio: float) -> str:
    """當日成交量 ÷ 近 20 日平均 → 文字。"""
    if ratio >= 1.3:
        return "明顯放大"
    if ratio >= 1.1:
        return "略高於平常"
    if ratio <= 0.7:
        return "明顯萎縮"
    if ratio <= 0.9:
        return "略低於平常"
    return "和平常差不多"


def _assets(spec: Sequence[Mapping[str, Any]]) -> tuple[Asset, ...]:
    out = []
    for a in spec:
        div = a.get("dividend") or {}
        out.append(Asset(code=a["code"], kind=a["kind"], masked=a["masked"], real_name=a.get("real_name", ""),
                         beta=float(a.get("beta", 1.0)), idio_vol=float(a.get("idio_vol", 0.0)),
                         start_price=float(a.get("start_price", 100.0)), source=a.get("source", ""),
                         dividend_rate=float(div.get("rate", 0.0)), dividend_days=tuple(div.get("days", ()))))
    if len(out) < 1 or len({a.code for a in out}) != len(out):
        raise ValueError("標的代號必須唯一且至少一個")
    if any(a.kind not in ("etf", "stock") for a in out):
        raise ValueError("標的 kind 必須是 etf 或 stock")
    return tuple(out)


def _volumes(market_log_ret: np.ndarray, n_assets: int, daily_vol: np.ndarray, rng: np.random.Generator,
             base: float) -> np.ndarray:
    """成交量：大盤波動越大越放大，加上對數常態雜訊（相對值，只用來描述高低）。"""
    shock = np.abs(market_log_ret) / np.maximum(daily_vol, 1e-6)
    noise = rng.lognormal(0.0, 0.2, size=(len(market_log_ret), n_assets))
    return base * np.exp(0.35 * np.minimum(shock, 4.0))[:, None] * noise


def _apply_dividends(prices: np.ndarray, assets: Sequence[Asset], warmup: int, days: int
                     ) -> tuple[np.ndarray, dict[int, dict[str, float]]]:
    """除息日：每股配發前一天收盤 × rate，當天起股價同步下調（之後的價格乘上 1 − rate）。"""
    out = prices.copy()
    dividends: dict[int, dict[str, float]] = {}
    for i, a in enumerate(assets):
        for d in a.dividend_days:
            if not 1 <= d <= days:
                continue
            row = warmup + d
            cash = round(float(out[row - 1, i]) * a.dividend_rate, 4)
            out[row:, i] *= 1 - a.dividend_rate
            dividends.setdefault(d, {})[a.code] = cash
    return out, dividends


def _apply_shocks(log_ret: np.ndarray, shocks: Sequence[Mapping[str, Any]], assets: Sequence[Asset], warmup: int) -> None:
    """衝擊日：在該標的的對數報酬加上 log(1 + return)；asset: market 表示大盤，所有標的依 beta 受影響。"""
    codes = [a.code for a in assets]
    for s in shocks:
        row = warmup + int(s["day"])
        bump = math.log(1 + float(s["return"]))
        if s["asset"] == "market":
            log_ret[row] += bump * np.array([a.beta for a in assets])
        elif s["asset"] in codes:
            log_ret[row, codes.index(s["asset"])] += bump
        else:
            raise ValueError(f"衝擊日的標的不存在：{s['asset']}")


def _news(shocks: Sequence[Mapping[str, Any]]) -> dict[int, list[dict[str, str]]]:
    news: dict[int, list[dict[str, str]]] = {}
    for s in shocks:
        if s.get("channel", "news") not in CHANNELS:
            raise ValueError(f"未知的 channel：{s.get('channel')}")
        if s.get("masked"):
            news.setdefault(int(s["day"]), []).append(
                {"channel": s.get("channel", "news"), "masked": s["masked"], "unmasked": s.get("unmasked", s["masked"])})
    return news


def _macro(spec: Mapping[str, Any] | None, days: int, rng: np.random.Generator) -> dict[int, dict[str, Any]] | None:
    if not spec:
        return None
    schedule = sorted(spec.get("policy_rate", []), key=lambda x: x["day"])
    fx = float(spec.get("fx_start", 32.0))
    out = {}
    for d in range(1, days + 1):
        fx *= math.exp(float(spec.get("fx_vol", 0.0)) * rng.standard_normal())
        rate = next((s["value"] for s in reversed(schedule) if s["day"] <= d), None)
        changed = any(s["day"] == d and d > 1 for s in schedule)
        out[d] = {"policy_rate": rate, "rate_changed": changed, "fx_usd": round(fx, 2), "cpi_yoy": spec.get("cpi_yoy")}
    return out


def synthetic(cfg: Mapping[str, Any], seed: int | None = None) -> Market:
    seed = int(cfg.get("seed", 0) if seed is None else seed)
    rng = np.random.default_rng(seed)
    assets = _assets(cfg["assets"])
    warmup = int(cfg.get("warmup", 20))
    phases = cfg["phases"]
    days = sum(int(p["days"]) for p in phases)
    # 每一列（warmup 第一天到第 days 天）的大盤漂移與波動；warmup 用第一段的波動、零漂移
    mu = [0.0] * (warmup + 1) + [float(p["drift"]) for p in phases for _ in range(int(p["days"]))]
    sig = [float(phases[0]["vol"])] * (warmup + 1) + [float(p["vol"]) for p in phases for _ in range(int(p["days"]))]
    mu_d, sig_d = np.array(mu) / TRADING_DAYS, np.array(sig) / math.sqrt(TRADING_DAYS)
    n_rows, n_assets = warmup + days + 1, len(assets)
    m = (mu_d - 0.5 * sig_d**2) + sig_d * rng.standard_normal(n_rows)
    m[0] = 0.0
    idio = rng.standard_normal((n_rows, n_assets)) * np.array([a.idio_vol for a in assets])
    log_ret = m[:, None] * np.array([a.beta for a in assets]) + idio
    log_ret[0] = 0.0
    _apply_shocks(log_ret, cfg.get("shocks", []) or [], assets, warmup)
    # 讓第 0 天（warmup 的最後一天）的價格等於 start_price
    cum = np.cumsum(log_ret, axis=0)
    prices = np.array([a.start_price for a in assets]) * np.exp(cum - cum[warmup])
    volumes = _volumes(m, n_assets, sig_d, rng, float(cfg.get("volume_base", 1.0)))
    prices, dividends = _apply_dividends(prices, assets, warmup, days)
    phase_names = [p["name"] for p in phases for _ in range(int(p["days"]))]
    return Market(id=cfg["id"], assets=assets, prices=prices, volumes=volumes, warmup=warmup, days=days,
                  cash_rate=float(cfg.get("cash_rate", 0.0)), news=_news(cfg.get("shocks", []) or []), dividends=dividends,
                  macro=_macro(cfg.get("macro"), days, np.random.default_rng(seed + 1)), dates=None, phases=phase_names,
                  social=dict(cfg.get("social") or {}), seed=seed, config=dict(cfg))


def from_csv(cfg: Mapping[str, Any], seed: int | None = None, root: Path = ROOT) -> Market:
    """真實行情轉接：A 用 CSV 收盤；其他標的由 A 的日報酬依 beta 衍生，加上固定種子的個別波動。"""
    seed = int(cfg.get("seed", 0) if seed is None else seed)
    rng = np.random.default_rng(seed)
    assets = _assets(cfg["assets"])
    with (root / cfg["path"]).open(encoding="utf-8") as f:
        rows = [(r["date"], float(r["close"])) for r in csv.DictReader(f)]
    dates_all = [d for d, _ in rows]
    start = next((i for i, d in enumerate(dates_all) if d >= cfg["start"]), None)
    warmup, days = int(cfg.get("warmup", 20)), int(cfg["days"])
    if start is None or start - warmup - 1 < 0 or start + days > len(rows):
        raise ValueError(f"{cfg['path']} 的資料不足以涵蓋 {cfg['start']} 起 {days} 天（含 warmup {warmup}）")
    lo = start - warmup - 1  # 第 0 天＝第 1 天的前一個交易日
    window = rows[lo: start + days]
    closes = np.array([c for _, c in window])
    base_ret = np.diff(np.log(closes), prepend=np.log(closes[0]))
    n_rows, n_assets = len(window), len(assets)
    idio = rng.standard_normal((n_rows, n_assets)) * np.array([a.idio_vol for a in assets])
    log_ret = np.zeros((n_rows, n_assets))
    for i, a in enumerate(assets):
        log_ret[:, i] = base_ret if a.source == "csv" else a.beta * base_ret + idio[:, i]
    log_ret[0] = 0.0
    _apply_shocks(log_ret, cfg.get("shocks", []) or [], assets, warmup)
    cum = np.cumsum(log_ret, axis=0)
    prices = np.array([a.start_price for a in assets]) * np.exp(cum - cum[warmup])
    daily_vol = np.full(n_rows, max(float(np.std(base_ret[1:])), 1e-4))
    volumes = _volumes(base_ret, n_assets, daily_vol, rng, float(cfg.get("volume_base", 1.0)))
    prices, dividends = _apply_dividends(prices, assets, warmup, days)
    return Market(id=cfg["id"], assets=assets, prices=prices, volumes=volumes, warmup=warmup, days=days,
                  cash_rate=float(cfg.get("cash_rate", 0.0)), news=_news(cfg.get("shocks", []) or []), dividends=dividends,
                  macro=_macro(cfg.get("macro"), days, np.random.default_rng(seed + 1)),
                  dates=[d for d, _ in window], phases=["真實行情"] * days, social=dict(cfg.get("social") or {}),
                  seed=seed, config=dict(cfg))


def market_config(name_or_path: str) -> dict[str, Any]:
    path = Path(name_or_path)
    if not path.suffix:
        path = MARKETS_DIR / f"{name_or_path}.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def build_market(cfg: Mapping[str, Any], seed: int | None = None, days: int | None = None) -> Market:
    """依設定產生行情；days 小於設定的天數時截短（只取前 days 天）。"""
    market = synthetic(cfg, seed) if cfg["kind"] == "synthetic" else from_csv(cfg, seed)
    if days and days < market.days:
        cut = market.warmup + days + 1
        market.prices, market.volumes = market.prices[:cut], market.volumes[:cut]
        market.days, market.phases = days, market.phases[:days]
        market.news = {d: v for d, v in market.news.items() if d <= days}
        market.dividends = {d: v for d, v in market.dividends.items() if d <= days}
        if market.macro:
            market.macro = {d: v for d, v in market.macro.items() if d <= days}
        if market.dates:
            market.dates = market.dates[:cut]
    elif days and days > market.days:
        raise ValueError(f"{cfg['id']} 只有 {market.days} 天，要求 {days} 天")
    return market


def load_market(name_or_path: str, seed: int | None = None, days: int | None = None) -> Market:
    return build_market(market_config(name_or_path), seed, days)


def filter_news(news: Sequence[Mapping[str, str]], channels: Sequence[str]) -> list[str]:
    """代理人只看得到自己客群的資訊管道。"""
    return [n["text"] for n in news if n["channel"] in channels]

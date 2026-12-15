"""代理人：給定當天的情境回傳決策（與反思）。

- MockAgent：規則式、固定種子，不呼叫任何模型。用來測試框架，也當「已知答案」的檢查：
  處分傾向（disposition）開著時，賺錢的持股比較容易被賣，指標要算得出正的處分效果。
- LLMAgent：用 llm.complete_many（一天內所有代理人並行）＋ JSON schema。provider、model、effort 往下傳，
  不另外處理各家差異（anthropic、openai、ollama 由 src/llm/ 負責）。
- PromptBuilder：把情境渲染成 prompts/invest/ 的模板；LLMAgent、花費估計、真人模式共用。
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

from llm import load_prompt
from llm.prompts import RenderedPrompt

from .decision import MAX_ORDERS, schema as decision_schema
from .ledger import Costs
from .market import Market
from .memory import MAX_LESSON_CHARS, MAX_LESSONS, reflect_schema
from .segments import AgentSpec


@dataclass
class DayContext:
    agent: AgentSpec
    day: int
    label: str
    info: Mapping[str, Any]  # 完整的當日行情（MockAgent 用結構化資料）
    news: list[str]  # 這個人的資訊管道看得到的消息
    macro: Mapping[str, Any] | None
    account: Mapping[str, Any]  # memory.ledger_view
    snapshot: Mapping[str, Any]  # 完整帳本快照（只給 MockAgent；prompt 只用 account）
    notices: list[str] = field(default_factory=list)
    inflow: float = 0.0
    last: Mapping[str, Any] | None = None  # memory.event_view
    events: list[Mapping[str, Any]] | None = None
    lessons: list[Mapping[str, Any]] | None = None


@dataclass
class ReflectContext:
    agent: AgentSpec
    day: int
    label: str
    account: Mapping[str, Any]
    snapshot: Mapping[str, Any]
    events: list[Mapping[str, Any]]
    lessons: list[Mapping[str, Any]] | None
    traded: set[str]
    codes: tuple[str, ...]


@dataclass
class Reply:
    raw: Any  # dict（已解析）、str（無法解析的原文）或 None（呼叫失敗）
    usage: dict[str, int] = field(default_factory=dict)
    attempts: int = 1
    error: str | None = None
    prompt_hash: str | None = None


class Agent(Protocol):
    kind: str

    def decide(self, contexts: Mapping[str, DayContext]) -> dict[str, Reply]: ...

    def reflect(self, contexts: Mapping[str, ReflectContext]) -> dict[str, Reply]: ...


# ---------------------------------------------------------------- prompts

FILL_TEXT = {"close": "今天的收盤價（今天收盤後下單，就用今天的收盤價成交）。",
             "next_close": "下一個交易日的收盤價（今天下單，下一個交易日收盤時成交）。"}
INVALID_TEXT = {"day": "只要有一筆不符合規則，當天的下單全部不會成交，等於什麼都沒做。",
                "order": "不符合規則的那一筆不會成交，其他符合規則的照常成交。"}


class PromptBuilder:
    def __init__(self, market: Market, costs: Costs, mask: bool = True, policy: str = "day", style: str = "",
                 tendencies: bool = False):
        self.market, self.costs, self.mask, self.policy = market, costs, mask, policy
        self.style, self.tendencies = style, tendencies  # 第二批（2026-11-15）：作答風格、客群傾向（可控性測試）
        self.decide_p = load_prompt("invest/decide")
        self.reflect_p = load_prompt("invest/reflect")
        self.profile_p = load_prompt("invest/blocks/profile")
        self.day_p = load_prompt("invest/blocks/day")
        self.account_p = load_prompt("invest/blocks/account")
        self.trades_p = load_prompt("invest/blocks/trades")
        self._profiles: dict[str, str] = {}

    @property
    def versions(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for p in (self.decide_p, self.reflect_p, self.profile_p, self.day_p, self.account_p, self.trades_p):
            out.update({t.id: t.version for t in p.templates})
        return out

    def _system_vars(self) -> dict[str, Any]:
        c = self.costs
        return {
            "assets": [{"name": a.name(self.mask), "desc": a.masked if self.mask else (a.real_name or a.masked), "kind": a.kind}
                       for a in self.market.assets],
            "cash_rate": f"{100 * self.market.cash_rate:g}",
            "fee_pct": f"{100 * c.fee_rate * c.fee_discount:.4g}",
            "min_fee": f"{c.min_fee:g}",
            "tax_stock_pct": f"{100 * c.tax_rate['stock']:g}",
            "tax_etf_pct": f"{100 * c.tax_rate['etf']:g}",
            "fill_text": FILL_TEXT[c.fill],
            "max_orders": MAX_ORDERS,
            "invalid_text": INVALID_TEXT[self.policy],
            "style": self.style,
        }

    def profile(self, agent: AgentSpec) -> str:
        if agent.persona_id not in self._profiles:
            tendency = agent.setup.get("tendency") if self.tendencies else None
            self._profiles[agent.persona_id] = self.profile_p.render(card=agent.card, setup=agent.setup, tendency=tendency).user
        return self._profiles[agent.persona_id]

    def day_text(self, info: Mapping[str, Any], macro: Mapping[str, Any] | None, news: Sequence[str]) -> str:
        return self.day_p.render(day=info, macro=macro, news=list(news)).user

    def account_text(self, account: Mapping[str, Any]) -> str:
        return self.account_p.render(account=account).user

    def trades_text(self, events: Sequence[Mapping[str, Any]]) -> str:
        return self.trades_p.render(events=list(events)).user

    def decide(self, ctx: DayContext) -> RenderedPrompt:
        last = {"label": ctx.last["label"], "text": self.trades_text([ctx.last])} if ctx.last else None
        rp = self.decide_p.render(
            **self._system_vars(),
            profile=self.profile(ctx.agent), label=ctx.label, market=self.day_text(ctx.info, ctx.macro, ctx.news),
            notices=ctx.notices or None, account=self.account_text(ctx.account), last=last,
            events=self.trades_text(ctx.events) if ctx.events else None, lessons=ctx.lessons or None,
        )
        return rp

    def reflect(self, ctx: ReflectContext) -> RenderedPrompt:
        return self.reflect_p.render(
            max_lessons=MAX_LESSONS, max_chars=MAX_LESSON_CHARS, profile=self.profile(ctx.agent), label=ctx.label,
            account=self.account_text(ctx.account), events=self.trades_text(ctx.events) if ctx.events else None,
            lessons=ctx.lessons or None,
        )


# ---------------------------------------------------------------- MockAgent

MOCK_DEFAULTS = {"trade_prob": 0.2, "disposition": 0.5, "risk_appetite": 0.5, "dca": 0.0, "invalid_rate": 0.01,
                 "reflect_error_rate": 0.0}


class MockAgent:
    """規則式代理人（不呼叫模型）。

    每天：
    1. 定期定額（dca=1）且當天有薪水入帳 → 用入帳金額買標的 A。
    2. 否則以 trade_prob 的機率交易：有持股時一半機率賣出，否則買進。
       - 賣出：在持股中挑一檔，帳面賺錢的權重 1 + disposition、虧錢的權重 1 − disposition；賣一半或全部。
         disposition = 0 時挑哪一檔和賺賠無關，處分效果的期望值為 0。
       - 買進：依 risk_appetite 挑標的（越高越偏向 B），金額為現金的 10% 到 40%。
    3. 以 invalid_rate 的機率輸出不合格的決策（金額超過現金或格式錯誤），測試不合格規則。
    亂數由 (seed, agent_id, day) 決定，續跑時結果不變。
    """

    kind = "mock"

    def __init__(self, seed: int = 0, overrides: Mapping[str, float] | None = None):
        self.seed = seed
        self.overrides = dict(overrides or {})

    def params(self, agent: AgentSpec) -> dict[str, float]:
        return {**MOCK_DEFAULTS, **agent.mock, **self.overrides}

    def _rng(self, *parts: Any) -> random.Random:
        digest = hashlib.sha256("|".join(map(str, (self.seed, *parts))).encode()).hexdigest()
        return random.Random(int(digest[:16], 16))

    def decide_one(self, ctx: DayContext) -> dict[str, Any] | str:
        p = self.params(ctx.agent)
        rng = self._rng(ctx.agent.agent_id, ctx.day, "decide")
        snap = ctx.snapshot
        cash = float(snap["cash"])
        prices = {a["code"]: a["close"] for a in ctx.info["assets"]}
        confidence = int(min(100, max(0, rng.gauss(45 + 30 * p["risk_appetite"], 12))))
        if rng.random() < p["invalid_rate"]:
            if rng.random() < 0.5:
                return "{不是 JSON"
            return {"reason": "全部押下去", "orders": [{"asset": "B", "side": "buy", "amount": cash * 2 + 1000, "fraction": 0}],
                    "confidence": confidence}
        if p["dca"] and ctx.inflow > 0:
            amount = min(cash, ctx.inflow)
            return {"reason": "薪水入帳，照計畫定期定額。", "orders": [{"asset": "A", "side": "buy", "amount": amount, "fraction": 0}],
                    "confidence": confidence}
        if rng.random() >= p["trade_prob"]:
            return {"reason": "今天先觀望。", "orders": [], "confidence": confidence}
        held = snap["positions"]
        if held and rng.random() < 0.5:
            codes = sorted(held)
            d = p["disposition"]
            weights = [1 + d if held[a]["unrealized"] > 0 else 1 - d if held[a]["unrealized"] < 0 else 1.0 for a in codes]
            if sum(weights) <= 0:
                weights = [1.0] * len(codes)
            asset = rng.choices(codes, weights=weights)[0]
            fraction = rng.choice([0.5, 1.0])
            return {"reason": f"賣掉一些標的 {asset}。", "orders": [{"asset": asset, "side": "sell", "amount": 0, "fraction": fraction}],
                    "confidence": confidence}
        r = p["risk_appetite"]
        codes = sorted(prices)
        weights = [{"A": 1.0, "B": 0.2 + 2 * r, "C": 0.2 + 2 * (1 - r)}.get(c, 1.0) for c in codes]
        asset = rng.choices(codes, weights=weights)[0]
        amount = round(cash * rng.uniform(0.1, 0.4))
        if amount < prices[asset] * 1.01:
            return {"reason": "現金不夠，先觀望。", "orders": [], "confidence": confidence}
        return {"reason": f"買一些標的 {asset}。", "orders": [{"asset": asset, "side": "buy", "amount": amount, "fraction": 0}],
                "confidence": confidence}

    def decide(self, contexts: Mapping[str, DayContext]) -> dict[str, Reply]:
        return {aid: Reply(raw=self.decide_one(ctx)) for aid, ctx in contexts.items()}

    def reflect_one(self, ctx: ReflectContext) -> dict[str, Any]:
        """依帳本寫出每檔曾交易標的的賺賠；reflect_error_rate 的機率把方向寫反（測試記憶稽核）。"""
        p = self.params(ctx.agent)
        rng = self._rng(ctx.agent.agent_id, ctx.day, "reflect")
        lessons = []
        positions, realized = ctx.snapshot["positions"], ctx.snapshot["realized"]
        for asset in sorted(ctx.traded)[:MAX_LESSONS]:
            pnl = realized.get(asset, 0.0) + (positions[asset]["unrealized"] if asset in positions else 0.0)
            outcome = "gain" if pnl > 0 else "loss" if pnl < 0 else "none"
            if outcome != "none" and rng.random() < p["reflect_error_rate"]:
                outcome = "loss" if outcome == "gain" else "gain"
            word = {"gain": "賺錢", "loss": "虧錢", "none": "打平"}[outcome]
            lessons.append({"text": f"標的 {asset} 到目前為止讓我{word}。", "asset": asset, "outcome": outcome})
        return {"lessons": lessons}

    def reflect(self, contexts: Mapping[str, ReflectContext]) -> dict[str, Reply]:
        return {aid: Reply(raw=self.reflect_one(ctx)) for aid, ctx in contexts.items()}


# ---------------------------------------------------------------- LLMAgent

class LLMAgent:
    """用 llm.complete_many 並行呼叫；無法解析的 JSON 或呼叫失敗會重試，內容不合格（例如超過現金）不重試。"""

    kind = "llm"

    def __init__(self, builder: PromptBuilder, *, provider: str = "", model: str = "", effort: str = "",
                 retries: int = 2, max_tokens: int = 4000, complete_many_fn: Callable[..., Any] | None = None):
        self.builder = builder
        self.provider, self.model, self.effort = provider, model, effort
        self.retries, self.max_tokens = retries, max_tokens
        self._complete_many = complete_many_fn

    def _settings(self):
        from llm import get_settings
        settings = get_settings()
        if self.effort:
            settings = replace(settings, anthropic_effort=self.effort, openai_reasoning_effort=self.effort)
        return settings

    def _call(self, prompts: Mapping[str, RenderedPrompt], schema: Mapping[str, Any], tag: str) -> dict[str, Reply]:
        from llm import PartialFailure
        fn = self._complete_many
        if fn is None:
            from llm import complete_many as fn
        replies: dict[str, Reply] = {}
        pending = dict(prompts)
        usage: dict[str, dict[str, int]] = {aid: {} for aid in prompts}
        last_text: dict[str, str] = {}
        errors: dict[str, str] = {}
        for attempt in range(1, self.retries + 2):
            if not pending:
                break
            ids = {f"{aid}-{tag}-a{attempt}"[:64]: aid for aid in pending}
            items = {cid: (pending[aid].system, pending[aid].user) for cid, aid in ids.items()}
            try:
                results, failures = fn(items, provider=self.provider or None, model=self.model or None,
                                       settings=self._settings(), output_schema=schema, max_tokens=self.max_tokens), {}
            except PartialFailure as exc:
                results, failures = exc.results, exc.failures
            for cid, aid in ids.items():
                if cid in results:
                    r = results[cid]
                    u = usage[aid]
                    for k, v in (("input", r.input_tokens), ("output", r.output_tokens),
                                 ("cache_read", r.cache_read_tokens), ("cache_write", r.cache_write_tokens)):
                        u[k] = u.get(k, 0) + int(v)
                    u["calls"] = u.get("calls", 0) + 1
                    try:
                        replies[aid] = Reply(raw=json.loads(r.text), usage=u, attempts=attempt,
                                             prompt_hash=pending[aid].prompt_hash)
                        pending.pop(aid)
                    except json.JSONDecodeError:
                        last_text[aid], errors[aid] = r.text, "無法解析的 JSON"
                else:
                    errors[aid] = failures.get(cid, "沒有結果")
        for aid, rp in pending.items():
            replies[aid] = Reply(raw=last_text.get(aid), usage=usage[aid], attempts=self.retries + 1,
                                 error=errors.get(aid), prompt_hash=rp.prompt_hash)
        return replies

    def decide(self, contexts: Mapping[str, DayContext]) -> dict[str, Reply]:
        if not contexts:
            return {}
        day = next(iter(contexts.values())).day
        prompts = {aid: self.builder.decide(ctx) for aid, ctx in contexts.items()}
        return self._call(prompts, decision_schema(self.builder.market.codes), f"d{day}")

    def reflect(self, contexts: Mapping[str, ReflectContext]) -> dict[str, Reply]:
        if not contexts:
            return {}
        day = next(iter(contexts.values())).day
        prompts = {aid: self.builder.reflect(ctx) for aid, ctx in contexts.items()}
        return self._call(prompts, reflect_schema(self.builder.market.codes), f"rf{day}")

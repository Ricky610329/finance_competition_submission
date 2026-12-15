"""逐日模擬：每天所有代理人並行決策 → 帳本更新 → 記憶更新；輸出到 outputs/invest/<run_id>/，可續跑。

輸出：
- market.jsonl：每天的行情、消息、總經、所屬分段
- decisions.jsonl：每天每人的決策、理由、信心、合格與否、成交明細（含成交前的持股與成本，算處分效果用）、檢索到哪些事件
- ledger.jsonl：每天每人的帳本快照（現金、持股、成本、損益、淨值、成本）
- memory.jsonl：反思摘要與記憶稽核
- run.json：設定、代理人、prompt 版本、用量、進度
- state.json：續跑用的完整狀態（帳本、記憶、用量、最後完成的天數）

同一個 run_id 已有 state.json 時從最後完成的天數接著跑；全部跑完就直接沿用。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from . import OUTPUTS
from .agents import Agent, DayContext, LLMAgent, MockAgent, PromptBuilder, ReflectContext, Reply
from .decision import Verdict, decision_record, execute, parse, validate
from .ledger import Costs, Ledger, load_costs
from .market import Market, filter_news, load_market
from .memory import MEMORY_MODES, AgentMemory, audit, event_view, ledger_view
from .segments import AgentSpec, build_agents, load_segments

FILES = ("decisions.jsonl", "ledger.jsonl", "memory.jsonl")
SALIENT_MOVE_PCT = 2.0  # 今天漲跌超過這個幅度的標的，檢索時算「相關」


@dataclass(frozen=True)
class SimConfig:
    segments: str = "segments"  # configs/invest/<名稱>.yaml
    market: str = "synthetic_cycle"  # configs/invest/markets/<名稱>.yaml
    days: int = 0  # 0 ＝ 行情設定的全部天數
    market_seed: int = -1  # -1 ＝ 用行情設定裡的 seed
    seed: int = 0  # MockAgent 的亂數；LLM 不受影響
    agents_per_segment: int = 0  # 0 ＝ 用客群設定的 agents_per_segment
    reps: int = 1  # 同一位代理人的獨立重複（可重複性用，不是更多投資人）
    agent: str = "mock"  # mock | llm
    provider: str = ""  # llm：anthropic | openai | ollama；空字串 ＝ .env 的預設
    model: str = ""
    effort: str = ""  # llm：low | medium | high；空字串 ＝ .env 的預設
    memory: str = "full"  # none | ledger | full
    mask: bool = True
    reflect_every: int = 10  # 每 K 天反思一次（只在 memory=full）
    retrieve_k: int = 3  # 每天檢索幾則過去事件（只在 memory=full）
    policy: str = "day"  # 不合格時：day ＝ 整筆作廢；order ＝ 只作廢該單
    fill: str = ""  # 空字串 ＝ costs.yaml 的設定；close | next_close
    mock: tuple[tuple[str, float], ...] = ()  # MockAgent 參數覆寫，例如 (("disposition", 0.0),)
    style: str = ""  # "" | intuitive：決策 prompt 加「跟著直覺」（第二批，2026-11-15）
    tendencies: bool = False  # 人格卡加客群傾向的白話描述（可控性測試，不算重現）
    tag: str = ""

    def __post_init__(self):
        if self.memory not in MEMORY_MODES:
            raise ValueError(f"memory 必須是 {MEMORY_MODES} 之一")
        if self.agent not in ("mock", "llm"):
            raise ValueError("agent 必須是 mock 或 llm")

    @property
    def run_id(self) -> str:
        parts = [self.market, f"d{self.days or 'all'}"]
        if self.segments != "segments":
            parts.append(self.segments)
        if self.agents_per_segment:
            parts.append(f"n{self.agents_per_segment}")
        if self.reps > 1:
            parts.append(f"x{self.reps}")
        if self.agent == "mock":
            parts.append("mock" + "".join(f"-{k}{v:g}" for k, v in self.mock) + f"-s{self.seed}")
        else:
            parts.append("-".join(x for x in ("llm", self.provider, self.model.replace(":", "_").replace("/", "_"),
                                               f"e{self.effort}" if self.effort else "") if x))
        parts.append(f"mem-{self.memory}")
        if self.memory == "full":
            parts.append(f"rf{self.reflect_every}-k{self.retrieve_k}")
        if not self.mask:
            parts.append("nomask")
        if self.market_seed >= 0:
            parts.append(f"ms{self.market_seed}")
        if self.policy != "day":
            parts.append(f"inv-{self.policy}")
        if self.fill:
            parts.append(f"fill-{self.fill}")
        if self.style:
            parts.append(f"style-{self.style}")
        if self.tendencies:
            parts.append("tend")
        return "_".join(parts + ([self.tag] if self.tag else []))


def _r5(info: Mapping[str, Any]) -> dict[str, float]:
    return {a["code"]: a["r5_pct"] for a in info["assets"]}


def cash_flows(led: Ledger, market: Market, day: int, inflow: Mapping[str, Any], mask: bool = True
               ) -> tuple[dict[str, float], list[str]]:
    """每天交易前的現金流：利息（前一天的現金）、配息（前一天收盤的持股）、薪水入帳。回傳 (金額, 帳戶通知)。"""
    dividends = market.dividends.get(day, {})
    notes = [f"收到{market.asset(code).name(mask)}的配息 {led.shares(code) * cash:,.0f} 元。"
             for code, cash in dividends.items() if led.shares(code)]
    flows = {"interest": led.accrue_interest(market.cash_rate), "dividends": led.pay_dividends(dividends), "inflow": 0.0}
    if inflow.get("amount") and day % int(inflow.get("every", 20)) == 0:
        led.deposit(float(inflow["amount"]))
        flows["inflow"] = float(inflow["amount"])
        notes.append(f"今天薪水入帳，{int(inflow['amount']):,} 元已撥進帳戶。")
    return flows, notes


class Simulation:
    def __init__(self, config: SimConfig, *, agent: Agent | None = None, out_dir: Path | None = None,
                 personas: Sequence[Mapping[str, Any]] | None = None, life: Mapping[str, Mapping[str, Any]] | None = None,
                 costs: Costs | None = None, write: bool = True):
        self.config = config
        self.market: Market = load_market(config.market, seed=None if config.market_seed < 0 else config.market_seed,
                                          days=config.days or None)
        costs = costs or load_costs()
        self.costs = replace(costs, fill=config.fill) if config.fill else costs
        meta, self.segments = load_segments(config.segments)
        if personas is None or life is None:
            from memory.layers import load_layer
            from personas.store import load_persona_set
            personas = load_persona_set(meta["persona_set"]) if personas is None else personas
            life = load_layer(meta["persona_set"], meta["life_layer"]) if life is None else life
        per = config.agents_per_segment or int(meta.get("agents_per_segment", 4))
        self.agents: list[AgentSpec] = build_agents(personas, life, self.segments, per, int(meta.get("select_seed", 0)),
                                                    config.reps)
        if meta.get("only_segments"):  # 選用：先照完整客群清單挑人（人格和預設相同），再只留這幾群（機制檢查用，預設沒有這個鍵）
            self.agents = [a for a in self.agents if a.segment in set(meta["only_segments"])]
        self.meta = meta
        self.builder = PromptBuilder(self.market, self.costs, config.mask, config.policy, config.style, config.tendencies)
        if agent is None:
            agent = (MockAgent(config.seed, dict(config.mock)) if config.agent == "mock" else
                     LLMAgent(self.builder, provider=config.provider, model=config.model, effort=config.effort))
        self.agent = agent
        self.write = write
        self.out = out_dir or (OUTPUTS / config.run_id)
        self.kinds = {a.code: a.kind for a in self.market.assets}
        self.ledgers: dict[str, Ledger] = {}
        self.memories: dict[str, AgentMemory] = {}
        self.pending: dict[str, list[dict[str, Any]]] = {}  # fill=next_close：昨天下的單
        self.usage: dict[str, int] = {}
        self.day = 0
        self.initial: dict[str, Any] = {}

    # ------------------------------------------------------------ 狀態
    def _init_state(self) -> None:
        prices0 = self.market.prices_on(0)
        for a in self.agents:
            led = Ledger(a.setup["capital"], self.costs, self.kinds)
            start = {}
            for code, frac in a.setup["start_holdings"].items():
                shares = int(math.floor(a.setup["capital"] * float(frac) / prices0[code]))
                led.seed_position(code, shares, prices0[code])
                led.cash -= shares * prices0[code]
                start[code] = {"shares": shares, "avg_cost": prices0[code]}
            mem = AgentMemory(traded=set(start), nav_history=[(0, round(led.nav(prices0), 2))])
            self.ledgers[a.agent_id], self.memories[a.agent_id] = led, mem
            self.initial[a.agent_id] = {"cash": round(led.cash, 4), "positions": start, "inflow": a.setup["inflow"],
                                        "capital": a.setup["capital"]}
        self.day = 0

    def _state(self) -> dict[str, Any]:
        return {"day": self.day, "config_digest": self.config_digest, "usage": self.usage, "initial": self.initial,
                "ledgers": {k: v.to_dict() for k, v in self.ledgers.items()},
                "memories": {k: v.to_dict() for k, v in self.memories.items()}, "pending": self.pending}

    def _load_state(self, data: Mapping[str, Any]) -> None:
        self.day, self.usage, self.initial = int(data["day"]), dict(data["usage"]), dict(data["initial"])
        self.ledgers = {k: Ledger.from_dict(v, self.costs) for k, v in data["ledgers"].items()}
        self.memories = {k: AgentMemory.from_dict(v) for k, v in data["memories"].items()}
        self.pending = {k: list(v) for k, v in data["pending"].items()}

    @property
    def config_digest(self) -> str:
        payload = json.dumps({"config": asdict(self.config), "agents": [a.agent_id + a.segment for a in self.agents],
                              "market": self.market.digest, "costs": asdict(self.costs)}, sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    # ------------------------------------------------------------ 主流程
    def run(self, until: int | None = None) -> Path:
        """跑到第 until 天（預設全部）；已有 state.json 時接著跑。回傳輸出資料夾。"""
        last = min(until or self.market.days, self.market.days)
        state_path = self.out / "state.json"
        if self.write and state_path.exists():
            saved = json.loads(state_path.read_text(encoding="utf-8"))
            if saved["config_digest"] != self.config_digest:
                raise RuntimeError(f"{self.out.name} 已存在但設定或行情不同；請換 --tag 另開一個 run")
            run_meta = json.loads((self.out / "run.json").read_text(encoding="utf-8"))
            if self.config.agent == "llm" and run_meta.get("prompt_versions") != self.builder.versions:
                raise RuntimeError(f"{self.out.name} 已存在但 prompt 已改版；請換 --tag 另開一個 run")
            self._load_state(saved)
            self._truncate_outputs(self.day)
        else:
            self._init_state()
            if self.write:
                self.out.mkdir(parents=True, exist_ok=True)
                for name in FILES:
                    (self.out / name).write_text("", encoding="utf-8")
                _write_jsonl(self.out / "market.jsonl", self.market.records(self.config.mask), mode="w")
        for day in range(self.day + 1, last + 1):
            rows = self.step(day)
            if self.write:
                for name, recs in rows.items():
                    _write_jsonl(self.out / name, recs)
                self.day = day
                _atomic_json(state_path, self._state())
                self._write_run_meta(status="complete" if day == self.market.days else "partial")
            else:
                self.day = day
        if self.write and self.day == self.market.days:
            self._write_run_meta(status="complete")
        return self.out

    def _truncate_outputs(self, day: int) -> None:
        """中斷時可能多寫了半天的紀錄：只留 day 以前的。"""
        for name in FILES:
            path = self.out / name
            if not path.exists():
                continue
            keep = [line for line in path.read_text(encoding="utf-8").splitlines() if line and json.loads(line)["day"] <= day]
            path.write_text("".join(x + "\n" for x in keep), encoding="utf-8", newline="\n")

    def _write_run_meta(self, status: str) -> None:
        meta = {
            "run_id": self.config.run_id,
            "config": asdict(self.config),
            "status": status,
            "days_done": self.day,
            "days": self.market.days,
            "market": {"id": self.market.id, "digest": self.market.digest, "seed": self.market.seed,
                       "codes": list(self.market.codes), "kinds": self.kinds, "cash_rate": self.market.cash_rate},
            "costs": asdict(self.costs),
            "segments": {s.id: {"name": s.name, "design_biases": list(s.design_biases), "mock": dict(s.mock)}
                         for s in self.segments},
            "agents": [{"agent_id": a.agent_id, "persona_id": a.persona_id, "segment": a.segment, "rep": a.rep,
                        **self.initial.get(a.agent_id, {})} for a in self.agents],
            "prompt_versions": self.builder.versions,
            "agent_kind": self.agent.kind,
            "usage": self.usage,
            "config_digest": self.config_digest,
        }
        _atomic_json(self.out / "run.json", meta)

    # ------------------------------------------------------------ 一天
    def step(self, day: int) -> dict[str, list[dict[str, Any]]]:
        cfg, market = self.config, self.market
        prices = market.prices_on(day)
        info = market.day_info(day, cfg.mask)
        r5 = _r5(info)
        flows: dict[str, dict[str, float]] = {}
        notices: dict[str, list[str]] = {}
        executions: dict[str, dict[str, Any]] = {}

        # 1. 現金流：利息（前一天的現金）、配息（前一天收盤的持股）、薪水
        for a in self.agents:
            flows[a.agent_id], notices[a.agent_id] = cash_flows(self.ledgers[a.agent_id], market, day, a.setup["inflow"], cfg.mask)

        # 2. fill=next_close：昨天下的單用今天的收盤成交（重新檢查規則）
        for aid, orders in list(self.pending.items()):
            executions[aid] = self._execute_raw(aid, {"reason": "", "orders": orders, "confidence": 0}, prices, day)
        self.pending = {}

        # 3. 組情境、決策
        contexts = {a.agent_id: self._context(a, day, info, prices, notices[a.agent_id], flows[a.agent_id]["inflow"], r5)
                    for a in self.agents}
        replies = self.agent.decide(contexts)

        decisions, ledgers = [], []
        for a in self.agents:
            aid = a.agent_id
            reply = replies.get(aid) or Reply(raw=None, error="沒有回覆")
            self._add_usage(reply.usage)
            dec, fmt_errors = parse(reply.raw)
            led = self.ledgers[aid]
            verdict = validate(dec, led, prices, policy=cfg.policy, format_errors=fmt_errors)
            rec = decision_record(verdict)
            if self.costs.fill == "close":
                ex = self._execute(aid, verdict, prices, day)
                if ex["fills"]:
                    executions[aid] = _merge_exec(executions.get(aid), ex)
            elif verdict.accepted:
                self.pending[aid] = [asdict(o) for o in verdict.accepted]
            ex = executions.get(aid, {"positions_before": {}, "fills": []})
            snap = led.snapshot(prices)
            mem = self.memories[aid]
            mem.record(day, rec, ex["fills"], r5)
            mem.traded |= set(snap["positions"])
            mem.nav_history.append((day, snap["nav"]))
            ctx = contexts[aid]
            decisions.append({
                "day": day, "agent_id": aid, "persona_id": a.persona_id, "segment": a.segment, "rep": a.rep, **rec,
                "execution": ex, "pending": self.pending.get(aid, []), "attempts": reply.attempts, "error": reply.error,
                "raw": reply.raw if not isinstance(reply.raw, dict) else None, "usage": reply.usage,
                "retrieved": [e["day"] for e in ctx.events or []], "prompt_hash": reply.prompt_hash,
            })
            ledgers.append({"day": day, "agent_id": aid, "persona_id": a.persona_id, "segment": a.segment, "rep": a.rep,
                            **snap, "flows": flows[aid]})

        memory_rows = self._reflect(day, prices) if cfg.memory == "full" and cfg.reflect_every and day % cfg.reflect_every == 0 else []
        return {"decisions.jsonl": decisions, "ledger.jsonl": ledgers, "memory.jsonl": memory_rows}

    def _context(self, a: AgentSpec, day: int, info: Mapping[str, Any], prices: Mapping[str, float], notices: list[str],
                 inflow: float, r5: Mapping[str, float]) -> DayContext:
        cfg, market = self.config, self.market
        led, mem = self.ledgers[a.agent_id], self.memories[a.agent_id]
        snap = led.snapshot(prices)
        channels = a.setup["channels"]
        account = ledger_view(snap, mem, cfg.memory, market, cfg.mask)
        last = events = lessons = None
        if cfg.memory in ("ledger", "full") and mem.last:
            last = event_view(mem.last, market, day, cfg.mask)
        if cfg.memory == "full":
            salient = set(snap["positions"]) | {x["code"] for x in info["assets"] if abs(x["change_pct"]) >= SALIENT_MOVE_PCT}
            events = [event_view(e, market, day, cfg.mask) for e in mem.retrieve(day, salient, r5, cfg.retrieve_k)]
            lessons = list(mem.lessons)
        return DayContext(agent=a, day=day, label=info["label"], info=info, news=filter_news(info["news"], channels),
                          macro=info["macro"] if "macro" in channels else None, account=account, snapshot=snap,
                          notices=notices, inflow=inflow, last=last, events=events, lessons=lessons)

    def _execute(self, aid: str, verdict: Verdict, prices: Mapping[str, float], day: int) -> dict[str, Any]:
        led = self.ledgers[aid]
        before = {c: {"shares": p.shares, "avg_cost": round(p.avg_cost, 6), "price": prices[c]} for c, p in led.positions.items()}
        fills = [asdict(f) for f in execute(verdict, led, prices)]
        return {"day": day, "positions_before": before if fills else {}, "fills": fills}

    def _execute_raw(self, aid: str, raw: Mapping[str, Any], prices: Mapping[str, float], day: int) -> dict[str, Any]:
        dec, errs = parse(dict(raw))
        verdict = validate(dec, self.ledgers[aid], prices, policy=self.config.policy, format_errors=errs)
        ex = self._execute(aid, verdict, prices, day)
        ex["expired"] = verdict.errors
        return ex

    def _reflect(self, day: int, prices: Mapping[str, float]) -> list[dict[str, Any]]:
        cfg, market = self.config, self.market
        start = day - cfg.reflect_every
        contexts = {}
        for a in self.agents:
            led, mem = self.ledgers[a.agent_id], self.memories[a.agent_id]
            snap = led.snapshot(prices)
            window = [event_view(e, market, day, cfg.mask) for e in mem.events if start < e["day"] <= day]
            contexts[a.agent_id] = ReflectContext(agent=a, day=day, label=market.day_info(day, cfg.mask)["label"],
                                                  account=ledger_view(snap, mem, "full", market, cfg.mask), snapshot=snap,
                                                  events=window, lessons=list(mem.lessons) or None, traded=set(mem.traded),
                                                  codes=market.codes)
        replies = self.agent.reflect(contexts)
        rows = []
        for a in self.agents:
            aid = a.agent_id
            reply = replies.get(aid) or Reply(raw=None, error="沒有回覆")
            self._add_usage(reply.usage)
            mem, led = self.memories[aid], self.ledgers[aid]
            lessons, error = _parse_lessons(reply.raw, market.codes)
            row: dict[str, Any] = {"day": day, "agent_id": aid, "segment": a.segment, "rep": a.rep, "kind": "reflection",
                                   "valid": error is None, "error": error or reply.error, "attempts": reply.attempts,
                                   "usage": reply.usage}
            if error is None:
                row["limits"] = mem.set_lessons(lessons, day)
                row["lessons"] = mem.lessons
                row["audit"] = audit(mem.lessons, led, prices, mem.traded, market.codes)
            else:
                row["lessons"] = mem.lessons  # 不合格就保留舊的
                row["raw"] = reply.raw if not isinstance(reply.raw, dict) else None
            rows.append(row)
        return rows

    def _add_usage(self, usage: Mapping[str, int] | None) -> None:
        for k, v in (usage or {}).items():
            self.usage[k] = self.usage.get(k, 0) + int(v)


def _merge_exec(a: Mapping[str, Any] | None, b: Mapping[str, Any]) -> dict[str, Any]:
    if not a or not a.get("fills"):
        return dict(b)
    return {"day": b["day"], "positions_before": a["positions_before"], "fills": [*a["fills"], *b["fills"]]}


def _parse_lessons(raw: Any, codes: Sequence[str]) -> tuple[list[dict[str, Any]], str | None]:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return [], "反思不是 JSON"
    if not isinstance(raw, Mapping) or not isinstance(raw.get("lessons"), list):
        return [], "反思缺少 lessons"
    out = []
    for item in raw["lessons"]:
        if not isinstance(item, Mapping) or not isinstance(item.get("text"), str):
            return [], "反思格式錯誤"
        out.append({"text": item["text"], "asset": item.get("asset", "none"), "outcome": item.get("outcome", "none")})
    return out, None


def _write_jsonl(path: Path, records: Sequence[Mapping[str, Any]], mode: str = "a") -> None:
    with path.open(mode, encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, default=_json_default) + "\n")


def _json_default(x: Any) -> Any:
    if isinstance(x, set):
        return sorted(x)
    if hasattr(x, "item"):
        return x.item()
    raise TypeError(f"無法序列化 {type(x)}")


def _atomic_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=_json_default) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


# ---------------------------------------------------------------- 花費估計

PRICES = {  # 美元／每百萬 tokens
    "haiku": {"input": 0.10, "output": 0.50, "cache_read": 0.01, "cache_write": 0.125},
}
CHARS_PER_TOKEN = 2.8  # 中文約每 2.8 字元 1 token（專案慣例）
CACHE_MIN_TOKENS = 512  # Haiku 的快取前綴下限
# 每次呼叫的輸出 tokens（含推理）：high 取自 outputs/survey 過去 55,779 次 Haiku high 呼叫的平均 1,145；
# medium、low 為假設，待第一次小批次施測後更新
# medium：2026-11-15 試跑（pilot2，25 次決策）實測平均 386，取 400；high、low 仍是假設或舊資料
OUTPUT_TOKENS = {"high": 1150, "medium": 400, "low": 300, "": 1150}
REFLECT_OUTPUT_EXTRA = 200  # 反思的輸出比決策多（幾條心得），假設


class _MeasuringAgent:
    """包住 MockAgent：照常用規則決策，同時把同一個情境渲染成 LLM 的 prompt，量字元數。"""

    kind = "mock"

    def __init__(self, inner: MockAgent, builder: PromptBuilder):
        self.inner, self.builder = inner, builder
        self.decide_sizes: list[tuple[int, int]] = []
        self.reflect_sizes: list[tuple[int, int]] = []

    @staticmethod
    def _size(rp) -> tuple[int, int]:
        return sum(len(s) for s in rp.system), len(rp.user)

    def decide(self, contexts):
        self.decide_sizes += [self._size(self.builder.decide(c)) for c in contexts.values()]
        return self.inner.decide(contexts)

    def reflect(self, contexts):
        self.reflect_sizes += [self._size(self.builder.reflect(c)) for c in contexts.values()]
        return self.inner.reflect(contexts)


def estimate(config: SimConfig, *, output_tokens: int | None = None, retry_rate: float = 0.02,
             personas=None, life=None) -> dict[str, Any]:
    """不呼叫模型的花費估計：用 MockAgent 在記憶體裡把整段跑一遍，每天把真正會送出的 prompt 渲染出來量長度。

    - 輸入 tokens ＝ 字元數 ÷ 2.8；system 前綴 ≥ 512 tokens 時假設快取命中（讀取約一成價），否則全價。
    - 輸出 tokens 依推理檔位（OUTPUT_TOKENS）；可用 output_tokens 覆寫。
    - 呼叫次數 ×（1 + retry_rate）估重試。provider 為 ollama 時花費記 0。
    """
    mock_cfg = replace(config, agent="mock")
    sim = Simulation(mock_cfg, personas=personas, life=life, write=False)
    meter = _MeasuringAgent(MockAgent(config.seed, dict(config.mock)), sim.builder)
    sim.agent = meter
    sim.run()
    out_tok = output_tokens or OUTPUT_TOKENS.get(config.effort, OUTPUT_TOKENS[""])

    def part(sizes: list[tuple[int, int]], extra_out: int) -> dict[str, float]:
        calls = len(sizes) * (1 + retry_rate)
        if not sizes:
            return {"calls": 0, "system_tokens": 0, "user_tokens_mean": 0, "input_tokens": 0, "output_tokens": 0}
        sys_tok = sum(s for s, _ in sizes) / len(sizes) / CHARS_PER_TOKEN
        user_tok = sum(u for _, u in sizes) / len(sizes) / CHARS_PER_TOKEN
        return {"calls": round(calls), "system_tokens": round(sys_tok), "user_tokens_mean": round(user_tok),
                "user_tokens_max": round(max(u for _, u in sizes) / CHARS_PER_TOKEN),
                "input_tokens": round(calls * (sys_tok + user_tok)), "system_total": calls * sys_tok,
                "user_total": calls * user_tok, "output_tokens": round(calls * (out_tok + extra_out))}

    dec, ref = part(meter.decide_sizes, 0), part(meter.reflect_sizes, REFLECT_OUTPUT_EXTRA)
    provider = config.provider or "anthropic"
    cost = 0.0
    cached = dec["system_tokens"] >= CACHE_MIN_TOKENS
    if provider != "ollama":
        p = PRICES["haiku"]
        for x in (dec, ref):
            if not x["calls"]:
                continue
            sys_rate = p["cache_read"] if cached else p["input"]
            cost += (x["system_total"] * sys_rate + x["user_total"] * p["input"] + x["output_tokens"] * p["output"]) / 1e6
    for x in (dec, ref):
        x.pop("system_total", None)
        x.pop("user_total", None)
    return {
        "run_id": replace(config, agent="llm").run_id if config.agent == "mock" else config.run_id,
        "provider": provider, "model": config.model or ("claude-haiku-5-5" if provider == "anthropic" else ""),
        "agents": len(sim.agents), "days": sim.market.days, "decide": dec, "reflect": ref,
        "output_tokens_per_call": out_tok, "system_cached": cached, "cost_usd": round(cost, 3),
        "note": "Haiku 價格：輸入 0.10、輸出 0.50、快取讀取 0.01 美元／百萬 tokens；ollama 記 0。" if provider != "ollama"
                else "本機 Ollama 不計費；tokens 供估計時間用。",
    }

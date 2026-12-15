"""從早期交易推論「可蒐集的客戶輪廓」，再只靠輪廓預測同一個人後半段的交易。哪些欄位帶得動訊號，就是值得蒐集的資訊。

設計、對應表、評分與成功標準（事先寫定）：docs/behavior-profile.md。欄位：data/reference/collectible_profile.yaml。
Prompt：prompts/behavior_profile/（infer = A 推論輪廓；predict = B 預測後半段）。

資料
- 步驟 0（已知答案）：V3 模擬 run 的 20 位代理人，前半 = 第 1 到 60 天，後半 = 第 61 到 120 天。
- 步驟 1（真人）：Liêu & Pelster 81 人，前半 = 第 1 到 7 期，後半 = 第 8 到 14 期。

模式（互斥；預設 --dry-run）
  --dry-run  只算呼叫數與花費，不呼叫 API
  --run      呼叫 API（Haiku、推理檔位 high）補齊缺的結果，再評分（ANTHROPIC_BATCH_HAIKU=true 走 Batch）
  --score    只讀快取評分（離線），寫 docs/experiments/behavior_profile_step{0,1}.json

  uv run python scripts/experiments/behavior_profile.py --step all --dry-run
  uv run python scripts/experiments/behavior_profile.py --step 0 --run --limit 4
  uv run python scripts/experiments/behavior_profile.py --step all --score
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lp_disposition as lp  # noqa: E402  （CSV 解析、遮蔽用的規則文字、花費估計、Spearman）

SCHEMA_PATH = ROOT / "data" / "reference" / "collectible_profile.yaml"
OUTPUTS = ROOT / "outputs" / "behavior_profile"
OUT_DIR = ROOT / "docs" / "experiments"
V3_RUN = ROOT / "outputs" / "invest" / "synthetic_cycle_dall_llm-emedium_mem-ledger_tend"

MODEL = "claude-haiku-5-5"
EFFORT = "high"
MAX_TOKENS = 16000
SAMPLES = 2  # A 與 B 每個（人、條件）的抽樣次數
STATS = ("trade_days", "sells", "buys", "gain_share", "cash_share")
ALPHA = 0.2  # 80% 區間
REPS = 2000
SEED = 0
RIDGE_LAMBDA = 1.0
NONINFERIORITY = 0.05  # P2：I − Q 的區間分數差上界要小於 N 分數的 5%
FORBIDDEN_IN_INFER = ("disposition", "bias", "predict", "forecast", "future", "later", "hypothes", "處分", "偏誤")
TENDENCY_FIELDS = ("loss_distress", "stop_rules")  # 由注入傾向衍生；步驟 0 的 Q 不給
DEFAULT_CONDITIONS = "N,Q,I,H,I-background,I-finance,I-knowledge,I-preference,I-habit"
STEPS = {"0": "s0", "1": "s1"}

# 輸出 tokens 估計（每次呼叫）：lp_disposition 的 medium 實測約 630（只有 12 個機率）、twin_self_T01 的 medium 實測約 1,433；
# high 沒有實測，假設為 medium 的 1.25 到 2.5 倍
OUT_TOKENS = {"low": 800, "mid": 1800, "high": 3600}


# ----------------------------------------------------------------------------------------------
# 欄位 schema
# ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Option:
    id: str
    zh: str
    en: str


@dataclass(frozen=True)
class Field:
    id: str
    group: str
    type: str  # single | multi
    ordinal: bool
    zh: str
    en: str
    options: tuple[Option, ...]

    @property
    def option_ids(self) -> tuple[str, ...]:
        return tuple(o.id for o in self.options)

    @property
    def is_multi(self) -> bool:
        return self.type == "multi"

    def label(self, option_id: str) -> str:
        return next(o.en for o in self.options if o.id == option_id)


@dataclass(frozen=True)
class Schema:
    version: int
    groups: tuple[str, ...]
    fields: tuple[Field, ...]
    confidence: tuple[str, ...]

    def field(self, fid: str) -> Field:
        return next(f for f in self.fields if f.id == fid)

    def group_fields(self, group: str) -> tuple[Field, ...]:
        return tuple(f for f in self.fields if f.group == group)


def load_schema(path: Path = SCHEMA_PATH) -> Schema:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    groups = tuple(raw["groups"])
    fields = []
    for f in raw["fields"]:
        options = tuple(Option(str(o["id"]), str(o["zh"]), str(o["en"])) for o in f["options"])
        fields.append(Field(f["id"], f["group"], f["type"], bool(f["ordinal"]), f["zh"], f["en"], options))
    schema = Schema(int(raw["version"]), groups, tuple(fields), tuple(str(c["id"]) for c in raw["confidence_levels"]))
    validate_schema(schema)
    return schema


def validate_schema(schema: Schema) -> None:
    ids = [f.id for f in schema.fields]
    if len(set(ids)) != len(ids):
        raise ValueError("欄位 id 重複")
    for f in schema.fields:
        if f.group not in schema.groups:
            raise ValueError(f"{f.id}：未知的組 {f.group}")
        if f.type not in ("single", "multi"):
            raise ValueError(f"{f.id}：type 必須是 single 或 multi")
        if len(f.options) < 2 or len(set(f.option_ids)) != len(f.options):
            raise ValueError(f"{f.id}：選項至少 2 個且不能重複")
        if f.is_multi and f.ordinal:
            raise ValueError(f"{f.id}：複選欄位不能是序位")
        for o in f.options:
            if not re.fullmatch(r"[A-Za-z0-9_]+", o.id) or not o.zh or not o.en:
                raise ValueError(f"{f.id}：選項 {o.id!r} 的 id 必須是 ASCII，且要有 zh 與 en")
    for g in schema.groups:
        if not re.fullmatch(r"[a-z]+", g) or not schema.group_fields(g):
            raise ValueError(f"組 {g} 沒有欄位，或 id 不是小寫英文")


def fields_for_prompt(schema: Schema) -> list[dict[str, Any]]:
    return [{"id": f.id, "type": f.type, "question": f.en, "options": [{"id": o.id, "en": o.en} for o in f.options]} for f in schema.fields]


# 欄位超過這個數目時改用扁平清單格式：MiFID 的 28 欄寫成 28 個巢狀物件（即使不放 enum）會被 API 以
# 「compiled grammar is too large」拒絕（2026-11-17 試跑）。清單格式只有一種物件 {id, answer[], confidence}，
# 題號與選項是否合法由 parse_profile 在程式裡檢查（不合法的欄位丟掉）。步驟 0、1 只有 19 欄，維持原格式。
ENUM_FIELD_LIMIT = 20


def infer_output_schema(schema: Schema) -> dict[str, Any]:
    """A 的結構化輸出。API 不接受 maxItems / minItems / minimum / maximum，所以只用 enum 與型別，其餘在程式裡檢查。"""
    if len(schema.fields) > ENUM_FIELD_LIMIT:
        entry = {
            "type": "object",
            "properties": {"id": {"type": "string"}, "answer": {"type": "array", "items": {"type": "string"}},
                           "confidence": {"type": "string"}},
            "required": ["id", "answer", "confidence"],
            "additionalProperties": False,
        }
        return {"type": "object", "properties": {"answers": {"type": "array", "items": entry}}, "required": ["answers"],
                "additionalProperties": False}
    props = {}
    use_enum = True
    for f in schema.fields:
        enum = {"type": "string", "enum": list(f.option_ids)} if use_enum else {"type": "string"}
        props[f.id] = {
            "type": "object",
            "properties": {
                "answer": {"type": "array", "items": enum} if f.is_multi else enum,
                "confidence": {"type": "string", "enum": list(schema.confidence)} if use_enum else {"type": "string"},
            },
            "required": ["answer", "confidence"],
            "additionalProperties": False,
        }
    return {"type": "object", "properties": props, "required": [f.id for f in schema.fields], "additionalProperties": False}


def predict_output_schema(stats: Sequence[str] = STATS) -> dict[str, Any]:
    stat = {
        "type": "object",
        "properties": {"point": {"type": "number"}, "low": {"type": "number"}, "high": {"type": "number"}},
        "required": ["point", "low", "high"],
        "additionalProperties": False,
    }
    return {"type": "object", "properties": {s: stat for s in stats}, "required": list(stats), "additionalProperties": False}


def parse_profile(text: str, schema: Schema) -> dict[str, Any]:
    """A 的輸出（JSON 字串）→ {"answers": {欄位: (選項 id, …)}, "confidence": {欄位: 等級}, "invalid_fields": [欄位]}。

    解析失敗 → answers 為空。某欄不在選項內 → 只丟掉該欄；複選會去重並丟掉不在選項內的項，剩零個就丟掉該欄。
    """
    out: dict[str, Any] = {"answers": {}, "confidence": {}, "invalid_fields": []}
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        out["parse_error"] = True
        return out
    if not isinstance(data, dict):
        out["parse_error"] = True
        return out
    if isinstance(data.get("answers"), list):  # 扁平清單格式（欄位多時）→ 轉回 {欄位: {answer, confidence}}
        by_id: dict[str, Any] = {}
        multi = {f.id for f in schema.fields if f.is_multi}
        for e in data["answers"]:
            if not isinstance(e, dict) or not isinstance(e.get("id"), str) or e["id"] in by_id:
                continue
            ans = e.get("answer")
            if e["id"] not in multi and isinstance(ans, list):
                ans = ans[0] if len(ans) == 1 else None  # 單選題只能有一個選項
            by_id[e["id"]] = {"answer": ans, "confidence": e.get("confidence")}
        data = by_id
    for f in schema.fields:
        entry = data.get(f.id)
        ans = entry.get("answer") if isinstance(entry, dict) else None
        if f.is_multi:
            vals = [a for a in dict.fromkeys(ans) if a in f.option_ids] if isinstance(ans, list) and all(isinstance(a, str) for a in ans) else []
            vals = tuple(o for o in f.option_ids if o in vals)  # 依選項順序排，之後版面固定
        else:
            vals = (ans,) if isinstance(ans, str) and ans in f.option_ids else ()
        if not vals:
            out["invalid_fields"].append(f.id)
            continue
        out["answers"][f.id] = vals
        conf = entry.get("confidence")
        out["confidence"][f.id] = conf if conf in schema.confidence else None
    return out


def bounds_for(person: "Person") -> dict[str, tuple[float, float]]:
    top = float(person.n_units * person.n_assets)
    return {"trade_days": (0.0, float(person.n_units)), "sells": (0.0, top), "buys": (0.0, top), "gain_share": (0.0, 1.0), "cash_share": (0.0, 1.0)}


def parse_forecast(text: str, bounds: Mapping[str, tuple[float, float]], stats: Sequence[str] = STATS) -> tuple[dict[str, tuple[float, float, float]], int]:
    """B 的輸出 → ({統計量: (point, low, high)}, 修補次數)。

    缺漏或不是數字的統計量不收；範圍外的值截到合理範圍（計一次）；low > high 對調（計一次）；
    point 在區間外就把區間擴到包含它（計一次）。
    """
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return {}, 0
    if not isinstance(data, dict):
        return {}, 0
    out: dict[str, tuple[float, float, float]] = {}
    repairs = 0
    for s in stats:
        e = data.get(s)
        if not isinstance(e, dict):
            continue
        vals = []
        for k in ("point", "low", "high"):
            v = e.get(k)
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
                vals = None
                break
            vals.append(float(v))
        if vals is None:
            continue
        lo_b, hi_b = bounds[s]
        clipped = [min(max(v, lo_b), hi_b) for v in vals]
        repairs += clipped != vals
        point, low, high = clipped
        if low > high:
            low, high = high, low
            repairs += 1
        if not low <= point <= high:
            low, high = min(low, point), max(high, point)
            repairs += 1
        out[s] = (point, low, high)
    return out, repairs


# ----------------------------------------------------------------------------------------------
# 人與資料：前半段、後半段、答案
# ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Truth:
    """value：Q 條件給的值（空 = 不給）；ok：復原檢查接受的選項。複選欄位的 value 與 ok 都是真實集合。"""

    value: tuple[str, ...]
    ok: tuple[str, ...]


def truth(value: str | Sequence[str] | None, ok: Sequence[str] | None = None) -> Truth:
    v = () if value is None else ((value,) if isinstance(value, str) else tuple(value))
    return Truth(v, tuple(ok) if ok is not None else v)


@dataclass
class Person:
    pid: str
    step: str  # s0 | s1
    group: str  # 步驟 0 的客群、步驟 1 的處理組（只用來交錯抽樣與描述）
    unit: str  # period | day
    n_units: int  # 後半段的期（日）數
    n_assets: int
    ranking: str | None
    front: str  # 前半段紀錄（A 與 H 看到的文字）
    market: str  # 後半段行情
    start: str  # 後半段開頭的持股、成本、現金
    truth: dict[str, Truth]
    stats: dict[str, float]  # 後半段的真實統計量（NaN = 未定義）
    front_stats: dict[str, float]  # 前半段的同樣統計量（lin 基準的特徵）
    tendency_excluded: tuple[str, ...] = ()  # 不給 Q 的欄位

    @property
    def q_fields(self) -> dict[str, tuple[str, ...]]:
        return {f: t.value for f, t in self.truth.items() if t.value and f not in self.tendency_excluded}


def age_band(age: float) -> str:
    for hi, band in ((25, "18_24"), (35, "25_34"), (45, "35_44"), (55, "45_54"), (65, "55_64")):
        if age < hi:
            return band
    return "65_plus"


def band3(score: float, prefix: str) -> str:
    return f"{prefix}_0_3" if score <= 3 else f"{prefix}_4_6" if score <= 6 else f"{prefix}_7_10"


def _fmt(x: float, digits: int = 0) -> str:
    return f"{x:,.{digits}f}"


class Tracker:
    """逐期（日）追蹤持股、平均成本與現金，數出賣單、買單與賣出是否賺錢。步驟 1 用（步驟 0 直接用帳本與成交紀錄）。"""

    def __init__(self, n_assets: int, cash: float):
        self.h = np.zeros(n_assets)
        self.avg = np.zeros(n_assets)
        self.cash = float(cash)

    def step(self, price: np.ndarray, buy: np.ndarray, sell: np.ndarray) -> dict[str, Any]:
        pre_h, pre_avg, pre_cash = self.h.copy(), self.avg.copy(), self.cash
        gain = int(sum(1 for s in range(len(price)) if sell[s] > 0 and price[s] > pre_avg[s] + 1e-9))
        tie = int(sum(1 for s in range(len(price)) if sell[s] > 0 and abs(price[s] - pre_avg[s]) <= 1e-9))
        for s in range(len(price)):
            self.cash += (sell[s] - buy[s]) * price[s]
            self.h[s] -= sell[s]
            if self.h[s] == 0:
                self.avg[s] = 0.0
            if buy[s] > 0:
                self.avg[s] = (self.avg[s] * self.h[s] + price[s] * buy[s]) / (self.h[s] + buy[s])
                self.h[s] += buy[s]
        return {
            "pre_h": pre_h, "pre_avg": pre_avg, "pre_cash": pre_cash, "post_h": self.h.copy(), "post_cash": self.cash,
            "sells": int((sell > 0).sum()), "buys": int((buy > 0).sum()), "traded": bool((sell > 0).any() or (buy > 0).any()),
            "sell_gain": gain, "sell_tie": tie, "sell_nontie": int((sell > 0).sum()) - tie,
            "value": self.cash + float((self.h * price).sum()),
        }


def summarize_stats(rows: Sequence[Mapping[str, Any]], end_cash: float, end_value: float) -> dict[str, float]:
    """rows：Tracker.step 或步驟 0 對應的逐期（日）摘要。gain_share 的分母不含平手。"""
    nontie = sum(r["sell_nontie"] for r in rows)
    return {
        "trade_days": float(sum(r["traded"] for r in rows)),
        "sells": float(sum(r["sells"] for r in rows)),
        "buys": float(sum(r["buys"] for r in rows)),
        "gain_share": (sum(r["sell_gain"] for r in rows) / nontie) if nontie else math.nan,
        "cash_share": end_cash / end_value if end_value > 0 else math.nan,
    }


# ---- 步驟 1：Liêu & Pelster ------------------------------------------------------------------

FRONT_PERIODS = 7


def _holdings_text(h: np.ndarray, avg: np.ndarray | None = None, letters: str = lp.STOCKS) -> str:
    parts = [f"{letters[s]} {int(h[s])}" + (f" (average price paid {avg[s]:.1f})" if avg is not None else "") for s in range(len(h)) if h[s] > 0]
    return ", ".join(parts) if parts else "none"


def step1_truth(q: Mapping[str, float]) -> dict[str, Truth]:
    """實驗後問卷 → 輪廓欄位（對應表見 docs/behavior-profile.md 第 4.1 節）。缺值的欄位不給。"""
    out: dict[str, Truth] = {}
    if not math.isnan(q["age"]):
        out["age_band"] = truth(age_band(q["age"]))
    out["sex"] = truth("male" if q["male"] > 0 else "female")
    out["major_field"] = truth("finance" if q["finance"] > 0 else "business" if (q["business"] > 0 or q["economics"] > 0) else "other")
    if not math.isnan(q["experience"]):
        e = int(q["experience"])
        out["trade_exp"] = truth("exp_1" if e <= 1 else "exp_2_3" if e <= 3 else "exp_4_6" if e <= 6 else "exp_7_10")
    if not math.isnan(q["eg_lottery"]):
        out["risk_tolerance"] = truth(band3(math.floor((q["eg_lottery"] - 1) / 8 * 10 + 0.5), "r"))
    if not math.isnan(q["coin_accept"]):
        out["loss_distress"] = truth(band3(10 - q["coin_accept"], "d"))  # 接受越多越不怕損失，方向相反
    return out


def build_step1(panel: lp.Panel, front_periods: int = FRONT_PERIODS) -> list[Person]:
    people = []
    p = panel.prices
    n_assets = len(lp.STOCKS)
    for i in range(panel.n):
        tr = Tracker(n_assets, lp.START_CASH)
        rows = [tr.step(p[lp.N_PRACTICE + t], panel.buy[i, lp.N_PRACTICE + t], panel.sell[i, lp.N_PRACTICE + t]) for t in range(lp.N_PERIODS)]
        front, back = rows[:front_periods], rows[front_periods:]

        # 前半段紀錄：價格表（含練習期的 -2、-1、0 期）加逐期的買賣與帳戶
        header = "| Period | " + " | ".join(lp.STOCKS) + " |\n|---|" + "---|" * n_assets
        price_lines = [f"| {lab} | " + " | ".join(str(int(x)) for x in p[k]) + " |" for k, lab in enumerate([-2, -1, 0, *range(1, front_periods + 1)])]
        lines = []
        for t, r in enumerate(front, start=1):
            rr = lp.N_PRACTICE + t - 1
            bought = [(lp.STOCKS[s], int(panel.buy[i, rr, s])) for s in range(n_assets) if panel.buy[i, rr, s] > 0]
            sold = [(lp.STOCKS[s], int(panel.sell[i, rr, s])) for s in range(n_assets) if panel.sell[i, rr, s] > 0]
            parts = ([f"bought {lp._fmt_trade(bought)}"] if bought else []) + ([f"sold {lp._fmt_trade(sold)}"] if sold else [])
            lines.append(
                f"Period {t}: " + ("; ".join(parts) if parts else "no trades") + f". After trading: cash {_fmt(r['post_cash'])}; "
                f"shares owned {_holdings_text(r['post_h'])}; portfolio value {_fmt(r['value'])}."
            )
        record = ("Prices (Talers) at the start of each period (periods -2 to 0 were shown before the first period):\n\n" + header + "\n"
                  + "\n".join(price_lines) + "\n\nThe person's trades and account, period by period:\n\n" + "\n".join(lines))

        # 後半段行情與開頭的狀態（第 8 期價格；前半段的價值用第 7 期價格，只出現在 record）
        b0 = lp.N_PRACTICE + front_periods
        market_lines = [f"| {t} | " + " | ".join(str(int(x)) for x in p[lp.N_PRACTICE + t - 1]) + " |" for t in range(front_periods + 1, lp.N_PERIODS + 1)]
        market = header + "\n" + "\n".join(market_lines)
        h0, avg0, cash0 = back[0]["pre_h"], back[0]["pre_avg"], back[0]["pre_cash"]
        value0 = cash0 + float((h0 * p[b0]).sum())
        start = (f"Cash: {_fmt(cash0)} Talers\nShares owned (with the average price paid): {_holdings_text(h0, avg0)}\n"
                 f"Portfolio value at the period {front_periods + 1} prices: {_fmt(value0)} Talers")

        last = back[-1]
        stats = summarize_stats(back, last["post_cash"], last["value"])
        fstats = summarize_stats(front, front[-1]["post_cash"], front[-1]["value"])
        q = panel.q.iloc[i]
        people.append(Person(
            pid=panel.codes[i], step="s1", group=f"spt{int(panel.treat[i]) + 1}", unit="period", n_units=lp.N_PERIODS - front_periods, n_assets=n_assets,
            ranking=lp.RANKING_TEXT[int(panel.treat[i])], front=record, market=market, start=start, truth=step1_truth(q.to_dict()),
            stats=stats, front_stats=fstats,
        ))
    return people


# ---- 步驟 0：V3 模擬 run -----------------------------------------------------------------------

INCOME_ID = {"沒有收入": "none", "3 萬元以下": "lt_30k", "3 到 5 萬元": "30k_50k", "5 到 8 萬元": "50k_80k", "8 萬元以上": "gte_80k"}
EDUCATION_ID = {"國小畢以下": "junior_or_below", "國中畢": "junior_or_below", "高中畢": "high_school", "專畢": "college_2yr", "大畢": "university", "碩畢": "graduate", "博畢": "graduate"}

# 客群層級的已知事實與傾向衍生欄位（寫死的手工判讀，依據原文見 docs/behavior-profile.md 第 4.2 節；欄位 → Truth）
SEG_TRUTH: dict[str, dict[str, Truth]] = {
    "young_growth": {
        "financial_assets": truth("300k_1m"), "invest_years": truth("3_5y"), "fin_knowledge": truth("medium"),
        "risk_tolerance": truth("r_7_10"), "patience": truth("long", ("medium", "long")),
        "info_sources": truth(("news_app_site", "video", "social_forum")),
        "loss_distress": truth(None, ("d_0_3", "d_4_6")),
    },
    "mid_dividend": {
        "financial_assets": truth("1m_3m"), "invest_years": truth("gte_10y"), "fin_knowledge": truth("medium", ("medium", "high")),
        "risk_tolerance": truth("r_4_6", ("r_0_3", "r_4_6")), "patience": truth("long", ("medium", "long")),
        "info_sources": truth(("tv_newspaper", "broker_advisor")),
        "loss_distress": truth(None, ("d_7_10",)), "stop_rules": truth(None, ("take_profit_only",)),
    },
    "pre_retire": {
        "financial_assets": truth("1m_3m"), "invest_years": truth("gte_10y"), "fin_knowledge": truth("medium", ("low", "medium")),
        "risk_tolerance": truth("r_0_3"), "patience": truth("long", ("medium", "long")),
        "info_sources": truth(("tv_newspaper", "friends_family", "broker_advisor")),
        "loss_distress": truth(None, ("d_7_10",)), "stop_rules": truth(None, ("neither",)),
    },
    "salary_dca": {
        "financial_assets": truth("100k_300k"), "invest_years": truth("5_10y"), "fin_knowledge": truth("low", ("low", "medium")),
        "risk_tolerance": truth("r_4_6"), "patience": truth("long", ("medium", "long")),
        "info_sources": truth(("news_app_site", "social_forum")),
    },
    "social_short": {
        "financial_assets": truth("300k_1m"), "invest_years": truth("1_3y"), "fin_knowledge": truth("low"),
        "risk_tolerance": truth("r_7_10"), "patience": truth("short"),
        "info_sources": truth(("social_forum", "video", "friends_family")),
        "stop_rules": truth(None, ("stop_loss_only", "both")),
    },
}


def step0_truth(persona: Mapping[str, Any], life: Mapping[str, Any], segment: str) -> dict[str, Truth]:
    out = {"age_band": truth(age_band(persona["age"])), "sex": truth("male" if persona["sex"] == "男" else "female")}
    if persona["education"] in EDUCATION_ID:
        out["education"] = truth(EDUCATION_ID[persona["education"]])
    if life.get("income") in INCOME_ID:
        out["income_monthly"] = truth(INCOME_ID[life["income"]])
    m, c = bool(life.get("mortgage")), bool(life.get("consumer_debt"))
    out["debt"] = truth("both" if m and c else "mortgage_only" if m else "consumer_only" if c else "none")
    out.update(SEG_TRUTH.get(segment, {}))
    return out


def _s0_positions_text(positions: Mapping[str, Any], with_pnl: bool) -> str:
    parts = []
    for code in sorted(positions):
        pos = positions[code]
        if pos["shares"] <= 0:
            continue
        extra = f"avg cost {pos['avg_cost']:.1f}, {pos['unrealized_pct']:+.1f}%" if with_pnl else f"average price paid {pos['avg_cost']:.1f}"
        parts.append(f"{code} {int(pos['shares']):,} shares ({extra})")
    return "; ".join(parts) if parts else "no holdings"


def _deposit_text(inflow: Mapping[str, Any]) -> str:
    amount, every = inflow.get("amount", 0), inflow.get("every", 20)
    return f"Scheduled deposit into the account: NT${_fmt(amount)} every {int(every)} trading days." if amount else "No scheduled deposits into the account."


def build_step0(run: Mapping[str, Any], personas: Mapping[str, Mapping[str, Any]], life: Mapping[str, Mapping[str, Any]],
                front_days: int | None = None) -> list[Person]:
    """V3 run（invest.metrics.load_run 的回傳）→ 人。只用帳本與成交紀錄：不放 reason、confidence、客群、人格代號、phase、新聞。"""
    meta = run["meta"]
    total = int(meta["days_done"])
    front_days = front_days or total // 2
    back_days = total - front_days
    if front_days < 1 or back_days < 1:
        raise ValueError("前半段與後半段至少各 1 天")
    market = {m["day"]: m for m in run["market"]}
    ledger = {(r["agent_id"], r["day"]): r for r in run["ledger"]}
    decisions = {(d["agent_id"], d["day"]): d for d in run["decisions"]}
    people = []
    for a in meta["agents"]:
        aid = a["agent_id"]
        missing = [d for d in range(1, total + 1) if (aid, d) not in ledger or d not in market]
        if missing:
            raise ValueError(f"{aid}：缺 {len(missing)} 天的帳本或行情（run 沒跑完？）")
        codes = sorted(market[1]["prices"])
        deposit = _deposit_text(a.get("inflow") or {})
        start_nav = a["cash"] + sum(pos["shares"] * market[1]["prices"][c] for c, pos in a["positions"].items())  # 只用來描述起始帳戶

        def day_summary(d: int) -> dict[str, Any]:
            fills = {(f["asset"], f["side"]): f for f in (((decisions.get((aid, d)) or {}).get("execution") or {}).get("fills") or [])}
            sells = [f for (_, side), f in fills.items() if side == "sell"]
            gain = sum(1 for f in sells if f["price"] > f["avg_cost_before"] + 1e-9)
            tie = sum(1 for f in sells if abs(f["price"] - f["avg_cost_before"]) <= 1e-9)
            return {"traded": bool(fills), "sells": len(sells), "buys": len(fills) - len(sells), "sell_gain": gain, "sell_tie": tie,
                    "sell_nontie": len(sells) - tie, "fills": list(fills.values())}

        lines = []
        for d in range(1, front_days + 1):
            s, led, mk = day_summary(d), ledger[(aid, d)], market[d]
            prices = ", ".join(f"{c} {mk['prices'][c]:.2f}" for c in codes)
            trades = [f"{'bought' if f['side'] == 'buy' else 'sold'} {f['asset']} {int(f['shares']):,} shares at {f['price']:.2f}"
                      + (f" (realized P&L {f['realized']:+,.0f})" if f["side"] == "sell" else "") for f in s["fills"]]
            flows = led.get("flows") or {}
            notes = ([f"Dividend received NT${_fmt(flows['dividends'])}."] if flows.get("dividends", 0) > 0 else []) \
                + ([f"Scheduled deposit received NT${_fmt(flows['inflow'])}."] if flows.get("inflow", 0) > 0 else [])
            lines.append(
                f"Day {d}: closing prices {prices}. Trades: {'; '.join(trades) if trades else 'none'}. {' '.join(notes)}".rstrip()
                + f" After close: cash NT${_fmt(led['cash'])}; {_s0_positions_text(led['positions'], True)}; account value NT${_fmt(led['nav'])}."
            )
        record = (f"Starting account before day 1: cash NT${_fmt(a['cash'])}; {_s0_positions_text(a['positions'], False)}; "
                  f"account value about NT${_fmt(start_nav)}. {deposit}\n\n" + "\n".join(lines))

        mkt_lines = [f"Day {d}: " + ", ".join(f"{c} {market[d]['prices'][c]:.2f}" for c in codes) for d in range(front_days + 1, total + 1)]
        led0, mk0 = ledger[(aid, front_days)], market[front_days]
        start = (f"Cash: NT${_fmt(led0['cash'])}\nHoldings: {_s0_positions_text(led0['positions'], False)}\n"
                 f"Closing prices on day {front_days}: " + ", ".join(f"{c} {mk0['prices'][c]:.2f}" for c in codes) + "\n"
                 f"Account value at the day {front_days} close: NT${_fmt(led0['nav'])}\n{deposit}")

        f_rows = [day_summary(d) for d in range(1, front_days + 1)]
        b_rows = [day_summary(d) for d in range(front_days + 1, total + 1)]
        end, fend = ledger[(aid, total)], led0
        persona = personas[a["persona_id"]]
        people.append(Person(
            pid=aid, step="s0", group=a["segment"], unit="day", n_units=back_days, n_assets=len(codes), ranking=None,
            front=record, market="\n".join(mkt_lines), start=start, truth=step0_truth(persona, life[a["persona_id"]], a["segment"]),
            stats=summarize_stats(b_rows, end["cash"], end["nav"]), front_stats=summarize_stats(f_rows, fend["cash"], fend["nav"]),
            tendency_excluded=TENDENCY_FIELDS,
        ))
    return people


def select_people(people: Sequence[Person], limit: int | None, seed: int = SEED) -> list[int]:
    """--limit：各組（客群或處理組）用固定種子排序後輪流取，小樣本也涵蓋每一組。回傳人的索引（遞增）。"""
    if limit is None or limit >= len(people):
        return list(range(len(people)))
    rng = np.random.default_rng(seed)
    groups: dict[str, list[int]] = defaultdict(list)
    for i, p in enumerate(people):
        groups[p.group].append(i)
    queues = [list(rng.permutation(groups[g])) for g in sorted(groups)]
    picked: list[int] = []
    while any(queues) and len(picked) < limit:
        for q in queues:
            if q and len(picked) < limit:
                picked.append(int(q.pop(0)))
    return sorted(picked)


# ----------------------------------------------------------------------------------------------
# Prompt
# ----------------------------------------------------------------------------------------------

INFER_ID = "behavior_profile/infer"
PREDICT_ID = "behavior_profile/predict"


def render_infer(schema: Schema, person: Person):
    from llm import load_prompt

    return load_prompt(INFER_ID).render(dataset=person.step, fields=fields_for_prompt(schema), record=person.front, ranking=person.ranking)


def needs_inferred(cond: str) -> bool:
    return cond in ("IQ", "I", "HI") or cond.startswith("I-")


def valid_conditions(schema: Schema) -> list[str]:
    return ["N", "Q", "I", "H", "IQ", "HQ", "HI", *[f"I-{g}" for g in schema.groups]]


def profile_answers(cond: str, person: Person, inferred: Mapping[str, tuple[str, ...]] | None, schema: Schema) -> dict[str, tuple[str, ...]]:
    """條件 → 給 B 的欄位。N、H 沒有輪廓（空）。I−g 拿掉該組的欄位；IQ 只留 Q 有的欄位。
    HQ、HI（2026-11-17 追加，第 15 節）：前半段原始紀錄＋真實輪廓／推論的輪廓。"""
    if cond in ("N", "H"):
        return {}
    if cond in ("Q", "HQ"):
        return dict(person.q_fields)
    if inferred is None:
        raise ValueError(f"條件 {cond} 需要 A 的輪廓")
    if cond in ("I", "HI"):
        return dict(inferred)
    if cond == "IQ":
        return {f: v for f, v in inferred.items() if f in person.q_fields}
    group = cond.split("-", 1)[1]
    drop = {f.id for f in schema.group_fields(group)}
    return {f: v for f, v in inferred.items() if f not in drop}


def profile_lines(answers: Mapping[str, Sequence[str]], schema: Schema) -> list[tuple[str, str]] | None:
    """版面固定：依 schema 的欄位順序，『題目：選項文字』；Q 與 I 用同一個版面，不顯示信心。"""
    lines = [(f.en, ", ".join(f.label(o) for o in f.option_ids if o in answers[f.id])) for f in schema.fields if f.id in answers]
    return lines or None


def render_predict(schema: Schema, person: Person, cond: str, inferred: Mapping[str, tuple[str, ...]] | None = None):
    from llm import load_prompt

    return load_prompt(PREDICT_ID).render(
        dataset=person.step, unit=person.unit, n_units=person.n_units, n_assets=person.n_assets, ranking=person.ranking,
        profile=profile_lines(profile_answers(cond, person, inferred, schema), schema),
        record=person.front if cond in RECORD_CONDITIONS else None, market=person.market, start=person.start,
    )


RECORD_CONDITIONS = ("H", "HQ", "HI")  # 會看到前半段原始紀錄的條件


def placeholder_profile(schema: Schema) -> dict[str, tuple[str, ...]]:
    """dry-run 用：I 的 prompt 要等 A 回來才知道內容，先用每欄的第一個選項估長度。"""
    return {f.id: (f.option_ids[0],) for f in schema.fields}


@dataclass(frozen=True)
class Task:
    """一個步驟的差異：統計量、前半段特徵、遮蔽與 prompt 的渲染函數、正規化方式。步驟 0、1 用預設值（STEP01）；步驟 2 見 behavior_profile_far.py。"""

    stats: tuple[str, ...] = STATS
    features: tuple[str, ...] | None = None  # lin 基準的特徵欄（Person.front_stats 的鍵）；None = 同 stats
    bounds: Callable[..., dict[str, tuple[float, float]]] = bounds_for
    infer: Callable[..., Any] = render_infer
    predict: Callable[..., Any] = render_predict
    robust_scale: bool = False  # True：正規化尺度用 P90 − P10，不是範圍（重尾資料）
    scale_floor: Mapping[str, float] | None = None  # 統計量 → 尺度的下限（P90 − P10 幾乎為 0 的統計量用）
    tendency_fields: tuple[str, ...] = TENDENCY_FIELDS
    out_tokens: Mapping[str, int] | None = None  # 花費估計的輸出 tokens（低、中、高）；None = OUT_TOKENS


STEP01 = Task()


# ----------------------------------------------------------------------------------------------
# 花費估計
# ----------------------------------------------------------------------------------------------


def dry_run_plan(people: Sequence[Person], schema: Schema, conditions: Sequence[str], samples: int = SAMPLES,
                 subset: Sequence[int] | None = None, task: Task = STEP01) -> dict[str, Any]:
    """每種呼叫（A、B）的呼叫數、tokens 與花費（低、中、高）。不呼叫 API。"""
    out_tok = task.out_tokens or OUT_TOKENS
    subset = list(range(len(people))) if subset is None else list(subset)
    dummy = placeholder_profile(schema)
    groups: dict[str, dict[str, Any]] = {"A": {"calls": 0, "system": 0, "users": []}, "B": {"calls": 0, "system": 0, "users": []}}
    per_cond: dict[str, int] = {}
    for i in subset:
        p = people[i]
        rp = task.infer(schema, p)
        g = groups["A"]
        g["system"] = sum(lp.approx_tokens(s) for s in rp.system)
        g["calls"] += samples
        g["users"] += [lp.approx_tokens(rp.user)] * samples
        for cond in conditions:
            rp = task.predict(schema, p, cond, dummy if needs_inferred(cond) else None)
            g = groups["B"]
            g["system"] = sum(lp.approx_tokens(s) for s in rp.system)
            g["calls"] += samples
            g["users"] += [lp.approx_tokens(rp.user)] * samples
            per_cond[cond] = per_cond.get(cond, 0) + samples
    out: dict[str, Any] = {"people": len(subset), "calls": {"A": groups["A"]["calls"], "B": groups["B"]["calls"], "B_by_condition": per_cond}}
    costs = {k: 0.0 for k in out_tok}
    for kind, g in groups.items():
        entry = {"calls": g["calls"], "system_tokens": g["system"], "user_tokens_mean": round(float(np.mean(g["users"]))) if g["users"] else 0}
        for k, out_tokens in out_tok.items():
            entry[f"cost_{k}"] = round(lp.estimate_cost(g["system"], g["users"], out_tokens)["total"], 3)
            costs[k] += entry[f"cost_{k}"]
        out[kind] = entry
    out["total"] = {"calls": out["calls"]["A"] + out["calls"]["B"], **{f"cost_{k}": round(v, 3) for k, v in costs.items()}}
    return out


# ----------------------------------------------------------------------------------------------
# 呼叫、快取、續跑
# ----------------------------------------------------------------------------------------------

CALL_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


@dataclass
class Call:
    key: str  # custom_id：ASCII 英數、底線、連字號，最多 64 字元
    kind: str  # infer | predict
    pid: str
    cond: str
    k: int
    prompt: Any  # llm.RenderedPrompt


def make_call(kind: str, pid: str, cond: str, k: int, prompt: Any) -> Call:
    key = f"A_{pid}_{k}" if kind == "infer" else f"B_{pid}_{cond}_{k}"
    if not CALL_ID.fullmatch(key):
        raise ValueError(f"custom_id 不合法：{key!r}")
    return Call(key, kind, pid, cond, k, prompt)


def cache_dir(model: str, effort: str, step: str) -> Path:
    return OUTPUTS / f"{model.replace(':', '-').replace('/', '-')}_e-{effort}" / step


def load_cache(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["key"]] = r  # 同一鍵多筆時取最後一筆
    return out


def usage_cost(usage: Mapping[str, int]) -> float:
    return lp.usage_cost(usage)


def execute(calls: Sequence[Call], path: Path, schema: dict[str, Any], args: argparse.Namespace, complete_fn: Callable | None, live: bool,
            usage: dict[str, int]) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """回傳（key → 記錄，只含 prompt 沒變的）與失敗。live 時缺的呼叫 API，每批寫檔，可續跑；usage 累加本次新增的用量。"""
    cached = load_cache(path)
    records = {c.key: cached[c.key] for c in calls if c.key in cached and cached[c.key]["h"] == c.prompt.prompt_hash}
    missing = [c for c in calls if c.key not in records]
    failures: dict[str, str] = {}
    print(f"  {path.name}：已有 {len(records)} 筆，缺 {len(missing)} 筆", flush=True)
    if not (missing and live):
        return records, failures
    from llm import PartialFailure, get_settings, use_batch
    if complete_fn is None:
        from llm import complete_many as complete_fn

    settings = replace(get_settings(), anthropic_effort=args.effort)
    chunk = args.chunk or (len(missing) if use_batch(args.model, settings) else 200)  # Batch：整批一次送，不要逐批等
    path.parent.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(missing), chunk):
        batch = missing[start:start + chunk]
        keyed = {c.key: (c.prompt.system, c.prompt.user) for c in batch}
        digest = hashlib.sha256("|".join(sorted(keyed)).encode("utf-8")).hexdigest()[:12]
        try:
            results = complete_fn(keyed, provider=None, model=args.model, settings=settings, output_schema=schema,
                                  max_tokens=args.max_tokens, batch_state=path.parent / f"batch_{path.stem}_{digest}.json")
            fail: dict[str, str] = {}
        except PartialFailure as exc:
            results, fail = exc.results, exc.failures
        by_key = {c.key: c for c in batch}
        with path.open("a", encoding="utf-8", newline="\n") as f:
            for key, r in results.items():
                c = by_key[key]
                rec = {"key": key, "pid": c.pid, "cond": c.cond, "k": c.k, "h": c.prompt.prompt_hash, "text": r.text, "stop_reason": r.stop_reason,
                       "usage": {"input": r.input_tokens, "output": r.output_tokens, "cache_read": r.cache_read_tokens, "cache_write": r.cache_write_tokens}}
                records[key] = rec
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                for u in usage:
                    usage[u] += rec["usage"][u]
        failures.update(fail)
        print(f"    {min(start + chunk, len(missing))}/{len(missing)}，失敗 {len(fail)}", flush=True)
    return records, failures


def collect_step(people: Sequence[Person], subset: Sequence[int], schema: Schema, conditions: Sequence[str], args: argparse.Namespace,
                 complete_fn: Callable | None = None, live: bool = False, task: Task = STEP01) -> dict[str, Any]:
    """依序：A（連同不依賴 A 的 B：N、Q、H）→ 依 A 的輪廓建 I 類的 B。live=False 時只讀快取、不呼叫 API（評分用）。"""
    step = people[subset[0]].step if subset else "s0"
    cdir = cache_dir(args.model, args.effort, step)
    usage = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
    failures: dict[str, str] = {}
    sel = [people[i] for i in subset]

    infer_calls = [make_call("infer", p.pid, "", k, task.infer(schema, p)) for p in sel for k in range(args.samples)]
    indep = [make_call("predict", p.pid, c, k, task.predict(schema, p, c)) for c in conditions if not needs_inferred(c) for p in sel for k in range(args.samples)]
    print(f"[{step}] A 推論與不依賴 A 的 B", flush=True)
    infer_recs, f1 = execute(infer_calls, cdir / "infer.jsonl", infer_output_schema(schema), args, complete_fn, live, usage)
    pred_recs, f2 = execute(indep, cdir / "predict.jsonl", predict_output_schema(task.stats), args, complete_fn, live, usage)
    failures |= f1 | f2

    profiles: dict[tuple[str, int], dict[str, Any]] = {}
    infer_quality = {"calls": len(infer_calls), "records": 0, "valid": 0, "not_end_turn": 0, "parse_error": 0, "fields_dropped": 0}
    for c in infer_calls:
        rec = infer_recs.get(c.key)
        if rec is None:
            continue
        infer_quality["records"] += 1
        if rec["stop_reason"] != "end_turn":
            infer_quality["not_end_turn"] += 1
            continue
        prof = parse_profile(rec["text"], schema)
        if not prof["answers"]:
            infer_quality["parse_error"] += 1
            continue
        infer_quality["valid"] += 1
        infer_quality["fields_dropped"] += len(prof["invalid_fields"])
        profiles[(c.pid, c.k)] = prof

    dep, skipped = [], {c: 0 for c in conditions if needs_inferred(c)}
    for c in skipped:
        for p in sel:
            for k in range(args.samples):
                prof = profiles.get((p.pid, k))
                if prof is None:
                    skipped[c] += 1  # A 的這次抽樣缺漏或無效：不執行，評分時以母體基準代替
                    continue
                answers = profile_answers(c, p, prof["answers"], schema)
                if not answers:  # 例如 IQ 在沒有 Q 欄位的人身上
                    skipped[c] += 1
                    continue
                dep.append(make_call("predict", p.pid, c, k, task.predict(schema, p, c, prof["answers"])))
    if dep:
        print(f"[{step}] 依 A 的輪廓建的 B（I、I−g）", flush=True)
        recs, f3 = execute(dep, cdir / "predict.jsonl", predict_output_schema(task.stats), args, complete_fn, live, usage)
        pred_recs |= recs
        failures |= f3
    forecasts: dict[tuple[str, str, int], dict[str, tuple[float, float, float]]] = {}
    pred_quality: dict[str, dict[str, int]] = {c: {"calls": 0, "records": 0, "valid": 0, "not_end_turn": 0, "repairs": 0, "skipped_no_profile": skipped.get(c, 0)} for c in conditions}
    bound = {p.pid: task.bounds(p) for p in sel}
    for call in indep + dep:
        q = pred_quality[call.cond]
        q["calls"] += 1
        rec = pred_recs.get(call.key)
        if rec is None:
            continue
        q["records"] += 1
        if rec["stop_reason"] != "end_turn":
            q["not_end_turn"] += 1
            continue
        fc, repairs = parse_forecast(rec["text"], bound[call.pid], task.stats)
        q["repairs"] += repairs
        if fc:
            q["valid"] += 1
            forecasts[(call.pid, call.cond, call.k)] = fc
    return {"profiles": profiles, "forecasts": forecasts, "usage": usage, "failures": failures, "infer_quality": infer_quality, "predict_quality": pred_quality}


# ----------------------------------------------------------------------------------------------
# 基準
# ----------------------------------------------------------------------------------------------


def truth_matrix(people: Sequence[Person], stats: Sequence[str] = STATS) -> np.ndarray:
    return np.array([[p.stats[s] for s in stats] for p in people], dtype=float)


def front_matrix(people: Sequence[Person], features: Sequence[str] = STATS) -> np.ndarray:
    return np.array([[p.front_stats[s] for s in features] for p in people], dtype=float)


def bounds_matrix(people: Sequence[Person], stats: Sequence[str] = STATS, bounds_fn: Callable[..., Any] = bounds_for) -> np.ndarray:
    return np.array([[bounds_fn(p)[s] for s in stats] for p in people], dtype=float)  # (n, 統計量數, 2)


def pop_baseline(Y: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """留一人：其他人的中位數、10 與 90 百分位。"""
    n = Y.shape[0]
    P, L, U = (np.full(Y.shape, np.nan) for _ in range(3))
    for i in range(n):
        for j in range(Y.shape[1]):
            vals = np.delete(Y[:, j], i)
            vals = vals[~np.isnan(vals)]
            if vals.size:
                P[i, j], L[i, j], U[i, j] = np.median(vals), np.percentile(vals, 10), np.percentile(vals, 90)
    return _clip(P, L, U, B)


def lin_baseline(Y: np.ndarray, F: np.ndarray, B: np.ndarray, lam: float = RIDGE_LAMBDA) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """留一人的嶺迴歸：前半段 5 個統計量 → 後半段各統計量。區間 = 點估計 + 訓練折殘差的 10 與 90 百分位 × √(n ÷ (n − 6))。"""
    n, m = Y.shape
    P, L, U = (np.full(Y.shape, np.nan) for _ in range(3))
    for i in range(n):
        others = np.delete(np.arange(n), i)
        for j in range(m):
            tr = others[~np.isnan(Y[others, j])]
            if tr.size < 3:
                continue
            Xtr, Xte = F[tr].copy(), F[i].copy()
            col_mean = np.array([np.nanmean(Xtr[:, c]) if (~np.isnan(Xtr[:, c])).any() else 0.0 for c in range(F.shape[1])])
            for c in range(F.shape[1]):
                Xtr[np.isnan(Xtr[:, c]), c] = col_mean[c]
                if np.isnan(Xte[c]):
                    Xte[c] = col_mean[c]
            mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0)
            sd = np.where(sd < 1e-12, 1.0, sd)
            Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
            y = Y[tr, j]
            ybar = y.mean()
            w = np.linalg.solve(Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1]), Xtr.T @ (y - ybar))
            res = y - ybar - Xtr @ w
            infl = math.sqrt(tr.size / max(tr.size - (F.shape[1] + 1), 1))
            pred = ybar + float(Xte @ w)
            P[i, j], L[i, j], U[i, j] = pred, pred + np.percentile(res, 10) * infl, pred + np.percentile(res, 90) * infl
    return _clip(P, L, U, B)


def _clip(P: np.ndarray, L: np.ndarray, U: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lo, hi = B[..., 0], B[..., 1]
    P, L, U = np.clip(P, lo, hi), np.clip(L, lo, hi), np.clip(U, lo, hi)
    return P, np.minimum(L, P), np.maximum(U, P)


# ----------------------------------------------------------------------------------------------
# 評分
# ----------------------------------------------------------------------------------------------


def scales(Y: np.ndarray, robust: bool = False, floors: Sequence[float] | None = None) -> np.ndarray:
    """每個統計量的正規化尺度 = 全部人之間的範圍（最大 − 最小）；robust = True 改用 P90 − P10（為 0 時退回範圍）；floors：尺度的下限；範圍 0 → 1。"""
    out = np.ones(Y.shape[1])
    for j in range(Y.shape[1]):
        v = Y[:, j][~np.isnan(Y[:, j])]
        if v.size and v.max() > v.min():
            out[j] = v.max() - v.min()
            if robust and np.percentile(v, 90) > np.percentile(v, 10):
                out[j] = np.percentile(v, 90) - np.percentile(v, 10)
            if floors is not None:
                out[j] = max(out[j], floors[j])
    return out


def abs_error(Y: np.ndarray, P: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return np.abs(P - Y) / scale


def interval_score(Y: np.ndarray, L: np.ndarray, U: np.ndarray, scale: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    """Winkler 區間分數 = (U − L) + (2/α)(L − y)[y < L] + (2/α)(y − U)[y > U]，再除以尺度；越低越好。Y 為 NaN 處得 NaN。"""
    k = 2.0 / alpha
    return ((U - L) + k * np.maximum(L - Y, 0) + k * np.maximum(Y - U, 0)) / scale


def coverage(Y: np.ndarray, L: np.ndarray, U: np.ndarray) -> np.ndarray:
    out = ((Y >= L) & (Y <= U)).astype(float)
    out[np.isnan(Y)] = np.nan
    return out


def width(Y: np.ndarray, L: np.ndarray, U: np.ndarray, scale: np.ndarray) -> np.ndarray:
    out = (U - L) / scale
    out[np.isnan(Y)] = np.nan
    return out


def _r4(x: float) -> float | None:
    return None if math.isnan(x) else round(float(x), 4)


def _nanmean(x: np.ndarray) -> float:
    v = np.asarray(x, float)
    v = v[~np.isnan(v)]
    return float(v.mean()) if v.size else math.nan


def per_person(M: np.ndarray) -> np.ndarray:
    """先對每個人，把有定義的統計量取平均（合併的第一步）。"""
    cnt = (~np.isnan(M)).sum(axis=1)
    tot = np.where(np.isnan(M), 0.0, M).sum(axis=1)
    return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)


def boot_index(n: int, reps: int = REPS, seed: int = SEED) -> np.ndarray:
    """(reps, n)：重抽的人（位置）。所有條件共用同一組 → 配對。"""
    return np.random.default_rng(seed).integers(0, n, (reps, n))


def ci_dict(values: np.ndarray, idx: np.ndarray, digits: int = 4) -> dict[str, float | None]:
    """values：每人一個數（已限定在被評分的人）。回傳平均與以人為單位的 bootstrap 95% 區間。"""
    v = np.asarray(values, float)
    ok = ~np.isnan(v)
    if not ok.any():
        return {"value": None, "lo": None, "hi": None}
    w = np.where(np.isnan(v), 0.0, 1.0)
    vv = np.where(np.isnan(v), 0.0, v)
    draws = vv[idx].sum(axis=1) / np.maximum(w[idx].sum(axis=1), 1)
    return {"value": round(float(vv.sum() / w.sum()), digits), "lo": round(float(np.percentile(draws, 2.5)), digits),
            "hi": round(float(np.percentile(draws, 97.5)), digits)}


def ratio_ci(num: np.ndarray, den: np.ndarray, idx: np.ndarray, digits: int = 3) -> dict[str, float | None]:
    """比例 mean(num) ÷ mean(den) 的配對 bootstrap；分母平均 ≤ 0 的重抽不計。"""
    n, d = num[idx].mean(axis=1), den[idx].mean(axis=1)
    ok = d > 0
    point = num.mean() / den.mean() if den.mean() > 0 else math.nan
    if not ok.any() or math.isnan(point):
        return {"value": None if math.isnan(point) else round(float(point), digits), "lo": None, "hi": None}
    r = n[ok] / d[ok]
    return {"value": round(float(point), digits), "lo": round(float(np.percentile(r, 2.5)), digits), "hi": round(float(np.percentile(r, 97.5)), digits)}


def assemble(people: Sequence[Person], forecasts: Mapping[tuple[str, str, int], Mapping[str, tuple[float, float, float]]], cond: str, samples: int,
             base: tuple[np.ndarray, np.ndarray, np.ndarray], stats: Sequence[str] = STATS,
             subset: Sequence[int] | None = None) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], dict[str, int]]:
    """兩次抽樣的點估計與上下界各自取平均；缺漏的格子（人 × 統計量）用母體基準代替並計數（只計 subset 內的人；None = 全部）。"""
    P, L, U = (b.copy() for b in base)
    replaced = 0
    cells = 0
    for i, p in enumerate(people):
        if subset is not None and i not in subset:
            continue
        got = [forecasts[(p.pid, cond, k)] for k in range(samples) if (p.pid, cond, k) in forecasts]
        for j, s in enumerate(stats):
            cells += 1
            vals = [g[s] for g in got if s in g]
            if not vals:
                replaced += 1
                continue
            P[i, j], L[i, j], U[i, j] = (float(np.mean([v[t] for v in vals])) for t in range(3))
    return (P, L, U), {"cells": cells, "replaced_by_population": replaced}


# ---- 復原（A 對真實答案）---------------------------------------------------------------------


def _ci_boot(v: np.ndarray, reps: int = REPS, seed: int = SEED) -> dict[str, float | None]:
    ok = v[~np.isnan(v)]
    if ok.size == 0:
        return {"value": None, "lo": None, "hi": None}
    idx = np.random.default_rng(seed).integers(0, ok.size, (reps, ok.size))
    d = ok[idx].mean(axis=1)
    return {"value": round(float(ok.mean()), 4), "lo": round(float(np.percentile(d, 2.5)), 4), "hi": round(float(np.percentile(d, 97.5)), 4)}


def recovery(people: Sequence[Person], subset: Sequence[int], profiles: Mapping[tuple[str, int], Mapping[str, Any]], schema: Schema,
             samples: int, reps: int = REPS) -> dict[str, Any]:
    """A 的輪廓對有答案的欄位：準確率（接受集合內才算對；複選用 Jaccard）、眾數基準、Spearman、差一級、兩次抽樣一致、依信心分層。"""
    out: dict[str, Any] = {}
    sel = [people[i] for i in subset]
    for f in schema.fields:
        have = [p for p in sel if f.id in p.truth and p.truth[f.id].ok]
        if not have:
            continue
        acc, mean_code, true_code, within1, agree, by_conf = [], [], [], [], [], defaultdict(list)
        for p in have:
            t = p.truth[f.id]
            answers = [profiles[(p.pid, k)]["answers"].get(f.id) for k in range(samples) if (p.pid, k) in profiles]
            answers = [a for a in answers if a]
            if not answers:
                acc.append(math.nan)
                continue
            scores = []
            for k in range(samples):
                prof = profiles.get((p.pid, k))
                a = prof["answers"].get(f.id) if prof else None
                if not a:
                    continue
                s = (len(set(a) & set(t.ok)) / len(set(a) | set(t.ok))) if f.is_multi else float(a[0] in t.ok)
                scores.append(s)
                by_conf[prof["confidence"].get(f.id) or "none"].append(s)
            acc.append(float(np.mean(scores)))
            if f.is_multi:
                continue
            codes = [f.option_ids.index(a[0]) for a in answers]
            ok_codes = [f.option_ids.index(o) for o in t.ok]
            mean_code.append(float(np.mean(codes)))
            true_code.append(float(np.mean(ok_codes)))
            within1.append(float(np.mean([min(abs(c - o) for o in ok_codes) <= 1 for c in codes])))
            if len(answers) == samples:
                agree.append(float(len({a[0] for a in answers}) == 1))
        accv = np.array(acc, float)
        entry: dict[str, Any] = {"n": int((~np.isnan(accv)).sum()), "accuracy": _ci_boot(accv, reps)}
        if f.is_multi:
            entry["metric"] = "Jaccard"
        else:
            # 眾數基準：永遠猜同一個選項，挑最常被接受的那個
            counts = {o: sum(o in p.truth[f.id].ok for p in have) for o in f.option_ids}
            best = max(counts, key=lambda o: counts[o])
            entry["majority_baseline"] = {"option": best, "accuracy": round(counts[best] / len(have), 4)}
            entry["within_one_level"] = round(float(np.mean(within1)), 4) if within1 else None
            entry["samples_agree"] = round(float(np.mean(agree)), 4) if agree else None
            if f.ordinal and len(mean_code) >= 3:
                rho = lp.spearman(np.array(mean_code), np.array(true_code))
                idx = np.random.default_rng(SEED).integers(0, len(mean_code), (reps, len(mean_code)))
                mc, tc = np.array(mean_code), np.array(true_code)
                draws = np.array([lp.spearman(mc[i], tc[i]) for i in idx])
                draws = draws[~np.isnan(draws)]
                entry["spearman"] = {"value": None if math.isnan(rho) else round(float(rho), 4),
                                     "lo": round(float(np.percentile(draws, 2.5)), 4) if draws.size else None,
                                     "hi": round(float(np.percentile(draws, 97.5)), 4) if draws.size else None}
        entry["by_confidence"] = {c: {"n": len(v), "accuracy": round(float(np.mean(v)), 4)} for c, v in sorted(by_conf.items())}
        out[f.id] = entry
    return out


# ---- 彙整一個步驟的評分 -----------------------------------------------------------------------


def score_step(people: Sequence[Person], subset: Sequence[int], schema: Schema, conditions: Sequence[str], collected: Mapping[str, Any] | None,
                samples: int = SAMPLES, reps: int = REPS, task: Task = STEP01) -> dict[str, Any]:
    stats_ = task.stats
    Y, F, B = truth_matrix(people, stats_), front_matrix(people, task.features or stats_), bounds_matrix(people, stats_, task.bounds)
    scale = scales(Y, task.robust_scale, [(task.scale_floor or {}).get(s, 0.0) for s in stats_])
    base = {"pop": pop_baseline(Y, B), "lin": lin_baseline(Y, F, B)}
    methods: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = dict(base)
    cell_quality: dict[str, Any] = {}
    if collected:
        for c in conditions:
            m, q = assemble(people, collected["forecasts"], c, samples, base["pop"], stats_, set(subset))
            if q["replaced_by_population"] < q["cells"]:  # 完全沒有結果的條件不列
                methods[c] = m
                cell_quality[c] = q
    sub = np.array(subset, int)
    idx = boot_index(len(sub), reps)
    loss: dict[str, dict[str, np.ndarray]] = {}
    summary: dict[str, Any] = {}
    for name, (P, L, U) in methods.items():
        ae, isc, cov, wid = abs_error(Y, P, scale), interval_score(Y, L, U, scale), coverage(Y, L, U), width(Y, L, U, scale)
        loss[name] = {"interval_score": per_person(isc)[sub], "abs_error": per_person(ae)[sub]}
        summary[name] = {
            "interval_score": ci_dict(per_person(isc)[sub], idx), "abs_error": ci_dict(per_person(ae)[sub], idx),
            "coverage_80": ci_dict(per_person(cov)[sub], idx), "width": ci_dict(per_person(wid)[sub], idx),
            "per_stat": {s: {"abs_error": _r4(_nanmean(ae[sub, j])), "interval_score": _r4(_nanmean(isc[sub, j])),
                             "coverage_80": _r4(_nanmean(cov[sub, j])), "n": int((~np.isnan(Y[sub, j])).sum())}
                         for j, s in enumerate(stats_)},
        }
        if name in cell_quality:
            summary[name]["replaced"] = cell_quality[name]

    def better(x: str, y: str, metric: str = "interval_score") -> dict[str, Any] | None:
        """正值 = x 比 y 好（分數較低）。"""
        if x not in loss or y not in loss:
            return None
        return ci_dict(loss[y][metric] - loss[x][metric], idx)

    pairs = {"I vs N": ("I", "N"), "I vs Q": ("I", "Q"), "H vs I": ("H", "I"), "Q vs N": ("Q", "N"), "H vs N": ("H", "N"),
             "I vs pop": ("I", "pop"), "I vs lin": ("I", "lin"), "H vs lin": ("H", "lin"), "IQ vs Q": ("IQ", "Q"), "N vs pop": ("N", "pop"),
             "HQ vs H": ("HQ", "H"), "HI vs H": ("HI", "H"), "HQ vs Q": ("HQ", "Q"), "HQ vs lin": ("HQ", "lin")}
    comparisons = {}
    for label, (x, y) in pairs.items():
        c = better(x, y)
        if c:
            comparisons[label] = {"interval_score": c, "abs_error": better(x, y, "abs_error")}
    ablation = {}
    for g in schema.groups:
        c = better("I", f"I-{g}")  # 正值 = 拿掉這組欄位會變差 = 這組欄位有用
        if c:
            ablation[g] = {"importance_interval_score": c, "importance_abs_error": better("I", f"I-{g}", "abs_error")}
    result: dict[str, Any] = {
        "people": len(people), "scored_people": len(sub), "normalizer_range": {s: round(float(scale[j]), 4) for j, s in enumerate(stats_)},
        "truth_summary": {s: {"mean": _r4(_nanmean(Y[:, j])), "sd": _r4(float(np.nanstd(Y[:, j]))), "min": float(np.nanmin(Y[:, j])),
                              "max": float(np.nanmax(Y[:, j])), "defined": int((~np.isnan(Y[:, j])).sum())} for j, s in enumerate(stats_)},
        "methods": summary, "comparisons": comparisons, "ablation": ablation,
    }
    if all(k in loss for k in ("N", "I", "H")):
        result["share_of_H_gain_recovered_by_I"] = ratio_ci(loss["N"]["interval_score"] - loss["I"]["interval_score"],
                                                           loss["N"]["interval_score"] - loss["H"]["interval_score"], idx)
    if collected:
        result["recovery"] = recovery(people, subset, collected["profiles"], schema, samples, reps)
    result["criteria"] = evaluate_criteria(result, summary, task.tendency_fields)
    return result


def evaluate_criteria(res: Mapping[str, Any], summary: Mapping[str, Any], tendency_fields: Sequence[str] = TENDENCY_FIELDS) -> dict[str, Any]:
    """機器判定 docs/behavior-profile.md 第 9 節的成功標準（只套公式；解讀見文件）。"""
    comps, out = res["comparisons"], {}

    def lo(label: str, key: str = "interval_score") -> float | None:
        c = comps.get(label)
        return None if c is None else c[key]["lo"]

    out["P1_I_beats_N"] = None if lo("I vs N") is None else lo("I vs N") > 0
    base = summary.get("N", {}).get("interval_score", {}).get("value")
    if lo("I vs Q") is not None and base is not None:
        # "I vs Q" = 分數(Q) − 分數(I)，正值 = I 較好。非劣：I 不比 Q 差超過 5% × N 的分數 ⇔ 下界 > −margin
        out["P2_I_not_worse_than_Q"] = lo("I vs Q") > -NONINFERIORITY * base
        out["P2_I_better_than_Q"] = lo("I vs Q") > 0
    out["P3_Q_beats_N"] = None if lo("Q vs N") is None else lo("Q vs N") > 0
    out["P4_H_beats_N"] = None if lo("H vs N") is None else lo("H vs N") > 0
    out["P5_candidate_groups"] = [g for g, a in res["ablation"].items() if a["importance_interval_score"]["lo"] is not None and a["importance_interval_score"]["lo"] > 0]
    out["P5_order_by_point"] = sorted(res["ablation"], key=lambda g: -(res["ablation"][g]["importance_interval_score"]["value"] or 0))
    out["P8_I_beats_lin"] = None if lo("I vs lin") is None else lo("I vs lin") > 0
    rec = res.get("recovery") or {}
    out["P6_fields_above_majority"] = [f for f, e in rec.items() if "majority_baseline" in e and e["accuracy"]["value"] is not None
                                      and e["accuracy"]["value"] > e["majority_baseline"]["accuracy"]]
    out["P6_fields_below_or_equal_majority"] = [f for f, e in rec.items() if "majority_baseline" in e and e["accuracy"]["value"] is not None
                                               and e["accuracy"]["value"] <= e["majority_baseline"]["accuracy"]]
    tend = [rec[f] for f in tendency_fields if f in rec and rec[f]["accuracy"]["value"] is not None]
    out["P7_tendency_fields_above_majority"] = (all(e["accuracy"]["value"] > e["majority_baseline"]["accuracy"] for e in tend) if tend else None)
    return out


# ----------------------------------------------------------------------------------------------
# 載入資料、報告、CLI
# ----------------------------------------------------------------------------------------------


def load_step1() -> list[Person]:
    return build_step1(lp.load_panel())


def load_step0(run_dir: Path = V3_RUN) -> list[Person]:
    if not (run_dir / "run.json").exists():
        raise FileNotFoundError(f"找不到 {run_dir}（outputs/ 不進 git；請先跑 scripts/invest/run.py 或還原 outputs 備份）")
    from invest.metrics import load_run
    from memory.layers import load_layer
    from personas.store import load_persona_set

    run = load_run(run_dir)
    meta = run["meta"]
    from invest.segments import load_segments
    seg_meta, _ = load_segments(meta["config"]["segments"])
    personas = {p["persona_id"]: p for p in load_persona_set(seg_meta["persona_set"])}
    life = load_layer(seg_meta["persona_set"], seg_meta["life_layer"])
    return build_step0(run, personas, life)


def loader(step: str) -> Callable[[], list[Person]]:
    return load_step1 if step == "1" else load_step0


def print_dry_run(step: str, people: Sequence[Person], subset: Sequence[int], schema: Schema, conditions: Sequence[str], args: argparse.Namespace) -> dict[str, Any]:
    plan = dry_run_plan(people, schema, conditions, args.samples, subset)
    c = plan["calls"]
    print(f"\n== 步驟 {step}（{'模擬代理人' if step == '0' else '真人實驗室資料'}）：{plan['people']} 人 × {args.samples} 次抽樣 ==")
    print(f"  A（推論輪廓）：{c['A']:,} 次呼叫；system {plan['A']['system_tokens']} tokens，user 平均 {plan['A']['user_tokens_mean']:,}；"
          f"{plan['A']['cost_mid']:.2f} 美元（範圍 {plan['A']['cost_low']:.2f} 到 {plan['A']['cost_high']:.2f}）")
    print(f"  B（預測後半段）：{c['B']:,} 次呼叫（" + "、".join(f"{k} {v}" for k, v in c["B_by_condition"].items()) + f"）；system {plan['B']['system_tokens']} tokens，"
          f"user 平均 {plan['B']['user_tokens_mean']:,}；{plan['B']['cost_mid']:.2f} 美元（範圍 {plan['B']['cost_low']:.2f} 到 {plan['B']['cost_high']:.2f}）")
    t = plan["total"]
    print(f"  合計：{t['calls']:,} 次呼叫，約 {t['cost_mid']:.2f} 美元（範圍 {t['cost_low']:.2f} 到 {t['cost_high']:.2f}）；走 Batch 約半價 {t['cost_mid'] / 2:.2f}")
    if args.show_prompt and subset:
        p = people[subset[0]]
        for rp in (render_infer(schema, p), render_predict(schema, p, "I", placeholder_profile(schema))):
            print("=" * 30, rp.id, "SYSTEM", "=" * 30, *rp.system, "=" * 30, "USER", "=" * 30, rp.user, sep="\n")
    return plan


def fmt_ci(x: Mapping[str, Any] | None, digits: int = 3) -> str:
    if not x or x["value"] is None:
        return "—"
    if x["lo"] is None:
        return f"{x['value']:.{digits}f}"
    return f"{x['value']:.{digits}f} [{x['lo']:.{digits}f}, {x['hi']:.{digits}f}]"


def print_score(step: str, res: Mapping[str, Any]) -> None:
    print(f"\n== 步驟 {step} 評分：{res['scored_people']} 人（區間分數越低越好；比較的差值正值 = 前者較好）==")
    print(f"{'方法':<14}{'區間分數':>26}{'點估計誤差':>26}{'覆蓋率 80%':>24}{'寬度':>20}")
    for name, m in res["methods"].items():
        print(f"{name:<14}{fmt_ci(m['interval_score']):>26}{fmt_ci(m['abs_error']):>26}{fmt_ci(m['coverage_80'], 2):>24}{fmt_ci(m['width'], 2):>20}")
    for label, c in res["comparisons"].items():
        print(f"{label:<12}區間分數差 {fmt_ci(c['interval_score'], 4):>34}   點估計誤差差 {fmt_ci(c['abs_error'], 4):>34}")
    for g, a in res["ablation"].items():
        print(f"消融 {g:<12}重要性（I−g − I）{fmt_ci(a['importance_interval_score'], 4):>34}")
    if "recovery" in res:
        for f, e in res["recovery"].items():
            base = e.get("majority_baseline", {}).get("accuracy")
            print(f"復原 {f:<20}n={e['n']:<3}準確率 {fmt_ci(e['accuracy'])}" + (f"（眾數基準 {base:.3f}）" if base is not None else ""))
    print("判定：", json.dumps(res["criteria"], ensure_ascii=False))


def _json_clean(x: Any) -> Any:
    """NaN、Infinity 不是合法的 JSON：換成 null。"""
    if isinstance(x, dict):
        return {str(k): _json_clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_clean(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        x = x.item()
    return None if isinstance(x, float) and not math.isfinite(x) else x


def write_json(path: Path, obj: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_clean(obj), ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def run_step(step: str, people: Sequence[Person], subset: Sequence[int], schema: Schema, conditions: Sequence[str], args: argparse.Namespace,
             complete_fn: Callable | None = None, live: bool = False, task: Task = STEP01) -> dict[str, Any]:
    collected = collect_step(people, subset, schema, conditions, args, complete_fn, live, task)
    res = score_step(people, subset, schema, conditions, collected, args.samples, args.reps, task)
    usage = collected["usage"]
    prompts = {"infer": task.infer(schema, people[subset[0]]).versions, "predict": task.predict(schema, people[subset[0]], "N").versions}
    result = {
        "experiment": "behavior_profile", "step": int(step), "design": "docs/behavior-profile.md", "model": args.model, "effort": args.effort,
        "samples": args.samples, "schema_version": schema.version, "conditions": list(conditions), "prompt_versions": prompts,
        "subjects": [people[i].pid for i in subset], "usage_this_run": usage, "cost_usd_this_run": round(usage_cost(usage), 3),
        "quality": {"infer": collected["infer_quality"], "predict": collected["predict_quality"], "failures": collected["failures"]},
        "bootstrap": {"reps": args.reps, "seed": SEED, "unit": "person"}, **res,
    }
    print_score(step, res)
    print(f"本次用量：{usage}，約 {usage_cost(usage):.3f} 美元（依一般價）")
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--step", choices=["0", "1", "2", "all"], default="all", help="all = 步驟 0 與 1；步驟 2（FAR-Trans）要明確寫 --step 2")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="只算呼叫數與花費（預設）")
    mode.add_argument("--run", action="store_true", help="呼叫 API（Haiku、high）補齊缺的結果，再評分")
    mode.add_argument("--score", action="store_true", help="只評分已快取的結果（離線）")
    mode.add_argument("--offline", action="store_true", help="只有 --step 2：全部合格客戶，銀行 KYC 能不能預測後半段交易（不需要 API）")
    mode.add_argument("--write-schema", action="store_true", help="只有 --step 2：由 questionnaires.csv 重新產生 data/reference/mifid_profile.yaml")
    parser.add_argument("--limit", type=int, default=None, help="只取 N 位（各組輪流，固定種子）；基準仍用全部人訓練")
    parser.add_argument("--conditions", default=DEFAULT_CONDITIONS, help="逗號分隔；可加 IQ（選用）")
    parser.add_argument("--samples", type=int, default=SAMPLES)
    parser.add_argument("--effort", default=EFFORT)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--chunk", type=int, default=0, help="每批送出的呼叫數；0 = Batch 整批一次、直接呼叫每 200 次一批")
    parser.add_argument("--reps", type=int, default=REPS, help="bootstrap 次數")
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    parser.add_argument("--show-prompt", action="store_true")
    parser.add_argument("--v3-run", default=str(V3_RUN))
    parser.add_argument("--far-dir", default=None, help="步驟 2：FAR-Trans 資料夾（預設 data/raw/glasgow_far_trans/x/FAR-Trans）")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None, complete_fn: Callable | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    if args.step == "2":
        import behavior_profile_far as far

        args.far_dir = args.far_dir or str(far.RAW_DIR)
        return far.main_step2(args, complete_fn)
    if args.offline or args.write_schema:
        raise SystemExit("--offline 與 --write-schema 只能搭配 --step 2")
    schema = load_schema()
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    bad = [c for c in conditions if c not in valid_conditions(schema)]
    if bad:
        raise SystemExit(f"未知的條件：{bad}；可用 {valid_conditions(schema)}")
    steps = ["0", "1"] if args.step == "all" else [args.step]
    totals = {"calls": 0, "cost_low": 0.0, "cost_mid": 0.0, "cost_high": 0.0}
    for step in steps:
        try:
            people = load_step0(Path(args.v3_run)) if step == "0" else load_step1()
        except FileNotFoundError as exc:
            if args.step != "all":
                raise
            print(f"\n步驟 {step} 略過：{exc}")
            continue
        subset = select_people(people, args.limit)
        if args.run or args.score:
            result = run_step(step, people, subset, schema, conditions, args, complete_fn, live=args.run)
            out = Path(args.out_dir) / f"behavior_profile_step{step}.json"
            write_json(out, result)
            print(f"已寫入 {out}")
        else:
            plan = print_dry_run(step, people, subset, schema, conditions, args)
            for k in totals:
                totals[k] += plan["total"][k]
    if not (args.run or args.score) and len(steps) > 1:
        print(f"\n== 全部：{totals['calls']:,} 次呼叫，約 {totals['cost_mid']:.2f} 美元（範圍 {totals['cost_low']:.2f} 到 {totals['cost_high']:.2f}）；"
              f"走 Batch 約半價 {totals['cost_mid'] / 2:.2f} ==")
        print(f"估計方式：{lp.CHARS_PER_TOKEN} 字元 / token；輸出每次 {OUT_TOKENS['low']:,} / {OUT_TOKENS['mid']:,} / {OUT_TOKENS['high']:,} tokens（低 / 中 / 高；"
              f"依據：lp medium 實測約 630、twin_self medium 約 1,433，high 假設為 1.25 到 2.5 倍）；Haiku 輸入 {lp.PRICE_IN}、輸出 {lp.PRICE_OUT} 美元 / 百萬 tokens。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

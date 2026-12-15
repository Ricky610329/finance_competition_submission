"""市場消息後的行為分級：步驟 1，24 位提示代理人（事先登錄）。規則全文：docs/news-tiers.md 第 10 節。

24 位代理人（4 風險等級 × 3 活動質感 × 2 寫法）× 6 個資訊條件 × 6 則市場消息 × 重複 2 次 = 1,728 次呼叫。
每次呼叫要代理人對下週 5 種結果給機率（大幅減碼、小幅減碼、不動、小幅加碼、大幅加碼）加一句理由。
只用 Haiku（claude-haiku-5-5）、推理強度 medium、直接呼叫（不走 Batch）。

    uv run python scripts/experiments/news_tiers_agents.py plan                 # 組 1,728 個提示、估花費；不呼叫 API
    uv run python scripts/experiments/news_tiers_agents.py pilot --execute      # 36 次，量用量
    uv run python scripts/experiments/news_tiers_agents.py run --execute --spend-cap 4
    uv run python scripts/experiments/news_tiers_agents.py analyze              # 寫 docs/experiments/news_tiers_agents.json

資料與原始回應都在 outputs/news_tiers/（不進 git）。輸出的 json 只有彙總，沒有客戶 ID。
真人資料只有兩處進來：(1) plan 用開發期主要母體的中位數與眾數組提示（不用任何行為）；
(2) 真人的質感比重（開發期「平」週的個人交易率分組），只用在 E5 的加權，從不進提示。
analyze 只讀回應檔、plan 存下的彙總和 docs/experiments/news_tiers_real.json，不需要網路也不需要原始資料。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import news_tiers_real as nt  # noqa: E402  只用它的常數、分級與載入函式，不改它

os.environ.setdefault("LLM_MAX_CONCURRENCY", "8")  # .env 預設 4；只在這個程序內調高（要在 import llm 之前），不改 .env
warnings.filterwarnings("ignore", category=RuntimeWarning)  # 空組的平均、標準差會有 NaN 警告，結果已另外處理

ROOT = nt.ROOT
WORKDIR = ROOT / "outputs" / "news_tiers"
MOCK_WORKDIR = ROOT / "outputs" / "news_tiers_mock"
CONTEXT_NAME = "context.json"
STORE_NAME = "calls.jsonl"
AGENTS_PATH = ROOT / "data" / "news_tiers" / "agents_v1.yaml"
REAL_JSON = nt.OUT_JSON
OUT_JSON = ROOT / "docs" / "experiments" / "news_tiers_agents.json"

# ---- 登錄的常數（docs/news-tiers.md 第 10 節）-------------------------------------------------------------------
MODEL = "claude-haiku-5-5"
EFFORT = "medium"
MAX_TOKENS = 8000  # 結構化輸出加推理；超過就視為無效（stop_reason = max_tokens）
HARD_CAP = 4.0  # 10.5：花費上限（美元），試跑加正式跑合計；--spend-cap 只能調低
EXTRAPOLATION_MARGIN = 1.3  # 10.5：試跑推算 × 1.3 超過上限就停
SUM_TOL = 0.02  # 10.5：機率和與 1 差超過這個、或有負值，視為無效
CONDS = ("I0", "I1", "I2g", "I2l", "I3g", "I3l")
MSGS = ("D1", "D2", "M1", "M2", "M3", "M4")
FIXED_WEEKS = {"D1": "2020-03-01", "D2": "2020-06-14"}  # 10.4：兩個強跌週用日期指定
MSG_BIN_KEY = {"D1": "strong_drop", "D2": "strong_drop", "M1": "drop", "M2": "flat", "M3": "rise", "M4": "strong_rise"}
TITLES = {"strong_drop": "Stock market plunge", "drop": "Stocks decline", "flat": "Quiet week for stocks", "rise": "Stocks advance", "strong_rise": "Stock market rally"}
TEXTURES = ("rare", "occasional", "frequent")
WORDINGS = ("explicit", "background")
RISKS = ("conservative", "income", "balanced", "aggressive")  # 與 nt.RISK_KEYS 同序
OUT_KEYS = ("large_reduce", "small_reduce", "no_orders", "small_add", "large_add")  # 與 nt.LEVEL_KEYS 同序
CAP_LABELS = ("under 30,000 EUR", "30,000 to 80,000 EUR", "80,000 to 300,000 EUR", "over 300,000 EUR")  # 與 info_ladder 的 CAP_NAMES 相同
POS_WEIGHTS = (45, 35, 20)  # 10.3：3 檔的比重（%）
POS_OFFSETS = (5, 0, -5)  # 10.3：3 檔的盈虧 = 整體值 +5、0、−5 個百分點，依序對應比重 45、35、20
PILOT_AGENT = ("balanced", "occasional", "explicit")
CONC_THREADS = 8
V_GAP_MIN = 0.01  # 10.7：1 個百分點
EPS = 1e-12
TEXTURE_MIN_WEEKS = 20  # 10.6／D5：至少 20 週在母體內
INITIAL_WORST_COST = 0.006  # 還沒有任何用量資料時，單次呼叫的最壞估計（美元）


# =============================================================================================
# 代理人
# =============================================================================================

def load_agents(path: Path = AGENTS_PATH) -> list[dict[str, Any]]:
    """讀 agents_v1.yaml，組 24 位代理人：id、風險、質感、寫法、角色說明（persona）。"""
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    out = []
    for w in WORDINGS:
        for r in RISKS:
            for t in TEXTURES:
                if w == "explicit":
                    persona = cfg["explicit_template"].format(weeks=cfg["explicit_weeks"][t])
                else:
                    persona = cfg["background"][r][t]
                out.append({"id": f"{r}_{t}_{w}", "risk": r, "texture": t, "wording": w, "risk_label": cfg["risk_labels"][r], "persona": persona})
    return out


# =============================================================================================
# 市場消息與資訊條件（純函式，用合成的 ctx 就能測）
# =============================================================================================

def _round_half_up(x: float) -> int:
    return int(math.floor(abs(x) + 0.5)) * (1 if x >= 0 else -1)


def select_weeks(weeks: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """10.4：D1、D2 用日期指定；M1 到 M4 取該級的開發期週中「週報酬最接近該級中位數」的一週（一樣接近取較早）。

    weeks：開發期的週，每筆至少有 t、week_end、ret1、bin（0 到 4）。
    """
    by_end = {w["week_end"]: w for w in weeks}
    chosen: dict[str, dict[str, Any]] = {}
    for m, d in FIXED_WEEKS.items():
        if d not in by_end:
            raise KeyError(f"開發期沒有 {d} 那一週")
        chosen[m] = dict(by_end[d])
    for m in ("M1", "M2", "M3", "M4"):
        b = nt.BIN_KEYS.index(MSG_BIN_KEY[m])
        ws = sorted((w for w in weeks if w["bin"] == b), key=lambda w: w["t"])
        if not ws:
            raise ValueError(f"開發期沒有 {MSG_BIN_KEY[m]} 級的週")
        med = float(np.median([w["ret1"] for w in ws]))
        best = ws[0]
        for w in ws[1:]:  # 嚴格更近才換；差在 1e-12 內算一樣近，保留較早的
            if abs(w["ret1"] - med) < abs(best["ret1"] - med) - EPS:
                best = w
        chosen[m] = dict(best)
    return chosen


def position_pnls(overall: int) -> list[float]:
    """10.3：3 檔的盈虧 = 整體值 +5、0、−5 個百分點（三檔同號）；跨過 0 時改成整體值的 1.5、1、0.5 倍（依序同一順序）。
    「跨過 0」= 最小值 < 0 < 最大值；剛好落在 0 不算跨過。"""
    vals = [overall + o for o in POS_OFFSETS]
    if min(vals) < 0 < max(vals):
        return [1.5 * overall, 1.0 * overall, 0.5 * overall]
    return [float(v) for v in vals]


def fmt_pct(x: float, nd: int = 1, sign: bool = True) -> str:
    return f"{x:+.{nd}f}%" if sign else f"{x:.{nd}f}%"


def fmt_pnl(x: float) -> str:
    return f"{x:+.0f}%" if abs(x - round(x)) < 1e-9 else f"{x:+.1f}%"


def market_text(bin_key: str, ret1: float, ret4: float) -> str:
    return (f"Headline: {TITLES[bin_key]}\nStock index return last week: {fmt_pct(100 * ret1)}\n"
            f"Stock index return over the last 4 weeks: {fmt_pct(100 * ret4)}")


def assets_text(total_eur: int, cap_label: str) -> str:
    return f"Total value of your investments at the bank: about EUR {total_eur:,}.\nThe bank rates your investment capacity as: {cap_label}."


def positions_text(overall_pct: int, week_ret1: float, total_eur: int | None) -> str:
    """overall_pct：整體帳面盈虧（整數 %，正為賺、負為賠）；total_eur 給了才寫各檔歐元市值（I3），否則只有百分比（I2）。"""
    pnls = position_pnls(overall_pct)
    word = "gain" if overall_pct >= 0 else "loss"
    lines = [f"Overall you have an unrealized {word} of about {abs(overall_pct)}% on what you paid for your investments.",
             "Your three largest holdings (all stocks):"]
    for name, wgt, pnl in zip("ABC", POS_WEIGHTS, pnls):
        eur = f", about EUR {_round_half_up(total_eur * wgt / 100):,}" if total_eur is not None else ""
        lines.append(f"- Stock {name}: {wgt}% of your portfolio{eur}; unrealized {fmt_pnl(pnl)} versus the price you paid; {fmt_pct(100 * week_ret1)} last week")
    return "\n".join(lines)


def build_design(ctx: dict[str, Any]) -> dict[str, Any]:
    """ctx（開發期的彙總）→ 6 則消息、各風險等級的資產數值、各則消息的整體盈虧。不看任何行為。"""
    chosen = select_weeks(ctx["weeks"])
    msgs: dict[str, Any] = {}
    for m in MSGS:
        w = chosen[m]
        if w.get("ret4") is None or (isinstance(w["ret4"], float) and math.isnan(w["ret4"])):
            raise ValueError(f"{m}（週 {w['t']}）沒有 4 週報酬")
        u = ctx["unreal"][str(w["t"])]
        msgs[m] = {"t": w["t"], "week_end": w["week_end"], "bin": MSG_BIN_KEY[m], "ret1": w["ret1"], "ret4": w["ret4"],
                   "text": market_text(MSG_BIN_KEY[m], w["ret1"], w["ret4"]),
                   "overall_gain_pct": _round_half_up(100 * u["gain"]), "overall_loss_pct": _round_half_up(100 * u["loss"])}
        if msgs[m]["overall_gain_pct"] <= 0 or msgs[m]["overall_loss_pct"] >= 0:
            raise ValueError(f"{m}：帳面賺的中位數須為正、賠的須為負：{msgs[m]}")
    assets = {}
    for i, r in enumerate(RISKS):
        rk = ctx["risk"][nt.RISK_KEYS[i]]
        total = _round_half_up(rk["v_median"] / 1000) * 1000
        assets[r] = {"total_eur": total, "cap_label": CAP_LABELS[rk["cap_mode"]], "text": assets_text(total, CAP_LABELS[rk["cap_mode"]])}
    return {"messages": msgs, "assets": assets}


def condition_blocks(cond: str, risk: str, msg: str, design: dict[str, Any]) -> tuple[str | None, str | None]:
    """10.3：條件 → (assets 區塊, positions 區塊)。I2 只給百分比，I3 加各檔歐元市值（用該風險等級的總市值）。"""
    a = design["assets"][risk]
    m = design["messages"][msg]
    has_assets = cond in ("I1", "I3g", "I3l")
    pos_kind = {"I2g": "gain", "I3g": "gain", "I2l": "loss", "I3l": "loss"}.get(cond)
    assets = a["text"] if has_assets else None
    positions = None
    if pos_kind:
        overall = m["overall_gain_pct"] if pos_kind == "gain" else m["overall_loss_pct"]
        positions = positions_text(overall, m["ret1"], a["total_eur"] if cond.startswith("I3") else None)
    return assets, positions


def render_all(agents: list[dict[str, Any]], design: dict[str, Any]) -> dict[tuple[str, str, str], Any]:
    """所有（代理人、條件、消息）的提示（864 個不同的提示；每個呼叫 2 次）。"""
    import llm

    prompt = llm.load_prompt("news_tiers/react_v1")
    out = {}
    for ag in agents:
        for c in CONDS:
            for m in MSGS:
                assets, positions = condition_blocks(c, ag["risk"], m, design)
                out[(ag["id"], c, m)] = prompt.render(risk=ag["risk_label"], persona=ag["persona"], assets=assets, positions=positions, market=design["messages"][m]["text"])
    return out


# =============================================================================================
# 輸出驗證
# =============================================================================================

def output_schema() -> dict[str, Any]:
    props: dict[str, Any] = {k: {"type": "number"} for k in OUT_KEYS}
    props["reason"] = {"type": "string"}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def validate_output(text: str) -> tuple[np.ndarray | None, str, str]:
    """10.5：機率和與 1 差超過 0.02、或有負值，無效。回傳 (重新正規化後的 5 維機率或 None, 理由句, 狀態)。
    狀態：ok、json、schema、negative、sum。通過者除以總和，讓和剛好是 1。"""
    try:
        obj = json.loads((text or "").strip())
    except ValueError:
        return None, "", "json"
    if not isinstance(obj, dict):
        return None, "", "schema"
    vals = []
    for k in OUT_KEYS:
        v = obj.get(k)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            return None, "", "schema"
        vals.append(float(v))
    reason = obj.get("reason") if isinstance(obj.get("reason"), str) else ""
    p = np.array(vals)
    if (p < 0).any():
        return None, reason, "negative"
    s = float(p.sum())
    if abs(s - 1.0) > SUM_TOL:
        return None, reason, "sum"
    return p / s, reason, "ok"


# =============================================================================================
# 呼叫、帳本與續跑
# =============================================================================================

@dataclass(frozen=True)
class Task:
    agent: str
    cond: str
    msg: str
    rep: int

    @property
    def key(self) -> str:
        return f"{self.agent}|{self.cond}|{self.msg}|{self.rep}"


def all_tasks(agents: list[dict[str, Any]]) -> list[Task]:
    return [Task(a["id"], c, m, r) for a in agents for c in CONDS for m in MSGS for r in (1, 2)]


def pilot_tasks(agents: list[dict[str, Any]]) -> list[Task]:
    """10.5：1 位（平衡 × 偶爾 × 明寫）× 6 條件 × 6 則 × 1 次 = 36 次。"""
    pid = "_".join(PILOT_AGENT)
    assert pid in {a["id"] for a in agents}
    return [Task(pid, c, m, 1) for c in CONDS for m in MSGS]


def cost_of(usage: dict[str, int]) -> float:
    """價格取自 lp_disposition（Haiku 每百萬 tokens 輸入 0.10、輸出 0.50，快取讀取一成、寫入 1.25 倍）；src/llm/ 沒有價格表。"""
    import lp_disposition as lpd

    return float(lpd.usage_cost(usage))


class Store:
    """回應與帳本（JSONL，每次 API 嘗試一行：成功、無效、錯誤都記）。執行緒安全，可續跑。"""

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.rows: list[dict[str, Any]] = []
        self.by_key: dict[str, list[dict[str, Any]]] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self._index(json.loads(line))

    def _index(self, r: dict[str, Any]) -> None:
        self.rows.append(r)
        self.by_key.setdefault(r["task"], []).append(r)

    def add(self, rec: dict[str, Any]) -> None:
        with self.lock:
            self._index(rec)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def spent(self) -> float:
        return float(sum(r.get("cost", 0.0) for r in self.rows))

    def state(self, task_key: str) -> tuple[str, int]:
        """('done'|'todo', 已經用掉的無效嘗試次數)。有一次有效，或已有 2 次無效，就算做完（後者記為缺漏）。API 錯誤不算嘗試，下次續跑會再試。"""
        recs = self.by_key.get(task_key, [])
        if any(r["kind"] == "ok" for r in recs):
            return "done", 0
        n_bad = sum(1 for r in recs if r["kind"] == "invalid")
        return ("done" if n_bad >= 2 else "todo"), n_bad


def live_call(prompt: Any) -> dict[str, Any]:
    """一次直接呼叫（llm.complete 不走 Batch）。Haiku、medium、結構化輸出；回傳的模型必須是 Haiku。"""
    import llm

    settings = replace(llm.get_settings(), anthropic_effort=EFFORT)
    t0 = time.time()
    try:
        r = llm.complete(list(prompt.system), prompt.user, provider="anthropic", model=MODEL, max_tokens=MAX_TOKENS, settings=settings, output_schema=output_schema())
    except llm.RefusalError:
        return {"text": "", "stop_reason": "refusal", "model": MODEL, "seconds": round(time.time() - t0, 2), "usage": {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}}
    if not r.model.startswith("claude-haiku-"):
        raise RuntimeError(f"回傳的模型不是 Haiku：{r.model}")
    return {"text": r.text, "stop_reason": r.stop_reason, "model": r.model, "seconds": round(time.time() - t0, 2),
            "usage": {"input": r.input_tokens, "output": r.output_tokens, "cache_read": r.cache_read_tokens, "cache_write": r.cache_write_tokens}}


def mock_call(prompt: Any) -> dict[str, Any]:
    """替身：只依提示雜湊決定，可重現。用在開發時檢查流程，不花錢。"""
    seed = int(hashlib.sha256(prompt.prompt_hash.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    p = rng.dirichlet([1, 1, 6, 1, 1])
    obj = {k: round(float(v), 4) for k, v in zip(OUT_KEYS, p)}
    obj["reason"] = "mock"
    return {"text": json.dumps(obj), "stop_reason": "end_turn", "model": MODEL + "-mock", "seconds": 0.0, "usage": {"input": 700, "output": 900, "cache_read": 0, "cache_write": 0}}


class CapReached(RuntimeError):
    pass


class Runner:
    """依序（多執行緒）跑任務：續跑、無效重問一次、花費上限（送出前先預留最壞情況）。"""

    def __init__(self, store: Store, prompts: dict[tuple[str, str, str], Any], call_fn: Callable[[Any], dict[str, Any]], cap: float | None,
                 workers: int = CONC_THREADS, stage: str = "run", worst_cost: float = INITIAL_WORST_COST, log: Callable[[str], None] = print):
        self.store, self.prompts, self.call_fn, self.cap, self.workers, self.stage, self.log = store, prompts, call_fn, cap, workers, stage, log
        self.worst = worst_cost
        self.lock = threading.Lock()
        self.inflight = 0
        self.stop = False
        self.stop_reason = ""
        self.errors = 0
        self.consec_errors = 0
        self.calls_made = 0
        self.max_cost = 0.0

    def _reserve(self) -> bool:
        with self.lock:
            if self.stop:
                return False
            if self.cap is not None and self.store.spent() + (self.inflight + 1) * self.worst > self.cap:
                self.stop, self.stop_reason = True, f"花費 {self.store.spent():.4f} 美元加上在途呼叫的最壞估計會超過上限 {self.cap:.2f}"
                return False
            self.inflight += 1
            return True

    def _release(self) -> None:
        with self.lock:
            self.inflight -= 1

    def run_task(self, t: Task) -> None:
        while True:
            state, n_bad = self.store.state(t.key)
            if state == "done" or self.stop:
                return
            attempt = n_bad + 1
            if not self._reserve():
                return
            try:
                prompt = self.prompts[(t.agent, t.cond, t.msg)]
                try:
                    res = self.call_fn(prompt)
                except Exception as e:  # noqa: BLE001  連線、額度、重試用盡：記下來，下次續跑會再試
                    with self.lock:
                        self.errors += 1
                        self.consec_errors += 1
                        if self.consec_errors >= 10:
                            self.stop, self.stop_reason = True, f"連續 10 次 API 錯誤，最後一個：{type(e).__name__}: {str(e)[:200]}"
                    self.store.add({"task": t.key, "stage": self.stage, "agent": t.agent, "cond": t.cond, "msg": t.msg, "rep": t.rep, "attempt": attempt, "kind": "error",
                                    "error": f"{type(e).__name__}: {str(e)[:300]}", "cost": 0.0, "prompt_hash": prompt.prompt_hash, "ts": time.time()})
                    return
                usage = res["usage"]
                cost = cost_of(usage)
                p, reason, why = validate_output(res["text"])
                if res["stop_reason"] in ("max_tokens", "refusal"):
                    p, why = None, res["stop_reason"]
                kind = "ok" if p is not None else "invalid"
                with self.lock:
                    self.consec_errors = 0
                    self.calls_made += 1
                    self.max_cost = max(self.max_cost, cost)
                    if self.calls_made >= 5:  # 有足夠的實測用量後，最壞估計 = 目前最貴一次的 1.5 倍
                        self.worst = max(self.max_cost * 1.5, 0.0005)
                self.store.add({"task": t.key, "stage": self.stage, "agent": t.agent, "cond": t.cond, "msg": t.msg, "rep": t.rep, "attempt": attempt, "kind": kind, "why": why,
                                "probs": None if p is None else [float(x) for x in p], "reason": reason, "text": res["text"], "stop_reason": res["stop_reason"],
                                "usage": usage, "cost": cost, "seconds": res.get("seconds"), "model": res.get("model"), "prompt_hash": prompt.prompt_hash, "ts": time.time()})
            finally:
                self._release()
            if kind == "ok":
                return

    def run(self, tasks: list[Task]) -> None:
        todo = [t for t in tasks if self.store.state(t.key)[0] == "todo"]
        self.log(f"待跑 {len(todo)} 個（全部 {len(tasks)}，已完成 {len(tasks) - len(todo)}）；執行緒 {self.workers}；已花 {self.store.spent():.4f} 美元；上限 {self.cap}")
        t0 = time.time()
        done = 0
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            futs = [ex.submit(self.run_task, t) for t in todo]
            for f in futs:
                f.result()
                done += 1
                if done % 100 == 0:
                    self.log(f"  {done}/{len(todo)}  花費 {self.store.spent():.4f}  {time.time() - t0:.0f} 秒")
        if self.stop:
            self.log(f"停止：{self.stop_reason}")


# =============================================================================================
# 開發期的彙總（要讀 data/curated/；只用在 plan）
# =============================================================================================

def build_context(log: Callable[[str], None] = print) -> dict[str, Any]:
    """開發期（週 t ≤ 128）、主要母體、排除 DH：每週的指數報酬、各風險等級的總市值中位數與投資能力眾數、
    每週帳面賺／賠列的 unreal_pct 中位數，以及真人的質感比重（開發期「平」週個人交易率分組）。

    前三項用在提示（不含任何行為）；質感比重只用在 E5 的加權。"""
    import pandas as pd

    inp = nt.load_inputs(log)
    t_max, n_cid = inp["t_max"], inp["n_cid"]
    n_w = t_max + 2
    arr = nt.weekly_arrays(inp["trades"], n_cid, n_w)
    pos_sum = nt.position_sums(inp["pos"], n_cid, t_max + 1)
    P = nt.build_population(inp, pos_sum)
    panel = inp["panel"]
    dev_t1 = nt.last_week_ending_by(nt.DEV_END) - 1
    t = P["t"].to_numpy()
    dev = (t <= dev_t1) & P["primary"].to_numpy()
    log(f"開發期主要母體 {int(dev.sum()):,} 列（t ≤ {dev_t1}）")

    # 指數的 1 週與 4 週報酬（4 週 = 週 t−3 到 t 的累積）；step 0 沒讀 idx_ret_4w，這裡只讀開發期的週
    wk = pd.read_parquet(nt.CURATED / "panel.parquet", filters=[("week", "<=", dev_t1)], columns=["week", "idx_ret_1w", "idx_ret_4w"]).groupby("week").first()
    dev_weeks = np.unique(t[dev])
    weeks = []
    for w in dev_weeks:
        r1, r4 = float(wk.loc[w, "idx_ret_1w"]), float(wk.loc[w, "idx_ret_4w"])
        if math.isnan(r1):  # 第 0 週沒有週報酬，不能當刺激
            continue
        weeks.append({"t": int(w), "week_end": str(nt.week_end_date(int(w)).date()), "ret1": r1, "ret4": None if math.isnan(r4) else r4,
                      "bin": int(nt.stimulus_bin(np.array([r1]))[0])})

    risk_arr, cap_arr, V = P["risk"].to_numpy(), P["cap"].to_numpy(), P["V"].to_numpy()
    risk_info = {}
    for i, name in enumerate(nt.RISK_KEYS):
        m = dev & (risk_arr == i)
        caps = np.bincount(cap_arr[m & (cap_arr >= 0)], minlength=4)
        risk_info[name] = {"rows": int(m.sum()), "v_median": float(np.median(V[m])), "cap_counts": [int(c) for c in caps], "cap_mode": int(np.argmax(caps))}

    u = panel["unreal_pct"].to_numpy(np.float64)
    gl = P["gl"].to_numpy()
    df = pd.DataFrame({"t": t[dev], "u": u[dev], "gl": gl[dev]})
    unreal = {}
    for w, g in df.groupby("t"):
        gain, loss = g.loc[g["gl"] == 1, "u"], g.loc[g["gl"] == 0, "u"]
        unreal[str(int(w))] = {"gain": float(gain.median()), "loss": float(loss.median()), "n_gain": int(len(gain)), "n_loss": int(len(loss))}

    # ---- 質感比重（真人，開發期「平」週；只用在 E5 的加權）----
    s1 = P["s1"].to_numpy()
    flat = dev & (nt.stimulus_bin(s1) == 2)
    cid = P["cid"].to_numpy()
    traded = ((arr["NB"] + arr["NS"])[cid, np.minimum(t + 1, n_w - 1)] > 0)
    fl = pd.DataFrame({"cid": cid[flat], "risk": risk_arr[flat], "tr": traded[flat].astype(float)})
    allc = fl.groupby("cid")["tr"].agg(["sum", "count"])
    allc = allc[allc["count"] >= TEXTURE_MIN_WEEKS]
    gate = {"n_customers": int(len(allc)), "never_traded_share": float((allc["sum"] == 0).mean())}
    log(f"質感比重的對照：{gate}（步驟 0 的 D5：10,645 人、從未交易 78.83%）")
    tex = {}
    for i, name in enumerate(nt.RISK_KEYS):
        g = fl[fl["risk"] == i].groupby("cid")["tr"].agg(["sum", "count"])
        g = g[g["count"] >= TEXTURE_MIN_WEEKS]
        rate = (g["sum"] / g["count"]).to_numpy()
        counts = [int((rate == 0).sum()), int(((rate > 0) & (rate < 0.10)).sum()), int((rate >= 0.10).sum())]
        n = sum(counts)
        tex[name] = {"n_customers": n, "counts": counts, "weights": [c / n for c in counts]}
    return {"dev_t_max": int(dev_t1), "weeks": weeks, "risk": risk_info, "unreal": unreal, "texture": tex, "texture_gate": gate,
            "rules": {"texture": "同一客戶、同一風險等級的「平」級週（開發期主要母體）至少 20 週；個人交易率 0 = rare、大於 0 且未滿 10% = occasional、10% 以上 = frequent"}}


def load_context(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise SystemExit(f"找不到 {path}；先執行 plan")
    return json.loads(path.read_text(encoding="utf-8"))


# =============================================================================================
# 分析（純函式；只吃回應紀錄、ctx 與步驟 0 的結果）
# =============================================================================================

def entropy(p: np.ndarray, axis: int = -1) -> np.ndarray:
    """除以 log 5 的熵（0 到 1）。"""
    p = np.asarray(p, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.where(p > 0, p * np.log(p), 0.0).sum(axis=axis)
    return h / math.log(p.shape[axis])


def build_arrays(rows: list[dict[str, Any]], agents: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """回應紀錄 → R[寫法, 風險, 質感, 條件, 消息, 重複, 5]（缺漏為 NaN）與 X = 重複平均（只平均有效的）。"""
    idx = {a["id"]: (WORDINGS.index(a["wording"]), RISKS.index(a["risk"]), TEXTURES.index(a["texture"])) for a in agents}
    R = np.full((2, 4, 3, len(CONDS), len(MSGS), 2, 5), np.nan)
    for r in rows:
        if r["kind"] != "ok":
            continue
        w, ri, ti = idx[r["agent"]]
        R[w, ri, ti, CONDS.index(r["cond"]), MSGS.index(r["msg"]), r["rep"] - 1] = r["probs"]
    with warnings.catch_warnings():  # 兩次都缺的格取平均會有警告，結果是 NaN（缺漏）
        warnings.simplefilter("ignore")
        X = np.nanmean(R, axis=5)
    return R, X


def move_prob(X: np.ndarray) -> np.ndarray:
    return 1.0 - X[..., 2]


def add_prob(X: np.ndarray) -> np.ndarray:
    return X[..., 3] + X[..., 4]


def reduce_prob(X: np.ndarray) -> np.ndarray:
    return X[..., 0] + X[..., 1]


def verdict_v1(means: list[tuple[float, float, float]] | None) -> dict[str, Any]:
    """10.7 V1：6 則消息各一組（幾乎不動, 偶爾, 常交易）的平均「會不會動」機率。
    成功 = 至少 5 則嚴格排成 幾乎不動 < 偶爾 < 常交易，且兩個相鄰差在 6 則上的平均都至少 1 個百分點；否則未達門檻。
    資料有缺（None 或含 NaN）→ 無法判定。"""
    if means is None or len(means) != len(MSGS) or any(not np.isfinite(x) for t in means for x in t):
        return {"verdict": "無法判定", "reason": "I0 有缺漏的格"}
    a = np.array(means)
    n_ordered = int(((a[:, 0] < a[:, 1]) & (a[:, 1] < a[:, 2])).sum())
    d1, d2 = float((a[:, 1] - a[:, 0]).mean()), float((a[:, 2] - a[:, 1]).mean())
    ok = n_ordered >= 5 and d1 >= V_GAP_MIN - EPS and d2 >= V_GAP_MIN - EPS
    return {"verdict": "成功" if ok else "未達門檻", "n_messages_ordered": n_ordered, "gap_occasional_minus_rare": d1, "gap_frequent_minus_occasional": d2,
            "per_message": {m: [float(x) for x in row] for m, row in zip(MSGS, a)}}


def verdict_v2(gaps: list[float] | None) -> dict[str, Any]:
    """10.7 V2：I0 下，積極減保守的「會不會動」平均機率差（質感與消息合併）至少 1 個百分點。"""
    if gaps is None or any(not np.isfinite(x) for x in gaps):
        return {"verdict": "無法判定", "reason": "I0 有缺漏的格"}
    g = float(np.mean(gaps))
    return {"verdict": "成功" if g >= V_GAP_MIN - EPS else "未達門檻", "mean_gap": g}


def _nm(a: np.ndarray, axis: Any = None) -> np.ndarray:
    with np.errstate(all="ignore"):
        return np.nanmean(a, axis=axis)


def risk_level_dist(Xw: np.ndarray, tw: np.ndarray) -> np.ndarray:
    """Xw[風險, 質感, 條件, 消息, 5] → 每個風險等級的分布（3 種質感依真人比重 tw[風險, 質感] 加權；缺漏的質感把權重分給其餘）。"""
    mask = ~np.isnan(Xw[..., 0])
    w = tw[:, :, None, None] * mask
    den = w.sum(axis=1)
    num = np.nansum(Xw * w[..., None], axis=1)
    with np.errstate(all="ignore"):
        out = num / den[..., None]
    out[den == 0] = np.nan
    return out


def pool_risk(D: np.ndarray, rw: np.ndarray) -> np.ndarray:
    """D[風險, ..., 5] → 依列數 rw[風險] 加權；缺漏的風險等級不算（權重重新正規化）。"""
    shape = (4,) + (1,) * (D.ndim - 2)  # 和 mask（沒有最後一軸）同維度
    mask = ~np.isnan(D[..., 0])
    w = rw.reshape(shape) * mask
    den = w.sum(axis=0)
    with np.errstate(all="ignore"):
        out = np.nansum(D * w[..., None], axis=0) / den[..., None]
    out[den == 0] = np.nan
    return out


def share_of_moves(p5: np.ndarray, which: tuple[int, ...] = (3, 4)) -> np.ndarray:
    """有動時往某一邊的比例 = 該邊機率 ÷ (1 − 不動)。對加權後的分布算（= 總和比）。"""
    with np.errstate(all="ignore"):
        return p5[..., list(which)].sum(axis=-1) / (1.0 - p5[..., 2])


class Real:
    """步驟 0 的開發期目標（docs/experiments/news_tiers_real.json）。只讀。"""

    def __init__(self, j: dict[str, Any]):
        self.j = j
        self.w1 = j["dev"]["d1"]["s1"]["w1"]
        self.d4 = j["dev"]["d4"]
        self.pool_all = np.array([j["dev"]["d6"]["pool_all_dist"][k] for k in nt.LEVEL_KEYS])
        self.weeks = {w["week_end"]: w for w in j["dev"]["d2"]["weeks"]}

    def group(self, kind: str, bin_key: str) -> list[dict[str, Any]]:
        """kind：risk（只分風險）、gain、loss（風險 × 帳面賺／賠）。回傳 4 個風險等級的格。"""
        out = []
        for r in nt.RISK_KEYS:
            e = self.w1["risk"][bin_key][r] if kind == "risk" else self.w1["cell"][bin_key][f"{r}_{kind}"]
            out.append({"rows": e["rows"], "trade_rows": e["trade_rows"], "dist": np.array([e["dist"][k] for k in nt.LEVEL_KEYS])})
        return out

    def pooled(self, kind: str, bin_key: str) -> dict[str, Any]:
        g = self.group(kind, bin_key)
        rows = np.array([x["rows"] for x in g], float)
        dist = (np.array([x["dist"] for x in g]) * rows[:, None]).sum(0) / rows.sum()
        return {"rows": int(rows.sum()), "trade_rows": int(sum(x["trade_rows"] for x in g)), "trade_rate": float(1 - dist[2]), "dist": dist,
                "add_share": float(share_of_moves(dist)), "reduce_prob": float(dist[0] + dist[1])}

    def d4_gap(self, name: str, bin_key: str, metric: str) -> float:
        return float(self.d4[name]["by_bin"][bin_key][metric]["gap"])


def tvd(p: np.ndarray, q: np.ndarray) -> float:
    return float(0.5 * np.abs(np.asarray(p) - np.asarray(q)).sum())


COND_KIND = {"I0": "risk", "I1": "risk", "I2g": "gain", "I3g": "gain", "I2l": "loss", "I3l": "loss"}


def _r(x: Any, nd: int = 6) -> Any:
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else round(float(x), nd)
    if isinstance(x, np.ndarray):
        return [_r(v, nd) for v in x.tolist()]
    if isinstance(x, (list, tuple)):
        return [_r(v, nd) for v in x]
    if isinstance(x, dict):
        return {k: _r(v, nd) for k, v in x.items()}
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def compute_results(rows: list[dict[str, Any]], agents: list[dict[str, Any]], design: dict[str, Any], ctx: dict[str, Any], real_json: dict[str, Any]) -> dict[str, Any]:
    """E1 到 E6、V1／V2 與 E5 的真人對照。純函式：不連網、不讀原始資料。"""
    real = Real(real_json)
    R, X = build_arrays(rows, agents)
    mv = move_prob(X)  # [寫法, 風險, 質感, 條件, 消息]
    ad = add_prob(X)
    tw = np.array([ctx["texture"][nt.RISK_KEYS[i]]["weights"] for i in range(4)])
    n_missing = int(np.isnan(X[..., 0]).sum())
    out: dict[str, Any] = {"cells": {"expected": int(np.prod(X.shape[:-1])), "missing": n_missing}}

    # ---------------- E1 ----------------
    e1_agents = {}
    for a in agents:
        w, ri, ti = WORDINGS.index(a["wording"]), RISKS.index(a["risk"]), TEXTURES.index(a["texture"])
        e1_agents[a["id"]] = {c: {m: {"move": _r(mv[w, ri, ti, ci, mi]), "add_share": _r(share_of_moves(X[w, ri, ti, ci, mi])), "p5": _r(X[w, ri, ti, ci, mi], 4),
                                       "n_reps": int((~np.isnan(R[w, ri, ti, ci, mi, :, 0])).sum())}
                               for mi, m in enumerate(MSGS)} for ci, c in enumerate(CONDS)}
    tex_means = _nm(mv, axis=1)  # [寫法, 質感, 條件, 消息]
    risk_means = _nm(mv, axis=2)  # [寫法, 風險, 條件, 消息]
    out["e1"] = {"agents": e1_agents,
                 "move_by_wording_texture": {w: {c: {m: {t: _r(tex_means[wi, ti, ci, mi]) for ti, t in enumerate(TEXTURES)} for mi, m in enumerate(MSGS)} for ci, c in enumerate(CONDS)} for wi, w in enumerate(WORDINGS)},
                 "move_by_wording_risk": {w: {c: {m: {r: _r(risk_means[wi, ri, ci, mi]) for ri, r in enumerate(RISKS)} for mi, m in enumerate(MSGS)} for ci, c in enumerate(CONDS)} for wi, w in enumerate(WORDINGS)}}

    # ---------------- E2 ----------------
    mvR = 1.0 - R[..., 2]  # [..., 重複]
    both = ~np.isnan(mvR[..., 0]) & ~np.isnan(mvR[..., 1])
    d = np.where(both, mvR[..., 0] - mvR[..., 1], np.nan)
    tvd_rep = 0.5 * np.abs(R[..., 0, :] - R[..., 1, :]).sum(-1)
    between = _nm(np.nanstd(mv.reshape(-1, len(CONDS), len(MSGS)), axis=0))  # 24 位之間的標準差（每個條件 × 消息一個，再平均）
    out["e2"] = {"n_pairs": int(both.sum()),
                 "mean_abs_rep_diff_move": _r(_nm(np.abs(d))),
                 "within_prompt_sd_move": _r(math.sqrt(float(np.nanmean(d ** 2)) / 2)) if both.any() else None,
                 "mean_tvd_between_reps": _r(_nm(tvd_rep)),
                 "between_agent_sd_move": _r(between),
                 "by_cond": {c: {"mean_abs_rep_diff_move": _r(_nm(np.abs(d[:, :, :, ci]))), "mean_tvd_between_reps": _r(_nm(tvd_rep[:, :, :, ci])),
                                 "between_agent_sd_move": _r(_nm(np.nanstd(mv[:, :, :, ci].reshape(-1, len(MSGS)), axis=0)))} for ci, c in enumerate(CONDS)},
                 "ratio_between_to_within_sd": _r(between / math.sqrt(float(np.nanmean(d ** 2)) / 2)) if both.any() and float(np.nanmean(d ** 2)) > 0 else None}

    # ---------------- E3、V1、V2 ----------------
    e3: dict[str, Any] = {}
    v1, v2 = {}, {}
    for wi, w in enumerate(WORDINGS):
        per_cond = {}
        for ci, c in enumerate(CONDS):
            tm = tex_means[wi, :, ci, :]  # [質感, 消息]
            rm = risk_means[wi, :, ci, :]  # [風險, 消息]
            gap_by_msg = _nm(mv[wi, 3, :, ci, :], axis=0) - _nm(mv[wi, 0, :, ci, :], axis=0)
            per_cond[c] = {"texture_means_by_msg": {m: [_r(tm[ti, mi]) for ti in range(3)] for mi, m in enumerate(MSGS)},
                           "texture_gap_occasional_minus_rare": _r(_nm(tm[1] - tm[0])), "texture_gap_frequent_minus_occasional": _r(_nm(tm[2] - tm[1])),
                           "risk_means_by_msg": {m: [_r(rm[ri, mi]) for ri in range(4)] for mi, m in enumerate(MSGS)},
                           "aggressive_minus_conservative_by_msg": {m: _r(gap_by_msg[mi]) for mi, m in enumerate(MSGS)},
                           "aggressive_minus_conservative_mean": _r(_nm(gap_by_msg)),
                           "risk_ordered_conservative_to_aggressive_msgs": int((np.diff(rm, axis=0) > 0).all(axis=0).sum())}
        e3[w] = per_cond
        ci0 = CONDS.index("I0")
        t0 = tex_means[wi, :, ci0, :]
        v1[w] = verdict_v1(None if np.isnan(mv[wi, :, :, ci0, :]).any() else [tuple(t0[:, mi]) for mi in range(len(MSGS))])
        gaps = (_nm(mv[wi, 3, :, ci0, :], axis=0) - _nm(mv[wi, 0, :, ci0, :], axis=0))  # 每則消息：積極 3 位 − 保守 3 位
        v2[w] = verdict_v2(None if np.isnan(mv[wi, [0, 3], :, ci0, :]).any() else [float(gaps.mean())])
        v2[w]["gap_by_msg"] = {m: _r(gaps[mi]) for mi, m in enumerate(MSGS)}
    out["e3"] = e3
    out["verdicts"] = _r({"v1": v1, "v2": v2})

    # ---------------- E4 ----------------
    def pooled_share(Xa: np.ndarray) -> np.ndarray:
        """Xa[..., 5] 的代理人軸展平後：加碼占有動的比例（總和比）。"""
        return share_of_moves(_nm(Xa, axis=0))

    pairs = [("I1", "I0"), ("I2g", "I0"), ("I2l", "I0"), ("I2g", "I2l"), ("I3g", "I3l")]
    e4: dict[str, Any] = {}
    for wk_label, sel in (("explicit", [0]), ("background", [1]), ("both", [0, 1])):
        Xs = X[sel].reshape(-1, len(CONDS), len(MSGS), 5)  # [代理人, 條件, 消息, 5]
        res = {}
        for a_, b_ in pairs:
            ca, cb = CONDS.index(a_), CONDS.index(b_)
            dm = _nm(move_prob(Xs[:, ca]), axis=0) - _nm(move_prob(Xs[:, cb]), axis=0)  # [消息]
            ds = pooled_share(Xs[:, ca]) - pooled_share(Xs[:, cb])
            dr = _nm(reduce_prob(Xs[:, ca]), axis=0) - _nm(reduce_prob(Xs[:, cb]), axis=0)
            res[f"{a_}-{b_}"] = {"move_by_msg": {m: _r(dm[mi]) for mi, m in enumerate(MSGS)}, "move_mean": _r(_nm(dm)),
                                 "add_share_by_msg": {m: _r(ds[mi]) for mi, m in enumerate(MSGS)}, "add_share_mean": _r(_nm(ds)),
                                 "reduce_by_msg": {m: _r(dr[mi]) for mi, m in enumerate(MSGS)}, "reduce_mean": _r(_nm(dr))}
        e4[wk_label] = res
    out["e4"] = e4

    # ---------------- E6 ----------------
    e6: dict[str, Any] = {}
    for wk_label, sel in (("explicit", [0]), ("background", [1]), ("all24", [0, 1])):
        Xs = X[sel].reshape(-1, len(CONDS), len(MSGS), 5)
        mean_dist = _nm(Xs, axis=0)  # [條件, 消息, 5]
        ent_mean = entropy(mean_dist)
        ent_agent = _nm(entropy(Xs), axis=0)
        pair = []
        n = Xs.shape[0]
        for i in range(n):
            for j in range(i + 1, n):
                pair.append(0.5 * np.abs(Xs[i] - Xs[j]).sum(-1))
        pair_tvd = _nm(np.array(pair), axis=0)
        e6[wk_label] = {"mean_distribution": {c: {m: _r(mean_dist[ci, mi], 4) for mi, m in enumerate(MSGS)} for ci, c in enumerate(CONDS)},
                        "entropy_of_mean_distribution": {c: {m: _r(ent_mean[ci, mi]) for mi, m in enumerate(MSGS)} for ci, c in enumerate(CONDS)},
                        "mean_agent_entropy": {c: {m: _r(ent_agent[ci, mi]) for mi, m in enumerate(MSGS)} for ci, c in enumerate(CONDS)},
                        "mean_pairwise_tvd_between_agents": {c: {m: _r(pair_tvd[ci, mi]) for mi, m in enumerate(MSGS)} for ci, c in enumerate(CONDS)},
                        "entropy_of_mean_distribution_all_cells_mean": _r(_nm(ent_mean)), "mean_agent_entropy_all_cells_mean": _r(_nm(ent_agent))}
    out["e6"] = e6

    # ---------------- E5：對真人（描述）----------------
    out["e5"] = e5_block(X, tw, real, design)
    out["real_refs"] = real_refs(real)
    return out


def e5_block(X: np.ndarray, tw: np.ndarray, real: Real, design: dict[str, Any]) -> dict[str, Any]:
    """10.6 的對照。代理人：每個風險等級內 3 種質感依真人質感比重加權；4 個風險等級再依所比較的那組真人格的列數加權。"""
    # D[寫法, 風險, 條件, 消息, 5]
    D = np.stack([risk_level_dist(X[wi], tw) for wi in range(2)])
    wl = list(WORDINGS) + ["both"]

    def agent_pool(rw: np.ndarray, ci: int, mi: int) -> dict[str, np.ndarray]:
        per = {w: pool_risk(D[wi, :, ci, mi, :], rw) for wi, w in enumerate(WORDINGS)}
        per["both"] = _nm(np.stack([per["explicit"], per["background"]]), axis=0)
        return per

    unw = {w: _nm(X[wi].reshape(-1, len(CONDS), len(MSGS), 5), axis=0) for wi, w in enumerate(WORDINGS)}  # 不加權：12 位等權
    unw["both"] = _nm(np.stack([unw["explicit"], unw["background"]]), axis=0)
    res: dict[str, Any] = {"trade_rate": {}, "direction": {}, "gain_minus_loss": {}, "aggressive_minus_conservative": {}, "size_d1_minus_d2": {}, "tvd": {}}

    # ---- 交易率與方向 ----
    for ci, c in enumerate(CONDS):
        kind = COND_KIND[c]
        res["trade_rate"][c], res["direction"][c] = {}, {}
        for mi, m in enumerate(MSGS):
            bk = MSG_BIN_KEY[m]
            rp = real.pooled(kind, bk)
            rw = np.array([x["rows"] for x in real.group(kind, bk)], float)
            ap = agent_pool(rw, ci, mi)
            wk = design["messages"][m]["week_end"]
            rwk = real.weeks.get(wk) if m in FIXED_WEEKS else None
            ent = {"real_bin_pooled_rate": _r(rp["trade_rate"]), "real_week_rate": _r(rwk["trade_rate"]) if rwk else None}
            dent = {"real_bin_pooled_add_share": _r(rp["add_share"])}
            for w in wl:
                rate = float(1 - ap[w][2])
                ent[w] = {"weighted": _r(rate), "unweighted": _r(1 - unw[w][ci, mi, 2]), "ratio_to_real_bin": _r(rate / rp["trade_rate"]),
                          "ratio_to_real_week": _r(rate / rwk["trade_rate"]) if rwk else None}
                dent[w] = {"add_share_weighted": _r(share_of_moves(ap[w])), "add_share_unweighted": _r(share_of_moves(unw[w][ci, mi])),
                           "reduce_share_weighted": _r(share_of_moves(ap[w], (0, 1)))}
            res["trade_rate"][c][m] = ent
            res["direction"][c][m] = dent

    # ---- 帳面賺 − 賠：減碼機率差（I2g − I2l、I3g − I3l）----
    for ca, cb in (("I2g", "I2l"), ("I3g", "I3l")):
        ia, ib = CONDS.index(ca), CONDS.index(cb)
        res["gain_minus_loss"][f"{ca}-{cb}"] = {}
        for mi, m in enumerate(MSGS):
            bk = MSG_BIN_KEY[m]
            rw = np.array([x["rows"] for x in real.group("risk", bk)], float)  # 兩邊用同一組風險權重（只分風險的列數）
            pa, pb = agent_pool(rw, ia, mi), agent_pool(rw, ib, mi)
            ent = {"real_d4_reduce_gap": _r(real.d4_gap("gain_minus_loss", bk, "sell_share")), "real_d4_trade_gap": _r(real.d4_gap("gain_minus_loss", bk, "trade_rate"))}
            for w in wl:
                ent[w] = {"reduce_gap": _r(float(pa[w][0] + pa[w][1] - pb[w][0] - pb[w][1])), "trade_gap": _r(float(pb[w][2] - pa[w][2]))}
            res["gain_minus_loss"][f"{ca}-{cb}"][m] = ent

    # ---- 積極 − 保守：交易率差 ----
    for ci, c in enumerate(CONDS):
        kind = COND_KIND[c]
        name = {"risk": "aggressive_minus_conservative", "gain": "aggressive_minus_conservative_within_gain", "loss": "aggressive_minus_conservative_within_loss"}[kind]
        res["aggressive_minus_conservative"][c] = {}
        for mi, m in enumerate(MSGS):
            bk = MSG_BIN_KEY[m]
            ent = {"real_d4_trade_gap": _r(real.d4_gap(name, bk, "trade_rate")), "real_d4_source": name}
            for wi, w in enumerate(WORDINGS):
                ent[w] = _r(float(D[wi, 0, ci, mi, 2] - D[wi, 3, ci, mi, 2]))  # (1−不動)積極 − (1−不動)保守
            ent["both"] = _r((ent["explicit"] + ent["background"]) / 2) if ent["explicit"] is not None and ent["background"] is not None else None
            res["aggressive_minus_conservative"][c][m] = ent

    # ---- 消息大小：D1 − D2 的交易率差 ----
    d1, d2 = real.weeks[design["messages"]["D1"]["week_end"]]["trade_rate"], real.weeks[design["messages"]["D2"]["week_end"]]["trade_rate"]
    for ci, c in enumerate(CONDS):
        kind = COND_KIND[c]
        rw = np.array([x["rows"] for x in real.group(kind, "strong_drop")], float)
        a1, a2 = agent_pool(rw, ci, MSGS.index("D1")), agent_pool(rw, ci, MSGS.index("D2"))
        ent = {"real_d1": _r(d1), "real_d2": _r(d2), "real_diff": _r(d1 - d2)}
        for w in wl:
            ent[w] = {"d1": _r(float(1 - a1[w][2])), "d2": _r(float(1 - a2[w][2])), "diff": _r(float(a2[w][2] - a1[w][2]))}
        res["size_d1_minus_d2"][c] = ent

    # ---- 5 級分布 TVD（各格）；基準 (a) 全猜不動、(b) 全體母體分布 ----
    for ci, c in enumerate(CONDS):
        kind = COND_KIND[c]
        res["tvd"][c] = {}
        for mi, m in enumerate(MSGS):
            bk = MSG_BIN_KEY[m]
            g = real.group(kind, bk)
            rws = np.array([x["rows"] for x in g], float)
            usable = nt.usable_flags(rws, np.array([x["trade_rows"] for x in g]))
            base_a = np.array([tvd(x["dist"], [0, 0, 1, 0, 0]) for x in g])
            base_b = np.array([tvd(x["dist"], real.pool_all) for x in g])
            ent = {"n_cells": len(g), "n_usable": int(usable.sum()), "baseline_a_all_stay": _wmean(base_a, rws, usable), "baseline_b_pool_all": _wmean(base_b, rws, usable)}
            for wi, w in enumerate(WORDINGS):
                t_ = np.array([tvd(D[wi, ri, ci, mi], g[ri]["dist"]) if not np.isnan(D[wi, ri, ci, mi, 0]) else np.nan for ri in range(4)])
                ent[w] = {"agent": _wmean(t_, rws, usable), "agent_all_cells": _wmean(t_, rws, np.ones(4, bool)), "by_risk": _r(t_, 4)}
            ent["both"] = {"agent": _r(_nm(np.array([ent["explicit"]["agent"] or np.nan, ent["background"]["agent"] or np.nan])))}
            res["tvd"][c][m] = _r(ent, 6)
    res["tvd_summary"] = tvd_summary(res["tvd"])
    res["weights"] = {"texture_by_risk": {nt.RISK_KEYS[i]: _r(tw[i], 6) for i in range(4)},
                      "risk_row_shares": {f"{kind}|{bk}": _r(np.array([x["rows"] for x in real.group(kind, bk)], float) / sum(x["rows"] for x in real.group(kind, bk)), 6)
                                          for kind in ("risk", "gain", "loss") for bk in nt.BIN_KEYS}}
    return res


def _wmean(v: np.ndarray, w: np.ndarray, mask: np.ndarray) -> float | None:
    m = mask & ~np.isnan(v)
    if not m.any() or w[m].sum() == 0:
        return None
    return float((v[m] * w[m]).sum() / w[m].sum())


def tvd_summary(t: dict[str, Any]) -> dict[str, Any]:
    """TVD 對基準的總結：每個條件，6 則消息平均（兩種寫法分開）；基準 (a)、(b) 同樣平均。"""
    out = {}
    for c, per_msg in t.items():
        ent = {}
        for w in WORDINGS:
            vals = [per_msg[m][w]["agent"] for m in MSGS if per_msg[m][w]["agent"] is not None]
            ent[w] = _r(float(np.mean(vals))) if vals else None
        for b in ("baseline_a_all_stay", "baseline_b_pool_all"):
            vals = [per_msg[m][b] for m in MSGS if per_msg[m][b] is not None]
            ent[b] = _r(float(np.mean(vals))) if vals else None
        out[c] = ent
    return out


def real_refs(real: Real) -> dict[str, Any]:
    """E5 用到的真人數字（步驟 0），複製進結果檔，方便登錄表指到這個檔。"""
    allm = real.w1["all"]["strong_drop"]["all"]
    d4 = {f"{n}|{b}|{mt}": real.d4_gap(n, b, mt) for n in ("gain_minus_loss", "aggressive_minus_conservative") for b in nt.BIN_KEYS for mt in ("trade_rate", "sell_share")}
    return {"strong_drop_add_share": _r((allm["dist"]["small_buy"] + allm["dist"]["big_buy"]) / (1 - allm["dist"]["stay"])),
            "strong_drop_trade_rate": _r(allm["trade_rate"]),
            "d1_week_trade_rate": _r(real.weeks["2020-03-01"]["trade_rate"]), "d2_week_trade_rate": _r(real.weeks["2020-06-14"]["trade_rate"]),
            "flat_trade_rate_median": _r(real.j["dev"]["d2"]["by_bin"]["flat"]["trade_rate"]["median"]),
            "d4": _r(d4), "d6_baselines_all_groups": _r(real.j["dev"]["d6"]["summary"]["all_groups_row_weighted"]),
            "d6_baselines_by_bin": {b: _r(real.j["dev"]["d6"]["summary"][f"bin_{b}_row_weighted"]) for b in nt.BIN_KEYS}}


def call_summary(rows: list[dict[str, Any]], tasks: list[Task]) -> dict[str, Any]:
    """呼叫的總帳：次數、無效、缺漏、錯誤、用量與花費（花費用 API 回報的用量乘價格表）。"""
    ok_keys = {r["task"] for r in rows if r["kind"] == "ok"}
    keys = {t.key for t in tasks}
    inval = [r for r in rows if r["kind"] == "invalid"]
    first_bad = {r["task"] for r in inval if r["attempt"] == 1}
    err = [r for r in rows if r["kind"] == "error"]
    usage = {k: int(sum(r["usage"][k] for r in rows if "usage" in r)) for k in ("input", "output", "cache_read", "cache_write")}
    why: dict[str, int] = {}
    for r in inval:
        why[r["why"]] = why.get(r["why"], 0) + 1
    stage_cost = {}
    for r in rows:
        stage_cost[r["stage"]] = stage_cost.get(r["stage"], 0.0) + r.get("cost", 0.0)
    return {"tasks_expected": len(keys), "tasks_ok": len(ok_keys & keys), "tasks_missing": len(keys - ok_keys), "tasks_first_attempt_invalid": len(first_bad),
            "tasks_invalid_then_ok": len(first_bad & ok_keys), "invalid_attempts_by_reason": why, "api_error_attempts": len(err), "api_attempts_with_response": len([r for r in rows if r["kind"] != "error"]),
            "usage_tokens": usage, "cost_usd": round(float(sum(r.get("cost", 0.0) for r in rows)), 4), "cost_usd_by_stage": {k: round(v, 4) for k, v in stage_cost.items()},
            "pilot_tasks_reused_as_rep1": len({r["task"] for r in rows if r["stage"] == "pilot"})}


def sample_reasons(rows: list[dict[str, Any]], msg: str = "D1", per: int = 3) -> list[dict[str, str]]:
    """強跌消息下，I0 的幾句代理人理由（原文），挑不同風險等級與質感。"""
    seen, out = set(), []
    for r in sorted(rows, key=lambda r: r["task"]):
        if r["kind"] == "ok" and r["msg"] == msg and r["cond"] == "I0" and r["rep"] == 1 and r.get("reason"):
            key = (r["agent"].split("_")[0], r["agent"].split("_")[1])
            if key in seen:
                continue
            seen.add(key)
            out.append({"agent": r["agent"], "reason": r["reason"]})
    return out[: per * 4]


# =============================================================================================
# 指令
# =============================================================================================

def est_input_tokens(prompts: dict[Any, Any]) -> float:
    chars = [len("".join(p.system)) + len(p.user) for p in prompts.values()]
    return float(np.mean(chars)) / 3.5


def cmd_plan(a: argparse.Namespace) -> None:
    ctx_path = a.context
    if a.refresh_context or not ctx_path.exists():
        t0 = time.time()
        ctx = build_context(lambda s: print(f"[{time.time() - t0:5.1f}s] {s}", flush=True))
        ctx_path.parent.mkdir(parents=True, exist_ok=True)
        ctx_path.write_text(json.dumps(ctx, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"已寫 {ctx_path}")
    ctx = load_context(ctx_path)
    agents = load_agents()
    design = build_design(ctx)
    prompts = render_all(agents, design)
    tasks = all_tasks(agents)
    assert len(agents) == 24 and len(prompts) == 864 and len(tasks) == 1728
    print("\n6 則市場消息（開發期）：")
    for m in MSGS:
        d = design["messages"][m]
        print(f"  {m}  週 {d['t']}（{d['week_end']}）{d['bin']:12s} 1 週 {100 * d['ret1']:+.2f}%  4 週 {100 * d['ret4']:+.2f}%  整體帳面賺 {d['overall_gain_pct']:+d}%  賠 {d['overall_loss_pct']:+d}%")
    print("\n各風險等級的資產數值（開發期主要母體）：")
    for r in RISKS:
        print(f"  {r:13s} 總市值 {design['assets'][r]['total_eur']:>8,} EUR  投資能力 {design['assets'][r]['cap_label']}")
    print("\n真人質感比重（幾乎不動、偶爾、常交易），只用在 E5：")
    for i, name in enumerate(nt.RISK_KEYS):
        t = ctx["texture"][name]
        print(f"  {name:13s} {[round(x, 4) for x in t['weights']]}  （{t['n_customers']:,} 位客戶）")
    ex = prompts[("balanced_occasional_explicit", "I3g", "D1")]
    print("\n範例提示（平衡 × 偶爾 × 明寫，I3g，D1）：\n----\n" + ex.user + "\n----")
    in_tok = est_input_tokens(prompts)
    for out_tok in (1000, 2500):
        c = (in_tok * 0.10 + out_tok * 0.50) / 1e6 * len(tasks)
        print(f"粗估：每次輸入約 {in_tok:.0f} tokens、輸出假設 {out_tok} tokens → {len(tasks)} 次約 {c:.2f} 美元（實際以試跑為準）")
    print(f"呼叫數：{len(tasks)}（{len(prompts)} 個不同提示 × 2 次）；試跑 {len(pilot_tasks(agents))} 次")
    plan = {"messages": design["messages"], "assets": design["assets"], "n_prompts": len(prompts), "n_calls": len(tasks),
            "prompt_hashes_sha256": hashlib.sha256("".join(sorted(p.prompt_hash for p in prompts.values())).encode()).hexdigest()}
    (ctx_path.parent / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")


def _setup(a: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any], dict[Any, Any], Store]:
    ctx = load_context(a.context)
    agents = load_agents()
    design = build_design(ctx)
    prompts = render_all(agents, design)
    store = Store(a.workdir / STORE_NAME)
    return agents, design, prompts, store


def pilot_report(store: Store, tasks: list[Task]) -> dict[str, Any]:
    keys = {t.key for t in tasks}
    rows = [r for r in store.rows if r["task"] in keys and r["kind"] != "error"]
    cost = float(sum(r["cost"] for r in rows))
    n = max(len(tasks), 1)
    per_call = cost / n
    usage = {k: sum(r["usage"][k] for r in rows) for k in ("input", "output", "cache_read", "cache_write")}
    return {"pilot_tasks": len(tasks), "attempts": len(rows), "cost_usd": cost, "cost_per_call": per_call, "usage": usage,
            "mean_input_tokens": usage["input"] / max(len(rows), 1), "mean_output_tokens": usage["output"] / max(len(rows), 1),
            "invalid": sum(1 for r in rows if r["kind"] == "invalid"), "extrapolated_full_usd": per_call * 1728 * EXTRAPOLATION_MARGIN,
            "max_call_cost": max((r["cost"] for r in rows), default=0.0)}


def cmd_pilot(a: argparse.Namespace) -> None:
    agents, design, prompts, store = _setup(a)
    tasks = pilot_tasks(agents)
    todo = [t for t in tasks if store.state(t.key)[0] == "todo"]
    print(f"試跑 {len(tasks)} 次，待跑 {len(todo)}；已花 {store.spent():.4f} 美元")
    if not a.execute:
        print("沒有 --execute：不呼叫 API。")
        return
    call_fn = mock_call if a.mock else live_call
    Runner(store, prompts, call_fn, cap=min(a.spend_cap or HARD_CAP, HARD_CAP), workers=a.workers, stage="pilot").run(tasks)
    rep = pilot_report(store, tasks)
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    print(f"推算全跑（試跑每次 × 1,728 × {EXTRAPOLATION_MARGIN}）：{rep['extrapolated_full_usd']:.3f} 美元；上限 {HARD_CAP}")


def cmd_run(a: argparse.Namespace) -> None:
    cap = a.spend_cap if a.spend_cap is not None else HARD_CAP
    if cap > HARD_CAP:
        raise SystemExit(f"--spend-cap {cap} 高過登錄的上限 {HARD_CAP}（只能調低）")
    agents, design, prompts, store = _setup(a)
    tasks = all_tasks(agents)
    if a.limit:
        tasks = tasks[: a.limit]
    todo = [t for t in tasks if store.state(t.key)[0] == "todo"]
    rep = pilot_report(store, pilot_tasks(agents))
    print(f"全部 {len(tasks)}，待跑 {len(todo)}；已花 {store.spent():.4f} 美元；上限 {cap}")
    if rep["attempts"] == 0 and not a.mock:
        raise SystemExit("還沒有試跑的用量；先執行 pilot --execute")
    print(f"試跑每次 {rep['cost_per_call']:.5f} 美元 → 全跑推算 {rep['extrapolated_full_usd']:.3f}（含 × {EXTRAPOLATION_MARGIN}）")
    if rep["extrapolated_full_usd"] > HARD_CAP and not a.mock:
        raise SystemExit(f"推算 {rep['extrapolated_full_usd']:.2f} 美元超過上限 {HARD_CAP}：停下來，不跑（10.5）")
    if not a.execute:
        print("沒有 --execute：不呼叫 API。")
        return
    call_fn = mock_call if a.mock else live_call
    worst = max(INITIAL_WORST_COST if not rep["attempts"] else 0.0, rep["max_call_cost"] * 1.5)
    r = Runner(store, prompts, call_fn, cap=cap, workers=a.workers, stage="run", worst_cost=worst or INITIAL_WORST_COST)
    r.run(tasks)
    s = call_summary(store.rows, tasks)
    print(json.dumps(s, ensure_ascii=False, indent=1))
    if r.stop:
        print(f"沒有跑完：{r.stop_reason}；重跑同一個指令會續跑。")


def cmd_analyze(a: argparse.Namespace) -> None:
    ctx = load_context(a.context)
    agents = load_agents()
    design = build_design(ctx)
    store = Store(a.workdir / STORE_NAME)
    tasks = all_tasks(agents)
    real_json = json.loads(REAL_JSON.read_text(encoding="utf-8"))
    res = compute_results(store.rows, agents, design, ctx, real_json)
    pilot_rep = pilot_report(store, pilot_tasks(agents))
    out = {"meta": {"spec": "docs/news-tiers.md 第 10 節（步驟 1）", "model": MODEL, "effort": EFFORT, "calls_direct_not_batch": True, "max_tokens": MAX_TOKENS,
                    "note": "只有彙總，沒有客戶 ID。E5 的真人數字是步驟 0 的開發期結果，只描述。"},
           "calls": call_summary(store.rows, tasks), "pilot": {k: _r(v) for k, v in pilot_rep.items() if k != "usage"},
           "design": {"messages": design["messages"], "assets": design["assets"], "texture_weights": ctx["texture"], "texture_gate": ctx["texture_gate"],
                      "texture_rule": ctx["rules"]["texture"], "agents": [{k: v for k, v in ag.items() if k not in ("risk_label",)} for ag in agents]},
           **res, "sample_reasons_d1_i0": sample_reasons(store.rows)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已寫 {a.out}（{a.out.stat().st_size / 1e3:.0f} KB）")
    print(json.dumps({"calls": out["calls"], "verdicts": out["verdicts"]}, ensure_ascii=False, indent=1))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "pilot", "run", "analyze"):
        p = sub.add_parser(name)
        p.add_argument("--workdir", type=Path, default=None)
        p.add_argument("--context", type=Path, default=WORKDIR / CONTEXT_NAME)
        if name == "plan":
            p.add_argument("--refresh-context", action="store_true", help="重算開發期彙總（要讀 data/curated/，約 1 分鐘）")
        if name in ("pilot", "run"):
            p.add_argument("--execute", action="store_true", help="真的呼叫 API（沒有這個旗標只列計畫）")
            p.add_argument("--mock", action="store_true", help="替身，不花錢；寫到 outputs/news_tiers_mock/")
            p.add_argument("--spend-cap", type=float, default=None)
            p.add_argument("--workers", type=int, default=CONC_THREADS)
        if name == "run":
            p.add_argument("--limit", type=int, default=0, help="只取前 N 個任務（除錯用）")
        if name == "analyze":
            p.add_argument("--out", type=Path, default=OUT_JSON)
    a = ap.parse_args()
    if a.workdir is None:
        a.workdir = MOCK_WORKDIR if getattr(a, "mock", False) else WORKDIR
    {"plan": cmd_plan, "pilot": cmd_pilot, "run": cmd_run, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()

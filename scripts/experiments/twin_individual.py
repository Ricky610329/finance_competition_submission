"""個人層級預測實驗（Twin-2K-500）：給 Haiku 一個真人的資料，預測他在第 4 波的答案。

資料：data/raw/twin2k500/（HuggingFace LLM-Digital-Twin/Twin-2K-500，2,058 位美國成年人）。
- 條件 A「人口欄位」：只給 persona_summary 開頭的人口欄位。
- 條件 B「摘要」：給 persona_summary（人口欄位、量表分數、少量自述）。
- 條件 C「完整問答」（--full）：給 wave_split 的 wave1_3_persona_text。
  不用 full_persona 的 persona_text：那份對重複題用的是第 4 波答案，等於把考題答案放進 prompt。

評分（和資料集作者相同的做法，LLM_simulation_results 的 mad_accuracy_summary.xlsx）：
- 每個題項的準確度 = 1 - |預測 - 真實| / 量尺範圍（選項用編號，滑桿 0-100，數字題見下）。
- 每人每個「任務」（共 17 個，例如 Allais、framing）取題項平均，再對任務等權平均。
- 重答一致率 = 同一個人第 1-3 波的答案當預測、第 4 波的答案當真實，同一套算法。
- 正規化準確度 = 平均準確度 / 平均重答一致率。
- 基準：全體（未入選的人）的中位數、多數答案、隨機抽答案；作者 GPT-4.1-mini 的預測用同一套算法重算。
數字題（TE）：「between 0 and 20」這種有界的用該範圍；開放式的（非洲國家數、紅杉高度）
範圍取 0 到 2,058 人兩波答案的第 95 百分位，超過的先截尾。作者怎麼處理這類題我們沒能重現，
所以這類題的絕對數字和他們不能直接比，但我們也用同一套算法重算他們的預測。

預設只跑 A、B；沒有 --dry-run 才會呼叫 API（Haiku）。結果寫 docs/experiments/twin_individual.json。

  uv run python scripts/experiments/twin_individual.py --dry-run          # 只建 prompt、估花費，不打 API
  uv run python scripts/experiments/twin_individual.py --n 300            # 施測 A、B
  uv run python scripts/experiments/twin_individual.py --n 300 --full     # 再加 C（貴很多）
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "twin2k500"
OUTPUTS = ROOT / "outputs" / "twin"
SIM_DIR = RAW / "LLM_simulation_results"
MAPPING = SIM_DIR / "wave4_formatted_to_catalog_mapping.json"

PROMPT_ID = "twin/predict"
MODEL = "claude-haiku-5-5"
# Haiku 價格（美元 / 百萬 tokens，見 CLAUDE.md）；快取讀取約一成、5 分鐘快取寫入 1.25 倍
PRICE_IN, PRICE_OUT = 0.10, 0.50
CACHE_READ_RATIO, CACHE_WRITE_RATIO = 0.10, 1.25
MIN_CACHE_TOKENS = 512
CHARS_PER_TOKEN = 2.8  # 沒有離線的 Claude tokenizer。2026-11-08 實測 600 次呼叫約 15k tokens / 次，換算約 2.8 字元 / token（原先用 3.7 低估 3 成）

CONDITIONS = {
    "A": ("人口欄位", "demographic information only"),
    "B": (
        "摘要",
        "a profile summary (demographics, personality and cognitive scores, economic-preference measures, "
        "and a few of the participant's own written answers)",
    ),
    "C": (
        "完整問答",
        "the participant's complete answers to the earlier waves of the study (demographics, personality and "
        "cognitive scales, economic-preference tasks, and more)",
    ),
}
# 資料集作者同一個條件的 GPT-4.1-mini 模擬（資料夾名稱）
AUTHOR_SPECS = {
    "A": ("gpt41mini_demographics", "Demographics Only - GPT4.1-mini"),
    "B": ("gpt41mini_summary", "Persona Summary - GPT4.1-mini"),
    "C": ("gpt41mini_text", "Text Persona - GPT4.1-mini"),
}
# 作者公布的 Text Persona - GPT4.1-mini（2,058 人，對照第 1-3 波答案，mad_accuracy_summary.xlsx 的 task level）
PUBLISHED_TEXT_GPT41MINI = {"accuracy": 0.717, "retest": 0.817, "random_baseline": 0.592, "n": 2058, "reference": "wave1_3"}

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "answers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "string"}, "value": {"type": "number"}},
                "required": ["id", "value"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["answers"],
    "additionalProperties": False,
}

# QuestionID → 作者的 17 個任務
TASKS: dict[str, tuple[str, ...]] = {
    "Allais": ("QID192", "QID193"),
    "WTA/WTP Thaler": ("QID189", "QID190", "QID191"),
    "absolute vs relative savings": ("QID183", "QID184"),
    "anchoring": ("QID163", "QID164", "QID165", "QID166", "QID167", "QID168", "QID169", "QID170"),
    "base rate": ("QID154", "QID156"),
    "conjunction (Linda)": ("QID159", "QID160"),
    "denominator neglect": ("QID196",),
    "false consensus": ("QID287", "QID290"),
    "framing": ("QID157", "QID158"),
    "less is more / proportion dominance": tuple(f"QID{i}" for i in range(171, 180)),
    "myside": ("QID194", "QID195"),
    "non-separability": ("QID288", "QID289"),
    "omission": ("QID291",),
    "outcome bias": ("QID161", "QID162"),
    "probability matching": ("QID198", "QID203"),
    "sunk cost": ("QID181", "QID182"),
}
TASK_OF_QID = {qid: task for task, qids in TASKS.items() for qid in qids}
PRICING = "pricing"


def task_of(qid: str) -> str:
    if qid.startswith("QID9_"):
        return PRICING
    return TASK_OF_QID[qid]  # 沒有對到就讓它出錯：新題目要先決定屬於哪個任務


# ----------------------------------------------------------------------------------------------
# 資料：題目與答案
# ----------------------------------------------------------------------------------------------


@dataclass
class Entry:
    """一個題項（矩陣的一列、一支滑桿、一個選擇題或數字題）。id 就是資料集 CSV 的欄位名稱。"""

    id: str
    label: str
    truth: float | None  # 第 4 波答案
    prior: float | None  # 第 1-3 波答案（同一題）


@dataclass
class Group:
    """共用同一段題幹的題項。kind：choice（選項編號）、slider、number（自由輸入的數字）。"""

    qid: str
    block: str
    stem: str
    kind: str
    options: list[str]
    lo: float
    hi: float | None  # number 且沒有明確上限時是 None（用全體答案的第 95 百分位）
    entries: list[Entry] = field(default_factory=list)

    @property
    def task(self) -> str:
        return task_of(self.qid)


@dataclass
class Person:
    pid: int
    groups: list[Group]

    @property
    def entries(self) -> Iterable[tuple[Group, Entry]]:
        for g in self.groups:
            for e in g.entries:
                yield g, e


def _number(value: Any) -> float | None:
    """取出文字裡的第一個數字（"$1,500"、"about 50"）；沒有數字回 None。"""
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return None if isinstance(value, float) and math.isnan(value) else float(value)
    match = re.search(r"-?\d+(?:\.\d+)?", str(value).replace(",", ""))
    return float(match.group()) if match else None


def _position(value: Any, n_options: int) -> float | None:
    number = _number(value)
    if number is None or number != int(number) or not 1 <= number <= n_options:
        return None
    return float(int(number))


def _answers(question: dict[str, Any] | None) -> dict[str, Any]:
    return (question or {}).get("Answers") or {}


def _at(values: Any, i: int) -> Any:
    return values[i] if isinstance(values, list) and i < len(values) else None


def _make_group(block: str, q: dict[str, Any], other: dict[str, Any] | None) -> Group | None:
    """q 是第 4 波的題目與答案，other 是同一題在第 1-3 波的答案；沒有答案欄位的（說明文字）回 None。"""
    qtype, qid, stem = q["QuestionType"], q["QuestionID"], q["QuestionText"].strip()
    if qtype == "DB" or "Answers" not in q:
        return None
    ans, prior = _answers(q), _answers(other)
    if qtype == "MC":
        options = list(q["Options"])
        n = len(options)
        entry = Entry(qid, "", _position(ans.get("SelectedByPosition"), n), _position(prior.get("SelectedByPosition"), n))
        return Group(qid, block, stem, "choice", options, 1, n, [entry])
    if qtype == "Matrix":
        options, rows = list(q["Columns"]), q["Rows"]
        ids = q.get("RowsID") or [str(i + 1) for i in range(len(rows))]
        n = len(options)
        entries = [
            Entry(
                f"{qid}_{rid}", rows[i].strip(),
                _position(_at(ans.get("SelectedByPosition"), i), n), _position(_at(prior.get("SelectedByPosition"), i), n),
            )
            for i, rid in enumerate(ids)
        ]
        return Group(qid, block, stem, "choice", options, 1, n, entries)
    if qtype == "Slider":
        statements = q["Statements"]
        ids = q.get("StatementsID") or [""] * len(statements)  # 單支滑桿沒有 StatementsID
        lo, hi = float(q["Range"]["Min"]), float(q["Range"]["Max"])
        entries = [
            Entry(
                qid if len(ids) == 1 else f"{qid}_{sid}", "" if len(ids) == 1 else statements[i].strip(),
                _clip_or_none(_number(_at(ans.get("Values"), i)), lo, hi), _clip_or_none(_number(_at(prior.get("Values"), i)), lo, hi),
            )
            for i, sid in enumerate(ids)
        ]
        return Group(qid, block, stem, "slider", [], lo, hi, entries)
    if qtype == "TE":
        bound = re.search(r"between (\d+) and (\d+)", stem)
        lo, hi = (float(bound.group(1)), float(bound.group(2))) if bound else (0.0, None)
        entry = Entry(f"{qid}_TEXT", "", _number(ans.get("Text")), _number(prior.get("Text")))
        return Group(qid, block, stem, "number", [], lo, hi, [entry])
    raise ValueError(f"未知的題型 {qtype}（{qid}）")


def _clip_or_none(value: float | None, lo: float, hi: float) -> float | None:
    return None if value is None else min(max(value, lo), hi)


def parse_person(pid: int, wave4: str | list, wave1_3: str | list) -> Person:
    """wave_split 的 wave4_Q_wave4_A 與 wave4_Q_wave1_3_A（JSON）→ Person。"""
    blocks4 = json.loads(wave4) if isinstance(wave4, str) else wave4
    blocks13 = json.loads(wave1_3) if isinstance(wave1_3, str) else wave1_3
    others = {q["QuestionID"]: q for b in blocks13 for q in b["Questions"]}
    groups = []
    for b in blocks4:
        for q in b["Questions"]:
            g = _make_group(b["BlockName"].strip(), q, others.get(q["QuestionID"]))
            if g is not None:
                groups.append(g)
    return Person(pid, groups)


def _read_parquet(subdir: str, columns: list[str]) -> pd.DataFrame:
    files = sorted((RAW / subdir / "chunks").glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"找不到 {RAW / subdir}；請先下載 Twin-2K-500（見 docs/real-data-pipeline.md）")
    return pd.concat([pd.read_parquet(f, columns=columns) for f in files], ignore_index=True)


def load_people() -> dict[int, Person]:
    """全部 2,058 位的題目與兩波答案，依 pid 排序。"""
    df = _read_parquet("wave_split", ["pid", "wave4_Q_wave4_A", "wave4_Q_wave1_3_A"]).sort_values("pid")
    return {int(r.pid): parse_person(int(r.pid), r.wave4_Q_wave4_A, r.wave4_Q_wave1_3_A) for r in df.itertuples()}


def load_summaries() -> dict[int, str]:
    df = _read_parquet("full_persona", ["pid", "persona_summary"])
    return {int(r.pid): r.persona_summary for r in df.itertuples()}


def load_full_texts(pids: Iterable[int]) -> dict[int, str]:
    """第 1-3 波的完整問答，已排除第 4 波重複的題目（wave_split 的 wave1_3_persona_text）。"""
    wanted = set(pids)
    df = _read_parquet("wave_split", ["pid", "wave1_3_persona_text"])
    return {int(r.pid): r.wave1_3_persona_text for r in df.itertuples() if int(r.pid) in wanted}


_DEMOGRAPHICS = re.compile(r"demographics are the following\.\.\.\n(.*?)\n\n", re.S)


def demographics_of(summary: str) -> str:
    """persona_summary 開頭的人口欄位段落（"Gender: Male"...），原樣取出。"""
    match = _DEMOGRAPHICS.search(summary)
    if not match:
        raise ValueError("persona_summary 找不到人口欄位段落")
    return match.group(1).strip()


# ----------------------------------------------------------------------------------------------
# 評分
# ----------------------------------------------------------------------------------------------


def open_caps(people: Iterable[Person], q: float = 95.0) -> dict[str, float]:
    """開放式數字題的上限：所有人兩波答案的第 q 百分位（下限固定 0）。"""
    values: dict[str, list[float]] = {}
    for p in people:
        for g, e in p.entries:
            if g.kind == "number" and g.hi is None:
                values.setdefault(e.id, []).extend(v for v in (e.truth, e.prior) if v is not None)
    caps = {}
    for key, vals in values.items():
        cap = float(np.percentile(vals, q)) if vals else 1.0
        caps[key] = cap if cap > 0 else (max(vals) if vals and max(vals) > 0 else 1.0)
    return caps


def scale_of(g: Group, e: Entry, caps: dict[str, float]) -> tuple[float, float]:
    hi = g.hi if g.hi is not None else caps[e.id]
    return g.lo, hi


def item_accuracy(pred: float, truth: float, lo: float, hi: float) -> float:
    """1 - |預測 - 真實| / 範圍；兩者先截到 [lo, hi]。"""
    pred, truth = min(max(pred, lo), hi), min(max(truth, lo), hi)
    return 1.0 - abs(pred - truth) / (hi - lo)


Predictions = dict[str, float]  # 題項 id → 預測值


@dataclass
class PersonScore:
    by_task: dict[str, float]  # 任務 → 題項準確度平均
    task_score: float  # 任務等權平均（作者的主要數字）
    item_score: float  # 題項等權平均（作者的 column level）
    exact: float  # 選擇題完全答對的比例（nan = 沒有選擇題）
    n_items: int


def score_person(
    person: Person, preds: Predictions, caps: dict[str, float], truth: str = "truth", prior_only: bool = True
) -> PersonScore:
    """truth：'truth'（第 4 波）或 'prior'（第 1-3 波）當真實答案。

    prior_only：只計「兩波都有答案」的題項，讓各條件、重答一致率、基準都在同一組題項上比。
    """
    other = "prior" if truth == "truth" else "truth"
    task_vals: dict[str, list[float]] = {}
    exact = []
    all_vals = []
    for g, e in person.entries:
        t = getattr(e, truth)
        if t is None or (prior_only and getattr(e, other) is None) or e.id not in preds:
            continue
        lo, hi = scale_of(g, e, caps)
        acc = item_accuracy(preds[e.id], t, lo, hi)
        task_vals.setdefault(g.task, []).append(acc)
        all_vals.append(acc)
        if g.kind == "choice":
            exact.append(float(round(preds[e.id]) == t))
    by_task = {k: float(np.mean(v)) for k, v in task_vals.items()}
    return PersonScore(
        by_task=by_task,
        task_score=float(np.mean(list(by_task.values()))) if by_task else math.nan,
        item_score=float(np.mean(all_vals)) if all_vals else math.nan,
        exact=float(np.mean(exact)) if exact else math.nan,
        n_items=len(all_vals),
    )


def retest_predictions(person: Person, truth: str = "truth") -> Predictions:
    """重答一致率：用另一波的答案當預測。"""
    other = "prior" if truth == "truth" else "truth"
    return {e.id: getattr(e, other) for _, e in person.entries if getattr(e, other) is not None}


# 基準：用「沒有被評分的人」的第 4 波答案


def population_values(people: dict[int, Person], pool: Iterable[int]) -> dict[str, np.ndarray]:
    values: dict[str, list[float]] = {}
    for pid in pool:
        for _, e in people[pid].entries:
            if e.truth is not None:
                values.setdefault(e.id, []).append(e.truth)
    return {k: np.array(v) for k, v in values.items()}


def mode_of(values: np.ndarray) -> float:
    """眾數；同票取小。"""
    uniq, counts = np.unique(values, return_counts=True)
    return float(uniq[np.argmax(counts)])


def baseline_predictions(
    person: Person, pop: dict[str, np.ndarray], rng: np.random.Generator | None = None
) -> dict[str, Predictions]:
    """median（絕對誤差最小）、majority（選擇題取眾數，其餘取中位數）、random（從全體答案隨機抽一個）。"""
    out: dict[str, Predictions] = {"baseline_median": {}, "baseline_majority": {}, "baseline_random": {}}
    for g, e in person.entries:
        values = pop.get(e.id)
        if values is None or len(values) == 0:
            continue
        median = float(np.median(values))
        out["baseline_median"][e.id] = median
        out["baseline_majority"][e.id] = mode_of(values) if g.kind == "choice" else median
        if rng is not None:
            out["baseline_random"][e.id] = float(values[rng.integers(len(values))])
    return out


# bootstrap：以人為單位重抽，同一組重抽索引用在所有統計（配對）


@dataclass
class Boot:
    idx: np.ndarray  # (reps, n)

    @classmethod
    def make(cls, n: int, reps: int, seed: int) -> Boot:
        return cls(np.random.default_rng(seed).integers(0, n, (reps, n)))

    def mean(self, x: np.ndarray) -> np.ndarray:
        return x[self.idx].mean(axis=1)

    def ratio(self, x: np.ndarray, ref: np.ndarray) -> np.ndarray:
        return self.mean(x) / self.mean(ref)


def interval(draws: np.ndarray, point: float) -> dict[str, float]:
    return {"value": round(point, 4), "lo": round(float(np.percentile(draws, 2.5)), 4), "hi": round(float(np.percentile(draws, 97.5)), 4)}


def parse_answers(text: str, person: Person) -> Predictions:
    """模型輸出（JSON 字串）→ {題項 id: 預測值}；不認得的 id、超出選項範圍的選擇題、非數字都丟掉。"""
    try:
        rows = json.loads(text)["answers"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return {}
    given: dict[str, float] = {}
    for row in rows if isinstance(rows, list) else []:
        if isinstance(row, dict) and isinstance(row.get("id"), str):
            value = _number(row.get("value"))
            if value is not None:
                given.setdefault(row["id"], value)  # 重複的 id 取第一個
    out: Predictions = {}
    for g, e in person.entries:
        v = given.get(e.id)
        if v is None:
            continue
        if g.kind == "choice":
            v = _position(v, len(g.options))
        elif g.kind == "slider" or g.hi is not None:
            v = min(max(v, g.lo), g.hi)
        if v is not None:
            out[e.id] = v
    return out


# ----------------------------------------------------------------------------------------------
# 作者的 GPT-4.1-mini 模擬
# ----------------------------------------------------------------------------------------------


def load_author_predictions(spec_folder: str, pids: Iterable[int]) -> dict[int, Predictions]:
    """llm_simulations_all_specifications/<spec>/csv_comparison/csv_formatted/responses_llm_imputed_formatted.csv。"""
    path = (
        SIM_DIR / "llm_simulations_all_specifications" / spec_folder / "csv_comparison" / "csv_formatted"
        / "responses_llm_imputed_formatted.csv"
    )
    mapping = {m["formatted_column"]: m["catalog_csv_column"] for m in json.loads(MAPPING.read_text(encoding="utf-8"))}
    df = pd.read_csv(path, dtype=str).iloc[1:]  # 第 0 列是題目文字
    df = df.set_index("TWIN_ID")
    out: dict[int, Predictions] = {}
    for pid in pids:
        key = str(pid)
        if key not in df.index:
            continue
        row = df.loc[key]
        out[pid] = {
            item: v for col, item in mapping.items() if col in row.index and (v := _number(row[col])) is not None
        }
    return out


# ----------------------------------------------------------------------------------------------
# Prompt 與花費估計
# ----------------------------------------------------------------------------------------------


def profile_for(cond: str, pid: int, summaries: dict[int, str], texts: dict[int, str]) -> str:
    if cond == "A":
        return demographics_of(summaries[pid])
    if cond == "B":
        return summaries[pid].strip()
    if cond == "C":
        return texts[pid].strip()
    raise ValueError(f"未知的條件 {cond}")


def build_prompt(person: Person, cond: str, profile: str, prompt_id: str = PROMPT_ID, groups: list[Group] | None = None):
    from llm import load_prompt

    return load_prompt(prompt_id).render(
        source=CONDITIONS[cond][1], profile=profile, groups=person.groups if groups is None else groups
    )


def approx_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def estimate_cost(system_tokens: int, user_tokens: list[int], output_tokens: int) -> dict[str, float]:
    """一個條件的花費（美元）。system 夠長才快取：第一次寫入，其餘讀取；user 與輸出全價。"""
    n = len(user_tokens)
    if n == 0:
        return {"input": 0.0, "output": 0.0, "total": 0.0}
    if system_tokens >= MIN_CACHE_TOKENS:
        system_cost = system_tokens * (PRICE_IN * CACHE_WRITE_RATIO + (n - 1) * PRICE_IN * CACHE_READ_RATIO) / 1e6
    else:
        system_cost = n * system_tokens * PRICE_IN / 1e6
    input_cost = system_cost + sum(user_tokens) * PRICE_IN / 1e6
    output_cost = n * output_tokens * PRICE_OUT / 1e6
    return {"input": input_cost, "output": output_cost, "total": input_cost + output_cost}


def usage_cost(usage: dict[str, int]) -> float:
    return (
        usage["input"] * PRICE_IN
        + usage["cache_read"] * PRICE_IN * CACHE_READ_RATIO
        + usage["cache_write"] * PRICE_IN * CACHE_WRITE_RATIO
        + usage["output"] * PRICE_OUT
    ) / 1e6


# ----------------------------------------------------------------------------------------------
# 施測（可續跑：每筆記錄帶 prompt hash，同樣的提示不重打）
# ----------------------------------------------------------------------------------------------


def response_path(model: str, effort: str, cond: str) -> Path:
    safe = model.replace(":", "-").replace("/", "-")  # Ollama 的模型名含冒號（qwen2.5:3b），Windows 路徑不允許
    return OUTPUTS / f"{safe}_e-{effort}" / f"{cond}.jsonl"


def load_records(path: Path) -> dict[int, dict[str, Any]]:
    if not path.exists():
        return {}
    records = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            records[r["pid"]] = r  # 同一人多筆時取最後一筆
    return records


def call_model(items: dict[int, tuple[Any, str]], args: argparse.Namespace) -> tuple[dict[int, Any], dict[int, str]]:
    from llm import PartialFailure, complete_many, get_settings

    settings = replace(get_settings(), anthropic_effort=args.effort)
    keyed = {f"p{pid}": v for pid, v in items.items()}
    try:
        results, failures = complete_many(
            keyed, provider=None, model=args.model, settings=settings, output_schema=getattr(args, "schema", OUTPUT_SCHEMA),
            max_tokens=args.max_tokens,
        ), {}
    except PartialFailure as exc:
        results, failures = exc.results, exc.failures
    return (
        {int(k[1:]): v for k, v in results.items()},
        {int(k[1:]): v for k, v in failures.items()},
    )


def run_condition(cond: str, prompts: dict[int, Any], args: argparse.Namespace) -> dict[int, dict[str, Any]]:
    """回傳每位 pid 的記錄（只含 prompt 沒變的）；缺的呼叫 API，每批寫檔，中斷後可續跑。"""
    path = response_path(args.model, args.effort, cond)
    records = {p: r for p, r in load_records(path).items() if p in prompts and r["h"] == prompts[p].prompt_hash}
    missing = [p for p in prompts if p not in records]
    print(f"條件 {cond}：已有 {len(records)} 位，待施測 {len(missing)} 位", flush=True)
    if missing and args.offline:
        print("  --offline：不呼叫 API，只用已有的結果")
        return records
    path.parent.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(missing), args.chunk):
        batch = missing[start : start + args.chunk]
        results, failures = call_model({p: (prompts[p].system, prompts[p].user) for p in batch}, args)
        with path.open("a", encoding="utf-8", newline="\n") as f:
            for pid, r in results.items():
                rec = {
                    "pid": pid, "h": prompts[pid].prompt_hash, "text": r.text, "stop_reason": r.stop_reason,
                    "usage": {
                        "input": r.input_tokens, "output": r.output_tokens,
                        "cache_read": r.cache_read_tokens, "cache_write": r.cache_write_tokens,
                    },
                }
                records[pid] = rec
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"  {min(start + args.chunk, len(missing))}/{len(missing)}，失敗 {len(failures)}", flush=True)
        for pid, why in failures.items():
            print(f"  失敗 pid={pid}：{why}")
    return records


# ----------------------------------------------------------------------------------------------
# 彙整
# ----------------------------------------------------------------------------------------------


def score_series(
    people: dict[int, Person], pids: list[int], preds: dict[int, Predictions], caps: dict[str, float], truth: str
) -> dict[int, PersonScore]:
    return {p: score_person(people[p], preds.get(p, {}), caps, truth) for p in pids}


def summarize(
    people: dict[int, Person], pids: list[int], series_preds: dict[str, dict[int, Predictions]],
    caps: dict[str, float], truth: str, reps: int, seed: int, pairs: list[tuple[str, str]],
) -> dict[str, Any]:
    """series_preds：名稱 → pid → 預測。名稱 'retest' 必須存在（作為正規化的分母）。"""
    scores = {name: score_series(people, pids, preds, caps, truth) for name, preds in series_preds.items()}
    # 所有序列都有分數的人才進來（配對比較）
    common = [p for p in pids if all(not math.isnan(s[p].task_score) for s in scores.values())]
    if not common:
        raise RuntimeError("沒有任何一位同時在所有序列都有分數")
    boot = Boot.make(len(common), reps, seed)
    arr = {name: np.array([s[p].task_score for p in common]) for name, s in scores.items()}
    ref = arr["retest"]
    tasks = sorted({t for s in scores.values() for p in common for t in s[p].by_task})

    def stat(name: str) -> dict[str, Any]:
        s, x = scores[name], arr[name]
        by_task = {}
        for t in tasks:
            vals = [(s[p].by_task.get(t), scores["retest"][p].by_task.get(t)) for p in common]
            vals = [(a, b) for a, b in vals if a is not None and b is not None]
            if vals:
                a, b = np.mean([v[0] for v in vals]), np.mean([v[1] for v in vals])
                by_task[t] = {"accuracy": round(float(a), 4), "retest": round(float(b), 4), "normalized": round(float(a / b), 4), "n": len(vals)}
        item_scores = np.array([s[p].item_score for p in common])
        exact = np.array([s[p].exact for p in common])
        return {
            "accuracy": interval(boot.mean(x), float(x.mean())),
            "normalized": interval(boot.ratio(x, ref), float(x.mean() / ref.mean())),
            "item_level_accuracy": round(float(np.nanmean(item_scores)), 4),
            "exact_match_choice": round(float(np.nanmean(exact)), 4),
            "mean_items_scored": round(float(np.mean([s[p].n_items for p in common])), 1),
            "by_task": by_task,
        }

    out: dict[str, Any] = {"n_persons": len(common), "dropped_pids": [p for p in pids if p not in common], "series": {n: stat(n) for n in scores}}
    paired = {}
    for hi_name, lo_name in pairs:
        if hi_name in arr and lo_name in arr:
            paired[f"{hi_name} - {lo_name}"] = {
                "accuracy": interval(boot.mean(arr[hi_name]) - boot.mean(arr[lo_name]), float(arr[hi_name].mean() - arr[lo_name].mean())),
                "normalized": interval(
                    boot.ratio(arr[hi_name], ref) - boot.ratio(arr[lo_name], ref), float(arr[hi_name].mean() / ref.mean() - arr[lo_name].mean() / ref.mean())
                ),
            }
    out["paired"] = paired
    return out


def pairs_for(conditions: list[str], author_names: list[str]) -> list[tuple[str, str]]:
    pairs = []
    if "A" in conditions and "B" in conditions:
        pairs.append(("B", "A"))
    if "B" in conditions and "C" in conditions:
        pairs.append(("C", "B"))
    if "A" in conditions and "C" in conditions:
        pairs.append(("C", "A"))
    for c in conditions:
        pairs.append((c, "baseline_majority"))
        pairs.append((c, "baseline_median"))
        if AUTHOR_SPECS[c][0] in author_names:
            pairs.append((c, AUTHOR_SPECS[c][0]))
    return pairs


def format_table(result: dict[str, Any]) -> str:
    lines = [f"{'序列':<26}{'準確度':>10}{'95% 區間':>20}{'正規化':>9}{'選擇題答對':>10}{'題項平均':>9}"]
    for name, s in result["series"].items():
        a = s["accuracy"]
        lines.append(
            f"{name:<26}{a['value']:>10.3f}{'[%.3f, %.3f]' % (a['lo'], a['hi']):>20}{s['normalized']['value']:>9.3f}"
            f"{s['exact_match_choice']:>10.3f}{s['item_level_accuracy']:>9.3f}"
        )
    if result["paired"]:
        lines.append("")
        lines.append(f"{'配對差（以人重抽）':<40}{'準確度差':>10}{'95% 區間':>20}{'正規化差':>10}{'95% 區間':>20}")
        for name, d in result["paired"].items():
            a, n = d["accuracy"], d["normalized"]
            lines.append(
                f"{name:<40}{a['value']:>+10.3f}{'[%+.3f, %+.3f]' % (a['lo'], a['hi']):>20}{n['value']:>+10.3f}{'[%+.3f, %+.3f]' % (n['lo'], n['hi']):>20}"
            )
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------
# 主程式
# ----------------------------------------------------------------------------------------------


def offline_series(
    people: dict[int, Person], pids: list[int], caps: dict[str, float], truth: str, conditions: list[str], seed: int
) -> dict[str, dict[int, Predictions]]:
    """不需要 API 的序列：重答一致率、三種基準、作者的 GPT-4.1-mini。"""
    pool = [p for p in people if p not in set(pids)] or list(people)
    pop = population_values(people, pool)
    rng = np.random.default_rng(seed)
    series: dict[str, dict[int, Predictions]] = {"retest": {}, "baseline_median": {}, "baseline_majority": {}, "baseline_random": {}}
    for p in pids:
        series["retest"][p] = retest_predictions(people[p], truth)
        for name, preds in baseline_predictions(people[p], pop, rng).items():
            series[name][p] = preds
    for c in conditions:
        key, folder = AUTHOR_SPECS[c]
        if (SIM_DIR / "llm_simulations_all_specifications" / folder).exists():
            series[key] = load_author_predictions(folder, pids)
    return series


# ----------------------------------------------------------------------------------------------
# dist 模式：選擇題給各選項機率 → conformal 預測集合，排除「這個人不太可能選」的選項
# ----------------------------------------------------------------------------------------------
#
# 只做有固定選項的題項（二選一、Likert、價格階梯，含矩陣的每一列）。滑桿（0-100）與自由輸入的數字沒有固定選項，
# 這一版先排除；要做的話得先切成區間，切法會影響結果，留待下一步。
#
# 評估（以人為單位）：
# - 把受訪者用固定種子分成兩半。一半當校正組、一半當測試組，再交換；每個人都只在測試組出現一次。
# - 機率品質：真實答案的機率、log loss、Brier。機率先墊底（預設 1%）再正規化，AI 與基準同樣處理。
# - 基準「其他人的答案分布」：用校正組估計該題項各選項的比例，每個人用同一組機率。
#   校正組自己的分數用留一法（扣掉自己的答案），否則基準會偏樂觀。
# - conformal（split、LAC）：不一致分數 = 1 - 真實答案的機率；取 ceil((n+1)(1-alpha))/n 分位數 q；
#   集合 = 機率 >= 1 - q 的選項，且一定保留機率最高的那個（不會是空集合；只會讓涵蓋率略高）。
#   兩種校正：global（所有題項合在一起）與 by_type（二選一、3-5、6+ 各自校正，Mondrian）。
# - 同一個切分下，AI 與基準的集合大小配對比較（以人重抽）。AI 有價值 = 同樣涵蓋率下集合比較小。

DIST_PROMPT_ID = "twin/predict_dist"
DIST_FLOOR = 0.01  # 機率下限：算 log loss 與集合前先墊底再正規化
BUCKETS = ("binary", "3-5", "6+")
BUCKET_LABELS = {"binary": "二選一", "3-5": "3 到 5 個選項", "6+": "6 個以上選項"}
CONFORMAL_MODES = ("global", "by_type")
DIST_SCHEMA = {
    "type": "object",
    "properties": {
        "answers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "string"}, "probs": {"type": "array", "items": {"type": "number"}}},
                "required": ["id", "probs"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["answers"],
    "additionalProperties": False,
}
# 輸出 tokens 估計：每個題項的固定開銷與每個選項的 tokens，加思考的額度（point 模式實測平均 1,525 tokens / 次，其中多半是 JSON）
DIST_TOKENS_PER_ITEM, DIST_TOKENS_PER_OPTION, DIST_THINKING_ALLOWANCE = 12, 2.2, 1000


def bucket_index(k: int) -> int:
    return 0 if k == 2 else 1 if k <= 5 else 2


def choice_groups(person: Person) -> list[Group]:
    return [g for g in person.groups if g.kind == "choice"]


@dataclass
class Rows:
    """所有 (人, 選擇題項) 的列。y 是真實答案的選項（從 0 算起）。"""

    pid: np.ndarray
    pid_idx: np.ndarray  # 0..n_persons-1
    item: np.ndarray  # 索引到 item_ids
    item_ids: list[str]
    k: np.ndarray
    y: np.ndarray
    bucket: np.ndarray
    keys: list[tuple[int, str]]

    @property
    def n_persons(self) -> int:
        return int(self.pid_idx.max()) + 1 if len(self.pid_idx) else 0

    def take(self, mask: np.ndarray) -> Rows:
        _, inv = np.unique(self.pid[mask], return_inverse=True)
        return Rows(self.pid[mask], inv, self.item[mask], self.item_ids, self.k[mask], self.y[mask], self.bucket[mask],
                    [key for key, keep in zip(self.keys, mask) if keep])


def build_rows(people: dict[int, Person], pids: list[int]) -> Rows:
    keys, ks, ys = [], [], []
    for pid in pids:
        for g, e in people[pid].entries:
            if g.kind == "choice" and e.truth is not None:
                keys.append((pid, e.id))
                ks.append(len(g.options))
                ys.append(int(e.truth) - 1)
    ids = sorted({key[1] for key in keys})
    index = {i: n for n, i in enumerate(ids)}
    pid_arr = np.array([key[0] for key in keys])
    return Rows(
        pid_arr, np.unique(pid_arr, return_inverse=True)[1], np.array([index[key[1]] for key in keys]), ids, np.array(ks),
        np.array(ys), np.array([bucket_index(x) for x in ks]), keys,
    )


def parse_dist(text: str, person: Person) -> dict[str, np.ndarray]:
    """模型輸出 → {題項 id: 機率向量（加總 1）}。長度不對、有負數或非數字、全為 0 的題項丟掉；重複的 id 取第一個。"""
    try:
        rows = json.loads(text)["answers"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return {}
    given: dict[str, Any] = {}
    for row in rows if isinstance(rows, list) else []:
        if isinstance(row, dict) and isinstance(row.get("id"), str):
            given.setdefault(row["id"], row.get("probs"))
    out: dict[str, np.ndarray] = {}
    for g in choice_groups(person):
        for e in g.entries:
            probs = given.get(e.id)
            if not isinstance(probs, list) or len(probs) != len(g.options):
                continue
            if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0 for v in probs):
                continue
            total = float(sum(probs))
            if total > 0:
                out[e.id] = np.array(probs, dtype=float) / total
    return out


def prob_matrix(rows: Rows, preds: dict[int, dict[str, np.ndarray]]) -> np.ndarray:
    """(m, K)；沒有有效預測的列整列是 NaN。"""
    K = int(rows.k.max())
    P = np.full((len(rows.y), K), np.nan)
    for r, (pid, item) in enumerate(rows.keys):
        v = preds.get(pid, {}).get(item)
        if v is not None:
            P[r, : len(v)] = v
            P[r, len(v):] = 0.0
    return P


def floor_probs(P: np.ndarray, k: np.ndarray, eps: float) -> np.ndarray:
    valid = np.arange(P.shape[1])[None, :] < k[:, None]
    Q = np.where(valid, np.maximum(P, eps), 0.0)
    return Q / Q.sum(axis=1, keepdims=True)


def uniform_probs(k: np.ndarray, K: int) -> np.ndarray:
    return np.where(np.arange(K)[None, :] < k[:, None], 1.0 / k[:, None], 0.0)


def population_probs(rows: Rows, calib: np.ndarray) -> np.ndarray:
    """其他人的答案分布：用校正組的人估計各題項各選項的比例。校正組自己的列扣掉自己的答案（留一法）。
    校正組裡沒有人答過的題項用均勻分布。"""
    K = int(rows.k.max())
    counts = np.zeros((len(rows.item_ids), K))
    np.add.at(counts, (rows.item[calib], rows.y[calib]), 1)
    per_row = counts[rows.item]
    idx = np.flatnonzero(calib)
    per_row[idx, rows.y[idx]] -= 1
    total = per_row.sum(axis=1, keepdims=True)
    return np.where(total > 0, per_row / np.where(total > 0, total, 1), uniform_probs(rows.k, K))


def conformal_qhat(scores: np.ndarray, alpha: float) -> float:
    """split conformal 的門檻：校正分數裡第 ceil((n+1)(1-alpha)) 小的那一個；校正樣本太少時回 inf（保留全部選項）。"""
    n = len(scores)
    if n == 0:
        return math.inf
    rank = math.ceil((n + 1) * (1 - alpha))  # 第 rank 小的分數
    return math.inf if rank > n else float(np.sort(scores)[rank - 1])


def make_sets(P: np.ndarray, k: np.ndarray, qhat: np.ndarray) -> np.ndarray:
    """集合 = 1 - 機率 <= q 的選項；一定包含機率最高的選項。"""
    valid = np.arange(P.shape[1])[None, :] < k[:, None]
    S = valid & ((1.0 - P) <= qhat[:, None] + 1e-12)
    S[np.arange(len(P)), np.where(valid, P, -1.0).argmax(axis=1)] = True
    return S


def make_folds(pids: np.ndarray, seed: int) -> dict[int, int]:
    """把受訪者分成兩半（固定種子）。"""
    uniq = np.unique(pids)
    perm = np.random.default_rng(seed).permutation(len(uniq))
    fold = np.ones(len(uniq), dtype=int)
    fold[perm[: len(uniq) // 2]] = 0
    return dict(zip(uniq.tolist(), fold.tolist()))


def fold_of_rows(rows: Rows, seed: int) -> np.ndarray:
    fold = make_folds(rows.pid, seed)
    return np.array([fold[p] for p in rows.pid.tolist()])


def split_eval(
    rows: Rows, models: dict[str, np.ndarray], fold_rows: np.ndarray, alphas: list[float], eps: float
) -> tuple[dict[str, np.ndarray], dict[tuple[str, str, float], np.ndarray]]:
    """models：名稱 → 已墊底的機率 (m, K)。回傳每個序列在測試組的機率，以及 (序列, 校正方式, alpha) → 集合 (m, K)。
    交換後每一列只在「自己不在校正組」的那一折出現一次。"""
    m, K = len(rows.y), int(rows.k.max())
    series = [*models, "population"]
    probs = {**models, "population": np.zeros((m, K))}
    sets = {(s, mode, a): np.zeros((m, K), dtype=bool) for s in series for mode in CONFORMAL_MODES for a in alphas}
    ar = np.arange(m)
    for f in (0, 1):
        test = fold_rows == f
        calib = ~test
        if not test.any() or not calib.any():
            continue
        pop = floor_probs(population_probs(rows, calib), rows.k, eps)
        probs["population"][test] = pop[test]
        for s in series:
            P = pop if s == "population" else models[s]
            score = 1.0 - P[ar, rows.y]
            for a in alphas:
                q_global = conformal_qhat(score[calib], a)
                q_type = np.array([conformal_qhat(score[calib & (rows.bucket == b)], a) for b in range(len(BUCKETS))])
                for mode, q in (("global", np.full(m, q_global)), ("by_type", q_type[rows.bucket])):
                    sets[(s, mode, a)][test] = make_sets(P[test], rows.k[test], q[test])
    return probs, sets


def prob_metrics(P: np.ndarray, rows: Rows) -> dict[str, np.ndarray]:
    ar = np.arange(len(rows.y))
    p_true = P[ar, rows.y]
    onehot = np.zeros_like(P)
    onehot[ar, rows.y] = 1.0
    return {"p_true": p_true, "logloss": -np.log(np.maximum(p_true, 1e-12)), "brier": ((P - onehot) ** 2).sum(axis=1)}


def set_metrics(S: np.ndarray, rows: Rows) -> dict[str, np.ndarray]:
    size = S.sum(axis=1).astype(float)
    return {
        "coverage": S[np.arange(len(rows.y)), rows.y].astype(float), "size": size, "excluded": rows.k - size,
        "single": (size == 1).astype(float), "uninformative": (size == rows.k).astype(float),
    }


@dataclass
class PersonStat:
    """列層級的平均，以人為單位重抽：sum(分子) / sum(分母)，每個人的列數不同也正確。"""

    rows: Rows
    boot: Boot

    def __call__(self, values: np.ndarray, mask: np.ndarray) -> tuple[float, np.ndarray]:
        n = self.rows.n_persons
        num = np.bincount(self.rows.pid_idx, weights=values * mask, minlength=n)
        den = np.bincount(self.rows.pid_idx, weights=mask.astype(float), minlength=n)
        with np.errstate(invalid="ignore", divide="ignore"):
            return float(num.sum() / den.sum()), num[self.boot.idx].sum(axis=1) / den[self.boot.idx].sum(axis=1)


def _iv(point: float, draws: np.ndarray) -> dict[str, Any]:
    if not len(draws) or np.all(np.isnan(draws)):
        return {"value": round(point, 4), "lo": None, "hi": None}
    return {"value": round(point, 4), "lo": round(float(np.nanpercentile(draws, 2.5)), 4), "hi": round(float(np.nanpercentile(draws, 97.5)), 4)}


def _diff(a: tuple[float, np.ndarray], b: tuple[float, np.ndarray]) -> dict[str, Any]:
    return _iv(a[0] - b[0], a[1] - b[1])


def dist_evaluate(
    rows: Rows, raw: dict[str, np.ndarray], alphas: list[float], eps: float, reps: int, seed: int, split_reps: int
) -> dict[str, Any]:
    """raw：條件 → 模型的機率 (m, K)（未墊底；每一列都要有效）。raw 可以是空的（只評估基準）。"""
    K = int(rows.k.max())
    models = {c: floor_probs(P, rows.k, eps) for c, P in raw.items()}
    probs, sets = split_eval(rows, models, fold_of_rows(rows, seed), alphas, eps)
    probs["uniform"] = uniform_probs(rows.k, K)
    stat = PersonStat(rows, Boot.make(rows.n_persons, reps, seed))
    masks = {"all": np.ones(len(rows.y), dtype=bool), **{b: rows.bucket == i for i, b in enumerate(BUCKETS)}}
    series = [*models, "population"]

    cache: dict[tuple, tuple[float, np.ndarray]] = {}
    out: dict[str, Any] = {"probability": {}, "conformal": {}, "probability_paired": {}, "conformal_paired": {}}
    for s, P in probs.items():
        met = prob_metrics(P, rows)
        out["probability"][s] = {}
        for b, mask in masks.items():
            out["probability"][s][b] = {}
            for name, v in met.items():
                cache[("prob", s, b, name)] = stat(v, mask)
                out["probability"][s][b][name] = _iv(*cache[("prob", s, b, name)])
    prob_pairs = [(c, "population") for c in models] + [("population", "uniform")] + [(c, "uniform") for c in models]
    if "A" in models and "B" in models:
        prob_pairs.append(("B", "A"))
    for s1, s2 in prob_pairs:
        out["probability_paired"][f"{s1} - {s2}"] = {
            b: {name: _diff(cache[("prob", s1, b, name)], cache[("prob", s2, b, name)]) for name in ("p_true", "logloss", "brier")}
            for b in masks
        }
    set_pairs = [(c, "population") for c in models] + ([("B", "A")] if "A" in models and "B" in models else [])
    for a in alphas:
        out["conformal"][str(a)], out["conformal_paired"][str(a)] = {}, {}
        for s in series:
            out["conformal"][str(a)][s] = {}
            for mode in CONFORMAL_MODES:
                met = set_metrics(sets[(s, mode, a)], rows)
                out["conformal"][str(a)][s][mode] = {}
                for b, mask in masks.items():
                    out["conformal"][str(a)][s][mode][b] = {}
                    for name, v in met.items():
                        cache[("set", s, mode, a, b, name)] = stat(v, mask)
                        out["conformal"][str(a)][s][mode][b][name] = _iv(*cache[("set", s, mode, a, b, name)])
        for s1, s2 in set_pairs:
            out["conformal_paired"][str(a)][f"{s1} - {s2}"] = {
                mode: {
                    b: {name: _diff(cache[("set", s1, mode, a, b, name)], cache[("set", s2, mode, a, b, name)])
                        for name in ("coverage", "size", "excluded", "single")}
                    for b in masks
                }
                for mode in CONFORMAL_MODES
            }

    # 切分穩定度：換不同種子重切，各校正方式的整體涵蓋率與集合大小
    runs: dict[tuple[str, str, float], dict[str, list[float]]] = {}
    for r in range(split_reps):
        _, sets_r = split_eval(rows, models, fold_of_rows(rows, seed + 1 + r), alphas, eps)
        for key, S in sets_r.items():
            met = set_metrics(S, rows)
            d = runs.setdefault(key, {"coverage": [], "size": []})
            d["coverage"].append(float(met["coverage"].mean()))
            d["size"].append(float(met["size"].mean()))
    out["split_stability"] = {}
    for (s, mode, a), d in runs.items():
        out["split_stability"].setdefault(str(a), {}).setdefault(s, {})[mode] = {
            "coverage_mean": round(float(np.mean(d["coverage"])), 4), "coverage_sd": round(float(np.std(d["coverage"])), 4),
            "size_mean": round(float(np.mean(d["size"])), 4), "size_sd": round(float(np.std(d["size"])), 4),
        }
    return out


def option_distribution(rows: Rows) -> dict[str, Any]:
    item_k = {rows.item_ids[it]: int(k) for it, k in zip(rows.item.tolist(), rows.k.tolist())}
    by_k: dict[str, int] = {}
    for k in item_k.values():
        by_k[str(k)] = by_k.get(str(k), 0) + 1
    return {
        "distinct_items": len(item_k), "rows": len(rows.y), "persons": rows.n_persons,
        "items_by_option_count": dict(sorted(by_k.items(), key=lambda kv: int(kv[0]))),
        "by_type": {
            b: {"distinct_items": len({rows.item_ids[i] for i in rows.item[rows.bucket == n].tolist()}), "rows": int((rows.bucket == n).sum())}
            for n, b in enumerate(BUCKETS)
        },
    }


def _fmt_iv(d: dict[str, Any], signed: bool = False, pct: bool = False) -> str:
    f = (lambda x: f"{x * 100:+.1f}" if signed else f"{x * 100:.1f}") if pct else (lambda x: f"{x:+.3f}" if signed else f"{x:.3f}")
    if d["lo"] is None:
        return f(d["value"])
    return f"{f(d['value'])} [{f(d['lo'])}, {f(d['hi'])}]"


def format_dist(res: dict[str, Any]) -> str:
    lines = []
    opt = res["options"]
    lines.append(
        f"題項 {opt['distinct_items']} 個（{opt['persons']} 人、{opt['rows']} 列）；選項數分布 {opt['items_by_option_count']}；"
        + "；".join(f"{BUCKET_LABELS[b]} {v['distinct_items']} 題項 / {v['rows']} 列" for b, v in opt["by_type"].items())
    )
    lines.append("\n機率品質（P(真實) 越大越好；log loss、Brier 越小越好；測試組合併）")
    for b in ("all", *BUCKETS):
        lines.append(f"  [{'全部' if b == 'all' else BUCKET_LABELS[b]}]")
        for s, d in res["probability"].items():
            m = d[b]
            lines.append(f"    {s:<12} P(真實)={_fmt_iv(m['p_true'])}  logloss={_fmt_iv(m['logloss'])}  Brier={_fmt_iv(m['brier'])}")
    for name, d in res["probability_paired"].items():
        m = d["all"]
        lines.append(f"  配對差 {name:<18} P(真實)={_fmt_iv(m['p_true'], True)}  logloss={_fmt_iv(m['logloss'], True)}  Brier={_fmt_iv(m['brier'], True)}")
    for a, by_s in res["conformal"].items():
        lines.append(f"\nconformal 目標涵蓋率 {100 - float(a) * 100:.0f}%（全部題型；括號為 95% 區間）")
        lines.append(f"  {'序列':<12}{'校正':<9}{'實際涵蓋率%':>22}{'集合大小':>24}{'排除幾個':>24}{'只剩1個%':>22}")
        for s, modes in by_s.items():
            for mode, d in modes.items():
                m = d["all"]
                lines.append(
                    f"  {s:<12}{mode:<9}{_fmt_iv(m['coverage'], pct=True):>22}{_fmt_iv(m['size']):>24}{_fmt_iv(m['excluded']):>24}{_fmt_iv(m['single'], pct=True):>22}"
                )
        lines.append("  分題型（by_type 校正；涵蓋率 / 集合大小 / 排除幾個 / 只剩1個）")
        for b in BUCKETS:
            for s, modes in by_s.items():
                m = modes["by_type"][b]
                lines.append(
                    f"    {BUCKET_LABELS[b]:<12}{s:<12}{m['coverage']['value'] * 100:>6.1f}% {m['size']['value']:>6.2f} {m['excluded']['value']:>6.2f} {m['single']['value'] * 100:>6.1f}%"
                )
        for name, modes in res["conformal_paired"][a].items():
            for mode, d in modes.items():
                lines.append(
                    f"  配對差 {name:<16}{mode:<9}集合大小 {_fmt_iv(d['all']['size'], True)}  排除 {_fmt_iv(d['all']['excluded'], True)}  涵蓋率(百分點) {_fmt_iv(d['all']['coverage'], True, True)}"
                )
    if res.get("split_stability"):
        lines.append("\n切分穩定度（不同種子重切的平均 ± 標準差；global 校正）")
        for a, by_s in res["split_stability"].items():
            lines.append(f"  alpha={a}: " + "；".join(
                f"{s} 涵蓋率 {m['global']['coverage_mean'] * 100:.1f}±{m['global']['coverage_sd'] * 100:.1f}% 大小 {m['global']['size_mean']:.2f}±{m['global']['size_sd']:.2f}"
                for s, m in by_s.items()))
    return "\n".join(lines)


def dist_output_tokens(person: Person) -> int:
    n_items = sum(len(g.entries) for g in choice_groups(person))
    n_options = sum(len(g.options) * len(g.entries) for g in choice_groups(person))
    return round(DIST_TOKENS_PER_ITEM * n_items + DIST_TOKENS_PER_OPTION * n_options + DIST_THINKING_ALLOWANCE)


def main_dist(args: argparse.Namespace) -> int:
    conditions = list(dict.fromkeys([*args.conditions, *(["C"] if args.full else [])]))
    people = load_people()
    pids = sorted(people)[: args.n]
    summaries = load_summaries()
    texts = load_full_texts(pids) if "C" in conditions else {}
    rows = build_rows(people, pids)
    opts = option_distribution(rows)
    print(f"受訪者 {len(people)} 位，取前 {len(pids)} 位（pid {pids[0]}–{pids[-1]}）；選擇題項 {opts['distinct_items']} 個、{opts['rows']} 列")
    print(f"選項數（題項個數）：{opts['items_by_option_count']}；滑桿與自由輸入的數字不在此模式")
    prompts = {
        c: {p: build_prompt(people[p], c, profile_for(c, p, summaries, texts), DIST_PROMPT_ID, choice_groups(people[p])) for p in pids}
        for c in conditions
    }
    if args.show_prompt:
        rp = prompts[conditions[0]][pids[0]]
        print("=" * 30, "SYSTEM", "=" * 30, *rp.system, "=" * 30, "USER", "=" * 30, rp.user, sep="\n")

    if args.dry_run:
        print("\n== dry-run：不呼叫 API ==")
        system_tokens = sum(approx_tokens(s) for s in next(iter(prompts[conditions[0]].values())).system)
        print(f"system：{system_tokens} tokens（{'會' if system_tokens >= MIN_CACHE_TOKENS else '不會'}快取，門檻 {MIN_CACHE_TOKENS}）")
        grand = 0.0
        for c in conditions:
            user_tokens = {p: approx_tokens(prompts[c][p].user) for p in pids}
            records = {p: r for p, r in load_records(response_path(args.model, args.effort, f"dist_{c}")).items()
                       if p in prompts[c] and r["h"] == prompts[c][p].prompt_hash}
            todo = [p for p in pids if p not in records]
            out_tokens = args.est_output_tokens or round(float(np.mean([dist_output_tokens(people[p]) for p in pids])))
            ut = [user_tokens[p] for p in todo]
            cost = estimate_cost(system_tokens, ut, out_tokens)
            low, high = (estimate_cost(system_tokens, ut, int(out_tokens * x))["total"] for x in (0.5, 2))
            grand += cost["total"]
            print(f"條件 {c}（{CONDITIONS[c][0]}）：user 每人 {int(np.mean(list(user_tokens.values()))):,} tokens"
                  f"（{min(user_tokens.values()):,}–{max(user_tokens.values()):,}），已有結果 {len(records)} 位，待施測 {len(todo)} 位\n"
                  f"  輸入 {cost['input']:.3f} + 輸出 {cost['output']:.3f}（每次 {out_tokens:,} tokens）= {cost['total']:.2f} 美元"
                  f"（輸出減半 {low:.2f}、加倍 {high:.2f}）")
        print(f"合計約 {grand:.2f} 美元（{CHARS_PER_TOKEN} 字元 / token，Haiku 輸入 {PRICE_IN}、輸出 {PRICE_OUT} 美元 / 百萬 tokens）")
        print("\n== 不需要 API 的參照：只有「其他人的答案分布」做 conformal（所有選擇題項）==")
        res = dist_evaluate(rows, {}, args.alphas, args.floor, args.reps, args.seed, args.split_reps)
        res["options"] = opts
        print(format_dist(res))
        return 0

    args.schema = DIST_SCHEMA
    usage_total = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
    preds: dict[str, dict[int, dict[str, np.ndarray]]] = {}
    stats: dict[str, Any] = {}
    for c in conditions:
        records = run_condition(f"dist_{c}", prompts[c], args)
        preds[c] = {p: parse_dist(r["text"], people[p]) for p, r in records.items()}
        for r in records.values():
            for k in usage_total:
                usage_total[k] += r["usage"][k]
        got = sum(len(v) for v in preds[c].values())
        expected = sum(1 for key in rows.keys if key[0] in records)
        stats[c] = {
            "persons_with_response": len(records), "valid_items": got,
            "item_coverage_of_responding_persons": round(got / max(expected, 1), 4),
            "stop_reasons": {k: sum(1 for r in records.values() if r["stop_reason"] == k) for k in {r["stop_reason"] for r in records.values()}},
        }
    P_full = {c: prob_matrix(rows, preds[c]) for c in conditions}
    valid = np.all([~np.isnan(P).any(axis=1) for P in P_full.values()], axis=0)
    if not valid.any():
        raise RuntimeError("沒有任何一列在所有條件都有有效的機率")
    kept = rows.take(valid)
    res = dist_evaluate(kept, {c: P[valid] for c, P in P_full.items()}, args.alphas, args.floor, args.reps, args.seed, args.split_reps)
    res["options"] = option_distribution(kept)
    result = {
        "experiment": "twin_individual_dist",
        "design": {
            "dataset": "Twin-2K-500", "n_requested": args.n, "pid_range": [pids[0], pids[-1]], "model": args.model, "effort": args.effort,
            "conditions": {c: CONDITIONS[c][0] for c in conditions},
            "prompt_versions": next(iter(prompts[conditions[0]].values())).versions,
            "items": "choice items only (MC and matrix rows); sliders and free numeric answers excluded",
            "truth": "wave 4 answers", "probability_floor": args.floor, "alphas": args.alphas,
            "split": "persons split in two halves with a fixed seed; calibrate on one half, test on the other, then swap; every person tested once",
            "conformal": "split conformal, score = 1 - p(true); set = options with p >= 1 - qhat, always keeps the top option; global and by option-count type (binary, 3-5, 6+)",
            "baseline": "population answer distribution per item from the calibration half (leave-one-out for calibration rows), same floor and same conformal",
            "bootstrap": {"reps": args.reps, "seed": args.seed, "unit": "person (split fixed; calibration uncertainty not resampled)"},
            "split_seed": args.seed, "split_reps": args.split_reps,
        },
        "usage": usage_total, "cost_usd": round(usage_cost(usage_total), 3), "responses": stats,
        "rows_dropped_for_invalid_output": int((~valid).sum()),
        "result": res,
    }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print()
    print(format_dist(res))
    print(f"\n實際用量：{usage_total}，約 {usage_cost(usage_total):.2f} 美元；因輸出無效而丟掉 {int((~valid).sum())} 列；已寫入 {out}")
    return 0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=300, help="取 pid 最小的前 N 位")
    parser.add_argument("--conditions", nargs="+", default=["A", "B"], choices=list(CONDITIONS))
    parser.add_argument("--full", action="store_true", help="加上條件 C（完整問答，貴很多）")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--max-tokens", type=int, default=16000)
    parser.add_argument("--chunk", type=int, default=40, help="每批送出的人數；每批寫檔，中斷後可續跑")
    parser.add_argument("--mode", choices=["point", "dist"], default="point", help="point：每題一個答案；dist：選擇題給各選項機率，做 conformal 排除")
    parser.add_argument("--est-output-tokens", type=int, default=None,
                        help="花費估計用：每次呼叫的輸出 tokens（含思考）；point 預設 1,600（實測平均 1,525），dist 依題項數估")
    parser.add_argument("--floor", type=float, default=DIST_FLOOR, help="dist：機率下限（算 log loss 與集合前先墊底再正規化）")
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.2, 0.1, 0.05], help="dist：conformal 錯誤率（涵蓋率 = 1 - alpha）")
    parser.add_argument("--split-reps", type=int, default=20, help="dist：另外重複幾次不同種子的切分，看涵蓋率與集合大小的穩定度")
    parser.add_argument("--reps", type=int, default=2000, help="bootstrap 次數")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="只建 prompt、估算 token 與花費，不呼叫 API")
    parser.add_argument("--offline", action="store_true", help="不呼叫 API，只評分已有的結果")
    parser.add_argument("--show-prompt", action="store_true", help="印出第一位的完整 prompt")
    parser.add_argument("--out", default=None, help="預設 point：docs/experiments/twin_individual.json；dist：docs/experiments/twin_dist.json")
    args = parser.parse_args()
    args.out = args.out or ("docs/experiments/twin_dist.json" if args.mode == "dist" else "docs/experiments/twin_individual.json")
    if args.mode == "dist":
        return main_dist(args)
    if args.est_output_tokens is None:
        args.est_output_tokens = 1600
    conditions = list(dict.fromkeys([*args.conditions, *(["C"] if args.full else [])]))

    people = load_people()
    pids = sorted(people)[: args.n]
    caps = open_caps(people.values())
    summaries = load_summaries()
    texts = load_full_texts(pids) if "C" in conditions else {}
    n_items = [sum(1 for _ in people[p].entries) for p in pids]
    print(f"受訪者 {len(people)} 位，取前 {len(pids)} 位（pid {pids[0]}–{pids[-1]}）；每人 {min(n_items)}–{max(n_items)} 個題項，"
          f"{len({g.task for p in pids for g in people[p].groups})} 個任務")

    prompts: dict[str, dict[int, Any]] = {
        c: {p: build_prompt(people[p], c, profile_for(c, p, summaries, texts)) for p in pids} for c in conditions
    }
    if args.show_prompt:
        rp = prompts[conditions[0]][pids[0]]
        print("=" * 30, "SYSTEM", "=" * 30, *rp.system, "=" * 30, "USER", "=" * 30, rp.user, sep="\n")

    if args.dry_run:
        return dry_run(args, conditions, pids, people, prompts, caps)

    series = offline_series(people, pids, caps, "truth", conditions, args.seed)
    usage_total = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
    parse_stats: dict[str, Any] = {}
    for c in conditions:
        records = run_condition(c, prompts[c], args)
        series[c] = {p: parse_answers(r["text"], people[p]) for p, r in records.items()}
        for r in records.values():
            for k in usage_total:
                usage_total[k] += r["usage"][k]
        covered = [len(series[c].get(p, {})) / max(n_items[i], 1) for i, p in enumerate(pids) if p in records]
        parse_stats[c] = {
            "persons_with_response": len(records), "mean_item_coverage": round(float(np.mean(covered)), 4) if covered else 0.0,
            "stop_reasons": {k: sum(1 for r in records.values() if r["stop_reason"] == k) for k in {r["stop_reason"] for r in records.values()}},
        }
    author_names = [AUTHOR_SPECS[c][0] for c in conditions]
    pairs = pairs_for(conditions, author_names)
    primary = summarize(people, pids, series, caps, "truth", args.reps, args.seed, pairs)
    alt_series = offline_series(people, pids, caps, "prior", conditions, args.seed) | {c: series[c] for c in conditions}
    alt = summarize(people, pids, alt_series, caps, "prior", args.reps, args.seed, pairs)

    result = {
        "experiment": "twin_individual",
        "design": {
            "dataset": "Twin-2K-500 (LLM-Digital-Twin/Twin-2K-500)",
            "n_requested": args.n, "pid_range": [pids[0], pids[-1]], "model": args.model, "effort": args.effort,
            "conditions": {c: CONDITIONS[c][0] for c in conditions},
            "prompt_versions": next(iter(prompts[conditions[0]].values())).versions,
            "truth": "wave 4 answers (wave_split.wave4_Q_wave4_A)", "retest": "wave 1-3 answers to the same questions",
            "accuracy": "1 - |pred - truth| / range, mean over items within task, then mean over 17 tasks; items with both waves answered only",
            "open_numeric_cap": {k: round(v, 2) for k, v in caps.items()},
            "baseline_pool": "all persons not in the evaluated set (wave 4 answers)",
            "bootstrap": {"reps": args.reps, "seed": args.seed, "unit": "person", "interval": "95% percentile"},
        },
        "usage": usage_total, "cost_usd": round(usage_cost(usage_total), 3), "responses": parse_stats,
        "primary_wave4": primary,
        "alt_reference_wave1_3": alt,
        "published_text_gpt41mini": PUBLISHED_TEXT_GPT41MINI,
    }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("\n== 以第 4 波答案為真實 ==")
    print(format_table(primary))
    print("\n== 以第 1-3 波答案為真實（作者 xlsx 的參照方向）==")
    print(format_table(alt))
    print(f"\n實際用量：{usage_total}，約 {usage_cost(usage_total):.2f} 美元；已寫入 {out}")
    return 0


def dry_run(args, conditions, pids, people, prompts, caps) -> int:
    print("\n== dry-run：不呼叫 API ==")
    system = next(iter(prompts[conditions[0]].values())).system
    system_tokens = sum(approx_tokens(s) for s in system)
    print(f"system：{system_tokens} tokens（{'會' if system_tokens >= MIN_CACHE_TOKENS else '不會'}快取，門檻 {MIN_CACHE_TOKENS}）")
    grand = 0.0
    for c in conditions:
        user_tokens = [approx_tokens(prompts[c][p].user) for p in pids]
        records = {p: r for p, r in load_records(response_path(args.model, args.effort, c)).items() if p in prompts[c] and r["h"] == prompts[c][p].prompt_hash}
        todo = [t for p, t in zip(pids, user_tokens) if p not in records]
        cost = estimate_cost(system_tokens, todo, args.est_output_tokens)
        low = estimate_cost(system_tokens, todo, args.est_output_tokens // 2)["total"]
        high = estimate_cost(system_tokens, todo, args.est_output_tokens * 2)["total"]
        grand += cost["total"]
        print(
            f"條件 {c}（{CONDITIONS[c][0]}）：user 每人 {int(np.mean(user_tokens)):,} tokens（{min(user_tokens):,}–{max(user_tokens):,}），"
            f"已有結果 {len(records)} 位，待施測 {len(todo)} 位\n"
            f"  輸入 {cost['input']:.3f} + 輸出 {cost['output']:.3f}（每次 {args.est_output_tokens:,} tokens）= {cost['total']:.2f} 美元"
            f"（輸出減半 {low:.2f}、加倍 {high:.2f}）"
        )
    print(f"合計約 {grand:.2f} 美元（估計：{CHARS_PER_TOKEN} 字元 / token，Haiku 輸入 {PRICE_IN}、輸出 {PRICE_OUT} 美元 / 百萬 tokens）")

    print("\n== 不需要 API 的參照數字（前 %d 位，以第 4 波答案為真實）==" % len(pids))
    series = offline_series(people, pids, caps, "truth", conditions, args.seed)
    result = summarize(people, pids, series, caps, "truth", args.reps, args.seed, [])
    print(f"共同樣本 {result['n_persons']} 位")
    print(format_table(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

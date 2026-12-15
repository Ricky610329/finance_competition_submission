"""情境：沒有真實目標值的假設性決策題，例如「保費每月 X 元，您會不會買」。

data/scenarios/<id>/scenario.yaml 是題目模板加上因子；expand() 把因子的每個組合渲染成一份標準指標規格
（data/scenarios/<id>/conditions/<條件 id>/spec.yaml），施測流程與指標完全相同。
同一批人格在每個條件各作答一次（每次呼叫獨立、沒有記憶），條件之間可以配對比較。
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from jinja2 import Environment, StrictUndefined

from llm import load_prompt

from .bootstrap import RunMatrix, run_matrix
from .indicators import SCENARIOS_DIR, Indicator, load_indicator

_JINJA = Environment(undefined=StrictUndefined)
_CJK_PUNCT_SPACE = re.compile(r"(?<=[　-〿＀-￯])\s+")


@dataclass(frozen=True)
class Condition:
    id: str
    factors: dict[str, Any]


def load_scenario(scenario_id: str, base_dir: Path = SCENARIOS_DIR) -> dict[str, Any]:
    return yaml.safe_load((base_dir / scenario_id / "scenario.yaml").read_text(encoding="utf-8"))


def _slug(name: str, value: Any) -> str:
    return f"{name[0]}{value:04d}" if isinstance(value, int) else str(value)


def _prompt_snippets(sc: Mapping[str, Any]) -> tuple[dict[str, str], dict[str, Any]]:
    """情境模板可用 `prompts: {名稱: prompts/ 底下的 prompt id}` 引入有版本號的句子；題目裡用 {{ prompts.名稱 }}。
    值也可以寫成 `{id: ..., variables: {變數: 值}}`，給 prompt 的變數。

    回傳 (名稱 → 渲染後的文字, 名稱 → 版本紀錄)；紀錄會寫進條件規格，之後對得回是哪一版句子。沒有 prompts 鍵時兩者都是空的。
    """
    texts, records = {}, {}
    for name, entry in (sc.get("prompts") or {}).items():
        prompt_id, variables = (entry, {}) if isinstance(entry, str) else (entry["id"], entry.get("variables") or {})
        rendered = load_prompt(prompt_id).render(**variables)
        texts[name] = rendered.user
        records[name] = {"id": prompt_id, **({"variables": variables} if variables else {}), "versions": dict(rendered.versions),
                         "hash": rendered.prompt_hash}
    return texts, records


def expand(scenario_id: str, base_dir: Path = SCENARIOS_DIR) -> list[Condition]:
    """把因子組合渲染成條件規格並寫檔（內容沒變就不動檔案），回傳條件清單。"""
    sc = load_scenario(scenario_id, base_dir)
    names = list(sc["factors"])
    snippets, snippet_records = _prompt_snippets(sc)
    extra_vars = {"prompts": snippets} if snippets else {}
    conditions = []
    for combo in itertools.product(*(sc["factors"][n] for n in names)):
        factors = dict(zip(names, combo))
        cid = "_".join([sc["prefix"], *(_slug(n, v) for n, v in factors.items())])
        questions = [{**q, "text": _CJK_PUNCT_SPACE.sub("", _JINJA.from_string(q["text"]).render(**factors, **extra_vars)).strip()}
                     for q in sc["questions"]]
        spec = {
            "id": cid,
            "title": f"{sc['title']}（{'、'.join(f'{n}={v}' for n, v in factors.items())}）",
            "domain": sc["domain"],
            "source": {"organization": "情境模擬（沒有真實目標值）"},
            "survey": sc["survey"],
            "questions": questions,
            "scenario": {"id": sc["id"], "factors": factors, **({"prompts": snippet_records} if snippet_records else {})},
        }
        path = base_dir / scenario_id / "conditions" / cid / "spec.yaml"
        text = yaml.safe_dump(spec, allow_unicode=True, sort_keys=False, width=1000)
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
        conditions.append(Condition(cid, factors))
    return conditions


def option_share(m: RunMatrix, ind: Indicator, question: str, options: Sequence[str]) -> dict[str, float]:
    """每位人格在某題選到指定選項（任一）的機率。"""
    q = next(q for q in ind.questions if q.key == question)
    cols = [q.ask_options.index(o) for o in options]
    return dict(zip(m.ids, m.probs[question][:, cols].sum(axis=1)))


def acceptance_frame(conditions: Sequence[Condition], run_dirs: Mapping[str, Path], analysis: Mapping[str, Any],
                     personas: Mapping[str, Mapping[str, Any]]) -> pd.DataFrame:
    """每人每個條件一列：因子、接受度（accept）、最想要選項的機率（top）、「目前已有」的機率（hold）。

    只保留在所有條件都有作答的人，條件之間才能配對。
    """
    rows = []
    for c in conditions:
        ind = load_indicator(c.id)
        m = run_matrix(run_dirs[c.id], ind, personas)
        accept = option_share(m, ind, analysis["question"], analysis["accept"])
        top = option_share(m, ind, analysis["question"], analysis["accept"][:1])
        hold = (option_share(m, ind, analysis["holding_question"], [analysis["holding_option"]])
                if analysis.get("holding_question") else {})
        rows += [{"persona_id": pid, **c.factors, "accept": accept[pid], "top": top[pid], "hold": hold.get(pid, np.nan)}
                 for pid in m.ids]
    df = pd.DataFrame(rows)
    counts = df.groupby("persona_id").size()
    return df[df["persona_id"].isin(counts[counts == len(conditions)].index)]


def mean_ci(values: Sequence[float], reps: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """平均與 95% bootstrap 區間（以人格為單位重抽；傳入配對差即為配對 bootstrap）。"""
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    boots = arr[rng.integers(0, len(arr), (reps, len(arr)))].mean(axis=1)
    return float(arr.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def arc_elasticity(p1: float, p2: float, q1: float, q2: float) -> float:
    """弧彈性：接受度的變動百分比 ÷ 價格的變動百分比（都以中點為分母）。"""
    return ((q2 - q1) / ((q1 + q2) / 2)) / ((p2 - p1) / ((p1 + p2) / 2))


def segment_of(persona: Mapping[str, Any]) -> dict[str, str]:
    """報告用的客群切分。"""
    age = persona["age"]
    edu = persona["education"]
    marital = persona["marital"]
    return {
        "年齡": "20-34" if age < 35 else "35-49" if age < 50 else "50-64" if age < 65 else "65-70",
        "性別": persona["sex"],
        "教育": "高中職以下" if edu in ("國小畢以下", "國中畢", "高中畢") else "專科大學" if edu in ("專畢", "大畢") else "研究所",
        "就業": "就業中" if persona["labor_status"] == "就業" else "未就業",
        "婚姻": "有偶" if marital.startswith("有偶") else "未婚" if marital == "未婚" else "離婚或喪偶",
    }

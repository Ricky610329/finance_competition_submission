"""把施測回應彙總成分布，與指標的真實分布比較。

distribution 作答的彙總方式：
- mean：直接平均各人的選項可能性（沒有抽樣雜訊）
- sample：依每人的可能性抽出一個回答（以 seed 固定），模擬真人只給一個答案
choice 作答則每人一票。
"""

from __future__ import annotations

import json
import zlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis.metrics import effective_options, sd_ratio, simbench_score, tvd

from .indicators import TOTAL, Indicator

Dist = dict[str, float]


def load_answers(run_dir: Path, ind: Indicator, aggregation: str = "mean", seed: int = 0, temperature: float = 1.0) -> pd.DataFrame:
    """長表：persona_id, question, option, weight。

    temperature 只作用在 distribution 作答：每人的可能性先做 p^(1/T) 再正規化。
    """
    rows = []
    for line in (run_dir / "responses.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        pid = record["persona_id"]
        for qi, q in enumerate(ind.questions):
            answer = record["answer"][q.key]
            if isinstance(answer, str):
                rows.append((pid, q.key, answer, 1.0))
                continue
            probs = {o: max(float(v), 0.0) ** (1.0 / temperature) for o, v in answer.items()}
            total = sum(probs.values())
            if total <= 0:
                continue
            if aggregation == "sample":
                rng = np.random.default_rng([seed, zlib.crc32(pid.encode()), qi])
                options = list(probs)
                choice = rng.choice(len(options), p=np.array([probs[o] for o in options]) / total)
                rows.append((pid, q.key, options[choice], 1.0))
            else:
                rows.extend((pid, q.key, o, p / total) for o, p in probs.items())
    return pd.DataFrame(rows, columns=["persona_id", "question", "option", "weight"])


def _dist(rows: pd.DataFrame) -> Dist:
    weights = rows.groupby("option")["weight"].sum()
    return {o: 100.0 * w / weights.sum() for o, w in weights.items()}


def simulated(
    answers: pd.DataFrame,
    personas: Mapping[str, Mapping[str, Any]],
    ind: Indicator,
    group_items: Mapping[str, list[str]] | None = None,
) -> dict[tuple[str, str, str], Dist]:
    """依指標的組別定義彙總；不在人格集裡的回應（對照基準）只計入全體。

    group_items（group 框架）：回應 id → [group_type, group]，每個族群直接用自己的回應。
    """
    sim: dict[tuple[str, str, str], Dist] = {}
    if group_items:
        tagged = answers.assign(cell=answers["persona_id"].map(lambda pid: tuple(group_items[pid])))
        for (q, cell), rows in tagged.groupby(["question", "cell"]):
            sim[(q, *cell)] = _dist(rows)
        return sim
    for q, rows in answers.groupby("question"):
        sim[(q, *TOTAL)] = _dist(rows)
    for group in ind.groups:
        labels = {pid: group.label_of(p) for pid, p in personas.items()}
        tagged = answers.assign(group=answers["persona_id"].map(labels)).dropna(subset=["group"])
        for (q, g), rows in tagged.groupby(["question", "group"]):
            sim[(q, group.group_type, g)] = _dist(rows)
    return sim


def _offered(real: Dist, options: tuple[str, ...]) -> Dist:
    """只保留實際提供給受訪者的選項並重新正規化（例如推算的「未回答／其他」殘差）。"""
    kept = {o: real.get(o, 0.0) for o in options}
    total = sum(kept.values())
    return {o: 100.0 * v / total for o, v in kept.items()} if total > 0 else kept


def compare(sim: dict[tuple[str, str, str], Dist], ind: Indicator) -> pd.DataFrame:
    """逐 (題目, 組別) 比較；只在 ask_options 上比較，真實分布排除沒有提供的選項後重新正規化。"""
    rows: list[dict[str, Any]] = []
    for q in ind.questions:
        options = q.ask_options
        for (qk, gt, g), raw in ind.targets.items():
            if qk != q.key or (qk, gt, g) not in sim:
                continue
            real = _offered(raw, options)
            model = {o: sim[(qk, gt, g)].get(o, 0.0) for o in options}
            rows.append({
                "question": q.key, "primary": q.primary, "group_type": gt, "group": g,
                "tvd": tvd(real, model),
                "simbench": simbench_score(real, model, options),
                "index_real": q.index(real), "index_sim": q.index(model),
                "eq_real": effective_options(real), "eq_sim": effective_options(model),
                "sd_ratio": sd_ratio(real, model, [o for o in q.ordered_options if o in options]) if q.ordinal else np.nan,
                **{f"real:{o}": real[o] for o in options},
                **{f"sim:{o}": model[o] for o in options},
            })
    return pd.DataFrame(rows)


def _shift_errors(table: pd.DataFrame, ind: Indicator) -> tuple[float, float]:
    """組間結構：各組相對全體的分布位移，模擬與真實的差距；以及「各組都用全體分布」的基準。"""
    errors, flat = [], []
    for q in ind.questions:
        if not q.primary:
            continue
        rows = table[table["question"] == q.key]
        base = rows[rows["group_type"] == TOTAL[0]]
        if base.empty:
            continue
        base = base.iloc[0]
        for _, row in rows[rows["group_type"] != TOTAL[0]].iterrows():
            d_real = np.array([row[f"real:{o}"] - base[f"real:{o}"] for o in q.ask_options])
            d_sim = np.array([row[f"sim:{o}"] - base[f"sim:{o}"] for o in q.ask_options])
            errors.append(0.5 * np.abs(d_sim - d_real).sum() / 100.0)
            flat.append(0.5 * np.abs(d_real).sum() / 100.0)
    return (float(np.mean(errors)), float(np.mean(flat))) if errors else (np.nan, np.nan)


def summarize(table: pd.DataFrame, ind: Indicator) -> dict[str, float]:
    """摘要分數。主分數只看 primary 題目；TVD 與結構誤差越小越好。"""
    primary = table[table["primary"]]
    total = primary[primary["group_type"] == TOTAL[0]]
    groups = primary[primary["group_type"] != TOTAL[0]]
    shift, shift_flat = _shift_errors(table, ind)
    secondary = table[(~table["primary"]) & (table["group_type"] == TOTAL[0])]

    def r(x: float, digits: int = 4) -> float | None:
        return None if pd.isna(x) else round(float(x), digits)

    return {
        "total_tvd": r(total["tvd"].mean()),
        "total_simbench": r(total["simbench"].mean(), 2),
        "group_tvd": r(groups["tvd"].mean()) if len(groups) else None,
        "group_shift_err": r(shift),
        "group_shift_err_flat_baseline": r(shift_flat),
        "eq_ratio": r((total["eq_sim"] / total["eq_real"]).mean(), 3),
        "sd_ratio": r(total["sd_ratio"].mean(), 3),
        "index_abs_gap": r((total["index_sim"] - total["index_real"]).abs().mean(), 2),
        "secondary_tvd": r(secondary["tvd"].mean()) if len(secondary) else None,
    }


def evaluate(run_dir: Path, personas: Mapping[str, Mapping[str, Any]], ind: Indicator, aggregation: str = "mean",
             temperature: float = 1.0) -> tuple[pd.DataFrame, dict]:
    answers = load_answers(run_dir, ind, aggregation, temperature=temperature)
    group_items = json.loads((run_dir / "run.json").read_text(encoding="utf-8")).get("group_items") if (run_dir / "run.json").exists() else None
    table = compare(simulated(answers, personas, ind, group_items), ind)
    return table, summarize(table, ind)

"""以人格為單位的（配對）bootstrap：估計摘要分數的不確定性，判斷兩組設定的差異是否大於雜訊。

同一批人格在兩組設定下都作答，所以重抽同一組人格比較差異（配對），比各自估計再相減精準得多。
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .indicators import TOTAL, Indicator


@dataclass
class RunMatrix:
    ids: list[str]
    probs: dict[str, np.ndarray]  # question → (n, k) 每位人格在 ask_options 上的機率
    labels: dict[str, np.ndarray]  # group_type → (n,) 組別標籤（不屬於任何組為 ""）


def run_matrix(run_dir: Path, ind: Indicator, personas: Mapping[str, Mapping[str, Any]]) -> RunMatrix:
    records = [json.loads(line) for line in (run_dir / "responses.jsonl").read_text(encoding="utf-8").splitlines()]
    records = [r for r in records if r["persona_id"] in personas]
    ids = [r["persona_id"] for r in records]
    probs = {}
    for q in ind.questions:
        matrix = np.zeros((len(records), len(q.ask_options)))
        for i, r in enumerate(records):
            answer = r["answer"][q.key]
            if isinstance(answer, str):
                matrix[i, q.ask_options.index(answer)] = 1.0
            else:
                row = np.array([max(float(answer.get(o, 0)), 0.0) for o in q.ask_options])
                matrix[i] = row / row.sum() if row.sum() > 0 else row
        probs[q.key] = matrix
    labels = {g.group_type: np.array([g.label_of(personas[pid]) or "" for pid in ids]) for g in ind.groups}
    return RunMatrix(ids, probs, labels)


def _real(ind: Indicator, q, gt: str, g: str) -> np.ndarray:
    raw = ind.targets[(q.key, gt, g)]
    vec = np.array([raw.get(o, 0.0) for o in q.ask_options])
    return vec / vec.sum()


def metrics(m: RunMatrix, ind: Indicator, weights: np.ndarray) -> dict[str, float]:
    """主分數（primary 題目）：全體 TVD 平均、組間位移誤差平均。weights 為每位人格的重抽次數。"""
    tvds, shifts = [], []
    for q in ind.questions:
        if not q.primary:
            continue
        p = m.probs[q.key]
        total = weights @ p / weights.sum()
        real_total = _real(ind, q, *TOTAL)
        tvds.append(0.5 * np.abs(total - real_total).sum())
        for g in ind.groups:
            for label in g.labels:
                mask = (m.labels[g.group_type] == label) * weights
                if mask.sum() == 0:
                    continue
                sim_g = mask @ p / mask.sum()
                real_g = _real(ind, q, g.group_type, label)
                shifts.append(0.5 * np.abs((sim_g - total) - (real_g - real_total)).sum())
    return {"total_tvd": float(np.mean(tvds)), "group_shift_err": float(np.mean(shifts)) if shifts else float("nan")}


def noise_floor(ind: Indicator, personas: Mapping[str, Mapping[str, Any]], sims: int = 200, seed: int = 0) -> float | None:
    """完美模擬器的組間位移誤差下限：真實分布不變，只考慮調查本身的抽樣雜訊（依 spec 的 n 與人格集的組別比例）。"""
    n_survey = ind.survey.get("n")
    if not n_survey or not ind.groups:
        return None
    people = [p for p in personas.values() if ind.eligible(p)]
    shares = {}
    for g in ind.groups:
        labels = [g.label_of(p) for p in people]
        for label in g.labels:
            shares[(g.group_type, label)] = sum(lab == label for lab in labels) / max(len(labels), 1)
    rng = np.random.default_rng(seed)
    floors = []
    for _ in range(sims):
        errors = []
        for q in ind.questions:
            if not q.primary:
                continue
            total = _real(ind, q, *TOTAL)
            noisy_total = rng.multinomial(int(n_survey), total) / int(n_survey)
            for (gt, label), share in shares.items():
                n_g = max(int(share * int(n_survey)), 1)
                true_g = _real(ind, q, gt, label)
                noisy_g = rng.multinomial(n_g, true_g) / n_g
                errors.append(0.5 * np.abs((true_g - total) - (noisy_g - noisy_total)).sum())
        floors.append(np.mean(errors))
    return float(np.mean(floors))


def paired_bootstrap(a: RunMatrix, b: RunMatrix, ind: Indicator, reps: int = 300, seed: int = 0) -> dict[str, dict[str, float]]:
    """回傳 b − a 的差異：點估計與 95% 區間；兩組只用共同的人格。"""
    common = sorted(set(a.ids) & set(b.ids))
    ia = np.array([a.ids.index(pid) for pid in common])
    ib = np.array([b.ids.index(pid) for pid in common])
    a = RunMatrix(common, {k: v[ia] for k, v in a.probs.items()}, {k: v[ia] for k, v in a.labels.items()})
    b = RunMatrix(common, {k: v[ib] for k, v in b.probs.items()}, {k: v[ib] for k, v in b.labels.items()})
    rng = np.random.default_rng(seed)
    ones = np.ones(len(common))
    point = {k: metrics(b, ind, ones)[k] - metrics(a, ind, ones)[k] for k in ("total_tvd", "group_shift_err")}
    draws: dict[str, list[float]] = {k: [] for k in point}
    for _ in range(reps):
        w = np.bincount(rng.integers(0, len(common), len(common)), minlength=len(common)).astype(float)
        ma, mb = metrics(a, ind, w), metrics(b, ind, w)
        for k in draws:
            draws[k].append(mb[k] - ma[k])
    return {
        k: {"delta": point[k], "lo": float(np.nanpercentile(v, 2.5)), "hi": float(np.nanpercentile(v, 97.5))}
        for k, v in draws.items()
    }

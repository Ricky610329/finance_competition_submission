"""行為經濟學現象的重製評估：比較模擬的效果量（例如兩個框架下選確定方案的比例差）與人類結果。

現象清單在 data/indicators/phenomena.yaml；每個實驗條件是一個標準指標。
同一批人格在每個條件各作答一次（每次呼叫獨立、沒有記憶），所以可以配對比較，效果量的區間用配對 bootstrap。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .bootstrap import RunMatrix
from .indicators import INDICATORS_DIR, Indicator

PHENOMENA = INDICATORS_DIR / "phenomena.yaml"


@dataclass(frozen=True)
class Phenomenon:
    id: str
    name: str
    bias: str
    conditions: tuple[str, ...]
    effect: dict[str, Any]
    human: dict[str, Any]
    notes: str


def load_phenomena(path: Path = PHENOMENA) -> list[Phenomenon]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    return [Phenomenon(p["id"], p.get("name", p["id"]), p.get("bias", ""), tuple(p["conditions"]), p["effect"],
                       p.get("human") or {}, p.get("notes", "")) for p in raw]


def _per_person(m: RunMatrix, ind: Indicator, effect: Mapping[str, Any]) -> dict[str, float]:
    """每位人格在某個條件下的效果貢獻：選某選項的機率，或有序選項的期望位置。"""
    q = next(q for q in ind.questions if q.key == effect["question"])
    probs = m.probs[q.key]
    if effect["type"] == "mean_diff":
        order = np.arange(len(q.ask_options))
        values = probs @ order
    else:
        values = probs[:, q.ask_options.index(effect["option"])]
    return dict(zip(m.ids, values))


def simulated_effect(phen: Phenomenon, mats: Mapping[str, RunMatrix], indicators: Mapping[str, Indicator],
                     reps: int = 1000, seed: int = 0) -> dict[str, float]:
    """回傳模擬效果量的點估計與 95% 區間（配對 bootstrap；share 類只用單一條件）。"""
    eff = phen.effect
    if eff["type"] == "share":
        a = _per_person(mats[eff["a"]], indicators[eff["a"]], eff)
        ids = sorted(a)
        diffs = np.array([a[i] for i in ids])
    else:
        a = _per_person(mats[eff["a"]], indicators[eff["a"]], eff)
        b = _per_person(mats[eff["b"]], indicators[eff["b"]], eff)
        ids = sorted(set(a) & set(b))
        diffs = np.array([b[i] - a[i] for i in ids])
    rng = np.random.default_rng(seed)
    boots = [diffs[rng.integers(0, len(diffs), len(diffs))].mean() for _ in range(reps)]
    return {"value": float(diffs.mean()), "lo": float(np.percentile(boots, 2.5)), "hi": float(np.percentile(boots, 97.5)),
            "n": len(ids)}


def verdict(sim: Mapping[str, float], human_value: float | None, kind: str = "share_diff") -> str:
    """差異型看方向是否一致、區間是否涵蓋人類值；比例型（share）直接比較比例水準。"""
    if human_value is None:
        return "—"
    if kind == "share":
        if sim["lo"] - 1e-9 <= human_value <= sim["hi"] + 1e-9:
            return "✓ 比例吻合"
        gap = 100 * (sim["value"] - human_value)
        return f"比例{'偏高' if gap > 0 else '偏低'} {abs(gap):.0f} 個百分點"
    if human_value == 0:
        return "人類無效果"
    same_sign = np.sign(sim["value"]) == np.sign(human_value) and not (sim["lo"] <= 0 <= sim["hi"])
    covers = sim["lo"] - 1e-9 <= human_value <= sim["hi"] + 1e-9
    if covers:
        return "✓ 方向與幅度都吻合"
    if same_sign:
        ratio = sim["value"] / human_value
        return f"方向吻合，幅度為人類的 {ratio:.1f} 倍"
    if sim["lo"] <= 0 <= sim["hi"]:
        return "✗ 模擬沒有出現效果"
    return "✗ 方向相反"

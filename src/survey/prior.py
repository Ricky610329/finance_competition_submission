"""先驗資訊（docs/events-prior.md）：把「上個月的結果」放進受訪者的提示。

- pop（P1，母體先驗）：上個月同一份調查、全體受訪者實際的回答比例（指標的 targets.csv，真實公布值）。
  換算成這次提供給受訪者的選項（ask_options）並重新加總為 100，和 survey.evaluate 計分用的分布一致。
- own（P2，自己的先驗）：同一位人格上個月的模擬回答。月份依序進行，第 t 個月用第 t−1 個月的輸出；
  最前面那個月（prior_seed）用沒有先驗的施測（P0）當種子。

只負責「上個月是哪個月、先驗的內容是什麼、上游是哪個 run」，不呼叫 API。
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .indicators import TOTAL, Indicator, load_indicator

if TYPE_CHECKING:  # 避免和 runner 循環匯入
    from .runner import RunConfig

PRIOR_KINDS = ("pop", "own")
_ID_SUFFIX = re.compile(r"(\d{4})_(\d{2})$")


def previous_period(period: str) -> str:
    """2026-05 → 2026-04；2026-01 → 2025-12。"""
    year, month = map(int, period.split("-"))
    year, month = (year - 1, 12) if month == 1 else (year, month - 1)
    return f"{year:04d}-{month:02d}"


def period_label(period: str) -> str:
    """2026-04 → 2026 年 4 月。"""
    return f"{period[:4]} 年 {int(period[5:])} 月"


def previous_indicator_id(ind: Indicator) -> str:
    """上個月的指標 id（指標 id 以 _YYYY_MM 結尾，且和 spec 的期間一致）。"""
    if len(ind.period) != 7:
        raise ValueError(f"先驗需要月份層級的指標期間，{ind.id} 是 {ind.period!r}")
    match = _ID_SUFFIX.search(ind.id)
    if not match or f"{match.group(1)}-{match.group(2)}" != ind.period:
        raise ValueError(f"{ind.id} 的 id 結尾和期間 {ind.period} 對不起來，無法推出上個月的指標")
    prev = previous_period(ind.period)
    return ind.id[: match.start()] + prev.replace("-", "_")


def _percent(value: float, digits: int) -> str:
    return f"{value:.{digits}f}%"


def population_prior_lines(ind: Indicator, prev: Indicator) -> list[dict[str, Any]]:
    """P1：上個月全體的真實分布，只留這次問的選項並重新加總為 100，小數一位。"""
    lines = []
    for q in ind.questions:
        raw = prev.targets.get((q.key, *TOTAL))
        if raw is None:
            raise ValueError(f"{prev.id} 沒有 {q.key} 的全體分布，無法當 {ind.id} 的先驗")
        kept = {o: raw.get(o, 0.0) for o in q.ask_options}
        total = sum(kept.values())
        if total <= 0:
            raise ValueError(f"{prev.id} {q.key}：這次提供的選項在上個月的分布裡都是 0")
        lines.append({"key": q.key, "parts": [f"{o} {_percent(100.0 * v / total, 1)}" for o, v in kept.items()]})
    return lines


def own_prior_lines(ind: Indicator, answer: Mapping[str, Any]) -> list[dict[str, Any]]:
    """P2：這位人格上個月的回答（各選項可能性）換算成整數百分比；0% 的選項不列。choice 作答的單選記為 100%。"""
    lines = []
    for q in ind.questions:
        a = answer[q.key]
        if isinstance(a, str):
            weights = {o: (1.0 if o == a else 0.0) for o in q.ask_options}
        else:
            weights = {o: max(float(a.get(o, 0)), 0.0) for o in q.ask_options}
        total = sum(weights.values())
        if total <= 0:
            raise ValueError(f"{ind.id} {q.key}：上個月的回答沒有任何正的可能性")
        parts = [f"{o} {_percent(100.0 * w / total, 0)}" for o, w in weights.items() if round(100.0 * w / total) > 0]
        lines.append({"key": q.key, "parts": parts})
    return lines


def population_prior(ind: Indicator, base_dir: Path | None = None) -> list[dict[str, Any]]:
    prev_id = previous_indicator_id(ind)
    prev = load_indicator(prev_id) if base_dir is None else load_indicator(prev_id, base_dir)
    if prev.period != previous_period(ind.period):
        raise ValueError(f"{prev_id} 的期間是 {prev.period}，不是 {previous_period(ind.period)}")
    return population_prior_lines(ind, prev)


def own_prior_source(config: "RunConfig") -> "RunConfig":
    """P2 的上游：上個月的 run。

    上個月就是種子月（prior_seed）時，上游是同一組設定、但沒有先驗的 run（P0）；其餘月份上游是上個月的 P2。
    """
    from dataclasses import replace

    if config.prior != "own":
        raise ValueError("只有 prior='own' 有上游 run")
    if not config.prior_seed:
        raise ValueError("prior='own' 需要 prior_seed（種子月的指標 id，例如 cci_2026_04）")
    ind = load_indicator(config.indicator)
    prev_id = previous_indicator_id(ind)
    if config.indicator == config.prior_seed:
        raise ValueError(f"{config.indicator} 是種子月，沒有 P2 的施測；它的輸出就是沒有先驗的 P0")
    if prev_id == config.prior_seed:
        return replace(config, indicator=prev_id, prior="", prior_seed="")
    return replace(config, indicator=prev_id)


def load_own_answers(run_dir: Path) -> dict[str, dict[str, Any]]:
    """上游 run 的 persona_id → 回答。run.json 不存在（沒施測完）就拋錯，不拿半套結果當先驗。"""
    if not (run_dir / "run.json").exists() or not (run_dir / "responses.jsonl").exists():
        raise FileNotFoundError(f"上游 run 還沒完成：{run_dir.name}；P2 必須依月份順序施測")
    rows = [json.loads(line) for line in (run_dir / "responses.jsonl").read_text(encoding="utf-8").splitlines() if line]
    return {r["persona_id"]: r["answer"] for r in rows}


def responses_digest(run_dir: Path) -> str:
    """上游 responses.jsonl 的 sha256 前 16 碼，記在下游 run.json 當出處。"""
    return hashlib.sha256((run_dir / "responses.jsonl").read_bytes()).hexdigest()[:16]

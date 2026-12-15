"""外部指標規格：data/indicators/<id>/spec.yaml（題目、選項、調查方式、組別對應）+ targets.csv（真實分布）。

targets.csv 欄位：question, group_type, group, option, pct；全體列為 group_type=total、group=總計。
組別對應把指標的組別標籤對到人格欄位：map（標籤 → 人格欄位值）或 bins（標籤 → 年齡區間）。
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
INDICATORS_DIR = ROOT / "data" / "indicators"
SCENARIOS_DIR = ROOT / "data" / "scenarios"
TOTAL = ("total", "總計")
MODES = ("phone", "face_to_face", "web", "mixed", "self_administered")


@dataclass(frozen=True)
class Question:
    key: str
    text: str
    options: tuple[str, ...]  # targets.csv 中的全部選項，依發布順序
    ask_options: tuple[str, ...]  # 實際提供給受訪者的選項（預設同 options）
    dont_know: tuple[str, ...] = ()
    ordinal: bool = False
    weights: tuple[float, ...] | None = None  # 官方計分權重（選填），與 options 對齊
    primary: bool = True  # 是否納入一般指標的主分數

    @property
    def ordered_options(self) -> list[str]:
        """算 SD 用的有序選項（排除「不知道」類）。"""
        return [o for o in self.options if o not in self.dont_know]

    def index(self, pcts: Mapping[str, float]) -> float:
        if self.weights is None:
            return math.nan
        return 100.0 + sum(w * pcts.get(o, 0.0) for o, w in zip(self.options, self.weights)) / 100.0


@dataclass(frozen=True)
class GroupDef:
    group_type: str
    field: str
    labels: dict[str, tuple] = field(default_factory=dict)  # 標籤 → 人格欄位值，或年齡 (low, high)
    is_bins: bool = False

    def label_of(self, persona: Mapping[str, Any]) -> str | None:
        value = persona.get(self.field)
        for label, spec in self.labels.items():
            if self.is_bins:
                if spec[0] <= value <= spec[1]:
                    return label
            elif value in spec:
                return label
        return None


@dataclass(frozen=True)
class Indicator:
    id: str
    title: str
    domain: str
    source: dict[str, Any]
    survey: dict[str, Any]
    questions: tuple[Question, ...]
    groups: tuple[GroupDef, ...]
    notes: str
    path: Path

    @property
    def mode(self) -> str:
        return self.survey.get("mode", "phone")

    @property
    def period(self) -> str:
        return str(self.survey.get("period", ""))

    def eligible(self, persona: Mapping[str, Any]) -> bool:
        age = persona["age"]
        if age < int(self.survey.get("age_min", 0)) or age > int(self.survey.get("age_max", 200)):
            return False
        filters = self.survey.get("population_filter") or {}
        return all(persona.get(k) in values for k, values in filters.items())

    @cached_property
    def targets(self) -> dict[tuple[str, str, str], dict[str, float]]:
        df = pd.read_csv(self.path / "targets.csv", dtype={"group": str})
        return {
            (q, gt, g): dict(zip(rows["option"], rows["pct"].astype(float)))
            for (q, gt, g), rows in df.groupby(["question", "group_type", "group"])
        }


def _question(raw: Mapping[str, Any]) -> Question:
    options = tuple(str(o) for o in raw["options"])
    weights = raw.get("weights")
    return Question(
        key=raw["key"],
        text=raw["text"],
        options=options,
        ask_options=tuple(str(o) for o in raw.get("ask_options") or options),
        dont_know=tuple(str(o) for o in raw.get("dont_know") or ()),
        ordinal=bool(raw.get("ordinal", False)),
        weights=tuple(float(w) for w in weights) if weights else None,
        primary=bool(raw.get("primary", True)),
    )


def _group(group_type: str, raw: Mapping[str, Any]) -> GroupDef:
    if "bins" in raw:
        labels = {str(k): (int(v[0]), int(v[1])) for k, v in raw["bins"].items()}
        return GroupDef(group_type, raw.get("field", "age"), labels, is_bins=True)
    labels = {str(k): tuple(v if isinstance(v, list) else [v]) for k, v in raw["map"].items()}
    return GroupDef(group_type, raw["field"], labels)


def _spec_dir(indicator_id: str, base_dir: Path) -> Path:
    """指標在 data/indicators/<id>/；情境的條件在 data/scenarios/<情境>/conditions/<id>/。"""
    path = base_dir / indicator_id
    if (path / "spec.yaml").exists() or base_dir != INDICATORS_DIR:
        return path
    hits = sorted(SCENARIOS_DIR.glob(f"*/conditions/{indicator_id}/spec.yaml"))
    return hits[0].parent if hits else path


def load_indicator(indicator_id: str, base_dir: Path = INDICATORS_DIR) -> Indicator:
    path = _spec_dir(indicator_id, base_dir)
    spec = yaml.safe_load((path / "spec.yaml").read_text(encoding="utf-8"))
    return Indicator(
        id=spec["id"],
        title=spec.get("title", spec["id"]),
        domain=spec.get("domain", "other"),
        source=spec.get("source") or {},
        survey=spec.get("survey") or {},
        questions=tuple(_question(q) for q in spec["questions"]),
        groups=tuple(_group(gt, raw) for gt, raw in (spec.get("groups") or {}).items()),
        notes=spec.get("notes", ""),
        path=path,
    )


PHENOMENON_DOMAIN = "behavioral_econ"


def list_indicators(base_dir: Path = INDICATORS_DIR, include_phenomena: bool = False) -> list[str]:
    """一般指標的 id；行為經濟學現象的實驗條件（domain behavioral_econ）預設排除，由 run_phenomena.py 處理。"""
    if not base_dir.exists():
        return []
    out = []
    for p in sorted(base_dir.iterdir()):
        if not (p / "spec.yaml").exists():
            continue
        if not include_phenomena and yaml.safe_load((p / "spec.yaml").read_text(encoding="utf-8")).get("domain") == PHENOMENON_DOMAIN:
            continue
        out.append(p.name)
    return out


def validate_indicator(ind: Indicator, tolerance: float = 0.5) -> list[str]:
    """檢查規格與目標分布：組別完整、選項完整、每列加總 100 ± tolerance。"""
    problems = []
    if ind.id != ind.path.name:
        problems.append(f"spec id {ind.id} 與資料夾名稱 {ind.path.name} 不符")
    if ind.mode not in MODES:
        problems.append(f"未知的調查方式 {ind.mode}")
    expected_groups = [TOTAL] + [(g.group_type, label) for g in ind.groups for label in g.labels]
    for q in ind.questions:
        if not set(q.ask_options) <= set(q.options):
            problems.append(f"{q.key}: ask_options 不在 options 內")
        if q.weights is not None and len(q.weights) != len(q.options):
            problems.append(f"{q.key}: weights 與 options 長度不同")
        for gt, g in expected_groups:
            dist = ind.targets.get((q.key, gt, g))
            if dist is None:
                problems.append(f"{q.key}: 缺少組別 {gt}/{g}")
                continue
            if set(dist) != set(q.options):
                problems.append(f"{q.key} {gt}/{g}: 選項不符 {sorted(set(dist) ^ set(q.options))}")
            if abs(sum(dist.values()) - 100.0) > tolerance:
                problems.append(f"{q.key} {gt}/{g}: 加總 {sum(dist.values()):.2f}")
    return problems

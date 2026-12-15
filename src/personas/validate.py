"""人格集的量化驗證：各邊際與兩兩聯合分布對官方母體的 TVD，以及類別值檢查。"""

from __future__ import annotations

import pandas as pd

from analysis.metrics import tvd

from .sampler import CCI_EDUCATION, age_range

MARGINAL_TVD_MAX = 0.02
PAIR_TVD_MAX = 0.05
MARGINALS = ("sex", "age5", "county", "marital", "education", "labor_status")
PAIRS = (("age5", "sex"), ("age5", "education"), ("sex", "education"), ("age5", "marital"))


def _key(row: tuple) -> str:
    return " | ".join(str(x) for x in row)


def target_population(joint: pd.DataFrame, labor: pd.DataFrame, min_age: int = 20) -> pd.DataFrame:
    """把官方表展開成含 labor_status 的母體格子（人數 × 勞動狀態比例）。"""
    pop = joint[joint["age5"].map(lambda a: age_range(a)[0] >= min_age)].copy()
    groups = sorted(labor["age_group"].unique(), key=lambda g: age_range(g)[0])

    def labor_group(age5: str) -> str:
        low = age_range(age5)[0]
        return next(g for g in groups if age_range(g)[0] <= low <= age_range(g)[1])

    pop["age_group"] = pop["age5"].map(labor_group)
    merged = pop.merge(labor[["sex", "age_group", "status", "share"]], on=["sex", "age_group"])
    merged["count"] = merged["count"] * merged["share"]
    return merged.rename(columns={"status": "labor_status"}).drop(columns=["share", "age_group"])


def _dist(frame: pd.DataFrame, columns: tuple[str, ...], weight: str | None) -> dict[str, float]:
    grouped = frame.groupby(list(columns))[weight].sum() if weight else frame.groupby(list(columns)).size()
    return {_key(k if isinstance(k, tuple) else (k,)): float(v) for k, v in grouped.items()}


def validate_personas(personas: pd.DataFrame, population: pd.DataFrame) -> dict:
    """回傳驗證報告；report["passed"] 為 False 時不可凍結。"""
    report: dict = {"thresholds": {"marginal_tvd_max": MARGINAL_TVD_MAX, "pair_tvd_max": PAIR_TVD_MAX}}
    report["marginals"] = {
        col: round(tvd(_dist(population, (col,), "count"), _dist(personas, (col,), None)), 5) for col in MARGINALS
    }
    report["pairs"] = {
        f"{a}×{b}": round(tvd(_dist(population, (a, b), "count"), _dist(personas, (a, b), None)), 5)
        for a, b in PAIRS
    }

    violations = []
    for col in MARGINALS:
        allowed = set(population[col].unique())
        bad = sorted(set(personas[col]) - allowed)
        if bad:
            violations.append(f"{col} 出現母體沒有的值：{bad}")
    bad_age = personas[[not (age_range(a5)[0] <= age <= age_range(a5)[1]) for a5, age in zip(personas["age5"], personas["age"])]]
    if len(bad_age):
        violations.append(f"{len(bad_age)} 筆 age 不在 age5 範圍內")
    if personas["cci_education"].isna().any():
        violations.append(f"教育程度無法對應 CCI 分組：{sorted(set(personas['education']) - set(CCI_EDUCATION))}")
    if personas["persona_id"].duplicated().any():
        violations.append("persona_id 重複")
    report["violations"] = violations

    report["passed"] = (
        all(v <= MARGINAL_TVD_MAX for v in report["marginals"].values())
        and all(v <= PAIR_TVD_MAX for v in report["pairs"].values())
        and not violations
    )
    report["n"] = int(len(personas))
    return report

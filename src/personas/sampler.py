"""依台灣官方邊際表抽出結構化人格（20 歲以上）。

1. 全國 sex × age5 × education × marital 的格子上做系統 PPS 抽樣：格子蛇形排序後累積人數、
   等距抽點，種子決定起點。
2. 指派縣市：機率依該格子在各縣市的人口，且各縣市不超過依人口分配的名額。
3. 在 5 歲組內依縣市 × 性別的單一年齡人數抽出年齡。
4. 依全國的 P(勞動狀態 | 性別, 年齡組) 分配勞動狀態（假設與縣市、婚姻、教育條件獨立）。
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

JOINT_COLUMNS = ["county", "sex", "age5", "marital", "education"]
# 系統抽樣的排序即隱含分層，越前面的變數控制得越準，所以 CCI 的切分維度放前面；
# 蛇形排序（每層方向交替）避免週期性偏差。縣市另外依名額指派
STRATA = ["sex", "age5", "education", "marital"]

# CCI 的人口切分
CCI_AGE_GROUPS = ("20-29", "30-39", "40-49", "50-59", "60+")
CCI_EDUCATION = {
    "國小畢以下": "國小及以下",
    "國中畢": "國初中",
    "高中畢": "高中高職",
    "專畢": "專科",
    "大畢": "大專及以上",
    "碩畢": "大專及以上",
    "博畢": "大專及以上",
}


@dataclass(frozen=True)
class SamplerConfig:
    n: int = 1000
    seed: int = 20261107
    min_age: int = 20

    def to_dict(self) -> dict:
        return asdict(self)


def age_range(label: str) -> tuple[int, int]:
    """'20-24' → (20, 24)；'100+' 或 '65歲以上' → (100, 200) / (65, 200)。"""
    numbers = [int(x) for x in re.findall(r"\d+", label)]
    if len(numbers) >= 2:
        return numbers[0], numbers[1]
    if len(numbers) == 1 and ("+" in label or "以上" in label):
        return numbers[0], 200
    raise ValueError(f"無法解析年齡組：{label!r}")


def cci_age_group(age: int) -> str:
    return "60+" if age >= 60 else f"{age // 10 * 10}-{age // 10 * 10 + 9}"


def _labor_group(age: int, groups: list[str]) -> str:
    for group in groups:
        low, high = age_range(group)
        if low <= age <= high:
            return group
    raise ValueError(f"年齡 {age} 不在勞動力年齡組內：{groups}")


def serpentine_order(frame: pd.DataFrame, keys: list[str]) -> np.ndarray:
    """多層蛇形排序：第 i 層在前一層的第奇數組內反向排列。回傳列的順序。"""
    columns: list[np.ndarray] = []
    rank = np.zeros(len(frame), dtype=int)
    for i, key in enumerate(keys):
        code = frame[key].astype("category").cat.codes.to_numpy().astype(int)
        if i > 0:
            code = np.where(rank % 2 == 0, code, code.max() - code)
        columns.append(code)
        order = np.lexsort(columns[::-1])
        stacked = np.stack([c[order] for c in columns], axis=1)
        changed = np.r_[True, (np.diff(stacked, axis=0) != 0).any(axis=1)]
        rank = np.empty(len(frame), dtype=int)
        rank[order] = np.cumsum(changed) - 1
    return np.lexsort(columns[::-1])


def allocate(shares: np.ndarray, m: int) -> np.ndarray:
    """最大餘數法：把 m 個名額依比例分給各類別。"""
    exact = shares / shares.sum() * m
    counts = np.floor(exact).astype(int)
    counts[np.argsort(-(exact - counts), kind="stable")[: m - counts.sum()]] += 1
    return counts


def systematic_pps(weights: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """系統 PPS：回傳 n 個被抽中的格子索引（大格子可被抽中多次）。"""
    cumulative = np.cumsum(weights, dtype=float)
    step = cumulative[-1] / n
    points = rng.uniform(0, step) + step * np.arange(n)
    return np.searchsorted(cumulative, points, side="right")


def sample_personas(
    joint: pd.DataFrame,
    single_age: pd.DataFrame,
    labor: pd.DataFrame,
    config: SamplerConfig = SamplerConfig(),
) -> pd.DataFrame:
    rng = np.random.default_rng(config.seed)
    cells = joint[joint["count"] > 0].copy()
    cells = cells[cells["age5"].map(lambda a: age_range(a)[0] >= config.min_age)]
    # 第一段：全國 sex × age5 × education × marital 格子上的系統 PPS
    national = cells.groupby(STRATA, as_index=False)["count"].sum()
    national = national.iloc[serpentine_order(national, STRATA)].reset_index(drop=True)
    picked = national.loc[systematic_pps(national["count"].to_numpy(), config.n, rng), STRATA].reset_index(drop=True)

    # 第二段：指派縣市。機率 ∝ 該格子在各縣市的人口，且不超過各縣市依人口分配的名額
    by_county = cells.groupby("county")["count"].sum().sort_index()
    counties = list(by_county.index)
    remaining = dict(zip(counties, allocate(by_county.to_numpy(dtype=float), config.n)))
    pop = cells.pivot_table(index=STRATA, columns="county", values="count", aggfunc="sum", fill_value=0)[counties]
    assigned = [""] * len(picked)
    for i in rng.permutation(len(picked)):
        weights = pop.loc[tuple(picked.loc[i, STRATA])].to_numpy(dtype=float)
        open_weights = weights * np.array([remaining[c] > 0 for c in counties])
        w = open_weights if open_weights.sum() > 0 else weights
        county = counties[int(rng.choice(len(counties), p=w / w.sum()))]
        remaining[county] -= 1
        assigned[i] = county
    picked["county"] = assigned

    ages_by_key = {
        key: (group["age"].to_numpy(), group["count"].to_numpy(dtype=float))
        for key, group in single_age.groupby(["county", "sex"])
    }
    ages = []
    for county, sex, age5 in picked[["county", "sex", "age5"]].itertuples(index=False):
        low, high = age_range(age5)
        values, weights = ages_by_key[(county, sex)]
        mask = (values >= low) & (values <= high)
        if weights[mask].sum() > 0:
            ages.append(int(rng.choice(values[mask], p=weights[mask] / weights[mask].sum())))
        else:
            ages.append(low)
    picked["age"] = ages

    # 勞動狀態：每個性別 × 年齡組內依比例分配名額，再隨機指派給組內的人
    groups = sorted(labor["age_group"].unique(), key=lambda g: age_range(g)[0])
    shares = {key: (g["status"].to_numpy(), g["share"].to_numpy(dtype=float)) for key, g in labor.groupby(["sex", "age_group"])}
    picked["labor_group"] = picked["age"].map(lambda a: _labor_group(a, groups))
    picked["labor_status"] = ""
    for key, index in sorted(picked.groupby(["sex", "labor_group"]).groups.items()):
        options, probs = shares[key]
        statuses = np.repeat(options, allocate(probs, len(index)))
        picked.loc[rng.permutation(np.asarray(index)), "labor_status"] = statuses

    picked["cci_age"] = picked["age"].map(cci_age_group)
    picked["cci_education"] = picked["education"].map(CCI_EDUCATION)

    # 打亂後編號：前 k 位就是隨機子樣本，方便試跑
    picked = picked.sample(frac=1.0, random_state=rng.integers(2**32)).reset_index(drop=True)
    picked.insert(0, "persona_id", [f"P{i:04d}" for i in range(1, len(picked) + 1)])
    columns = ["persona_id", "sex", "age", "age5", "cci_age", "county", "marital", "education", "cci_education", "labor_status"]
    return picked[columns]

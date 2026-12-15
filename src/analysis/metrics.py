"""分布比較指標：模擬分布與真實調查分布的差距，以及離散度（同質化檢查）。

分布一律用 {選項: 比例或次數} 表示，函式內部會正規化成機率。
有序指標（Wasserstein-1、SD）需要另外給選項順序。
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence

Dist = Mapping[str, float]


def normalize(dist: Dist) -> dict[str, float]:
    total = sum(dist.values())
    if total <= 0:
        raise ValueError("分布總和必須大於 0")
    return {k: v / total for k, v in dist.items()}


def counts(values: Iterable[str], options: Sequence[str] | None = None) -> dict[str, float]:
    """把一串答案數成次數分布；給 options 時，沒出現的選項補 0。"""
    out: dict[str, float] = {o: 0.0 for o in options} if options else {}
    for v in values:
        out[v] = out.get(v, 0.0) + 1.0
    return out


def _aligned(p: Dist, q: Dist) -> tuple[list[float], list[float]]:
    p, q = normalize(p), normalize(q)
    keys = sorted(set(p) | set(q))
    return [p.get(k, 0.0) for k in keys], [q.get(k, 0.0) for k in keys]


def tvd(p: Dist, q: Dist) -> float:
    """總變異距離 ½Σ|p−q|，0 到 1。"""
    a, b = _aligned(p, q)
    return 0.5 * sum(abs(x - y) for x, y in zip(a, b))


def js_divergence(p: Dist, q: Dist) -> float:
    """Jensen-Shannon 散度（以 2 為底），0 到 1。"""
    a, b = _aligned(p, q)
    m = [(x + y) / 2 for x, y in zip(a, b)]

    def kl(u: list[float], v: list[float]) -> float:
        return sum(x * math.log2(x / y) for x, y in zip(u, v) if x > 0)

    return 0.5 * kl(a, m) + 0.5 * kl(b, m)


def wasserstein1(p: Dist, q: Dist, order: Sequence[str]) -> float:
    """有序選項的 Wasserstein-1 距離，單位是「相鄰選項的間距」。"""
    p, q = normalize(p), normalize(q)
    distance, cdf_p, cdf_q = 0.0, 0.0, 0.0
    for option in order[:-1]:
        cdf_p += p.get(option, 0.0)
        cdf_q += q.get(option, 0.0)
        distance += abs(cdf_p - cdf_q)
    return distance


def simbench_score(real: Dist, sim: Dist, options: Sequence[str]) -> float:
    """SimBench 分數 100 × (1 − TVD(P,Q) / TVD(P,U))，U 為選項上的均勻分布。

    100 = 完全吻合，0 = 和亂猜一樣，負值 = 比亂猜還差。
    """
    uniform = {o: 1.0 for o in options}
    baseline = tvd(real, uniform)
    if baseline == 0:
        return math.nan
    return 100.0 * (1.0 - tvd(real, sim) / baseline)


def effective_options(dist: Dist) -> float:
    """有效選項數 Eq = 1/Σp²；所有人都選同一項時為 1。"""
    return 1.0 / sum(x * x for x in normalize(dist).values())


def ordinal_sd(dist: Dist, order: Sequence[str]) -> float:
    """把有序選項編成 0, 1, 2, … 後的標準差；不在 order 內的選項（例如「不知道」）不計。"""
    p = {o: dist.get(o, 0.0) for o in order}
    if sum(p.values()) <= 0:
        return math.nan
    p = normalize(p)
    mean = sum(i * p[o] for i, o in enumerate(order))
    return math.sqrt(sum((i - mean) ** 2 * p[o] for i, o in enumerate(order)))


def sd_ratio(real: Dist, sim: Dist, order: Sequence[str]) -> float:
    """模擬分布 SD ÷ 真實分布 SD；遠小於 1 代表模擬結果過度集中（同質化）。"""
    base = ordinal_sd(real, order)
    return math.nan if base == 0 else ordinal_sd(sim, order) / base

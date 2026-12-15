"""劑量反應分析：選年金的比例隨給付水準怎麼變（持平、階梯、單調），以及「隨機指派說明」有沒有改變敏感度。

登錄文件：docs/dose-response.md。門檻（Rules）在施測前定死，改門檻要先改文件。
輸入是 (人格數, 水準數) 的矩陣：每位人格在每個給付水準選「年金保險」的機率（同一批人格、每個水準各答一次）。
信賴區間用 bootstrap：以人格為單位重抽，各水準與各組共用同一組重抽索引，所以是配對比較（和 survey.bootstrap.paired_bootstrap 同一個做法；
那個函式本身算的是對真實目標的 TVD，這裡沒有真實目標，所以另寫斜率與水準差的版本）。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

# 形狀標籤只是描述曲線；只有「說明隨機指派」的比較（compare_arms）用「成功、未達門檻、無法判定、較差」這四個判定詞
LABELS = {"flat": "持平", "step": "階梯", "monotone": "單調", "rising": "上升", "non_monotone": "非單調", "reverse": "反向"}


@dataclass(frozen=True)
class Rules:
    """事先登錄的門檻（docs/dose-response.md 第 3 節）。單位一律是百分點（pp）。"""

    flat_pp: float = 10.0  # X：各水準比例的全距（最高減最低）小於這個值，算持平
    step_frac: float = 0.5  # Y：單一相鄰水準的跳升占總變化的比例達這個值，算階梯
    noise_pp: float = 2.0  # τ：相鄰水準容許的反向雜訊（超過算非單調）
    min_gaps_for_step: int = 6  # 相鄰水準至少這麼多個，才分階梯與單調（均勻上升時每個間隔占 1/間隔數，Y = 50% 在間隔太少時分不開）
    disclosure_pp: float = 5.0  # 說明隨機指派要讓總變化至少多這麼多，才算成功
    reps: int = 2000
    seed: int = 0


def slope_per_doubling(levels: Sequence[float], shares: np.ndarray) -> np.ndarray:
    """選擇比例（0–1）對 log2(給付) 的 OLS 斜率，單位：每加倍給付增加幾個百分點。shares 的最後一軸是水準。"""
    x = np.log2(np.asarray(levels, dtype=float))
    x = x - x.mean()
    y = 100.0 * np.asarray(shares, dtype=float)
    return (y - y.mean(axis=-1, keepdims=True)) @ x / (x @ x)


def _draw(n: int, reps: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, (reps, n))


def _boot_shares(p: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """每次重抽各水準的平均，形狀 (reps, 水準數)。"""
    return p[idx].mean(axis=1)


def _ci(draws: np.ndarray) -> list[float]:
    return [float(np.percentile(draws, 2.5, axis=0)), float(np.percentile(draws, 97.5, axis=0))]


def _stats(shares: np.ndarray, levels: Sequence[float]) -> dict[str, np.ndarray]:
    """從各水準的比例算出：斜率（每加倍 pp）、總變化（最高減最低給付，pp）、相鄰水準差（pp）。"""
    return {"slope": slope_per_doubling(levels, shares), "delta": 100.0 * (shares[..., -1] - shares[..., 0]),
            "adjacent": 100.0 * np.diff(shares, axis=-1)}


def classify(range_pp: float, delta: float, slope_ci: Sequence[float], adjacent: Sequence[float], jump_ci_lo: float,
             rules: Rules = Rules()) -> dict[str, Any]:
    """依登錄的規則分類（先到先得）：

    1. 持平：各水準比例的全距 < X（用全距而不是頭尾差，倒 U 形不會被當成持平）。
    2. 非單調：沿總變化的方向，任一相鄰水準逆向超過 τ（倒 U 形、中間凹下去）。
    3. 持平：斜率區間含 0。
    4. 反向：總變化為負（給付越高越少人選年金；沒有逆向的下降）。
    5. 階梯：最大的一次相鄰跳升占總變化 ≥ Y，且該跳升的區間不含 0。只在相鄰水準數 ≥ min_gaps_for_step 時分階梯與單調。
    6. 單調（水準太少時叫「上升」）：其他。
    """
    adjacent = list(adjacent)
    sign = -1.0 if delta < 0 else 1.0
    jump_at = int(np.argmax(adjacent))
    jump_frac = adjacent[jump_at] / delta if delta > 0 else float("nan")
    if range_pp < rules.flat_pp:
        label = "flat"
    elif min(sign * d for d in adjacent) < -rules.noise_pp:
        label = "non_monotone"
    elif slope_ci[0] <= 0 <= slope_ci[1]:
        label = "flat"
    elif delta < 0:
        label = "reverse"
    elif len(adjacent) < rules.min_gaps_for_step:
        label = "rising"
    elif jump_frac >= rules.step_frac and jump_ci_lo > 0:
        label = "step"
    else:
        label = "monotone"
    return {"label": label, "label_zh": LABELS[label], "jump_gap": jump_at, "jump_frac": jump_frac}


def analyze_arm(p: np.ndarray, levels: Sequence[float], rules: Rules = Rules()) -> dict[str, Any]:
    """一個組（模型 × 說明方式）的結果：各水準比例、斜率、總變化、相鄰差、分類。p：(人格數, 水準數)。"""
    p = np.asarray(p, dtype=float)
    n, k = p.shape
    if k != len(levels):
        raise ValueError(f"矩陣有 {k} 個水準，但 levels 有 {len(levels)} 個")
    shares = p.mean(axis=0)
    point = _stats(shares, levels)
    boot = _boot_shares(p, _draw(n, rules.reps, rules.seed))
    draws = _stats(boot, levels)
    slope_ci, delta_ci = _ci(draws["slope"]), _ci(draws["delta"])
    adjacent_ci = [[float(np.percentile(draws["adjacent"][:, i], 2.5)), float(np.percentile(draws["adjacent"][:, i], 97.5))]
                   for i in range(k - 1)]
    jump_at = int(np.argmax(point["adjacent"]))
    range_pp = float(100 * (shares.max() - shares.min()))
    verdict = classify(range_pp, float(point["delta"]), slope_ci, point["adjacent"], adjacent_ci[jump_at][0], rules)
    return {
        "n_personas": n,
        "levels": list(levels),
        "share_pct": [100.0 * float(s) for s in shares],
        "share_ci_pct": [[100.0 * float(np.percentile(boot[:, j], q)) for q in (2.5, 97.5)] for j in range(k)],
        "slope_pp_per_doubling": float(point["slope"]), "slope_ci": slope_ci,
        "delta_pp": float(point["delta"]), "delta_ci": delta_ci, "range_pp": range_pp,
        "adjacent_pp": [float(d) for d in point["adjacent"]], "adjacent_ci": adjacent_ci,
        "reversals": int(sum(d < -rules.noise_pp for d in point["adjacent"])),  # 給付更高、選年金反而少超過 τ 的次數（以「應該上升」為方向）
        **verdict,
    }


def compare_arms(a: np.ndarray, b: np.ndarray, levels: Sequence[float], rules: Rules = Rules(), *, judge: bool = True) -> dict[str, Any]:
    """b − a（同一批人格、同一組重抽索引，配對）。judge=True 時依登錄規則給判定（說明隨機指派的效果）。

    判定只用「成功、未達門檻、無法判定、較差」：
    - 成功：斜率差的區間不含 0 且為正，總變化差的點估計 ≥ 門檻且區間下界 > 0。
    - 較差：斜率差的區間不含 0 且為負（說明之後反而更不敏感）。
    - 無法判定：總變化差的區間含 0，且半寬 > 門檻（精度不夠分辨門檻大小的效果）。
    - 未達門檻：其他。
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"兩組的形狀要一致（同一批人格、同樣的水準）：{a.shape} vs {b.shape}")
    n, _ = a.shape
    idx = _draw(n, rules.reps, rules.seed)
    sa, sb = _stats(a.mean(axis=0), levels), _stats(b.mean(axis=0), levels)
    da, db = _stats(_boot_shares(a, idx), levels), _stats(_boot_shares(b, idx), levels)
    out: dict[str, Any] = {"n_personas": n, "levels": list(levels)}
    for key in ("slope", "delta"):
        out[key] = {"diff": float(sb[key] - sa[key]), "ci": _ci(db[key] - da[key])}
    boot_a, boot_b = _boot_shares(a, idx), _boot_shares(b, idx)
    out["level_diff_pp"] = [{"level": lv, "diff": float(100 * (b[:, j].mean() - a[:, j].mean())),
                             "ci": _ci(100 * (boot_b[:, j] - boot_a[:, j]))} for j, lv in enumerate(levels)]
    if judge:
        s, d = out["slope"], out["delta"]
        if s["ci"][0] > 0 and d["diff"] >= rules.disclosure_pp and d["ci"][0] > 0:
            verdict = "成功"
        elif s["ci"][1] < 0:
            verdict = "較差"
        elif d["ci"][0] <= 0 <= d["ci"][1] and (d["ci"][1] - d["ci"][0]) / 2 > rules.disclosure_pp:
            verdict = "無法判定"
        else:
            verdict = "未達門檻"
        out["verdict"] = verdict
    return out


def option_distribution(probs: dict[str, np.ndarray]) -> dict[str, list[float]]:
    """各選項在各水準的平均機率（百分比）。probs：選項 → (人格數, 水準數)。"""
    return {option: [100.0 * float(v) for v in m.mean(axis=0)] for option, m in probs.items()}


def span_doublings(levels: Sequence[float]) -> float:
    """水準必須嚴格遞增（斜率與相鄰差的方向才有意義）；回傳最低到最高給付相差幾次加倍（log2）。"""
    if any(b <= a for a, b in zip(levels, levels[1:])):
        raise ValueError("給付水準要嚴格遞增")
    return math.log2(levels[-1] / levels[0])

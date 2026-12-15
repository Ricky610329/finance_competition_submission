"""問卷式模擬的基準與等效樣本數（事先登錄，見 docs/survey-baselines.md）。不呼叫 API，只讀已完成的 run。

G3：依真實分布的正規化熵分三層，每層報告模擬的平均絕對誤差、TVD、均勻基準與技巧（1 − TVD_模擬 / TVD_均勻）；
    CCI 的「上一波」基準（真實 t−1 月預測 t 月）。
X3：每個題組的模擬 TVD，相當於多少位真人的簡單隨機抽樣（等效樣本數 n*）；人格抽樣雜訊（偏誤還是變異）。

uv run python scripts/experiments/survey_baselines.py --dry-run   # 只列清單與檢查，不算任何統計量
uv run python scripts/experiments/survey_baselines.py             # 第二階段：計算並寫入 docs/experiments/survey_baselines.json

安全規則：
- 沒有 import 也沒有呼叫 survey.runner.run；每個 run 都要「現在的程式碼會直接沿用」（run.json 與 responses.jsonl 都在、
  prompt 摘要與模型設定一致），否則整支程式在算任何東西之前就結束。
- 鎖定的 2023 年 CCI 序列不碰（斷言）。
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from scipy.special import gammaln
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "src", ROOT / "scripts", ROOT / "scripts" / "experiments"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from accuracy_promise import GROUPS  # noqa: E402  領域 → 大類（金融／生活與社會／政治），沿用專案現行分類
from compare_real_sim import _role, library_indicators  # noqa: E402
from personas.store import active_set_id, load_persona_set  # noqa: E402
from survey.bootstrap import RunMatrix, paired_bootstrap, run_matrix  # noqa: E402
from survey.evaluate import _offered, evaluate  # noqa: E402
from survey.indicators import INDICATORS_DIR, TOTAL, Indicator, load_indicator  # noqa: E402
from survey.routing import config_for  # noqa: E402
from survey.runner import OUTPUTS, build_items, check_reusable  # noqa: E402
from uniform_baseline import indicator_ids  # noqa: E402

OUT = ROOT / "docs" / "experiments" / "survey_baselines.json"

# ---- 事先登錄的常數（改動要在 docs/survey-baselines.md 記錄）-------------------------------------
SEED = 20261203
N_PERSONAS = 300
B_FAMILY = 5000  # 以題組家族為單位的 bootstrap 次數
B_PERSONA = 1000  # 人格 bootstrap 次數（人格抽樣雜訊）
B_PREV = 5000  # 上一波基準：人格配對 bootstrap 次數（合併三個月）
B_PREV_MONTH = 1000  # 上一波基準：逐月用 survey.bootstrap.paired_bootstrap 的次數
B_CURVE = 300  # 子樣本曲線每個比例的抽樣次數
CURVE_FRACTIONS = (0.125, 0.25, 0.5)
MC_REPS = 4000  # n* 蒙地卡羅：每個 n 的重複次數
N_MIN, N_MAX = 1, 1_000_000  # n* 搜尋範圍；超出範圍的記為「被截斷」
N_THRESHOLD = 300  # 「模擬值多少位真人」的門檻（人格數），理由見登錄文件
N_REFERENCES = (100, 300, 1000)
BIAS_RATIO = 0.25  # 人格雜訊下限 / 模擬 TVD 低於這個比例，才算「誤差主要是偏誤」
BIAS_MIN_SHARE = 21  # 26 個題組中至少 21 個
EXPECTED = {"items": 26, "options": 239, "sim_mae_pp": 6.4, "uniform_mae_pp": 15.5}  # 總表與 uniform_baseline 的既有數字
STRATA = ("low", "mid", "high")
STRATUM_LABEL = {"low": "低熵（共識）", "mid": "中熵", "high": "高熵（有爭議）"}
CCI_2026 = [f"cci_2026_{m:02d}" for m in range(4, 11)]
LOCKED_PATTERN = re.compile(r"^cci_2023_\d{2}$")  # 鎖定的 2023 年序列（docs/lived-experience.md、docs/design-patterns.md C8）
CCI_PATTERN = re.compile(r"^cci_(\d{4})_(\d{2})$")


# =====================================================================================
# 純函式：熵、TVD、技巧、分層、等效樣本數（有單元測試，tests/test_survey_baselines.py）
# =====================================================================================

def family(ind_id: str) -> str:
    """CCI 各月算同一個家族（同 accuracy_promise.family）；其他各自一個。"""
    return "cci" if ind_id.startswith("cci_") else ind_id


def as_prob(values: Sequence[float]) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    if (v < 0).any() or v.sum() <= 0:
        raise ValueError("分布需要非負且總和大於 0")
    return v / v.sum()


def norm_entropy(values: Sequence[float]) -> float:
    """正規化熵 H / log k，k 是選項數（含機率為 0 的選項）；k < 2 回傳 nan。均勻為 1，全部集中在一項為 0。"""
    p = as_prob(values)
    if len(p) < 2:
        return math.nan
    nz = p[p > 0]
    return float(-(nz * np.log(nz)).sum() / math.log(len(p)))


def tvd_p(p: Sequence[float], q: Sequence[float]) -> float:
    return float(0.5 * np.abs(as_prob(p) - as_prob(q)).sum())


def uniform_tvd(p: Sequence[float]) -> float:
    return tvd_p(p, np.ones(len(p)))


def skill(tvd_sim: float, tvd_uniform: float) -> float:
    """SimBench 風格的技巧 1 − TVD_模擬 / TVD_均勻。均勻基準為 0（真實分布就是均勻）時不定義，回傳 nan。"""
    return math.nan if tvd_uniform <= 1e-12 else 1.0 - tvd_sim / tvd_uniform


def ratio_skill(tvd_sims: Sequence[float], tvd_uniforms: Sequence[float]) -> float:
    """平均的比值版本 1 − mean(TVD_模擬) / mean(TVD_均勻)：不會因單一接近均勻的題組而爆掉。主要指標。"""
    return skill(float(np.mean(tvd_sims)), float(np.mean(tvd_uniforms)))


def assign_tertiles(entropies: dict[str, float]) -> dict[str, str]:
    """依熵由小到大排序（同熵依 id 排序），低／中／高三層人數盡量相等，多出來的先給低、再給中（26 → 9／9／8）。"""
    order = sorted(entropies, key=lambda k: (entropies[k], k))
    n = len(order)
    base, extra = divmod(n, 3)
    sizes = [base + (extra > 0), base + (extra > 1), base]
    labels: dict[str, str] = {}
    start = 0
    for name, size in zip(STRATA, sizes):
        for k in order[start:start + size]:
            labels[k] = name
        start += size
    return labels


def question_record(key: str, real_pct: Sequence[float], sim_pct: Sequence[float]) -> dict:
    """一個主要題目（全體受訪者、只算實際提供的選項）。real_pct、sim_pct 單位是百分比，各自加總 100。"""
    real, sim = as_prob(real_pct), as_prob(sim_pct)
    k = len(real)
    return {
        "key": key, "k": k,
        "entropy_real": norm_entropy(real), "entropy_sim": norm_entropy(sim),
        "tvd_sim": tvd_p(real, sim), "tvd_uniform": uniform_tvd(real),
        "tvd_sim_to_uniform": uniform_tvd(sim),  # 模擬離均勻多遠（對照真實離均勻多遠）
        "abs_err_sum_pp": float(np.abs(100 * (sim - real)).sum()),
        "uniform_abs_err_sum_pp": float(np.abs(100 * (1.0 / k - real)).sum()),
    }


def item_summary(questions: list[dict]) -> dict:
    """題組 = 主要題目的平均（與 total_tvd 同定義）；選項層級的誤差用總和與選項數保留，之後可以合併。"""
    mean = lambda f: float(np.mean([q[f] for q in questions]))  # noqa: E731
    out = {
        "n_questions": len(questions), "n_options": int(sum(q["k"] for q in questions)),
        "entropy": mean("entropy_real"), "entropy_sim": mean("entropy_sim"),
        "tvd_sim": mean("tvd_sim"), "tvd_uniform": mean("tvd_uniform"), "tvd_sim_to_uniform": mean("tvd_sim_to_uniform"),
        "abs_err_sum_pp": float(sum(q["abs_err_sum_pp"] for q in questions)),
        "uniform_abs_err_sum_pp": float(sum(q["uniform_abs_err_sum_pp"] for q in questions)),
    }
    out["skill"] = skill(out["tvd_sim"], out["tvd_uniform"])
    return out


def stratum_stats(items: list[dict]) -> dict:
    """一層（或全部）題組的彙總：選項層級 MAE 合併、題組層級 TVD 平均、技巧（比值版為主）。"""
    options = sum(i["n_options"] for i in items)
    mae_sim = sum(i["abs_err_sum_pp"] for i in items) / options
    mae_uni = sum(i["uniform_abs_err_sum_pp"] for i in items) / options
    tvd_sim = float(np.mean([i["tvd_sim"] for i in items]))
    tvd_uni = float(np.mean([i["tvd_uniform"] for i in items]))
    per_item = [i["skill"] for i in items if not math.isnan(i["skill"])]
    return {
        "item_sets": len(items), "options": options,
        "mae_sim_pp": mae_sim, "mae_uniform_pp": mae_uni, "skill_mae": 1.0 - mae_sim / mae_uni,
        "tvd_sim": tvd_sim, "tvd_uniform": tvd_uni, "skill_ratio": skill(tvd_sim, tvd_uni),
        "skill_item_mean": float(np.mean(per_item)) if per_item else math.nan,
        "entropy_real": float(np.mean([i["entropy"] for i in items])),
        "entropy_sim": float(np.mean([i["entropy_sim"] for i in items])),
        "tvd_real_to_uniform": tvd_uni,
        "tvd_sim_to_uniform": float(np.mean([i["tvd_sim_to_uniform"] for i in items])),
    }


def cluster_bootstrap(families: Sequence[str], stat: Callable[[np.ndarray], float], reps: int, seed: int) -> dict:
    """以家族為單位重抽（有放回），stat 吃被抽中的列索引。stat 回傳 nan 的抽樣略過（例如某一層被抽空）。"""
    fams = sorted(set(families))
    members = {f: np.array([i for i, x in enumerate(families) if x == f]) for f in fams}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(reps):
        pick = rng.integers(0, len(fams), len(fams))
        value = stat(np.concatenate([members[fams[j]] for j in pick]))
        if np.isfinite(value):
            draws.append(value)
    point = stat(np.arange(len(families)))
    lo, hi = (float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))) if draws else (math.nan, math.nan)
    return {"point": float(point), "lo": lo, "hi": hi, "valid_draws": len(draws), "reps": reps}


def _binom_mad(n: int, p: float) -> float:
    """二項分布 Bin(n, p) 的平均絕對離差 E|X − np|（de Moivre 公式，在對數空間算）。"""
    if p <= 0.0 or p >= 1.0:
        return 0.0
    m = math.floor(n * p)
    if m + 1 > n:
        return 0.0
    log_c = gammaln(n + 1) - gammaln(m + 2) - gammaln(n - m)  # log C(n, m+1)
    return float(2.0 * (m + 1) * math.exp(log_c + (m + 1) * math.log(p) + (n - m) * math.log1p(-p)))


def expected_tvd_exact(p: Sequence[float], n: int) -> float:
    """n 位真人簡單隨機抽樣（多項分布）的期望 TVD：½ Σ E|X_i − n p_i| / n。精確值，供檢查蒙地卡羅。"""
    p = as_prob(p)
    return float(0.5 * sum(_binom_mad(n, float(x)) for x in p) / n)


def expected_tvd_mc(p: Sequence[float], n: int, reps: int, rng: np.random.Generator) -> float:
    p = as_prob(p)
    counts = rng.multinomial(n, p, size=reps)
    return float((0.5 * np.abs(counts / n - p).sum(axis=1)).mean())


def item_expected_tvd(ps: Sequence[Sequence[float]], n: int, reps: int, seed: int) -> float:
    """題組層級：各主要題目的期望 TVD 取平均（和題組 TVD 同定義）。每次呼叫都用同一個種子（共用亂數，讓 n 之間的比較穩定）。"""
    rng = np.random.default_rng(seed)
    return float(np.mean([expected_tvd_mc(p, n, reps, rng) for p in ps]))


def equivalent_n(ps: Sequence[Sequence[float]], target_tvd: float, reps: int = MC_REPS, seed: int = SEED,
                 n_min: int = N_MIN, n_max: int = N_MAX) -> dict:
    """找最小的 n，使 n 位真人簡單隨機抽樣的期望 TVD ≤ 模擬 TVD（對整數 n 二分搜尋）。

    censored：'lower' = 模擬比 n_min 位真人還差（n* < n_min）；'upper' = 模擬比 n_max 位真人還準（n* > n_max）。
    被截斷時 n_star 記為邊界值。
    """
    f = lambda n: item_expected_tvd(ps, n, reps, seed)  # noqa: E731
    if f(n_min) <= target_tvd:
        return {"n_star": n_min, "censored": "lower" if f(n_min) < target_tvd else None, "expected_tvd_at_n": f(n_min)}
    if f(n_max) > target_tvd:
        return {"n_star": n_max, "censored": "upper", "expected_tvd_at_n": f(n_max)}
    lo, hi = n_min, n_max  # f(lo) > target >= f(hi)
    while hi - lo > 1:
        mid = int(round(math.sqrt(lo * hi))) if hi > 2 * lo else (lo + hi) // 2
        mid = min(max(mid, lo + 1), hi - 1)
        if f(mid) > target_tvd:
            lo = mid
        else:
            hi = mid
    return {"n_star": hi, "censored": None, "expected_tvd_at_n": f(hi)}


def _tvd_weighted(p: np.ndarray, weights: np.ndarray, real: np.ndarray) -> float:
    return float(0.5 * np.abs(weights @ p / weights.sum() - real).sum())


def persona_noise(probs: dict[str, np.ndarray], reals: dict[str, np.ndarray], reps: int, seed: int,
                  fractions: Sequence[float] = CURVE_FRACTIONS, curve_reps: int = B_CURVE) -> dict:
    """人格抽樣雜訊。probs：題目 → (人數, 選項數) 每位人格的選項可能性；reals：題目 → 真實分布（機率）。

    - boot：重抽人格（有放回、所有題目共用同一組權重）後的題組 TVD 分布。
    - floor：重抽後的模擬分布與完整模擬分布的 TVD（題組平均）的平均 = 只由人格抽樣造成的差距。
    - curve：只用一部分人格（不放回）時的平均題組 TVD，看誤差會不會隨人格數下降。
    """
    keys = list(probs)
    n = next(iter(probs.values())).shape[0]
    full = {k: probs[k].mean(axis=0) for k in keys}
    point = float(np.mean([0.5 * np.abs(full[k] - reals[k]).sum() for k in keys]))
    rng = np.random.default_rng(seed)
    boot, floor = [], []
    for _ in range(reps):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        sims = {k: w @ probs[k] / w.sum() for k in keys}
        boot.append(np.mean([0.5 * np.abs(sims[k] - reals[k]).sum() for k in keys]))
        floor.append(np.mean([0.5 * np.abs(sims[k] - full[k]).sum() for k in keys]))
    curve = {}
    for frac in fractions:
        m = max(int(round(frac * n)), 1)
        vals = []
        for _ in range(curve_reps):
            w = np.zeros(n)
            w[rng.choice(n, m, replace=False)] = 1.0
            vals.append(np.mean([_tvd_weighted(probs[k], w, reals[k]) for k in keys]))
        curve[f"{frac:g}"] = {"personas": m, "tvd_mean": float(np.mean(vals))}
    curve["1"] = {"personas": n, "tvd_mean": point}
    return {
        "personas": n, "tvd_sim": point,
        "boot_mean": float(np.mean(boot)), "boot_sd": float(np.std(boot, ddof=1)),
        "boot_lo": float(np.percentile(boot, 2.5)), "boot_hi": float(np.percentile(boot, 97.5)),
        "floor": float(np.mean(floor)), "floor_ratio": float(np.mean(floor) / point) if point > 0 else math.nan,
        "curve": curve,
    }


# ---- 結果 → 事先登錄的判定句 ---------------------------------------------------------------

def verdict_g3_skill(skill_gap: dict, tvd_gap: dict, strata_skill: dict[str, float]) -> dict:
    """skill_gap：技巧（低熵 − 高熵）的點估計與區間；tvd_gap：TVD_模擬（高熵 − 低熵）；strata_skill：各層比值版技巧。"""
    low, mid, high = (strata_skill[s] for s in STRATA)
    falls = skill_gap["lo"] > 0 and low > mid > high
    rises = skill_gap["hi"] < 0 and low < mid < high
    tvd_rises = tvd_gap["lo"] > 0
    if falls and tvd_rises:
        code, text = "S1a", "技巧隨熵下降，模擬 TVD 也隨熵上升：題目越有爭議模擬越難抓準，方向與 SimBench 一致"
    elif falls:
        code, text = "S1b", "技巧隨熵下降，但模擬 TVD 沒有顯著上升：下降主要來自均勻基準隨熵縮小（機械效應），不能說模擬在爭議題上變差"
    elif rises:
        code, text = "S1c", "技巧隨熵上升，與 SimBench 的方向相反"
    else:
        code, text = "S1d", "無法判定：技巧與熵的關係區間含 0，或三層不單調"
    return {"code": code, "judgement": "無法判定" if code == "S1d" else "描述", "sentence": text}


def verdict_prev_wave(ci_persona: dict, ci_cluster: dict) -> dict:
    """差 = TVD_模擬 − TVD_上一波；負值表示模擬較準。兩個區間都排除 0 才下判定。"""
    if ci_persona["hi"] < 0 and ci_cluster["hi"] < 0:
        return {"judgement": "成功", "sentence": "模擬比「沿用上一波」更準（兩個配對區間都在 0 以下）"}
    if ci_persona["lo"] > 0 and ci_cluster["lo"] > 0:
        return {"judgement": "較差", "sentence": "模擬比「沿用上一波」更差（兩個配對區間都在 0 以上）"}
    return {"judgement": "無法判定", "sentence": "兩個配對區間沒有同時排除 0，無法說模擬比沿用上一波好或差"}


def verdict_x3(median_ci: dict, threshold: int = N_THRESHOLD) -> dict:
    """n* 是描述性的換算，不是「模擬成功／失敗」的判定：區間完全落在門檻一側才下句子，否則無法判定。"""
    if median_ci["hi"] < threshold:
        return {"judgement": "描述", "side": "below", "sentence": f"模擬的誤差相當於不到 {threshold} 位真人的簡單隨機抽樣（中位數區間上界 {median_ci['hi']:.0f}）"}
    if median_ci["lo"] >= threshold:
        return {"judgement": "描述", "side": "at_least", "sentence": f"模擬的誤差相當於至少 {threshold} 位真人的簡單隨機抽樣（中位數區間下界 {median_ci['lo']:.0f}）"}
    return {"judgement": "無法判定", "side": "straddles", "sentence": f"中位數 n* 的區間跨過 {threshold}，無法說比 {threshold} 位真人多或少"}


def verdict_bias(ratios: dict[str, float], ratio_cut: float = BIAS_RATIO, min_items: int = BIAS_MIN_SHARE) -> dict:
    """描述性：人格雜訊占模擬誤差的比例夠低的題組夠多，才說「誤差主要是偏誤」。"""
    ok = sum(1 for r in ratios.values() if r < ratio_cut)
    if ok >= min_items:
        return {"judgement": "描述", "bias_dominated": True, "count": ok,
                "sentence": f"{ok}／{len(ratios)} 個題組的人格雜訊不到模擬誤差的 {ratio_cut:.0%}：誤差主要是偏誤，不是人格抽樣的變異"}
    return {"judgement": "描述", "bias_dominated": False, "count": ok,
            "sentence": f"只有 {ok}／{len(ratios)} 個題組的人格雜訊低於模擬誤差的 {ratio_cut:.0%}：不能說誤差主要是偏誤"}


# =====================================================================================
# 清單與安全檢查
# =====================================================================================

def previous_wave(ind_id: str) -> str | None:
    """CCI 月份的前一個月 id；不是 CCI 月份回傳 None。"""
    m = CCI_PATTERN.match(ind_id)
    if not m:
        return None
    year, month = int(m.group(1)), int(m.group(2))
    year, month = (year - 1, 12) if month == 1 else (year, month - 1)
    return f"cci_{year}_{month:02d}"


def primary_signature(ind: Indicator) -> list[tuple[str, tuple[str, ...]]]:
    return [(q.key, q.ask_options) for q in ind.questions if q.primary]


def prev_wave_status(ind_id: str) -> dict:
    """上一波基準的資格：只有 2026 年 CCI（前一個月在 data/indicators/ 且題目與選項完全相同）。2023 年序列一律排除。"""
    prev = previous_wave(ind_id)
    if prev is None:
        return {"qualifies": False, "prev": None, "reason": "不是定期重複的調查（資料夾裡沒有更早的一波）"}
    if LOCKED_PATTERN.match(ind_id) or LOCKED_PATTERN.match(prev):
        return {"qualifies": False, "prev": prev, "reason": "鎖定的 2023 年 CCI 序列，不使用"}
    if not (INDICATORS_DIR / prev / "spec.yaml").exists():
        return {"qualifies": False, "prev": prev, "reason": "前一個月不在 data/indicators/"}
    a, b = load_indicator(ind_id), load_indicator(prev)
    if primary_signature(a) != primary_signature(b):
        return {"qualifies": False, "prev": prev, "reason": "主要題目或選項與前一個月不同"}
    return {"qualifies": True, "prev": prev, "reason": "2026 年 CCI，前一個月有同題同選項的真實分布"}


def repeated_series_outside_cci() -> list[str]:
    """data/indicators/ 裡，非 CCI、非行為經濟學的指標去掉年份後是否有重複（有的話就是另一個定期調查）。"""
    stems: dict[str, list[str]] = {}
    for p in sorted(INDICATORS_DIR.iterdir()):
        if not (p / "spec.yaml").exists() or p.name.startswith(("cci_", "be_")):
            continue
        stems.setdefault(re.sub(r"_\d{4}(_\d{2})?$", "", p.name), []).append(p.name)
    return sorted(f"{s}: {v}" for s, v in stems.items() if len(v) > 1)


def count_lines(path: Path) -> int:
    with path.open(encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def inventory(set_id: str, persona_list: list[dict], n: int) -> list[dict]:
    """26 個題組的清單：路由設定、run 是否完整且現在的程式會直接沿用。不計算任何誤差。"""
    rows = []
    for ind_id in library_indicators():
        ind = load_indicator(ind_id)
        cfg = config_for(ind, set_id, n)
        run_dir = OUTPUTS / cfg.run_id
        row = {
            "id": ind_id, "domain": ind.domain, "group": GROUPS.get(ind.domain, "其他"), "role": _role(ind_id),
            "family": family(ind_id), "run_id": cfg.run_id, "run_dir": str(run_dir),
            "primary_questions": sum(q.primary for q in ind.questions),
            "options": sum(len(q.ask_options) for q in ind.questions if q.primary),
            "has_run_json": (run_dir / "run.json").exists(), "has_responses": (run_dir / "responses.jsonl").exists(),
            "responses": None, "failures": None, "reusable": False, "problem": None,
            "prev_wave": prev_wave_status(ind_id),
        }
        if row["has_responses"]:
            row["responses"] = count_lines(run_dir / "responses.jsonl")
        if row["has_run_json"]:
            row["failures"] = len(json.loads((run_dir / "run.json").read_text(encoding="utf-8")).get("failures") or {})
        if not (row["has_run_json"] and row["has_responses"]):
            row["problem"] = "run 不存在或不完整（會需要新的 API 呼叫）"
        else:
            try:
                _, info = build_items(persona_list, cfg)
                check_reusable(run_dir, cfg, prompt_digest=info["prompt_digest"])
                row["reusable"] = True
            except Exception as exc:  # 任何無法直接沿用的原因（prompt 改版、模型設定不同、teacher 缺漏）
                row["problem"] = f"現在的程式不會沿用這個 run：{type(exc).__name__}: {exc}"
        rows.append(row)
    return rows


def structure_problems(rows: list[dict]) -> list[str]:
    """不看任何分布的結構檢查：26 個題組、239 個選項；上一波的清單；CCI 2026 年各月題目一致；沒有鎖定序列混進來。"""
    problems = []
    ids = [r["id"] for r in rows]
    if sorted(ids) != sorted(indicator_ids()):
        problems.append("library_indicators() 與 uniform_baseline.indicator_ids()（總表）的題組不同")
    if len(rows) != EXPECTED["items"]:
        problems.append(f"題組數 {len(rows)}，預期 {EXPECTED['items']}")
    if sum(r["options"] for r in rows) != EXPECTED["options"]:
        problems.append(f"選項數 {sum(r['options'] for r in rows)}，預期 {EXPECTED['options']}")
    if any(LOCKED_PATTERN.match(r["id"]) or (r["prev_wave"]["qualifies"] and LOCKED_PATTERN.match(r["prev_wave"]["prev"])) for r in rows):
        problems.append("鎖定的 2023 年 CCI 出現在清單或上一波基準中")
    ref = primary_signature(load_indicator(CCI_2026[0]))
    for cid in CCI_2026[1:]:
        if primary_signature(load_indicator(cid)) != ref:
            problems.append(f"{cid} 的主要題目或選項與 {CCI_2026[0]} 不同")
    return problems


def run_problems(rows: list[dict]) -> list[str]:
    return [f"{r['id']}: {r['problem']}" for r in rows if r["problem"]]


def print_inventory(rows: list[dict], extra: list[str]) -> None:
    print(f"{'指標':<34}{'大類':<8}{'角色':<12}{'題':>3}{'選項':>5}{'回應':>6}{'失敗':>5}  沿用  上一波")
    for r in rows:
        pw = r["prev_wave"]
        prev = f"可（{pw['prev']}）" if pw["qualifies"] else "—"
        print(f"{r['id']:<34}{r['group']:<8}{r['role'][:3]:<8}{r['primary_questions']:>3}{r['options']:>5}"
              f"{r['responses'] if r['responses'] is not None else '—':>6}{r['failures'] if r['failures'] is not None else '—':>5}"
              f"  {'是' if r['reusable'] else '否'}   {prev}")
    print(f"\n題組 {len(rows)}，選項 {sum(r['options'] for r in rows)}；上一波基準可用 {sum(r['prev_wave']['qualifies'] for r in rows)} 個：",
          [r["id"] for r in rows if r["prev_wave"]["qualifies"]])
    print("非 CCI 的重複調查（資料夾中同名不同年）：", repeated_series_outside_cci() or "無")
    for r in rows:
        print(f"  run_id {r['id']}: {r['run_id']}")
    for line in extra:
        print(line)


# =====================================================================================
# 計算（第二階段）
# =====================================================================================

def real_vec(ind: Indicator, q) -> np.ndarray:
    """真實全體分布，只留實際提供的選項並重新正規化（同 survey.evaluate._offered），單位百分比，順序同 ask_options。"""
    offered = _offered(ind.targets[(q.key, *TOTAL)], q.ask_options)
    return np.array([offered[o] for o in q.ask_options])


def item_questions(ind: Indicator, table) -> list[dict]:
    total = table[table["group_type"] == TOTAL[0]]
    out = []
    for q in ind.questions:
        if not q.primary:
            continue
        row = total[total["question"] == q.key].iloc[0]
        out.append(question_record(q.key, [row[f"real:{o}"] for o in q.ask_options], [row[f"sim:{o}"] for o in q.ask_options]))
    return out


def g3(items: list[dict]) -> dict:
    labels = assign_tertiles({i["id"]: i["entropy"] for i in items})
    for i in items:
        i["stratum"] = labels[i["id"]]
    fams = [i["family"] for i in items]
    by = {s: [i for i in items if i["stratum"] == s] for s in STRATA}

    def stat_fn(kind: str):
        def stat(idx: np.ndarray) -> float:
            picked = [items[j] for j in idx]
            groups = {s: [i for i in picked if i["stratum"] == s] for s in STRATA}
            if any(not g for g in groups.values()):
                return math.nan
            sk = {s: stratum_stats(g) for s, g in groups.items()}
            if kind == "skill_gap":
                return sk["low"]["skill_ratio"] - sk["high"]["skill_ratio"]
            if kind == "tvd_gap":
                return sk["high"]["tvd_sim"] - sk["low"]["tvd_sim"]
            raise ValueError(kind)
        return stat

    skill_gap = cluster_bootstrap(fams, stat_fn("skill_gap"), B_FAMILY, SEED + 1)
    tvd_gap = cluster_bootstrap(fams, stat_fn("tvd_gap"), B_FAMILY, SEED + 2)
    strata = {s: stratum_stats(by[s]) | {"ids": [i["id"] for i in by[s]],
                                         "entropy_range": [min(i["entropy"] for i in by[s]), max(i["entropy"] for i in by[s])]}
              for s in STRATA}
    ent = np.array([i["entropy"] for i in items])
    sk = np.array([i["skill"] for i in items])
    ok = ~np.isnan(sk)

    def rho_stat(idx: np.ndarray) -> float:
        e, s = ent[idx], sk[idx]
        keep = ~np.isnan(s)
        return float(spearmanr(e[keep], s[keep])[0]) if keep.sum() > 3 and len(set(e[keep])) > 1 and len(set(s[keep])) > 1 else math.nan

    rho = cluster_bootstrap(fams, rho_stat, B_FAMILY, SEED + 3)
    verdict = verdict_g3_skill(skill_gap, tvd_gap, {s: strata[s]["skill_ratio"] for s in STRATA})
    return {"strata": strata, "overall": stratum_stats(items), "skill_gap_low_minus_high": skill_gap,
            "tvd_gap_high_minus_low": tvd_gap, "spearman_entropy_skill_item": rho | {"items_used": int(ok.sum())},
            "verdict": verdict}


def sim_matrix(run_dir: Path, ind: Indicator, people: dict) -> RunMatrix:
    return run_matrix(run_dir, ind, people)


def prev_wave(rows: list[dict], people: dict, tables: dict, matrices: dict[str, RunMatrix]) -> dict:
    """CCI 上一波基準與（描述用）同題其他月平均基準。"""
    qualifying = [r for r in rows if r["prev_wave"]["qualifies"]]
    pairs = []
    for r in qualifying:
        ind, prev = load_indicator(r["id"]), load_indicator(r["prev_wave"]["prev"])
        others = [load_indicator(c) for c in CCI_2026 if c != r["id"]]
        for q in ind.questions:
            if not q.primary:
                continue
            real = real_vec(ind, q)
            sim = np.array(tables[r["id"]]["sim"][q.key])
            prev_v = real_vec(prev, q)
            clim = np.mean([real_vec(o, q) for o in others], axis=0)
            pairs.append({
                "item": r["id"], "prev": prev.id, "question": q.key,
                "tvd_sim": tvd_p(real, sim), "tvd_prev": tvd_p(real, prev_v), "tvd_climatology": tvd_p(real, clim),
                "abs_err_sim_pp": float(np.abs(100 * (as_prob(sim) - as_prob(real))).sum()),
                "abs_err_prev_pp": float(np.abs(100 * (as_prob(prev_v) - as_prob(real))).sum()),
                "abs_err_climatology_pp": float(np.abs(100 * (as_prob(clim) - as_prob(real))).sum()),
                "k": len(real),
            })
    d_prev = np.array([p["tvd_sim"] - p["tvd_prev"] for p in pairs])
    d_clim = np.array([p["tvd_sim"] - p["tvd_climatology"] for p in pairs])
    cluster = cluster_bootstrap([p["question"] for p in pairs], lambda idx: float(d_prev[idx].mean()), B_PREV, SEED + 4)

    # 人格配對 bootstrap：三個月共用同一組人格權重；基準不依人格，等於常數矩陣
    common = sorted(set.intersection(*(set(matrices[r["id"]].ids) for r in qualifying)))
    mats = {}
    for r in qualifying:
        m = matrices[r["id"]]
        pos = np.array([m.ids.index(pid) for pid in common])
        mats[r["id"]] = {q: m.probs[q][pos] for q in m.probs}
    inds = {r["id"]: load_indicator(r["id"]) for r in qualifying}
    prev_tvd = {r["id"]: np.mean([p["tvd_prev"] for p in pairs if p["item"] == r["id"]]) for r in qualifying}
    real_p = {r["id"]: {q.key: real_vec(inds[r["id"]], q) / 100.0 for q in inds[r["id"]].questions if q.primary} for r in qualifying}

    def pooled(w: np.ndarray) -> float:
        diffs = []
        for r in qualifying:
            sim_tvd = np.mean([_tvd_weighted(mats[r["id"]][k], w, real) for k, real in real_p[r["id"]].items()])
            diffs.append(sim_tvd - prev_tvd[r["id"]])
        return float(np.mean(diffs))

    rng = np.random.default_rng(SEED + 5)
    n = len(common)
    draws = [pooled(np.bincount(rng.integers(0, n, n), minlength=n).astype(float)) for _ in range(B_PREV)]
    persona_ci = {"point": pooled(np.ones(n)), "lo": float(np.percentile(draws, 2.5)), "hi": float(np.percentile(draws, 97.5)),
                  "reps": B_PREV, "personas": n}

    monthly = {}
    for r in qualifying:
        ind, prev = inds[r["id"]], load_indicator(r["prev_wave"]["prev"])
        m = matrices[r["id"]]
        const = RunMatrix(m.ids, {q.key: np.tile(real_vec(prev, q) / 100.0, (len(m.ids), 1)) for q in ind.questions},
                          {k: v.copy() for k, v in m.labels.items()})
        monthly[r["id"]] = paired_bootstrap(const, m, ind, reps=B_PREV_MONTH, seed=SEED + 6)["total_tvd"]
        monthly[r["id"]] |= {"tvd_sim": float(np.mean([p["tvd_sim"] for p in pairs if p["item"] == r["id"]])),
                             "tvd_prev": float(prev_tvd[r["id"]]),
                             "tvd_climatology": float(np.mean([p["tvd_climatology"] for p in pairs if p["item"] == r["id"]]))}
    options = sum(p["k"] for p in pairs)
    return {
        "item_sets": [r["id"] for r in qualifying], "pairs": pairs,
        "delta_definition": "TVD_模擬 − TVD_上一波；負值表示模擬較準",
        "pooled": {
            "tvd_sim": float(np.mean([p["tvd_sim"] for p in pairs])), "tvd_prev": float(np.mean([p["tvd_prev"] for p in pairs])),
            "tvd_climatology": float(np.mean([p["tvd_climatology"] for p in pairs])),
            "mae_sim_pp": sum(p["abs_err_sim_pp"] for p in pairs) / options,
            "mae_prev_pp": sum(p["abs_err_prev_pp"] for p in pairs) / options,
            "mae_climatology_pp": sum(p["abs_err_climatology_pp"] for p in pairs) / options,
            "options": options,
            "delta_persona_paired": persona_ci, "delta_question_cluster": cluster,
            "delta_vs_climatology_question_cluster": cluster_bootstrap([p["question"] for p in pairs], lambda idx: float(d_clim[idx].mean()), B_PREV, SEED + 7),
        },
        "monthly_paired_bootstrap": monthly,
        "verdict": verdict_prev_wave(persona_ci, cluster),
    }


def x3(items: list[dict], reals: dict[str, list[list[float]]]) -> dict:
    stars = {}
    for k, i in enumerate(items):
        ps = reals[i["id"]]
        res = equivalent_n(ps, i["tvd_sim"], MC_REPS, SEED + 100 + k)
        exact_at = expected_tvd_exact_item(ps, res["n_star"])
        stars[i["id"]] = res | {"tvd_sim": i["tvd_sim"], "expected_tvd_exact_at_n_star": exact_at}
    n_values = np.array([stars[i["id"]]["n_star"] for i in items], dtype=float)
    fams = [i["family"] for i in items]
    median = cluster_bootstrap(fams, lambda idx: float(np.median(n_values[idx])), B_FAMILY, SEED + 8)

    def summary(sel: list[int]) -> dict:
        if not sel:
            return {"item_sets": 0}
        v = n_values[sel]
        return {"item_sets": len(sel), "median": float(np.median(v)), "min": float(v.min()), "max": float(v.max()),
                "ids": [items[j]["id"] for j in sel]}

    groups = sorted({i["group"] for i in items})
    return {
        "per_item": stars,
        "overall": {"median_ci": median, "min": float(n_values.min()), "max": float(n_values.max()),
                    "censored_lower": [k for k, v in stars.items() if v["censored"] == "lower"],
                    "censored_upper": [k for k, v in stars.items() if v["censored"] == "upper"],
                    "share_below": {str(r): float((n_values < r).mean()) for r in N_REFERENCES}},
        "by_domain_group": {g: summary([j for j, i in enumerate(items) if i["group"] == g]) for g in groups},
        "by_entropy_stratum": {s: summary([j for j, i in enumerate(items) if i["stratum"] == s]) for s in STRATA},
        "threshold": N_THRESHOLD, "references": list(N_REFERENCES),
        "verdict": verdict_x3(median),
    }


def expected_tvd_exact_item(ps: Sequence[Sequence[float]], n: int) -> float:
    return float(np.mean([expected_tvd_exact(p, n) for p in ps]))


def _clean(obj):
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if not math.isfinite(float(obj)) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="只列清單與結構檢查；不算熵、TVD、不寫檔")
    parser.add_argument("--n", type=int, default=N_PERSONAS)
    parser.add_argument("--out", default=str(OUT.relative_to(ROOT)))
    args = parser.parse_args()

    set_id = active_set_id()
    persona_list = load_persona_set(set_id)
    people = {p["persona_id"]: p for p in persona_list}
    rows = inventory(set_id, persona_list, args.n)
    problems = structure_problems(rows) + run_problems(rows)
    print_inventory(rows, [f"問題：{p}" for p in problems] or ["結構與 run 檢查：全部通過"])
    if args.dry_run:
        return 1 if problems else 0
    if problems:
        print("\n停止：上面的問題要先處理（本程式不會呼叫 API 補跑）。", file=sys.stderr)
        return 2

    # ---- 第二階段：算數字 -------------------------------------------------------------
    items, tables, matrices, reals = [], {}, {}, {}
    persona_noise_rows = {}
    for r in rows:
        ind = load_indicator(r["id"])
        run_dir = Path(r["run_dir"])
        table, summary = evaluate(run_dir, people, ind)
        questions = item_questions(ind, table)
        item = {"id": r["id"], "domain": r["domain"], "group": r["group"], "role": r["role"], "family": r["family"],
                "run_id": r["run_id"], "personas": r["responses"], **item_summary(questions), "questions": questions}
        if abs(item["tvd_sim"] - summary["total_tvd"]) > 1e-3:  # summarize 內四捨五入到 4 位
            print(f"停止：{r['id']} 的 TVD {item['tvd_sim']:.4f} 與 evaluate 的 {summary['total_tvd']} 不符", file=sys.stderr)
            return 3
        items.append(item)
        total = table[table["group_type"] == TOTAL[0]]
        tables[r["id"]] = {"sim": {q.key: [float(total[total["question"] == q.key].iloc[0][f"sim:{o}"]) for o in q.ask_options]
                                   for q in ind.questions if q.primary}}
        matrices[r["id"]] = run_matrix(run_dir, ind, people)
        reals[r["id"]] = [list(real_vec(ind, q) / 100.0) for q in ind.questions if q.primary]

    overall = stratum_stats(items)
    gate = {"items": len(items), "options": overall["options"], "sim_mae_pp": overall["mae_sim_pp"], "uniform_mae_pp": overall["mae_uniform_pp"]}
    if (gate["items"], gate["options"]) != (EXPECTED["items"], EXPECTED["options"]) \
            or round(gate["sim_mae_pp"], 1) != EXPECTED["sim_mae_pp"] or round(gate["uniform_mae_pp"], 1) != EXPECTED["uniform_mae_pp"]:
        print(f"停止：沒有重現既有數字（{gate}，預期 {EXPECTED}）。不寫檔。", file=sys.stderr)
        return 3

    g3_out = g3(items)
    for i in items:  # 重抽人格的雜訊
        ind = load_indicator(i["id"])
        m = matrices[i["id"]]
        probs = {q.key: m.probs[q.key] for q in ind.questions if q.primary}
        real = {q.key: real_vec(ind, q) / 100.0 for q in ind.questions if q.primary}
        full = float(np.mean([0.5 * np.abs(probs[k].mean(axis=0) - real[k]).sum() for k in probs]))
        if abs(full - i["tvd_sim"]) > 1e-6:
            print(f"停止：{i['id']} 以人格矩陣算的 TVD {full:.6f} 與 evaluate 的 {i['tvd_sim']:.6f} 不符", file=sys.stderr)
            return 3
        persona_noise_rows[i["id"]] = persona_noise(probs, real, B_PERSONA, SEED + 200 + len(persona_noise_rows))
    bias = verdict_bias({k: v["floor_ratio"] for k, v in persona_noise_rows.items()})

    result = {
        "registration": "docs/survey-baselines.md", "seed": SEED, "persona_set": set_id, "n": args.n,
        "settings": {"B_FAMILY": B_FAMILY, "B_PERSONA": B_PERSONA, "B_PREV": B_PREV, "B_PREV_MONTH": B_PREV_MONTH, "MC_REPS": MC_REPS,
                     "N_RANGE": [N_MIN, N_MAX], "N_THRESHOLD": N_THRESHOLD, "BIAS_RATIO": BIAS_RATIO, "BIAS_MIN_SHARE": BIAS_MIN_SHARE},
        "gate": gate | {"expected": EXPECTED},
        "items": items,
        "g3": g3_out,
        "prev_wave": prev_wave(rows, people, tables, matrices),
        "x3": x3(items, reals),
        "persona_noise": {"per_item": persona_noise_rows, "verdict": bias},
        "note": "n* 以真實分布為母體、簡單隨機抽樣；真實調查另有設計效應與非抽樣誤差，所以 n* 是對模擬樂觀的尺度",
    }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_clean(result), ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"\n寫入 {out}")
    for name, v in (("G3 技巧", g3_out["verdict"]), ("上一波", result["prev_wave"]["verdict"]), ("X3", result["x3"]["verdict"]), ("偏誤", bias)):
        print(f"{name}：{v['judgement']}：{v['sentence']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

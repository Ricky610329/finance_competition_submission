"""先驗資訊實驗的分析（docs/events-prior.md）：模擬的月變化比不比「維持上個月不變」多一點資訊。只讀已完成的 run，不呼叫 API。

預測與變化的定義（施測前登錄，見 docs/events-prior.md「設計」）：
- 錨定（anchored，同 anchored_cci.py）：預測(t) = 真實(t−1) + [模擬(t) − 模擬(t−1)]，變化 = 模擬(t) − 模擬(t−1)。
- 水準（level，P1 的主要定義）：預測(t) = 模擬(t)，變化 = 模擬(t) − 真實(t−1)（相對於提示裡給的先驗）。
  P1 的模擬(t) 已經看過真實(t−1)，所以可以直接和真實(t) 比水準；P1 若只是照抄先驗，變化 ≈ 0、誤差 ≈ 「維持不變」。
- 「維持不變」的預測 = 真實(t−1)。

uv run python scripts/experiments/prior_eval.py            # P0、P1、P2（Haiku）
uv run python scripts/experiments/prior_eval.py --sonnet-n 100 --sonnet-fallback-n 50   # 加上 Sonnet 的 P1E（跨模型檢查）
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from ablate import _overrides
from personas.store import active_set_id, load_persona_set
from survey.bootstrap import RunMatrix, _real, run_matrix
from survey.indicators import TOTAL, Indicator, load_indicator
from survey.prior import own_prior_source
from survey.routing import config_for
from survey.runner import OUTPUTS, RunConfig, build_items

ROOT = Path(__file__).resolve().parents[2]
MONTHS = [f"cci_2026_{m:02d}" for m in range(4, 11)]
MOVED = 1.0  # 真實變動至少幾點才算「有動」（同 anchored_cci.py）
CORR_BAR = 0.4  # 登錄的門檻：模擬變化與真實變化的相關
N_PRIMARY = 3  # 主要檢定：P1E 水準、P1 水準、P2 錨定（Haiku）；Sonnet 的 P1E 是跨模型檢查，用同一套門檻
CI = 100 * (1 - 0.05 / N_PRIMARY)  # 雙尾涵蓋率（%）：三個主要檢定各用 98.33% 區間（Bonferroni）；取第 0.83 與 99.17 百分位
PERM_ALPHA = 0.05 / N_PRIMARY  # 月份排列檢定的門檻同樣除以 3（約 0.0167）
EVENTS = "recent_events_2026"  # P1E 的事件檔（4A 同一個）


# ---------------------------------------------------------------- 純函式（有單元測試）

def real_index(inds: list[Indicator]) -> np.ndarray:
    """(月份, 題目) 的真實指數；真實分布只留實際提供的選項並重新加總（和 survey.evaluate 一致）。"""
    out = np.full((len(inds), len(inds[0].questions)), np.nan)
    for i, ind in enumerate(inds):
        for j, q in enumerate(ind.questions):
            frac = _real(ind, q, *TOTAL)
            out[i, j] = q.index({o: 100.0 * f for o, f in zip(q.ask_options, frac)})
    return out


def option_weights(ind: Indicator) -> list[np.ndarray]:
    """每題在 ask_options 上的計分權重，指數 = 100 + 權重 · 分布（0 到 1）。"""
    return [np.array([q.weights[q.options.index(o)] for o in q.ask_options]) for q in ind.questions]


def sim_index(matrix: RunMatrix, ind: Indicator, w: np.ndarray, weights: list[np.ndarray]) -> np.ndarray:
    """重抽權重 w（每位人格的重抽次數）下，各題的模擬指數。"""
    return np.array([100.0 + wt @ (w @ matrix.probs[q.key] / w.sum()) for q, wt in zip(ind.questions, weights)])


def pair_arrays(real: np.ndarray, sim: np.ndarray, mode: str):
    """相鄰月份的 (變化, 預測, 真實前一個月, 真實這個月)，形狀都是 (月份數−1, 題目數)；缺的模擬月份為 NaN。

    mode=anchored：變化 = 模擬(t)−模擬(t−1)，預測 = 真實(t−1) + 變化。
    mode=level：變化 = 模擬(t)−真實(t−1)，預測 = 模擬(t)。
    """
    prev, now = real[:-1], real[1:]
    if mode == "anchored":
        change = sim[1:] - sim[:-1]
        pred = prev + change
    elif mode == "level":
        change = sim[1:] - prev
        pred = sim[1:]
    else:
        raise ValueError(mode)
    return change, pred, prev, now


def _corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def binom_p_one_sided(k: int, n: int) -> float:
    """方向一致的單尾 p：n 組裡至少 k 組同向，虛無假設是各 1/2。"""
    return float(sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n) if n else float("nan")


def metrics(change: np.ndarray, pred: np.ndarray, prev: np.ndarray, now: np.ndarray, rows: np.ndarray | None = None,
            demean: bool = False) -> dict:
    """一組預測相對「維持不變」的摘要。rows＝只用哪幾次月變化（布林，長度 = 月份數−1）。

    demean（描述用，不是可用的預測）：每個分項各自扣掉模擬變化的平均（去掉各分項固定的水準偏誤），
    相關與方向改用「題內」的變化（模擬與真實各自扣掉該分項的平均）；預測 = 真實(t−1) + 去偏誤的變化。
    用到模擬自己所有月份的平均，所以只能事後看，不能當預測。
    """
    ok = np.isfinite(change)
    if rows is not None:
        ok = ok & rows[:, None]
    if ok.sum() == 0:
        return {"pairs": 0}
    d_all = now - prev
    if demean:
        change = change - np.nanmean(np.where(ok, change, np.nan), axis=0)
        pred = prev + change
        d_cmp = d_all - np.nanmean(np.where(ok, d_all, np.nan), axis=0)
    else:
        d_cmp = d_all
    d_real, c, d_c = d_all[ok], change[ok], d_cmp[ok]
    moved = np.abs(d_c) >= MOVED
    same = int((np.sign(c[moved]) == np.sign(d_c[moved])).sum())
    mae_pred, mae_persist = float(np.abs(pred[ok] - now[ok]).mean()), float(np.abs(d_real).mean())
    return {
        "pairs": int(len(c)), "corr": _corr(c, d_c), "mae_pred": mae_pred, "mae_persistence": mae_persist,
        "diff": mae_pred - mae_persist, "change_mean": float(c.mean()), "change_sd": float(c.std()),
        "real_change_sd": float(d_c.std()), "sd_ratio": float(c.std() / d_c.std()) if d_c.std() > 0 else float("nan"),
        "moved": int(moved.sum()), "same_direction": same, "same_direction_p": binom_p_one_sided(same, int(moved.sum())),
    }


def leave_one_transition_out(change, pred, prev, now, rows: np.ndarray | None = None) -> list[float]:
    """每次拿掉一次月變化，預測誤差 − 「維持不變」誤差。用來看結論是不是被某一個月撐起來。"""
    base = np.ones(len(change), dtype=bool) if rows is None else rows
    out = []
    for j in np.flatnonzero(base & np.isfinite(change).any(axis=1)):
        keep = base.copy()
        keep[j] = False
        m = metrics(change, pred, prev, now, keep)
        if m["pairs"]:
            out.append(m["diff"])
    return out


def permutation_p(change: np.ndarray, prev: np.ndarray, now: np.ndarray, rows: np.ndarray | None = None) -> dict:
    """月份層級的排列檢定：把模擬的月變化（整列）在月份之間任意對調，看目前的對應是不是比隨機對應好。

    同一個月的各題會一起動（真實變化的題間相關平均 0.6），所以有效的獨立單位是月份，不是 54 組。
    這個檢定只用月份當單位；6 次月變化共 720 種排列，最小的 p 是 1/720。
    預測一律 = 真實(t−1) + 變化（錨定與水準兩種定義都成立）。回傳 corr 與誤差差的單尾 p（對調後和原本一樣好或更好的比例）。
    """
    base = np.ones(len(change), dtype=bool) if rows is None else rows
    idx = np.flatnonzero(base & np.isfinite(change).all(axis=1))
    if len(idx) < 3:
        return {"p_corr": float("nan"), "p_diff": float("nan"), "permutations": 0}
    d_real = (now - prev)[idx]

    def stat(order) -> tuple[float, float]:
        c = change[list(order)]
        return _corr(c.ravel(), d_real.ravel()), float(np.abs(prev[idx] + c - now[idx]).mean() - np.abs(d_real).mean())

    corr0, diff0 = stat(idx)
    perms = [stat(order) for order in itertools.permutations(idx)]
    corrs = np.array([c for c, _ in perms])
    diffs = np.array([d for _, d in perms])
    return {"p_corr": float((corrs >= corr0 - 1e-12).mean()), "p_diff": float((diffs <= diff0 + 1e-12).mean()), "permutations": len(perms)}


def verdict(corr: float, diff: float, diff_hi: float, diff_lo: float, corr_lo: float, loo: list[float], perm_p_diff: float = 0.0) -> str:
    """登錄的判定規則（只用四個詞）。

    - 較差：預測誤差高於「維持不變」，而且 97.5% 區間（人格重抽）下界 > 0。
    - 成功：全部成立才算——相關 ≥ 0.4 且區間下界 > 0；誤差低於「維持不變」且區間上界 < 0；
      月份排列檢定 p ≤ 0.05／3；拿掉任何一次月變化，誤差都仍低於「維持不變」。
    - 無法判定：點估計達標（相關 ≥ 0.4、誤差較低），但上面其他條件有一項不成立（區間含 0、排列檢定不顯著、或被某個月撐起來）。
    - 未達門檻：其餘（點估計沒達標，也沒有顯著較差）。
    """
    if diff_lo > 0:
        return "較差"
    corr = 0.0 if math.isnan(corr) else corr
    if corr >= CORR_BAR and diff < 0:
        ok = diff_hi < 0 and corr_lo > 0 and perm_p_diff <= PERM_ALPHA and all(d < 0 for d in loo)
        return "成功" if ok else "無法判定"
    return "未達門檻"


def real_baselines(real: np.ndarray) -> dict:
    """只用真實資料的基準，在有兩次以上月變化的轉換上比：維持不變、動能（預測變化 = 上一次的真實變化）。

    P1 的「錨定」定義在 P1 照抄先驗時等於動能（模擬(t) = 真實(t−1)，變化 = 真實(t−1) − 真實(t−2)），
    所以 P1_錨定 要先比動能，才能說它有模擬帶來的資訊。
    """
    prev, now = real[1:-1], real[2:]
    momentum = prev + (real[1:-1] - real[:-2])
    d = now - prev
    return {"transitions": len(prev), "pairs": int(d.size), "mae_persistence": float(np.abs(d).mean()),
            "mae_momentum": float(np.abs(momentum - now).mean()), "corr_prev_change_vs_change": _corr((real[1:-1] - real[:-2]).ravel(), d.ravel())}


def effective_pairs(real_change: np.ndarray) -> dict:
    """同一個月的各題變化會一起動（共同衝擊），實際可用的獨立資訊少於 月份數 × 題數。以平均題間相關估設計效應。"""
    t, k = real_change.shape
    cm = np.corrcoef(real_change.T)
    rho = float((cm.sum() - k) / (k * (k - 1)))
    deff = 1 + (k - 1) * max(rho, 0.0)
    return {"pairs": t * k, "transitions": t, "mean_cross_question_corr": rho, "design_effect": deff, "effective_pairs": t * k / deff}


# ---------------------------------------------------------------- 讀 run、重抽

@dataclass
class ArmSpec:
    name: str
    mode: str  # anchored / level
    dirs: dict[str, Path]  # 月份指標 id → run 資料夾；沒有的月份就是 NaN
    rows: list[str] | None = None  # 只用這些「到達月份」的月變化（None＝全部）
    primary: bool = False  # 只有主要臂（與 P0 參考臂）下判定；其餘只描述，不給判定用語
    note: str = ""
    matrices: dict[str, RunMatrix] = field(default_factory=dict)


def _aligned(specs: list[ArmSpec], inds: dict[str, Indicator], people: dict, restrict: set[str] | None):
    """所有 run 讀進來，只留每個 run 都有的人格，並排成同一個順序（重抽才能配對）。"""
    for s in specs:
        s.matrices = {m: run_matrix(d, inds[m], people) for m, d in s.dirs.items()}
    ids = set.intersection(*[set(mx.ids) for s in specs for mx in s.matrices.values()])
    if restrict is not None:
        ids &= restrict
    order = sorted(ids)
    for s in specs:
        for m, mx in s.matrices.items():
            idx = np.array([mx.ids.index(pid) for pid in order])
            s.matrices[m] = RunMatrix(order, {k: v[idx] for k, v in mx.probs.items()}, {})
    return order


def _sim(spec: ArmSpec, months: list[str], inds: dict[str, Indicator], wts: dict[str, list], w: np.ndarray) -> np.ndarray:
    nq = len(inds[months[0]].questions)
    out = np.full((len(months), nq), np.nan)
    for i, m in enumerate(months):
        if m in spec.matrices:
            out[i] = sim_index(spec.matrices[m], inds[m], w, wts[m])
    return out


def _rows(spec: ArmSpec, months: list[str]) -> np.ndarray | None:
    return None if spec.rows is None else np.array([m in spec.rows for m in months[1:]])


def _stats(spec: ArmSpec, months, real, sim, with_loo: bool) -> dict:
    demean = spec.mode.endswith("_demeaned")
    change, pred, prev, now = pair_arrays(real, sim, spec.mode.removesuffix("_demeaned"))
    rows = _rows(spec, months)
    out = metrics(change, pred, prev, now, rows, demean=demean)
    if with_loo and out["pairs"] and not demean:
        out["leave_one_out_diff"] = leave_one_transition_out(change, pred, prev, now, rows)
        out["permutation"] = permutation_p(change, prev, now, rows)
    return out


def adoption_ratio(real: np.ndarray, sim_prior: np.ndarray, sim_none: np.ndarray) -> dict:
    """P1 把先驗用進去多少：模擬(t) 離上個月真實的平均距離，有先驗 ÷ 沒有先驗（P0）。1 = 沒理先驗；0 = 完全照抄。"""
    prev = real[:-1]
    ok = np.isfinite(sim_prior[1:]) & np.isfinite(sim_none[1:])
    with_prior, without = np.abs(sim_prior[1:] - prev)[ok].mean(), np.abs(sim_none[1:] - prev)[ok].mean()
    return {"distance_with_prior": float(with_prior), "distance_without_prior": float(without), "ratio": float(with_prior / without)}


def p1e_dirs(p1: dict[str, RunConfig], p1e: dict[str, RunConfig], people_list) -> dict[str, Path]:
    """P1E 每個月用哪個 run：有自己的 run 就用；視窗裡沒有事件（提示和 P1 完全相同）就用 P1 的 run。"""
    out = {}
    for m, cfg in p1e.items():
        if (OUTPUTS / cfg.run_id / "run.json").exists():
            out[m] = OUTPUTS / cfg.run_id
            continue
        saved_path = OUTPUTS / p1[m].run_id / "run.json"
        if saved_path.exists():
            digest = json.loads(saved_path.read_text(encoding="utf-8"))["prompt_digest"]
            if build_items(list(people_list.values()), cfg)[1]["prompt_digest"] == digest:
                out[m] = OUTPUTS / p1[m].run_id
    return out


def analyze(specs: list[ArmSpec], months: list[str], inds: dict[str, Indicator], people: dict, reps: int, seed: int,
            restrict: set[str] | None = None, contrasts: list[tuple[str, str]] = (), adoption: list[tuple[str, str]] = (),
            min_personas: int = 0) -> dict:
    ids = _aligned(specs, inds, people, restrict)
    real = real_index([inds[m] for m in months])
    wts = {m: option_weights(inds[m]) for m in months}
    ones = np.ones(len(ids))
    rng = np.random.default_rng(seed)
    point = {s.name: _stats(s, months, real, _sim(s, months, inds, wts, ones), True) for s in specs}
    draws = {s.name: {"corr": [], "diff": []} for s in specs}
    contrast_draws = {c: [] for c in contrasts}
    for _ in range(reps):
        w = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)).astype(float)
        got = {s.name: _stats(s, months, real, _sim(s, months, inds, wts, w), False) for s in specs}
        for name, g in got.items():
            draws[name]["corr"].append(g.get("corr", np.nan))
            draws[name]["diff"].append(g.get("diff", np.nan))
        for a, b in contrasts:
            contrast_draws[(a, b)].append(got[a]["diff"] - got[b]["diff"])
    lo = (100 - CI) / 2
    hi = 100 - lo
    for s in specs:
        p, d = point[s.name], draws[s.name]
        if not p["pairs"]:
            continue
        p["corr_ci"] = [float(np.nanpercentile(d["corr"], lo)), float(np.nanpercentile(d["corr"], hi))]
        p["diff_ci"] = [float(np.nanpercentile(d["diff"], lo)), float(np.nanpercentile(d["diff"], hi))]
        if not s.primary:  # 描述用：不給判定用語
            p["note"] = s.note
            continue
        if len(ids) < min_personas:  # 共同人格太少（登錄：少於 9 成）：判定一律無法判定
            p["verdict"] = "無法判定"
            p["note"] = f"共同人格 {len(ids)} 位，少於 {min_personas} 位"
            continue
        p["verdict"] = verdict(p["corr"], p["diff"], p["diff_ci"][1], p["diff_ci"][0], p["corr_ci"][0], p["leave_one_out_diff"], p["permutation"]["p_diff"])
        p["note"] = s.note
    cons = {}
    for (a, b), v in contrast_draws.items():
        point_diff = point[a]["diff"] - point[b]["diff"]
        cons[f"{a} − {b}"] = {"diff": point_diff, "ci": [float(np.nanpercentile(v, lo)), float(np.nanpercentile(v, hi))]}
    result = {"personas": len(ids), "reps": reps, "ci_percent": CI, "ci_percentiles": [lo, hi], "arms": point, "contrasts": cons,
              "real_effective_pairs": effective_pairs(np.diff(real, axis=0)), "real_baselines": real_baselines(real)}
    if "P0_錨定" in {s.name for s in specs}:  # P0 的模擬水準離上個月真實值的平均距離（水準的系統性偏誤）
        s0 = next(s for s in specs if s.name == "P0_錨定")
        sim0 = _sim(s0, months, inds, wts, ones)
        result["p0_distance_from_prev_real"] = float(np.abs(sim0[1:] - real[:-1]).mean())
    if adoption:
        by_name = {s.name: s for s in specs}
        result["prior_adoption"] = {with_prior: adoption_ratio(real, _sim(by_name[with_prior], months, inds, wts, ones), _sim(by_name[none], months, inds, wts, ones))
                                    for with_prior, none in adoption}
    return result


# ---------------------------------------------------------------- 設定與主程式

def _run_dirs(cfg_by_month: dict[str, RunConfig]) -> dict[str, Path]:
    return {m: OUTPUTS / c.run_id for m, c in cfg_by_month.items() if (OUTPUTS / c.run_id / "run.json").exists()}


def perm_text(m: dict) -> str:
    perm = m.get("permutation")
    return f"排列 p（相關／誤差）{perm['p_corr']:.3f}／{perm['p_diff']:.3f}" if perm else "排列 p 未算"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--base", nargs="*", default=["memory_layer="], help="和 prior_chain.py 相同：對照組（P0）在現行路由上改的設定")
    parser.add_argument("--sonnet-n", type=int, default=0, help="Sonnet P1E 的人數（0＝不分析）")
    parser.add_argument("--sonnet-fallback-n", type=int, default=0, help="預算守則改用較小的 n 跑的月份（登錄：50）；每個月用 --sonnet-n 的 run，沒有就用這個 n 的")
    parser.add_argument("--sonnet-model", default="claude-sonnet-5-5")
    parser.add_argument("--reps", type=int, default=1000)
    parser.add_argument("--out", default="docs/experiments/events_prior.json")
    args = parser.parse_args()

    set_id = active_set_id()
    people = {p["persona_id"]: p for p in load_persona_set(set_id)}
    inds = {m: load_indicator(m) for m in MONTHS}
    base = _overrides(args.base)

    def cfgs(n: int, model: str = "", **extra) -> dict[str, RunConfig]:
        return {m: replace(config_for(inds[m], set_id, n), **base, **({"model": model} if model else {}), **extra) for m in MONTHS}

    p0 = cfgs(args.n)
    p0_literal = {m: config_for(inds[m], set_id, args.n) for m in MONTHS}  # 現行路由（08 到 10 月有記憶池）：敏感度檢查
    events = {"events": EVENTS}  # P1E：4A 的做法（recent_events_2026，調查前 3 個月、截止日 17 日）
    p1 = {m: replace(c, prior="pop") for m, c in p0.items() if m != MONTHS[0]}
    p1e = {m: replace(c, **events) for m, c in p1.items()}
    p2 = {m: replace(c, prior="own", prior_seed=MONTHS[0]) for m, c in p0.items() if m != MONTHS[0]}
    d0, d1, d2 = _run_dirs(p0), _run_dirs(p1), _run_dirs(p2)
    d1e = p1e_dirs(p1, p1e, people)
    p2_series = {MONTHS[0]: d0[MONTHS[0]]} | d2 if MONTHS[0] in d0 else {}
    for m, c in p2.items():  # 鏈的上游要對得上：只接受沿著 own_prior_source 走得通的月份
        if m in d2 and not (OUTPUTS / own_prior_source(c).run_id / "run.json").exists():
            raise SystemExit(f"{m} 的 P2 存在，但它的上游 run 不存在")
    specs = [ArmSpec("P0_錨定", "anchored", d0, primary=True, note="參考：沒有先驗；現行路由去掉記憶池（同 4B 對照組）")]
    if len(d1e) == 6:
        specs += [ArmSpec("P1E_水準", "level", d1e, primary=True, note="主要（HouseholdBench 類比）：母體先驗加當月事件；05、06 月視窗沒有事件，沿用 P1")]
    if len(d1) == 6:
        specs += [ArmSpec("P1_水準", "level", d1, primary=True, note="主要：模擬(t) 直接和真實(t) 比；變化 = 模擬(t) − 真實(t−1)"),
                  ArmSpec("P1_錨定", "anchored", d1, note="次要：只有 06 到 10 月（5 次月變化）兩端都有先驗")]
    if len(d2) == 6 and p2_series:
        specs += [ArmSpec("P2_錨定", "anchored", p2_series, primary=True, note="主要：模擬(04) 用 P0；真實(t−1) + [模擬(t) − 模擬(t−1)]"),
                  ArmSpec("P2_錨定_不含04到05", "anchored", p2_series, rows=MONTHS[2:], note="04→05 一端是 P0（沒有先驗）、一端是 P2，混了兩種設定；拿掉看看")]
    main_arms = [s for s in specs if s.name in ("P0_錨定", "P1_水準", "P1E_水準", "P2_錨定")]

    def derived(suffix: str, note: str, **change) -> list[ArmSpec]:
        return [replace(s, name=f"{s.name}_{suffix}", primary=False, note=note, matrices={}, **change) for s in main_arms]

    # 以下都只描述，不給判定用語
    specs += derived("4A窗", "4A 的窗：08→09、09→10 兩次月變化（18 組，「維持不變」3.72）；只有 2 次月變化，排列檢定做不了", rows=MONTHS[-2:])
    specs += derived("有事件月份", "到達月份 07 到 10（視窗裡有事件的月份，P1E 和 P1 的提示只在這四個月不同）；只有 4 次月變化", rows=MONTHS[3:])
    specs += derived("截止前", "到達月份 05 到 07（模型知識截止日之前）", rows=MONTHS[1:4])
    specs += derived("截止後", "到達月份 08 到 10（模型知識截止日之後）；成功若只出現在截止前，要懷疑是回憶而非推論", rows=MONTHS[4:])
    specs += [replace(s, name=f"{s.name}_去偏誤", mode=f"{s.mode}_demeaned", primary=False, matrices={},
                      note="各分項扣掉模擬變化的平均（事後的描述，不是可用的預測）：看水準偏誤是否蓋掉了方向資訊")
              for s in main_arms if s.name in ("P1_水準", "P1E_水準", "P2_錨定")]
    out = {"months": MONTHS, "base": base, "n": args.n, "arms_defined": [s.name for s in specs]}
    wanted = (("P1E_水準", "P1_水準"), ("P1E_水準", "P0_錨定"), ("P1_水準", "P0_錨定"), ("P2_錨定", "P0_錨定"), ("P1E_水準", "P2_錨定"), ("P1_水準", "P2_錨定"))
    contrasts = [(a, b) for a, b in wanted if a in out["arms_defined"] and b in out["arms_defined"]]
    pairs = [(a, "P0_錨定") for a in ("P1_水準", "P1E_水準") if a in out["arms_defined"]]
    out["haiku"] = analyze(specs, MONTHS, inds, people, args.reps, 0, contrasts=contrasts, min_personas=int(0.9 * args.n), adoption=pairs)

    d0_lit = _run_dirs(p0_literal)
    if len(d0_lit) == len(MONTHS):
        lit = [ArmSpec("P0_現行路由", "anchored", d0_lit, note="敏感度：08 到 10 月帶記憶池，07→08 月混了設定改變")]
        out["p0_literal_routing"] = analyze(lit, MONTHS, inds, people, args.reps, 0)

    if args.sonnet_n:  # Sonnet 只做 P1E（跨模型檢查）：6 個月都施測（沒有 Sonnet 的 P1 可以沿用）；預算守則可能讓其餘月份改用較小的 n
        sp1e = {m: replace(c, prior="pop", **events) for m, c in cfgs(args.sonnet_n, args.sonnet_model).items() if m != MONTHS[0]}
        sp1e_fb = {m: replace(c, n=args.sonnet_fallback_n) for m, c in sp1e.items()} if args.sonnet_fallback_n else {}
        ds, used_n = {}, {}
        for m, c in sp1e.items():
            for n_used, cand in ((args.sonnet_n, c), (args.sonnet_fallback_n, sp1e_fb.get(m))):
                if cand is not None and (OUTPUTS / cand.run_id / "run.json").exists():
                    ds[m], used_n[m] = OUTPUTS / cand.run_id, n_used
                    break
        if len(ds) == 6:
            n_min = min(used_n.values())  # 混用兩種 n 時，共同的人格是前 n_min 位
            s_specs = [ArmSpec("Sonnet_P1E_水準", "level", ds, primary=True, note=f"跨模型檢查，每月的 n：{used_n}，共同人格前 {n_min} 位，只對維持不變比")]
            same = set(list(people)[:n_min])
            haiku_same = [replace(s, matrices={}, primary=False) for s in specs if s.name in ("P0_錨定", "P1E_水準")]
            out["sonnet"] = analyze(s_specs + haiku_same, MONTHS, inds, people, args.reps, 0, restrict=same,
                                    contrasts=[("Sonnet_P1E_水準", "P1E_水準")] if "P1E_水準" in out["arms_defined"] else [],
                                    min_personas=int(0.9 * n_min))
            out["sonnet"]["n_by_month"] = used_n
        else:
            out["sonnet"] = {"missing": f"Sonnet P1E 只有 {len(ds)}/6 個月完成"}

    for block in ("haiku", "p0_literal_routing", "sonnet"):
        if block not in out or "arms" not in out[block]:
            continue
        print(f"\n== {block}（人格 {out[block]['personas']}，{out[block]['reps']} 次重抽，{CI:.1f}% 區間）")
        for name, m in out[block]["arms"].items():
            if not m["pairs"]:
                print(f"{name}: 沒有可比的組")
                continue
            print(f"{name:<18} 組數 {m['pairs']:>2}  相關 {m['corr']:+.2f} [{m['corr_ci'][0]:+.2f},{m['corr_ci'][1]:+.2f}]  "
                  f"預測誤差 {m['mae_pred']:.2f} vs 維持不變 {m['mae_persistence']:.2f}（差 {m['diff']:+.2f} [{m['diff_ci'][0]:+.2f},{m['diff_ci'][1]:+.2f}]）  "
                  f"變化 SD {m['change_sd']:.2f}（真實 {m['real_change_sd']:.2f}）  方向 {m['same_direction']}/{m['moved']}  "
                  f"{perm_text(m)}  → {m.get('verdict', '（描述）')}")
        for name, c in out[block]["contrasts"].items():
            print(f"對比 {name}: 誤差差 {c['diff']:+.2f} [{c['ci'][0]:+.2f},{c['ci'][1]:+.2f}]")
    if "prior_adoption" in out["haiku"]:
        print("先驗採用度（模擬離上個月真實的距離，有先驗 ÷ 沒先驗；1＝沒理先驗，0＝照抄）：", out["haiku"]["prior_adoption"])
    if "haiku" in out:
        print("\n真實變化的有效組數：", out["haiku"]["real_effective_pairs"])
        print("只用真實資料的基準（06 到 10 月的 5 次月變化）：", out["haiku"]["real_baselines"])
    path = ROOT / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
    print(f"寫入 {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

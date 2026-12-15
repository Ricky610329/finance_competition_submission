"""台灣散戶客群組成加權：把 2024-08 急跌 run 的各客群結果，改用公開統計推出的組成重新加權（描述性）。

用法：
    uv run python scripts/experiments/tw_composition.py [run_dir] [--n-boot 2000] [--out docs/experiments/tw_composition.json]

只讀已完成的 run，不呼叫 API。客群對應是假設，各客群結果在加權前已看過，所以只描述、不判定。
來源與假設見 docs/tw-composition.md。
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import tw_crash_2024 as tc  # noqa: E402

SEGMENTS = ["young_growth", "mid_dividend", "pre_retire", "salary_dca", "social_short"]
AGE_RANGE = {"young_growth": (25, 39), "mid_dividend": (40, 54), "pre_retire": (55, 69)}
DEFAULT_RUN = ROOT / "outputs" / "invest" / "taiex_2024_crash_dall_x6_llm-ehigh_mem-ledger_tw2024"

# ---- 公開統計（來源見 docs/tw-composition.md；原始檔 data/raw/public_stats/，不進 git）----
# 年齡帶：(最小歲, 最大歲, 質量)；最大歲 100 代表開放區間
AGE_BASES: dict[str, list[tuple[int, int, float]]] = {
    # A：證交所投資人開戶數年齡分布（2024-03，自然人開戶數）。61 以上拆成 61-70（70%）與 71-100（30%），比例取自 C 的 10.42 : 4.43
    "A_account_2024-03": [(0, 19, 469_066), (20, 30, 1_533_430), (31, 40, 2_077_773), (41, 50, 2_478_189),
                          (51, 60, 2_268_413), (61, 70, 3_798_450 * 0.70), (71, 100, 3_798_450 * 0.30)],
    # C：證交所 ETF 交易人次年齡分布（2025-12，較年輕；離 2024 較遠，只當敏感度）
    "C_etf_2025-12": [(0, 20, 6.74), (21, 30, 16.17), (31, 40, 22.77), (41, 50, 22.53), (51, 60, 16.93), (61, 70, 10.42), (71, 100, 4.43)],
}
# B：整股交易戶數 30 歲以下占 20.41%（證交所，113 年）；其餘年齡帶按 A 的比例分配
B_LE30_SHARE = 0.2041
# 定期定額投資人數年齡分布（證交所，113 年 1–10 月）：用來算 25–49 歲占多少
DCA_AGE = [(0, 20, 8.54), (21, 30, 26.94), (31, 40, 26.09), (41, 50, 21.24), (51, 60, 12.32), (61, 70, 4.01), (71, 100, 0.86)]
DCA_PAYERS_2024_12 = 1_020_000  # 113 年 12 月單月定期定額扣款人數（證交所文刊中心 2026-03-05）
ACTIVE_QUARTER_2024Q3 = 3_519 + 32_482 + 5_516_198  # 第三季有交易自然人（證交所新聞稿 2024-10-15）
ACTIVE_MONTH_2024_08 = 4_246_050  # 2024-08 有交易戶數
DAYTRADE_DAILY_2024_08 = 126_401  # 2024-08 平均每日當沖戶數
EMPLOYED_INCOME_FILTER = 0.70  # 假設：25–49 歲定期定額者中，符合「受薪、月收入 3–8 萬」的比例（無統計，僅作低值情境）
SOCIAL_CENTRAL = 0.08  # 假設：月內曾當沖的人數約為日均當沖戶數的 2.7 倍（無統計）
SOCIAL_HIGH = 0.15  # 假設：高值情境（無統計）

# 真實對照（證交所，docs/tw-crash-2024.md 第 1 節）
REAL = {"S1_count_ratio": 1.467, "S1b_any_ratio": None, "S2_net_over_nav": "三大法人以外淨買（+2,246.5 億元）",
        "S3_rebound_net_over_nav": "三大法人以外淨賣（−270.0 億元）", "S4_shares_change": "融資張數 −7.0%（不同定義）"}


def mass(bands: list[tuple[int, int, float]], lo: int, hi: int) -> float:
    """年齡帶內均勻分布，取 [lo, hi]（含）歲的質量。"""
    tot = 0.0
    for a, b, m in bands:
        ov = max(0, min(hi, b) - max(lo, a) + 1)
        tot += m * ov / (b - a + 1)
    return tot


def age_bands(base: str) -> list[tuple[int, int, float]]:
    """年齡基準 A、B、C 的年齡帶（質量已換成占比）。"""
    if base == "B_wholeshare_le30":
        a = AGE_BASES["A_account_2024-03"]
        le30 = mass(a, 0, 30)
        rest = mass(a, 31, 100)
        out = [(x, y, m / le30 * B_LE30_SHARE) for x, y, m in a if y <= 30]
        out += [(x, y, m / rest * (1 - B_LE30_SHARE)) for x, y, m in a if x >= 31]
        return out
    b = AGE_BASES[base]
    tot = sum(m for _, _, m in b)
    return [(x, y, m / tot) for x, y, m in b]


def overlay_shares() -> dict[str, float]:
    """定期定額型與短線社群型占有交易自然人的比例（低／中／高）。"""
    dca25_49 = mass([(a, b, m / 100) for a, b, m in DCA_AGE], 25, 49)
    n25_49 = DCA_PAYERS_2024_12 * dca25_49
    d_mid = n25_49 / ACTIVE_QUARTER_2024Q3
    return {
        "dca_25_49_share_of_payers": dca25_49, "dca_people_25_49": n25_49,
        "dca_low": d_mid * EMPLOYED_INCOME_FILTER, "dca_central": d_mid, "dca_high": n25_49 / ACTIVE_MONTH_2024_08,
        "social_low": DAYTRADE_DAILY_2024_08 / ACTIVE_MONTH_2024_08, "social_central": SOCIAL_CENTRAL, "social_high": SOCIAL_HIGH,
    }


def compute_weights(base: str, dca: float, social: float) -> dict[str, float]:
    """客群權重（五群加總 = 1）。

    步驟：以年齡基準算 25–39、40–54、55–69 歲的占比；定期定額型從 25–49 歲、短線社群型從 20–44 歲
    按年齡質量比例抽出（占全體有交易自然人的 dca、social），抽出的人不再算在年齡群；20–24 與 70 歲以上、
    19 歲以下不屬於任何客群，最後把五群正規化。
    """
    b = age_bands(base)
    tot = mass(b, 0, 100)
    p = {s: mass(b, *AGE_RANGE[s]) / tot for s in AGE_RANGE}
    m25_49, m20_44 = mass(b, 25, 49), mass(b, 20, 44)
    yg = p["young_growth"] - dca * mass(b, 25, 39) / m25_49 - social * mass(b, 25, 39) / m20_44
    md = p["mid_dividend"] - dca * mass(b, 40, 49) / m25_49 - social * mass(b, 40, 44) / m20_44
    raw = {"young_growth": yg, "mid_dividend": md, "pre_retire": p["pre_retire"], "salary_dca": dca, "social_short": social}
    if min(raw.values()) < 0:
        raise ValueError(f"權重為負：{raw}")
    s = sum(raw.values())
    return {k: v / s for k, v in raw.items()}


def scenarios() -> dict[str, dict[str, Any]]:
    """27 種對應（3 種年齡基準 × 定期定額型 低中高 × 短線社群型 低中高）。"""
    ov = overlay_shares()
    out = {}
    for base, dl, sl in itertools.product(["A_account_2024-03", "B_wholeshare_le30", "C_etf_2025-12"], ["low", "central", "high"], ["low", "central", "high"]):
        name = f"{base}|dca_{dl}|social_{sl}"
        out[name] = {"base": base, "dca": dl, "social": sl, "weights": compute_weights(base, ov[f"dca_{dl}"], ov[f"social_{sl}"])}
    return out


CENTRAL = "A_account_2024-03|dca_central|social_central"


# ---- 加權指標 ----

def seg_arrays(ps: pd.DataFrame) -> dict[str, np.ndarray]:
    """每客群的加總向量（SUM_COLS 順序）。"""
    return {s: ps[ps["segment"] == s][tc.SUM_COLS].to_numpy(float) for s in SEGMENTS}


def weighted_metrics(seg_sums: dict[str, np.ndarray], w: dict[str, float]) -> dict[str, float]:
    """seg_sums：{客群: 加總向量}；w：客群權重。

    S1、S1b：加權的「每代理人每天」交易率，急跌日 ÷ 前 20 天。
    S2、S3：頭數加權 = 各群（淨流向 ÷ 總資產）按人數權重平均；金額加權 = 以各群每位代理人的總資產當權重。
    S4：各群股數變化按人數權重平均。
    """
    ix = {c: i for i, c in enumerate(tc.SUM_COLS)}
    d = tc._div  # noqa: SLF001
    num = {k: 0.0 for k in ("cn", "pn", "ca", "pa", "s2", "s3", "s4", "net", "nav", "net3")}
    for s in SEGMENTS:
        v = seg_sums[s].sum(0)
        wt = w[s]
        num["cn"] += wt * d(v[ix["crash_n"]], v[ix["crash_ad"]])
        num["pn"] += wt * d(v[ix["pre_n"]], v[ix["pre_ad"]])
        num["ca"] += wt * d(v[ix["crash_any"]], v[ix["crash_ad"]])
        num["pa"] += wt * d(v[ix["pre_any"]], v[ix["pre_ad"]])
        num["s2"] += wt * d(v[ix["crash_net"]], v[ix["nav_base"]])
        num["s3"] += wt * d(v[ix["reb_net"]], v[ix["nav_base"]])
        num["s4"] += wt * (d(v[ix["sh_reb"]], v[ix["sh_base"]]) - 1.0)
        # 金額加權：權重 × 每位代理人的平均淨流向 ÷ 權重 × 每位代理人的平均總資產；代理人數 = 急跌兩天的代理人天數 ÷ 2
        n_ag = v[ix["crash_ad"]] / len(tc.CRASH_DAYS)
        num["net"] += wt * d(v[ix["crash_net"]], n_ag)
        num["net3"] += wt * d(v[ix["reb_net"]], n_ag)
        num["nav"] += wt * d(v[ix["nav_base"]], n_ag)
    return {
        "S1_count_ratio": d(num["cn"], num["pn"]),
        "S1b_any_ratio": d(num["ca"], num["pa"]),
        "crash_trade_share": num["ca"], "pre_trade_share": num["pa"],
        "S2_net_over_nav": num["s2"],
        "S2_dollar_weighted": d(num["net"], num["nav"]),
        "S3_rebound_net_over_nav": num["s3"],
        "S3_dollar_weighted": d(num["net3"], num["nav"]),
        "S4_shares_change": num["s4"],
    }


def pooled_as_run(seg_sums: dict[str, np.ndarray]) -> dict[str, float]:
    """原跑法：全部代理人合併（人數相同、總資產加權）。"""
    tot = sum(v.sum(0) for v in seg_sums.values())
    return tc.stats_from(dict(zip(tc.SUM_COLS, tot)))


def bootstrap_weighted(seg_sums: dict[str, np.ndarray], weights: dict[str, dict[str, float]], n_boot: int, seed: int) -> dict[str, Any]:
    """分層人格 bootstrap（每群內重抽人格）。同一組重抽同時套用所有權重，所以各權重間可以比較。"""
    rng = np.random.default_rng(seed)
    keys = list(weights)
    draws: dict[str, dict[str, list[float]]] = {k: {} for k in keys}
    extra: dict[str, list[float]] = {"as_run_S2": [], "equal_S2": []}
    eq = {s: 1 / len(SEGMENTS) for s in SEGMENTS}
    for _ in range(n_boot):
        bs = {s: a[rng.integers(0, len(a), len(a))] for s, a in seg_sums.items()}
        extra["as_run_S2"].append(pooled_as_run(bs)["S2_net_over_nav"])
        extra["equal_S2"].append(weighted_metrics(bs, eq)["S2_net_over_nav"])
        for k in keys:
            for m, v in weighted_metrics(bs, weights[k]).items():
                draws[k].setdefault(m, []).append(v)
    return {"draws": draws, "extra": extra}


def ci(x: list[float]) -> list[float]:
    a = np.asarray(x, float)
    a = a[np.isfinite(a)]
    return np.percentile(a, [2.5, 97.5]).tolist() if len(a) else [float("nan")] * 2


def simplex_flip(seg_sums: dict[str, np.ndarray], step: float = 0.05) -> dict[str, Any]:
    """對所有權重（單純形、格距 step）看 S2 的符號；並給出 pre_retire 與 social_short 合計權重的臨界值。"""
    n = int(round(1 / step))
    neg = tot = 0
    s2 = {s: weighted_metrics(seg_sums, {k: float(k == s) for k in SEGMENTS})["S2_net_over_nav"] for s in SEGMENTS}
    for comp in itertools.product(range(n + 1), repeat=len(SEGMENTS) - 1):
        if sum(comp) > n:
            continue
        w = [c * step for c in comp] + [(n - sum(comp)) * step]
        tot += 1
        neg += sum(wi * s2[s] for wi, s in zip(w, SEGMENTS)) < 0
    return {"step": step, "n_weightings": tot, "share_net_sell": neg / tot, "segment_S2": s2}


def breakeven(seg_sums: dict[str, np.ndarray], w0: dict[str, float]) -> dict[str, float]:
    """以中心權重為底，其餘三群（年輕成長、配息、定期定額）維持中心權重的相對比例。

    社群短線型權重設 0 時，S2（頭數加權）是多少；再把屆退保守型權重降到多少，S2 才會翻正。
    """
    s2 = {s: weighted_metrics(seg_sums, {k: float(k == s) for k in SEGMENTS})["S2_net_over_nav"] for s in SEGMENTS}
    others = ["young_growth", "mid_dividend", "salary_dca"]
    base = sum(w0[k] * s2[k] for k in others) / sum(w0[k] for k in others)  # 其餘三群的加權平均
    pr = s2["pre_retire"]

    def f(y: float) -> float:  # 社群 = 0、屆退 = y
        return y * pr + (1 - y) * base

    y_star = base / (base - pr) if base != pr else float("nan")  # f(y) = 0 的 y
    return {"S2_social0_central_pr": f(w0["pre_retire"]), "S2_social0_pr0": f(0.0), "others_avg_S2": base,
            "pre_retire_weight_flip_when_social0": y_star, "central_pre_retire": w0["pre_retire"]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", nargs="?", default=str(DEFAULT_RUN))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "docs" / "experiments" / "tw_composition.json"))
    args = ap.parse_args(argv)

    run_dir = Path(args.run_dir)
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    if run.get("status") != "complete":
        print(f"run 尚未完成：{run.get('status')}", file=sys.stderr)
        return 1
    dec, led = tc.load_run(run_dir)
    ps = tc.persona_sums(dec, led)
    seg_sums = seg_arrays(ps)
    sc = scenarios()
    wts = {k: v["weights"] for k, v in sc.items()}
    eq = {s: 1 / len(SEGMENTS) for s in SEGMENTS}
    allw = {"equal": eq, **wts}
    bt = bootstrap_weighted(seg_sums, allw, args.n_boot, args.seed)

    metrics = list(weighted_metrics(seg_sums, eq))
    point = {k: weighted_metrics(seg_sums, w) for k, w in allw.items()}
    as_run = pooled_as_run(seg_sums)
    intervals = {k: {m: ci(bt["draws"][k][m]) for m in metrics} for k in allw}

    grid_keys = list(wts)
    grid_range = {m: {"min": min(point[k][m] for k in grid_keys), "max": max(point[k][m] for k in grid_keys)} for m in metrics}
    grid_s2_neg_point = sum(point[k]["S2_net_over_nav"] < 0 for k in grid_keys)
    grid_s2_dollar_neg_point = sum(point[k]["S2_dollar_weighted"] < 0 for k in grid_keys)
    # 把 bootstrap 抽樣與 27 種權重合併：S2 < 0 的比例
    pooled_draws = np.concatenate([np.asarray(bt["draws"][k]["S2_net_over_nav"]) for k in grid_keys])
    grid_pooled = {"S2_neg_share": float((pooled_draws < 0).mean()), "S2_ci": ci(pooled_draws.tolist())}
    sign_by_scenario = {k: ci(bt["draws"][k]["S2_net_over_nav"]) for k in grid_keys}
    ci_excl_0 = {k: ("負" if v[1] < 0 else "正" if v[0] > 0 else "含 0") for k, v in sign_by_scenario.items()}

    out = {
        "note": "描述性：各客群結果已先看過，客群對應是假設；不下成功或較差的判定（docs/tw-composition.md）",
        "run_id": run["run_id"], "n_boot": args.n_boot, "overlay_shares": overlay_shares(),
        "by_segment_as_run": {s: tc.stats_from(pd.Series(dict(zip(tc.SUM_COLS, seg_sums[s].sum(0))))) for s in SEGMENTS},
        "as_run_pooled": as_run, "as_run_pooled_ci": {"S2_net_over_nav": ci(bt["extra"]["as_run_S2"])},
        "equal_weights_S2_ci": ci(bt["extra"]["equal_S2"]),
        "central_scenario": CENTRAL, "scenarios": {k: {"base": v["base"], "dca": v["dca"], "social": v["social"], "weights": v["weights"]} for k, v in sc.items()},
        "equal": {"weights": eq, "point": point["equal"], "ci": intervals["equal"]},
        "central": {"weights": wts[CENTRAL], "point": point[CENTRAL], "ci": intervals[CENTRAL]},
        "grid_range_point": grid_range,
        "grid_weights_range": {s: {"min": min(w[s] for w in wts.values()), "max": max(w[s] for w in wts.values())} for s in SEGMENTS},
        "grid_S2_negative_scenarios_point": grid_s2_neg_point, "grid_S2_dollar_negative_scenarios_point": grid_s2_dollar_neg_point,
        "grid_n": len(grid_keys), "grid_pooled": grid_pooled, "grid_S2_ci_class": ci_excl_0,
        "per_scenario_point": {k: point[k] for k in grid_keys},
        "simplex": simplex_flip(seg_sums), "breakeven": breakeven(seg_sums, wts[CENTRAL]), "real": REAL,
    }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"寫入 {args.out}")
    print("權重（中心）：", {k: round(v, 3) for k, v in wts[CENTRAL].items()})
    for name, pt, c in [("原跑法", as_run, None), ("等權", point["equal"], intervals["equal"]), ("台灣中心", point[CENTRAL], intervals[CENTRAL])]:
        print(f"{name}: S1 {pt['S1_count_ratio']:.2f}, S2 {pt['S2_net_over_nav']:+.4f}" + (f" {c['S2_net_over_nav']}" if c else ""))
    print("27 種權重 S2 為負的數量：", grid_s2_neg_point, "；合併 bootstrap 為負比例", round(grid_pooled["S2_neg_share"], 3))
    return 0


if __name__ == "__main__":
    sys.exit(main())

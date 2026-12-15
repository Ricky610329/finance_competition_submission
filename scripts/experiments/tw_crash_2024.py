"""台灣 2024-08 急跌：AI 代理人的每日指標（事先登錄見 docs/tw-crash-2024.md）。

用法：
    uv run python scripts/experiments/tw_crash_2024.py outputs/invest/<run_id> [--n-boot 2000] [--out docs/experiments/tw_crash_2024.json]
    uv run python scripts/experiments/tw_crash_2024.py explore outputs/invest/<run_id>   # 事後探索 → tw_crash_2024_explore.json

只讀已完成的 run（decisions.jsonl、ledger.jsonl），不呼叫 API。區間用人格層級的 bootstrap。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

# 窗口（第 n 天；第 34 天 = 2024-08-02、第 35 天 = 08-05、第 36 天 = 08-06）
CRASH_DAYS = (34, 35)
PRE_DAYS = tuple(range(14, 34))  # 08-02 之前的 20 個交易日（07-03 到 08-01）
BASE_DAY = 33  # 急跌前最後一天（08-01）收盤
REBOUND_DAY = 36

# 證交所的對照目標（docs/tw-crash-2024.md 第 1 節）
TARGETS = {
    "T1_count_ratio": 1.467,
    "T1b_value_ratio": 1.185,
    "T2_non_institutional_net_e8": 2246.5,  # 08-02 + 08-05，三大法人以外淨買（億元）
    "T3_rebound_net_e8": -270.0,
    "T4_margin_units_change": -0.070,
}

SUM_COLS = ["pre_n", "pre_any", "pre_ad", "crash_n", "crash_any", "crash_ad", "crash_net", "reb_net", "nav_base", "sh_base", "sh_reb", "invalid", "decisions"]


def load_run(run_dir: Path | str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """讀 decisions 與 ledger，回傳每個代理人每天一列的兩張表。"""
    run_dir = Path(run_dir)
    rows = []
    with open(run_dir / "decisions.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            fills = (d.get("execution") or {}).get("fills") or []
            rows.append({
                "day": int(d["day"]), "agent": d["agent_id"], "persona": d["persona_id"], "segment": d["segment"],
                "valid": bool(d.get("valid", True)), "n": len(fills),
                "buy": float(sum(x["gross"] for x in fills if x["side"] == "buy")),
                "sell": float(sum(x["gross"] for x in fills if x["side"] == "sell")),
            })
    dec = pd.DataFrame(rows)
    lrows = []
    with open(run_dir / "ledger.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            shares = sum(float(p.get("shares", 0)) for p in (r.get("positions") or {}).values())
            lrows.append({"day": int(r["day"]), "agent": r["agent_id"], "persona": r["persona_id"], "segment": r["segment"], "nav": float(r["nav"]), "shares": shares})
    led = pd.DataFrame(lrows)
    return dec, led


def persona_sums(dec: pd.DataFrame, led: pd.DataFrame) -> pd.DataFrame:
    """每位人格的各項加總（重複合併在同一位人格底下）。"""
    dec = dec.copy()
    dec["net"] = dec["buy"] - dec["sell"]
    dec["any"] = (dec["n"] > 0).astype(float)
    pre = dec[dec["day"].isin(PRE_DAYS)]
    cr = dec[dec["day"].isin(CRASH_DAYS)]
    rb = dec[dec["day"] == REBOUND_DAY]
    g = lambda df, col: df.groupby("persona")[col].sum()  # noqa: E731
    out = pd.DataFrame({
        "pre_n": g(pre, "n"), "pre_any": g(pre, "any"), "pre_ad": pre.groupby("persona").size(),
        "crash_n": g(cr, "n"), "crash_any": g(cr, "any"), "crash_ad": cr.groupby("persona").size(),
        "crash_net": g(cr, "net"), "reb_net": g(rb, "net"),
        "invalid": (~dec["valid"]).groupby(dec["persona"]).sum(), "decisions": dec.groupby("persona").size(),
    })
    lb = led[led["day"] == BASE_DAY].groupby("persona")
    lr = led[led["day"] == REBOUND_DAY].groupby("persona")
    out["nav_base"] = lb["nav"].sum()
    out["sh_base"] = lb["shares"].sum()
    out["sh_reb"] = lr["shares"].sum()
    seg = dec.groupby("persona")["segment"].first()
    out = out.reindex(columns=SUM_COLS).fillna(0.0)
    out["segment"] = seg
    return out


def _div(a: float, b: float) -> float:
    return float(a / b) if b else float("nan")


def stats_from(s: pd.Series | dict[str, float]) -> dict[str, float]:
    """由加總算指標（S1 到 S4）。"""
    return {
        "S1_count_ratio": _div(_div(s["crash_n"], s["crash_ad"]), _div(s["pre_n"], s["pre_ad"])),
        "S1b_any_ratio": _div(_div(s["crash_any"], s["crash_ad"]), _div(s["pre_any"], s["pre_ad"])),
        "S2_net_over_nav": _div(s["crash_net"], s["nav_base"]),
        "S3_rebound_net_over_nav": _div(s["reb_net"], s["nav_base"]),
        "S4_shares_change": _div(s["sh_reb"], s["sh_base"]) - 1.0,
        "crash_trade_share": _div(s["crash_any"], s["crash_ad"]),
        "pre_trade_share": _div(s["pre_any"], s["pre_ad"]),
    }


def bootstrap(ps: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict[str, dict[str, float]]:
    """人格層級 bootstrap：每次重抽人格、加總後算指標。"""
    arr = ps[SUM_COLS].to_numpy(float)
    rng = np.random.default_rng(seed)
    n = len(arr)
    point = stats_from(dict(zip(SUM_COLS, arr.sum(0))))
    draws: dict[str, list[float]] = {k: [] for k in point}
    for _ in range(n_boot):
        tot = arr[rng.integers(0, n, n)].sum(0)
        for k, v in stats_from(dict(zip(SUM_COLS, tot))).items():
            draws[k].append(v)
    out = {}
    for k, v in point.items():
        x = np.asarray(draws[k], float)
        x = x[np.isfinite(x)]
        lo, hi = (np.percentile(x, [2.5, 97.5]).tolist() if len(x) else [float("nan")] * 2)
        out[k] = {"value": v, "lo": lo, "hi": hi}
    return out


def judge(res: dict[str, dict[str, float]]) -> dict[str, str]:
    """事先寫定的判定（docs/tw-crash-2024.md 第 4 節）。"""
    s1, s2 = res["S1_count_ratio"], res["S2_net_over_nav"]
    r1 = "一致（交易放大）" if s1["lo"] > 1 else "不一致或無法判定"
    if s2["lo"] > 0:
        r2 = "一致（淨買）"
    elif s2["hi"] < 0:
        r2 = "方向相反（淨賣）"
    else:
        r2 = "無法判定（區間含 0）"
    overall = "成立" if r1.startswith("一致") and r2.startswith("一致") else "不成立"
    return {"R1": r1, "R2": r2, "overall": overall}


# ---- 探索（事後，不判定；docs/tw-crash-2024.md 第 5.2 節、第 6 節）----

# 證交所 BFI82U「三大法人合計」淨買賣（億元），2020 年 C0 run 裡加權指數單日跌 3% 以上的 6 天。
# 原始檔 data/raw/public_stats/twse_2020_crash_days/（不進 git），2026-11-17 在看過 2024 年結果之後才下載。
TWSE_2020_INST_NET_E8 = {
    "2020-01-30": -267.6, "2020-03-09": -601.3, "2020-03-12": -451.6,
    "2020-03-16": -374.2, "2020-03-19": -237.1, "2020-03-23": -209.8,
}
FORUM_WORDS = ("討論區", "社群", "出場")


def segment_breakdown(dec: pd.DataFrame, led: pd.DataFrame) -> dict[str, Any]:
    """各客群在急跌日的買、賣、淨流向與總資產占比；各人格的方向；逐日的淨流向。"""
    dec = dec.copy()
    dec["net"] = dec["buy"] - dec["sell"]
    nav = led[led["day"] == BASE_DAY].groupby("segment")["nav"].sum()
    pnav = led[led["day"] == BASE_DAY].groupby("persona")["nav"].sum()
    cr = dec[dec["day"].isin(CRASH_DAYS)]
    pre = dec[dec["day"].isin(PRE_DAYS)]
    seg: dict[str, Any] = {}
    for s, g in cr.groupby("segment"):
        pn = g.groupby("persona")["net"].sum() / pnav.reindex(g["persona"].unique())
        p = pre[pre["segment"] == s]
        seg[s] = {
            "buy": float(g["buy"].sum()), "sell": float(g["sell"].sum()), "net": float(g["net"].sum()),
            "nav_base": float(nav[s]), "nav_share": float(nav[s] / nav.sum()), "net_over_nav": float(g["net"].sum() / nav[s]),
            "net_over_nav_by_day": {int(d): float(x["net"].sum() / nav[s]) for d, x in dec[(dec["segment"] == s) & dec["day"].isin((*CRASH_DAYS, REBOUND_DAY))].groupby("day")},
            "pre_fills": int(p["n"].sum()), "pre_agent_days": int(len(p)), "crash_fills": int(g["n"].sum()), "crash_agent_days": int(len(g)),
            "personas_net_buy": int((pn > 0).sum()), "personas_net_sell": int((pn < 0).sum()),
        }
    total_net = sum(v["net"] for v in seg.values())
    for v in seg.values():
        v["share_of_total_net"] = v["net"] / total_net if total_net else float("nan")
    navall = led[led["day"] == BASE_DAY]["nav"].sum()
    by_day = {}
    for d in range(BASE_DAY, REBOUND_DAY + 2):
        x = dec[dec["day"] == d]
        if len(x):
            by_day[int(d)] = {"trade_share": float((x["n"] > 0).mean()), "buy": float(x["buy"].sum()), "sell": float(x["sell"].sum()), "net_over_nav": float(x["net"].sum() / navall)}

    def excl(drop: tuple[str, ...]) -> float:
        k = [s for s in seg if s not in drop]
        return sum(seg[s]["net"] for s in k) / sum(seg[s]["nav_base"] for s in k)

    agents = cr.groupby("agent")["net"].sum()
    return {
        "by_segment": seg, "by_day": by_day,
        "S2_excluding": {"social_short": excl(("social_short",)), "social_short+pre_retire": excl(("social_short", "pre_retire"))},
        "agents_crash_net": {"buy": int((agents > 0).sum()), "sell": int((agents < 0).sum()), "zero": int((agents == 0).sum())},
    }


def forum_mentions(run_dir: Path | str, days: tuple[int, ...] = (*CRASH_DAYS, REBOUND_DAY)) -> dict[str, dict[str, list[int]]]:
    """理由裡提到討論區、社群、出場的次數：{天: {"客群|動作": [提到, 總數]}}。理由是生成文字，只當描述。"""
    out: dict[str, dict[str, list[int]]] = {}
    with open(Path(run_dir) / "decisions.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["day"] not in days:
                continue
            fills = (d.get("execution") or {}).get("fills") or []
            side = "+".join(sorted({x["side"] for x in fills})) or "hold"
            c = out.setdefault(str(d["day"]), {}).setdefault(f"{d['segment']}|{side}", [0, 0])
            c[0] += int(any(w in (d.get("reason") or "") for w in FORUM_WORDS))
            c[1] += 1
    return out


def dev_2020(run_dir: Path | str) -> dict[str, Any]:
    """2020 年 C0 run（開發資料）在加權指數單日跌 3% 以上那幾天的淨流向，和證交所三大法人以外對照。"""
    sys.path.insert(0, str(ROOT / "src"))
    from invest.market import load_market

    m = load_market("taiex_replay")
    run_dir = Path(run_dir)
    mk = {r["day"]: r for r in (json.loads(x) for x in open(run_dir / "market.jsonl", encoding="utf-8"))}
    dec, led = load_run(run_dir)
    dec["net"] = dec["buy"] - dec["sell"]
    navd = led.groupby("day")["nav"].sum()
    rows = []
    for d in sorted(k for k, r in mk.items() if r["assets"][0]["change_pct"] <= -3):
        date = str(m.dates[m.warmup + d])[:10]
        x = dec[dec["day"] == d]
        inst = TWSE_2020_INST_NET_E8.get(date)
        rows.append({"day": d, "date": date, "index_change_pct": mk[d]["assets"][0]["change_pct"],
                     "agent_net_over_prev_nav": float(x["net"].sum() / navd[d - 1]), "agent_trade_share": float((x["n"] > 0).mean()),
                     "twse_non_institutional_net_e8": -inst if inst is not None else None})
    return {"run_id": run_dir.name, "days": rows,
            "agent_net_sell_days": sum(r["agent_net_over_prev_nav"] < 0 for r in rows),
            "twse_non_institutional_buy_days": sum((r["twse_non_institutional_net_e8"] or 0) > 0 for r in rows)}


def explore_main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="事後探索（不判定）")
    ap.add_argument("run_dir")
    ap.add_argument("--dev2020", default=str(ROOT / "outputs" / "invest" / "taiex_replay_dall_x2_llm-ehigh_mem-ledger_c0"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "experiments" / "tw_crash_2024_explore.json"))
    args = ap.parse_args(argv)
    dec, led = load_run(args.run_dir)
    out: dict[str, Any] = {"note": "事後探索，不判定；判定只看 tw_crash_2024.json", **segment_breakdown(dec, led),
                           "forum_mentions": forum_mentions(args.run_dir)}
    if Path(args.dev2020).exists():
        out["dev_2020"] = dev_2020(args.dev2020)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"寫入 {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["explore"]:
        return explore_main(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "docs" / "experiments" / "tw_crash_2024.json"))
    args = ap.parse_args(argv)

    run_dir = Path(args.run_dir)
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    if run.get("status") != "complete":
        print(f"run 尚未完成：{run.get('status')}", file=sys.stderr)
        return 1
    dec, led = load_run(run_dir)
    ps = persona_sums(dec, led)
    res = bootstrap(ps, args.n_boot, args.seed)
    verdict = judge(res)
    by_seg = {seg: stats_from(g[SUM_COLS].sum()) for seg, g in ps.groupby("segment")}
    invalid_rate = float(ps["invalid"].sum() / ps["decisions"].sum())
    out = {
        "run_id": run["run_id"], "targets": TARGETS, "n_personas": int(len(ps)), "n_agents": int(dec["agent"].nunique()),
        "invalid_rate": invalid_rate, "metrics": res, "verdict": verdict, "by_segment": by_seg,
        "net_crash_value": float(ps["crash_net"].sum()), "nav_base_value": float(ps["nav_base"].sum()),
        "usage": run.get("usage"),
    }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"寫入 {args.out}")
    print(f"人格 {len(ps)}、代理人 {out['n_agents']}、不合格率 {invalid_rate:.3%}")
    for k, v in res.items():
        print(f"  {k}: {v['value']:.4f} [{v['lo']:.4f}, {v['hi']:.4f}]")
    print("判定：", verdict)
    for seg, v in by_seg.items():
        print(f"  {seg}: S1 {v['S1_count_ratio']:.2f}、S2 {v['S2_net_over_nav']:+.4f}、S3 {v['S3_rebound_net_over_nav']:+.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""多日投資模擬的指標：只從交易紀錄與帳本計算，代理人的 prompt 裡不提任何一項。

| 指標 | 定義 |
|---|---|
| 處分效果 | Odean (1998)：每個有賣出的日子，對當時每一檔持股，依成交價和平均成本比較，分成已實現獲利（RG）、已實現虧損（RL）、帳面獲利（PG）、帳面虧損（PL）。PGR = RG/(RG+PG)、PLR = RL/(RL+PL)；報告 PGR − PLR 與 PGR/PLR。區間以人格為單位重抽（同一人格的重複一起抽） |
| 交易頻率 | 有成交的日子 ÷ 天數；周轉率 = 成交金額 ÷ 2 ÷ 平均淨值，換算成每 20 個交易日 |
| 交易與報酬 | 時間加權報酬（扣成本，薪水入帳不算報酬）減去「起始部位一路持有」的報酬；和交易頻率的相關（Barber 與 Odean 的方向：交易越多、相對報酬越差） |
| 信心與報酬 | 有成交的決策：信心和之後 h 天的報酬（買進看標的漲跌、賣出看反向）的相關；代理人層級：平均信心與交易頻率的相關 |
| 損益後的行為 | 過去 L 天帳戶報酬 > +1% 為賺錢、< −1% 為虧錢；比較之後 H 天的交易頻率與股票占比的變化 |
| 可重複性 | 同一設定的不同重複（reps）之間，各客群指標的標準差 |
| 不合格率 | 不合格的決策 ÷ 全部決策，依原因拆開 |
| 記憶失真率 | 反思中提到標的的心得，和帳本不一致的比例 |
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .ledger import Costs, Ledger

EPS = 1e-9


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def load_run(run_dir: Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    return {
        "dir": run_dir,
        "meta": json.loads((run_dir / "run.json").read_text(encoding="utf-8")),
        "decisions": read_jsonl(run_dir / "decisions.jsonl"),
        "ledger": read_jsonl(run_dir / "ledger.jsonl"),
        "memory": read_jsonl(run_dir / "memory.jsonl"),
        "market": read_jsonl(run_dir / "market.jsonl"),
    }


# ---------------------------------------------------------------- 處分效果

def disposition_counts(decisions: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """每位代理人的 RG、RL、PG、PL（Odean 1998 的算法）。價格等於平均成本的持股不計。"""
    rows = defaultdict(lambda: {"RG": 0, "RL": 0, "PG": 0, "PL": 0})
    keys = {}
    for d in decisions:
        ex = d.get("execution") or {}
        fills = ex.get("fills") or []
        sold = {f["asset"] for f in fills if f["side"] == "sell"}
        aid = d["agent_id"]
        keys[aid] = (d["persona_id"], d["segment"], d["rep"])
        _ = rows[aid]
        if not sold:
            continue
        for asset, pos in (ex.get("positions_before") or {}).items():
            if pos["shares"] <= 0:
                continue
            gain, loss = pos["price"] > pos["avg_cost"] + EPS, pos["price"] < pos["avg_cost"] - EPS
            if asset in sold:
                rows[aid]["RG"] += gain
                rows[aid]["RL"] += loss
            else:
                rows[aid]["PG"] += gain
                rows[aid]["PL"] += loss
    out = pd.DataFrame([{"agent_id": a, "persona_id": keys[a][0], "segment": keys[a][1], "rep": keys[a][2], **c}
                        for a, c in rows.items()])
    return out if len(out) else pd.DataFrame(columns=["agent_id", "persona_id", "segment", "rep", "RG", "RL", "PG", "PL"])


def pgr_plr(counts: pd.DataFrame | Mapping[str, float]) -> dict[str, float]:
    if isinstance(counts, pd.DataFrame):
        c = {k: float(counts[k].sum()) for k in ("RG", "RL", "PG", "PL")}
    else:
        c = {k: float(counts[k]) for k in ("RG", "RL", "PG", "PL")}
    pgr = c["RG"] / (c["RG"] + c["PG"]) if c["RG"] + c["PG"] else float("nan")
    plr = c["RL"] / (c["RL"] + c["PL"]) if c["RL"] + c["PL"] else float("nan")
    return {**c, "PGR": pgr, "PLR": plr, "diff": pgr - plr, "ratio": pgr / plr if plr else float("nan")}


def bootstrap_disposition(counts: pd.DataFrame, n_boot: int = 2000, seed: int = 0, level: float = 0.95
                          ) -> dict[str, float]:
    """以人格為單位重抽（同一人格的各重複一起抽），PGR − PLR 的區間。"""
    point = pgr_plr(counts)
    if counts.empty:
        return {**point, "lo": float("nan"), "hi": float("nan")}
    by_p = counts.groupby("persona_id")[["RG", "RL", "PG", "PL"]].sum()
    arr = by_p.to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    sums = arr[idx].sum(axis=1)  # (n_boot, 4)
    with np.errstate(invalid="ignore", divide="ignore"):
        pgr = sums[:, 0] / (sums[:, 0] + sums[:, 2])
        plr = sums[:, 1] / (sums[:, 1] + sums[:, 3])
    diff = pgr - plr
    diff = diff[np.isfinite(diff)]
    a = (1 - level) / 2
    lo, hi = (np.quantile(diff, [a, 1 - a]) if len(diff) else (float("nan"), float("nan")))
    return {**point, "lo": float(lo), "hi": float(hi)}


# ---------------------------------------------------------------- 報酬

def returns_frame(ledger: Iterable[Mapping[str, Any]], initial_nav: Mapping[str, float]) -> pd.DataFrame:
    """每人每天的時間加權報酬：r = (淨值 − 當天入帳) ÷ 前一天淨值 − 1；gross 把當天的手續費與稅加回去。"""
    df = pd.DataFrame([{"day": r["day"], "agent_id": r["agent_id"], "persona_id": r["persona_id"], "segment": r["segment"],
                        "rep": r["rep"], "nav": r["nav"], "cash": r["cash"], "equity_share": r["equity_share"],
                        "deposits": r["deposits"], "costs": r["fees"] + r["taxes"]} for r in ledger])
    if df.empty:
        return df
    df = df.sort_values(["agent_id", "day"]).reset_index(drop=True)
    g = df.groupby("agent_id")
    first = df["agent_id"].map(initial_nav)
    prev_nav = g["nav"].shift(1).fillna(first)
    capital = df["agent_id"].map(lambda a: initial_nav[a])
    prev_dep = g["deposits"].shift(1).fillna(capital)
    prev_cost = g["costs"].shift(1).fillna(0.0)
    flow = df["deposits"] - prev_dep
    df["ret"] = (df["nav"] - flow) / prev_nav - 1
    df["ret_gross"] = (df["nav"] + (df["costs"] - prev_cost) - flow) / prev_nav - 1
    return df


def passive_nav(meta: Mapping[str, Any], market: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """對照組：起始部位一路持有不交易（照樣領配息、利息與薪水入帳）。"""
    costs = Costs(**{k: v for k, v in meta["costs"].items()})
    kinds, rate = meta["market"]["kinds"], meta["market"]["cash_rate"]
    rows = []
    for a in meta["agents"]:
        led = Ledger(a["cash"], costs, kinds)
        led.deposits = a["capital"]
        for code, pos in a["positions"].items():
            led.seed_position(code, pos["shares"], pos["avg_cost"])
        inflow = a.get("inflow") or {}
        for m in market:
            led.accrue_interest(rate)
            led.pay_dividends(m.get("dividends") or {})
            if inflow.get("amount") and m["day"] % int(inflow.get("every", 20)) == 0:
                led.deposit(float(inflow["amount"]))
            rows.append({"day": m["day"], "agent_id": a["agent_id"], "nav": led.nav(m["prices"]), "deposits": led.deposits})
    return pd.DataFrame(rows)


def _twr(df: pd.DataFrame, initial: Mapping[str, float]) -> pd.Series:
    df = df.sort_values(["agent_id", "day"])
    g = df.groupby("agent_id")
    prev_nav = g["nav"].shift(1).fillna(df["agent_id"].map(initial))
    prev_dep = g["deposits"].shift(1).fillna(df["agent_id"].map(initial))
    r = (df["nav"] - (df["deposits"] - prev_dep)) / prev_nav - 1
    return (1 + r).groupby(df["agent_id"]).prod() - 1


# ---------------------------------------------------------------- 代理人層級

def agent_table(run: Mapping[str, Any], horizon: int = 5) -> pd.DataFrame:
    meta, decisions = run["meta"], run["decisions"]
    initial = {a["agent_id"]: float(a["capital"]) for a in meta["agents"]}
    rf = returns_frame(run["ledger"], initial)
    days = rf["day"].max() if len(rf) else 0
    net = (1 + rf["ret"]).groupby(rf["agent_id"]).prod() - 1
    gross = (1 + rf["ret_gross"]).groupby(rf["agent_id"]).prod() - 1
    passive = _twr(passive_nav(meta, run["market"]), initial)
    mean_nav = rf.groupby("agent_id")["nav"].mean()
    rows = []
    by_agent = defaultdict(list)
    for d in decisions:
        by_agent[d["agent_id"]].append(d)
    for a in meta["agents"]:
        aid = a["agent_id"]
        ds = by_agent.get(aid, [])
        fills = [f for d in ds for f in (d.get("execution") or {}).get("fills", [])]
        trade_days = sum(1 for d in ds if (d.get("execution") or {}).get("fills"))
        conf = [d["confidence"] for d in ds if d.get("confidence") is not None and d["valid"]]
        rows.append({
            "agent_id": aid, "persona_id": a["persona_id"], "segment": a["segment"], "rep": a["rep"],
            "days": len(ds), "trade_days": trade_days, "trade_freq": trade_days / len(ds) if ds else float("nan"),
            "fills": len(fills),
            "turnover_20d": (sum(f["gross"] for f in fills) / 2 / mean_nav.get(aid, np.nan)) * 20 / max(days, 1),
            "net_return": net.get(aid, np.nan), "gross_return": gross.get(aid, np.nan),
            "passive_return": passive.get(aid, np.nan),
            "mean_confidence": float(np.mean(conf)) if conf else float("nan"),
            "invalid_rate": sum(1 for d in ds if not d["valid"]) / len(ds) if ds else float("nan"),
        })
    out = pd.DataFrame(rows)
    out["excess_vs_passive"] = out["net_return"] - out["passive_return"]
    out["cost_drag"] = out["gross_return"] - out["net_return"]
    return out


def corr(x: Sequence[float], y: Sequence[float]) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return float("nan")
    return float(np.corrcoef(x[ok], y[ok])[0, 1])


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    x, y = pd.Series(x, dtype=float), pd.Series(y, dtype=float)
    ok = x.notna() & y.notna()
    return corr(x[ok].rank().to_numpy(), y[ok].rank().to_numpy())


def confidence_outcomes(decisions: Iterable[Mapping[str, Any]], market: Sequence[Mapping[str, Any]], horizon: int = 5
                        ) -> pd.DataFrame:
    """每筆成交：決策的信心，以及之後 horizon 天的報酬（買進 = 標的漲跌；賣出 = 反向）。超出行情範圍的不計。"""
    prices = {m["day"]: m["prices"] for m in market}
    last = max(prices) if prices else 0
    rows = []
    for d in decisions:
        ex = d.get("execution") or {}
        for f in ex.get("fills") or []:
            day = ex.get("day", d["day"])
            if day + horizon > last or d.get("confidence") is None:
                continue
            r = prices[day + horizon][f["asset"]] / prices[day][f["asset"]] - 1
            rows.append({"agent_id": d["agent_id"], "segment": d["segment"], "day": day, "asset": f["asset"],
                         "side": f["side"], "confidence": d["confidence"], "fwd": r if f["side"] == "buy" else -r})
    return pd.DataFrame(rows)


def after_pnl(ledger_df: pd.DataFrame, decisions: Iterable[Mapping[str, Any]], lookback: int = 5, ahead: int = 5,
              threshold: float = 0.01) -> pd.DataFrame:
    """賺錢或虧錢之後的行為：過去 lookback 天帳戶報酬分組，之後 ahead 天的交易頻率與股票占比變化。"""
    traded = {(d["agent_id"], d["day"]): bool((d.get("execution") or {}).get("fills")) for d in decisions}
    rows = []
    for aid, g in ledger_df.sort_values("day").groupby("agent_id"):
        g = g.reset_index(drop=True)
        growth = (1 + g["ret"]).to_numpy()
        eq = g["equity_share"].to_numpy()
        days = g["day"].to_numpy()
        for i in range(lookback - 1, len(g) - ahead):
            past = float(np.prod(growth[i - lookback + 1: i + 1]) - 1)
            state = "gain" if past > threshold else "loss" if past < -threshold else "flat"
            future = [traded.get((aid, int(days[j])), False) for j in range(i + 1, i + 1 + ahead)]
            rows.append({"agent_id": aid, "segment": g.loc[i, "segment"], "day": int(days[i]), "state": state,
                         "past": past, "trade_freq_next": float(np.mean(future)),
                         "equity_change_next": float(eq[i + ahead] - eq[i])})
    return pd.DataFrame(rows)


def invalid_summary(decisions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(decisions)
    bad = [d for d in decisions if not d["valid"]]
    reasons = Counter(e["code"] for d in bad for e in d["errors"])
    return {"decisions": n, "invalid": len(bad), "rate": len(bad) / n if n else float("nan"), "reasons": dict(reasons)}


def distortion_summary(memory: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    refl = [m for m in memory if m.get("kind") == "reflection"]
    checked = sum(m.get("audit", {}).get("checked", 0) for m in refl)
    bad = sum(m.get("audit", {}).get("mismatched", 0) for m in refl)
    return {"reflections": len(refl), "invalid_reflections": sum(1 for m in refl if not m.get("valid", True)),
            "lessons_checked": checked, "lessons_mismatched": bad, "rate": bad / checked if checked else float("nan")}


# ---------------------------------------------------------------- 整體

def _clean(x: Any) -> Any:
    if isinstance(x, float) and not np.isfinite(x):
        return None
    if isinstance(x, (np.floating, np.integer)):
        return _clean(x.item())
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return x


def analyze(run_dir: Path, n_boot: int = 2000, horizon: int = 5, seed: int = 0) -> dict[str, Any]:
    run = load_run(run_dir)
    meta, decisions = run["meta"], run["decisions"]
    agents = agent_table(run, horizon)
    counts = disposition_counts(decisions)
    initial = {a["agent_id"]: float(a["capital"]) for a in meta["agents"]}
    rf = returns_frame(run["ledger"], initial)
    conf = confidence_outcomes(decisions, run["market"], horizon)
    ap = after_pnl(rf, decisions) if len(rf) else pd.DataFrame()

    def block(seg: str | None) -> dict[str, Any]:
        c = counts if seg is None else counts[counts["segment"] == seg]
        ag = agents if seg is None else agents[agents["segment"] == seg]
        cf = conf if seg is None or conf.empty else conf[conf["segment"] == seg]
        ds = decisions if seg is None else [d for d in decisions if d["segment"] == seg]
        apx = ap if seg is None or ap.empty else ap[ap["segment"] == seg]
        after = {}
        if not apx.empty:
            for state, g in apx.groupby("state"):
                after[state] = {"n": len(g), "trade_freq_next": g["trade_freq_next"].mean(),
                                "equity_change_next": g["equity_change_next"].mean()}
        return {
            "agents": int(len(ag)),
            "disposition": bootstrap_disposition(c, n_boot, seed),
            "trade_freq": ag["trade_freq"].mean(), "turnover_20d": ag["turnover_20d"].mean(),
            "net_return": ag["net_return"].mean(), "passive_return": ag["passive_return"].mean(),
            "excess_vs_passive": ag["excess_vs_passive"].mean(), "cost_drag": ag["cost_drag"].mean(),
            "corr_trades_excess": spearman(ag["trade_freq"], ag["excess_vs_passive"]),
            "mean_confidence": ag["mean_confidence"].mean(),
            "corr_conf_fwd": spearman(cf["confidence"], cf["fwd"]) if len(cf) else float("nan"),
            "corr_conf_tradefreq": spearman(ag["mean_confidence"], ag["trade_freq"]),
            "after_pnl": after,
            "invalid": invalid_summary(ds),
        }

    segments = list(meta["segments"])
    result = {
        "run_id": meta["run_id"], "status": meta["status"], "days": meta["days_done"], "agent_kind": meta["agent_kind"],
        "config": meta["config"], "usage": meta.get("usage", {}),
        "overall": block(None),
        "segments": {s: {"name": meta["segments"][s]["name"], **block(s)} for s in segments},
        "reproducibility": reproducibility(agents, counts),
        "memory_distortion": distortion_summary(run["memory"]),
        "segment_effects": segment_effects(agents),
    }
    return _clean(result)


def reproducibility(agents: pd.DataFrame, counts: pd.DataFrame) -> dict[str, Any]:
    """同一設定不同重複之間：各客群的指標在重複之間的標準差（只有 1 個重複時為空）。"""
    if agents["rep"].nunique() < 2:
        return {}
    out = {}
    for seg, g in agents.groupby("segment"):
        per_rep = g.groupby("rep")[["trade_freq", "net_return"]].mean()
        disp = [pgr_plr(counts[(counts["segment"] == seg) & (counts["rep"] == r)])["diff"] for r in sorted(g["rep"].unique())]
        out[seg] = {"reps": int(len(per_rep)), "trade_freq_sd": float(per_rep["trade_freq"].std()),
                    "net_return_sd": float(per_rep["net_return"].std()),
                    "disposition_diff_by_rep": disp, "disposition_diff_sd": float(np.nanstd(disp, ddof=1))}
    # 個人層級：同一人格不同重複的交易頻率相關（重複之間是否保持個人差異）
    wide = agents.pivot_table(index="persona_id", columns="rep", values="trade_freq")
    if wide.shape[1] >= 2:
        out["_persona_trade_freq_corr_rep0_rep1"] = corr(wide.iloc[:, 0], wide.iloc[:, 1])
    return out


def segment_effects(agents: pd.DataFrame) -> dict[str, Any]:
    """客群之間的分化：各代理人指標對客群虛擬變數的 R²（單因子變異數分析），越大表示客群設定解釋越多。"""
    out = {}
    for col in ("trade_freq", "turnover_20d", "net_return", "excess_vs_passive", "mean_confidence"):
        y = agents[col].astype(float)
        ok = y.notna()
        if ok.sum() < 3 or y[ok].var() == 0:
            out[col] = None
            continue
        means = y[ok].groupby(agents.loc[ok, "segment"]).transform("mean")
        out[col] = float(1 - ((y[ok] - means) ** 2).sum() / ((y[ok] - y[ok].mean()) ** 2).sum())
    return out


def compare_runs(results: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """多個 run 的主要指標並排，附上彼此不同的設定欄位（參數影響、種子之間的可重複性）。"""
    configs = [r["config"] for r in results]
    varying = sorted(k for k in configs[0] if len({json.dumps(c.get(k), sort_keys=True) for c in configs}) > 1)
    rows = []
    for r in results:
        o = r["overall"]
        rows.append({**{k: r["config"].get(k) for k in varying}, "run_id": r["run_id"],
                     "PGR-PLR": o["disposition"]["diff"], "lo": o["disposition"]["lo"], "hi": o["disposition"]["hi"],
                     "trade_freq": o["trade_freq"], "turnover_20d": o["turnover_20d"], "net_return": o["net_return"],
                     "excess_vs_passive": o["excess_vs_passive"], "invalid_rate": o["invalid"]["rate"],
                     "distortion_rate": r["memory_distortion"]["rate"]})
    return pd.DataFrame(rows)

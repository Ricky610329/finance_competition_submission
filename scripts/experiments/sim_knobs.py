"""旋鈕敏感度研究：哪個模擬旋鈕移動哪個結果（docs/sim-knobs.md；事先登錄在第 4 到 7 節）。

不呼叫任何 LLM／API，只讀 outputs/invest/ 裡已完成（或跑到足夠天數）的 run。這不是「找最佳設定」：
20 位人格選贏家等於選雜訊，所以只報效果與區間，不宣告贏家。

核心：
- 每個旋鈕格 = 和基準 C0 只差一個因子、同一批 20 位人格、`--reps 2`。只比前 HORIZON_DAY 天（涵蓋 FAR-Trans 崩盤前與崩盤窗口）。
- 指標 M1 到 M3 用 sim_vs_real 的同一套函式（切到 HORIZON_DAY 天後算；M4 要 120 天、不納入）。
- 推論：配對的人格層級 bootstrap（兩個 run 用同一批人格索引，同一人格的重複一起抽），2,000 次，95% 區間。
- 熱圖：自帶 SVG（render_heatmap_svg），列 = 旋鈕變化、欄 = 指標，顏色 = 帶號的效果（依指標的門檻縮放）。

用法：
    uv run python scripts/experiments/sim_knobs.py aa           # 噪音下限：C0 的重複 0 對重複 1（A/A），不花錢
    uv run python scripts/experiments/sim_knobs.py v0           # 熱圖 v0：只用既有 run（描述）→ docs/sim-knobs/heatmap_v0.svg
    uv run python scripts/experiments/sim_knobs.py analyze      # 新旋鈕格（跑完後）對 C0 → docs/sim-knobs/heatmap.svg
    uv run python scripts/experiments/sim_knobs.py regress      # 選用：合併迴歸（旋鈕虛擬變數＋客群固定效果，人格叢集）
    uv run python scripts/experiments/sim_knobs.py forum2024    # 2024 討論區機制檢查（跑完後）
    uv run python scripts/experiments/sim_knobs.py forum2024-null   # 免費：tw2024 的重複 0–2 對 3–5（應是「無法判定」）
    uv run python scripts/experiments/sim_knobs.py select-stageb    # 階段 A 跑完後：機械式選前 3 個格，印出階段 B 的指令
    uv run python scripts/experiments/sim_knobs.py stageb           # 階段 B 跑完後：複製判定、合併 40 位人格、heatmap_stageb.svg
結果：docs/experiments/sim_knobs.json、docs/sim-knobs/*.svg。
"""

from __future__ import annotations

import argparse
import html
import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import sim_vs_real as sv  # noqa: E402

INVEST_OUT = ROOT / "outputs" / "invest"
JSON_OUT = ROOT / "docs" / "experiments" / "sim_knobs.json"
SVG_DIR = ROOT / "docs" / "sim-knobs"
DATA_JSON = ROOT / "docs" / "sim-vs-real" / "data.json"

HORIZON_DAY = 57  # taiex_replay：2020-04-01，崩盤窗口（02-24 到 04-03）內最後一個交易日（04-02、04-03 休市；第 58 天 = 04-06）
N_BOOT, N_BOOT_ADJ, SEED = 2000, 10000, 0
BASE_ID = "base"  # 基準 C0（run_id 見 cell_registry）

# ---------------------------------------------------------------------------------------------
# 指標登錄（事先寫定；門檻見 docs/sim-knobs.md 第 5 節）
# ---------------------------------------------------------------------------------------------

DESC_COLS = ["agent_days", "trade_days", "value", "nav_days", "excess_sum", "n_agents", "RG", "RL", "PG", "PL", "conf_sum", "conf_n"]
COLS = sv.COUNTS + DESC_COLS
N_SV = len(sv.COUNTS)
MIN_SELLS_PGR = 5  # PGR−PLR 的事件下限：賣出（RG + RL）至少 5 次，且兩個分母都 > 0

# kind：share（占比，效果 = 差）、level（水準，效果 = 差）、ratio（比值，效果 = ln(格 ÷ 基準)）
# thr：「這個旋鈕移動了這個指標」的實務門檻（效果的單位），同時是距離改善四類判定的 δ；設在 C0 的 A/A 噪音帶（95%）之上
# calendar：只有行情有真實日期（taiex_replay）才定義
METRICS: dict[str, dict[str, Any]] = {
    "m1_pre": {"label": "崩盤前週交易率", "kind": "level", "thr": 0.07, "target": None, "primary": True, "calendar": True, "fmt": "pct"},
    "m1_ratio": {"label": "M1 崩盤÷崩盤前", "kind": "ratio", "thr": math.log(1.35), "target": "m1_ratio", "primary": True, "calendar": True, "fmt": "ratio"},
    "m2": {"label": "M2 崩盤賣出占比", "kind": "share", "thr": 0.10, "target": "m2", "primary": True, "calendar": True, "fmt": "pct"},
    "m3": {"label": "M3 逢低買進", "kind": "share", "thr": 0.10, "target": "m3", "primary": False, "calendar": True, "fmt": "pct"},
    "trade_day_rate": {"label": "有成交日比例", "kind": "level", "thr": 0.03, "target": None, "primary": False, "calendar": False, "fmt": "pct"},
    "turnover_20d": {"label": "周轉率／20日", "kind": "level", "thr": 0.02, "target": None, "primary": False, "calendar": False, "fmt": "num"},
    "excess_vs_hold": {"label": "相對一路持有", "kind": "level", "thr": 0.015, "target": None, "primary": False, "calendar": False, "fmt": "pct"},
    "pgr_plr": {"label": "PGR−PLR", "kind": "level", "thr": 0.30, "target": None, "primary": False, "calendar": False, "fmt": "num"},
    "mean_conf": {"label": "平均信心", "kind": "level", "thr": 3.0, "target": None, "primary": False, "calendar": False, "fmt": "num"},
}
PRIMARY = [k for k, m in METRICS.items() if m["primary"]]
FAMILY = 27  # 主要比較的家族大小：7 個新格 ＋ 2 個處理組限定列 = 9 列 × 3 個主要指標（Bonferroni 用）
EXPOSED_SEGS = ("young_growth", "social_short")  # 預設就看得到討論區的兩群
UNEXPOSED_SEGS = ("mid_dividend", "pre_retire", "salary_dca")


def _div(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(np.asarray(b) > 0, np.asarray(a, float) / np.where(np.asarray(b) > 0, b, 1.0), np.nan)


def derive_all(s: np.ndarray) -> dict[str, np.ndarray]:
    """充分統計量的和（最後一維 = COLS）→ 全部指標。前面的維度可以是 bootstrap 的次數。"""
    m = sv.derive(s[..., :N_SV])
    c = {k: s[..., N_SV + i] for i, k in enumerate(DESC_COLS)}
    out = {"m1_pre": m["m1_pre"], "m1_ratio": m["m1_ratio"], "m2": m["m2"], "m3": m["m3"]}
    out["trade_day_rate"] = _div(c["trade_days"], c["agent_days"])
    out["turnover_20d"] = 20.0 * _div(c["value"] / 2.0, c["nav_days"])
    out["excess_vs_hold"] = _div(c["excess_sum"], c["n_agents"])
    pgr, plr = _div(c["RG"], c["RG"] + c["PG"]), _div(c["RL"], c["RL"] + c["PL"])
    out["pgr_plr"] = pgr - plr
    out["mean_conf"] = _div(c["conf_sum"], c["conf_n"])
    return out


def computable_all(s: np.ndarray, calendar: bool = True) -> dict[str, bool]:
    """事件數夠不夠算（sim_vs_real §2.1 的下限；描述性指標只要求有資料）。s 是一組加總（一維）。"""
    c = {k: float(s[N_SV + i]) for i, k in enumerate(DESC_COLS)}
    base = sv.computable(s[:N_SV])
    ok = {"m1_pre": base["m1"], "m1_ratio": base["m1"], "m2": base["m2"], "m3": base["m3"]}
    if not calendar:
        ok = {k: False for k in ok}
    ok["trade_day_rate"] = c["agent_days"] > 0
    ok["turnover_20d"] = c["nav_days"] > 0
    ok["excess_vs_hold"] = c["n_agents"] > 0
    ok["pgr_plr"] = bool(c["RG"] + c["RL"] >= MIN_SELLS_PGR and c["RG"] + c["PG"] > 0 and c["RL"] + c["PL"] > 0)
    ok["mean_conf"] = c["conf_n"] > 0
    return ok


# ---------------------------------------------------------------------------------------------
# 載入一個 run，切到第 day 天，轉成每位代理人一列的充分統計量
# ---------------------------------------------------------------------------------------------


def run_dir_of(run_id: str) -> Path:
    p = Path(run_id)
    return p if p.exists() else INVEST_OUT / p.name


def cut_source(src: sv.Source, last_date: pd.Timestamp) -> sv.Source:
    """只留 last_date（含）以前的成交與價格；觀察區間的終點改成 last_date。"""
    return sv.Source(src.name, src.trades[src.trades["date"] <= last_date].reset_index(drop=True),
                     src.prices[src.prices["date"] <= last_date].reset_index(drop=True), src.persons, src.first_date, last_date, src.meta)


def _desc_frame(run_dir: Path, day: int) -> pd.DataFrame:
    """描述性指標的每位代理人加總，只用第 day 天以前（含）的紀錄。"""
    from invest import metrics as mt

    run = mt.load_run(run_dir)
    dec = [d for d in run["decisions"] if d["day"] <= day]
    led = [r for r in run["ledger"] if r["day"] <= day]
    sub = {"meta": run["meta"], "decisions": dec, "ledger": led, "market": [m for m in run["market"] if m["day"] <= day]}
    at = mt.agent_table(sub).set_index("agent_id")
    dis = mt.disposition_counts(dec).set_index("agent_id") if dec else pd.DataFrame()
    nav_days: dict[str, float] = {}
    for r in led:
        nav_days[r["agent_id"]] = nav_days.get(r["agent_id"], 0.0) + float(r["nav"])
    rows: dict[str, dict[str, float]] = {a["agent_id"]: {c: 0.0 for c in DESC_COLS} for a in run["meta"]["agents"]}
    for d in dec:
        x = rows[d["agent_id"]]
        fills = (d.get("execution") or {}).get("fills") or []
        x["agent_days"] += 1
        x["trade_days"] += 1 if fills else 0
        x["value"] += sum(float(f["gross"]) for f in fills)
        if d.get("confidence") is not None and d.get("valid"):
            x["conf_sum"] += float(d["confidence"])
            x["conf_n"] += 1
    for aid, x in rows.items():
        x["nav_days"] = nav_days.get(aid, 0.0)
        x["n_agents"] = 1.0
        x["excess_sum"] = float(at.loc[aid, "excess_vs_passive"]) if aid in at.index and np.isfinite(at.loc[aid, "excess_vs_passive"]) else 0.0
        for k in ("RG", "RL", "PG", "PL"):
            x[k] = float(dis.loc[aid, k]) if len(dis) and aid in dis.index else 0.0
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("person").reset_index()


def agent_frame(run_id: str, day: int | None = None) -> pd.DataFrame:
    """每位代理人一列：COLS 的充分統計量＋ person、unit（人格）、segment、rep。day = None → 用整個 run。

    行情有真實日期（taiex_replay）時，M1 到 M3 用 sim_vs_real 的同一套函式、窗口不變；沒有（synthetic_cycle）時，
    M 欄位全是 0 並標 attrs['calendar'] = False（M1 到 M3 在這個行情上沒有定義）。"""
    from invest.market import load_market

    run_dir = run_dir_of(run_id)
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    cfg = meta["config"]
    done = int(meta["days_done"])
    day = int(day or done)
    if done < day:
        raise ValueError(f"{run_dir.name} 只跑到第 {done} 天，需要第 {day} 天")
    market = load_market(cfg["market"], seed=None if cfg["market_seed"] < 0 else cfg["market_seed"], days=cfg["days"] or None)
    desc = _desc_frame(run_dir, day)
    agents = pd.DataFrame([{"person": a["agent_id"], "unit": a["persona_id"], "segment": a["segment"], "rep": a["rep"]} for a in meta["agents"]])
    calendar = bool(market.dates)
    if calendar:
        src = sv.load_sim(run_dir)  # 同時核對行情 digest
        dates = pd.to_datetime(pd.Series(market.dates)).reset_index(drop=True)
        st, _ = sv.person_stats(cut_source(src, dates[market.warmup + day]))
        base = st[["person"] + sv.COUNTS]
    else:
        base = pd.DataFrame({"person": agents["person"], **{c: 0.0 for c in sv.COUNTS}})
    df = agents.merge(base, on="person").merge(desc, on="person")
    df.attrs.update({"run_id": run_dir.name, "day": day, "calendar": calendar, "status": meta["status"]})
    return df


def unit_matrix(df: pd.DataFrame, mask=None) -> tuple[np.ndarray, pd.Index]:
    d = df if mask is None else df[mask]
    agg = d.groupby("unit")[COLS].sum()
    return agg.to_numpy(float), agg.index


# ---------------------------------------------------------------------------------------------
# 配對 bootstrap：cell − base
# ---------------------------------------------------------------------------------------------


def effect_value(kind: str, cell, base):
    """效果：ratio → ln(格 ÷ 基準)；其餘 → 差。"""
    c, b = np.asarray(cell, float), np.asarray(base, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log(c / b) if kind == "ratio" else c - b


def effect_class(effect: float | None, lo: float | None, hi: float | None, thr: float, computable: bool) -> str:
    """不是勝負判定：這個旋鈕有沒有移動這個指標。移動 = 區間排除 0 且 |效果| ≥ 門檻。"""
    if not computable or effect is None or lo is None or hi is None:
        return "不可算"
    if lo > 0 or hi < 0:
        return "移動" if abs(effect) >= thr else "微動"
    return "無明顯移動" if (lo > -thr and hi < thr) else "無法判定"


def verdict(gain: float | None, lo: float | None, hi: float | None, delta: float) -> str:
    """距離改善（正 = 更接近 FAR-Trans 目標）的四類判定（沿用 far-trans-agent 的寫法）：
    成功 = 改善 ≥ δ 且下界 > 0；較差 = 上界 < −δ；未達門檻 = 非劣（下界 > −δ）但不是成功；無法判定 = 其餘。區間含 0 不寫成輸。"""
    if gain is None or lo is None or hi is None:
        return "不可算"
    if gain >= delta and lo > 0:
        return "成功"
    if hi < -delta:
        return "較差"
    if lo > -delta:
        return "未達門檻"
    return "無法判定"


def _ci(draws: np.ndarray, level_lo: float, level_hi: float) -> tuple[float | None, float | None, float]:
    fin = draws[np.isfinite(draws)]
    undefined = 1 - len(fin) / max(len(draws), 1)
    if len(fin) < 20:
        return None, None, undefined
    return float(np.percentile(fin, level_lo)), float(np.percentile(fin, level_hi)), undefined


def _f(x) -> float | None:
    x = float(x)
    return x if np.isfinite(x) else None


def load_targets(path: Path = DATA_JSON) -> dict[str, float]:
    if not path.exists():
        return {}
    real = json.loads(path.read_text(encoding="utf-8"))["real"]["overall"]
    return {m: real[m]["value"] for m in ("m1_ratio", "m2", "m3")}


def paired_compare(base: np.ndarray, cell: np.ndarray, *, calendar: bool = True, n_boot: int = N_BOOT, seed: int = SEED,
                   n_adj: int = N_BOOT_ADJ, family: int = FAMILY, targets: dict[str, float] | None = None) -> dict[str, Any]:
    """base、cell：(人格數, COLS)，列順序必須相同（同一批人格）。兩邊用同一批重抽索引（同一個 seed 與人格數）。

    每個指標回傳：兩邊的值、效果（cell − base）與 95% 區間、Bonferroni 區間（family 個比較）、可算與否、分類；
    有目標的主要指標另有「距離改善」與四類判定。"""
    if base.shape != cell.shape:
        raise ValueError("兩個 run 的人格數必須相同（同一批人格、同樣的列順序）")
    targets = targets or {}
    pb, pc = derive_all(base.sum(0)), derive_all(cell.sum(0))
    okb, okc = computable_all(base.sum(0), calendar), computable_all(cell.sum(0), calendar)
    db, dc = derive_all(sv.boot_sums(base, n_boot, seed)), derive_all(sv.boot_sums(cell, n_boot, seed))
    ab, ac = derive_all(sv.boot_sums(base, n_adj, seed)), derive_all(sv.boot_sums(cell, n_adj, seed))
    a_lo, a_hi = 100 * 0.05 / family / 2, 100 * (1 - 0.05 / family / 2)
    out: dict[str, Any] = {}
    for k, spec in METRICS.items():
        kind, thr = spec["kind"], spec["thr"]
        ok = bool(okb[k] and okc[k] and np.isfinite(pb[k]) and np.isfinite(pc[k]))
        eff = float(effect_value(kind, pc[k], pb[k]))
        lo, hi, und = _ci(effect_value(kind, dc[k], db[k]), 2.5, 97.5)
        alo, ahi, _ = _ci(effect_value(kind, ac[k], ab[k]), a_lo, a_hi)
        e: dict[str, Any] = {
            "base": _f(pb[k]), "cell": _f(pc[k]), "base_computable": bool(okb[k]), "cell_computable": bool(okc[k]), "computable": ok,
            "effect": _f(eff) if ok else None, "lo": lo if ok else None, "hi": hi if ok else None, "lo_adj": alo if ok else None, "hi_adj": ahi if ok else None,
            "undefined_share": _f(und), "thr": thr,
            "excludes_0": bool(ok and lo is not None and (lo > 0 or hi < 0)), "excludes_0_adj": bool(ok and alo is not None and (alo > 0 or ahi < 0)),
            "class": effect_class(eff if ok else None, lo, hi, thr, ok),
        }
        tgt = targets.get(spec["target"]) if spec["target"] else None
        if tgt is not None:
            dkind = "ratio" if kind == "ratio" else "share"
            gain = sv.distance(dkind, pb[k], tgt) - sv.distance(dkind, pc[k], tgt)
            gdraw = sv.distance(dkind, db[k], tgt) - sv.distance(dkind, dc[k], tgt)
            glo, ghi, _ = _ci(gdraw, 2.5, 97.5)
            e.update({"target": tgt, "dist_base": _f(sv.distance(dkind, pb[k], tgt)), "dist_cell": _f(sv.distance(dkind, pc[k], tgt)),
                      "dist_gain": _f(gain) if ok else None, "dist_gain_lo": glo if ok else None, "dist_gain_hi": ghi if ok else None,
                      "verdict": verdict(_f(gain) if ok else None, glo if ok else None, ghi if ok else None, thr) if spec["primary"] else "探索（不判定）"})
        out[k] = e
    return out


# ---------------------------------------------------------------------------------------------
# 噪音下限：C0 的重複 0 對重複 1（A/A）
# ---------------------------------------------------------------------------------------------


def aa_split(df: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED, targets: dict[str, float] | None = None) -> dict[str, Any]:
    """同一個 run 的重複 0 對重複 1：兩邊的設定完全相同，差只剩 LLM 的取樣雜訊。每邊 1 次重複（主要比較是每邊 2 次）。"""
    a, ia = unit_matrix(df, df["rep"] == 0)
    b, ib = unit_matrix(df, df["rep"] == 1)
    if not ia.equals(ib):
        raise ValueError("重複 0 與重複 1 的人格不同")
    return paired_compare(a, b, calendar=bool(df.attrs.get("calendar", True)), n_boot=n_boot, seed=seed, targets=targets)


def aa_permutation(df: pd.DataFrame, n_perm: int = 2000, seed: int = SEED) -> dict[str, Any]:
    """每位人格的兩個重複隨機分到兩邊（共 n_perm 種），看「沒有任何旋鈕」時兩邊的差有多大。
    回傳每個指標的 SD、2.5% 與 97.5% 分位（每邊 1 次重複；每邊 2 次重複時 SD 約除以 √2）。"""
    x0, i0 = unit_matrix(df, df["rep"] == 0)
    x1, i1 = unit_matrix(df, df["rep"] == 1)
    if not i0.equals(i1):
        raise ValueError("重複 0 與重複 1 的人格不同")
    rng = np.random.default_rng(seed)
    swap = rng.integers(0, 2, size=(n_perm, len(x0))).astype(float)
    a_sum = x0.sum(0) + swap @ (x1 - x0)
    b_sum = (x0 + x1).sum(0) - a_sum
    da, db = derive_all(a_sum), derive_all(b_sum)
    out = {}
    for k, spec in METRICS.items():
        eff = effect_value(spec["kind"], db[k], da[k])
        fin = eff[np.isfinite(eff)]
        out[k] = {"sd": _f(fin.std(ddof=1)) if len(fin) > 1 else None, "q025": _f(np.percentile(fin, 2.5)) if len(fin) > 20 else None,
                  "q975": _f(np.percentile(fin, 97.5)) if len(fin) > 20 else None, "n_finite": int(len(fin)), "thr": spec["thr"]}
    return out


# ---------------------------------------------------------------------------------------------
# 旋鈕格登錄：新的格（只改一個因子）＋既有 run 的描述（熱圖 v0）
# ---------------------------------------------------------------------------------------------


def cell_registry() -> dict[str, dict[str, Any]]:
    """每個新格的 SimConfig 設定與 run_id（用 SimConfig.run_id 產生，和 run.py 實際寫的資料夾名稱一致）。"""
    from invest.sim import SimConfig

    base = dict(market="taiex_replay", reps=2, agent="llm", effort="high", memory="ledger")
    c0 = SimConfig(**base, tag="c0")
    spec = [
        ("effort_medium", "推理強度 high → medium", dict(effort="medium", tag="knob-effmed"), "高"),
        ("effort_low", "推理強度 high → low", dict(effort="low", tag="knob-efflow"), "高"),
        ("memory_none", "記憶 ledger → none", dict(memory="none", tag="knob-memnone"), "高"),
        ("memory_full", "記憶 ledger → full（推理仍 high）", dict(memory="full", tag="knob-memfull"), "高"),
        ("style_intuitive", "作答風格 加「跟著直覺」", dict(style="intuitive", tag="knob-intuitive"), "高"),
        ("forum_off", "討論區 關閉（2 群原本看得到）", dict(market="taiex_replay_noforum", tag="knob-noforum"), "高"),
        ("forum_all", "討論區 開給 5 群（原 2 群）", dict(segments="segments_forumall", tag="knob-forumall"), "高"),
    ]
    out = {"base": {"label": "C0（基準）", "config": c0, "run_id": c0.run_id}}
    for key, label, kw, _ in spec:
        cfg = replace(c0, **kw)
        out[key] = {"label": label, "config": cfg, "run_id": cfg.run_id}
    return out


def v0_rows() -> list[dict[str, Any]]:
    """熱圖 v0：只用既有 run（描述）。每一列有自己的基準，因為設計不同（行情、記憶、推理檔位、重複次數）。"""
    reg = cell_registry()
    c0 = reg["base"]["run_id"]
    c1 = "taiex_replay_dall_segments_calibrated_x2_llm-ehigh_mem-ledger_tend_c1"
    c2 = "taiex_replay_dall_segments_calibrated_q_x2_llm-ehigh_mem-ledger_tend_c2"
    full_m = "taiex_replay_dall_llm-emedium_mem-full_rf10-k3"
    syn = "synthetic_cycle_dall_llm-emedium_mem-ledger"
    A = "A 2020 年台股急跌（taiex_replay，前 57 天）"
    B = "B 合成行情（synthetic_cycle，120 天；無日曆，M1 到 M3 沒有定義）"
    rows = [
        {"block": A, "label": "傾向文字 定性（C1）", "base_label": "C0", "base": c0, "cell": c1, "day": HORIZON_DAY, "note": "同時換 segments 檔（只差 tendency）"},
        {"block": A, "label": "傾向文字 定性＋數字（C2）", "base_label": "C0", "base": c0, "cell": c2, "day": HORIZON_DAY, "note": ""},
        {"block": A, "label": "記憶 full ＋ 推理 medium（兩個一起變）", "base_label": "C0", "base": c0, "cell": full_m, "day": HORIZON_DAY, "note": "20 位 × 1 次；記憶與推理混在一起"},
        {"block": A, "label": "不遮蔽（名稱、日期、新聞）", "base_label": "full/medium 遮蔽", "base": full_m, "cell": full_m + "_nomask", "day": HORIZON_DAY, "note": "基準不是 C0"},
    ]
    for key in ("effort_medium", "effort_low", "memory_none", "memory_full", "style_intuitive", "forum_off", "forum_all"):
        rows.append({"block": A, "label": reg[key]["label"], "base_label": "C0", "base": c0, "cell": reg[key]["run_id"], "day": HORIZON_DAY, "note": "新格（本研究要跑）", "planned": True})
    rows += forum_subset_rows(reg)
    syn_rows = [("推理強度 medium → low", "synthetic_cycle_dall_llm-elow_mem-ledger"), ("記憶 ledger → none", "synthetic_cycle_dall_llm-emedium_mem-none"),
                ("記憶 ledger → full", "synthetic_cycle_dall_llm-emedium_mem-full_rf10-k3"),
                ("作答風格 加「跟著直覺」", "synthetic_cycle_dall_llm-emedium_mem-ledger_style-intuitive"),
                ("傾向文字（V3）", "synthetic_cycle_dall_llm-emedium_mem-ledger_tend")]
    for label, rid in syn_rows:
        rows.append({"block": B, "label": label, "base_label": "ledger/medium", "base": syn, "cell": rid, "day": 120, "note": "20 位 × 1 次"})
    return rows


def evaluate_rows(rows: list[dict[str, Any]], *, family: int = FAMILY, n_boot: int = N_BOOT, targets: dict[str, float] | None = None,
                  cache: dict[tuple[str, int], pd.DataFrame] | None = None) -> list[dict[str, Any]]:
    """逐列配對比較；run 不存在或天數不夠 → status = 'missing'（尚未施測），不補值。"""
    cache = {} if cache is None else cache
    targets = load_targets() if targets is None else targets

    def frame(rid: str, day: int):
        if (rid, day) not in cache:
            cache[(rid, day)] = agent_frame(rid, day)
        return cache[(rid, day)]

    out = []
    for r in rows:
        res = {k: v for k, v in r.items()}
        cell_dir = run_dir_of(r["cell"])
        if not (cell_dir / "run.json").exists():
            res.update(status="missing", metrics=None, why="run 尚未施測")
            out.append(res)
            continue
        try:
            b, c = frame(r["base"], r["day"]), frame(r["cell"], r["day"])
            segs = r.get("segments")  # 處理組限定：只留這幾群的人格（兩邊相同）
            mb, mc = (b["segment"].isin(segs), c["segment"].isin(segs)) if segs else (None, None)
            ab, ib = unit_matrix(b, mb)
            ac, ic = unit_matrix(c, mc)
            if not ib.equals(ic):
                raise ValueError("兩個 run 的人格不同")
            res.update(status="ok", calendar=bool(b.attrs["calendar"] and c.attrs["calendar"]),
                       agents_base=int(mb.sum() if segs else len(b)), agents_cell=int(mc.sum() if segs else len(c)),
                       metrics=paired_compare(ab, ac, calendar=bool(b.attrs["calendar"] and c.attrs["calendar"]), n_boot=n_boot, family=family, targets=targets))
        except (ValueError, FileNotFoundError) as exc:
            res.update(status="missing", metrics=None, why=str(exc))
        out.append(res)
    return out


def forum_subset_rows(reg: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """討論區兩格的處理組限定列（事先登錄的主要列）：只看真正有被處理的客群，避免被沒受影響的客群稀釋。
    forum_off 只改 young_growth、social_short 的 prompt；forum_all 只改 mid_dividend、pre_retire、salary_dca 的 prompt（測試驗證）。"""
    c0 = reg["base"]["run_id"]
    blk = "處理組限定（只看 prompt 真的有變的客群；預先登錄的主要列）"
    return [
        {"block": blk, "label": "討論區 關閉：只看原本看得到的 2 群", "base_label": "C0 同 8 位人格", "base": c0, "cell": reg["forum_off"]["run_id"],
         "day": HORIZON_DAY, "segments": EXPOSED_SEGS, "note": "young_growth、social_short（8 位人格）", "planned": True},
        {"block": blk, "label": "討論區 開給 5 群：只看新增的 3 群", "base_label": "C0 同 12 位人格", "base": c0, "cell": reg["forum_all"]["run_id"],
         "day": HORIZON_DAY, "segments": UNEXPOSED_SEGS, "note": "mid_dividend、pre_retire、salary_dca（12 位人格）", "planned": True},
    ]


def untreated_null_row(reg: dict[str, dict[str, Any]], targets: dict[str, float], day: int = HORIZON_DAY) -> dict[str, Any]:
    """免費的「2 對 2」噪音列：forum_off 裡沒被處理的 3 群（12 位人格）＋ forum_all 裡沒被處理的 2 群（8 位人格）= 20 位人格、各 2 次重複，
    prompt 和 C0 逐字相同（測試驗證），所以和 C0 的差只剩 LLM 取樣雜訊。取代選用的「C0 重跑」。"""
    row = {"block": "對照列", "label": "未處理人格合併 vs C0（2 對 2 的噪音列）", "base_label": "C0 同 20 位人格", "note": "prompt 逐字相同，只有取樣雜訊"}
    parts = (("forum_off", UNEXPOSED_SEGS), ("forum_all", EXPOSED_SEGS))
    if not all((run_dir_of(reg[k]["run_id"]) / "run.json").exists() for k, _ in parts):
        return {**row, "status": "missing", "metrics": None}
    try:
        base = agent_frame(reg["base"]["run_id"], day)
        bs, cs = [], []
        for key, segs in parts:
            cell = agent_frame(reg[key]["run_id"], day)
            ab, ib = unit_matrix(base, base["segment"].isin(segs))
            ac, ic = unit_matrix(cell, cell["segment"].isin(segs))
            if not ib.equals(ic):
                raise ValueError("人格不同")
            bs.append(ab)
            cs.append(ac)
    except (ValueError, FileNotFoundError) as exc:
        return {**row, "status": "missing", "metrics": None, "why": str(exc)}
    A, B = np.vstack(bs), np.vstack(cs)
    return {**row, "status": "ok", "calendar": True, "agents_base": int(2 * len(A)), "agents_cell": int(2 * len(B)),
            "metrics": paired_compare(A, B, n_boot=N_BOOT, family=FAMILY, targets=targets)}


# ---------------------------------------------------------------------------------------------
# 合併迴歸（選用）：旋鈕虛擬變數＋客群固定效果，標準誤依人格叢集
# ---------------------------------------------------------------------------------------------


def t_crit(df: int, z: float = 1.959964) -> float:
    """t 分布 97.5% 分位的近似（Cornish-Fisher 展開；專案沒有 scipy）。df = 19 時 2.093（準確值 2.093）。"""
    df = max(int(df), 1)
    return z + (z**3 + z) / (4 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)


def cluster_ols(y: np.ndarray, X: np.ndarray, clusters: np.ndarray) -> dict[str, Any]:
    """OLS，叢集穩健標準誤（CR1：G/(G−1) × (N−1)/(N−K)）；區間用 t(G−1)。"""
    n, k = X.shape
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    resid = y - X @ beta
    groups = pd.factorize(clusters)[0]
    g = groups.max() + 1
    meat = np.zeros((k, k))
    for j in range(g):
        s = X[groups == j].T @ resid[groups == j]
        meat += np.outer(s, s)
    adj = g / (g - 1) * (n - 1) / max(n - k, 1)
    cov = adj * xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    crit = t_crit(g - 1)
    tss = ((y - y.mean()) ** 2).sum()
    return {"beta": beta, "se": se, "lo": beta - crit * se, "hi": beta + crit * se, "r2": 1 - (resid ** 2).sum() / tss if tss > 0 else float("nan"),
            "clusters": int(g), "n": int(n)}


AGENT_OUTCOMES = {
    "trade_day_rate": lambda d: d["trade_days"] / d["agent_days"],
    "pre_week_rate": lambda d: d["k_pre"] / d["n_pre"].where(d["n_pre"] > 0),
}


def pooled_regression(frames: dict[str, pd.DataFrame], outcome: str, base_key: str = BASE_ID) -> dict[str, Any]:
    """frames：格 → 每位代理人一列（agent_frame）。y = 代理人層級的結果，X = 常數＋各格虛擬變數（對 C0）＋客群虛擬變數（對第一群）。
    「重要性」= 去掉該虛擬變數後 R² 的減少量（ΔR²）；係數的單位和結果相同。探索用，不判定。"""
    parts = []
    for key, df in frames.items():
        d = df.copy()
        d["y"] = AGENT_OUTCOMES[outcome](d)
        d["cell"] = key
        parts.append(d)
    big = pd.concat(parts, ignore_index=True)
    big = big[np.isfinite(big["y"])]
    cells = [k for k in frames if k != base_key]
    segs = sorted(big["segment"].unique())[1:]
    names = ["常數"] + [f"旋鈕:{k}" for k in cells] + [f"客群:{s}" for s in segs]
    X = np.column_stack([np.ones(len(big))] + [(big["cell"] == k).astype(float) for k in cells] + [(big["segment"] == s).astype(float) for s in segs])
    y = big["y"].to_numpy(float)
    full = cluster_ols(y, X, big["unit"].to_numpy())
    rows = []
    for j, nm in enumerate(names):
        drop = cluster_ols(y, np.delete(X, j, axis=1), big["unit"].to_numpy())["r2"] if j else None
        rows.append({"term": nm, "coef": float(full["beta"][j]), "se": float(full["se"][j]), "lo": float(full["lo"][j]), "hi": float(full["hi"][j]),
                     "delta_r2": float(full["r2"] - drop) if drop is not None else None})
    return {"outcome": outcome, "n_agents": full["n"], "clusters": full["clusters"], "r2": float(full["r2"]), "terms": rows}


# ---------------------------------------------------------------------------------------------
# 熱圖：自帶 SVG（列 = 旋鈕變化，欄 = 指標，顏色 = 帶號的效果，依各指標的門檻縮放）
# ---------------------------------------------------------------------------------------------

INK, INK2, MUTED, SURFACE, GRID = "#0b0b0b", "#52514e", "#898781", "#fcfcfb", "#e3e2dc"
NEG, MID, POS = (31, 95, 174), (240, 239, 236), (192, 57, 43)  # 藍 ↔ 灰 ↔ 紅（發散色：兩極 + 中性灰）
FONT = "Microsoft JhengHei, Noto Sans TC, PingFang TC, sans-serif"


def _lerp(a, b, t):
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b))


def effect_color(effect: float, thr: float) -> tuple[str, bool]:
    """效果 → 顏色。±2 倍門檻 = 全飽和；0 = 中性灰。回傳 (hex, 是否要用白字)。"""
    t = max(-1.0, min(1.0, effect / (2 * thr))) if thr else 0.0
    rgb = _lerp(MID, POS if t > 0 else NEG, abs(t))
    return "#%02x%02x%02x" % rgb, abs(t) > 0.62


def fmt_effect(spec: dict[str, Any], x: float | None) -> str:
    if x is None:
        return "—"
    if spec["kind"] == "ratio":
        return f"×{math.exp(x):.2f}"
    if spec["fmt"] == "pct":
        return f"{100 * x:+.1f}pp"
    return f"{x:+.3f}" if abs(x) < 10 else f"{x:+.1f}"


def fmt_value(spec: dict[str, Any], x: float | None) -> str:
    if x is None:
        return "—"
    if spec["kind"] == "ratio":
        return f"{x:.2f}"
    if spec["fmt"] == "pct":
        return f"{100 * x:.1f}%"
    return f"{x:.3f}" if abs(x) < 10 else f"{x:.1f}"


def _fmt_interval(spec: dict[str, Any], lo: float | None, hi: float | None) -> str:
    if lo is None or hi is None:
        return ""
    if spec["kind"] == "ratio":
        return f"[×{math.exp(lo):.2f}, ×{math.exp(hi):.2f}]"
    if spec["fmt"] == "pct":
        return f"[{100 * lo:+.1f}, {100 * hi:+.1f}]"
    return f"[{lo:+.2f}, {hi:+.2f}]" if abs(hi) < 10 else f"[{lo:+.1f}, {hi:+.1f}]"


def notes_family(notes: list[str]) -> str:
    for n in notes:
        if n.startswith("家族="):
            return n.split("=", 1)[1]
    return str(FAMILY)


def render_heatmap_svg(rows: list[dict[str, Any]], columns: list[str] | None = None, *, title: str = "", subtitle: str = "",
                       notes: list[str] | None = None) -> str:
    """rows：evaluate_rows 的輸出（每列 block、label、base_label、status、calendar、metrics）。

    每格四種狀態，視覺上不同：
    - 有值：顏色 = 帶號效果（藍 = 低於對照、紅 = 高於對照；±2 倍門檻 = 全飽和），第一行效果、第二行 95% 區間；
      ＊ = 95% 區間排除 0，＊＊ = 連 Bonferroni 區間也排除 0；粗框 = 效果的分類是「移動」（排除 0 且 ≥ 門檻）。
    - 不可算：灰底斜線（事件數低於 sim_vs_real §2.1 的下限；不補值）。
    - 無定義：淡灰平底（這個行情沒有日曆，M1 到 M3 不存在）。
    - 尚未施測：虛線空框。"""
    columns = columns or list(METRICS)
    esc = html.escape
    lab_w, base_w, col_w, row_h, head_h, block_h, pad = 292, 128, 112, 46, 78, 26, 18
    width = pad * 2 + lab_w + base_w + col_w * len(columns)
    y = pad + 52 + head_h
    layout, last_block = [], None
    for r in rows:
        if r.get("block") != last_block:
            layout.append(("block", y, r.get("block", "")))
            y += block_h
            last_block = r.get("block")
        layout.append(("row", y, r))
        y += row_h
    legend_y = y + 18
    notes = notes or []
    shown = [n for n in notes if not n.startswith("家族=")]
    height = legend_y + 86 + 16 * len(shown) + pad
    o: list[str] = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
                    f'font-family="{FONT}" role="img" aria-label="{esc(title)}">',
                    f'<rect width="{width}" height="{height}" fill="{SURFACE}"/>',
                    '<defs><pattern id="hatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
                    f'<rect width="7" height="7" fill="#efeeea"/><line x1="0" y1="0" x2="0" y2="7" stroke="{MUTED}" stroke-width="1.4"/></pattern></defs>',
                    f'<text x="{pad}" y="{pad + 16}" font-size="17" font-weight="700" fill="{INK}">{esc(title)}</text>',
                    f'<text x="{pad}" y="{pad + 38}" font-size="12" fill="{INK2}">{esc(subtitle)}</text>']
    x0 = pad + lab_w + base_w
    hy = pad + 52
    o.append(f'<text x="{pad}" y="{hy + head_h - 10}" font-size="11.5" fill="{MUTED}">旋鈕變化（一次改一個因子）</text>')
    o.append(f'<text x="{pad + lab_w}" y="{hy + head_h - 10}" font-size="11.5" fill="{MUTED}">對照（基準）</text>')
    for j, k in enumerate(columns):
        sp = METRICS[k]
        cx = x0 + col_w * j + col_w / 2
        tag = "主要" if sp["primary"] else ("探索" if sp["calendar"] else "描述")
        thr_txt = f"門檻 ±{fmt_effect(sp, sp['thr']).lstrip('+')}" if sp["kind"] != "ratio" else f"門檻 ×{math.exp(sp['thr']):.2f} 或 ×{math.exp(-sp['thr']):.2f}"
        o.append(f'<text x="{cx}" y="{hy + head_h - 44}" font-size="11" fill="{MUTED}" text-anchor="middle">{tag}</text>')
        o.append(f'<text x="{cx}" y="{hy + head_h - 29}" font-size="12.5" font-weight="700" fill="{INK}" text-anchor="middle">{esc(sp["label"])}</text>')
        o.append(f'<text x="{cx}" y="{hy + head_h - 12}" font-size="10.5" fill="{INK2}" text-anchor="middle">{esc(thr_txt)}</text>')
    for kind, yy, r in layout:
        if kind == "block":
            o.append(f'<text x="{pad}" y="{yy + 17}" font-size="12.5" font-weight="700" fill="{INK}">{esc(r)}</text>')
            o.append(f'<line x1="{pad}" y1="{yy + 22}" x2="{width - pad}" y2="{yy + 22}" stroke="{GRID}"/>')
            continue
        o.append(f'<text x="{pad}" y="{yy + 20}" font-size="12.5" fill="{INK}">{esc(r["label"])}</text>')
        if r.get("note"):
            o.append(f'<text x="{pad}" y="{yy + 36}" font-size="10.5" fill="{MUTED}">{esc(r["note"])}</text>')
        o.append(f'<text x="{pad + lab_w}" y="{yy + 20}" font-size="11.5" fill="{INK2}">{esc(r.get("base_label", ""))}</text>')
        if r.get("status") == "ok" and r.get("agents_cell"):
            o.append(f'<text x="{pad + lab_w}" y="{yy + 36}" font-size="10.5" fill="{MUTED}">{r["agents_base"]} vs {r["agents_cell"]} 位</text>')
        for j, k in enumerate(columns):
            sp = METRICS[k]
            bx, by, bw, bh = x0 + col_w * j + 2, yy + 2, col_w - 4, row_h - 4
            m = (r.get("metrics") or {}).get(k)
            o.append("<g>")
            if r.get("status") != "ok":
                o.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="3" fill="none" stroke="{MUTED}" stroke-dasharray="3 3"/>')
                o.append(f'<text x="{bx + bw / 2}" y="{by + bh / 2 + 4}" font-size="11" fill="{MUTED}" text-anchor="middle">尚未施測</text>')
                o.append(f'<title>{esc(r["label"])}／{esc(sp["label"])}：尚未施測</title>')
                o.append("</g>")
                continue
            if sp["calendar"] and not r.get("calendar", True):
                o.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="3" fill="#f4f3ef"/>')
                o.append(f'<text x="{bx + bw / 2}" y="{by + bh / 2 + 4}" font-size="11" fill="{MUTED}" text-anchor="middle">無定義</text>')
                o.append(f'<title>{esc(r["label"])}／{esc(sp["label"])}：這個行情沒有真實日曆，沒有定義</title>')
                o.append("</g>")
                continue
            if not m or not m["computable"]:
                o.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="3" fill="url(#hatch)" stroke="{GRID}"/>')
                o.append(f'<text x="{bx + bw / 2}" y="{by + bh / 2 + 4}" font-size="11.5" font-weight="700" fill="{INK2}" text-anchor="middle" '
                         f'stroke="#efeeea" stroke-width="3" paint-order="stroke">不可算</text>')
                o.append(f'<title>{esc(r["label"])}／{esc(sp["label"])}：事件數低於下限，不可算（不補值）</title>')
                o.append("</g>")
                continue
            fill, white = effect_color(m["effect"], sp["thr"])
            ink = "#ffffff" if white else INK
            stroke = f'stroke="{INK}" stroke-width="2.2"' if m["class"] == "移動" else f'stroke="{GRID}"'
            o.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="3" fill="{fill}" {stroke}/>')
            star = "＊＊" if m["excludes_0_adj"] else "＊" if m["excludes_0"] else ""
            o.append(f'<text x="{bx + bw / 2}" y="{by + 17}" font-size="12.5" font-weight="700" fill="{ink}" text-anchor="middle">{esc(fmt_effect(sp, m["effect"]))}{star}</text>')
            o.append(f'<text x="{bx + bw / 2}" y="{by + 32}" font-size="10" fill="{ink}" text-anchor="middle">{esc(_fmt_interval(sp, m["lo"], m["hi"]))}</text>')
            tip = (f'{r["label"]}／{sp["label"]}：對照 {fmt_value(sp, m["base"])} → 此格 {fmt_value(sp, m["cell"])}；效果 {fmt_effect(sp, m["effect"])} '
                   f'{_fmt_interval(sp, m["lo"], m["hi"])}（95%）；分類 {m["class"]}')
            if "verdict" in m:
                tip += f'；距離目標 {m["dist_base"]:.3f} → {m["dist_cell"]:.3f}，判定 {m["verdict"]}'
            o.append(f'<title>{esc(tip)}</title>')
            o.append("</g>")
    ly = legend_y
    o.append(f'<text x="{pad}" y="{ly}" font-size="11.5" font-weight="700" fill="{INK}">怎麼讀</text>')
    for i, t in enumerate((-2, -1, 0, 1, 2)):
        o.append(f'<rect x="{pad + 54 + i * 44}" y="{ly - 12}" width="42" height="16" fill="{effect_color(t * 1.0, 1.0)[0]}" stroke="{GRID}"/>')
        o.append(f'<text x="{pad + 54 + i * 44 + 21}" y="{ly + 16}" font-size="10" fill="{INK2}" text-anchor="middle">{["−2", "−1", "0", "+1", "+2"][i]}</text>')
    o.append(f'<text x="{pad + 54 + 5 * 44 + 6}" y="{ly + 16}" font-size="10" fill="{INK2}">× 門檻</text>')
    lx = pad + 54 + 5 * 44 + 64
    o.append(f'<text x="{lx}" y="{ly}" font-size="11" fill="{INK2}">藍 = 低於對照、紅 = 高於對照（飽和 = 2 倍門檻）。第一行 = 效果（此格 − 對照），第二行 = 95% 配對 bootstrap 區間。</text>')
    o.append(f'<text x="{lx}" y="{ly + 16}" font-size="11" fill="{INK2}">＊ = 區間排除 0；＊＊ = 連 Bonferroni 區間（家族 {notes_family(notes)}）也排除 0；粗黑框 = 排除 0 且 |效果| ≥ 門檻（「移動」）。</text>')
    sx = pad
    o.append(f'<rect x="{sx}" y="{ly + 34}" width="30" height="16" rx="3" fill="url(#hatch)" stroke="{GRID}"/>')
    o.append(f'<text x="{sx + 38}" y="{ly + 46}" font-size="11" fill="{INK2}">不可算：事件數低於下限</text>')
    o.append(f'<rect x="{sx + 190}" y="{ly + 34}" width="30" height="16" rx="3" fill="#f4f3ef"/>')
    o.append(f'<text x="{sx + 228}" y="{ly + 46}" font-size="11" fill="{INK2}">無定義：這個行情沒有日曆</text>')
    o.append(f'<rect x="{sx + 410}" y="{ly + 34}" width="30" height="16" rx="3" fill="none" stroke="{MUTED}" stroke-dasharray="3 3"/>')
    o.append(f'<text x="{sx + 448}" y="{ly + 46}" font-size="11" fill="{INK2}">尚未施測</text>')
    for i, n in enumerate(shown):
        o.append(f'<text x="{pad}" y="{ly + 74 + 16 * i}" font-size="10.5" fill="{MUTED}">{esc(n)}</text>')
    o.append("</svg>")
    return "\n".join(o)


# ---------------------------------------------------------------------------------------------
# 2024 討論區機制檢查（事先登錄：docs/sim-knobs.md 第 7 節）
# ---------------------------------------------------------------------------------------------

EXPOSED = ("young_growth", "social_short")


def _agent_sums(dec: pd.DataFrame, led: pd.DataFrame, segments: tuple[str, ...]) -> pd.DataFrame:
    """tw_crash_2024.persona_sums 的代理人版：每位代理人一列，附 persona_id（人格）與 segment。"""
    import tw_crash_2024 as tw

    def pick(df):
        return df[df["segment"].isin(segments)].assign(persona=lambda d: d["agent"])

    ps = tw.persona_sums(pick(dec), pick(led))
    ps["persona_id"] = [a.rsplit("-r", 1)[0] for a in ps.index]
    return ps


def _s_metrics(arr: np.ndarray) -> dict[str, float]:
    import tw_crash_2024 as tw

    return tw.stats_from(dict(zip(tw.SUM_COLS, np.asarray(arr, float).sum(0))))


def forum_point_effects(base: tuple[pd.DataFrame, pd.DataFrame], cell: tuple[pd.DataFrame, pd.DataFrame]) -> dict[str, float]:
    """只算點估計（不 bootstrap）：D1 = 兩群合併的 S2 差、D2 = social_short 的 S2 差（關掉 − 開著）。"""
    import tw_crash_2024 as tw

    a, b = _agent_sums(*base, EXPOSED), _agent_sums(*cell, EXPOSED)
    cols = tw.SUM_COLS
    d1 = _s_metrics(b[cols].to_numpy(float))["S2_net_over_nav"] - _s_metrics(a[cols].to_numpy(float))["S2_net_over_nav"]
    sa, sb = a[a["segment"] == "social_short"], b[b["segment"] == "social_short"]
    d2 = _s_metrics(sb[cols].to_numpy(float))["S2_net_over_nav"] - _s_metrics(sa[cols].to_numpy(float))["S2_net_over_nav"]
    return {"D1": float(d1), "D2": float(d2)}


def forum_null_band(pair: tuple[pd.DataFrame, pd.DataFrame]) -> dict[str, Any]:
    """免費的噪音帶：把既有 run 的 6 次重複分成 3 對 3（10 種不同的切法），兩邊設定完全相同。
    每邊只有 3 次重複（正式比較每邊 6 次），所以這個帶偏寬、偏保守。回傳每種切法的 D1、D2 與最大絕對值。"""
    import itertools

    reps = sorted({int(a.rsplit("-r", 1)[1]) for a in pair[0]["agent"].unique()})
    if len(reps) != 6:
        raise ValueError("需要 6 次重複")
    effects = []
    for combo in itertools.combinations(reps, 3):
        if combo[0] != reps[0]:
            continue  # 左右對調是同一種切法
        rest = set(reps) - set(combo)
        effects.append(forum_point_effects(filter_reps(pair, set(combo)), filter_reps(pair, rest)))
    return {"splits": effects, "max_abs_D1": max(abs(e["D1"]) for e in effects), "max_abs_D2": max(abs(e["D2"]) for e in effects),
            "note": "每邊 3 次重複的切法（10 種）；正式比較每邊 6 次，所以這個帶偏寬、偏保守"}


def forum_check(base: tuple[pd.DataFrame, pd.DataFrame], cell: tuple[pd.DataFrame, pd.DataFrame], n_boot: int = N_BOOT, seed: int = SEED,
                null_band: dict[str, Any] | None = None) -> dict[str, Any]:
    """關掉討論區的 2024 機制檢查。base = 既有 tw2024 run（只取看得到討論區的兩群），cell = 同樣人格、關掉討論區的新 run。

    D1（主要）：兩群合併（8 位人格）的急跌日淨流向 ÷ 總資產（S2），配對的人格層級 bootstrap。
    D2（問題本身）：social_short 的 S2。只有 4 位人格，人格層級的區間在「4 位同向」時就排除 0（沒有效果時也有 12.5%），所以
        D2 的區間條件在這 4 位人格內重抽 6 次重複（只量 LLM 取樣雜訊），另報有幾位人格往同一方向。
    效果 = 關掉 − 開著；S2 越高 = 越不賣。"""
    import tw_crash_2024 as tw

    a, b = _agent_sums(*base, EXPOSED), _agent_sums(*cell, EXPOSED)
    if sorted(set(a["persona_id"])) != sorted(set(b["persona_id"])):
        raise ValueError("兩個 run 的人格不同；機制檢查必須是同一批人格")
    cols = tw.SUM_COLS

    def persona_arr(df):
        g = df.groupby("persona_id")[cols].sum().sort_index()
        return g.to_numpy(float)

    out: dict[str, Any] = {"reps_base": int(a.groupby("persona_id").size().iloc[0]), "reps_cell": int(b.groupby("persona_id").size().iloc[0])}
    A, B = persona_arr(a), persona_arr(b)
    n = len(A)
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    eff = np.array([_s_metrics(B[i])["S2_net_over_nav"] - _s_metrics(A[i])["S2_net_over_nav"] for i in idx])
    s1 = np.array([_s_metrics(B[i])["S1_count_ratio"] / _s_metrics(A[i])["S1_count_ratio"] for i in idx])
    pa, pb = _s_metrics(A), _s_metrics(B)
    lo, hi = np.percentile(eff[np.isfinite(eff)], [2.5, 97.5])
    out["D1_exposed_pooled"] = {"personas": n, "S2_base": _f(pa["S2_net_over_nav"]), "S2_cell": _f(pb["S2_net_over_nav"]),
                                "effect": _f(pb["S2_net_over_nav"] - pa["S2_net_over_nav"]), "lo": float(lo), "hi": float(hi),
                                "S1_base": _f(pa["S1_count_ratio"]), "S1_cell": _f(pb["S1_count_ratio"]),
                                "S1_cell_over_base_ci": [float(x) for x in np.percentile(s1[np.isfinite(s1)], [2.5, 97.5])] if np.isfinite(s1).sum() >= 20 else None}
    seg_a, seg_b = a[a["segment"] == "social_short"], b[b["segment"] == "social_short"]
    pids = sorted(set(seg_a["persona_id"]))
    ga = {p: seg_a[seg_a["persona_id"] == p][cols].to_numpy(float) for p in pids}
    gb = {p: seg_b[seg_b["persona_id"] == p][cols].to_numpy(float) for p in pids}
    pa2, pb2 = _s_metrics(np.vstack(list(ga.values()))), _s_metrics(np.vstack(list(gb.values())))
    rng = np.random.default_rng(seed + 1)
    draws = []
    for _ in range(n_boot):
        ta = sum(g[rng.integers(0, len(g), len(g))].sum(0) for g in ga.values())
        tb = sum(g[rng.integers(0, len(g), len(g))].sum(0) for g in gb.values())
        draws.append(_s_metrics(tb[None])["S2_net_over_nav"] - _s_metrics(ta[None])["S2_net_over_nav"])
    draws = np.asarray(draws)
    lo2, hi2 = np.percentile(draws[np.isfinite(draws)], [2.5, 97.5])
    per_persona = {p: _f(_s_metrics(gb[p])["S2_net_over_nav"] - _s_metrics(ga[p])["S2_net_over_nav"]) for p in pids}
    up = sum(1 for v in per_persona.values() if v is not None and v > 0)
    eff2 = pb2["S2_net_over_nav"] - pa2["S2_net_over_nav"]
    out["D2_social_short"] = {"personas": len(pids), "S2_base": _f(pa2["S2_net_over_nav"]), "S2_cell": _f(pb2["S2_net_over_nav"]), "effect": _f(eff2),
                              "lo": float(lo2), "hi": float(hi2), "per_persona_effect": per_persona, "personas_up": int(up),
                              "interval_note": "人格內重抽重複（只量取樣雜訊），不含人格抽樣的不確定",
                              "S1_base": _f(pa2["S1_count_ratio"]), "S1_cell": _f(pb2["S1_count_ratio"])}
    half = 0.5 * abs(pa2["S2_net_over_nav"])
    # 噪音帶（免費的 3 對 3 切法，見 forum_null_band）：效果的絕對值要超過帶內最大值，才算離開噪音
    nb1, nb2 = (null_band["max_abs_D1"], null_band["max_abs_D2"]) if null_band else (None, None)
    beyond2 = nb2 is None or abs(eff2) > nb2
    out["D1_exposed_pooled"]["null_band_max_abs"], out["D1_exposed_pooled"]["beyond_null_band"] = nb1, (None if nb1 is None else bool(abs(out["D1_exposed_pooled"]["effect"]) > nb1))
    out["D2_social_short"]["null_band_max_abs"], out["D2_social_short"]["beyond_null_band"] = nb2, (None if nb2 is None else bool(beyond2))
    if lo2 > 0 and eff2 >= half and up >= 3 and beyond2:
        verdict_txt = "討論區是主因：淨賣至少少了一半"
    elif lo2 > 0 and beyond2:
        verdict_txt = "討論區有貢獻，但不是主因（淨賣少了不到一半，或不到 3/4 的人格同向）"
    elif hi2 < 0 and beyond2:
        verdict_txt = "方向相反：關掉討論區後更偏淨賣"
    else:
        verdict_txt = "無法判定（區間含 0，或效果沒有超過噪音帶）；不寫成「討論區沒有影響」"
    out["decision"] = {"rule": "效果 = 關掉 − 開著（S2）；條件都要成立：D2 下界 > 0、效果的絕對值超過噪音帶（tw2024 的 3 對 3 切法最大值）。"
                               "再加「效果 ≥ 開著時 |S2| 的一半 且 ≥ 3/4 人格同向」→ 主因；否則 → 有貢獻。上界 < 0 且超過噪音帶 → 相反；其餘 → 無法判定",
                       "half_of_base": _f(half), "verdict": verdict_txt}
    return out


# ---------------------------------------------------------------------------------------------
# 階段 B：第二批人格（draw2）的複製（事先登錄：docs/sim-knobs.md 第 5B 節）
# ---------------------------------------------------------------------------------------------

STAGE_A_KEYS = ["effort_medium", "effort_low", "memory_none", "memory_full", "style_intuitive", "forum_off", "forum_all"]  # 同分時的固定順序
STAGE_B_K = 3
STAGE_B_FAMILY = STAGE_B_K * len(PRIMARY)  # 3 個格 × 3 個主要指標
DRAW2_SEGMENTS = {"segments": "segments_draw2", "segments_forumall": "segments_draw2_forumall"}


def stage_b_registry() -> dict[str, dict[str, Any]]:
    """階段 B 的 run：C0-draw2 與 7 個旋鈕格在 draw2 上的版本（同樣的旗標，只換客群檔與 tag）。
    只有選中的 K 個格會真的跑；run_id 由 SimConfig.run_id 產生。"""
    reg = cell_registry()
    out: dict[str, dict[str, Any]] = {}
    for key in ["base", *STAGE_A_KEYS]:
        cfg = reg[key]["config"]
        tag = "knob-d2-c0" if key == "base" else "knob-d2-" + cfg.tag.removeprefix("knob-")
        cfg2 = replace(cfg, segments=DRAW2_SEGMENTS[cfg.segments], tag=tag)
        out[key] = {"label": reg[key]["label"], "config": cfg2, "run_id": cfg2.run_id}
    return out


def cli_for(cfg: Any, until: int = HORIZON_DAY, confirm: bool = True) -> str:
    """SimConfig → run.py 的指令（只列和預設不同的旗標）。"""
    parts = ["uv run python scripts/invest/run.py --agent llm", f"--market {cfg.market}"]
    if cfg.segments != "segments":
        parts.append(f"--segments {cfg.segments}")
    parts += [f"--memory {cfg.memory}", f"--effort {cfg.effort}"]
    if cfg.style:
        parts.append(f"--style {cfg.style}")
    parts += [f"--reps {cfg.reps}", f"--until {until}", f"--tag {cfg.tag}"]
    if confirm:
        parts.append("--confirm")
    return " ".join(parts)


def stage_a_score(metrics: dict[str, Any] | None) -> float | None:
    """階段 A 的排序分數 = 三個主要指標中 |效果| ÷ 門檻 的最大值（只看可算的）；全部不可算 → None。"""
    if not metrics:
        return None
    vals = [abs(metrics[k]["effect"]) / METRICS[k]["thr"] for k in PRIMARY if metrics[k]["computable"] and metrics[k]["effect"] is not None]
    return max(vals) if vals else None


def select_stage_b(scores: dict[str, float | None], k: int = STAGE_B_K, order: list[str] | None = None) -> list[str]:
    """機械式選格：分數由大到小取前 k 個；同分依固定順序（STAGE_A_KEYS）；分數 None（全部不可算）排最後。
    輸入只含 7 個旋鈕格（處理組限定列、噪音列都不是候選）。"""
    order = order or STAGE_A_KEYS
    if set(scores) != set(order):
        raise ValueError(f"需要 {order} 全部的分數，收到 {sorted(scores)}")
    return sorted(order, key=lambda c: (-(scores[c] if scores[c] is not None else -1.0), order.index(c)))[:k]


def replication_status(effect_a: float | None, b: dict[str, Any] | None) -> str:
    """階段 B 的複製判定（每個格 × 主要指標）：和階段 A 同號且 draw2 的 95% 區間排除 0 → 重現；同號但區間含 0 → 方向一致、未達；
    反號 → 未重現；任一邊不可算（或效果剛好為 0）→ 不可算。"""
    if effect_a is None or not b or not b.get("computable") or b.get("effect") is None or effect_a == 0 or b["effect"] == 0:
        return "不可算"
    if (effect_a > 0) != (b["effect"] > 0):
        return "未重現"
    return "重現" if b["excludes_0"] else "方向一致、未達"


def pooled_compare(parts: list[tuple[np.ndarray, np.ndarray]], *, calendar: bool = True, family: int = STAGE_B_FAMILY,
                   targets: dict[str, float] | None = None) -> dict[str, Any]:
    """合併估計：把兩批人格（draw1、draw2）各自的（C0、此格）人格列疊起來，40 位人格一起做配對 bootstrap。"""
    base = np.vstack([b for b, _ in parts])
    cell = np.vstack([c for _, c in parts])
    return paired_compare(base, cell, calendar=calendar, family=family, targets=targets)


def _unit_pair(base_id: str, cell_id: str, day: int) -> tuple[np.ndarray, np.ndarray, int, int]:
    b, c = agent_frame(base_id, day), agent_frame(cell_id, day)
    ab, ib = unit_matrix(b)
    ac, ic = unit_matrix(c)
    if not ib.equals(ic):
        raise ValueError("兩個 run 的人格不同")
    return ab, ac, len(b), len(c)


def stage_b_rows(selected: list[str], targets: dict[str, float]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """每個選中的格 3 列：階段 A（draw1）、階段 B（draw2）、合併 40 位人格；run 不存在就標「尚未施測」。"""
    a_reg, b_reg = cell_registry(), stage_b_registry()
    rows, summary = [], {}
    for key in selected:
        blk = f"{a_reg[key]['label']}（階段 B 複製）"
        res: dict[str, Any] = {"cell": a_reg[key]["run_id"], "cell_draw2": b_reg[key]["run_id"], "metrics": {}}
        try:
            a1, a2, na1, na2 = _unit_pair(a_reg["base"]["run_id"], a_reg[key]["run_id"], HORIZON_DAY)
            b1, b2, nb1, nb2 = _unit_pair(b_reg["base"]["run_id"], b_reg[key]["run_id"], HORIZON_DAY)
        except (ValueError, FileNotFoundError) as exc:
            for lab in ("階段 A：draw1（C0 的 20 位人格）", "階段 B：draw2（新的 20 位人格）", "合併 40 位人格（標題效果）"):
                rows.append({"block": blk, "label": lab, "base_label": "", "status": "missing", "metrics": None})
            summary[key] = {**res, "status": "missing", "why": str(exc)}
            continue
        ma = paired_compare(a1, a2, family=STAGE_B_FAMILY, targets=targets)
        mb = paired_compare(b1, b2, family=STAGE_B_FAMILY, targets=targets)
        mp = pooled_compare([(a1, a2), (b1, b2)], targets=targets)
        status = {k: replication_status(ma[k]["effect"], mb[k]) for k in PRIMARY}
        short = " · ".join(f"P{i + 1} {status[k].replace('方向一致、未達', '一致未達')}" for i, k in enumerate(PRIMARY))
        rows += [
            {"block": blk, "label": "階段 A：draw1（C0 的 20 位人格）", "base_label": "C0", "status": "ok", "calendar": True, "agents_base": na1, "agents_cell": na2, "metrics": ma},
            {"block": blk, "label": "階段 B：draw2（新的 20 位人格）", "base_label": "C0-draw2", "status": "ok", "calendar": True, "agents_base": nb1, "agents_cell": nb2,
             "note": short, "metrics": mb},
            {"block": blk, "label": "合併 40 位人格（標題效果）", "base_label": "C0 ＋ C0-draw2", "status": "ok", "calendar": True,
             "agents_base": na1 + nb1, "agents_cell": na2 + nb2, "metrics": mp},
        ]
        summary[key] = {**res, "status": "ok", "replication": status, "stage_a": ma, "stage_b": mb, "pooled": mp,
                        "headline_metrics": [k for k in PRIMARY if status[k] == "重現"]}
    return rows, summary


def cmd_select_stageb(args: argparse.Namespace) -> int:
    """階段 A 全部跑完後：機械式選出前 K 個格，寫進 sim_knobs.json 的 stage_b_selection，並印出階段 B 的指令。"""
    reg, targets = cell_registry(), load_targets()
    rows = [{"label": reg[k]["label"], "base": reg["base"]["run_id"], "cell": reg[k]["run_id"], "day": HORIZON_DAY} for k in STAGE_A_KEYS]
    res = evaluate_rows(rows, family=FAMILY, targets=targets)
    missing = [STAGE_A_KEYS[i] for i, r in enumerate(res) if r["status"] != "ok"]
    if missing:
        print(f"階段 A 還沒跑完，不能選：{missing}")
        return 2
    scores = {k: stage_a_score(r["metrics"]) for k, r in zip(STAGE_A_KEYS, res)}
    chosen = select_stage_b(scores)
    b_reg = stage_b_registry()
    out = {"rule": "分數 = 三個主要指標中 |效果|÷門檻 的最大值；由大到小取前 3；同分依 STAGE_A_KEYS 的順序；全部不可算排最後",
           "scores": scores, "selected": chosen, "run_ids_draw2": {k: b_reg[k]["run_id"] for k in ["base", *chosen]},
           "commands": {k: cli_for(b_reg[k]["config"]) for k in ["base", *chosen]}}
    write_json("stage_b_selection", out)
    print("分數：", {k: (None if v is None else round(v, 3)) for k, v in scores.items()})
    print("選中：", chosen)
    for k, c in out["commands"].items():
        print(c)
    return 0


def cmd_stageb(args: argparse.Namespace) -> int:
    """階段 B 跑完後：階段 A、階段 B、合併三列 ＋ 複製判定 → docs/sim-knobs/heatmap_stageb.svg。"""
    sel_path = JSON_OUT
    sel = json.loads(sel_path.read_text(encoding="utf-8")).get("stage_b_selection") if sel_path.exists() else None
    if not sel:
        print("還沒有 stage_b_selection；先跑 select-stageb")
        return 2
    rows, summary = stage_b_rows(sel["selected"], load_targets())
    svg = render_heatmap_svg(rows, columns=["m1_pre", "m1_ratio", "m2", "m3", "trade_day_rate"], title="階段 B：第二批人格的複製（旋鈕 × 指標）",
                             subtitle="每個選中的格 3 列：階段 A（draw1）、階段 B（draw2，不相交的 20 位人格）、合併 40 位人格；效果 = 此格 − 同一批人格的 C0",
                             notes=[f"家族={STAGE_B_FAMILY}", "複製判定（寫在階段 B 列下方）：同號且 draw2 區間排除 0 = 重現；同號但區間含 0 = 一致未達；反號 = 未重現。標題效果 = 合併 40 位人格。"])
    SVG_DIR.mkdir(parents=True, exist_ok=True)
    (SVG_DIR / "heatmap_stageb.svg").write_text(svg, encoding="utf-8")
    write_json("stage_b", {"selected": sel["selected"], "cells": summary})
    for k, v in summary.items():
        print(k, v.get("replication", v.get("why")))
    return 0


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------


def write_json(section: str, payload: Any, path: Path = JSON_OUT) -> None:
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data[section] = payload
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


def _null_row(base_id: str, day: int, targets: dict[str, float]) -> dict[str, Any]:
    df = agent_frame(base_id, day)
    return {"block": "對照列", "label": "A/A：C0 的重複 0 對重複 1（沒有旋鈕）", "base_label": "C0 重複 0", "status": "ok", "calendar": True,
            "agents_base": int((df["rep"] == 0).sum()), "agents_cell": int((df["rep"] == 1).sum()), "note": "每邊 1 次重複；只有取樣雜訊",
            "metrics": aa_split(df, targets=targets)}


def cmd_aa(args: argparse.Namespace) -> int:
    reg = cell_registry()
    df = agent_frame(reg["base"]["run_id"], HORIZON_DAY)
    res = {"run_id": reg["base"]["run_id"], "day": HORIZON_DAY, "split": aa_split(df, targets=load_targets()), "permutation": aa_permutation(df)}
    write_json("aa", res)
    for k, v in res["permutation"].items():
        print(f"{k:16s} 排列 SD {v['sd']:.4f}  [{v['q025']:+.4f}, {v['q975']:+.4f}]  門檻 {v['thr']:.4f}")
    return 0


def cmd_v0(args: argparse.Namespace) -> int:
    reg = cell_registry()
    targets = load_targets()
    rows = [_null_row(reg["base"]["run_id"], HORIZON_DAY, targets), untreated_null_row(reg, targets), *evaluate_rows(v0_rows(), family=12, targets=targets)]
    SVG_DIR.mkdir(parents=True, exist_ok=True)
    svg = render_heatmap_svg(rows, title="熱圖 v0（描述）：旋鈕 × 指標，只用既有的 run",
                             subtitle="不是同一個設計：每列有自己的對照、行情與重複次數（見「對照」欄）；A 區前 57 天，B 區 120 天；效果 = 此格 − 對照",
                             notes=["家族=12", "v0 只有 C1、C2、記憶＋推理（兩個一起變）、不遮蔽 4 列在 taiex_replay 有結果；其餘 A 區列是本研究要跑的新格，尚未施測。區間 = 配對的人格層級 bootstrap 2,000 次。",
                                    "Bonferroni 家族 = 12（4 列 × 3 個主要指標）。這些列不是事先登錄的比較，只描述；不宣告贏家。"])
    (SVG_DIR / "heatmap_v0.svg").write_text(svg, encoding="utf-8")
    write_json("v0", {"horizon_day": HORIZON_DAY, "rows": rows})
    print(f"寫入 {SVG_DIR / 'heatmap_v0.svg'}（{len(rows)} 列）與 {JSON_OUT}")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    reg = cell_registry()
    targets = load_targets()
    rows = [{"block": "旋鈕格（前 57 天，每格 20 位人格 × 2 次重複，對照 = C0）", "label": reg[k]["label"], "base_label": "C0", "base": reg["base"]["run_id"],
             "cell": reg[k]["run_id"], "day": HORIZON_DAY, "note": ""} for k in reg if k != "base"]
    res = [_null_row(reg["base"]["run_id"], HORIZON_DAY, targets), untreated_null_row(reg, targets),
           *evaluate_rows(rows + forum_subset_rows(reg), family=FAMILY, targets=targets)]
    svg = render_heatmap_svg(res, title="旋鈕敏感度：哪個旋鈕移動哪個結果（C0 為基準，一次改一個因子）",
                             subtitle="taiex_replay 前 57 天（2020-01-02 到 04-01）；效果 = 此格 − C0；不宣告贏家",
                             notes=[f"家族={FAMILY}", "區間 = 配對的人格層級 bootstrap 2,000 次（20 位人格，同一人格的重複一起抽）；Bonferroni 區間用 10,000 次。M4 要 120 天，不納入。"])
    SVG_DIR.mkdir(parents=True, exist_ok=True)
    (SVG_DIR / "heatmap.svg").write_text(svg, encoding="utf-8")
    write_json("main", {"horizon_day": HORIZON_DAY, "family": FAMILY, "rows": res})
    done = sum(r["status"] == "ok" for r in res)
    print(f"寫入 {SVG_DIR / 'heatmap.svg'}：{done} 列有結果，{len(res) - done} 列尚未施測")
    return 0


def cmd_regress(args: argparse.Namespace) -> int:
    reg = cell_registry()
    frames = {}
    for k, v in reg.items():
        if (run_dir_of(v["run_id"]) / "run.json").exists():
            try:
                frames[k] = agent_frame(v["run_id"], HORIZON_DAY)
            except ValueError:
                pass
    out = {o: pooled_regression(frames, o) for o in AGENT_OUTCOMES} if len(frames) > 1 else {}
    write_json("regression", {"cells": sorted(frames), "results": out, "note": "探索用；叢集 = 人格（20 個）；區間用 t(19)"})
    for o, r in out.items():
        print(o, "R²", round(r["r2"], 3))
        for t in r["terms"]:
            print(f"  {t['term']:28s} {t['coef']:+.4f} [{t['lo']:+.4f}, {t['hi']:+.4f}]  ΔR² {t['delta_r2']}")
    return 0


def cmd_forum2024(args: argparse.Namespace) -> int:
    import tw_crash_2024 as tw

    base_dir = INVEST_OUT / "taiex_2024_crash_dall_x6_llm-ehigh_mem-ledger_tw2024"
    cell_id = forum2024_run_id()
    pair = tw.load_run(base_dir)
    res = forum_check(pair, tw.load_run(INVEST_OUT / cell_id), null_band=forum_null_band(pair))
    res.update(base_run=base_dir.name, cell_run=cell_id)
    write_json("forum2024", res)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


def filter_reps(pair: tuple[pd.DataFrame, pd.DataFrame], keep: set[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """只留某幾次重複（agent_id 的 -r<n> 後綴）。"""
    ok = lambda df: df[df["agent"].str.rsplit("-r", n=1).str[1].astype(int).isin(keep)]  # noqa: E731
    return ok(pair[0]), ok(pair[1])


def cmd_forum2024_null(args: argparse.Namespace) -> int:
    """免費：把既有 tw2024 run 的 6 次重複分成 0–2 與 3–5，兩邊設定完全相同。forum_check 應回「無法判定」；
    若回「主因」或「方向相反」，表示人格內重抽的區間太窄，第 7 節的判定規則要重新檢討。"""
    import tw_crash_2024 as tw

    pair = tw.load_run(INVEST_OUT / "taiex_2024_crash_dall_x6_llm-ehigh_mem-ledger_tw2024")
    res = forum_check(filter_reps(pair, {0, 1, 2}), filter_reps(pair, {3, 4, 5}))
    band = forum_null_band(pair)
    write_json("forum2024_null", {"split_0_2_vs_3_5": res, "band": band})
    print(json.dumps({k: res[k] for k in ("D1_exposed_pooled", "D2_social_short", "decision")}, ensure_ascii=False, indent=1))
    print("噪音帶（10 種 3 對 3）：", [(round(e["D1"], 4), round(e["D2"], 4)) for e in band["splits"]], "最大 |D1|", round(band["max_abs_D1"], 4), "最大 |D2|", round(band["max_abs_D2"], 4))
    return 0


def forum2024_run_id() -> str:
    from invest.sim import SimConfig

    return SimConfig(market="taiex_2024_crash_noforum", segments="segments_forum_exposed", reps=6, agent="llm", effort="high", memory="ledger",
                     tag="knob-forum2024").run_id


def main() -> int:
    for stream in (sys.stdout, sys.stderr):  # cp950 主控台（或導向檔案）印不出「−」「＊」等字元會當掉
        stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["aa", "v0", "analyze", "regress", "forum2024", "forum2024-null", "select-stageb", "stageb"])
    args = ap.parse_args()
    return {"aa": cmd_aa, "v0": cmd_v0, "analyze": cmd_analyze, "regress": cmd_regress, "forum2024": cmd_forum2024,
            "forum2024-null": cmd_forum2024_null, "select-stageb": cmd_select_stageb, "stageb": cmd_stageb}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())

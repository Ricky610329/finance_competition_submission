"""資訊梯子：代理人要看到多少，才像那一位真實客戶（FAR-Trans；事先登錄的第一階段，docs/info-ladder.md）。

25 位真實客戶（5 群 × 5 位），資訊分六階（0 行情與選項、1 銀行標籤、2 持股、3 交易習慣摘要、4 逐筆紀錄、5 統計模型的機率），
每個預測點 =（客戶, 原點週 t），預測第 t+1 週：有沒有交易（S1），如果有，買賣什麼（S2 到 S6，沿用 far_agent.py 的格式與計分）。
開發期 = 目標週在 2020 年（用來推）；驗收期 = 目標週在 2021 年（每一階、每個模型只考一次）。2022 年與保留的兩成客戶（DH）不用。

    # 只用 CPU（要面板與原始資料）：
    uv run --with scikit-learn --with lightgbm --with pyarrow --with psutil python scripts/experiments/info_ladder.py select
    uv run --with scikit-learn --with lightgbm --with pyarrow --with psutil python scripts/experiments/info_ladder.py export
    # 不花錢：
    uv run python scripts/experiments/info_ladder.py run --stage dev --rung 0 --model haiku --config r0_v1 --dry-run
    uv run python scripts/experiments/info_ladder.py run --stage dev --rung 0 --model haiku --config r0_v1 --mock
    uv run python scripts/experiments/info_ladder.py score --period dev            # 開發期（驗收期預設不算；--period exam 只在驗收的呼叫之後）
    # 付費（要先問使用者）：
    uv run python scripts/experiments/info_ladder.py run --stage dev --rung 0 --model haiku --config r0_v1 --spend-cap 1.0
    uv run python scripts/experiments/info_ladder.py run --stage exam --rung 4 --model sonnet --config r4_v3 --confirm-exam

資料與輸出都在 outputs/info_ladder/（不進 git）。真實客戶 ID 不寫進任何檔案；sample.json 只有面板的內部編號 cid 與匿名代號（A01 到 E05）。
重的資料處理（面板、擬合）在 info_ladder_data.py（延遲 import），這個檔案的純函式（抽樣、區塊、提示、計分、判定）不需要面板。
"""

from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import far_agent as fa  # noqa: E402  （格式、剖析、計分、校準、快取、帳本；只 import）

ROOT = fa.ROOT
WORKDIR = ROOT / "outputs" / "info_ladder"
CONFIG_PATH = ROOT / "configs" / "info_ladder.yaml"
OUT_JSON = ROOT / "docs" / "experiments" / "info_ladder.json"

# ---- 登錄的常數（docs/info-ladder.md）-------------------------------------------------------------------------
SEED = 20261126
GROUPS = (1, 2, 3, 4, 5)  # 1 到 4：保守、收益、平衡、積極；5：很少動的人
GROUP_LETTER = {1: "A", 2: "B", 3: "C", 4: "D", 5: "E"}
GROUP_NAME = {1: "保守", 2: "收益", 3: "平衡", 4: "積極", 5: "很少動"}
PER_GROUP = 5
MIN_WEEKS_2019 = 8  # 第 1 到 4 群：2019 年有交易的週數 ≥ 8
MAX_WEEKS_RARE = 2  # 第 5 群：2018 到 2019 年有交易的週數 ≤ 2
POINTS_PER_YEAR, MAX_TRADE_POINTS = 20, 12
PERIOD_YEAR = {"dev": 2020, "exam": 2021}
PANEL_START = pd.Timestamp("2018-01-01")  # 面板第 0 週的週一（far_panel.Config.start）
FOLDS = tuple(f"{y}Q{q}" for y in (2020, 2021) for q in (1, 2, 3, 4))  # 滾動季（far_train.FOLDS 同一組）
LAST_ALLOWED = pd.Timestamp("2021-12-31")
REPS, BOOT_SEED = 2000, 42
MODELS = {"haiku": fa.MODEL, "sonnet": "claude-sonnet-5-5"}
# 登錄的花費上限（美元，docs/info-ladder.md 13.3）：Haiku 開發期合計 25、Haiku 驗收 6、Sonnet（開發加驗收合計）45。--spend-cap 只能調低，不能調高過這些
REGISTERED_CAP = {("dev", "haiku"): 25.0, ("exam", "haiku"): 6.0, ("dev", "sonnet"): 45.0, ("exam", "sonnet"): 45.0}
SONNET_RUNGS = (0, 4, 5)  # 13.3：Sonnet 只跑第 0、4、5 階（開發期那一次只用來擬合校準參數，不調提示）


def cap_steps(stage: str, model_key: str) -> tuple[str, ...]:
    """上限計算要加總的帳本步驟：Sonnet 的開發期與驗收期共用 45 美元。"""
    return ("dev|sonnet", "exam|sonnet") if model_key == "sonnet" else (f"{stage}|{model_key}",)
CHARS_PER_TOKEN = 3.3  # 英文加代碼與數字的粗估（只用在花費預估）
EST_CALL_COST = {"haiku": 0.002, "sonnet": 0.02}  # 還沒有任何花費紀錄時，上限檢查用的每次呼叫預估
STEPS = ("S1", *fa.STAGES5)  # 六步（S1 = 下週有沒有交易）
SCORE_NAMES = ("when", "what", "total")  # 何時動、動什麼、總分
SCORE_LABEL = {"when": "何時動", "what": "動什麼", "total": "總分"}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# =============================================================================================
# 1. 日曆：預測點的目標週必須整週落在某一個滾動季裡（2020Q1 到 2021Q4）
# =============================================================================================


def target_span(origin_week: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    """原點週 t 的目標週（t+1）的週一與週日。"""
    s = PANEL_START + pd.Timedelta(days=7 * (int(origin_week) + 1))
    return s, s + pd.Timedelta(days=6)


def target_fold(origin_week: int) -> str | None:
    """目標週整週在同一個季、而且那個季是八個滾動季之一 → 季標籤；跨季（或不在 2020、2021）→ None。跨季的週沒有任何一折的評估期，所以沒有參照，不能抽。"""
    s, e = target_span(origin_week)
    if (s.year, s.quarter) != (e.year, e.quarter):
        return None
    lab = f"{s.year}Q{s.quarter}"
    return lab if lab in FOLDS else None


def quarter_start(label: str) -> pd.Timestamp:
    """'2020Q3' → 2020-07-01。"""
    return pd.Timestamp(year=int(label[:4]), month=3 * (int(label[-1]) - 1) + 1, day=1)


def eligible_origin_weeks(year: int) -> list[int]:
    """目標週整週在這一年的某個滾動季裡的原點週。"""
    out = []
    for w in range(0, 400):
        f = target_fold(w)
        if f is not None and int(f[:4]) == year:
            out.append(w)
    return out


def half_of(origin_week: int) -> int:
    """目標週在上半年 = 1、下半年 = 2（驗收期上、下半年分開報）。"""
    return 1 if target_span(origin_week)[1].month <= 6 else 2


def weeks_within(lo: str, hi: str) -> list[int]:
    """整週落在 [lo, hi]（含）的週編號（週一 ≥ lo、週日 ≤ hi）。"""
    a, b = pd.Timestamp(lo), pd.Timestamp(hi)
    out = []
    for w in range(0, 400):
        s = PANEL_START + pd.Timedelta(days=7 * w)
        if s >= a and s + pd.Timedelta(days=6) <= b:
            out.append(w)
    return out


# =============================================================================================
# 2. 抽樣：25 位客戶與每人每年 20 個預測點（純函式；面板的處理在 info_ladder_data.py）
# =============================================================================================


def summarise_customers(panel: pd.DataFrame, positions: pd.DataFrame, dh_clusters: set[int], kyc_rule: str = "clean") -> pd.DataFrame:
    """每位客戶的資格欄位（只用 2019 年底以前的資料）。
    panel 要有 cid、cluster、week、n_tx_1w、kyc_risk、kyc_risk_pred、kyc_risk_na、kyc_clean（kyc_rule = "no_fallback" 時還要 kyc_fallback）；positions 要有 cid、week、units、price。
    「2019 年底」= 整週在 2019-12-31 以前的最後一週；有面板列才有資格。
    「真實填答」：kyc_rule = "clean"（現行的 sample.json）：不是演算法推估、不是缺值，而且標籤是第 t 週以前的紀錄（kyc_clean = 沒有 fallback 且問卷日期 ≤ 週日；問卷日期缺值也會被排除）；
    "no_fallback"：只排除推估、缺值與 fallback（標籤來自較晚的列）。登錄文件只說「真實填答（不取演算法推估的）」，兩種都符合；前者較嚴。"""
    wk_1819 = weeks_within("2018-01-01", "2019-12-31")
    wk_2019 = weeks_within("2019-01-01", "2019-12-31")
    end_w = max(wk_1819)
    traded = panel[panel["n_tx_1w"].to_numpy() > 0]
    n2019 = traded[traded["week"].isin(wk_2019)].groupby("cid").size()
    n1819 = traded[traded["week"].isin(wk_1819)].groupby("cid").size()
    last = panel[panel["week"] == end_w].set_index("cid")
    out = pd.DataFrame({"cluster": last["cluster"].astype(int)})
    out["is_dh"] = out["cluster"].isin(dh_clusters)
    out["risk"] = last["kyc_risk"]
    if kyc_rule not in ("clean", "no_fallback"):
        raise ValueError(kyc_rule)
    ok_label = (last["kyc_clean"] == 1) if kyc_rule == "clean" else (last["kyc_fallback"] == 0)
    out["risk_real"] = (last["kyc_risk_na"] == 0) & (last["kyc_risk_pred"] == 0) & ok_label & last["kyc_risk"].notna()
    held = positions[(positions["week"] == end_w) & (positions["units"] > 0) & positions["price"].notna()]["cid"].unique()
    out["holds"] = out.index.isin(held)
    out["n_wk_2019"] = n2019.reindex(out.index).fillna(0).astype(int)
    out["n_wk_1819"] = n1819.reindex(out.index).fillna(0).astype(int)
    return out


def eligible_by_group(summary: pd.DataFrame) -> dict[int, np.ndarray]:
    """第 1 到 4 群：該風險等級（真實填答）、2019 年有交易的週數 ≥ 8；第 5 群：真實填答（等級不限）、2018 到 2019 年有交易的週數 ≤ 2。共同：非 DH、2019 年底仍持有至少一檔有價格的部位。"""
    base = (~summary["is_dh"]) & summary["holds"] & summary["risk_real"]
    out: dict[int, np.ndarray] = {}
    for g in (1, 2, 3, 4):
        m = base & (summary["risk"] == g - 1) & (summary["n_wk_2019"] >= MIN_WEEKS_2019)
        out[g] = np.sort(summary.index[m].to_numpy())
    out[5] = np.sort(summary.index[base & (summary["n_wk_1819"] <= MAX_WEEKS_RARE)].to_numpy())
    return out


def draw_persons(eligible: dict[int, np.ndarray], cluster_of: Callable[[int], int], seed: int = SEED, per_group: int = PER_GROUP) -> list[dict[str, Any]]:
    """每群在合格的人裡隨機抽 per_group 位。一個隨機數產生器（種子 seed），依第 1 到 5 群的次序消耗；合格的人先依 cid 排序。
    同一個客戶群（關聯戶）在全部 25 位裡最多一位（比「每群內最多一位」更嚴，因為之後的 bootstrap 以客戶為獨立單位）。"""
    rng = np.random.default_rng(seed)
    used: set[int] = set()
    persons: list[dict[str, Any]] = []
    for g in GROUPS:
        pool = np.sort(np.asarray(eligible[g]))
        perm = rng.permutation(len(pool))
        n = 0
        for k in perm:
            c = int(pool[k])
            cl = int(cluster_of(c))
            if cl in used:
                continue
            used.add(cl)
            n += 1
            persons.append({"pid": f"{GROUP_LETTER[g]}{n:02d}", "cid": c, "cluster": cl, "group": g})
            if n == per_group:
                break
        if n < per_group:
            raise ValueError(f"第 {g} 群只有 {n} 位合格（需要 {per_group}）")
    return persons


def draw_person_year(trade_weeks: list[int], notrade_weeks: list[int], rng: np.random.Generator, total: int = POINTS_PER_YEAR, max_trade: int = MAX_TRADE_POINTS) -> list[dict[str, Any]]:
    """一位客戶一年的預測點：有交易的目標週全取，超過 max_trade 個時隨機取 max_trade 個；其餘名額從沒交易的目標週隨機取。
    回傳 [{"week", "trade", "pi"}]（pi = 被抽到的機率；有交易的 = 取的個數 ÷ 有交易的週數）。輸入先排序，所以和輸入次序無關。"""
    T, N = sorted(int(x) for x in trade_weeks), sorted(int(x) for x in notrade_weeks)
    if len(T) > max_trade:
        pick_t = sorted(int(x) for x in rng.choice(T, size=max_trade, replace=False))
    else:
        pick_t = T
    pi_t = len(pick_t) / len(T) if T else 0.0
    k = min(total - len(pick_t), len(N))
    pick_n = sorted(int(x) for x in rng.choice(N, size=k, replace=False)) if k > 0 else []
    pi_n = len(pick_n) / len(N) if N else 0.0
    return [{"week": w, "trade": 1, "pi": pi_t} for w in pick_t] + [{"week": w, "trade": 0, "pi": pi_n} for w in pick_n]


def normalised_weights(points: list[dict[str, Any]]) -> None:
    """每個預測點的權重 = 被抽到機率的倒數，在每位客戶、每個年度內正規化成總和 1（原地寫入 point["weight"]）。"""
    tot: dict[tuple[str, int], float] = {}
    for p in points:
        tot[(p["pid"], p["year"])] = tot.get((p["pid"], p["year"]), 0.0) + 1.0 / p["pi"]
    for p in points:
        p["weight"] = (1.0 / p["pi"]) / tot[(p["pid"], p["year"])]


def make_sample(persons: list[dict[str, Any]], flags: dict[int, dict[int, int]], seed: int = SEED) -> dict[str, Any]:
    """persons：draw_persons 的輸出；flags[cid] = {原點週: y_trade}（只含面板有的原點週）。每人每年：從「目標週整週在滾動季裡」的原點週抽預測點。
    每個（客戶, 年）用自己的隨機數產生器 default_rng([seed, cid, 年])，所以結果和處理次序無關。"""
    points: list[dict[str, Any]] = []
    for per in persons:
        for year in (2020, 2021):
            wks = [w for w in eligible_origin_weeks(year) if w in flags[per["cid"]]]
            tw = [w for w in wks if flags[per["cid"]][w] == 1]
            nw = [w for w in wks if flags[per["cid"]][w] == 0]
            rng = np.random.default_rng([seed, per["cid"], year])
            for d in draw_person_year(tw, nw, rng):
                s, e = target_span(d["week"])
                points.append({"pid": per["pid"], "cid": per["cid"], "year": year, "period": "dev" if year == 2020 else "exam", "week": d["week"],
                               "target_start": str(s.date()), "quarter": target_fold(d["week"]), "half": half_of(d["week"]), "trade": d["trade"], "pi": d["pi"]})
    points.sort(key=lambda p: (p["pid"], p["year"], p["week"]))
    for i, p in enumerate(points):
        p["id"] = i
    normalised_weights(points)
    doc: dict[str, Any] = {"version": 1, "seed": seed, "persons": persons, "points": points}
    doc["sha256"] = sample_hash(doc)
    return doc


def sample_hash(doc: dict[str, Any]) -> str:
    return fa.sha256_json({k: doc[k] for k in ("version", "seed", "persons", "points")})


def verify_sample(doc: dict[str, Any]) -> None:
    if doc.get("sha256") != sample_hash(doc):
        raise AssertionError("sample.json 的內容和它自己的雜湊不符（預測點的清單被改過）")
    for p in doc["points"]:
        s, e = target_span(p["week"])
        if e > LAST_ALLOWED or target_fold(p["week"]) is None:
            raise AssertionError(f"預測點 {p['id']} 的目標週不在 2020Q1 到 2021Q4 的滾動季裡")


def sample_summary(doc: dict[str, Any]) -> dict[str, Any]:
    """只有彙總：各群人數、各年有交易與沒交易的預測點數、有沒有人某一年完全沒有交易。不含任何客戶編號。"""
    pts = pd.DataFrame(doc["points"])
    per = pd.DataFrame(doc["persons"])
    out: dict[str, Any] = {"n_persons": int(len(per)), "persons_by_group": {GROUP_NAME[int(g)]: int(n) for g, n in per.groupby("group").size().items()},
                           "points_by_year": {}, "persons_without_trade_in_year": {}, "sha256": doc["sha256"], "seed": doc["seed"]}
    for y in (2020, 2021):
        d = pts[pts["year"] == y]
        out["points_by_year"][str(y)] = {"trade": int((d["trade"] == 1).sum()), "no_trade": int((d["trade"] == 0).sum())}
        tr = d.groupby("pid")["trade"].sum()
        out["persons_without_trade_in_year"][str(y)] = sorted(tr.index[tr == 0].tolist()) if len(tr) else []
    return out


# =============================================================================================
# 3. 脈絡：交易習慣摘要（第 3 階，由程式計算）與逐筆紀錄（第 4 階）
# =============================================================================================

CAT_NAMES = ("stock", "fund", "bond")


def order_lines(book: Any, c: int, t: int, cat_of: np.ndarray) -> list[dict[str, Any]]:
    """第 t 週（含）以前、不含期初載入的「訂單行」：同一週、同一方向、同一檔資產合成一行（金額加總）。book 是 far_agent_export.OrderBook。"""
    d = book.slice(c, t)
    beh = d[~d["is_open"]]
    g = beh.groupby(["week", "side", "isin"], sort=True)["eur"].sum().reset_index()
    out = []
    for r in g.itertuples():
        k = int(cat_of[int(r.isin)])
        out.append({"week": int(r.week), "side": "BUY" if r.side == 1 else "SELL", "asset": int(r.isin), "cat": CAT_NAMES[k] if 0 <= k < 3 else None, "eur": float(r.eur)})
    return out


def habit_summary(lines: list[dict[str, Any]], t: int) -> dict[str, Any]:
    """登錄的交易習慣摘要（docs/info-ladder.md 第 5 節第 3 階）：近 4、13、52 週有交易的週數；距上次交易幾週；買與賣的比例；買過的類別占比；單筆金額的中位數；重複買同一檔的比例。
    「訂單行」= 同一週、同一方向、同一檔資產（金額加總）。比例的分母都是訂單行數（買與賣的比例用全部的行；類別占比與重複買進用買進的行）；
    重複買進 = 這一行買的資產，客戶在更早的週已經買過。第 t 週以後的行一律忽略（防守性：呼叫端本來就只給 ≤ t 的）。沒有資料的項目 = None。"""
    ls = sorted((x for x in lines if x["week"] <= t), key=lambda x: (x["week"], x["side"], x["asset"]))
    weeks = {x["week"] for x in ls}
    out: dict[str, Any] = {f"act_{k}w": sum(1 for w in weeks if t - k + 1 <= w <= t) for k in (4, 13, 52)}
    out["weeks_since_last"] = (t - max(weeks)) if weeks else None
    out["n_lines"] = len(ls)
    buys = [x for x in ls if x["side"] == "BUY"]
    out["n_buy_lines"] = len(buys)
    out["buy_share"] = len(buys) / len(ls) if ls else None
    out["mix"] = {c: sum(1 for x in buys if x["cat"] == c) / len(buys) for c in CAT_NAMES} if buys else None
    out["median_eur"] = float(np.median([x["eur"] for x in ls])) if ls else None
    seen: set[int] = set()
    rep = 0
    last_week = None
    week_buys: list[int] = []
    for x in buys:  # 依週分組：同一週買的不算「更早」
        if last_week is not None and x["week"] != last_week:
            seen.update(week_buys)
            week_buys = []
        last_week = x["week"]
        if x["asset"] in seen:
            rep += 1
        week_buys.append(x["asset"])
    out["repeat_buy_share"] = rep / len(buys) if buys else None
    return out


def last_trade_weeks(lines: list[dict[str, Any]], t: int) -> dict[str, int | None]:
    """距上次買進、上次賣出幾週（第 t 週以前的訂單行；沒有 = None）。"""
    out: dict[str, int | None] = {}
    for key, side in (("buy", "BUY"), ("sell", "SELL")):
        ws = [x["week"] for x in lines if x["side"] == side and x["week"] <= t]
        out[key] = (t - max(ws)) if ws else None
    return out


def position_history(lines: list[dict[str, Any]], t: int, assets: dict[str, int]) -> dict[str, dict[str, Any]]:
    """對目前持有的每一檔（assets = {代碼: 資產編號}）：這位客戶過去買它的週數、賣它的週數、距上次買、上次賣各幾週（只用 week ≤ t 的訂單行；沒有 = None）。期初載入不是訂單，所以從沒交易過的持股都是 0、0。"""
    out: dict[str, dict[str, Any]] = {}
    for code, a in assets.items():
        w = {side: sorted({x["week"] for x in lines if x["asset"] == a and x["side"] == side and x["week"] <= t}) for side in ("BUY", "SELL")}
        out[code] = {"buy_weeks": len(w["BUY"]), "sell_weeks": len(w["SELL"]), "last_buy": (t - w["BUY"][-1]) if w["BUY"] else None, "last_sell": (t - w["SELL"][-1]) if w["SELL"] else None}
    return out


def ladder_ctx_from_book(book: Any, c: int, t: int, codes: list[str], desc: list[str], cat_of: np.ndarray, held: list[str] | None = None) -> dict[str, Any]:
    """訂單簿衍生的脈絡（逐筆紀錄與習慣摘要）。book.slice 只回傳 week ≤ t 的訂單，所以不可能看到未來。"""
    import far_agent_export as fx

    ctx = fx.build_orders_ctx(book, c, t, codes, desc, cat_of)
    lines = order_lines(book, c, t, cat_of)
    ctx["habits"] = habit_summary(lines, t)
    ctx["own_last"] = last_trade_weeks(lines, t)
    if held is not None:
        idx = {c_: i for i, c_ in enumerate(codes)}
        ctx["pos_hist"] = position_history(lines, t, {h: idx[h] for h in held})
    return ctx


# =============================================================================================
# 4. 區塊與提示（每一階只含該階允許的區塊）
# =============================================================================================

# 登錄的梯子（docs/info-ladder.md 第 5 節）。每階 = 前一階再加一塊；區塊名稱 → 提示模板的變數見 BLOCK_VAR
RUNG_BLOCKS: dict[int, tuple[str, ...]] = {
    0: ("market", "bins", "candidates", "positions_codes"),
    1: ("market", "bins", "candidates", "positions_codes", "tags"),
    2: ("market", "bins", "candidates", "tags", "positions_full"),
    3: ("market", "bins", "candidates", "tags", "positions_full", "habits"),
    4: ("market", "bins", "candidates_own", "tags", "positions_full", "habits", "orders"),
    5: ("market", "bins", "candidates_own", "tags", "positions_full", "habits", "orders", "model"),
}
# 格式區塊（第二輪，docs/info-ladder.md 之外的「寫法」層）：不帶個人資訊（priors），或只是把逐筆紀錄整理成次數、沒有新增資訊（own_stats）。值 = 最低可開的階
EXTRA_BLOCKS = {"priors": 0, "own_stats": 4, "position_history": 4}
BLOCK_VAR = {"market": "market", "bins": "bins", "candidates": "candidates", "candidates_own": "candidates", "positions_codes": "positions", "positions_full": "positions",
             "tags": "tags", "habits": "habits", "orders": "orders", "model": "model_block", "priors": "priors", "own_stats": "own_stats", "position_history": "position_history"}
TEMPLATE_VARS = ("market", "candidates", "bins", "tags", "positions", "habits", "orders", "model_block")  # forecast_v1 宣告的變數
TEMPLATE_VARS_V2 = (*TEMPLATE_VARS, "priors", "own_stats")  # forecast_v2 宣告的變數
TEMPLATE_VARS_ALL = (*TEMPLATE_VARS_V2, "position_history")  # forecast_v3 宣告的變數


def pct1(x: float | None) -> str:
    return "n/a" if x is None or not math.isfinite(x) else f"{x * 100:+.1f}%"


def block_market_v1(row: dict[str, Any]) -> str:
    """行情：等權股票指數近 13 週的週報酬與 4、13 週報酬（far_agent 的區塊，原樣）。"""
    return fa.block_market(row["ctx"])


def block_market_v2(row: dict[str, Any]) -> str:
    """v1 加一句全體客戶的歷史交易頻率（母體資訊，不是這位客戶的；登錄的第 0 階內容沒有列這一項，所以不在起始設定；之後要不要採用是一輪「推」的決定）。
    注意：這是銀行全體客戶週的比例（約 1 到 2%），這 25 位開發期的實際比例約 23%（抽樣偏向有交易的人與週，權重之後才還原），代理人看到這句話會往低處猜。"""
    base = float(row["meta"]["L0"]["S1"])
    return fa.block_market(row["ctx"]) + f" Across all customers of the bank in the past, about {base * 100:.1f}% of customer-weeks contained at least one order."


def block_bins_v1(row: dict[str, Any]) -> str:
    return fa.block_bins(row["meta"]["bins_eur"])


def candidate_entries(ctx: dict[str, Any], own: bool) -> list[dict[str, Any]]:
    """這一階看得到的候選資產：人氣前 30 檔（第 0 到 3 階只有這些）；第 4 階起再加上這位客戶自己交易過、且在候選集裡的資產（最近的 20 檔）。"""
    return [a for a in ctx["cands"] if own or a["pop_rank"]]


def block_candidates_v1(row: dict[str, Any], own: bool) -> str:
    c = row["ctx"]
    ents = candidate_entries(c, own)
    shown = len(ents)
    lines = [f"{c['n_cand']} candidate assets in total; the {shown} listed below are the only ones you may name in Q2. The other {c['n_cand'] - shown} can only be covered by \"other_candidates\". "
             "\"Popularity\" = number of bank customers who bought the asset in the last 4 weeks. \"Return\" = price change of the asset over the 4 or 13 weeks ending at week 0."]

    def own_txt(a: dict[str, Any]) -> str:
        o = a["own"]
        if not o:
            return "this customer: never traded"
        if o["last_w"] is None:
            return f"this customer: no orders in the record, {'held from before the record' if o['held'] else 'not held now'}"
        last = "in week 0" if o["last_w"] == 0 else f"in week {o['last_w']}"
        return f"this customer: bought {o['nbuy']}x, sold {o['nsell']}x, last order {last}, {'currently held' if o['held'] else 'not held now'}"

    def line(a: dict[str, Any]) -> str:
        s = f"- {a['code']} [{a['desc']}]: popularity {a['pop4']}; return last 4 weeks {pct1(a.get('ret4'))}, last 13 weeks {pct1(a.get('ret13'))}"
        return s + (f"; {own_txt(a)}" if own else "")

    pop = [a for a in ents if a["pop_rank"]]
    lines.append("Most popular, from most to least popular:")
    lines += [line(a) for a in pop]
    extra = [a for a in ents if not a["pop_rank"]]
    if extra:
        lines.append("Other assets this customer has traded before, most recent first:")
        lines += [line(a) for a in extra]
    return "\n".join(lines)


def block_positions_codes_v1(row: dict[str, Any]) -> str:
    """第 0、1 階：只有持股的代號與類別（依代號排序，不依市值；沒有數量、占比、損益、持有多久）。選項 = 持股代號，所以不能隱藏（docs/info-ladder.md 第 5 節）。"""
    c = row["ctx"]
    hs = sorted(c["holdings"], key=lambda h: h["code"])
    if not hs:
        return "The customer holds no positions (cash and holdings at other institutions are not known)."
    lines = ["The customer holds these positions, listed by code (amounts, shares, returns and holding periods are not shown; cash and holdings at other institutions are not known):"]
    lines += [f"- {h['code']} [{h['desc']}]" for h in hs]
    if c["n_hold"] > len(hs):
        lines.append(f"- {c['n_hold'] - len(hs)} more positions are not listed; they can only be covered by \"other_holdings\".")
    return "\n".join(lines)


def block_positions_full_v1(row: dict[str, Any]) -> str:
    return fa.block_holdings(row["ctx"])


RISK_NAMES = ("Conservative", "Income", "Balanced", "Aggressive")
TYPE_NAMES = ("Mass", "Premium", "Professional", "Legal Entity", "Inactive")
CAP_NAMES = ("under 30,000 EUR", "30,000 to 80,000 EUR", "80,000 to 300,000 EUR", "over 300,000 EUR")


def decode_tags(panel_row: dict[str, Any]) -> dict[str, Any] | None:
    """面板的 KYC 欄位 → 標籤。kyc_clean ≠ 1（沒有「第 t 週以前」的紀錄，標籤來自較晚的列）一律不給（None）。"""
    if int(panel_row.get("kyc_clean", 0)) != 1:
        return None

    def pick(v: Any, names: tuple[str, ...]) -> str | None:
        return names[int(v)] if v is not None and not (isinstance(v, float) and math.isnan(v)) else None

    return {"type": pick(panel_row.get("kyc_type"), TYPE_NAMES), "risk": pick(panel_row.get("kyc_risk"), RISK_NAMES), "risk_pred": bool(panel_row.get("kyc_risk_pred", 0)),
            "cap": pick(panel_row.get("kyc_cap"), CAP_NAMES), "cap_pred": bool(panel_row.get("kyc_cap_pred", 0))}


def block_tags_v1(row: dict[str, Any]) -> str:
    t = row["ctx"].get("tags")
    if not t:
        return "No labels are recorded for this customer as of week 0."
    est = " (estimated by the bank's algorithm)"
    return (f"Customer type: {t['type'] or 'not available'}. Risk level: {(t['risk'] + (est if t['risk_pred'] else '')) if t['risk'] else 'not available'}. "
            f"Investment capacity: {(t['cap'] + (est if t['cap_pred'] else '')) if t['cap'] else 'not available'}.")


def block_habits_v1(row: dict[str, Any]) -> str:
    h = row["ctx"]["habits"]
    if h["n_lines"] == 0:
        return "The customer has no orders in the record."
    since = "in week 0" if h["weeks_since_last"] == 0 else f"{h['weeks_since_last']} weeks before week 0"
    lines = [f"Weeks with at least one order: {h['act_4w']} of the last 4 weeks, {h['act_13w']} of the last 13 weeks, {h['act_52w']} of the last 52 weeks. The last order was {since}.",
             f"An order line = one asset bought or sold in one week. Of all {h['n_lines']} order lines in the record, {h['buy_share'] * 100:.0f}% are purchases and {100 - h['buy_share'] * 100:.0f}% are sales; the median amount of a line is {fa.eur(h['median_eur'])} EUR."]
    if h["mix"]:
        lines.append("Purchase lines by category: " + ", ".join(f"{k} {v * 100:.0f}%" for k, v in h["mix"].items()) + f". Share of purchase lines that buy an asset the customer had already bought in an earlier week: {h['repeat_buy_share'] * 100:.0f}%.")
    else:
        lines.append("The customer has no purchases in the record.")
    return "\n".join(lines)


def block_orders_v1(row: dict[str, Any]) -> str:
    return fa.block_orders(row["ctx"])


def block_model_v1(row: dict[str, Any]) -> str:
    """統計模型的機率：S1（有沒有交易）加上 far_agent 的 S2 到 S6 區塊（M 層、截斷後）。"""
    txt = fa.block_model(row, fa.truncate_tier(row, "M"), row["meta"]["asset_desc"])
    first, rest = txt.split("\n", 1)
    return first + f"\nQ0 (any order in week +1): {fa.fmt_p(float(row['s1']['M']))}\n" + rest


def block_priors_v1(row: dict[str, Any]) -> str:
    """全行客戶的參考比例（該預測點所屬那一季的 L0 層：訓練期的頻率，只用該季以前的資料），白話列出。不含 S1（全行交易比例）；不含任何客戶層級的欄位。"""
    l0, bins = row["meta"]["L0"], row["meta"]["bins_eur"]
    pc = lambda x: f"{float(x) * 100:.1f}%"  # noqa: E731
    edges = fa.bins_text_short(bins)
    s3 = l0["S3"]
    lines = ["These proportions describe all customers of the bank, from the bank's past records. They are the average over all customers, not about this customer.",
             f"- Type of week (Q1), among weeks with at least one order: " + ", ".join(f"{n} {pc(v)}" for n, v in zip(fa.S2_NAMES, l0["S2"])) + ".",
             "- Total bought in a week with purchases (Q3): " + ", ".join(f"bin{i + 1} {edges[i]} {pc(v)}" for i, v in enumerate(l0["S4"])) + ".",
             f"- Main purchase (Q2): in {pc(s3['q'])} of weeks with purchases the main purchase is an asset outside the candidate list (\"OTHER_stock\", \"OTHER_fund\", \"OTHER_bond\"); "
             "of those, " + ", ".join(f"{n} {pc(v)}" for n, v in zip(fa.OTHER_BUY, s3["shares"])) + ".",
             f"- Main sale (Q4): in {pc(l0['S5']['q'])} of weeks with sales the main sale is an asset that is not among the listed positions (\"{fa.OTHER_SELL}\").",
             "- Share sold of the main sold position (Q5): " + ", ".join(f"{n} {pc(v)}" for n, v in zip(fa.S6_NAMES, l0["S6"])) + "."]
    return "\n".join(lines)


def block_own_stats_v1(row: dict[str, Any]) -> str:
    """這位客戶自己紀錄的次數（把逐筆紀錄整理成次數；只有第 4、5 階可以開，沒有新增資訊）。次數來自面板的累計欄位（只到第 t 週），距上次買賣來自訂單簿（week ≤ t）。"""
    c, bins = row["ctx"], row["meta"]["bins_eur"]
    if "own_last" not in c:
        raise KeyError("ctx 沒有 own_last：先跑 info_ladder.py export-extra")
    bo, so, bt = c["own_class"]
    edges = fa.bins_text_short(bins)
    am, fr = c["own_amount"], c["own_frac"]
    lines = ["These counts come from this customer's own orders up to week 0 (only weeks with orders are counted).",
             f"- Type of week (Q1): only purchases {bo} weeks, only sales {so} weeks, both {bt} weeks."]
    lines.append("- Total bought in a week with purchases (Q3): " + (", ".join(f"bin{i + 1} {edges[i]} {am[i]} times" for i in range(5)) + "." if sum(am) else "no weeks with purchases yet."))
    lines.append("- Share sold of the main sold position (Q5): " + (f"less than half {fr[0]} times, half or more but not all {fr[1]} times, all {fr[2]} times." if sum(fr) else "no such sales yet."))
    ago = lambda w: "never" if w is None else ("in week 0" if w == 0 else f"{w} weeks before week 0")  # noqa: E731
    lines.append(f"- Last purchase: {ago(c['own_last']['buy'])}; last sale: {ago(c['own_last']['sell'])}.")
    return "\n".join(lines)


def block_position_history_v1(row: dict[str, Any]) -> str:
    """目前持有的每一檔（依持股區塊的次序，市值由大到小）：這位客戶過去買它的週數、賣它的週數、距上次買與上次賣幾週。只有第 4、5 階可以開（逐筆紀錄的整理，沒有新增資訊）。"""
    c = row["ctx"]
    if "pos_hist" not in c:
        raise KeyError("ctx 沒有 pos_hist：先跑 info_ladder.py export-extra")
    if not c["holdings"]:
        return "The customer holds no positions."
    ago = lambda w: "never" if w is None else ("in week 0" if w == 0 else f"{w} weeks before week 0")  # noqa: E731
    lines = ["Counts of the customer's own orders in each listed position, up to week 0 (opening holdings are not orders, so a position that was never traded shows 0 and 0):"]
    for h in c["holdings"]:
        x = c["pos_hist"][h["code"]]
        lines.append(f"- {h['code']}: bought in {x['buy_weeks']} weeks, sold in {x['sell_weeks']} weeks; last purchase {ago(x['last_buy'])}; last sale {ago(x['last_sell'])}")
    return "\n".join(lines)


BLOCK_FORMATS: dict[str, dict[str, Callable[..., str]]] = {
    "position_history": {"v1": block_position_history_v1},
    "priors": {"v1": block_priors_v1}, "own_stats": {"v1": block_own_stats_v1},
    "market": {"v1": block_market_v1, "v2": block_market_v2}, "bins": {"v1": block_bins_v1},
    "candidates": {"v1": lambda row: block_candidates_v1(row, False)}, "candidates_own": {"v1": lambda row: block_candidates_v1(row, True)},
    "positions_codes": {"v1": block_positions_codes_v1}, "positions_full": {"v1": block_positions_full_v1},
    "tags": {"v1": block_tags_v1}, "habits": {"v1": block_habits_v1}, "orders": {"v1": block_orders_v1}, "model": {"v1": block_model_v1},
}


# =============================================================================================
# 5. 具名設定
# =============================================================================================


@dataclass(frozen=True)
class RungConfig:
    name: str
    rung: int
    template: str
    effort: str
    max_tokens: int
    blocks: tuple[str, ...]
    formats: tuple[tuple[str, str], ...] = ()
    final: bool = False
    note: str = ""

    def fmt(self, block: str) -> str:
        return dict(self.formats).get(block, "v1")

    def digest(self) -> str:
        """設定本身加兩個模板檔的內容：定稿後、驗收之前要一致（鎖檔記錄它）。"""
        h = hashlib.sha256(json.dumps({"name": self.name, "rung": self.rung, "template": self.template, "effort": self.effort, "max_tokens": self.max_tokens,
                                       "blocks": self.blocks, "formats": self.formats}, sort_keys=True).encode())
        for kind in ("system", "user"):
            p = ROOT / "prompts" / f"{self.template}.{kind}.j2"
            h.update(p.read_bytes().replace(b"\r\n", b"\n"))
        return h.hexdigest()


def parse_configs(doc: dict[str, Any]) -> dict[str, RungConfig]:
    out: dict[str, RungConfig] = {}
    allowed = {"rung", "template", "effort", "max_tokens", "blocks", "formats", "final", "note"}
    for name, d in (doc.get("configs") or {}).items():
        bad = set(d) - allowed
        if bad:
            raise ValueError(f"設定 {name} 有不認得的欄位：{sorted(bad)}")
        rung = int(d["rung"])
        if rung not in RUNG_BLOCKS:
            raise ValueError(f"設定 {name}：階 {rung} 不在 0 到 5")
        blocks = tuple(d["blocks"])
        registered = tuple(b for b in blocks if b not in EXTRA_BLOCKS)
        extras = [b for b in blocks if b in EXTRA_BLOCKS]
        if registered != RUNG_BLOCKS[rung]:
            raise ValueError(f"設定 {name}：第 {rung} 階登錄的區塊必須是 {list(RUNG_BLOCKS[rung])}，不是 {list(registered)}（區塊內容不能在推的時候改）")
        if len(set(extras)) != len(extras) or any(rung < EXTRA_BLOCKS[b] for b in extras):
            raise ValueError(f"設定 {name}：格式區塊 {extras} 不能重複，而且 own_stats、position_history 只有第 4、5 階可以開（它們是逐筆紀錄的整理）")
        fm = tuple(sorted((d.get("formats") or {}).items()))
        for b, v in fm:
            if v not in BLOCK_FORMATS.get(b, {}):
                raise ValueError(f"設定 {name}：區塊 {b} 沒有格式版本 {v}")
        out[name] = RungConfig(name, rung, d["template"], d.get("effort", "high"), int(d.get("max_tokens", 16000)), blocks, fm, bool(d.get("final", False)), d.get("note", ""))
    return out


def load_configs(path: Path = CONFIG_PATH) -> dict[str, RungConfig]:
    return parse_configs(yaml.safe_load(path.read_text(encoding="utf-8")))


def build_blocks(row: dict[str, Any], cfg: RungConfig) -> dict[str, str | None]:
    out: dict[str, str | None] = {v: None for v in TEMPLATE_VARS_ALL}
    for b in cfg.blocks:
        out[BLOCK_VAR[b]] = BLOCK_FORMATS[b][cfg.fmt(b)](row)
    return out


def allowed_codes(row: dict[str, Any], cfg: RungConfig) -> set[str]:
    """Q2 可以點名的資產碼 = 這一階的候選清單裡的碼；有模型區塊（第 5 階）再加上模型前 10 名（區塊裡顯示的）。"""
    s = {a["code"] for a in candidate_entries(row["ctx"], "candidates_own" in cfg.blocks)}
    if "model" in cfg.blocks:
        s |= set(fa.truncate_tier(row, "M")["S3"]["named"])
    return s


def render_point(row: dict[str, Any], cfg: RungConfig):
    """一個預測點的提示。只讀 row['ctx']、row['meta']、row['cands']／['hold']／['tiers']／['s1']；不讀 row['truth']（測試檢查）。"""
    from llm import load_prompt

    prompt = load_prompt(cfg.template)
    blocks = build_blocks(row, cfg)
    extra = [k for k, v in blocks.items() if v is not None and k not in prompt.variables]
    if extra:
        raise ValueError(f"設定 {cfg.name} 開了模板 {cfg.template} 沒有宣告的區塊：{extra}")
    return prompt.render(**{k: v for k, v in blocks.items() if k in prompt.variables}), allowed_codes(row, cfg)


# =============================================================================================
# 6. 輸出（多一格 p_trade）、呼叫、快取、帳本與執行
# =============================================================================================


def output_schema_ladder() -> dict[str, Any]:
    s = copy.deepcopy(fa.output_schema())
    s["properties"]["p_trade"] = {"type": "number"}
    s["required"] = ["p_trade", *s["required"]]
    return s


def parse_p_trade(text: str) -> float | None:
    """p_trade 必須是 0 到 1（含）的有限數字（布林與字串不算）；否則 None（呼叫端改用全體比例 L0，並記錄）。"""
    body, _ = fa.strip_fence(text or "")
    try:
        obj = json.loads(body)
    except ValueError:
        return None
    v = obj.get("p_trade") if isinstance(obj, dict) else None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or not 0.0 <= float(v) <= 1.0:
        return None
    return float(v)


def cost_of(usage: dict[str, int], model_key: str) -> float:
    """Haiku：沿用 far_agent 的價格；Sonnet：直接呼叫的價格（不走 Batch，不打五折）。"""
    if model_key == "haiku":
        return fa.usage_cost(usage)
    import far_agent2 as fa2

    return fa2.cost_usd(usage, model_key, False)


def live_call_ladder(prompt: Any, model_key: str, cfg: RungConfig) -> dict[str, Any]:
    """一次直接呼叫（llm.complete 永遠不走 Batch；Sonnet 也一樣）。結構化輸出、cfg 的推理強度。"""
    import llm

    settings = replace(llm.get_settings(), anthropic_effort=cfg.effort)
    t0 = time.time()
    try:
        r = llm.complete(list(prompt.system), prompt.user, model=MODELS[model_key], max_tokens=cfg.max_tokens, settings=settings, output_schema=output_schema_ladder())
    except llm.RefusalError:
        return {"text": "", "stop_reason": "refusal", "seconds": round(time.time() - t0, 2), "usage": {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}}
    return {"text": r.text, "stop_reason": r.stop_reason, "seconds": round(time.time() - t0, 2),
            "usage": {"input": r.input_tokens, "output": r.output_tokens, "cache_read": r.cache_read_tokens, "cache_write": r.cache_write_tokens}}


def mock_call_ladder(prompt: Any, row: dict[str, Any], arm: str, attempt: int) -> dict[str, Any]:
    """替身：S2 到 S6 用隨機 Dirichlet，p_trade 在全體比例附近亂動。只依 prompt 雜湊決定，所以可重現。"""
    seed = int(hashlib.sha256(f"{prompt.prompt_hash}|{arm}|{attempt}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    out = fa.mock_json(row, "A", rng)
    base = float(row["s1"]["M"]) if "Q0 (any order" in prompt.user else float(row["meta"]["L0"]["S1"])
    out["p_trade"] = float(np.clip(base * np.exp(rng.normal(0.0, 0.6)), 0.001, 0.999))
    return {"text": json.dumps(out), "stop_reason": "end_turn", "seconds": 0.0, "usage": {"input": 4000, "output": 1500, "cache_read": 0, "cache_write": 0}}


class SpendCapReached(fa.SpendCapReached):
    pass


def effective_cap(stage: str, model_key: str, user_cap: float | None) -> float | None:
    """登錄的上限與 --spend-cap 取小的（--spend-cap 調不高過登錄的上限；cmd_run 對更高的值直接拒絕）。"""
    caps = [c for c in (REGISTERED_CAP.get((stage, model_key)), user_cap) if c is not None]
    return min(caps) if caps else None


def run_points(rows: list[dict[str, Any]], cfg: RungConfig, model_key: str, *, stage: str, mock: bool, workers: int, cache: fa.Cache, ledger: fa.Ledger,
               cap: float | None, rep: int = 1, call_fn: Callable[..., dict[str, Any]] | None = None, chunk: int | None = None,
               cap_steps_: tuple[str, ...] | None = None) -> dict[int, dict[str, Any]]:
    """每個預測點：渲染提示、呼叫（或讀快取）、剖析；整個不是 JSON 或 S2 到 S6 全無效就重試一次（自己的快取鍵）；仍無效 → S2 到 S6 換 L0。
    p_trade 不合法 → 換全體比例 L0（記錄，不重試）。快取鍵 =（提示雜湊, 模型｜推理強度｜第幾次重複, 嘗試次序）；noise 的第二次用 rep = 2，所以不讀第一次的快取。
    花費超過 cap 就停（拋 SpendCapReached）；已回來的成功結果先寫進快取與帳本。回傳 {預測點 id: 結果}。"""
    arm = f"{model_key}|{cfg.effort}|rep{rep}"
    step = f"{stage}|{model_key}"
    cap_steps_ = cap_steps_ or (step,)
    spent = lambda: sum(ledger.spent(x) for x in cap_steps_)  # noqa: E731
    rendered = {r["id"]: render_point(r, cfg) for r in rows}
    by_id = {r["id"]: r for r in rows}
    state: dict[int, dict[str, Any]] = {}
    chunk = chunk or max(16, 2 * workers)

    def evaluate(rid: int, attempt: int, rec: dict[str, Any]) -> dict[str, Any]:
        row = by_id[rid]
        parsed, info = fa.parse_response(rec["text"], row, rendered[rid][1])
        info["stop_reason"] = rec.get("stop_reason")
        valid = info["json_ok"] and any(parsed[s] is not None for s in fa.STAGES5 if not (s == "S6" and not row["hold"]))
        return {"parsed": parsed, "info": info, "attempts": attempt + 1, "valid": valid, "p_trade": parse_p_trade(rec["text"]) if info["json_ok"] else None}

    for attempt in (0, 1):
        groups: dict[str, list[int]] = {}
        pending: list[int] = []
        for r in rows:
            rid = r["id"]
            if attempt == 1 and (rid not in state or state[rid]["valid"]):
                continue
            key = fa.call_key(rendered[rid][0].prompt_hash, arm, attempt)
            rec = cache.data.get(key)
            if rec is not None:
                state[rid] = evaluate(rid, attempt, rec)
            elif key in groups:
                groups[key].append(rid)
            else:
                groups[key] = [rid]
                pending.append(rid)
        n_calls = sum(1 for x in ledger.rows if x["step"] == step)
        avg = ledger.spent(step) / n_calls if n_calls else EST_CALL_COST[model_key]
        for c0 in range(0, len(pending), chunk):
            batch = pending[c0:c0 + chunk]
            proj = max(avg, 0.0005) * len(batch) * 1.5
            if cap is not None and not mock and spent() + proj > cap:
                raise SpendCapReached(f"{'＋'.join(cap_steps_)} 已花 {spent():.3f} 美元，下一批預估再花 {proj:.3f}，會超過上限 {cap:.2f}")

            def one(rid: int) -> dict[str, Any]:
                p = rendered[rid][0]
                if call_fn is not None:
                    return call_fn(p, by_id[rid], arm, attempt)
                return mock_call_ladder(p, by_id[rid], arm, attempt) if mock else live_call_ladder(p, model_key, cfg)

            failures: list[tuple[int, str]] = []
            done: list[int] = []
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = {pool.submit(one, rid): rid for rid in batch}
                for fut in as_completed(futs):  # 每個呼叫一回來就寫進快取與帳本，之後某個呼叫出錯也不會讓已付費的結果不見
                    rid = futs[fut]
                    try:
                        res = fut.result()
                    except Exception as exc:  # noqa: BLE001  連線、額度、重試用盡：不快取，續跑時會重送
                        failures.append((rid, f"{type(exc).__name__}: {exc}"))
                        continue
                    p = rendered[rid][0]
                    cache.put({"key": fa.call_key(p.prompt_hash, arm, attempt), "row": rid, "arm": arm, "attempt": attempt, **res})
                    cost = 0.0 if mock else cost_of(res["usage"], model_key)
                    ledger.add({"step": step, "row": rid, "arm": arm, "attempt": attempt, "cost": cost, "usage": res["usage"], "seconds": res["seconds"], "stop_reason": res["stop_reason"],
                                "config": cfg.name, "rung": cfg.rung})
                    done.append(rid)
            avg = ledger.spent(step) / max(1, sum(1 for x in ledger.rows if x["step"] == step))
            for rid in done:
                key = fa.call_key(rendered[rid][0].prompt_hash, arm, attempt)
                for rid2 in groups[key]:
                    state[rid2] = evaluate(rid2, attempt, cache.data[key])
            if failures:
                raise fa.CallFailures(f"{len(failures)} 個呼叫失敗（已快取的成功結果保留；重跑同一個指令續跑）：{failures[:3]}")
    out: dict[int, dict[str, Any]] = {}
    for r in rows:
        st = state[r["id"]]
        meta = r["meta"]
        if st["valid"]:
            fc, fb = fa.assemble_forecast(st["parsed"], r, meta)
        else:
            fc, fb = fa.l0_forecast(r, meta), list(fa.STAGES5)
        pt = st["p_trade"]
        out[r["id"]] = {"forecast": fc, "p_trade": pt if pt is not None else float(meta["L0"]["S1"]), "p_trade_fallback": pt is None,
                        "info": {**st["info"], "attempts": st["attempts"], "row_invalid": not st["valid"], "fallback_stages": fb}}
    return out


def fc_to_json(fc: dict[str, Any]) -> dict[str, Any]:
    return fa.jf(fc)


def fc_from_json(d: dict[str, Any]) -> dict[str, Any]:
    a = lambda x: np.asarray(x, np.float64)  # noqa: E731
    out: dict[str, Any] = {"S2": a(d["S2"]), "S4": a(d["S4"])}
    out["S3"] = {"named": {k: float(v) for k, v in d["S3"]["named"].items()}, "other": float(d["S3"]["other"]), "oth": a(d["S3"]["oth"])}
    out["S5"] = {"named": {k: float(v) for k, v in d["S5"]["named"].items()}, "other": float(d["S5"]["other"]), "sell": float(d["S5"]["sell"])}
    s6 = d["S6"]
    out["S6"] = None if s6 is None else {"named": {k: a(v) for k, v in s6["named"].items()}, "other": a(s6["other"])}
    return out


def results_to_json(res: dict[int, dict[str, Any]]) -> dict[str, Any]:
    return {str(i): {"forecast": fc_to_json(r["forecast"]), "p_trade": r["p_trade"], "p_trade_fallback": r["p_trade_fallback"], "info": fa.jf(r["info"])} for i, r in res.items()}


def results_from_json(d: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {int(i): {"forecast": fc_from_json(r["forecast"]), "p_trade": float(r["p_trade"]), "p_trade_fallback": bool(r["p_trade_fallback"]), "info": r["info"]} for i, r in d.items()}


# =============================================================================================
# 7. 計分：何時動、動什麼、總分；校準（只用開發期）；以客戶為單位的配對重抽
# =============================================================================================


def s1_apply(p: float, tau: float = 1.0, lam: float = 0.0) -> float:
    """S1 的校準（和 S2 到 S6 同一個形式）：兩個結果（有／沒有交易）取 τ 次方正規化，再和均勻（0.5）混合 λ。(1, 0) = 不校準。"""
    p = min(max(float(p), 1e-12), 1 - 1e-12)
    if tau != 1.0:
        a, b = p ** tau, (1 - p) ** tau
        p = a / (a + b)
    return (1.0 - lam) * p + lam * 0.5


def s1_nll(p: float, y: int) -> float:
    return float(-fa.fj.s1_lp(np.array([min(max(p, 0.0), 1.0)]), np.array([y]))[0])


def fit_s1_calibration(ps: np.ndarray, ys: np.ndarray, ws: np.ndarray) -> tuple[float, float]:
    """在格點上取加權平均對數似然最大者；平手取格點裡先出現的（(1, 0) 在最前面）。權重 = 預測點的權重（和計分同一個目標）。"""
    best, best_ll = (1.0, 0.0), -math.inf
    for tau in fa.TAUS:
        for lam in fa.LAMS:
            pc = np.array([s1_apply(p, tau, lam) for p in ps])
            ll = float(-(ws * np.array([s1_nll(p, int(y)) for p, y in zip(pc, ys)])).sum() / ws.sum())
            if ll > best_ll + 1e-12:
                best, best_ll = (tau, lam), ll
    return best


def fit_calibration_all(rows: list[dict[str, Any]], fcs: list[dict[str, Any]], ps: list[float]) -> dict[str, tuple[float, float]]:
    """六步各一組 (τ, λ)。S2 到 S6 沿用 far_agent.fit_calibration（有交易的預測點、未加權）；S1 用全部預測點、加權。呼叫端只能給開發期的點。"""
    out = fa.fit_calibration(rows, fcs)
    out["S1"] = fit_s1_calibration(np.array(ps), np.array([r["trade"] for r in rows]), np.array([r["weight"] for r in rows]))
    return {s: out[s] for s in STEPS}


def crossfit_calibration_all(rows: list[dict[str, Any]], fcs: list[dict[str, Any]], ps: list[float]) -> list[dict[str, tuple[float, float]]]:
    """原點週奇偶交叉擬合（偶數週的點用奇數週擬合的參數，反之亦然）：開發期「樣本外」的校準後分數（和樣本內的並列報告）。"""
    par = np.array([r["week"] % 2 for r in rows])
    cals: dict[int, dict[str, tuple[float, float]]] = {}
    for a in (0, 1):
        idx = [i for i in range(len(rows)) if par[i] != a]
        cals[a] = fit_calibration_all([rows[i] for i in idx], [fcs[i] for i in idx], [ps[i] for i in idx])
    return [cals[int(par[i])] for i in range(len(rows))]


def score_arm(rows: list[dict[str, Any]], fcs: list[dict[str, Any]], ps: list[float], cals: dict[str, tuple[float, float]] | list[dict[str, tuple[float, float]]] | None,
              full: bool = False) -> dict[str, np.ndarray]:
    """每個預測點的負對數似然。回傳 {"s1": (n,)、"cond": (n,)（沒交易 = nan）、S2..S6: (n,)（不適用 = nan）}。
    full = True：未截斷的模型（fcs 是 tiers 的名稱，只用在「截斷的代價」那一欄；ps 照用）。"""
    n = len(rows)
    out = {"s1": np.zeros(n), "cond": np.full(n, np.nan), **{s: np.full(n, np.nan) for s in fa.STAGES5}}
    for i, (r, f, p) in enumerate(zip(rows, fcs, ps)):
        cal = cals[i] if isinstance(cals, list) else cals
        tau, lam = (cal or {}).get("S1", (1.0, 0.0))
        out["s1"][i] = s1_nll(s1_apply(p, tau, lam), r["trade"])
        if r["trade"] == 1:
            if full:
                sc = fa.score_vectors(r, fa.full_vecs(r, f))
            else:
                sc = fa.score_vectors(r, fa.expand_forecast(f, r, {s: cal[s] for s in fa.STAGES5} if cal else None))
            out["cond"][i] = -sc["cond"]
            for s in fa.STAGES5:
                if s in sc:
                    out[s][i] = -sc[s]
    return out


def customer_stats(sc: dict[str, np.ndarray], weights: np.ndarray, trade: np.ndarray, cust: np.ndarray, n_cust: int, mask: np.ndarray | None = None) -> np.ndarray:
    """(客戶, 3, 2)：三個分數（何時動、動什麼、總分）各自的（權重 × 分數 的加總, 權重的加總）。
    何時動：全部預測點；動什麼：有交易的預測點；總分：全部預測點，分數 = S1 ＋（有交易時）S2 到 S6。"""
    m = np.ones(len(weights), bool) if mask is None else mask
    tr = (trade == 1) & m
    cond = np.where(tr, sc["cond"], 0.0)
    total = sc["s1"] + cond
    out = np.zeros((n_cust, 3, 2))
    for k, (v, sel) in enumerate(((sc["s1"], m), (cond, tr), (total, m))):
        out[:, k, 0] = np.bincount(cust, weights=np.where(sel, weights * v, 0.0), minlength=n_cust)
        out[:, k, 1] = np.bincount(cust, weights=np.where(sel, weights, 0.0), minlength=n_cust)
    return out


def pooled(stats: np.ndarray) -> np.ndarray:
    """(…, C, 3, 2) → (…, 3)：全部客戶合併後的加權平均（分母為 0 = nan）。不是每人各算一個再平均。"""
    s = stats.sum(axis=-3)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(s[..., 1] > 0, s[..., 0] / s[..., 1], np.nan)


def boot_indices(n_cust: int, reps: int = REPS, seed: int = BOOT_SEED) -> np.ndarray:
    """以客戶為單位的重抽（不分層）：(reps, n_cust) 個客戶編號。所有臂、所有階共用同一批重抽 = 配對。"""
    return np.random.default_rng(seed).integers(0, n_cust, size=(reps, n_cust))


def boot_scores(stats: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """stats (C, 3, 2) → (reps, 3)：每次重抽的合併分數。"""
    return pooled(stats[idx])


def g_value(rule: np.ndarray, x: np.ndarray, model: np.ndarray) -> np.ndarray:
    """補上幾成：G = (規則 − x) ÷ (規則 − 模型)，用合併後的分數算。規則 − 模型 ≤ 0 的重抽 = nan（G 沒有定義）。"""
    d = rule - model
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(d > 0, (rule - x) / d, np.nan)


def interval(draws: np.ndarray, point: float | None = None) -> dict[str, Any]:
    """重抽的 95% 百分位區間（只用有定義的重抽）；n_valid = 有定義的重抽數。"""
    v = np.asarray(draws, np.float64)
    ok = v[np.isfinite(v)]
    out = {"point": None if point is None or not math.isfinite(point) else float(point), "n_valid": int(len(ok)), "n_reps": int(len(v)), "n_undefined": int(len(v) - len(ok))}
    if len(ok) >= 20:
        out["lo"], out["hi"] = float(np.percentile(ok, 2.5)), float(np.percentile(ok, 97.5))
    else:
        out["lo"], out["hi"] = None, None
    return out


# =============================================================================================
# 8. 判定（docs/info-ladder.md 第 9 節；機械地套規則）
# =============================================================================================

WORDS = ("成功", "未達門檻", "無法判定", "較差")


def verdict_threshold(lo: float | None, hi: float | None, thr: float, n_undefined: int = 0) -> str:
    """H1、H3：區間下界 ≥ 門檻 → 成功；整段 < 門檻 → 未達門檻；其餘 → 無法判定。區間不存在（有定義的重抽太少）→ 無法判定。
    G 在「規則 − 模型 ≤ 0」的重抽上沒有定義：只要有任何一次這樣的重抽，區間不可靠（等於兩端都可能更寬），一律 無法判定（驗收之前就寫定，之後不改）。"""
    if lo is None or hi is None or n_undefined > 0:
        return "無法判定"
    if lo >= thr:
        return "成功"
    if hi < thr:
        return "未達門檻"
    return "無法判定"


def verdict_improvement(lo: float | None, hi: float | None) -> str:
    """H2、H4：總分的改善，區間整段 > 0 → 成功；整段 < 0 → 較差；含 0 → 無法判定。"""
    if lo is None or hi is None:
        return "無法判定"
    if lo > 0:
        return "成功"
    if hi < 0:
        return "較差"
    return "無法判定"


H4_RUNGS = (0, 4, 5)  # 13.3：只有這幾階有 Sonnet 的結果


def verdict_vs_model(lo: float | None, hi: float | None) -> str:
    """H3（13.2 第 3 列）：第 5 階對統計模型的配對差（vs_model = 模型 − 這一階，正 = 比模型好）：整段 < 0（整段比模型差）→ 未達門檻；其餘（含 0 或整段 > 0）→ 成功；缺值 → 無法判定。"""
    if lo is None or hi is None:
        return "無法判定"
    return "未達門檻" if hi < 0 else "成功"


def compute_verdicts(exam: dict[str, Any]) -> dict[str, Any]:
    """exam = score 的驗收期輸出（校準後、總分）。docs/info-ladder.md 第 9 節加 13.2 的修訂：
    H1（主要）：第 4 階、Sonnet 的總分對簡單規則的配對差（vs_rule）：整段 > 0 成功、整段 < 0 較差、含 0 或缺值 無法判定。
    H1_original：原登錄的 G 下界 ≥ 0.5（不是主要）。H2：第 1 到 4 階各對前一階（兩個模型分開，有兩階都跑過的才有）。
    H3：第 5 階（兩個模型分開）的總分對統計模型的配對差（vs_model）：整段 < 0 未達門檻；其餘成功。H3_original：原登錄的 G 下界 ≥ 0.9。
    H4：Sonnet 對 Haiku，只在第 0、4、5 階。"""
    arms, comps = exam["arms"], exam["comparisons"]
    out: dict[str, Any] = {"H1": None, "H1_original": None, "H2": {}, "H3": {}, "H3_original": {}, "H4": {}}

    def g_ci(model: str, rung: int) -> dict[str, Any] | None:
        a = arms.get(f"{model}:rung{rung}")
        return a["G"]["total"] if a else None

    def vs(model: str, rung: int, tag: str) -> dict[str, Any] | None:
        a = arms.get(f"{model}:rung{rung}")
        return a[tag]["cal"]["total"] if a and tag in a else None

    undef = lambda g: int(g.get("n_undefined", 0) or 0)  # noqa: E731
    c = vs("sonnet", 4, "vs_rule")
    if c is not None:
        out["H1"] = {"verdict": verdict_improvement(c["lo"], c["hi"]), "vs_rule_total": c, "primary": True, "note": "第 4 階、Sonnet、校準後總分，規則 − 這一階（正 = 比規則好）"}
    g = g_ci("sonnet", 4)
    if g is not None:
        v = verdict_threshold(g["lo"], g["hi"], 0.5, undef(g))
        note = "整段 < 0：不如簡單規則" if g["hi"] is not None and g["hi"] < 0 and not undef(g) else ""
        if undef(g):
            note = f"G 的重抽有 {undef(g)} 次分母（規則 − 模型）≤ 0，沒有定義；區間不可靠 → 無法判定"
        out["H1_original"] = {"verdict": v, "G": g, "threshold": 0.5, "note": note, "primary": False}
    for model in ("haiku", "sonnet"):
        for k in range(1, 5):
            c = comps.get(f"improve|{model}|{k}|{k - 1}")
            if c:
                out["H2"][f"{model}|rung{k}_vs_rung{k - 1}"] = {"verdict": verdict_improvement(c["lo"], c["hi"]), "improvement_total": c}
        m = vs(model, 5, "vs_model")
        if m is not None:
            out["H3"][model] = {"verdict": verdict_vs_model(m["lo"], m["hi"]), "vs_model_total": m, "note": "第 5 階對統計模型；登錄時就預期它多半靠照抄，不當成發現"}
        g5 = g_ci(model, 5)
        if g5 is not None:
            out["H3_original"][model] = {"verdict": verdict_threshold(g5["lo"], g5["hi"], 0.9, undef(g5)), "G": g5, "threshold": 0.9, "primary": False,
                                         "note": "原登錄" + (f"；G 的重抽有 {undef(g5)} 次沒有定義 → 無法判定" if undef(g5) else "")}
    for k in H4_RUNGS:
        c = comps.get(f"improve|sonnet_vs_haiku|{k}")
        if c:
            out["H4"][f"rung{k}"] = {"verdict": verdict_improvement(c["lo"], c["hi"]), "improvement_total": c}
    return out


# =============================================================================================
# 9. 載入與輸出路徑
# =============================================================================================


def wd_paths(workdir: Path, mock: bool) -> dict[str, Path]:
    sfx = "_mock" if mock else ""
    return {"sample": workdir / "sample.json", "export": workdir / "export.jsonl.gz", "cache": workdir / f"cache{sfx}.jsonl", "ledger": workdir / f"ledger{sfx}.jsonl",
            "runs": workdir / f"runs{sfx}", "cal": workdir / f"calibration_dev{sfx}.json", "noise": workdir / f"noise{sfx}", "samples": workdir / "prompt_samples",
            "score_dev": workdir / f"score_dev{sfx}.json", "score_exam": workdir / f"score_exam{sfx}.json", "verdicts": workdir / f"verdicts{sfx}.json",
            "report": workdir / (f"report{sfx}.json")}


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(fa.jf(obj), ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def load_points(workdir: Path) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """（sample, export 的標頭, 預測點的列）。檢查 sample 的雜湊、匯出檔記錄的 sample 雜湊、每一列和 sample 的對應；列依 id 排序，並掛上自己那一季的 meta。"""
    p = wd_paths(workdir, False)
    sample = json.loads(p["sample"].read_text(encoding="utf-8"))
    verify_sample(sample)
    rows: list[dict[str, Any]] = []
    with gzip.open(p["export"], "rt", encoding="utf-8") as f:
        head = json.loads(next(f))["meta"]
        for line in f:
            rows.append(json.loads(line))
    if head.get("sample_sha256") != sample["sha256"]:
        raise AssertionError("匯出檔是用另一份 sample.json 產生的（雜湊不符）")
    pts = {x["id"]: x for x in sample["points"]}
    rows.sort(key=lambda r: r["id"])
    if [r["id"] for r in rows] != sorted(pts):
        raise AssertionError("匯出檔的預測點和 sample.json 不一致")
    for r in rows:
        x = pts[r["id"]]
        for k in ("pid", "cid", "week", "quarter", "period", "year", "half", "trade", "weight", "pi"):
            r[k] = x[k]
        r["meta"] = {**head["quarters"][r["quarter"]], "asset_desc": head["asset_desc"]}
    return sample, head, rows


def select_stage(rows: list[dict[str, Any]], stage: str, limit: int | None = None) -> list[dict[str, Any]]:
    out = [r for r in rows if r["period"] == stage]
    if limit is not None:
        order = np.random.default_rng(SEED).permutation(len(out))[:limit]
        out = [out[i] for i in sorted(order)]
    return out


# =============================================================================================
# 10. 指令：run
# =============================================================================================


def prompt_stats(rows: list[dict[str, Any]], cfg: RungConfig) -> dict[str, Any]:
    lens = []
    for r in rows:
        p, _ = render_point(r, cfg)
        lens.append(len("".join(p.system)) + len(p.user))
    sys_chars = len("".join(render_point(rows[0], cfg)[0].system))
    return {"n": len(rows), "chars_mean": float(np.mean(lens)), "chars_min": int(min(lens)), "chars_max": int(max(lens)), "system_chars": sys_chars,
            "tokens_in_est": float(np.mean(lens)) / CHARS_PER_TOKEN}


def exam_guard(args: argparse.Namespace, cfg: RungConfig, paths: dict[str, Path]) -> str | None:
    """驗收期的保護。回傳拒絕的原因（None = 通過）。"""
    if not args.confirm_exam:
        return "--stage exam 需要 --confirm-exam"
    if args.limit is not None or getattr(args, "dry_run", False):
        return "--stage exam 必須整批跑（不能用 --limit，也不是 --dry-run）"
    if not cfg.final:
        return f"設定 {cfg.name} 還沒有定稿（configs/info_ladder.yaml 的 final: true）；定稿、寫進文件並 commit 之後才能跑驗收"
    cal = paths["cal"]
    if not cal.exists():
        return "找不到開發期的校準參數（score --period dev 會寫）；驗收期只讀存檔，不重新擬合"
    saved = json.loads(cal.read_text(encoding="utf-8"))
    need = f"{args.model}|{cfg.name}"
    alt = f"haiku|{cfg.name}"
    borrow = args.model == "sonnet" and getattr(args, "sonnet_cal", "own") == "haiku" and alt in saved.get("agents", {})
    if need not in saved.get("agents", {}) and not borrow:
        return f"開發期的校準參數裡沒有 {need}（要先在開發期跑過並 score --period dev；Sonnet 若要借用 Haiku 的參數，要用 --sonnet-cal haiku，而且需要登錄修訂）"
    d = paths["runs"] / "exam" / args.model / f"rung{cfg.rung}"
    if (d / "results.json").exists():
        return f"第 {cfg.rung} 階、{args.model} 已經有驗收結果（{d / 'results.json'}）；每一階、每個模型只考一次"
    lock = d / "lock.json"
    if lock.exists():
        old = json.loads(lock.read_text(encoding="utf-8"))
        if old["config"] != cfg.name or old["digest"] != cfg.digest():
            return f"驗收的鎖檔記錄的設定是 {old['config']}（內容雜湊不同或設定不同）；中斷後只能用同一個設定續跑"
    return None


def cache_only_call(prompt: Any, row: dict[str, Any], arm: str, attempt: int) -> dict[str, Any]:
    raise RuntimeError("快取沒有命中（--cache-only 不呼叫 API）")


def model_scope_guard(model: str, cfg: RungConfig, user_cap: float | None, stage: str) -> str | None:
    """13.3：Sonnet 只跑第 0、4、5 階，而且只跑定稿的設定（開發期與驗收期一樣；開發期那一次只用來擬合校準，不調提示）。--spend-cap 不能高過登錄的上限。"""
    if model == "sonnet":
        if cfg.rung not in SONNET_RUNGS:
            return f"Sonnet 只跑第 {'、'.join(map(str, SONNET_RUNGS))} 階（docs/info-ladder.md 13.3），不跑第 {cfg.rung} 階"
        if not cfg.final:
            return f"Sonnet 只能跑定稿的設定（final: true）；{cfg.name} 還沒有定稿。Sonnet 不用來推提示（13.3）"
    reg = REGISTERED_CAP.get((stage, model))
    if user_cap is not None and reg is not None and user_cap > reg:
        return f"--spend-cap {user_cap} 高過登錄的上限 {reg}（只能調低）"
    return None


def cmd_run(args: argparse.Namespace) -> int:
    workdir = Path(args.workdir)
    paths = wd_paths(workdir, args.mock)
    cfgs = load_configs(Path(args.config_file) if args.config_file else CONFIG_PATH)
    if args.config not in cfgs:
        print(f"拒絕：沒有這個設定 {args.config}（有：{', '.join(cfgs)}）")
        return 2
    cfg = cfgs[args.config]
    if cfg.rung != args.rung:
        print(f"拒絕：設定 {cfg.name} 是第 {cfg.rung} 階，不是第 {args.rung} 階")
        return 2
    why = model_scope_guard(args.model, cfg, args.spend_cap, args.stage)
    if why:
        print("拒絕：" + why)
        return 2
    if args.stage == "exam":
        why = exam_guard(args, cfg, paths)
        if why:
            print("拒絕：" + why)
            return 2
    _, head, rows_all = load_points(workdir)
    if args.stage == "exam" and args.mock and not head.get("synthetic"):
        print("拒絕：--stage exam --mock 不能讀真實的驗收期檔（之後 score 會印出 2021 年的參照分數）；流程演練請用合成資料（synthetic 指令）。")
        return 2
    rows = select_stage(rows_all, args.stage, args.limit)
    if args.dry_run:
        paths["samples"].mkdir(parents=True, exist_ok=True)
        pr, _ = render_point(rows[0], cfg)
        (paths["samples"] / f"{cfg.name}.txt").write_text("=== SYSTEM ===\n" + "\n\n".join(pr.system) + "\n\n=== USER ===\n" + pr.user + "\n", encoding="utf-8")
        st = prompt_stats(rows, cfg)
        print(json.dumps({"config": cfg.name, "rung": cfg.rung, **{k: round(v, 1) if isinstance(v, float) else v for k, v in st.items()}}, ensure_ascii=False))
        return 0
    cap = effective_cap(args.stage, args.model, args.spend_cap)
    os.environ["LLM_MAX_CONCURRENCY"] = str(args.workers)
    cache, ledger = fa.Cache(paths["cache"]), fa.Ledger(paths["ledger"])
    rep = 2 if getattr(args, "rep2", False) else 1
    if args.stage == "exam":
        d = paths["runs"] / "exam" / args.model / f"rung{cfg.rung}"
        d.mkdir(parents=True, exist_ok=True)
        lock = d / "lock.json"
        if not lock.exists():
            write_json(lock, {"config": cfg.name, "digest": cfg.digest(), "model": args.model, "rung": cfg.rung, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "n_points": len(rows)})
    log(f"{args.stage}｜第 {cfg.rung} 階｜{args.model}｜{cfg.name}｜{len(rows)} 個預測點｜上限 {cap if cap is not None else '無（mock）'}｜已花 {ledger.spent(f'{args.stage}|{args.model}'):.3f}")
    try:
        res = run_points(rows, cfg, args.model, stage=args.stage, mock=args.mock, workers=args.workers, cache=cache, ledger=ledger, cap=cap, rep=rep,
                         cap_steps_=cap_steps(args.stage, args.model), call_fn=cache_only_call if args.cache_only else None)
    except SpendCapReached as exc:
        print(f"花費上限：{exc}")
        return 3
    except fa.CallFailures as exc:
        print(f"呼叫失敗：{exc}")
        return 4
    out_dir = paths["runs"] / args.stage / args.model / (cfg.name if args.stage == "dev" else f"rung{cfg.rung}")
    meta = {"config": cfg.name, "digest": cfg.digest(), "model": args.model, "rung": cfg.rung, "stage": args.stage, "rep": rep, "n_points": len(rows), "limit": args.limit, "mock": bool(args.mock),
            "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    name = "results.json" if rep == 1 else f"results_rep{rep}.json"
    if args.limit is not None:
        name = f"results_limit{args.limit}.json"  # 小量試跑的結果不當作正式的開發期結果
    write_json(out_dir / name, {"meta": meta, "results": results_to_json(res)})
    step = f"{args.stage}|{args.model}"
    inv = [r["info"]["row_invalid"] for r in res.values()]
    log(f"完成：{out_dir / name}；無效 {sum(inv)}／{len(inv)}；p_trade 改用 L0 {sum(r['p_trade_fallback'] for r in res.values())} 個；累計花費 {sum(ledger.spent(x) for x in cap_steps(args.stage, args.model)):.3f} 美元")
    return 0


# =============================================================================================
# 11. 指令：score（開發期與驗收期分開；校準只在開發期擬合並存檔）
# =============================================================================================


def load_runs(paths: dict[str, Path], stage: str, rows: list[dict[str, Any]], model: str | None = None) -> dict[tuple[str, str], dict[str, Any]]:
    """{(模型, 設定名): {"meta", "results"（id → 結果）}}。開發期只讀正式的 results.json（不含 limit 試跑與 rep2）。驗收期讀 exam/<模型>/rung<r>/results.json。"""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    base = paths["runs"] / stage
    if not base.exists():
        return out
    ids = {r["id"] for r in rows}
    for mdir in sorted(base.iterdir()):
        if not mdir.is_dir() or (model and mdir.name != model):
            continue
        for cdir in sorted(mdir.iterdir()):
            f = cdir / "results.json"
            if not f.exists():
                continue
            d = json.loads(f.read_text(encoding="utf-8"))
            res = results_from_json(d["results"])
            if set(res) != ids:
                continue  # 沒跑完整批的不算
            out[(mdir.name, d["meta"]["config"])] = {"meta": d["meta"], "results": res}
    return out


def arm_inputs(rows: list[dict[str, Any]], run: dict[str, Any]) -> tuple[list[dict[str, Any]], list[float]]:
    return [run["results"][r["id"]]["forecast"] for r in rows], [run["results"][r["id"]]["p_trade"] for r in rows]


def ref_inputs(rows: list[dict[str, Any]], tier: str) -> tuple[list[dict[str, Any]], list[float]]:
    return [fa.truncate_tier(r, tier) for r in rows], [float(r["s1"][tier]) for r in rows]


def summarize_scores(stats: np.ndarray, idx: np.ndarray) -> dict[str, Any]:
    pt = pooled(stats)
    dr = boot_scores(stats, idx)
    return {n: interval(dr[:, k], pt[k]) for k, n in enumerate(SCORE_NAMES)}


def per_person_table(rows: list[dict[str, Any]], sc: dict[str, np.ndarray], sc_model: dict[str, np.ndarray], persons: list[dict[str, Any]]) -> dict[str, Any]:
    """逐人：何時動、動什麼、總分（各人自己的加權平均），以及「卡在哪一步」= 對統計模型的差距貢獻最大的步驟（S1 為全部預測點；S2 到 S6 乘上該步適用的權重占比）。"""
    w = np.array([r["weight"] for r in rows])
    pid = np.array([r["pid"] for r in rows])
    trade = np.array([r["trade"] for r in rows])
    out: dict[str, Any] = {}
    for p in persons:
        m = pid == p["pid"]
        if not m.any():
            continue
        W = w[m].sum()
        tm = m & (trade == 1)
        Wt = w[tm].sum()
        when = float((w[m] * sc["s1"][m]).sum() / W)
        what = float((w[tm] * sc["cond"][tm]).sum() / Wt) if Wt > 0 else None
        total = float((w[m] * (sc["s1"][m] + np.where(trade[m] == 1, sc["cond"][m], 0.0))).sum() / W)
        gap: dict[str, float] = {"S1": float((w[m] * (sc["s1"][m] - sc_model["s1"][m])).sum() / W)}
        for s in fa.STAGES5:
            ok = tm & np.isfinite(sc[s]) & np.isfinite(sc_model[s])
            gap[s] = float((w[ok] * (sc[s][ok] - sc_model[s][ok])).sum() / W) if ok.any() else 0.0
        out[p["pid"]] = {"group": GROUP_NAME[p["group"]], "when": when, "what": what, "total": total, "n_trade_points": int(tm.sum()), "gap_vs_model_by_step": gap, "worst_step": max(gap, key=gap.get)}
    return out


VARIANTS = ("raw", "cal", "cal_crossfit")  # 未校準、校準後（開發期樣本內擬合；驗收期只讀存檔）、原點週奇偶交叉擬合（只有開發期）
VARIANT_LABEL = {"raw": "未校準", "cal": "校準後", "cal_crossfit": "交叉擬合"}


def evaluate_period(period: str, rows: list[dict[str, Any]], persons: list[dict[str, Any]], arms_in: dict[str, dict[str, Any]], cal_of: Callable[[str, dict[str, Any]], Any],
                    reps: int = REPS, crossfit: bool = False) -> dict[str, Any]:
    """一個時段的全部分數。arms_in：{臂名: {"kind": "agent"|"ref", "fcs", "ps", "model", "config", "rung", "tier"}}；
    cal_of(臂名, 臂) → 校準參數（dict）。參照臂固定名稱：none（完全不知道這個人 = L0 層）、rule、model（截斷後再校準）、model_full（未截斷，不校準）。
    每個臂報告：何時動／動什麼／總分（未校準、校準後、交叉擬合）；G；P =（none − 這一臂）÷（none − model）；
    代理人臂另報 vs_rule = rule − 這一臂、vs_model = model − 這一臂（正值 = 這一臂比較好；配對重抽）。全部用合併分數算。"""
    pid_order = sorted({r["pid"] for r in rows})
    cust = np.array([pid_order.index(r["pid"]) for r in rows])
    n_cust = len(pid_order)
    weights = np.array([r["weight"] for r in rows])
    trade = np.array([r["trade"] for r in rows])
    idx = boot_indices(n_cust, reps)
    res: dict[str, Any] = {"period": period, "n_points": len(rows), "n_customers": n_cust, "reps": reps, "boot_seed": BOOT_SEED, "arms": {}}
    stats: dict[str, dict[str, np.ndarray]] = {}
    scs: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for name, a in arms_in.items():
        if a.get("full"):
            raw = score_arm(rows, [a["tier"]] * len(rows), a["ps"], None, full=True)
            cal_sc, cal = raw, None
            variants = {"raw": raw, "cal": cal_sc}
        else:
            raw = score_arm(rows, a["fcs"], a["ps"], None)
            cal = cal_of(name, a)
            variants = {"raw": raw, "cal": score_arm(rows, a["fcs"], a["ps"], cal)}
            if crossfit:
                variants["cal_crossfit"] = score_arm(rows, a["fcs"], a["ps"], crossfit_calibration_all(rows, a["fcs"], a["ps"]))
        scs[name] = variants
        stats[name] = {v: customer_stats(sc, weights, trade, cust, n_cust) for v, sc in variants.items()}
        entry: dict[str, Any] = {"kind": a.get("kind", "agent"), **{v: summarize_scores(st, idx) for v, st in stats[name].items()}, "calibration": {s: list(v) for s, v in (cal or {}).items()}}
        for k in ("model", "config", "rung"):
            if k in a:
                entry[k] = a[k]
        res["arms"][name] = entry
    dr = {n: {v: boot_scores(st, idx) for v, st in stats[n].items()} for n in stats}

    def diff(a_name: str, b_name: str, v: str, k: int) -> dict[str, Any]:
        """a − b（分數越低越好，所以 = b 比 a 好多少；正 = b 較好）。"""
        return interval(dr[a_name][v][:, k] - dr[b_name][v][:, k], pooled(stats[a_name][v])[k] - pooled(stats[b_name][v])[k])

    for name in stats:
        e = res["arms"][name]
        for v in stats[name]:
            if "none" in stats and "model" in stats:  # P：0 = 完全不知道這個人、1 = 統計模型；分母（none − model）≤ 0 的重抽沒有定義，記在 n_undefined
                e.setdefault("P", {})[v] = {}
                for k, sname in enumerate(SCORE_NAMES):
                    # 0 點（完全不知道這個人）一律用未校準的 none：校準會讓它學到這 25 位的平均交易率，就不是「不知道」了（登錄文件 13.6）
                    pn = pooled(stats["none"]["raw"])[k]
                    pm, px = (pooled(stats[x][v])[k] for x in ("model", name))
                    e["P"][v][sname] = interval(g_value(dr["none"]["raw"][:, k], dr[name][v][:, k], dr["model"][v][:, k]), (pn - px) / (pn - pm) if pn - pm > 0 else float("nan"))
        if e["kind"] != "agent":
            continue
        for tag, ref in (("vs_rule", "rule"), ("vs_model", "model")):
            e[tag] = {v: {sname: diff(ref, name, v, k) for k, sname in enumerate(SCORE_NAMES)} for v in stats[name]}
        for tag, key in (("G", "cal"), ("G_raw", "raw")):  # 原登錄的 G（0 = 簡單規則、1 = 統計模型）
            e[tag] = {}
            for k, sname in enumerate(SCORE_NAMES):
                ptr, ptm, ptx = (pooled(stats[x][key])[k] for x in ("rule", "model", name))
                e[tag][sname] = interval(g_value(dr["rule"][key][:, k], dr[name][key][:, k], dr["model"][key][:, k]), (ptr - ptx) / (ptr - ptm) if ptr - ptm > 0 else float("nan"))
        ps = np.array(arms_in[name]["ps"])  # 預測的交易機率對實際（加權）交易率
        e["when_calibration"] = {"mean_p_trade_weighted": float((weights * ps).sum() / weights.sum()), "actual_trade_rate_weighted": float((weights * trade).sum() / weights.sum())}
    res["_draws"] = dr  # 呼叫端用來算比較；寫檔前拿掉
    res["_scs"] = scs
    res["_stats"] = stats
    res["_idx"] = idx
    res["_rows_meta"] = {"cust": cust, "weights": weights, "trade": trade, "pid_order": pid_order}
    return res


def improvement(dr_a: np.ndarray, dr_b: np.ndarray, pt_a: float, pt_b: float) -> dict[str, Any]:
    """總分的改善 = a 的分數 − b 的分數（負對數似然越低越好，所以正 = b 比 a 好）。dr：(reps,) 每次重抽的總分。"""
    return interval(dr_a - dr_b, pt_a - pt_b)


def strip_private(res: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in res.items() if not k.startswith("_")}


def _iv_txt(iv: dict[str, Any] | None, digits: int = 3) -> str:
    if not iv or iv.get("point") is None:
        return ""
    if iv.get("lo") is None:
        return f"{iv['point']:+.{digits}f} [n/a]"
    return f"{iv['point']:+.{digits}f} [{iv['lo']:+.{digits}f}, {iv['hi']:+.{digits}f}]" + (f" ({iv['n_undefined']}次無定義)" if iv.get("n_undefined") else "")


def text_table(res: dict[str, Any], key: str = "cal") -> str:
    """一張文字表：每個臂的三個分數（key = raw、cal、cal_crossfit）、總分對簡單規則與對統計模型的配對差（正 = 比它好）、個人化程度 P（0 = 完全不知道、1 = 統計模型）。"""
    lines = [f"{res['period']}（{res['n_points']} 個預測點、{res['n_customers']} 位客戶、重抽 {res['reps']} 次；{VARIANT_LABEL[key]}；分數越低越好；vs_* 與 P 看總分）",
             f"{'臂':<22}{'何時動':>8}{'動什麼':>8}{'總分':>8}{'vs_rule [95%]':>26}{'vs_model [95%]':>26}{'P [95%]':>26}"]
    for name, a in res["arms"].items():
        if key not in a:
            continue
        sc = a[key]
        what = sc["what"]["point"] if sc["what"]["point"] is not None else float("nan")
        lines.append(f"{name:<22}{sc['when']['point']:>8.3f}{what:>8.3f}{sc['total']['point']:>8.3f}{_iv_txt(a.get('vs_rule', {}).get(key, {}).get('total')):>26}"
                     f"{_iv_txt(a.get('vs_model', {}).get(key, {}).get('total')):>26}{_iv_txt(a.get('P', {}).get(key, {}).get('total'), 2):>26}")
    return "\n".join(lines)


def cmd_score(args: argparse.Namespace) -> int:
    workdir = Path(args.workdir)
    paths = wd_paths(workdir, args.mock)
    sample, head, rows_all = load_points(workdir)
    persons = sample["persons"]
    out_paths = []
    for period in ("dev", "exam"):
        if args.period not in (period, "both"):
            continue
        if period == "exam" and args.mock and not head.get("synthetic"):
            print("拒絕：--mock 的驗收期計分不能讀真實的驗收期檔（會印出 2021 年的參照分數）。")
            return 2
        rows = select_stage(rows_all, period)
        runs = load_runs(paths, period, rows)
        if period == "exam" and not runs:
            print("驗收期：沒有任何驗收的呼叫結果，不計分（驗收期的參照分數也不算）。")
            continue
        arms_in: dict[str, dict[str, Any]] = {}
        fcs, ps = ref_inputs(rows, "L0")
        arms_in["none"] = {"kind": "ref", "fcs": fcs, "ps": ps, "tier": "L0"}
        fcs, ps = ref_inputs(rows, "R")
        arms_in["rule"] = {"kind": "ref", "fcs": fcs, "ps": ps, "tier": "R"}
        fcs, ps = ref_inputs(rows, "M")
        arms_in["model"] = {"kind": "ref", "fcs": fcs, "ps": ps, "tier": "M"}
        arms_in["model_full"] = {"kind": "ref", "full": True, "tier": "M", "ps": ps}
        saved: dict[str, Any] = json.loads(paths["cal"].read_text(encoding="utf-8")) if paths["cal"].exists() else {"ref": {}, "agents": {}}
        if period == "dev":
            for (model, config), run in runs.items():
                fcs, ps = arm_inputs(rows, run)
                arms_in[f"{model}:{config}"] = {"kind": "agent", "fcs": fcs, "ps": ps, "model": model, "config": config, "rung": run["meta"]["rung"]}
            fitted: dict[str, Any] = {"ref": {}, "agents": {}}

            def cal_of(name: str, a: dict[str, Any]) -> dict[str, tuple[float, float]]:
                cal = fit_calibration_all(rows, a["fcs"], a["ps"])
                (fitted["ref"] if a["kind"] == "ref" else fitted["agents"])[name if a["kind"] == "ref" else f"{a['model']}|{a['config']}"] = {s: list(v) for s, v in cal.items()}
                return cal
        else:
            for (model, config), run in runs.items():
                fcs, ps = arm_inputs(rows, run)
                arms_in[f"{model}:rung{run['meta']['rung']}"] = {"kind": "agent", "fcs": fcs, "ps": ps, "model": model, "config": config, "rung": run["meta"]["rung"]}

            def cal_of(name: str, a: dict[str, Any]) -> dict[str, tuple[float, float]]:
                if a["kind"] == "ref":
                    d = saved["ref"][name]
                else:
                    key = f"{a['model']}|{a['config']}"
                    if key not in saved["agents"] and a["model"] == "sonnet" and args.sonnet_cal == "haiku":
                        key = f"haiku|{a['config']}"
                    if key not in saved["agents"]:
                        raise KeyError(f"開發期沒有 {key} 的校準參數；驗收期只讀存檔，不重新擬合")
                    d = saved["agents"][key]
                return {s: (float(v[0]), float(v[1])) for s, v in d.items()}
        res = evaluate_period(period, rows, persons, arms_in, cal_of, reps=args.reps, crossfit=(period == "dev"))
        # 比較與逐人
        sc_model = res["_scs"]["model"]["cal"]
        pp: dict[str, Any] = {}
        for name in arms_in:
            if arms_in[name].get("kind") == "agent":
                pp[name] = per_person_table(rows, res["_scs"][name]["cal"], sc_model, persons)
        res["per_person"] = pp
        if period == "exam":
            dr, st = res["_draws"], res["_stats"]
            comps: dict[str, Any] = {}
            for model in ("haiku", "sonnet"):
                for k in range(1, 5):
                    a, b = f"{model}:rung{k - 1}", f"{model}:rung{k}"
                    if a in dr and b in dr:
                        comps[f"improve|{model}|{k}|{k - 1}"] = improvement(dr[a]["cal"][:, 2], dr[b]["cal"][:, 2], pooled(st[a]["cal"])[2], pooled(st[b]["cal"])[2])
            for k in range(6):
                a, b = f"haiku:rung{k}", f"sonnet:rung{k}"
                if a in dr and b in dr:
                    comps[f"improve|sonnet_vs_haiku|{k}"] = improvement(dr[a]["cal"][:, 2], dr[b]["cal"][:, 2], pooled(st[a]["cal"])[2], pooled(st[b]["cal"])[2])
            res["comparisons"] = comps
            # 2021 年上、下半年分開報（校準後；總分）
            halves: dict[str, Any] = {}
            half = np.array([r["half"] for r in rows])
            cm = res["_rows_meta"]
            for h in (1, 2):
                mk = half == h
                halves[f"H{h}"] = {}
                for name in res["arms"]:
                    stt = customer_stats(res["_scs"][name]["cal"], cm["weights"], cm["trade"], cm["cust"], res["n_customers"], mk)
                    halves[f"H{h}"][name] = summarize_scores(stt, res["_idx"])["total"]
            res["by_half"] = halves
        else:
            comps = {}
            res["comparisons"] = comps
            old = json.loads(paths["cal"].read_text(encoding="utf-8")) if paths["cal"].exists() else {"ref": {}, "agents": {}}
            if any((paths["runs"] / "exam").glob("*/*/lock.json")):  # 驗收期已經開始：已存檔的校準參數不得改變
                for grp in ("ref", "agents"):
                    for k, v in fitted[grp].items():
                        if k in old.get(grp, {}) and old[grp][k] != v:
                            raise RuntimeError(f"驗收期已經開始，{grp}/{k} 的校準參數不得改變（重擬合的結果和存檔不同）")
            merged = {"ref": {**old.get("ref", {}), **fitted["ref"]}, "agents": {**old.get("agents", {}), **fitted["agents"]}}
            write_json(paths["cal"], {**merged, "n_points": len(rows), "seed": sample["seed"], "sample_sha256": sample["sha256"], "note": "只用開發期（2020 年）的預測點擬合；驗收期只讀這個檔"})
            best: dict[str, Any] = {}
            for name, a in res["arms"].items():
                if a["kind"] == "agent":
                    k = f"{a['model']}|rung{a['rung']}"
                    if k not in best or a["cal"]["total"]["point"] < best[k]["total"]:
                        best[k] = {"config": a["config"], "total": a["cal"]["total"]["point"]}
            res["best_config_by_rung_model"] = best
        out = strip_private(res)
        write_json(paths[f"score_{period}"], out)
        out_paths.append(paths[f"score_{period}"])
        for key in ("cal", "cal_crossfit", "raw"):
            if any(key in a for a in out["arms"].values()):
                print(text_table(out, key))
                print()
        print(f"→ {paths[f'score_{period}']}")
    return 0


# =============================================================================================
# 12. 指令：noise、verdicts、report
# =============================================================================================


def cmd_noise(args: argparse.Namespace) -> int:
    """同一個設定在開發期跑兩次（第二次不讀第一次的快取），報告兩次總分的差。"""
    workdir = Path(args.workdir)
    paths = wd_paths(workdir, args.mock)
    cfgs = load_configs(Path(args.config_file) if args.config_file else CONFIG_PATH)
    cfg = cfgs[args.config]
    why = model_scope_guard(args.model, cfg, args.spend_cap, "dev")
    if why:
        print("拒絕：" + why)
        return 2
    _, _, rows_all = load_points(workdir)
    rows = select_stage(rows_all, "dev")
    cap = effective_cap("dev", args.model, args.spend_cap)
    os.environ["LLM_MAX_CONCURRENCY"] = str(args.workers)
    cache, ledger = fa.Cache(paths["cache"]), fa.Ledger(paths["ledger"])
    runs = []
    for rep in (1, 2):
        try:
            runs.append(run_points(rows, cfg, args.model, stage="dev", mock=args.mock, workers=args.workers, cache=cache, ledger=ledger, cap=cap, rep=rep, cap_steps_=cap_steps("dev", args.model)))
        except SpendCapReached as exc:
            print(f"花費上限：{exc}")
            return 3
        except fa.CallFailures as exc:
            print(f"呼叫失敗：{exc}")
            return 4
    weights = np.array([r["weight"] for r in rows])
    trade = np.array([r["trade"] for r in rows])
    pid_order = sorted({r["pid"] for r in rows})
    cust = np.array([pid_order.index(r["pid"]) for r in rows])
    out: dict[str, Any] = {"config": cfg.name, "model": args.model, "n_points": len(rows), "runs": {}}
    totals = {}
    for i, res in enumerate(runs, 1):
        fcs = [res[r["id"]]["forecast"] for r in rows]
        ps = [res[r["id"]]["p_trade"] for r in rows]
        raw = score_arm(rows, fcs, ps, None)
        cal = score_arm(rows, fcs, ps, fit_calibration_all(rows, fcs, ps))
        pr, pc = pooled(customer_stats(raw, weights, trade, cust, len(pid_order))), pooled(customer_stats(cal, weights, trade, cust, len(pid_order)))
        out["runs"][f"rep{i}"] = {"raw": dict(zip(SCORE_NAMES, map(float, pr))), "cal": dict(zip(SCORE_NAMES, map(float, pc)))}
        totals[i] = (pr, pc)
    out["diff_total_raw"] = float(totals[1][0][2] - totals[2][0][2])
    out["diff_total_cal"] = float(totals[1][1][2] - totals[2][1][2])
    out["noise_floor_total_cal"] = abs(out["diff_total_cal"])
    write_json(paths["noise"] / f"{args.model}__{cfg.name}.json", out)
    print(json.dumps(fa.jf(out), ensure_ascii=False, indent=1))
    return 0


def cmd_verdicts(args: argparse.Namespace) -> int:
    paths = wd_paths(Path(args.workdir), args.mock)
    if not paths["score_exam"].exists():
        print("拒絕：還沒有驗收期的分數（score --period exam）；判定只看驗收期。")
        return 2
    exam = json.loads(paths["score_exam"].read_text(encoding="utf-8"))
    v = compute_verdicts(exam)
    write_json(paths["verdicts"], v)
    fmt = lambda c: f"{c['point']:+.3f} [{'n/a' if c['lo'] is None else format(c['lo'], '+.3f')}, {'n/a' if c['hi'] is None else format(c['hi'], '+.3f')}]"  # noqa: E731
    if v["H1"]:
        print(f"H1（主要：第 4 階、Sonnet 對簡單規則的配對差）：{v['H1']['verdict']}；{fmt(v['H1']['vs_rule_total'])}")
    if v["H1_original"]:
        print(f"H1_original（G 的下界 ≥ 0.5）：{v['H1_original']['verdict']}；G = {fmt(v['H1_original']['G'])} {v['H1_original']['note']}")
    for h, key in (("H2", "improvement_total"), ("H3", "vs_model_total"), ("H3_original", "G"), ("H4", "improvement_total")):
        for k, x in v[h].items():
            print(f"{h} {k}：{x['verdict']}（{fmt(x[key])}）")
    return 0


def anonymise(persons: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"pid": p["pid"], "group": p["group"], "group_name": GROUP_NAME[p["group"]]} for p in persons]


def cmd_report(args: argparse.Namespace) -> int:
    """把抽樣彙總、開發期分數、雜訊底線、花費、驗收期分數與判定彙整成一個 JSON（只有彙總與匿名代號）。--mock：寫到 outputs，不寫進 docs。"""
    workdir = Path(args.workdir)
    paths = wd_paths(workdir, args.mock)
    sample = json.loads(wd_paths(workdir, False)["sample"].read_text(encoding="utf-8"))
    rep: dict[str, Any] = {"mock": bool(args.mock), "registered": "docs/info-ladder.md", "sample": sample_summary(sample), "persons": anonymise(sample["persons"]),
                           "generated": time.strftime("%Y-%m-%d %H:%M:%S")}
    for k in ("score_dev", "score_exam", "verdicts"):
        if paths[k].exists():
            rep[k] = json.loads(paths[k].read_text(encoding="utf-8"))
    nd = paths["noise"]
    if nd.exists():
        rep["noise"] = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(nd.glob("*.json"))}
    led = fa.Ledger(paths["ledger"])
    steps = sorted({r["step"] for r in led.rows})
    rep["spend_usd"] = {s: round(led.spent(s), 4) for s in steps}
    rep["rounds"] = [{"config": k, "rung": c.rung, "final": c.final, "note": c.note} for k, c in load_configs(Path(args.config_file) if args.config_file else CONFIG_PATH).items()]
    out = paths["report"] if args.mock else OUT_JSON
    write_json(out, rep)
    print(f"→ {out}")
    return 0


# =============================================================================================
# 13. 合成資料（測試與流程演練用：不碰真實資料）
# =============================================================================================

SYN_CANDS = [f"{'SFB'[i % 3]}{i:03d}" for i in range(40)]


def synthetic_row(rng: np.random.Generator, point: dict[str, Any], hold_n: int) -> dict[str, Any]:
    nc = 30
    cands = SYN_CANDS[:nc]
    hold = sorted(rng.choice(cands, size=hold_n, replace=False).tolist()) if hold_n else []
    nh = len(hold)
    dir_ = lambda n: rng.dirichlet(np.ones(n)).tolist()  # noqa: E731

    def tier():
        return {"S2": dir_(3), "S3": dir_(nc + 3), "S4": dir_(5), "S5": dir_(nh + 1) if nh else [1.0], "S6": [dir_(3) for _ in range(nh)]}

    tiers = {"R": tier(), "M": tier(), "L0": tier()}
    tr = point["trade"] == 1
    truth: dict[str, Any] = {"S2": None, "S3": None, "S4": None, "S5": None, "S6": None}
    if tr:
        mt = tiers["M"]
        truth["S2"] = fa.S2_NAMES[int(rng.choice(3, p=mt["S2"]))]
        if truth["S2"] != "sell_only":
            truth["S3"] = cands[int(rng.choice(nc, p=np.array(mt["S3"][:nc]) / sum(mt["S3"][:nc])))]
            truth["S4"] = int(rng.choice(5, p=mt["S4"]))
        if truth["S2"] != "buy_only":
            truth["S5"] = hold[int(rng.choice(nh, p=np.array(mt["S5"][:nh]) / sum(mt["S5"][:nh])))] if nh else "OTHER_SELL"
            truth["S6"] = int(rng.choice(3, p=mt["S6"][hold.index(truth["S5"])])) if nh else None
    base = 0.2 if point["pid"][0] != "E" else 0.05
    pm = float(np.clip(base * np.exp(rng.normal(0, 0.3)), 0.01, 0.9))
    s1 = {"R": float(np.clip(0.5 * pm + 0.5 * base, 0.01, 0.9)), "M": pm, "L0": base}
    ctx = {"tenure_wk": 100, "weeks_since_last": 2.0, "act_13w": 4, "act_52w": 10, "n_hold": nh,
           "orders": [{"w": -2, "side": "BUY", "code": cands[0], "desc": "stock, Technology", "eur": 2023.0}], "older": None,
           "holdings": [{"code": c, "desc": "stock, Utilities", "eur": 5000.0 - 100 * i, "share": 1.0 / max(nh, 1), "ret": 0.05, "age_wk": 10.0} for i, c in enumerate(hold)],
           "own_class": [3, 2, 1], "own_amount": [1, 2, 3, 0, 0], "own_frac": [1, 1, 0],
           "market": {"weekly": [0.01] * 13, "ret_4w": 0.04, "ret_13w": 0.13},
           "cands": [{"code": c, "desc": "stock, Energy", "pop4": 30 - i, "pop_rank": i < 20, "ret4": 0.01 * i, "ret13": -0.01 * i, "own": ({"nbuy": 2, "nsell": 1, "last_w": -3, "held": True} if i in (3, 25) else None)} for i, c in enumerate(cands)],
           "n_cand": nc, "own_last": {"buy": 3, "sell": 7}, "pos_hist": {h: {"buy_weeks": 4, "sell_weeks": 1, "last_buy": 2, "last_sell": None} for h in hold}, "tags": {"type": "Premium", "risk": "Balanced", "risk_pred": False, "cap": "30,000 to 80,000 EUR", "cap_pred": False},
           "habits": {"act_4w": 1, "act_13w": 3, "act_52w": 9, "weeks_since_last": 2, "n_lines": 12, "n_buy_lines": 8, "buy_share": 8 / 12, "mix": {"stock": 0.5, "fund": 0.25, "bond": 0.25}, "median_eur": 1500.0, "repeat_buy_share": 0.25}}
    return {"id": point["id"], "truth": truth, "cands": cands, "hold": hold, "tiers": tiers, "s1": s1, "ctx": ctx, "quarter": point["quarter"]}


def synthetic_workdir(workdir: Path, n_per_group: int = 2, seed: int = 7) -> None:
    """合成的 sample.json 與 export.jsonl.gz（和真實檔同一個格式）：用來演練整條流程與測試。"""
    rng = np.random.default_rng(seed)
    persons = []
    for g in GROUPS:
        for i in range(n_per_group):
            persons.append({"pid": f"{GROUP_LETTER[g]}{i + 1:02d}", "cid": 1000 * g + i, "cluster": 1000 * g + i, "group": g})
    flags = {}
    for p in persons:
        rate = 0.05 if p["group"] == 5 else 0.3
        flags[p["cid"]] = {w: int(rng.random() < rate) for y in (2020, 2021) for w in eligible_origin_weeks(y)}
    doc = make_sample(persons, flags)
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "sample.json").write_text(json.dumps(doc), encoding="utf-8")
    quarters = {q: {"bins_eur": [598, 1403, 2972, 7300], "L0": {"S1": 0.05, "S2": [0.45, 0.4, 0.15], "S3": {"q": 0.1, "shares": [0.5, 0.1, 0.4]}, "S4": [0.2] * 5, "S5": {"q": 0.02}, "S6": [0.3, 0.1, 0.6]}} for q in FOLDS}
    head = {"sample_sha256": doc["sha256"], "quarters": quarters, "asset_desc": {c: "stock, Energy" for c in SYN_CANDS}, "synthetic": True}
    with gzip.open(workdir / "export.jsonl.gz", "wt", encoding="utf-8") as f:
        f.write(json.dumps({"meta": head}) + "\n")
        for p in doc["points"]:
            f.write(json.dumps(synthetic_row(rng, p, int(rng.integers(0, 6)))) + "\n")


# =============================================================================================
# 14. 命令列
# =============================================================================================


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="資訊梯子（docs/info-ladder.md）")
    ap.add_argument("--workdir", default=str(WORKDIR))
    ap.add_argument("--config-file", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select", help="抽 25 位客戶與每人每年 20 個預測點 → sample.json（需要面板）")
    s.add_argument("--force", action="store_true", help="覆寫已存在的 sample.json（釘死之後不該用）")
    s.add_argument("--kyc-rule", choices=("clean", "no_fallback"), default="clean", help="「真實填答」的定義（見 summarise_customers）；現行 sample.json 用 clean")
    e = sub.add_parser("export", help="八個滾動季：匯出預測點的參照與提示脈絡 → export.jsonl.gz（需要面板與原始資料；只用 CPU）")
    e.add_argument("--quarters", default=None, help="逗號分隔，預設全部八季（除錯用）")
    e.add_argument("--force", action="store_true")
    sub.add_parser("export-extra", help="在既有的 export.jsonl.gz 的每個預測點的 ctx 加上 own_last（距上次買、上次賣幾週；第二輪的 own_stats 要用）；不重新擬合任何模型")
    r = sub.add_parser("run", help="產生提示、呼叫（或假資料）、剖析、存快取、記花費")
    r.add_argument("--stage", choices=("dev", "exam"), required=True)
    r.add_argument("--rung", type=int, choices=range(6), required=True)
    r.add_argument("--model", choices=tuple(MODELS), required=True)
    r.add_argument("--config", required=True)
    r.add_argument("--mock", action="store_true")
    r.add_argument("--limit", type=int, default=None)
    r.add_argument("--spend-cap", type=float, default=None)
    r.add_argument("--workers", type=int, default=16)
    r.add_argument("--cache-only", action="store_true", help="只讀快取：有任何沒命中的提示就以代碼 4 結束，絕不呼叫 API（確認舊設定的提示雜湊沒變）")
    r.add_argument("--dry-run", action="store_true", help="不呼叫：寫一份完整提示到 prompt_samples/，印每階提示的長度")
    r.add_argument("--confirm-exam", action="store_true")
    r.add_argument("--sonnet-cal", choices=("own", "haiku"), default="own", help="只影響驗收的保護：Sonnet 的校準參數有沒有自己的開發期存檔（own）或借用 Haiku 的（haiku；要先有登錄修訂）")
    sc = sub.add_parser("score", help="計分（開發期與驗收期分開）")
    sc.add_argument("--period", choices=("dev", "exam", "both"), default="dev")
    sc.add_argument("--mock", action="store_true")
    sc.add_argument("--reps", type=int, default=REPS)
    sc.add_argument("--sonnet-cal", choices=("own", "haiku"), default="own", help="Sonnet 的校準參數：own = 用 Sonnet 自己的開發期呼叫擬合（登錄的字面）；haiku = 借用同一設定 Haiku 的參數（需要登錄修訂）")
    n = sub.add_parser("noise", help="同一設定在開發期跑兩次，報告總分的差")
    n.add_argument("--config", required=True)
    n.add_argument("--model", choices=tuple(MODELS), default="haiku")
    n.add_argument("--mock", action="store_true")
    n.add_argument("--spend-cap", type=float, default=None)
    n.add_argument("--workers", type=int, default=16)
    v = sub.add_parser("verdicts", help="H1 到 H4 的判定（只看驗收期）")
    v.add_argument("--mock", action="store_true")
    rp = sub.add_parser("report", help="彙整成 docs/experiments/info_ladder.json（--mock 寫到 outputs）")
    rp.add_argument("--mock", action="store_true")
    sy = sub.add_parser("synthetic", help="在 --workdir 寫合成的 sample.json 與 export.jsonl.gz（流程演練）")
    sy.add_argument("--n-per-group", type=int, default=2)
    return ap


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    if args.cmd == "select":
        import info_ladder_data as ild

        return ild.cmd_select(args)
    if args.cmd == "export":
        import info_ladder_data as ild

        return ild.cmd_export(args)
    if args.cmd == "export-extra":
        import info_ladder_data as ild

        return ild.cmd_export_extra(args)
    if args.cmd == "synthetic":
        synthetic_workdir(Path(args.workdir), args.n_per_group)
        print(f"合成資料 → {args.workdir}")
        return 0
    return {"run": cmd_run, "score": cmd_score, "noise": cmd_noise, "verdicts": cmd_verdicts, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())

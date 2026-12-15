"""偏差交易者角色對真實客戶：群體統計像不像（事先登錄：docs/persona-bias-real.md）。

    uv run python scripts/experiments/persona_bias_real.py --quick     # 小樣本冒煙測試，結果放 outputs/persona_bias_real/quick.json
    uv run python scripts/experiments/persona_bias_real.py             # 完整版 → docs/experiments/persona_bias_real.json

做法（規格以登錄文件為準，這裡只寫實作對應）：
1. 重現原型：用原型的設定重跑「對照」原型組，trade_share 要等於 docs/experiments/persona_bias.json（完整版不符就停）。
2. 四個模擬組（各 n_init 位，一位角色對一位來源客戶，共用亂數鍵，開環）：對照、群體抽樣、台灣原始、台灣置中。
3. 真實這一邊：起始庫每位客戶 155 週的實際交易，用 real_side_counts() 整理成和 pb.trader_table 相同的每人計數表。
   這個函式吃「通用交易事件表」，模擬紀錄也能轉成同一格式（已知答案檢查：對照組兩邊的每人計數要一致）。
4. 指標、配對重抽（來源客戶為單位）、雜訊底線、判定詞（只對群體抽樣）。

不呼叫 LLM、不碰 2022 年資料（沿用 persona_bias.load_data 的界線與 DH 排除）；基底模型只讀不訓練。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import persona_bias as pb  # noqa: E402

fm = pb.fm
ROOT = pb.ROOT
OUT_JSON = ROOT / "docs" / "experiments" / "persona_bias_real.json"
OUT_DIR = ROOT / "outputs" / "persona_bias_real"
QUICK_JSON = OUT_DIR / "quick.json"
SEED = pb.SEED
MIN_EVENTS = 200  # 可讀門檻：分母事件數
BOOT_REPS = 2000
NOISE_SPLITS = 200
Y2021 = (pd.Timestamp("2021-01-01"), pb.END)  # 2021 年單獨一年：週一落在這段的週
KNOWN_TOL = 1e-9  # 已知答案檢查：浮點欄（buys_r4_sum）的容許誤差；其餘計數欄要完全相等
GROUPS = ["control", "population", "taiwan_raw", "taiwan_centered"]
GROUP_LABEL = {"control": "對照（不加偏差）", "population": "群體抽樣", "taiwan_raw": "台灣原始", "taiwan_centered": "台灣置中"}

# 每人計數欄：和 pb.trader_table 同名（不含 final_ret、buys_amount_rel、buys_top5_used）
COUNT_COLS = ["weeks", "trade_weeks", "n_buys", "n_sells", "RG", "RL", "PG", "PL", "crash_weeks", "base_weeks", "crash_trades", "base_trades",
              "crash_sells", "crash_buys", "sum_nhold", "buys_r4_sum", "buys_r4_n", "buys_losing", "buys_held", "buys_famil", "buys_top5_real", "sells_near"]
FLOAT_COLS = {"buys_r4_sum"}  # 浮點加總順序可能不同；其餘欄都是整數或半整數計數，要完全相等
EVENT_COLS = ["src", "week", "asset", "side", "amount", "price", "units", "frac"]


# ---------------------------------------------------------------------------------------------
# 真實這一邊的整理：通用交易事件表 → 每人計數
# ---------------------------------------------------------------------------------------------


@dataclass
class RealSide:
    tab: pd.DataFrame  # 每人計數（欄位同 COUNT_COLS，加上 windows 的 weeks_<名>、trade_weeks_<名>）
    traded: np.ndarray  # (n, J) bool
    bought: np.ndarray
    sold: np.ndarray
    diag: dict[str, int] = field(default_factory=dict)


def empty_events() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype=float) for c in EVENT_COLS}).astype({"src": np.int64, "week": np.int64, "asset": np.int64, "side": np.int64})


def window_columns(traded: np.ndarray, windows: dict[str, np.ndarray] | None) -> dict[str, np.ndarray]:
    """每個視窗（J 長度的 bool 遮罩）一組欄：weeks_<名>（視窗週數）、trade_weeks_<名>（視窗內的交易週數）。"""
    out: dict[str, np.ndarray] = {}
    for name, mask in (windows or {}).items():
        out[f"weeks_{name}"] = np.full(len(traded), int(mask.sum()))
        out[f"trade_weeks_{name}"] = traded[:, mask].sum(axis=1)
    return out


def top5_real_mask(world: pb.World, w: int) -> np.ndarray:
    """第 w 週的「前 5 熱門」：第 w−1 週的真實近 4 週買家數最多、且第 w 週有價格的 5 檔。寫法和 simulate() 逐字相同。"""
    t = w - 1
    priced_w = np.isfinite(world.price[:, w])
    real_order = np.argsort(-np.where(priced_w, world.pop4[:, t], -np.inf), kind="stable")[:5]
    out = np.zeros(world.A, dtype=bool)
    out[real_order] = True
    return out


def real_side_counts(events: pd.DataFrame, init: pd.DataFrame, n: int, world: pb.World, w_first: int, w_last: int,
                     windows: dict[str, np.ndarray] | None = None) -> RealSide:
    """通用交易事件表 → 每人計數表（和 pb.trader_table 相同的欄位定義）。

    events：每列一筆「(來源 src、週 week、資產 asset) 的買或賣」，同一 (src, week, asset, side) 只能一列。欄位：
        side   1 = 買、0 = 賣
        amount 買進金額；price 買進成交價（單位數 = amount ÷ price，真實資料用 價值 ÷ 單位數）
        units  賣出單位數；frac 賣出比例（二選一，有 frac 就用 frac；frac ≥ 1 視為全賣）
    init：起始持股（src、asset、units）；成本一律重設成第 w_first−1 週的價格（pxf），之後平均成本法（和模擬器的帳本同一份程式）。
    定義逐條對照 simulate()（行號僅供對照）：
      * 同週同一檔有買也有賣（模擬器不會發生）：週初持有單位數 ≥ 賣出單位數（容許 1e-9）→ 先賣後買（同上）；不夠（含週初沒持有）→ 先買後賣：
        買進特徵仍用賣出之前的狀態（週初），賣出照一般賣出處理，賺賠與 sells_near 用買進後的平均成本。計數在 diag["same_week_buy_then_sell"]。
      * 一週內：先賣、再買。買進用的特徵（持有、同類別、虧損）取賣完之後、買進之前的狀態（simulate 第 572 行 held = units[B] > 0 在賣出之後）。
      * Odean（第 541–545 行）：只有賣出週；週初持有且當週有價格的部位；賺賠用「當週收盤價」對週初成本（±1e-9）；
        被賣的算實現（RG／RL），其餘算帳面（PG／PL）。一週賣多檔時每檔都算實現。
      * sells_near（第 546 行）：賣出前一週收盤價對成本的報酬 |ret| ≤ 2%（沒有價格算 False）。一週賣多檔時每檔權重 1 ÷ 賣出檔數。
      * 買進特徵：r4 = world.r4[資產, t]（有價格才算進分母）；losing = 已持有且 Pt/成本 − 1 < 0（價格缺值算否）；held；
        famil = held 或同類別持有（類別 −1 不配對）；top5_real = 該資產在當週前 5 熱門裡。一週買多檔時每檔權重 1 ÷ 買進檔數。
      * 持股檔數 sum_nhold：每週末 units > 0 的檔數，不論有沒有價格。
    """
    A, J, w_init = world.A, w_last - w_first + 1, w_first - 1
    if w_first < 5 or w_last > pb.LAST_WEEK:
        raise ValueError("週範圍不合法：w_first 太小或超過資料界線")
    ev = events.reset_index(drop=True)
    if len(ev):
        if ev["week"].min() < w_first or ev["week"].max() > w_last:
            raise ValueError("事件週超出模擬期間")
        if ev.duplicated(["src", "week", "asset", "side"]).any():
            raise ValueError("同一 (src, week, asset, side) 出現多列；請先彙總")
        ev = ev.sort_values(["week", "side", "src", "asset"], kind="stable").reset_index(drop=True)
    wk = ev["week"].to_numpy(np.int64)
    bounds = np.searchsorted(wk, np.arange(w_first, w_last + 2))
    e_src, e_asset, e_side = ev["src"].to_numpy(np.int64), ev["asset"].to_numpy(np.int64), ev["side"].to_numpy(np.int64)
    e_amount, e_price = ev["amount"].to_numpy(float), ev["price"].to_numpy(float)
    e_units, e_frac = ev["units"].to_numpy(float), ev["frac"].to_numpy(float)

    units, cost = np.zeros((n, A)), np.zeros((n, A))
    opw = np.zeros((n, A), dtype=np.int32)
    cash = np.full(n, np.inf)  # 現金不設限：事件是已經發生的交易
    if len(init):
        if init.duplicated(["src", "asset"]).any():
            raise ValueError("起始持股同一 (src, asset) 出現多列")
        i_src, i_asset = init["src"].to_numpy(np.int64), init["asset"].to_numpy(np.int64)
        units[i_src, i_asset] = init["units"].to_numpy(float)
        cost[i_src, i_asset] = world.pxf[i_asset, w_init]
    nh = (units > 0).sum(axis=1)

    acc = {k: np.zeros(n) for k in ("RG", "RL", "PG", "PL", "buys_r4_sum", "buys_r4_n", "buys_losing", "buys_held", "buys_famil", "buys_top5_real", "sells_near")}
    traded, bought, sold = (np.zeros((n, J), dtype=bool) for _ in range(3))
    sum_nhold = np.zeros(n)
    diag = {"sell_events": 0, "sell_untracked": 0, "sell_untracked_same_week_buy": 0, "sell_exceeds_held": 0, "sell_exceeds_held_same_week_buy": 0, "same_week_buy_then_sell": 0, "same_week_buy_then_sell_start_zero": 0, "same_week_buy_then_sell_within_1e-6": 0, "sell_unpriced_week": 0, "buy_events": 0, "buy_unpriced_week": 0,
            "init_positions": int(len(init))}
    zero_price = np.zeros(1)

    def settle_sells(sr, sa, sunits, sfrac, k_s, same_wk_buy, Pw, Pt) -> None:
        """一批賣出（目前帳本狀態）：sells_near、算賣出比例、診斷計數、更新帳本。k_s = 該客戶這週賣出的總檔數（權重 1 ÷ k_s）。"""
        if len(sr) == 0:
            return
        old = units[sr, sa]
        held_s = old > 0
        ps = Pt[sa]
        okp = held_s & np.isfinite(ps)
        with np.errstate(invalid="ignore", divide="ignore"):
            ret = np.where(okp, ps / np.where(cost[sr, sa] > 0, cost[sr, sa], np.nan) - 1.0, np.nan)
        near = np.abs(np.nan_to_num(ret, nan=9.0)) <= 0.02
        acc["sells_near"] += np.bincount(sr, weights=near.astype(float) / k_s, minlength=n)
        with np.errstate(invalid="ignore", divide="ignore"):
            frac = np.where(np.isfinite(sfrac), sfrac, np.where(old > 0, np.minimum(sunits / np.where(old > 0, old, 1.0), 1.0), 0.0))
        if np.isnan(frac).any():
            raise ValueError("賣出事件沒有 frac 也沒有 units")
        over = held_s & np.isfinite(sunits) & (sunits > old * (1 + 1e-6))
        diag["sell_events"] += len(sr)
        diag["sell_untracked"] += int((~held_s).sum())
        diag["sell_untracked_same_week_buy"] += int((~held_s & same_wk_buy).sum())
        diag["sell_exceeds_held"] += int(over.sum())
        diag["sell_exceeds_held_same_week_buy"] += int((over & same_wk_buy).sum())
        diag["sell_unpriced_week"] += int((~np.isfinite(Pw[sa])).sum())
        pb.ledger_sell(units, cost, cash, sr, sa, frac, np.broadcast_to(zero_price, len(sr)))

    for j in range(J):
        w, t = w_first + j, w_first + j - 1
        lo, hi = bounds[j], bounds[j + 1]
        touched: list[np.ndarray] = []
        if hi > lo:
            sl = slice(lo, hi)
            side = e_side[sl]
            Pw, Pt = world.price[:, w], world.price[:, t]
            # ---- 賣（先賣後買；同週同一檔買又賣且週初持有不夠賣的，賣出延到買進之後，見 bf）----
            sm = side == 0
            bf_args = None
            if sm.any():
                sr, sa = e_src[sl][sm], e_asset[sl][sm]
                sunits, sfrac = e_units[sl][sm], e_frac[sl][sm]
                sold[sr, j] = True
                k_s = np.bincount(sr, minlength=n)[sr]  # 這週該客戶賣出的檔數（含延後的）
                pair = np.zeros(len(sr), dtype=bool)  # 同一客戶、同一週、同一檔也有買進
                bmw = side == 1
                if bmw.any():
                    pair = np.isin(sr * A + sa, e_src[sl][bmw] * A + e_asset[sl][bmw])
                bf = np.zeros(len(sr), dtype=bool)  # 先買後賣：週初持有單位數 < 賣出單位數（容許 1e-9），包含週初沒持有
                if pair.any():
                    bf = pair & ~(np.isfinite(sfrac) | (units[sr, sa] >= sunits * (1 - 1e-9)))
                    diag["same_week_buy_then_sell"] += int(bf.sum())
                    o0 = units[sr, sa]
                    diag["same_week_buy_then_sell_start_zero"] += int((bf & (o0 <= 0)).sum())
                    diag["same_week_buy_then_sell_within_1e-6"] += int((bf & (o0 > 0) & (sunits <= o0 * (1 + 1e-6))).sum())  # 週初持有只差浮點誤差就夠賣的
                su = np.unique(sr)
                loc = np.full(n, -1)
                loc[su] = np.arange(len(su))
                bfmask = np.zeros((len(su), A), dtype=bool)
                bfmask[loc[sr[bf]], sa[bf]] = True
                rr, aa = np.nonzero(units[su] > 0)  # 週初持有
                gi = su[rr]
                okw = np.isfinite(Pw[aa]) & ~bfmask[rr, aa]  # 延後的賣出等買進之後再算實現
                rr, aa, gi = rr[okw], aa[okw], gi[okw]
                c = cost[gi, aa]
                gain = Pw[aa] > c * (1 + 1e-9)
                loss = Pw[aa] < c * (1 - 1e-9)
                soldmask = np.zeros((len(su), A), dtype=bool)
                soldmask[loc[sr[~bf]], sa[~bf]] = True
                is_sold = soldmask[rr, aa]
                acc["RG"] += np.bincount(gi, weights=(is_sold & gain).astype(float), minlength=n)
                acc["RL"] += np.bincount(gi, weights=(is_sold & loss).astype(float), minlength=n)
                acc["PG"] += np.bincount(gi, weights=(~is_sold & gain).astype(float), minlength=n)
                acc["PL"] += np.bincount(gi, weights=(~is_sold & loss).astype(float), minlength=n)
                nb_ = ~bf
                settle_sells(sr[nb_], sa[nb_], sunits[nb_], sfrac[nb_], k_s[nb_], pair[nb_], Pw, Pt)
                touched.append(sr[nb_])
                if bf.any():
                    bf_args = (sr[bf], sa[bf], sunits[bf], sfrac[bf], k_s[bf], pair[bf])
            # ---- 買 ----
            bm = side == 1
            if bm.any():
                br, ba = e_src[sl][bm], e_asset[sl][bm]
                bam, bpr = e_amount[sl][bm], e_price[sl][bm]
                bought[br, j] = True
                wgt = 1.0 / np.bincount(br, minlength=n)[br]
                held = units[br, ba] > 0
                bu = np.unique(br)
                locb = np.full(n, -1)
                locb[bu] = np.arange(len(bu))
                sub = units[bu] > 0
                hc = np.stack([sub[:, world.cat == k].any(axis=1) for k in range(3)], axis=1)
                catc = world.cat[ba]
                same = np.where(catc >= 0, hc[locb[br], np.maximum(catc, 0)], False)
                cst = cost[br, ba]
                with np.errstate(invalid="ignore", divide="ignore"):
                    r_state = np.where(held, Pt[ba] / np.where(cst > 0, cst, np.nan) - 1.0, np.nan)
                losing = pb.f_averaging_down(held, r_state).astype(bool)
                r4 = world.r4[ba, t]
                top5 = top5_real_mask(world, w)[ba]
                acc["buys_r4_sum"] += np.bincount(br, weights=wgt * np.nan_to_num(r4, nan=0.0), minlength=n)
                acc["buys_r4_n"] += np.bincount(br, weights=wgt * np.isfinite(r4), minlength=n)
                acc["buys_losing"] += np.bincount(br, weights=wgt * losing, minlength=n)
                acc["buys_held"] += np.bincount(br, weights=wgt * held, minlength=n)
                acc["buys_famil"] += np.bincount(br, weights=wgt * (same | held), minlength=n)
                acc["buys_top5_real"] += np.bincount(br, weights=wgt * top5, minlength=n)
                diag["buy_events"] += len(br)
                diag["buy_unpriced_week"] += int((~np.isfinite(Pw[ba])).sum())
                pb.ledger_buy(units, cost, opw, cash, br, ba, bam, bpr, w)
                touched.append(br)
            if bf_args is not None:  # 先買後賣：買進之後，用買進後的平均成本處理這些賣出
                sr, sa, sunits, sfrac, k_s, pair = bf_args
                okw = (units[sr, sa] > 0) & np.isfinite(Pw[sa])
                c = cost[sr, sa]
                acc["RG"] += np.bincount(sr, weights=(okw & (Pw[sa] > c * (1 + 1e-9))).astype(float), minlength=n)
                acc["RL"] += np.bincount(sr, weights=(okw & (Pw[sa] < c * (1 - 1e-9))).astype(float), minlength=n)
                settle_sells(sr, sa, sunits, sfrac, k_s, pair, Pw, Pt)
                touched.append(sr)
        if touched:
            rows = np.unique(np.concatenate(touched))
            nh[rows] = (units[rows] > 0).sum(axis=1)
        sum_nhold += nh
    traded = bought | sold

    crash = pb.window_mask(world.week_start, w_first, w_last, *pb.CRASH)
    base = pb.window_mask(world.week_start, w_first, w_last, *pb.CRASH_BASE)
    d = pd.DataFrame({"weeks": J, "trade_weeks": traded.sum(axis=1), "n_buys": bought.sum(axis=1), "n_sells": sold.sum(axis=1),
                      "RG": acc["RG"], "RL": acc["RL"], "PG": acc["PG"], "PL": acc["PL"], "crash_weeks": int(crash.sum()), "base_weeks": int(base.sum()),
                      "crash_trades": traded[:, crash].sum(axis=1), "base_trades": traded[:, base].sum(axis=1),
                      "crash_sells": sold[:, crash].sum(axis=1), "crash_buys": bought[:, crash].sum(axis=1), "sum_nhold": sum_nhold,
                      "buys_r4_sum": acc["buys_r4_sum"], "buys_r4_n": acc["buys_r4_n"], "buys_losing": acc["buys_losing"], "buys_held": acc["buys_held"],
                      "buys_famil": acc["buys_famil"], "buys_top5_real": acc["buys_top5_real"], "sells_near": acc["sells_near"]})
    for k, v in window_columns(traded, windows).items():
        d[k] = v
    return RealSide(d, traded, bought, sold, diag)


# ---------------------------------------------------------------------------------------------
# 模擬紀錄 → 通用交易事件表（已知答案檢查用）
# ---------------------------------------------------------------------------------------------


def sim_to_events(res: pb.SimResult, world: pb.World) -> tuple[pd.DataFrame, pd.DataFrame]:
    """SimResult → (events, init)。買進價 = 當週收盤價（模擬器的成交價）；賣出用 frac。起始持股單位數的算式和 simulate() 開頭相同。"""
    w0 = res.w_first
    b, s = res.buys, res.sells
    bw = w0 + b["j"].to_numpy(np.int64)
    ba = b["asset"].to_numpy(np.int64)
    buys = pd.DataFrame({"src": b["trader"].to_numpy(np.int64), "week": bw, "asset": ba, "side": 1, "amount": b["amount"].to_numpy(float),
                         "price": world.price[ba, bw], "units": np.nan, "frac": np.nan})
    sw = w0 + s["j"].to_numpy(np.int64)
    sells = pd.DataFrame({"src": s["trader"].to_numpy(np.int64), "week": sw, "asset": s["asset"].to_numpy(np.int64), "side": 0, "amount": np.nan,
                          "price": np.nan, "units": np.nan, "frac": s["frac"].to_numpy(float)})
    ev = pd.concat([buys, sells], ignore_index=True)[EVENT_COLS].astype({"src": np.int64, "week": np.int64, "asset": np.int64, "side": np.int64})
    tr = res.tr
    ptr, lens = world.init_ptr, np.diff(world.init_ptr)[tr.init]
    src = np.repeat(np.arange(tr.n), lens)
    first = np.repeat(ptr[tr.init], lens)
    off = np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
    idx = first + off
    asset = world.init_asset[idx]
    px0 = world.pxf[asset, w0 - 1]
    init = pd.DataFrame({"src": src, "asset": asset, "units": res.capital[src] * world.init_w[idx] / px0})
    return ev, init


def compare_counts(sim_tab: pd.DataFrame, real_tab: pd.DataFrame, cols: list[str] = COUNT_COLS) -> dict[str, Any]:
    """每個欄位的最大絕對差；整數計數欄要求 0，浮點欄（FLOAT_COLS）容許 KNOWN_TOL。"""
    diffs = {c: float(np.max(np.abs(sim_tab[c].to_numpy(float) - real_tab[c].to_numpy(float)))) if len(sim_tab) else 0.0 for c in cols}
    ok = all(diffs[c] <= (KNOWN_TOL if c in FLOAT_COLS else 0.0) for c in cols)
    return {"max_abs_diff": diffs, "tolerance_float_cols": KNOWN_TOL, "float_cols": sorted(FLOAT_COLS), "passed": bool(ok), "n_traders": int(len(sim_tab))}


# ---------------------------------------------------------------------------------------------
# 真實客戶 → 事件表與起始持股
# ---------------------------------------------------------------------------------------------


def init_pool_positions(D: pb.Data, world: pb.World) -> tuple[np.ndarray, pd.DataFrame, dict[str, int]]:
    """起始庫的來源客戶 cid（依 world 的順序）與起始持股。篩選和 pb.build_world 逐行相同，並用 world 的陣列斷言一致。"""
    pos_all = D.pos[(D.pos["week"] == pb.SIM_INIT_WEEK) & D.ok[D.pos["cid"].to_numpy()]]
    priced = pos_all[np.isfinite(pos_all["price"].to_numpy())]
    pos = priced.assign(v=priced["units"].to_numpy(float) * priced["price"].to_numpy(float)).sort_values(["cid", "isin"])
    pos = pos[pos["v"] > 0]
    cids = pos["cid"].unique()
    ptr = np.concatenate([[0], np.cumsum(pos.groupby("cid", sort=True).size().to_numpy())])
    if not (len(cids) == world.n_init and np.array_equal(ptr, world.init_ptr) and np.array_equal(pos["isin"].to_numpy(np.int64), world.init_asset)):
        raise AssertionError("起始庫和 build_world 的結果對不上；請檢查 init_pool_positions 與 pb.build_world 是否同步")
    src = np.repeat(np.arange(len(cids)), np.diff(ptr))
    init = pd.DataFrame({"src": src, "asset": pos["isin"].to_numpy(np.int64), "units": pos["units"].to_numpy(float)})
    info = {"init_positions_all": int(len(pos_all)), "init_positions_unpriced_dropped": int(len(pos_all) - len(priced)), "init_positions_tracked": int(len(pos)),
            "init_clients_with_any_position": int(pos_all["cid"].nunique()), "init_clients": int(len(cids))}
    return cids.astype(np.int64), init, info


def real_events(D: pb.Data, cids: np.ndarray, w_first: int, w_last: int) -> tuple[pd.DataFrame, dict[str, int]]:
    """真實買賣（已彙總成 (cid, isin, week)）→ 通用事件表。買進價 = 價值 ÷ 單位數（實際成交均價）；賣出用單位數。"""
    src_of = np.full(D.C, -1, dtype=np.int64)
    src_of[cids] = np.arange(len(cids))
    parts, info = [], {"real_buy_rows_dropped_nonpositive": 0}
    for side, df in ((1, D.buys), (0, D.sells)):
        m = (src_of[df["cid"].to_numpy()] >= 0) & (df["week"].to_numpy() >= w_first) & (df["week"].to_numpy() <= w_last)
        x = df[m]
        u, v = x["units"].to_numpy(float), x["value"].to_numpy(float)
        keep = (u > 0) & (v > 0) if side == 1 else (u > 0)
        if side == 1:
            info["real_buy_rows_dropped_nonpositive"] = int((~keep).sum())
        x, u, v = x[keep], u[keep], v[keep]
        parts.append(pd.DataFrame({"src": src_of[x["cid"].to_numpy()], "week": x["week"].to_numpy(np.int64), "asset": x["isin"].to_numpy(np.int64), "side": side,
                                   "amount": v if side == 1 else np.nan, "price": v / u if side == 1 else np.nan, "units": np.nan if side == 1 else u, "frac": np.nan}))
    return pd.concat(parts, ignore_index=True)[EVENT_COLS], info


# ---------------------------------------------------------------------------------------------
# 指標
# ---------------------------------------------------------------------------------------------


def gini_sorted(x: np.ndarray) -> float:
    """由小到大排序的非負向量的吉尼係數。全相等 = 0；全為 0 也視為全相等（0）；空向量 NaN。"""
    n = len(x)
    if n == 0:
        return float("nan")
    tot = float(x.sum())
    if tot == 0:
        return 0.0
    i = np.arange(1, n + 1)
    return float(2.0 * (i * x).sum() / (n * tot) - (n + 1) / n)


def top_share_sorted(x: np.ndarray, frac: float = 0.1) -> float:
    """最多的一成（人數取 ceil(frac·n)）占總和的比例；總和為 0 或空 → NaN。"""
    n = len(x)
    tot = float(x.sum()) if n else 0.0
    if n == 0 or tot == 0:
        return float("nan")
    k = int(math.ceil(frac * n))
    return float(x[-k:].sum() / tot)


def pct_sorted(x: np.ndarray, q: float) -> float:
    return float(np.percentile(x, q)) if len(x) else float("nan")


def _shape_metrics(key: str, suffix: str) -> dict[str, Any]:
    def ratio(num: str, den: str):
        return lambda s: pb._ratio(s[num], s[den])
    out = {
        f"trade_share{suffix}": ratio(f"trade_weeks{suffix}" if suffix else "trade_weeks", f"weeks{suffix}" if suffix else "weeks"),
        f"share_never_traded{suffix}": lambda s: s[f"never_traded{suffix}"] / max(s["_n"], 1) if s["_n"] > 0 else float("nan"),
        f"trade_weeks_gini{suffix}": lambda s: gini_sorted(s[key]),
        f"trade_weeks_top10_share{suffix}": lambda s: top_share_sorted(s[key], 0.1),
    }
    for q in (50, 75, 90, 99):
        out[f"trade_weeks_p{q}{suffix}"] = (lambda qq: lambda s: pct_sorted(s[key], qq))(q)
    return out


SHAPE_NAMES = ["share_never_traded", "trade_weeks_gini", "trade_weeks_top10_share", "trade_weeks_p50", "trade_weeks_p75", "trade_weeks_p90", "trade_weeks_p99"]
# 第 5 節的賣出、買進、崩盤共 10 個指標（H3 的範圍）
H3_METRICS = ["pgr_minus_plr", "share_sells_near_cost", "sell_share_of_actions",
              "buy_concentration_top5_real", "buy_momentum_r4", "share_buys_already_held", "share_buys_familiar", "share_buys_into_losers",
              "crash_amplification", "crash_sell_share"]
_PB_NAMES = ["pgr_minus_plr", "share_sells_near_cost", "sell_share_of_actions", "buy_concentration_top5_real", "buy_momentum_r4", "share_buys_already_held",
             "share_buys_familiar", "share_buys_into_losers", "crash_amplification", "crash_sell_share", "mean_n_holdings"]

METRIC_FUNCS: dict[str, Any] = {**_shape_metrics("_tw", ""), **{k: pb.METRICS[k] for k in _PB_NAMES}, **_shape_metrics("_twy", "_2021")}
YEAR_METRICS = [k for k in METRIC_FUNCS if k.endswith("_2021")]
METRIC_NAMES = list(METRIC_FUNCS)

# 可讀條件的分母事件數（真實與該組都要 ≥ MIN_EVENTS）；沒有列的指標一律可讀
DENOMINATORS: dict[str, Any] = {
    "pgr_minus_plr": lambda s: min(s["RG"] + s["PG"], s["RL"] + s["PL"]),  # 兩個比率各有分母，取小的
    "share_sells_near_cost": lambda s: s["n_sells"],
    "sell_share_of_actions": lambda s: s["n_sells"] + s["n_buys"],
    "buy_concentration_top5_real": lambda s: s["n_buys"],
    "buy_momentum_r4": lambda s: s["buys_r4_n"],
    "share_buys_already_held": lambda s: s["n_buys"],
    "share_buys_familiar": lambda s: s["n_buys"],
    "share_buys_into_losers": lambda s: s["n_buys"],
    "crash_amplification": lambda s: min(s["crash_trades"], s["base_trades"]),  # 崩盤窗與對照窗的交易事件數都要夠
    "crash_sell_share": lambda s: min(s["crash_trades"], s["base_trades"]),
}


def denominator(name: str, s: dict[str, Any]) -> float | None:
    f = DENOMINATORS.get(name)
    return None if f is None else float(f(s))


def readable(name: str, s: dict[str, Any], min_events: int = MIN_EVENTS) -> bool:
    d = denominator(name, s)
    return True if d is None else bool(d >= min_events)


@dataclass
class GroupData:
    """一組（真實或某個模擬組）的每人計數，加上重抽用的矩陣。列的順序 = 來源客戶索引。"""
    name: str
    cols: list[str]
    M: np.ndarray  # (n, K) float
    tw: np.ndarray  # (n,) 每人交易週數
    order: np.ndarray
    twy: np.ndarray | None  # 2021 年單獨一年
    order_y: np.ndarray | None

    @property
    def n(self) -> int:
        return len(self.tw)


def make_group(name: str, tab: pd.DataFrame, year: bool = True) -> GroupData:
    t = tab.copy()
    t["never_traded"] = (t["trade_weeks"] == 0).astype(float)
    has_y = year and "trade_weeks_2021" in t.columns and int(t["weeks_2021"].iloc[0]) > 0 if len(t) else False
    if has_y:
        t["never_traded_2021"] = (t["trade_weeks_2021"] == 0).astype(float)
    cols = [c for c in t.columns if c in COUNT_COLS or c in ("never_traded", "weeks_2021", "trade_weeks_2021", "never_traded_2021")]
    tw = t["trade_weeks"].to_numpy(float)
    twy = t["trade_weeks_2021"].to_numpy(float) if has_y else None
    return GroupData(name, cols, t[cols].to_numpy(float), tw, np.argsort(tw, kind="stable"), twy, np.argsort(twy, kind="stable") if has_y else None)


def sums_for(gd: GroupData, m: np.ndarray | None = None) -> dict[str, Any]:
    """加權（重抽次數 m；None = 每人 1 次）加總出各計數欄，並展開排序後的每人交易週數。比率一律「加總再相除」。"""
    mm = np.ones(gd.n) if m is None else m
    s: dict[str, Any] = dict(zip(gd.cols, mm @ gd.M))
    s["_n"] = float(mm.sum())
    cnt = mm.astype(np.int64)
    s["_tw"] = np.repeat(gd.tw[gd.order], cnt[gd.order])
    if gd.twy is not None:
        s["_twy"] = np.repeat(gd.twy[gd.order_y], cnt[gd.order_y])
    return s


def metric_values(gd: GroupData, m: np.ndarray | None = None) -> dict[str, float]:
    s = sums_for(gd, m)
    out = {}
    for k, f in METRIC_FUNCS.items():
        if k in YEAR_METRICS and gd.twy is None:
            out[k] = float("nan")
        else:
            out[k] = float(f(s))
    return out


def metric_vector(gd: GroupData, m: np.ndarray | None = None) -> np.ndarray:
    v = metric_values(gd, m)
    return np.array([v[k] for k in METRIC_NAMES], dtype=float)


def readable_table(gd: GroupData) -> dict[str, dict[str, Any]]:
    s = sums_for(gd)
    return {k: {"denominator": denominator(k, s), "readable": readable(k, s)} for k in METRIC_NAMES}


# ---------------------------------------------------------------------------------------------
# 配對重抽、雜訊底線
# ---------------------------------------------------------------------------------------------


def paired_bootstrap(groups: dict[str, GroupData], reps: int, seed: int) -> dict[str, np.ndarray]:
    """每次重抽一批來源客戶索引（有放回），真實與各模擬組用同一批索引；指標用被抽到的那批人重新算。回傳 {組: (reps, K)}。"""
    n = next(iter(groups.values())).n
    if any(g.n != n for g in groups.values()):
        raise ValueError("各組人數不同，無法配對")
    rng = np.random.default_rng(seed)
    out = {k: np.empty((reps, len(METRIC_NAMES))) for k in groups}
    for r in range(reps):
        m = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        for k, g in groups.items():
            out[k][r] = metric_vector(g, m)
    return out


def noise_floor(real: GroupData, splits: int, seed: int) -> dict[str, float | None]:
    """真實客戶隨機分成兩半 splits 次，兩半指標差的絕對值的第 95 百分位。"""
    rng = np.random.default_rng(seed)
    n = real.n
    h = n // 2
    diffs = np.empty((splits, len(METRIC_NAMES)))
    for r in range(splits):
        perm = rng.permutation(n)
        a, b = np.zeros(n), np.zeros(n)
        a[perm[:h]] = 1.0
        b[perm[h:2 * h]] = 1.0
        diffs[r] = np.abs(metric_vector(real, a) - metric_vector(real, b))
    return {k: _nanpct(diffs[:, i], 95) for i, k in enumerate(METRIC_NAMES)}


def _nanpct(v: np.ndarray, q: float) -> float | None:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    return float(np.percentile(v, q)) if len(v) > 20 else None


def _ci(v: np.ndarray) -> tuple[float | None, float | None]:
    return _nanpct(v, 2.5), _nanpct(v, 97.5)


def compare(points: dict[str, np.ndarray], boots: dict[str, np.ndarray], floor: dict[str, float | None], readables: dict[str, dict[str, dict[str, Any]]],
            ctrl: str = "control", real: str = "real") -> dict[str, Any]:
    """gap、Δ（|gap(組)| − |gap(對照)|）、區間、雜訊底線、「模擬器本身偏離」旗標。回傳 {指標: {...}}。"""
    out: dict[str, Any] = {}
    sims = [g for g in points if g != real]
    for i, k in enumerate(METRIC_NAMES):
        row: dict[str, Any] = {"real": float(points[real][i]), "noise_floor": floor.get(k), "readable": {g: readables[g][k]["readable"] for g in points}}
        gaps_b = {g: boots[g][:, i] - boots[real][:, i] for g in sims}
        for g in sims:
            gap = float(points[g][i] - points[real][i])
            lo, hi = _ci(gaps_b[g])
            cell: dict[str, Any] = {"value": float(points[g][i]), "gap": gap, "gap_lo": lo, "gap_hi": hi}
            if g != ctrl:
                d_b = np.abs(gaps_b[g]) - np.abs(gaps_b[ctrl])
                dlo, dhi = _ci(d_b)
                cell.update(delta=float(abs(gap) - abs(float(points[ctrl][i] - points[real][i]))), delta_lo=dlo, delta_hi=dhi)
            row[g] = cell
        c = row[ctrl]
        nf = floor.get(k)
        row["sim_self_deviation"] = bool(c["gap_lo"] is not None and (c["gap_lo"] > 0 or c["gap_hi"] < 0) and nf is not None and abs(c["gap"]) > nf)
        out[k] = row
    return out


# ---------------------------------------------------------------------------------------------
# 判定（只對群體抽樣；規則見登錄文件第 7 節）
# ---------------------------------------------------------------------------------------------

V_OK, V_BELOW, V_UNDECIDED, V_WORSE = "成功", "未達門檻", "無法判定", "較差"


def _finite(x: Any) -> bool:
    return x is not None and np.isfinite(x)


def classify(lo: float | None, hi: float | None) -> str:
    """Δ 的區間：整段在 0 以下 = closer（加了偏差比較接近真實）；整段在 0 以上 = farther；含 0 或缺值 = unclear。"""
    if not (_finite(lo) and _finite(hi)):
        return "unclear"
    if hi < 0:
        return "closer"
    if lo > 0:
        return "farther"
    return "unclear"


_WORD = {"closer": V_OK, "farther": V_WORSE, "unclear": V_UNDECIDED}


def verdict_rule(delta: dict[str, dict[str, Any]], metric: str) -> dict[str, Any]:
    d = delta.get(metric, {})
    cls = classify(d.get("delta_lo"), d.get("delta_hi"))
    return {"verdict": _WORD[cls], "metric": metric, "delta": d.get("delta"), "lo": d.get("delta_lo"), "hi": d.get("delta_hi"), "class": cls}


def verdict_h3(delta: dict[str, dict[str, Any]], readable_ok: dict[str, bool], metrics: list[str] = H3_METRICS) -> dict[str, Any]:
    """H3：可讀的指標裡，Δ 區間整段 < 0 的算較近、整段 > 0 的算較遠。
    成功 = 較近 ≥ 可讀數一半 且 較遠 ≤ 1；較差 = 較遠 ≥ 可讀數一半；其餘 = 未達門檻。
    規則沒講到的兩個角落（見回報）：可讀數 = 0，或「成功」與「較差」的條件同時成立（只會出現在可讀數 = 2、一近一遠）→ 無法判定。"""
    rd = [m for m in metrics if readable_ok.get(m, False)]
    cls = {m: classify(delta.get(m, {}).get("delta_lo"), delta.get(m, {}).get("delta_hi")) for m in rd}
    n, closer, farther = len(rd), sum(c == "closer" for c in cls.values()), sum(c == "farther" for c in cls.values())
    is_ok = n > 0 and 2 * closer >= n and farther <= 1
    is_worse = n > 0 and 2 * farther >= n
    if n == 0 or (is_ok and is_worse):
        word = V_UNDECIDED
    elif is_ok:
        word = V_OK
    elif is_worse:
        word = V_WORSE
    else:
        word = V_BELOW
    return {"verdict": word, "n_readable": n, "n_closer": closer, "n_farther": farther, "readable_metrics": rd, "classes": cls,
            "deltas": {m: {"delta": delta.get(m, {}).get("delta"), "lo": delta.get(m, {}).get("delta_lo"), "hi": delta.get(m, {}).get("delta_hi")} for m in rd},
            "unreadable_metrics": [m for m in metrics if m not in rd]}


def decide(delta: dict[str, dict[str, Any]], readable_ok: dict[str, bool]) -> dict[str, Any]:
    """delta：{指標: {delta, delta_lo, delta_hi}}（群體抽樣對對照）；readable_ok：{指標: 真實、群體抽樣、對照都可讀}。"""
    h1 = verdict_rule(delta, "trade_weeks_gini")
    aux = {m: verdict_rule(delta, m) for m in ("share_never_traded", "trade_weeks_top10_share")}
    signs = {m: (None if not _finite(delta.get(m, {}).get("delta")) else int(np.sign(delta[m]["delta"]))) for m in ("trade_weeks_gini", *aux)}
    h1["auxiliary"] = aux
    h1["delta_signs"] = signs
    h1["directions_agree"] = bool(None not in signs.values() and len(set(signs.values())) == 1)
    h1["classes_agree"] = bool(len({h1["class"], *[a["class"] for a in aux.values()]}) == 1)
    return {"H1": h1, "H2": verdict_rule(delta, "trade_share"), "H3": verdict_h3(delta, readable_ok)}


# ---------------------------------------------------------------------------------------------
# 模擬四組
# ---------------------------------------------------------------------------------------------


def source_traders(n: int, specs: list[dict[str, int]], name: str) -> pb.Traders:
    """一位角色對一位來源客戶：init = arange(n)；亂數鍵 = 來源客戶索引（四組共用）；單一人氣池。"""
    z = np.zeros(n, dtype=int)
    return pb.pack(specs, np.arange(n), z, np.arange(n), z, [name], z)


def taiwan_specs(recs: list[dict[str, Any]], assign: np.ndarray) -> list[dict[str, int]]:
    out = []
    for i in assign:
        rc = recs[int(i)]
        lv = {k: int(v) for k, v in rc.get("levels", {}).items() if k in pb.BI}
        out.append({**lv, "activity": int(rc.get("activity", 0)), "amount": int(rc.get("amount", 0))})
    return out


def build_groups(n: int, taiwan: list[dict[str, Any]] | None) -> dict[str, pb.Traders]:
    """四組的交易者。種子 42 經 SeedSequence 分出獨立的串：1 = 群體抽樣的等級、2 = 台灣等級指派（原始與置中共用同一組指派）。"""
    out = {"control": source_traders(n, [{}] * n, "control"),
           "population": source_traders(n, pb.sample_levels(np.random.default_rng(np.random.SeedSequence([SEED, 1])), n), "population")}
    if taiwan:
        assign = np.random.default_rng(np.random.SeedSequence([SEED, 2])).integers(0, len(taiwan), n)
        centered, _ = pb.center_records(taiwan)
        out["taiwan_raw"] = source_traders(n, taiwan_specs(taiwan, assign), "taiwan_raw")
        out["taiwan_centered"] = source_traders(n, taiwan_specs(centered, assign), "taiwan_centered")
    return out


def peak_memory_mb() -> float | None:
    try:
        import psutil

        mi = psutil.Process().memory_info()
        return round(getattr(mi, "peak_wset", mi.rss) / 2**20, 1)
    except Exception:  # noqa: BLE001
        return None


def distribution_summary(tw: np.ndarray) -> dict[str, Any]:
    edges = [0, 1, 2, 3, 6, 11, 21, 41, 10**9]
    labels = ["0", "1", "2", "3-5", "6-10", "11-20", "21-40", "41+"]
    h = np.histogram(tw, bins=edges)[0]
    return {"n": int(len(tw)), "mean": float(tw.mean()), "std": float(tw.std()), "max": float(tw.max()), "share_zero": float((tw == 0).mean()),
            "percentiles": {str(q): float(np.percentile(tw, q)) for q in (25, 50, 75, 90, 95, 99)}, "histogram": dict(zip(labels, h.astype(int).tolist()))}


def anchor_check(world: pb.World, base: pb.BaseModels, quick: bool) -> dict[str, Any]:
    """重現原型：用 run_simulate 的設定（人數、代數、種子 SEED+1、週數）重跑原型組，取「none」組的 trade_share。"""
    n_per, reps = (20, 1) if quick else (100, 3)
    w_first = pb.SIM_INIT_WEEK + 1
    w_last = min(int(np.searchsorted(world.week_start, pd.Timestamp("2020-06-29"))) if quick else pb.LAST_WEEK, pb.LAST_WEEK)
    arch = pb.archetype_traders(world.n_init, n_per, reps, SEED + 1)
    res = pb.simulate(world, base, arch, w_first, w_last, closed=False, seed=SEED)
    val = pb.group_metrics(res, world, n_boot=0)["none"]["trade_share"]["value"]
    ref_path = OUT_DIR.parent / "persona_bias" / "quick" / "persona_bias_quick.json" if quick else pb.OUT_JSON
    ref = None
    if ref_path.exists():
        ref = json.loads(ref_path.read_text(encoding="utf-8")).get("archetypes", {}).get("none", {}).get("trade_share", {}).get("value")
    diff = None if ref is None else abs(val - ref)
    return {"trade_share_none": val, "reference_trade_share": ref, "reference_file": str(ref_path.relative_to(ROOT)), "abs_diff": diff,
            "passed": None if diff is None else bool(diff < 1e-6), "weeks": [w_first, w_last], "traders_per_archetype": n_per, "reps": reps,
            "enforced": not quick}


def run(quick: bool, reps: int, out_path: Path) -> dict[str, Any]:
    t0 = time.time()
    timing: dict[str, float] = {}
    base_dir = pb.OUT_DIR / "quick" / "base" if quick else pb.BASE_DIR
    if not (base_dir / "manifest.json").exists():
        raise FileNotFoundError(f"找不到 {base_dir}；請先執行 persona_bias.py --part base" + (" --quick" if quick else ""))
    D = pb.load_data(quick)
    world = pb.build_world(D)
    base = pb.BaseModels.load(base_dir)
    n, w_first, w_last = world.n_init, pb.SIM_INIT_WEEK + 1, pb.LAST_WEEK
    J = w_last - w_first + 1
    fm.log(f"起始庫 {n:,} 位；週 {w_first}..{w_last}（{J} 週）；quick={quick}")
    year_mask = pb.window_mask(world.week_start, w_first, w_last, *Y2021)
    windows = {"2021": year_mask}
    result: dict[str, Any] = {"config": {"quick": quick, "n_init": int(n), "weeks": [int(w_first), int(w_last)], "n_weeks": int(J), "seed": SEED, "reps": int(reps),
                                         "noise_splits": NOISE_SPLITS if not quick else min(NOISE_SPLITS, 50), "min_events": MIN_EVENTS,
                                         "weeks_2021": int(year_mask.sum()), "groups": GROUPS, "base_dir": str(base_dir.relative_to(ROOT))}}

    # ---- 1. 重現原型 ----
    s = time.time()
    anchor = anchor_check(world, base, quick)
    timing["anchor"] = round(time.time() - s, 1)
    result["anchor"] = anchor
    fm.log(f"重現原型：{'通過' if anchor['passed'] else ('不符' if anchor['passed'] is False else '沒有參照')}（差 {anchor['abs_diff']}）")
    if not quick and not anchor["passed"]:
        write_result(out_path, {**result, "stopped": "重現原型失敗"})
        raise SystemExit(f"重現原型失敗：{anchor}")

    # ---- 2. 真實這一邊 ----
    s = time.time()
    cids, init_df, info_init = init_pool_positions(D, world)
    ev_real, info_ev = real_events(D, cids, w_first, w_last)
    rs = real_side_counts(ev_real, init_df, n, world, w_first, w_last, windows)
    timing["real"] = round(time.time() - s, 1)
    real_diag = {**info_init, **info_ev, **rs.diag, "real_events": int(len(ev_real))}
    result["real_diagnostics"] = real_diag
    fm.log(f"真實：{len(ev_real):,} 筆事件，{timing['real']} 秒；診斷 {real_diag}")
    gd: dict[str, GroupData] = {"real": make_group("real", rs.tab)}
    dist = {"real": distribution_summary(rs.tab["trade_weeks"].to_numpy(float))}
    del rs, ev_real, init_df

    # ---- 3. 模擬四組 ----
    taiwan = pb.load_taiwan(pb.TW_BIAS_PATH)
    if taiwan is None:
        if not quick:
            raise FileNotFoundError(f"找不到 {pb.TW_BIAS_PATH}")
        fm.log("quick：沒有台灣等級檔，略過台灣兩組")
    sims = build_groups(n, taiwan)
    known: dict[str, Any] = {}
    for name, tr in sims.items():
        s = time.time()
        res = pb.simulate(world, base, tr, w_first, w_last, closed=False, seed=SEED)
        tab = pb.trader_table(res, world)
        for k, v in window_columns(res.traded, windows).items():
            tab[k] = v
        if name in ("control", "population"):  # 對照組是登錄的驗收條件；群體抽樣（偏差路徑都會走到）另做一次，只當額外把關
            ev, ini = sim_to_events(res, world)
            re = real_side_counts(ev, ini, tr.n, world, w_first, w_last, windows)
            ka = compare_counts(tab, re.tab)
            known[name] = ka
            fm.log(f"已知答案檢查（{name}）：{'一致' if ka['passed'] else '不一致'}；最大差 {max(ka['max_abs_diff'].values())}")
            if not ka["passed"] and not quick:
                result["known_answer"] = known
                write_result(out_path, {**result, "stopped": f"已知答案檢查失敗（{name}）"})
                raise SystemExit(f"已知答案檢查失敗（{name}）：{ka}")
            del ev, ini, re
        gd[name] = make_group(name, tab)
        dist[name] = distribution_summary(tab["trade_weeks"].to_numpy(float))
        del res, tab
        timing[f"sim_{name}"] = round(time.time() - s, 1)
        fm.log(f"{GROUP_LABEL[name]}：{timing[f'sim_{name}']} 秒")
    result["known_answer"] = {**known["control"], "group": "control", "extra_population": known["population"]}

    # ---- 4. 指標、重抽、判定 ----
    s = time.time()
    names = list(gd)
    points = {k: metric_vector(g) for k, g in gd.items()}
    readables = {k: readable_table(g) for k, g in gd.items()}
    boots = paired_bootstrap(gd, reps, SEED)
    floor = noise_floor(gd["real"], result["config"]["noise_splits"], SEED + 1)
    comp = compare(points, boots, floor, readables)
    timing["stats"] = round(time.time() - s, 1)
    result["groups"] = {k: {m: {"value": float(points[k][i]), **readables[k][m]} for i, m in enumerate(METRIC_NAMES)} for k in names}
    result["trade_weeks_distribution"] = dist
    result["comparison"] = comp
    delta = {m: comp[m]["population"] for m in METRIC_NAMES}
    ok = {m: all(comp[m]["readable"][g] for g in ("real", "control", "population")) for m in METRIC_NAMES}
    result["verdicts"] = {"population": decide(delta, ok), "note": "只對群體抽樣下判定；台灣兩組只報表。區間含 0 或缺值 = 含 0。"}
    result["config"]["seconds"] = timing
    result["config"]["seconds_total"] = round(time.time() - t0, 1)
    result["config"]["peak_memory_mb"] = peak_memory_mb()
    write_result(out_path, result)
    fm.log(f"完成，共 {time.time() - t0:.0f} 秒；寫入 {out_path}")
    return result


def write_result(path: Path, values: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fm.rj(values), ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="偏差交易者角色對真實客戶：群體統計像不像（登錄：docs/persona-bias-real.md）")
    ap.add_argument("--quick", action="store_true", help="小樣本冒煙測試（和 persona_bias.py --quick 同一批客戶）；寫到 outputs/persona_bias_real/quick.json")
    ap.add_argument("--reps", type=int, default=None, help=f"配對重抽次數（預設 {BOOT_REPS}；--quick 預設 200）")
    ap.add_argument("--out", type=Path, default=None, help="輸出 JSON 路徑")
    args = ap.parse_args()
    reps = args.reps if args.reps is not None else (200 if args.quick else BOOT_REPS)
    out = args.out or (QUICK_JSON if args.quick else OUT_JSON)
    run(args.quick, reps, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

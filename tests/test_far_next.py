"""scripts/experiments/far_next.py（FAR-Trans 階段 5B：下一次買哪一檔、第一次買新類別、轉到網路銀行）的測試。
全部用合成資料；只需要 numpy、pandas（不需要 sklearn、lightgbm、pyarrow、網路）。
涵蓋：排序指標對暴力解（含平手）、捕捉率的平手處理、AUC、事件索引與資產彙總的因果性（截掉第 t 週之後的資料，t 週以前不變）、
期初載入算「碰過」但不算「買過」、P2／P5 母體與目標（對獨立的暴力實作）、P1 單位與候選集（截至第 t 週、有價格）、驗證階段不含測試期、不使用 limit_prices。
"""

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))
import far_next as fn  # noqa: E402
import far_panel as fp  # noqa: E402

TS = pd.Timestamp
START = TS("2018-01-01")
DATA_END = TS("2018-10-03")
LAST_FULL = 38
CFG = fp.Config(train_end=TS("2018-05-31"), val_start=TS("2018-06-01"), val_end=TS("2018-07-31"), test_start=TS("2018-08-01"), test_end=DATA_END)
A, A2, B, F, D, G = "GRS000000001", "GRS000000005", "GRB000000002", "GRF000000003", "GRS000000004", "GRS000000006"
DAYS = pd.bdate_range("2018-01-01", DATA_END)


def px(isin: str, d: pd.Timestamp) -> float:
    k = (d - START).days
    return {A: 10.0 + 0.02 * k, A2: 20.0 + 0.01 * k, B: 100.0 + 0.01 * k, F: 5.0 + 0.01 * k, D: 8.0 + 0.01 * k, G: 7.0 + 0.01 * k}[isin]


def cp_frame() -> pd.DataFrame:
    stop = {D: TS("2018-03-01"), G: TS("2018-03-01")}  # D、G 在 3/1 之後沒有報價（過時）
    rows = [(i, d, px(i, d)) for i in (A, A2, B, F, D, G) for d in DAYS if not (i in stop and d > stop[i])]
    return pd.DataFrame(rows, columns=["ISIN", "date", "closePrice"])


def ai_frame() -> pd.DataFrame:
    return pd.DataFrame({"ISIN": [A, A2, B, F, D, G], "assetCategory": ["Stock", "Stock", "Bond", "MTF", "Stock", "Stock"],
                         "assetSubCategory": [None, None, "Corporate", "Equity", None, None], "sector": ["Energy", "Technology", "Corporate", None, "Energy", "Energy"],
                         "timestamp": TS("2018-01-02")})


def trade(cust: str, isin: str, side: str, date: str, units: float, tid: int, channel: str = "Internet Banking") -> dict:
    d = TS(date)
    return {"customerID": cust, "ISIN": isin, "transactionID": tid, "transactionType": side, "date": d, "totalValue": units * px(isin, d), "units": units, "channel": channel}


def tx_frame() -> pd.DataFrame:
    rows = [
        trade("C1", A, "Buy", "2018-01-02", 10, 1, "Branch"),       # 期初載入
        trade("C1", A, "Buy", "2018-02-07", 10, 2),                 # 第 5 週：重買舊的（A 在期初持有）
        trade("C1", A, "Sell", "2018-03-14", 5, 3),                 # 第 10 週
        trade("C1", F, "Buy", "2018-03-15", 20, 4, "Phone Banking"),  # 第 10 週：第一次買基金
        trade("C1", A2, "Buy", "2018-05-02", 5, 5),                 # 第 17 週：買新的
        trade("C2", B, "Buy", "2018-04-04", 5, 6, "Phone Banking"),   # 第 13 週：C2 的第一筆（進入週）
        trade("C2", F, "Buy", "2018-06-13", 4, 7, "Phone Banking"),   # 第 23 週：第一次買基金
        trade("C2", B, "Buy", "2018-07-11", 7, 8, "Phone Banking"),   # 第 27 週：重買
        trade("C3", D, "Buy", "2018-01-02", 10, 9, "Branch"),       # 只有期初載入、之後沒交易
        trade("C4", B, "Buy", "2018-01-02", 3, 10, "Internet Banking"),  # 期初載入走網銀：視為用過網銀
        trade("C4", A, "Buy", "2018-02-14", 2, 11, "Branch"),       # 第 6 週
        trade("C4", A, "Sell", "2018-04-04", 2, 12, "Branch"),      # 第 13 週
        trade("C5", A, "Buy", "2018-03-07", 2, 13, "Phone Banking"),  # 第 9 週：C5 的第一筆
        trade("C5", G, "Buy", "2018-03-14", 3, 14, "Phone Banking"),  # 第 10 週：G 3/1 後沒報價
        trade("C5", F, "Buy", "2018-05-30", 3, 15, "Branch"),       # 第 21 週
        trade("C5", A2, "Buy", "2018-07-04", 2, 16, "Phone Banking"),  # 第 26 週
        trade("C5", A, "Buy", "2018-08-08", 2, 17, "Internet Banking"),  # 第 31 週：第一次網銀
        trade("C5", A, "Sell", "2018-09-05", 2, 18, "Internet Banking"),
        trade("C6", A2, "Buy", "2018-01-16", 3, 19, "Phone Banking"),  # 第 2 週：C6 的第一筆
        trade("C6", A2, "Buy", "2018-01-30", 3, 20, "Branch"),       # 第 4 週
        trade("C6", A2, "Buy", "2018-03-14", 3, 21, "Internet Banking"),  # 第 10 週：第一次網銀（P5 的正例）
    ]
    return pd.DataFrame(rows)


def ci_frame() -> pd.DataFrame:
    def row(c, risk, cap):
        return {"customerID": c, "customerType": "Mass", "riskLevel": risk, "investmentCapacity": cap, "lastQuestionnaireDate": TS("2017-06-01"), "timestamp": TS("2018-01-02")}
    return pd.DataFrame([row(c, "Income", "CAP_LT_30K") for c in ("C1", "C2", "C3", "C4", "C5", "C6")])


@pytest.fixture(scope="module")
def world():
    tx, ai, cp = tx_frame(), ai_frame(), cp_frame()
    data = fp.build_panel(tx, ci_frame(), ai, cp, CFG, DATA_END)
    ctx = fn.make_ctx(data.panel, data.customers, data.positions, tx, ai, cp, CFG)
    ctx.is_dh = np.zeros(len(ctx.customers), bool)  # 合成資料太小，DH 的抽法不重要；全部算非 DH
    return ctx, tx


def cid_of(ctx, c: str) -> int:
    return int(ctx.customers.loc[ctx.customers["customerID"] == c, "cid"].iloc[0])


def wk(date: str) -> int:
    return int(fp.week_of([TS(date)], START)[0])


# ---------------------------------------------------------------------------------------------
# 排序指標、捕捉率、AUC
# ---------------------------------------------------------------------------------------------


def brute_rank_metrics(scores: np.ndarray, truth: np.ndarray, ks=(1, 5, 10)) -> dict:
    """窮舉平手的所有排列，取平均。"""
    n = len(scores)
    groups = {}
    for i, s in enumerate(scores):
        groups.setdefault(s, []).append(i)
    keys = sorted(groups, reverse=True)
    perms = [list(itertools.permutations(groups[k])) for k in keys]
    tot = {f"hit{k}": 0.0 for k in ks} | {"mrr": 0.0}
    cnt = 0
    for combo in itertools.product(*perms):
        order = [i for part in combo for i in part]
        ranks = [r + 1 for r, i in enumerate(order) if truth[i]]
        cnt += 1
        if not ranks:
            continue
        for k in ks:
            tot[f"hit{k}"] += float(min(ranks) <= k)
        tot["mrr"] += 1.0 / min(ranks)
    return {k: v / cnt for k, v in tot.items()}


@pytest.mark.parametrize("seed", range(6))
def test_rank_metrics_match_brute_force_with_ties(seed):
    rng = np.random.default_rng(seed)
    n_units = 4
    sizes = rng.integers(3, 8, n_units)
    u = np.repeat(np.arange(n_units), sizes)
    s1 = rng.integers(0, 3, len(u)).astype(float)  # 很多平手
    s2 = rng.integers(0, 2, len(u)).astype(float)
    truth = rng.random(len(u)) < 0.35
    prep = fn.RankPrep(u, [s1, s2], n_units)
    m = prep.metrics(truth)
    for i in range(n_units):
        sel = u == i
        # 字典序：s1 優先、s2 次之 → 合成一個純量分數對照
        comb = s1[sel] * 10 + s2[sel]
        ref = brute_rank_metrics(comb, truth[sel])
        for k in ("hit1", "hit5", "hit10", "mrr"):
            assert m[k][i] == pytest.approx(ref[k], abs=1e-9), (seed, i, k)
        assert m["cov"][i] == float(truth[sel].any())


def test_rank_metrics_random_baseline_closed_form():
    n, k = 12, 5
    u = np.zeros(n, int)
    truth = np.zeros(n, bool)
    truth[3] = True
    m = fn.RankPrep(u, [np.zeros(n)], 1).metrics(truth)
    assert m["hit5"][0] == pytest.approx(k / n)
    assert m["hit1"][0] == pytest.approx(1 / n)
    assert m["mrr"][0] == pytest.approx(sum(1 / r for r in range(1, n + 1)) / n)  # H_n / n
    truth2 = np.zeros(n, bool)
    truth2[[1, 2]] = True  # 兩個正解：至少一個進前 5 的機率 = 1 − C(10,5)/C(12,5)
    from math import comb
    m2 = fn.RankPrep(u, [np.zeros(n)], 1).metrics(truth2)
    assert m2["hit5"][0] == pytest.approx(1 - comb(10, 5) / comb(12, 5))


def test_rank_metrics_units_without_candidates_or_truth_are_zero():
    u = np.array([0, 0, 2, 2])  # 單位 1 沒有候選列
    truth = np.array([True, False, False, False])
    m = fn.RankPrep(u, [np.array([2.0, 1.0, 1.0, 1.0])], 3).metrics(truth)
    assert m["hit1"].tolist() == [1.0, 0.0, 0.0] and m["cov"].tolist() == [1.0, 0.0, 0.0]
    assert fn.RankPrep(np.zeros(0, int), [np.zeros(0)], 2).metrics(np.zeros(0, bool))["hit10"].tolist() == [0.0, 0.0]


def test_capture_weights_ties_and_random_baseline():
    wkk = np.repeat([0, 1], [10, 20])
    y = np.zeros(30)
    y[[2, 15, 16]] = 1
    # 全部同分：每列權重 = frac，亂猜的捕捉率 = frac
    w = fn.capture_weights(wkk, np.zeros(30), 0.10)
    assert np.allclose(w, 0.10)
    assert (w * y).sum() / y.sum() == pytest.approx(0.10)
    # 完全排序：第 0 週取 1 列（10 × 10%）、第 1 週取 2 列
    sc = np.arange(30, dtype=float)
    w = fn.capture_weights(wkk, sc, 0.10)
    assert w[9] == 1 and w[8] == 0 and w[29] == 1 and w[28] == 1 and w[27] == 0 and w.sum() == pytest.approx(3.0)
    # 名額落在平手區段：前 2 名同分 → 各拿 0.5 個名額（期望）
    w = fn.capture_weights(np.zeros(5, int), np.array([3.0, 3.0, 3.0, 1.0, 0.0]), 0.2)  # 名額 1，3 列平手
    assert w[:3].tolist() == pytest.approx([1 / 3] * 3) and w[3:].sum() == 0
    assert fn.capture_weights(np.zeros(0, int), np.zeros(0), 0.1).size == 0


def test_capture_weights_matches_brute_force_expectation():
    rng = np.random.default_rng(3)
    g = np.repeat([0, 1, 2], [6, 5, 7])
    s = rng.integers(0, 3, len(g)).astype(float)
    y = (rng.random(len(g)) < 0.4).astype(float)
    frac = 0.3
    w = fn.capture_weights(g, s, frac)
    exp = 0.0
    for gi in range(3):
        idx = np.flatnonzero(g == gi)
        k = frac * len(idx)
        grp = {}
        for i in idx:
            grp.setdefault(s[i], []).append(i)
        used = 0.0
        for sv in sorted(grp, reverse=True):
            mem = grp[sv]
            take = min(max(k - used, 0.0), len(mem))
            exp += take / len(mem) * y[mem].sum()
            used += len(mem)
    assert (w * y).sum() == pytest.approx(exp)


def test_auc_rank_and_est_rel():
    y = np.array([0, 0, 1, 1, 0, 1])
    s = np.array([0.1, 0.4, 0.35, 0.8, 0.4, 0.4])
    pos, neg = s[y == 1], s[y == 0]
    ref = np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg])
    assert fn.auc_rank(y, s) == pytest.approx(ref)
    assert np.isnan(fn.auc_rank(np.zeros(3), np.arange(3)))
    boot = fn.fm.Boot(np.array([0, 0, 1, 1, 2, 2]), 50)
    lb = np.array([0.1, 0.1, 0.2, 0.2, 0.1, 0.1])
    e = fn.est_rel(boot, lb, 2 * lb)
    assert e.point == pytest.approx(0.5) and np.allclose(e.draws, 0.5)


# ---------------------------------------------------------------------------------------------
# 因果性：事件索引、資產彙總、候選集
# ---------------------------------------------------------------------------------------------


def test_pair_index_ignores_future_and_counts_distinct_weeks():
    cid = np.array([1, 1, 1, 1, 2])
    isin = np.array([5, 5, 5, 6, 5])
    week = np.array([3, 3, 9, 4, 1])  # 同一週兩筆 = 一個事件週
    pi = fn.PairIndex(cid, isin, week, 10, 20)
    n, last = pi.query([1, 1, 1, 2, 1], [5, 5, 5, 5, 7], [2, 3, 8, 0, 20])
    assert n.tolist() == [0, 1, 1, 0, 0] and last.tolist() == [-1, 3, 3, -1, -1]
    n, last = pi.query([1], [5], [9])
    assert n.tolist() == [2] and last.tolist() == [9]
    # 截掉第 8 週之後的事件，第 8 週以前的查詢不變
    keep = week <= 8
    pi2 = fn.PairIndex(cid[keep], isin[keep], week[keep], 10, 20)
    q = (np.array([1, 1, 2, 1]), np.array([5, 6, 5, 5]), np.array([3, 8, 8, 5]))
    assert all(np.array_equal(a, b) for a, b in zip(pi.query(*q), pi2.query(*q)))


def test_asset_tables_causal_and_opening_not_counted(world):
    ctx, _ = world
    ev = ctx.ev
    full = fn.AssetTables(ev, ctx.n_assets, ctx.W)
    t_cut = wk("2018-04-15")
    cut = fn.AssetTables(ev[ev["week"] <= t_cut], ctx.n_assets, ctx.W)
    for k in (4, 13):
        a = fn.window_all(full.cs_buy, k)[:, : t_cut + 1]
        b = fn.window_all(cut.cs_buy, k)[:, : t_cut + 1]
        assert np.array_equal(a, b)
    assert np.array_equal(fn.window_all(full.cs_any, 13)[:, : t_cut + 1], fn.window_all(cut.cs_any, 13)[:, : t_cut + 1])
    d = ctx.isins.index(D)
    assert full.cs_any[d].sum() == 0  # D 只有期初載入：不算行為交易，不會出現在任何熱門度與候選集
    assert full.first_trade[d] == fn.BIG
    a = ctx.isins.index(A)
    assert full.first_trade[a] == wk("2018-02-07")  # 不是期初那一週


def test_candidate_matrix_as_of_t_with_price(world):
    ctx, _ = world
    tabs = fn.AssetTables(ctx.ev, ctx.n_assets, ctx.W)
    cm = tabs.candidate_matrix(13, ctx.price)
    i = {x: ctx.isins.index(x) for x in (A, A2, B, F, D, G)}
    w10 = wk("2018-03-15")
    assert cm[i[F], w10] and not cm[i[F], w10 - 1]           # F 第一次被交易的那週才進候選集（不能先用未來資訊）
    assert not cm[i[D]].any()                                 # 只有期初載入
    assert cm[i[G], wk("2018-03-14")] and not cm[i[G], wk("2018-04-18")]  # G 近 13 週有交易，但報價過時之後就不是候選
    # 近 N 週沒有人交易 → 退出候選集（N = 4：B 最後一次被交易在第 27 週）
    cm4 = tabs.candidate_matrix(4, ctx.price)
    last_trade_b = wk("2018-07-11")
    assert cm4[i[B], last_trade_b] and cm4[i[B], last_trade_b + 3] and not cm4[i[B], last_trade_b + 4]
    assert cm[i[A2], wk("2018-05-02")] and cm[i[A2], wk("2018-07-04")]


def test_market_features_do_not_use_dh_customers(world):
    ctx, _ = world
    is_dh = np.zeros(len(ctx.customers), bool)
    is_dh[cid_of(ctx, "C2")] = True
    a = fn.AssetTables(ctx.ev[~is_dh[ctx.ev["cid"].to_numpy()]], ctx.n_assets, ctx.W)
    b = ctx.isins.index(B)
    assert a.cs_buy[b].max() == 0  # B 的行為買進只有 C2（DH）：非 DH 的彙總裡沒有
    # 週層級的市場欄位：把 DH 客戶的交易整個拿掉，數值不變（DH 的交易完全不進彙總）
    keep = ~(ctx.ev["cid"].to_numpy() == cid_of(ctx, "C2"))
    for c_, ch in ((1, False), (2, False), (None, True)):
        full = fn.market_series(ctx.ev, ctx.customers, is_dh, ctx.W, c_, channel=ch)
        wo = fn.market_series(ctx.ev[keep], ctx.customers, is_dh, ctx.W, c_, channel=ch)
        assert set(full) == set(wo) and all(np.allclose(full[k], wo[k]) for k in full)
        assert any(np.abs(v).sum() > 0 for v in full.values())  # 不是全零（測試才有意義）


def test_weekly_features_are_invariant_to_truncation(world):
    """截掉第 t_cut 週之後的事件，第 t_cut 週以前的市場欄位、買過幾種資產、資產熱門度與年資都不變。"""
    ctx, _ = world
    ev = ctx.ev
    t_cut = wk("2018-05-20")
    ev_cut = ev[ev["week"] <= t_cut]
    none_dh = np.zeros(len(ctx.customers), bool)
    for c_, ch in ((1, False), (2, False), (0, False), (None, True)):
        full = fn.market_series(ev, ctx.customers, none_dh, ctx.W, c_, channel=ch)
        cut = fn.market_series(ev_cut, ctx.customers, none_dh, ctx.W, c_, channel=ch)
        for k in full:
            assert np.allclose(full[k][: t_cut + 1], cut[k][: t_cut + 1], equal_nan=True), (c_, ch, k)
    buys = ev[(~ev["is_open"]) & (ev["side"] == 1)]
    d_full = fn.distinct_bought_matrix(buys, len(ctx.customers), ctx.W)
    d_cut = fn.distinct_bought_matrix(buys[buys["week"] <= t_cut], len(ctx.customers), ctx.W)
    assert np.array_equal(d_full[:, : t_cut + 1], d_cut[:, : t_cut + 1])
    m_full = fn.asset_feature_mats(fn.AssetTables(ev, ctx.n_assets, ctx.W), ctx.price, ctx.train_last_week)
    m_cut = fn.asset_feature_mats(fn.AssetTables(ev_cut, ctx.n_assets, ctx.W), ctx.price, ctx.train_last_week)
    for k in ("a_lp1", "a_lp4", "a_lp13", "a_lp52", "a_lpcum", "a_sh13", "a_lsell4", "raw_pop4", "raw_pop13", "raw_pop52", "raw_popcum", "a_ret1", "a_ret4", "a_ret13", "a_dd52", "a_vol13", "a_age"):
        assert np.allclose(m_full[k][:, : t_cut + 1], m_cut[k][:, : t_cut + 1], equal_nan=True), k


def test_unit_panel_row_alignment_is_checked(world):
    import dataclasses

    ctx, _ = world
    bad = dataclasses.replace(ctx, start=ctx.start + 1)  # 面板列位置整體偏一格：單位對到錯的客戶／週
    with pytest.raises((AssertionError, IndexError)):
        fn.P1(bad)


# ---------------------------------------------------------------------------------------------
# P2、P5：母體與目標（對獨立的暴力實作）
# ---------------------------------------------------------------------------------------------


def brute_cross_sell(ctx, tx, kind):
    """逐 (客戶, 週) 用交易表直接算：還沒碰過類別 c 的列與目標。"""
    t = tx.copy()
    t["week"] = fp.week_of(t["date"], START)
    t["open"] = t["date"] == TS("2018-01-02")
    cat = ai_frame().set_index("ISIN")["assetCategory"].map(fp.CATEGORY_CODE)
    t["cat"] = t["ISIN"].map(cat)
    out = {}
    pan = ctx.panel
    for r in pan.itertuples():
        c = ctx.customers.loc[ctx.customers["cid"] == r.cid, "customerID"].iloc[0]
        mine = t[t["customerID"] == c]
        wkv = r.week
        if kind in ("mtf", "bond", "stock"):
            cc = {"stock": 0, "mtf": 1, "bond": 2}[kind]
            touched = ((mine["cat"] == cc) & (mine["week"] <= wkv)).any()  # 任何交易（含期初載入、賣出）
            if touched:
                continue
            yv = ((mine["cat"] == cc) & (mine["transactionType"] == "Buy") & ~mine["open"] & (mine["week"] > wkv) & (mine["week"] <= wkv + 13)).any()
        else:
            beh = mine[~mine["open"]]
            if len(beh[beh["week"] <= wkv]) == 0:
                continue  # 還沒有行為交易
            if (beh[(beh["week"] <= wkv)]["channel"] == "Internet Banking").any():
                continue
            if kind == "inet" and ((mine["open"]) & (mine["channel"] == "Internet Banking")).any():
                continue
            yv = ((beh["channel"] == "Internet Banking") & (beh["week"] > wkv) & (beh["week"] <= wkv + 13)).any()
        out[(int(r.cid), int(wkv))] = bool(yv)
    return out


@pytest.mark.parametrize("kind", ["mtf", "bond", "stock", "inet", "inet_b"])
def test_cross_sell_population_and_target_match_brute_force(world, kind):
    ctx, tx = world
    ds = fn.cross_sell_dataset(ctx, kind, "test")
    ref = brute_cross_sell(ctx, tx, kind)
    got = {(int(c), int(w)): bool(y) for c, w, y, s in zip(ds["cid"], ds["week"], ds["y"], ds["split"]) if s >= 0}
    ref_ok = {}
    for (c, w), yv in ref.items():
        if fp.window_split(np.array([w + 1]), np.array([w + fn.H]), CFG, LAST_FULL)[0] >= 0:
            ref_ok[(c, w)] = yv
    assert got == ref_ok
    assert len(got) > 0
    assert set(ds["rules"]) >= set(fn.P2_RULES if kind in ("mtf", "bond", "stock") else fn.P5_RULES)


def test_opening_load_counts_as_held_not_bought(world):
    ctx, tx = world
    c3 = cid_of(ctx, "C3")
    ds = fn.cross_sell_dataset(ctx, "stock", "test")
    assert c3 not in set(ds["cid"].tolist())  # C3 期初持有 D（股票）：股票從未碰過的母體不含他
    ds_b = fn.cross_sell_dataset(ctx, "bond", "test")
    assert cid_of(ctx, "C4") not in set(ds_b["cid"].tolist())  # C4 期初持有債券
    assert c3 in set(ds_b["cid"].tolist())
    # 期初載入不算行為買進：C3 沒有行為交易 → 不在 P5 母體
    assert c3 not in set(fn.cross_sell_dataset(ctx, "inet", "test")["cid"].tolist())
    # C4 期初載入走網銀：主要母體排除、敏感度母體含
    c4 = cid_of(ctx, "C4")
    assert c4 not in set(fn.cross_sell_dataset(ctx, "inet", "test")["cid"].tolist())
    assert c4 in set(fn.cross_sell_dataset(ctx, "inet_b", "test")["cid"].tolist())


def test_val_stage_never_contains_test_rows(world):
    ctx, _ = world
    for kind in ("mtf", "bond", "inet"):
        ds = fn.cross_sell_dataset(ctx, kind, "val")
        assert not (ds["split"] == 2).any()
        assert (ds["split"] >= 0).all()
    ds_t = fn.cross_sell_dataset(ctx, "mtf", "test")
    # run_binary 在驗證階段若收到含測試列的資料就會斷言失敗
    bad = dict(ds_t)
    bad["split"] = ds_t["split"].copy()
    bad["split"][0] = 2
    with pytest.raises(AssertionError):
        fn.run_binary(bad, "val", 10, "x", None)


def test_main_refuses_test_stage_without_locked(monkeypatch):
    monkeypatch.setattr(fn, "LOCKED", {})
    monkeypatch.setattr(sys, "argv", ["far_next.py", "--stage", "test"])
    with pytest.raises(SystemExit):
        fn.main()
    monkeypatch.setattr(sys, "argv", ["far_next.py", "--smoke-report", "--stage", "test"])
    with pytest.raises(SystemExit):
        fn.main()


# ---------------------------------------------------------------------------------------------
# P1：單位、已知／新、特徵的因果性
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def p1(world):
    return fn.P1(world[0])


def test_p1_units_and_known_flags(world, p1):
    ctx, _ = world
    c1, c2, c5 = (cid_of(ctx, c) for c in ("C1", "C2", "C5"))
    units = set(zip(p1.u_cid.tolist(), p1.u_t.tolist()))
    assert (c2, wk("2018-04-04") - 1) not in units   # 進入週當週的買進：面板在原點週沒有這位客戶的列 → 不算單位
    assert (c5, wk("2018-03-07") - 1) not in units
    assert (c1, wk("2018-02-07") - 1) in units and (c2, wk("2018-06-13") - 1) in units
    assert p1.n_units == len(units)

    def truth_of(cid, week, isin):
        u = np.flatnonzero((p1.u_cid == cid) & (p1.u_t == week - 1))[0]
        sel = (p1.tr_u == u) & (p1.tr_a == ctx.isins.index(isin))
        assert sel.sum() == 1
        return bool(p1.tr_known[sel][0])

    assert truth_of(c1, wk("2018-02-07"), A) is True            # 期初載入持有 A：重買舊的
    assert truth_of(c1, wk("2018-03-15"), F) is False           # 第一次買基金：新的
    assert truth_of(c1, wk("2018-05-02"), A2) is False          # 新的
    assert truth_of(c2, wk("2018-07-11"), B) is True            # 重買
    assert truth_of(c5, wk("2018-08-08"), A) is True            # C5 買過 A（也賣過）
    assert p1.n_old.sum() + p1.n_new.sum() >= len(p1.tr_u) / 2


def test_p1_features_causal_and_opening_semantics(world, p1):
    ctx, _ = world
    c1 = cid_of(ctx, "C1")
    u_w5 = np.flatnonzero((p1.u_cid == c1) & (p1.u_t == wk("2018-02-07") - 1))[0]
    a = np.array([ctx.isins.index(A)])
    f = p1.features(np.array([u_w5]), np.array([0]), a)
    # 第 4 週（買進前一週）：A 只有期初持有——已知、持有，但行為買進次數 0
    assert f["p_known"][0] == 1 and f["p_held"][0] == 1 and f["p_lnbuy"][0] == 0 and np.isnan(f["p_wsl_buy"][0])
    # 第 t 週特徵不含第 t+1 週的買進（第 5 週那一筆）
    u_w10 = np.flatnonzero((p1.u_cid == c1) & (p1.u_t == wk("2018-03-15") - 1))[0]
    f2 = p1.features(np.array([u_w10]), np.array([0]), a)
    assert f2["p_lnbuy"][0] == pytest.approx(np.log1p(1)) and f2["p_wsl_buy"][0] == (wk("2018-03-15") - 1) - wk("2018-02-07")
    # 熱門度：第 4 週時 A 還沒有任何行為買進
    assert f["raw_popcum"][0] == 0 and f2["raw_popcum"][0] >= 1
    # 全部 P1_FEATURES 都有，且沒有禁用欄位
    full = p1.features(np.array([u_w10]), np.array([0]), a)
    assert set(fn.P1_FEATURES) <= set(full)
    assert not any(c in fn.FORBIDDEN_COLUMNS for c in fn.P1_FEATURES)


def test_p1_evaluate_runs_and_rebuy_rule_wins_on_old(world, p1):
    uidx = np.flatnonzero(p1.u_split >= 0)
    res = p1.evaluate(uidx, 52, fn.P1_RULES, {})
    assert set(res) == {"random", *fn.P1_RULES}
    for name, groups in res.items():
        for g, d in groups.items():
            for k in ("hit1", "hit5", "hit10", "mrr", "cov"):
                assert (d[k] >= 0).all() and (d[k] <= 1 + 1e-9).all(), (name, g, k)
            assert (d["hit1"] <= d["hit5"] + 1e-9).all() and (d["hit5"] <= d["hit10"] + 1e-9).all()
    mem = fn.group_members(p1, uidx)
    assert mem["old"].sum() > 0 and mem["new"].sum() > 0
    # 在世界很小（候選 ≤ 10 檔）時 hit@10 都接近 1；重點是：新群的候選排除了已知資產 → coverage 不超過全部候選
    assert (res["pop13"]["new"]["cov"][mem["new"]] <= 1).all()
    for g in ("all", "old", "new"):
        assert res["random"][g]["hit10"][mem[g]].mean() <= res["rebuy_rec_pop4"][g]["hit10"][mem[g]].mean() + 1e-9


def test_p1_rule_keys_lexicographic(world, p1):
    f = {"p_known": np.array([1.0, 1.0, 0.0, 1.0]), "p_wsl_buy": np.array([5.0, 2.0, np.nan, np.nan]), "p_lnbuy": np.array([1.0, 1.0, 0.0, 0.0]),
         "raw_pop4": np.array([0.0, 0.0, 9.0, 0.0]), "raw_pop13": np.zeros(4), "raw_popcum": np.zeros(4), "raw_pop52": np.zeros(4), "raw_pop_train": np.zeros(4)}
    keys = p1.rule_keys("rebuy_rec_pop4", f)
    order = np.lexsort(tuple(-k for k in reversed(keys)))
    assert order.tolist() == [1, 0, 3, 2]  # 已知先；近的先；持有但沒買過的最後；未知的（熱門度 9）排在已知之後
    keys = p1.rule_keys("rebuy_cnt_pop4", f)
    assert keys[1].tolist() == [1.0, 1.0, 0.0, 0.0]
    with pytest.raises(ValueError):
        p1.rule_keys("nonsense", f)


def test_choose_n_prefers_smaller_within_tolerance():
    assert fn.choose_n({13: 0.6000, 26: 0.6010, 52: 0.6015, 104: 0.6012}) == 13
    assert fn.choose_n({13: 0.58, 26: 0.60, 52: 0.6015, 104: 0.6012}) == 26


# ---------------------------------------------------------------------------------------------
# 禁用資料
# ---------------------------------------------------------------------------------------------


def test_no_forbidden_columns_and_no_limit_prices_reader():
    for cols in (fn.BEH, fn.KYC, fn.P1_FEATURES):
        assert not any(c in fn.FORBIDDEN_COLUMNS for c in cols)
    src = Path(fn.__file__).read_text(encoding="utf-8")
    assert "read_csv" not in src  # 原始檔只經 far_panel.load_raw（transactions、asset_information、close_prices、customer_information）讀
    import inspect
    assert "limit_prices" not in inspect.getsource(fp.load_raw)


def test_asset_attributes_are_static_codes(world):
    ctx, _ = world
    assert ctx.sub_of.shape == (ctx.n_assets,) and ctx.sector_of.shape == (ctx.n_assets,)
    a, a2 = ctx.isins.index(A), ctx.isins.index(A2)
    assert ctx.sector_of[a] != ctx.sector_of[a2]  # Energy vs Technology


def test_p1_evaluate_matches_independent_brute_force(world, p1):
    """pop4 規則：用交易表與價格直接算候選集、分數、正解，再用窮舉平手的指標對照 P1.evaluate。"""
    ctx, tx = world
    n_back = 13
    t_ = tx.copy()
    t_["week"] = fp.week_of(t_["date"], START)
    t_["open"] = t_["date"] == TS("2018-01-02")
    beh = t_[~t_["open"] & (t_["week"] <= ctx.L)]
    isin_idx = {x: ctx.isins.index(x) for x in t_["ISIN"].unique()}
    uidx = np.flatnonzero(p1.u_split >= 0)
    res = p1.evaluate(uidx, n_back, ["pop4"], {})
    for j, u in enumerate(uidx):
        cid, t = int(p1.u_cid[u]), int(p1.u_t[u])
        cname = ctx.customers.loc[ctx.customers["cid"] == cid, "customerID"].iloc[0]
        cands, scores = [], []
        for isin in isin_idx:
            recent = beh[(beh["ISIN"] == isin) & (beh["week"] > t - n_back) & (beh["week"] <= t)]
            if len(recent) == 0 or not np.isfinite(ctx.price[isin_idx[isin], t]):
                continue
            buyers = beh[(beh["ISIN"] == isin) & (beh["transactionType"] == "Buy") & (beh["week"] > t - 4) & (beh["week"] <= t)].drop_duplicates(["customerID", "week"])
            cands.append(isin)
            scores.append(float(len(buyers)))
        truth_isins = set(beh[(beh["customerID"] == cname) & (beh["transactionType"] == "Buy") & (beh["week"] == t + 1)]["ISIN"])
        touched = set(t_[(t_["customerID"] == cname) & (t_["week"] <= t)]["ISIN"])
        # all 群
        truth = np.array([c in truth_isins for c in cands])
        if len(cands):
            ref = brute_rank_metrics(np.array(scores), truth) if truth.any() else {"hit1": 0, "hit5": 0, "hit10": 0, "mrr": 0}
        else:
            ref = {"hit1": 0, "hit5": 0, "hit10": 0, "mrr": 0}
        for k in ("hit1", "hit5", "hit10", "mrr"):
            assert res["pop4"]["all"][k][j] == pytest.approx(ref[k], abs=1e-9), (u, k)
        # new 群：已碰過的資產不在候選裡，正解限新的
        keep = [i for i, c in enumerate(cands) if c not in touched]
        truth_new = np.array([cands[i] in truth_isins for i in keep])
        sc_new = np.array([scores[i] for i in keep])
        ref = brute_rank_metrics(sc_new, truth_new) if len(keep) and truth_new.any() else {"hit1": 0, "hit5": 0, "hit10": 0, "mrr": 0}
        for k in ("hit1", "hit5", "hit10", "mrr"):
            assert res["pop4"]["new"][k][j] == pytest.approx(ref[k], abs=1e-9), (u, k, "new")

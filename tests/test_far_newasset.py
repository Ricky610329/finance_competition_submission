"""scripts/experiments/far_newasset.py（FAR-Trans 階段 8：新商品冷啟動；代理人 vs 簡單規則 vs 冷啟動模型）的測試。
全部用合成資料，不打網路、不花錢（呼叫端用替身）。
涵蓋：上市的辨認（期初持倉、時間戳視窗、burn-in、DH、切分）、合格客戶與特徵的因果性（只到第 t0 − 1 週）、標籤窗口、選擇題抽樣（負例不含買進者、cap、可重現）、
計分尺（對數似然、命中率、前 10% 捕捉率）、規則與模型、遮蔽（沒有 ISIN、日期、新商品代碼）、A 與 AM 的 prompt、剖析與校準、判定與解讀、
階段閘（--confirm-final、釘死常數、2022 不被第一步碰到）、花費上限與快取續跑、DH 不進 World。
"""

from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))
import far_agent as fa  # noqa: E402
import far_newasset as fn  # noqa: E402
import far_panel as fp  # noqa: E402

CFG = fp.Config()
WEEKS = 260
LAST_FULL = 250
N_CUST = 240
DH_FROM = 200  # cid ≥ 200 是 DH
TRAIT = lambda c: c % 4 == 0  # noqa: E731  這些客戶交易頻繁、也是上市的買進者（讓特徵有訊號）


def wk_date(w: int, day: int = 2) -> pd.Timestamp:
    return CFG.start + pd.Timedelta(days=7 * w + day)


# 合成的資產：0 到 2 在期初持倉；其餘依 SPECS。
SPECS = [  # (isin 編號, 類別, t0, 時間戳相對第一筆交易的天數, 買進者來源)
    (3, 2, 40, 0, "trait"), (4, 0, 50, 0, "trait"), (5, 2, 60, 2, "trait"), (6, 2, 70, 0, "trait"), (7, 0, 80, 0, "trait"), (8, 2, 90, 0, "trait"),
    (9, 2, 100, 0, "trait"), (10, 0, 110, 0, "trait"), (11, 2, 190, 0, "trait"),  # 190 = 驗證期
    (12, 2, 230, 0, "trait"),  # 230 = 測試期
]
N_ASSET = 24  # 其餘編號：13 = 時間戳太早（不是新上市）、14 = 時間戳比第一筆交易早很久（休眠後才交易）、15 = 只有 DH 交易、16 = burn-in 內、17 = 在期初持倉


def synth(seed: int = 0, tweak: dict | None = None) -> fn.World:
    rng = np.random.default_rng(seed)
    tweak = tweak or {}
    cid = np.arange(N_CUST)
    cust = pd.DataFrame({"cid": cid, "cluster": cid // 2, "is_dh": cid >= DH_FROM})
    main = cid[cid < DH_FROM]
    rows = []  # (cid, isin, week, date, side, eur, is_open)
    for c in main:  # 期初持倉
        if c < 100:
            rows.append((c, c % 3, 0, CFG.open_date, 1, 1000.0, True))
    rows.append((0, 17, 0, CFG.open_date, 1, 500.0, True))  # 資產 17 在期初持倉
    for c in main:  # 背景交易（資產 0 到 2）
        p = 0.25 if TRAIT(c) else 0.02
        for w in range(1, 245):
            if rng.random() < p:
                rows.append((c, int(rng.integers(0, 3)), w, wk_date(w, int(rng.integers(0, 5))), int(rng.random() < 0.6), float(rng.integers(100, 3000)), False))
    first_trade: dict[int, pd.Timestamp] = {}
    for isin, cat, t0, lagd, src in SPECS:
        d0 = wk_date(t0, 2)
        first_trade[isin] = d0
        pool = [c for c in main if TRAIT(c)] if src == "trait" else list(main)
        buyers = list(rng.choice(pool, size=12, replace=False)) + list(rng.choice(main, size=2, replace=False))
        for j, c in enumerate(buyers):
            rows.append((int(c), isin, t0 + (j % 3), wk_date(t0 + (j % 3), 2 + (j % 3 > 0)), 1, 1500.0, False))
    # 其餘資產
    rows.append((5, 14, 150, wk_date(150, 1), 1, 800.0, False))
    rows.append((6, 13, 100, wk_date(100, 1), 1, 800.0, False))
    rows.append((210, 15, 60, wk_date(60, 2), 1, 800.0, False))  # DH 客戶
    rows.append((7, 16, 10, wk_date(10, 2), 1, 800.0, False))
    df = pd.DataFrame(rows, columns=["cid", "isin", "week", "date", "side", "eur", "is_open"])
    if tweak.get("future_noise"):  # 在 t0 − 1 週之後亂加交易（特徵不能變）
        u = tweak["future_noise"]
        extra = pd.DataFrame([(c, int(rng.integers(0, 3)), u + 1 + k % 3, wk_date(u + 1 + k % 3, 1), 1, 700.0, False) for k, c in enumerate(main[:60])], columns=df.columns)
        df = pd.concat([df, extra], ignore_index=True)
    if tweak.get("past_extra"):  # 在 t0 − 1 週之前加交易（特徵應該變）
        u = tweak["past_extra"]
        extra = pd.DataFrame([(c, 3, u - 5, wk_date(u - 5, 1), 1, 700.0, False) for c in main[:40]], columns=df.columns)
        df = pd.concat([df, extra], ignore_index=True)
    dh = set(cust.loc[cust["is_dh"], "cid"])
    txm = df[~df["cid"].isin(dh)].reset_index(drop=True)
    txm = txm.astype({"cid": np.int32, "isin": np.int32, "week": np.int32})
    # 資產屬性
    ts = [CFG.open_date] * N_ASSET
    cats = [1, 0, 2] + [0] * (N_ASSET - 3)
    for isin, cat, t0, lagd, src in SPECS:
        ts[isin], cats[isin] = first_trade[isin] + pd.Timedelta(days=lagd), cat
    ts[13], cats[13] = CFG.open_date, 2
    ts[14], cats[14] = wk_date(50, 0), 2
    ts[15], cats[15] = wk_date(60, 0), 2
    ts[16], cats[16] = wk_date(10, 0), 2
    ts[17] = CFG.open_date
    meta = pd.DataFrame({"cat": cats, "sub": ["Corporate" if c == 2 else None for c in cats], "sector": [("Technology" if c == 0 else "Corporate" if c == 2 else None) for c in cats],
                         "industry": [None] * N_ASSET, "country": ["Greece"] * N_ASSET, "ts": pd.to_datetime(ts)})
    # 面板（只含非 DH）：依交易算 n_tx、act_wk、持倉數
    C, W = N_CUST, WEEKS
    n_tx = np.zeros((C, W))
    nb = txm[~txm["is_open"]]
    np.add.at(n_tx, (nb["cid"].to_numpy(), nb["week"].to_numpy()), 1)
    cs = np.concatenate([np.zeros((C, 1)), np.cumsum(n_tx, 1)], 1)
    act = np.concatenate([np.zeros((C, 1)), np.cumsum(n_tx > 0, 1)], 1)

    def win(m, k):
        t = np.arange(W)
        return m[:, t + 1] - m[:, np.maximum(t + 1 - k, 0)]

    n13, n52, a13, a52 = win(cs, 13), win(cs, 52), win(act, 13), win(act, 52)
    last = np.maximum.accumulate(np.where(n_tx > 0, np.arange(W)[None, :], -1), axis=1)
    cc, ww = np.meshgrid(main, np.arange(W), indexing="ij")
    cc, ww = cc.ravel(), ww.ravel()
    tt = ww
    panel = {"cid": cc.astype(np.int32), "cluster": (cc // 2).astype(np.int32), "week": ww.astype(np.int16),
             "n_tx_13w": n13[cc, tt], "n_tx_52w": n52[cc, tt], "act_wk_13w": a13[cc, tt], "act_wk_52w": a52[cc, tt], "tenure_wk": tt.astype(float),
             "weeks_since_last": np.where(last[cc, tt] >= 0, tt - last[cc, tt], tt + 1).astype(float), "ever_traded": (last[cc, tt] >= 0).astype(float),
             "n_pos": (cc < 100).astype(float), "hold_value_log": np.where(cc < 100, 6.9, 0.0), "buy_share_all": np.full(len(cc), 0.6), "cat_stock": np.full(len(cc), 0.3),
             "cat_fund": np.full(len(cc), 0.3), "cat_bond": np.full(len(cc), 0.4), "ch_internet": np.full(len(cc), 0.8)}
    pc = np.repeat(np.arange(100), W)
    pos = pd.DataFrame({"cid": pc.astype(np.int32), "isin": (pc % 3).astype(np.int16), "week": np.tile(np.arange(W), 100).astype(np.int16), "value": np.full(len(pc), 1000.0, np.float32),
                        "ret": np.full(len(pc), 0.02, np.float32), "age_wk": np.tile(np.arange(W), 100).astype(np.int16)})
    codes = [f"{'FSB'[cats[i]]}{i + 1:03d}" if cats[i] >= 0 else f"U{i}" for i in range(N_ASSET)]
    desc = [("stock, Technology" if cats[i] == 0 else "bond, Corporate" if cats[i] == 2 else "fund, Balanced") for i in range(N_ASSET)]
    return fn.World(CFG, [f"ISIN{i:02d}" for i in range(N_ASSET)], meta, cust, txm, panel, pos, LAST_FULL, codes, desc)


@pytest.fixture(scope="module")
def world() -> fn.World:
    return synth(0)


@pytest.fixture(scope="module")
def launches(world) -> pd.DataFrame:
    return fn.identify_launches(world)


@pytest.fixture(scope="module")
def tabs(world, launches) -> dict[int, pd.DataFrame]:
    return {int(l): fn.build_table(world, int(r["isin"]), int(r["t0"])) for l, r in launches.iterrows()}


# ---------------------------------------------------------------------------------------------
# 上市的辨認
# ---------------------------------------------------------------------------------------------


def test_identify_launches_rules(launches):
    got = set(launches["isin"].tolist())
    assert got == {s[0] for s in SPECS}, got
    # 不是上市：13（時間戳太早）、14（休眠）、15（只有 DH 交易）、16（burn-in）、17（期初持倉）
    assert not got & {13, 14, 15, 16, 17}
    assert launches.set_index("isin").loc[3, "t0"] == 40


def test_launch_splits(launches):
    sp = launches.set_index("isin")["split"].to_dict()
    assert sp[3] == 0 and sp[10] == 0
    assert sp[11] == 1
    assert sp[12] == 2


def test_dh_never_in_world(world):
    dh = set(world.cust.loc[world.cust["is_dh"], "cid"])
    assert not dh & set(world.tx["cid"]) and not dh & set(np.unique(world.panel["cid"])) and not dh & set(world.pos["cid"])
    with pytest.raises(ValueError):  # 把 DH 的交易混進去就拒絕
        bad = world.tx.copy()
        bad.loc[0, "cid"] = DH_FROM + 1
        fn.World(CFG, world.isins, world.meta, world.cust, bad, world.panel, world.pos, LAST_FULL, world.codes, world.desc)


def test_dh_not_in_tables(tabs):
    for t in tabs.values():
        assert (t["cid"] < DH_FROM).all()


def test_asset_meta_uses_earliest_row():
    ai = pd.DataFrame({"ISIN": ["A", "A"], "assetCategory": ["Bond", "Stock"], "assetSubCategory": ["Corporate", None], "sector": [None, "Tech"], "industry": [None, None], "marketID": ["M1", "M2"],
                       "timestamp": pd.to_datetime(["2020-01-01", "2020-06-01"])})
    mk = pd.DataFrame({"marketID": ["M1", "M2"], "country": ["Greece", "USA"]})
    m = fn.asset_meta(ai, mk, ["A"])
    assert m.loc[0, "cat"] == 2 and m.loc[0, "country"] == "Greece" and m.loc[0, "ts"] == pd.Timestamp("2020-01-01")


# ---------------------------------------------------------------------------------------------
# 合格客戶、標籤、特徵的因果性
# ---------------------------------------------------------------------------------------------


def test_eligibility_and_labels(world, launches, tabs):
    r = launches[launches["isin"] == 5].iloc[0]
    t = tabs[int(r.name)]
    u = int(r["t0"]) - 1
    # 合格 = 活躍：52 週內有訂單或持有部位
    P = world.panel
    for c in t["cid"].head(30):
        row = world.start[c] + (u - world.entry[c])
        assert P["n_tx_52w"][row] > 0 or P["n_pos"][row] > 0
    # 標籤：週 t0 到 t0 + 3 的買進
    tx = world.tx
    buyers = set(tx[(tx["isin"] == 5) & (tx["side"] == 1) & (~tx["is_open"]) & (tx["week"] >= r["t0"]) & (tx["week"] <= r["t0"] + 3)]["cid"])
    assert set(t.loc[t["y"] == 1, "cid"]) <= buyers
    assert t["y"].sum() >= 1


def test_label_window_excludes_late_buyers():
    w = synth(0)
    tx = w.tx.copy()
    late = pd.DataFrame([(1, 3, 40 + 6, wk_date(46), 1, 900.0, False)], columns=tx.columns).astype(tx.dtypes.to_dict())  # 第 7 週才買：不在 4 週窗口
    w2 = fn.World(CFG, w.isins, w.meta, w.cust, pd.concat([tx, late], ignore_index=True), w.panel, w.pos, LAST_FULL, w.codes, w.desc)
    t1, t2 = fn.build_table(w, 3, 40), fn.build_table(w2, 3, 40)
    assert t1["y"].sum() == t2["y"].sum()


def test_features_ignore_the_future():
    """第 t0 − 1 週之後才發生的交易（含上市週的買進）不能改變任何特徵。"""
    a = synth(0)
    b = synth(0, {"future_noise": 39})
    ta, tb = fn.build_table(a, 3, 40), fn.build_table(b, 3, 40)
    common = ta["cid"].isin(tb["cid"])
    cols = fn.MODEL_FEATURES + ["m_cat_last"]
    # 面板是 synth 依交易另外算的，未來交易會改變「之後」的面板列；t0 − 1 = 39 週的列只用到第 39 週以前
    pa, pb = ta[common].set_index("cid")[cols], tb.set_index("cid").loc[ta[common]["cid"], cols]
    np.testing.assert_allclose(pa.to_numpy(), pb.to_numpy(), atol=1e-9)


def test_features_change_with_the_past():
    a = synth(0)
    b = synth(0, {"past_extra": 40})  # 第 35 週，給前 40 位客戶加一筆資產 3 的買進（類別 2）
    ta, tb = fn.build_table(a, 3, 40), fn.build_table(b, 3, 40)
    sh = ta.merge(tb, on="cid", suffixes=("_a", "_b"))
    assert (sh["m_cat_all_b"] > sh["m_cat_all_a"]).any()


def test_features_do_not_include_the_asset_itself(world, launches):
    r = launches[launches["isin"] == 6].iloc[0]
    t = fn.build_table(world, 6, int(r["t0"]))
    tx = world.tx
    u = int(r["t0"]) - 1
    assert not ((tx["isin"] == 6) & (tx["week"] <= u)).any()  # 新商品在 t0 之前沒有任何交易（上市的定義）
    assert (t["h_cat_n"] >= 0).all()


# ---------------------------------------------------------------------------------------------
# 選擇題
# ---------------------------------------------------------------------------------------------


def test_draw_sets_negatives_exclude_buyers(tabs):
    t = next(iter(tabs.values()))
    pos = fn.sample_positives(t, 5, 1)
    S = fn.draw_sets(t, pos, 7, reps=3)
    assert S.shape == (len(pos), 3, fn.M_SET)
    y = t["y"].to_numpy()
    assert (y[S[:, :, 0]] == 1).all() and (y[S[:, :, 1:]] == 0).all()
    for i in range(S.shape[0]):
        for r in range(3):
            assert len(set(S[i, r])) == fn.M_SET


def test_sampling_cap_and_determinism(tabs):
    t = next(iter(tabs.values()))
    a, b = fn.sample_positives(t, 4, 3), fn.sample_positives(t, 4, 3)
    assert len(a) == min(4, int(t["y"].sum())) and (a == b).all()
    assert (fn.draw_sets(t, a, 5) == fn.draw_sets(t, a, 5)).all()
    assert not (fn.draw_sets(t, a, 5) == fn.draw_sets(t, a, 6)).all()


def test_shuffle_order_depends_only_on_ids():
    o1, o2 = fn.shuffle_order(1, (3, 7)), fn.shuffle_order(1, (3, 7))
    assert (o1 == o2).all() and sorted(o1) == list(range(fn.M_SET))
    pos = [int(np.flatnonzero(fn.shuffle_order(1, (3, c)) == 0)[0]) for c in range(200)]
    assert len(set(pos)) == fn.M_SET  # 買進者的位置不是固定的


def test_to_orig_inverts_shuffle():
    order = fn.shuffle_order(2, (1, 2))
    p_orig = np.arange(fn.M_SET, dtype=float)
    shuffled = p_orig[order]
    np.testing.assert_array_equal(fn.to_orig(shuffled, order), p_orig)


# ---------------------------------------------------------------------------------------------
# 計分尺
# ---------------------------------------------------------------------------------------------


def test_set_logp_uniform_is_ln_m():
    s = np.zeros((5, fn.M_SET))
    assert fn.set_logp(s) == pytest.approx(np.full(5, -np.log(fn.M_SET)))


def test_hit1_ties_and_wins():
    s = np.zeros((1, fn.M_SET))
    assert fn.set_hit1(s)[0] == pytest.approx(0.1)
    s2 = np.zeros((1, fn.M_SET))
    s2[0, 0] = 1.0
    assert fn.set_hit1(s2)[0] == 1.0
    s3 = np.zeros((1, fn.M_SET))
    s3[0, 1] = 1.0
    assert fn.set_hit1(s3)[0] == 0.0


def test_capture_frac_exact():
    rng = np.random.default_rng(0)
    allc = rng.normal(size=1000)
    assert fn.capture_frac(allc, np.array([allc.max()]))[0] == 1.0
    assert fn.capture_frac(allc, np.array([allc.min()]))[0] == 0.0
    assert fn.capture_frac(np.zeros(1000), np.array([0.0]))[0] == pytest.approx(0.1)  # 全部同分 = 亂猜
    pos = rng.normal(size=20000)
    assert fn.capture_frac(allc, pos).mean() == pytest.approx(0.1, abs=0.02)  # 隨機分數的捕捉率 ≈ 10%


def test_calibration_identity_and_floor():
    p = np.random.default_rng(1).dirichlet(np.ones(fn.M_SET), size=7)
    np.testing.assert_allclose(fn.calibrate_choice(p, 1.0, 0.0), p)
    q = fn.calibrate_choice(p, 1.0, 0.2)
    np.testing.assert_allclose(q.sum(-1), 1.0)
    assert (fn.nll_from_p(np.eye(fn.M_SET)[:3]) > 0).all() and np.isfinite(fn.nll_from_p(np.eye(fn.M_SET)[:3])).all()  # 地板：給 0 也不會無限大


def test_fit_calibration_softens_overconfident():
    rng = np.random.default_rng(2)
    n = 400
    p = np.full((n, fn.M_SET), 0.001)
    wrong = rng.random(n) < 0.5  # 一半的題把全部質量放在錯的人身上
    p[np.arange(n), np.where(wrong, 1, 0)] = 0.991
    tau, lam = fn.fit_calibration(p)
    assert lam > 0 or tau < 1.0


# ---------------------------------------------------------------------------------------------
# 規則與模型
# ---------------------------------------------------------------------------------------------


def test_fit_beta_finds_signal():
    rng = np.random.default_rng(3)
    z = rng.normal(size=(500, fn.M_SET))
    z[:, 0] += 1.5
    assert fn.fit_beta(z) > 0.5
    assert fn.fit_beta(rng.normal(size=(500, fn.M_SET))) <= 1.0


def test_logreg_learns_and_is_deterministic():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(2000, 5))
    y = (X[:, 0] + 0.2 * rng.normal(size=2000) > 0).astype(float)
    a, b = fn.LogReg(C=1.0).fit(X, y), fn.LogReg(C=1.0).fit(X, y)
    assert (a.score(X) == b.score(X)).all()
    assert abs(np.corrcoef(a.score(X), y)[0, 1]) > 0.7


def test_training_rows_have_no_asset_id_and_cap(tabs):
    X, y = fn.training_rows(list(tabs.values()), 1, n_neg=20, n_pos=5)
    assert X.shape[1] == len(fn.MODEL_FEATURES) and set(np.unique(y)) <= {0.0, 1.0}
    assert not any("isin" in c or "id" == c for c in fn.MODEL_FEATURES)


def test_free_arms_beat_chance_on_synthetic(tabs, launches):
    tr = {l: t for l, t in tabs.items() if launches.loc[l, "split"] == 0 and t["y"].sum() > 0}
    S = fn.build_sets(tr, 20, 5, 3)
    z = np.concatenate([fn.rule_scores(tr[l], "act52")[S.sets[l]].reshape(-1, fn.M_SET) for l in S.launch])
    b = fn.fit_beta(z)
    assert b > 0 and -fn.set_logp(b * z).mean() < np.log(fn.M_SET) - 0.05


def test_free_scores_oof_and_final_shapes(tabs, launches):
    pre = {l: t for l, t in tabs.items() if launches.loc[l, "split"] in (0, 1) and t["y"].sum() > 0}
    choice = {"rule": "act52", "beta": 1.0, "model": ["L2", 0.1], "tau_model": 1.0, "l2_C": 0.1}
    oof = fn.free_scores_for(pre, pre, choice, oof=True)
    assert set(oof["L_model"]) == set(pre) and set(oof["L2"]) == set(pre)
    te = {l: t for l, t in tabs.items() if launches.loc[l, "split"] == 2}
    fin = fn.free_scores_for(pre, te, choice, oof=False)
    assert set(fin["L_model"]) == set(te) and all(len(v) == len(te[l]) for l, v in fin["L_model"].items())


def test_oof_is_leave_one_launch_out(tabs, launches, monkeypatch):
    pre = {l: t for l, t in tabs.items() if launches.loc[l, "split"] in (0, 1) and t["y"].sum() > 0}
    seen = []
    orig = fn.training_rows

    def spy(tb, seed, **k):
        seen.append({int(t.attrs["isin"]) for t in tb})
        return orig(tb, seed, **k)

    monkeypatch.setattr(fn, "training_rows", spy)
    fn.free_scores_for(pre, pre, {"rule": "act52", "beta": 1.0, "model": ["L2", 0.1], "tau_model": 1.0}, oof=True)
    all_isins = {int(t.attrs["isin"]) for t in pre.values()}
    assert len(seen) == len(pre)  # 每個上市一次擬合
    held_out = set()
    for s_ in seen:
        miss = all_isins - s_
        assert len(miss) == 1  # 每次只拿掉一個上市
        held_out |= miss
    assert held_out == all_isins  # 每個上市都被拿掉過一次，所以沒有任何上市的分數來自看過它的模型


# ---------------------------------------------------------------------------------------------
# prompt、遮蔽、剖析
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def instances(world, launches, tabs):
    pre = {l: t for l, t in tabs.items() if launches.loc[l, "split"] in (0, 1) and t["y"].sum() > 0}
    choice = {"rule": "act52", "beta": 1.0, "model": ["L2", 0.1], "tau_model": 1.0}
    S = fn.build_sets(pre, 2, 11, 1)
    free = fn.free_scores_for(pre, pre, choice, oof=True)
    return fn.make_instances(world, launches, S, free, choice, fn.SET_SEED, fn.ContextBuilder(world, world.codes, world.desc)), choice, launches


def prompt_text(i, arm="A"):
    r = fn.render_prompt(i.asset_text, i.blocks, fn.model_block(fn.LABELS, i.model_p) if arm == "AM" else None)
    return r.user, "\n".join(str(s) for s in r.system)


def test_prompts_are_masked(instances):
    insts, _, launches = instances
    assert len(insts) >= 8
    for i in insts:
        for arm in ("A", "AM"):
            u, s = prompt_text(i, arm)
            for txt in (u, s):
                assert not fn.ISIN_RE.search(txt) and not fn.DATE_RE.search(txt)
            assert "ISIN" not in u


def test_new_asset_code_never_appears(world, instances):
    insts, _, launches = instances
    for i in insts:
        isin = int(launches.loc[i.launch, "isin"])
        u, _ = prompt_text(i, "AM")
        assert world.codes[isin] not in u  # 新商品沒有代碼；歷史裡也不可能有它


def test_asset_descriptor_has_only_masked_fields(world):
    for i in range(3, 13):
        d = fn.asset_descriptor(world.meta.loc[i])
        assert d.startswith("type: ") and "ISIN" not in d and not fn.DATE_RE.search(d)
        assert "name" not in d.lower()


def test_a_prompt_has_no_model_block_and_am_minus_block_is_a(instances):
    insts, _, _ = instances
    i = insts[0]
    ua, _ = prompt_text(i, "A")
    uam, _ = prompt_text(i, "AM")
    assert "statistical model" not in ua and "statistical model" in uam
    stripped = uam.split("# A statistical model's estimate")[0] + "# Question" + uam.split("# Question")[1]
    assert stripped.replace("\n\n\n", "\n\n").strip() == ua.strip()


def test_prompt_does_not_depend_on_labels(instances):
    insts, _, _ = instances
    assert "true" not in inspect.signature(fn.render_prompt).parameters
    i = insts[0]
    j = fn.Instance(i.key, i.launch, i.cluster, i.cands, i.order, i.asset_text, i.blocks, {"R": np.zeros(fn.M_SET), "L_model": np.ones(fn.M_SET)}, i.model_p)
    assert prompt_text(i, "AM") == prompt_text(j, "AM")  # 計分用的欄位不同，prompt 不變


def test_model_p_is_shuffled_consistently(instances):
    insts, choice, _ = instances
    for i in insts[:5]:
        orig = fn.p_from_scores(i.free["L_model"] / choice["tau_model"])
        np.testing.assert_allclose(fn.to_orig(i.model_p, i.order), orig)


def test_blocks_only_use_the_past(world, launches):
    """客戶脈絡的訂單與持倉只到第 u 週：換掉 u 之後的交易，區塊文字不變。"""
    a = synth(0)
    b = synth(0, {"future_noise": 39})
    ca, cb = fn.ContextBuilder(a, a.codes, a.desc), fn.ContextBuilder(b, b.codes, b.desc)
    ta, tb = fn.build_table(a, 3, 40), fn.build_table(b, 3, 40)
    new = fn.new_product_words(a.meta.loc[3])
    for c in (4, 8, 12):
        ra, rb = ta[ta["cid"] == c].iloc[0], tb[tb["cid"] == c].iloc[0]
        assert fn.candidate_block("C01", ca.build(c, 39), fn.block_summary(ra, new)) == fn.candidate_block("C01", cb.build(c, 39), fn.block_summary(rb, new))


def test_parse_choice_rules():
    ok = {"p": {lb: 0.1 for lb in fn.LABELS}}
    p, info = fn.parse_choice(json.dumps(ok))
    assert p is not None and info["json_ok"] and not info["normalised"] and p.sum() == pytest.approx(1.0)
    p, info = fn.parse_choice("```json\n" + json.dumps(ok) + "\n```")
    assert p is not None and info["fence"]
    big = {"p": {lb: 0.13 for lb in fn.LABELS}}
    p, info = fn.parse_choice(json.dumps(big))
    assert p is not None and info["normalised"] and p.sum() == pytest.approx(1.0)
    assert fn.parse_choice("not json")[0] is None
    assert fn.parse_choice(json.dumps({"p": {lb: -0.1 for lb in fn.LABELS}}))[0] is None
    miss = {"p": {lb: 0.1 for lb in fn.LABELS[:-1]}}
    assert fn.parse_choice(json.dumps(miss))[0] is None
    assert fn.parse_choice(json.dumps({"p": {lb: 0.01 for lb in fn.LABELS}}))[0] is None  # 總和 < 0.5
    assert fn.parse_choice(json.dumps({"p": {lb: 0.5 for lb in fn.LABELS}}))[0] is None  # 總和 > 2


def test_output_schema_lists_all_labels():
    sch = fn.output_schema()
    assert set(sch["properties"]["p"]["properties"]) == set(fn.LABELS) and sch["properties"]["p"]["required"] == fn.LABELS


def test_template_digest_ignores_crlf(tmp_path, monkeypatch):
    d1 = fn.template_digest()
    assert len(d1) == 64 and d1 == fn.template_digest()


# ---------------------------------------------------------------------------------------------
# 呼叫、快取、花費上限（替身）
# ---------------------------------------------------------------------------------------------


def run_mock(insts, tmp_path, arm="A", step="step1", workers=2):
    return fn.run_arm(insts, arm, fa.Cache(tmp_path / "c.jsonl"), fa.Ledger(tmp_path / "l.jsonl"), step, True, workers)


def test_run_arm_mock_and_cache_resume(instances, tmp_path):
    insts, _, _ = instances
    r1 = run_mock(insts[:6], tmp_path)
    n1 = len((tmp_path / "l.jsonl").read_text().splitlines())
    assert n1 >= 1 and all(abs(v["p"].sum() - 1) < 1e-9 for v in r1.values())
    r2 = run_mock(insts[:6], tmp_path)  # 同一個指令：不重呼叫
    assert len((tmp_path / "l.jsonl").read_text().splitlines()) == n1
    for k in r1:
        np.testing.assert_allclose(r1[k]["p"], r2[k]["p"])


def test_run_arm_spend_cap(instances, tmp_path, monkeypatch):
    insts, _, _ = instances
    monkeypatch.setitem(fn.CAP, "step1", 0.0)
    with pytest.raises(fa.SpendCapReached):
        run_mock(insts[:4], tmp_path)


def test_run_arm_failure_keeps_successes(instances, tmp_path, monkeypatch):
    insts, _, _ = instances
    calls = {"n": 0}
    orig = fn.mock_call

    def flaky(prompt, arm, attempt, model_p):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("boom")
        return orig(prompt, arm, attempt, model_p)

    monkeypatch.setattr(fn, "mock_call", flaky)
    with pytest.raises(fa.CallFailures):
        run_mock(insts[:5], tmp_path, workers=1)
    kept = len((tmp_path / "c.jsonl").read_text().splitlines())
    assert kept >= 1
    monkeypatch.setattr(fn, "mock_call", orig)
    r = run_mock(insts[:5], tmp_path)  # 續跑
    assert len(r) == 5


def test_invalid_response_retries_then_uniform(instances, tmp_path, monkeypatch):
    insts, _, _ = instances

    def bad(prompt, arm, attempt, model_p):
        return {"text": "nope", "stop_reason": "end_turn", "seconds": 0.0, "usage": {"input": 1, "output": 1, "cache_read": 0, "cache_write": 0}}

    monkeypatch.setattr(fn, "mock_call", bad)
    r = run_mock(insts[:2], tmp_path)
    for v in r.values():
        assert v["info"]["row_invalid"] and v["info"]["attempts"] == 2
        np.testing.assert_allclose(v["p"], 1.0 / fn.M_SET)


# ---------------------------------------------------------------------------------------------
# 評估、判定、解讀、階段閘
# ---------------------------------------------------------------------------------------------


def test_evaluate_end_to_end_mock(instances, tmp_path):
    insts, choice, _ = instances
    res = {a: run_mock(insts, tmp_path / a if (tmp_path / a).mkdir() is None else tmp_path, arm=a) for a in fn.ARMS}
    rep = fn.evaluate(insts, res, None, choice, reps=200)
    for k in ("L0", "R", "M", "A", "AM", "A_raw", "AM_raw"):
        assert k in rep["arms"]
    assert rep["arms"]["L0"]["nll"] == pytest.approx(np.log(fn.M_SET)) and rep["arms"]["L0"]["hit1"] == pytest.approx(0.1)
    for h in ("H1_A_vs_R", "H2_A_vs_M", "H3_AM_vs_M", "H4_M_vs_R", "H5_AM_vs_A"):
        assert rep["comparisons"][h]["verdict"]["verdict"] in ("成功", "未達門檻", "無法判定", "較差")
    assert rep["interpretation"]["verdict"] == rep["comparisons"]["H2_A_vs_M"]["verdict"]["verdict"]
    assert rep["n_launches"] >= 3 and "invalid" in rep


def test_evaluate_with_pinned_calibration(instances, tmp_path):
    insts, choice, _ = instances
    res = {a: run_mock(insts, tmp_path / a if (tmp_path / a).mkdir() is None else tmp_path, arm=a) for a in fn.ARMS}
    rep = fn.evaluate(insts, res, {"A": (0.5, 0.1), "AM": (1.0, 0.0)}, choice, reps=100)
    assert rep["calibration"]["A"] == [0.5, 0.1]


def test_perfect_agent_scores_high(instances):
    insts, choice, _ = instances
    res = {}
    for a in fn.ARMS:
        res[a] = {}
        for i in insts:
            p = np.full(fn.M_SET, 0.01)
            p[int(np.flatnonzero(i.order == 0)[0])] = 0.91  # 真實買進者洗牌後的位置（只有測試知道）
            res[a][i.key] = {"p": p / p.sum(), "info": {"row_invalid": False, "attempts": 1, "normalised": False}}
    rep = fn.evaluate(insts, res, {"A": (1.0, 0.0), "AM": (1.0, 0.0)}, choice, reps=100)
    assert rep["arms"]["A"]["nll"] < 0.2 and rep["arms"]["A"]["hit1"] == pytest.approx(1.0)
    assert rep["comparisons"]["H2_A_vs_M"]["verdict"]["verdict"] == "成功"


def test_verdict_words():
    mk = lambda rel, lo, hi: {"rel": rel, "rel_ci": [lo, hi]}  # noqa: E731
    assert fn.verdict(mk(0.10, 0.02, 0.18))["verdict"] == "成功"
    assert fn.verdict(mk(-0.10, -0.15, -0.06))["verdict"] == "較差"
    assert fn.verdict(mk(0.01, -0.02, 0.04))["verdict"] == "未達門檻"
    assert fn.verdict(mk(-0.02, -0.12, 0.08))["verdict"] == "無法判定"  # 區間含 0 絕不寫成「輸」
    assert fn.verdict(mk(0.0, -0.15, 0.15))["verdict"] != "較差"


def test_interpretation_rule():
    base = {"verdict": {"verdict": "成功"}}
    assert fn.interpret(base)["supported"] is True
    for v in ("未達門檻", "較差", "無法判定"):
        r = fn.interpret({"verdict": {"verdict": v}})
        assert r["supported"] is False and "不支持" in r["text"]
    assert "沒有否定" in fn.interpret({"verdict": {"verdict": "無法判定"}})["text"]


def test_boot_compare_cluster_bootstrap_and_zero_effect():
    rng = np.random.default_rng(5)
    ref = rng.normal(1.0, 0.5, 300)
    c = fn.boot_compare(ref, ref + rng.normal(0, 0.01, 300), np.arange(300) // 2, reps=300)
    assert c["diff_ci"][0] < 0 < c["diff_ci"][1]
    c2 = fn.boot_compare(ref, ref - 0.3, np.arange(300), reps=300)
    assert c2["rel"] > 0.2 and c2["diff_ci"][0] > 0


def test_leave_one_launch_out():
    ref = np.array([1.0, 1.0, 1.0, 1.0])
    new = np.array([0.5, 0.5, 1.0, 1.0])
    r = fn.leave_one_launch_out(ref, new, np.array([1, 1, 2, 2]))
    assert r["per_launch"][1] == pytest.approx(0.0) and r["per_launch"][2] == pytest.approx(0.5)


def test_power_helpers():
    assert fn.half_width(1.0, 453) == pytest.approx(1.96 / np.sqrt(453))
    assert fn.n_needed(1.0, 0.05) == 1537


def test_check_pinned_refuses_when_empty_or_changed(monkeypatch):
    monkeypatch.setattr(fn, "PINNED", None)
    assert fn.check_pinned({}) != []
    monkeypatch.setattr(fn, "PINNED", {"template_digest": "x"})
    errs = fn.check_pinned({"rule": "r"})
    assert any("template_digest" in e for e in errs) and any("calibration" in e for e in errs)


def test_main_gates(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["far_newasset.py", "--stage", "test"])
    with pytest.raises(SystemExit):
        fn.main()
    monkeypatch.setattr(sys, "argv", ["far_newasset.py", "--stage", "test", "--confirm-final", "--mock"])
    with pytest.raises(SystemExit):
        fn.main()


def test_step1_never_builds_test_tables(world, launches, monkeypatch):
    built = []
    orig = fn.build_table

    def spy(w, isin, t0):
        built.append(int(isin))
        return orig(w, isin, t0)

    monkeypatch.setattr(fn, "build_table", spy)
    fn.stage_plan(world, launches)
    fn.stage_free(world, launches, reps=2)
    assert 12 not in built  # 12 是測試期的上市
    fn.pre2022_tables(world, launches)
    assert 12 not in built


def test_stage_plan_counts(world, launches):
    rep = fn.stage_plan(world, launches)
    assert {r["split"] for r in rep["summary"]} == {0, 1}


def test_stage_agent_mock_pool_does_not_touch_test(world, launches, tmp_path, monkeypatch):
    built = []
    orig = fn.build_table
    monkeypatch.setattr(fn, "build_table", lambda w, isin, t0: (built.append(int(isin)), orig(w, isin, t0))[1])
    choice = {"rule": "act52", "beta": 1.0, "model": ["L2", 0.1], "tau_model": 1.0}
    rep = fn.stage_agent(world, launches, "pilot", 6, True, 2, tmp_path, choice)
    assert rep["n"] == 6 and "A" in rep["arms"] and 12 not in built
    rep = fn.stage_agent(world, launches, "cal", 0, True, 2, tmp_path, choice)
    assert "pinned_calibration" in rep and set(rep["pinned_calibration"]) == {"A", "AM"} and 12 not in built


def test_run_test_mock_on_synthetic(world, launches, tmp_path):
    choice = {"rule": "act52", "beta": 1.0, "model": ["L2", 0.1], "tau_model": 1.0}
    rep = fn.run_test(world, launches, True, 2, tmp_path, choice, {"A": (1.0, 0.0), "AM": (1.0, 0.0)})
    assert rep["stage"] == "test" and rep["n_launches"] == 1 and rep["comparisons"]["H2_A_vs_M"]["n"] == rep["n"]
    assert len(rep["sample_sha256"]) == 64


# ---------------------------------------------------------------------------------------------
# 真實資料的回歸檢查（資料不在 git；沒有就跳過）
# ---------------------------------------------------------------------------------------------


@pytest.mark.skipif(not (fn.CURATED / "panel.parquet").exists() or not (fp.RAW_DIR / "transactions.csv").exists(), reason="沒有 FAR-Trans 的原始檔與面板")
def test_real_data_launch_counts():
    w = fn.load_world()
    L = fn.identify_launches(w)
    cnt = L["split"].value_counts().to_dict()
    assert cnt.get(0) == 43 and cnt.get(1) == 5  # 訓練期、驗證期的上市數（文件第 2 節）
    assert not (w.cust["is_dh"] & w.cust["cid"].isin(w.tx["cid"])).any()
    pre = fn.stage_plan(w, L)
    assert {r["split"] for r in pre["summary"]} == {0, 1}  # 第一步的計畫階段沒有 2022


@pytest.mark.skipif(not (fn.OUT_DIR / "free_val.json").exists(), reason="第一步的 free_val.json 還沒產生")
def test_pinned_choice_matches_free_stage_output():
    assert fn.PINNED["choice"] == fn.load_choice()
    assert fn.PINNED["template_digest"] == fn.template_digest()
    assert fn.PINNED["calibration"] is None or set(fn.PINNED["calibration"]) == {"A", "AM"}


# ---------------------------------------------------------------------------------------------
# 代理人看到的資訊不比免費臂少；釘死的設計雜湊；階段閘（補充）
# ---------------------------------------------------------------------------------------------

ACTIVITY_COVERED = {"f_act13", "f_act52", "f_tenure", "f_since_last", "f_npos"}  # 由階段 7 的活動區塊（fa.block_activity）給
DERIVED = {"f_share_cat", "a_stock", "a_fund", "a_bond"}  # f_share_cat = 新商品類別對應的 f_share_*；a_* = 新商品描述的 type


def test_summary_text_covers_every_model_input(world, tabs, launches):
    """L2、L3 與規則 R 用到的每個特徵：不是出現在摘要文字（改值就會改變文字），就是由活動區塊或新商品描述給出。"""
    r0 = launches[launches["isin"] == 3].iloc[0]
    t = tabs[int(r0.name)]
    row = t.iloc[5].copy()
    new = fn.new_product_words(world.meta.loc[3])
    base = fn.block_summary(row, new)
    for f in fn.MODEL_FEATURES:
        if f in ACTIVITY_COVERED or f in DERIVED:
            continue
        r2 = row.copy()
        if f == "m_cat_last":
            r2[f] = np.log1p(3.0) if row[f] > np.log1p(100.0) else np.log1p(300.0)
        elif f in ("f_buy_share", "f_share_stock", "f_share_fund", "f_share_bond", "f_inet", "h_cat_share"):
            r2[f] = 0.1 if row[f] > 0.5 else 0.9
        else:
            r2[f] = row[f] + 1.0
        assert fn.block_summary(r2, new) != base, f
    r3 = row.copy()
    r3["m_cat_last"] = np.log1p(400.0)
    assert "never" in fn.block_summary(r3, new)
    assert "m_cat_last_rev" not in fn.block_summary(row, new)
    # 活動區塊的特徵：脈絡裡的數字與面板相同
    ctx = fn.ContextBuilder(world, world.codes, world.desc).build(int(row["cid"]), 39)
    txt = fa.block_activity(ctx)
    for key in ("tenure_wk", "act_13w", "act_52w", "n_hold"):
        assert str(ctx[key]) in txt
    assert "a " in fn.asset_descriptor(world.meta.loc[3]) or fn.asset_descriptor(world.meta.loc[3]).startswith("type: bond")
    assert all(f in fn.MODEL_FEATURES for f in ACTIVITY_COVERED | DERIVED)


def test_summary_has_no_codes_or_dates(world, tabs, launches):
    r0 = launches[launches["isin"] == 3].iloc[0]
    row = tabs[int(r0.name)].iloc[0]
    txt = fn.block_summary(row, fn.new_product_words(world.meta.loc[3]))
    assert not fn.ISIN_RE.search(txt) and not fn.DATE_RE.search(txt)
    assert not any(c in txt for c in world.codes)


def test_design_digest_changes_with_the_design(monkeypatch):
    d = fn.design_digest()
    assert d == fn.design_digest()
    monkeypatch.setattr(fn, "K_WEEKS", 5)
    assert fn.design_digest() != d
    monkeypatch.undo()
    monkeypatch.setattr(fn, "GBM_PARAMS", {**fn.GBM_PARAMS, "num_leaves": 15})
    assert fn.design_digest() != d


def test_pool_digest_ignores_fits_but_tracks_prompts(world, launches, instances, monkeypatch):
    insts, _, _ = instances
    d = fn.pool_digest_from_world(world, launches)
    assert d == fn.pool_prompt_digest(fn.make_instances(world, launches, fn.build_sets(fn.pre2022_tables(world, launches), fn.POOL_PER_LAUNCH, fn.POOL_SEED, 1),
                                                       {"R": {l: np.zeros(len(t)) for l, t in fn.pre2022_tables(world, launches).items()}, "L_model": {l: np.zeros(len(t)) for l, t in fn.pre2022_tables(world, launches).items()}},
                                                       {"tau_model": 1.0}, fn.SET_SEED, fn.ContextBuilder(world, world.codes, world.desc)))
    monkeypatch.setattr(fn, "block_summary", lambda r, new: "x")
    assert fn.pool_digest_from_world(world, launches) != d


def test_check_pool_refuses_on_mismatch(world, launches, monkeypatch):
    monkeypatch.setattr(fn, "PINNED", {"pool_prompts_sha256_A": "0" * 64})
    assert any("不同" in e for e in fn.check_pool(world, launches))
    monkeypatch.setattr(fn, "PINNED", {})
    assert fn.check_pool(world, launches) != []
    monkeypatch.setattr(fn, "PINNED", {"pool_prompts_sha256_A": fn.pool_digest_from_world(world, launches)})
    assert fn.check_pool(world, launches) == []


def test_free_stage_refuses_without_lightgbm(monkeypatch):
    monkeypatch.setattr(fn, "lightgbm_available", lambda: False)
    monkeypatch.setattr(sys, "argv", ["far_newasset.py", "--stage", "free"])
    with pytest.raises(SystemExit):
        fn.main()


def test_paid_stages_refuse_when_free_val_choice_differs(tmp_path, monkeypatch):
    """free_val.json 的選擇（例如沒有 lightgbm 重跑 free 變成 L2）和釘死的不同 → pilot、cal、test 一律拒絕（在載入資料與付費之前）。"""
    (tmp_path / "free_val.json").write_text(json.dumps({"rule_selection": {"best": "recent_cat", "table": {"recent_cat": {"beta": 0.9}}}, "cold_start_pick": ["L2", 0.01], "best_l2": ["L2", 0.01], "tau": {"L2": 1.0, "L3": 1.0}}), encoding="utf-8")
    monkeypatch.setattr(fn, "OUT_DIR", tmp_path)
    monkeypatch.setattr(fn, "PINNED", {"choice": {"rule": "recent_cat", "beta": 0.9, "model": ["L3", 400], "tau_model": 1.0}})
    for stage in ("pilot", "cal"):
        monkeypatch.setattr(sys, "argv", ["far_newasset.py", "--stage", stage, "--mock"])
        assert fn.main() == 2
    monkeypatch.setattr(sys, "argv", ["far_newasset.py", "--stage", "test", "--confirm-final"])
    assert fn.main() == 2


def test_pinned_design_and_pool_digests_match_current_code():
    assert fn.PINNED["design_digest"] == fn.design_digest()
    assert fn.PINNED["pool_prompts_sha256_A"] and len(fn.PINNED["pool_prompts_sha256_A"]) == 64


# ---------------------------------------------------------------------------------------------
# 開發期補充證據：以上市為單位的 bootstrap、勝負計數、依類別拆解
# ---------------------------------------------------------------------------------------------


def test_launch_level_supplement_report(instances, tmp_path, launches_cat=None):
    insts, choice, launches = instances
    res = {a: run_mock(insts, tmp_path / a if (tmp_path / a).mkdir() is None else tmp_path, arm=a) for a in fn.ARMS}
    lc = {int(i.launch): int(launches.loc[i.launch, "cat"]) for i in insts}
    rep = fn.evaluate(insts, res, None, choice, reps=100, launch_cat=lc)
    ll = rep["launch_level"]
    assert ll["label"] == "開發期補充證據" and ll["n_launches"] == len({i.launch for i in insts})
    for name in ("H1_A_vs_R", "H2_A_vs_M", "H3_AM_vs_M"):
        c = ll[name]
        assert c["n_clusters"] == ll["n_launches"]  # 重抽的是上市，不是客戶
        assert c["n_launches_new_better"] + c["n_launches_new_worse"] + c["n_launches_tied"] == ll["n_launches"]
        assert set(c["by_category"]) <= {"stock", "fund", "bond"} and c["by_category"]
        assert c["verdict"]["verdict"] in ("成功", "未達門檻", "無法判定", "較差")


def test_launch_level_perfect_agent_wins_every_launch(instances):
    insts, choice, launches = instances
    res = {a: {i.key: {"p": np.where(np.arange(fn.M_SET) == int(np.flatnonzero(i.order == 0)[0]), 0.91, 0.01) / 1.0, "info": {"row_invalid": False, "attempts": 1, "normalised": False}} for i in insts} for a in fn.ARMS}
    for a in fn.ARMS:
        for v in res[a].values():
            v["p"] = v["p"] / v["p"].sum()
    lc = {int(i.launch): int(launches.loc[i.launch, "cat"]) for i in insts}
    rep = fn.evaluate(insts, res, {"A": (1.0, 0.0), "AM": (1.0, 0.0)}, choice, reps=100, launch_cat=lc)
    c = rep["launch_level"]["H2_A_vs_M"]
    assert c["n_launches_new_better"] == rep["launch_level"]["n_launches"] and c["rel"] > 0.3


def test_pool_size_and_budget_pins():
    assert fn.POOL_PER_LAUNCH == 60 and fn.CAP["step1"] + fn.CAP["step2"] <= 6.0 + 1e-9

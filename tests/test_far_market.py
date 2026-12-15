"""scripts/experiments/far_market.py（市場資訊研究）的測試。全部用合成資料，不連網；需要 lightgbm、scikit-learn 的測試先 importorskip。
涵蓋：A 臂拿掉的欄位（指數三欄、S3 的價格六欄）在每個階段真的是常數 0、其餘欄不動、離開（含丟例外）一定還原；常數 0 與真的刪掉一欄在 LightGBM 的等價性；
D 特徵的定義（手算）與「只用嚴格早於 t 的週」（改 t 以後的任何東西，第 t 週的特徵不變）、2022 年的週不計；重挫門檻常數（有資料時用面板重算）；
2022 與 DH 的防護、沒有 --registered／--quick 的拒絕；A 臂與 D 臂的判定函式各分支（含對稱的一致性、窄區間分支）；臂的快取目錄與 far_train 的基準快取分開。
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")
pytest.importorskip("sklearn")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import far_joint as fj  # noqa: E402
import far_market as mk  # noqa: E402
import far_models as fm  # noqa: E402
import far_next as fn  # noqa: E402
import far_panel as fp  # noqa: E402
import far_train as tr  # noqa: E402
from test_far_joint_tune import Stub  # noqa: E402


def _rel(v, lo, hi):
    return {"value": v, "lo": lo, "hi": hi}


# ---------------------------------------------------------------------------------------------
# 常數與設計
# ---------------------------------------------------------------------------------------------


def test_constants_and_stage_wiring():
    assert mk.MARKET_COLS == [25, 26, 27] and [fm.BEH[i] for i in mk.MARKET_COLS] == list(fp.MARKET_FEATURES)
    assert set(mk.S3_PRICE) <= set(fn.P1_FEATURES) and set(mk.S3_PRICE) <= set(fn.P1_ASSET)
    assert mk.ARM_STAGES["A2"] == ("S3",) and mk.ARM_STAGES["A1"] == mk.ARM_STAGES["A3"] == tr.STAGES
    assert mk.ARM_STAGES["D1"] == mk.ARM_STAGES["D2"] == ("S2", "S4", "S6")  # 和槓桿 F 相同的階段
    assert tr.LEVER_STAGES["F"] == mk.ARM_STAGES["D2"]
    assert mk.D_NAMES == mk.D1_NAMES[:3] and len(mk.D1_NAMES) == 7
    assert mk.ARM_ORDER == ("A1", "A2", "A3", "D2", "D1", "A0", "DS1") and mk.S1_ARMS == ("A0", "DS1")
    assert mk.ARM_KIND["DS1"] == "D" and mk.ARM_KIND["A0"] == "A" and "DS1" not in mk.ARM_STAGES
    assert mk.FOLDS == tr.FOLDS and mk.FOLDS[0] == "2020Q1" and mk.FOLDS[-1] == "2021Q4"
    assert mk.KAPPA_RATE == 5.0 and mk.KAPPA_SELL == 3.0 and mk.NARROW_LOSS == 0.001 and mk.D_MIN_REL == 0.001


def test_s5_has_no_asset_momentum_features_so_a2_is_s3_only():
    """A2 在 S5 沒有東西可拿：S5 的持股特徵裡沒有動能、距高點、波動（只有部位報酬 h_ret、h_abs_ret，是持有者自己的損益，A2 不動）。"""
    assert not any(any(t in n for t in ("ret1", "ret4", "ret13", "ret26", "dd52", "vol13", "mom")) for n in fj.S5_FEATURES if n not in ("h_ret", "h_abs_ret"))
    assert "h_ret" in fj.S5_FEATURES and "h_ret" not in mk.S3_PRICE


def test_sharp_drop_threshold_is_p10_of_2018_2019_only():
    f = Path(fp.OUT_DIR) / "panel.parquet"
    if not f.exists():
        pytest.skip("沒有面板資料")
    p = pd.read_parquet(f, columns=["week", "week_end", "idx_ret_1w"])
    g = p.groupby("week").agg(we=("week_end", "first"), r=("idx_ret_1w", "first"))
    g["we"] = pd.to_datetime(g["we"])
    v = g[g["we"] <= pd.Timestamp("2019-12-31")]["r"].dropna().to_numpy()
    assert abs(float(np.percentile(v, 10)) - mk.SHARP_DROP_THR) < 1e-8


# ---------------------------------------------------------------------------------------------
# A：拿掉的欄位
# ---------------------------------------------------------------------------------------------


def _fake_jd_p1(n=40, seed=0):
    rng = np.random.default_rng(seed)
    beh = rng.normal(size=(n, len(fm.BEH))).astype(np.float32) + 5.0
    pbeh = beh.copy()
    mats = {k: rng.normal(size=(7, 12)).astype(np.float32) + 3.0 for k in fn.P1_ASSET if k.startswith("a_")}
    jd = SimpleNamespace(beh=beh, own=rng.normal(size=(n, len(fp.OWN_HISTORY))).astype(np.float32))
    p1 = SimpleNamespace(panel_beh=pbeh, mats=mats)
    return jd, p1


def test_zero_market_zeroes_exactly_three_columns_in_both_arrays_and_restores():
    jd, p1 = _fake_jd_p1()
    b0, p0 = jd.beh.copy(), p1.panel_beh.copy()
    keep = [j for j in range(len(fm.BEH)) if j not in mk.MARKET_COLS]
    with mk.zero_market(jd, p1):
        for a, a0 in ((jd.beh, b0), (p1.panel_beh, p0)):
            assert (a[:, mk.MARKET_COLS] == 0).all() and np.array_equal(a[:, keep], a0[:, keep])
    assert np.array_equal(jd.beh, b0) and np.array_equal(p1.panel_beh, p0)
    with pytest.raises(RuntimeError):
        with mk.zero_market(jd, p1):
            raise RuntimeError("boom")
    assert np.array_equal(jd.beh, b0) and np.array_equal(p1.panel_beh, p0)  # 丟例外也還原


def test_zero_price_s3_zeroes_exactly_six_assets_features_and_restores():
    jd, p1 = _fake_jd_p1()
    m0 = {k: v.copy() for k, v in p1.mats.items()}
    with mk.zero_price_s3(p1):
        for k, v in p1.mats.items():
            if k in mk.S3_PRICE:
                assert (v == 0).all()
            else:
                assert np.array_equal(v, m0[k])
    assert all(np.array_equal(p1.mats[k], m0[k]) for k in m0)
    with pytest.raises(RuntimeError):
        with mk.zero_price_s3(p1):
            raise RuntimeError("boom")
    assert all(np.array_equal(p1.mats[k], m0[k]) for k in m0)


def test_each_stage_matrix_has_zero_market_columns_under_a1(monkeypatch):
    """S2、S4、S5、S6 的矩陣（和 far_train／far_joint 一樣的組法）在 A1 範圍內，指數三欄全是 0，其餘欄不變；S5、S6 的欄序不同（S6 的名稱清單與矩陣欄序不一致，所以不依名稱位置刪）。"""
    jd, p1 = _fake_jd_p1()
    rows = np.arange(0, 30, 3)
    monkeypatch.setattr(fj, "holding_feats", lambda jd_, p1_, r, p: np.full((len(r), len(fj.S5_FEATURES)), 7.0, np.float32))
    jd.cid = np.zeros(40, int)
    jd.week = np.zeros(40, int)
    with mk.arm_scope("A1", jd, p1):
        x2 = np.hstack([jd.beh[rows], jd.own[rows]])  # tr.tab_arm S2 的 base_x（S4 同樣先放 jd.beh）
        names2 = [*fm.BEH, *fp.OWN_HISTORY]
        assert all((x2[:, i] == 0).all() for i, n in enumerate(names2) if n in fp.MARKET_FEATURES) and x2.shape[1] == len(names2)
        x5 = fj.s5_matrix(jd, p1, np.arange(40), np.arange(len(rows)), np.arange(len(rows)))  # [holding, beh]（u、p 只用長度，holding_feats 已換成常數）
        assert x5.shape[1] == len(fj.S5_NAMES)
        assert all((x5[:, i] == 0).all() for i, n in enumerate(fj.S5_NAMES) if n in fp.MARKET_FEATURES)
        x6 = np.hstack([jd.beh[rows], fj.holding_feats(jd, p1, rows, None)])  # tab_arm S6 的 base_x：[beh, holding]
        assert (x6[:, mk.MARKET_COLS] == 0).all() and (x6[:, len(fm.BEH):] == 7.0).all()
        # 名稱清單與矩陣欄序不一致（S6）：照名稱位置刪會刪錯，所以這裡用「來源陣列設 0」
        pos_by_name = [i for i, n in enumerate(fj.S5_NAMES) if n in fp.MARKET_FEATURES]
        assert pos_by_name != mk.MARKET_COLS


class _Q:  # 假的 PairIndex／PosIndex
    def __init__(self, kind):
        self.kind = kind

    def query(self, cid, a, t):
        n = len(np.asarray(a))
        if self.kind == "pos":
            return np.zeros(n, bool), np.full(n, np.nan), np.full(n, np.nan)
        return np.zeros(n, np.int64), np.full(n, -1, np.int64)


def _fake_p1_for_features(n_units=3, W=12, A=7, seed=0):
    rng = np.random.default_rng(seed)
    jd, p1s = _fake_jd_p1(n=n_units, seed=seed)
    mats = {k: rng.normal(size=(A, W)).astype(np.float32) + 3.0 for k in (*fn.P1_ASSET, "raw_pop4", "raw_pop13", "raw_pop52", "raw_popcum") if k.startswith(("a_", "raw_"))}
    mats["pop_train"] = rng.random(A).astype(np.float32)
    ctx = SimpleNamespace(cat_of=np.zeros(A, int), sub_of=np.zeros(A, int), sector_of=np.zeros(A, int))
    return SimpleNamespace(ctx=ctx, u_cid=np.arange(n_units), u_t=np.full(n_units, 5), u_row=np.arange(n_units), mats=mats, panel_beh=p1s.panel_beh,
                           pi_buy=_Q("n"), pi_sell=_Q("n"), pi_touch=_Q("n"), posi=_Q("pos"), nd=np.zeros((n_units, W)))


def test_s3_matrix_under_a1_and_a2_zeroes_exactly_the_registered_columns():
    p1 = _fake_p1_for_features()
    uidx, u, a = np.arange(3), np.repeat(np.arange(3), 4), np.tile(np.arange(4), 3)

    def mat():
        f = fn.P1.features(p1, uidx, u, a)
        return np.stack([f[c].astype(np.float32) for c in fn.P1_FEATURES], axis=1)
    x0 = mat()
    jd = SimpleNamespace(beh=np.zeros((3, len(fm.BEH)), np.float32))
    with mk.arm_scope("A3", jd, p1):
        x3 = mat()
    cols = [fn.P1_FEATURES.index(c) for c in [*fp.MARKET_FEATURES, *mk.S3_PRICE]]
    other = [j for j in range(len(fn.P1_FEATURES)) if j not in cols]
    assert (x3[:, cols] == 0).all() and np.array_equal(x3[:, other], x0[:, other], equal_nan=True)
    assert not (x0[:, cols] == 0).all()
    with mk.arm_scope("A2", jd, p1):  # A2 只動價格六欄，不動指數三欄
        x2 = mat()
    pc = [fn.P1_FEATURES.index(c) for c in mk.S3_PRICE]
    assert (x2[:, pc] == 0).all() and np.array_equal(np.delete(x2, pc, axis=1), np.delete(x0, pc, axis=1), equal_nan=True)
    assert np.array_equal(mat(), x0, equal_nan=True)  # 離開後還原


def test_constant_zero_columns_equal_deleted_columns_in_lightgbm():
    """把欄設成常數 0 和真的刪掉：同種子下，這個研究用到的目標（多類 GBM = S2／S4／S6、lambdarank = S3、二元 = S1／S5）的預測逐位相同；常數欄不會被分裂。"""
    rng = np.random.default_rng(0)
    n = 6000
    X = rng.normal(size=(n, 8)).astype(np.float32)
    Xz = X.copy()
    Xz[:, [4, 6]] = 0.0
    Xd = np.delete(X, [4, 6], axis=1)
    a, b = slice(0, 4500), slice(4500, n)
    nz, nd = list("abcdefgh"), list("abcdfh")

    def same(kind, y, **kw):
        rz = tr.train_one(kind, tr.Data(Xz[a], y[a], Xz[b], y[b], nz, None, kw.get("g_tr"), kw.get("g_va"), kw.get("k")), 42)
        rd = tr.train_one(kind, tr.Data(Xd[a], y[a], Xd[b], y[b], nd, None, kw.get("g_tr"), kw.get("g_va"), kw.get("k")), 42)
        (bz, iz), (bd, idd) = rz["orig"], rd["orig"]
        assert iz == idd
        assert np.array_equal(bz.predict(Xz[b], num_iteration=iz), bd.predict(Xd[b], num_iteration=idd))
        assert bz.feature_importance("split")[[4, 6]].sum() == 0

    ym = np.digitize(X[:, 0] + 0.5 * X[:, 3] + rng.normal(size=n) * 0.7, [-0.5, 0.5]).astype(np.int64)
    same("multi", ym, k=3)
    same("binary", (X[:, 0] + rng.normal(size=n) * 0.5 > 0).astype(np.int8))
    yr = np.zeros(n, np.int8)
    for i in range(n // 10):
        yr[i * 10 + int(np.argmax(X[i * 10:i * 10 + 10, 0] + rng.normal(size=10) * 0.5))] = 1
    g = np.full(n // 10, 10)
    same("lambdarank", yr, g_tr=g[:450], g_va=g[450:])


# ---------------------------------------------------------------------------------------------
# D：特徵定義與防偷看
# ---------------------------------------------------------------------------------------------


def _toy():
    W = 6
    trade = np.array([[1, 1, 0, 1, 0, 0]], bool)
    sell = np.array([[0, 1, 0, 0, 0, 0]], bool)
    lived = np.ones((1, W), bool)
    drop = np.array([0, 1, 0, 1, 0, 0], bool)
    return trade, sell, lived, drop


def test_reaction_features_hand_computed():
    """反應週 = 重挫週的下一週。toy：週 0–5，trade = [1,1,0,1,0,0]、sell = [0,1,0,0,0,0]、drop = [0,1,0,1,0,0]。"""
    trade, sell, lived, drop = _toy()
    F = mk.reaction_features(trade, sell, lived, drop)
    assert F.shape == (1, 6, 3) and F.dtype == np.float32
    # t = 5：可用的組 s = 0..4（反應週 1..5）。重挫週 s = 1、3 → 反應週 2、4，都沒交易：n_d = 2、k_d = 0；
    # 其他週 s = 0、2、4 → 反應週 1、3、5，交易 1、1、0：n_o = 3、k_o = 2
    assert np.isclose(F[0, 5, 0], 2.0)
    assert np.isclose(F[0, 5, 1], (0 - 2 * (2 / 3)) / (2 + mk.KAPPA_RATE), atol=1e-6)
    # 賣出占比：所有反應週的交易週是 1、3（2 個），其中賣出的是第 1 週（1 個）→ p_all = 1/2；重挫週後的交易週 0 個 → (0 + 3 × 0.5) ÷ (0 + 3) = 0.5
    assert np.isclose(F[0, 5, 2], 0.5, atol=1e-6)
    # t = 0：還沒有任何反應週 → 次數 0、反應 0、賣出占比 NaN
    assert F[0, 0, 0] == 0 and F[0, 0, 1] == 0 and np.isnan(F[0, 0, 2])
    # t = 1：只有組 s = 0（其他週後；反應週 1 有交易、有賣出）→ n_d = 0；p_all = 1 → 賣出占比 = (0 + 3 × 1) ÷ 3 = 1
    assert F[0, 1, 0] == 0 and F[0, 1, 1] == 0 and np.isclose(F[0, 1, 2], 1.0)
    # t = 2：加上組 s = 1（重挫週後；反應週 2 沒交易）：n_d = 1、k_d = 0；n_o = 1、k_o = 1 → (0 − 1 × 1) ÷ (1 + 5)
    assert np.isclose(F[0, 2, 0], 1.0) and np.isclose(F[0, 2, 1], -1.0 / 6.0, atol=1e-6)
    # 重挫週本身（s = 1）在 t = 1 還看不到它的反應週（第 2 週）：n_d 在 t = 1 是 0、t = 2 才變 1
    assert F[0, 1, 0] == 0 and F[0, 2, 0] == 1


def test_reaction_features_use_only_response_weeks_up_to_t():
    """第 t 週的特徵只用反應週 s + 1 ≤ t 的組：改第 t + 1 週以後的 trade／sell／lived 與第 t 週以後的 drop，不變；改第 t 週（可能是反應週）會變。"""
    rng = np.random.default_rng(1)
    C, W = 6, 30
    trade, sell = rng.random((C, W)) < 0.4, rng.random((C, W)) < 0.2
    lived = np.ones((C, W), bool)
    drop = rng.random(W) < 0.2
    F = mk.reaction_features(trade, sell, lived, drop)
    for t in (3, 10, 20, 28):
        tr2, se2, li2, dr2 = trade.copy(), sell.copy(), lived.copy(), drop.copy()
        tr2[:, t + 1:] = rng.random((C, W - t - 1)) < 0.9  # 第 t + 1 週（目標週）以後全部改掉
        se2[:, t + 1:] = rng.random((C, W - t - 1)) < 0.9
        li2[:, t + 1:] = rng.random((C, W - t - 1)) < 0.5
        dr2[t:] = ~dr2[t:]  # 第 t 週以後的重挫旗標（第 t 週本身不決定任何可用的組）
        F2 = mk.reaction_features(tr2, se2, li2, dr2)
        assert np.array_equal(F2[:, :t + 1], F[:, :t + 1], equal_nan=True)
    # 只改第 t + 1 週（正好是目標週）：第 t 週不變
    t = 15
    tr4 = trade.copy()
    tr4[:, t + 1] = ~tr4[:, t + 1]
    assert np.array_equal(mk.reaction_features(tr4, sell, lived, drop)[:, t], F[:, t], equal_nan=True)
    # 反例：第 t 週可能是反應週（s = t − 1 的反應週），改它會讓第 t 週的特徵改變
    t = 20
    tr3, drop3 = trade.copy(), drop.copy()
    tr3[:, t] = ~tr3[:, t]
    drop3[t - 1] = True
    assert not np.array_equal(mk.reaction_features(tr3, sell, lived, drop3)[:, t], F[:, t], equal_nan=True)
    # 改第 t − 1 週的重挫旗標會改變第 t 週（組 s = t − 1 屬哪一類）
    drop5 = drop.copy()
    drop5[t - 1] = ~drop5[t - 1]
    assert not np.array_equal(mk.reaction_features(trade, sell, lived, drop5)[:, t], F[:, t], equal_nan=True)


def test_lived_weeks_exclude_weeks_before_entry_and_after_2021():
    trade, sell, _lived, drop = _toy()
    lived = np.array([[0, 0, 1, 1, 1, 1]], bool)  # 第 2 週才進來：組 s = 0、1 不算（s 或反應週不在客戶的期間）；有效的組是 s = 2、3、4
    F = mk.reaction_features(trade, sell, lived, drop)
    assert F[0, 2, 0] == 0 and np.isnan(F[0, 2, 2])  # t = 2：還沒有可用的組
    assert F[0, 3, 0] == 0  # t = 3：組 s = 2（其他週後）可用，組 s = 3（重挫週，反應週 4）還不行
    assert F[0, 4, 0] == 1.0  # t = 4：重挫週 s = 3 的反應週 4 已發生
    # 2022 年的週：lived_matrix 以週日 ≤ 2021-12-31 為準；最後一個 lived 週沒有「下一個 lived 週」，所以最後一組不成立
    jd = SimpleNamespace(W=255, cfg=fp.Config(), ctx=SimpleNamespace(entry=np.array([0, 10, mk.fn.BIG])))
    lm = mk.lived_matrix(jd)
    we = fp.week_end(np.arange(255), jd.cfg.start)
    assert not lm[:, np.asarray(we > pd.Timestamp("2021-12-31"))].any()
    assert lm[0, 0] and not lm[1, 9] and lm[1, 10] and not lm[2].any()
    last = int(np.flatnonzero(lm[0])[-1])
    drop_all = np.ones(255, bool)
    Fm = mk.reaction_features(np.ones((3, 255), bool), np.zeros((3, 255), bool), lm, drop_all)
    assert Fm[0, last + 1, 0] == last and Fm[0, 254, 0] == last  # 2021 年底以後不再增加；n_d = 組數 = last（s = 0..last − 1）
    assert (Fm[2, :, 0] == 0).all()  # 沒有面板列的客戶沒有任何組


def test_dfeatures_matrix_d2_and_d1_columns():
    df = mk.DFeatures.__new__(mk.DFeatures)
    rng = np.random.default_rng(0)
    df.F = rng.random((3, 8, 3)).astype(np.float32)
    df.drop = np.array([0, 1, 0, 0, 1, 0, 0, 1], bool)
    df.depth = np.array([0.0, 0.03, 0, 0, 0.05, 0, 0, 0.02])
    cid, wk = np.array([0, 2, 1]), np.array([1, 4, 7])
    d2, d1 = df.matrix(cid, wk, False), df.matrix(cid, wk, True)
    assert d2.shape == (3, 3) and d1.shape == (3, 7)
    assert np.array_equal(d1[:, :3], d2) and np.allclose(d1[:, 3:6], d2 * df.depth[wk][:, None]) and np.array_equal(d1[:, 6], df.drop[wk].astype(np.float32))
    st = mk.DStore.__new__(mk.DStore)
    st.jd, st.dfeat, st.d1 = SimpleNamespace(cid=np.array([0, 1, 2]), week=np.array([1, 4, 7])), df, True
    assert np.array_equal(st.f_feats(np.array([0, 1, 2])), df.matrix(np.array([0, 1, 2]), np.array([1, 4, 7]), True))


def test_patched_f_names_scope_restores_and_tab_arm_reads_the_global():
    import inspect

    orig = list(tr.F_NAMES)
    with mk.arm_scope("D1", SimpleNamespace(), SimpleNamespace()):
        assert tr.F_NAMES == mk.D1_NAMES
    assert tr.F_NAMES == orig
    with pytest.raises(RuntimeError):
        with mk.arm_scope("D2", SimpleNamespace(), SimpleNamespace()):
            assert tr.F_NAMES == mk.D_NAMES
            raise RuntimeError("boom")
    assert tr.F_NAMES == orig
    assert "extras.insert(0, (F_NAMES, fs.f_feats))" in inspect.getsource(tr.tab_arm)  # D 靠這一行接上；far_train 改了這行就要重看


# ---------------------------------------------------------------------------------------------
# 防護與命令列
# ---------------------------------------------------------------------------------------------


def test_make_fold_refuses_2022_and_main_refuses_without_registered_or_for_2022():
    with pytest.raises(AssertionError):
        tr.make_fold(Stub(), "2022Q1", {})
    with pytest.raises(SystemExit):
        mk.main(["--part", "run"])  # 完整資料需要 --registered
    with pytest.raises(SystemExit):
        mk.main(["--part", "run", "--arms", "A1"])
    with pytest.raises(SystemExit):
        mk.main(["--part", "smoke"])  # 冒煙只能 --quick
    with pytest.raises(SystemExit):
        mk.main(["--part", "assemble"])  # 組裝成 docs 的檔案需要 --registered
    with pytest.raises(SystemExit):
        mk.main(["--part", "run", "--quick", "--arms", "Z9"])
    with pytest.raises(AssertionError):
        mk.main(["--part", "run", "--quick", "--folds", "2022Q1"])


def test_assemble_refuses_reports_that_are_not_from_a_registered_full_run(tmp_path, monkeypatch):
    monkeypatch.setattr(mk, "OUT_MARKET", tmp_path)
    monkeypatch.setattr(mk, "OUT_FINAL", tmp_path / "far_market.json")
    paths = tr.Paths(False, tmp_path)
    mk.write_json(mk.report_path(paths, "A1"), {"arm": "A1", "registered": False})
    with pytest.raises(AssertionError):
        mk.part_assemble(paths, quick=False, registered=True, arms=["A1"])
    assert not (tmp_path / "far_market.json").exists()
    mk.write_json(mk.report_path(paths, "A1"), {"arm": "A1", "registered": True})
    res = mk.part_assemble(paths, quick=False, registered=True, arms=["A1"])
    assert (tmp_path / "far_market.json").exists() and "A1" in res["arms"] and res["design"]["sharp_drop_threshold"] == mk.SHARP_DROP_THR


def test_arm_caches_are_separate_from_far_train_baseline_and_from_each_other(tmp_path):
    env = SimpleNamespace(mpaths=tr.Paths(False, tmp_path), base_paths=tr.Paths(False))
    env.arm_paths = lambda arm: mk.MEnv.arm_paths(env, arm)
    a1, a2 = env.arm_paths("A1"), env.arm_paths("A2")
    spec = mk.arm_spec("A1", 1)
    pa, pb, pbase = tr.stage_path(a1, "2021Q4", "S3", spec), tr.stage_path(a2, "2021Q4", "S3", spec), tr.stage_path(env.base_paths, "2021Q4", "S3", spec)
    assert len({pa, pb, pbase}) == 3 and str(tmp_path) in str(pa) and str(tmp_path) in str(pb) and str(tmp_path) not in str(pbase)
    assert a1.models != a2.models
    assert mk.arm_spec("D2", 3).feat_f and not mk.arm_spec("A1", 3).feat_f and mk.arm_spec("A1", 3).seeds == (3,)


def test_load_fold_and_baseline_are_read_only_and_fail_when_missing(tmp_path):
    env = SimpleNamespace(base_paths=tr.Paths(False, tmp_path / "far_train_like"), jd=Stub())
    with pytest.raises(FileNotFoundError):
        mk.load_fold(env, "2021Q4")
    with pytest.raises(FileNotFoundError):
        mk.base_stage_lp(env, "2021Q4", "S2", 1)
    assert not (tmp_path / "far_train_like").exists()  # 沒有為了補基準而建任何檔案


# ---------------------------------------------------------------------------------------------
# 判定與比較
# ---------------------------------------------------------------------------------------------


def _folds(n_other=0, n=4, lo_neg=True):
    rows = [{"lo": -0.02, "hi": -0.005, "value": -0.01} for _ in range(n)]
    for i in range(n_other):
        rows[i] = {"lo": 0.002, "hi": 0.01, "value": 0.005}
    return rows


def _seeds(vals):
    return [{"value": v, "lo": None, "hi": None} for v in vals]


def test_a_reading_branches():
    neg = _seeds([-0.01] * 5)
    r = mk.a_reading(_rel(-0.01, -0.015, -0.005), neg, _folds())
    assert r["reading"] == "有用到" and abs(r["contribution_rel"] - 0.01) < 1e-12
    assert mk.a_reading(_rel(-0.01, -0.015, -0.005), _seeds([-0.01, -0.01, -0.01, 0.002, 0.003]), _folds())["reading"] == "無法判定"  # 只有 3／5 同號
    assert mk.a_reading(_rel(-0.01, -0.015, -0.005), _seeds([-0.01, -0.01, -0.01, -0.01, 0.003]), _folds())["reading"] == "有用到"  # 4／5 夠
    assert mk.a_reading(_rel(-0.01, -0.015, -0.005), neg, _folds(n_other=2))["reading"] == "無法判定"  # 兩折反向
    assert mk.a_reading(_rel(-0.01, -0.015, -0.005), neg, _folds(n_other=1))["reading"] == "有用到"  # 一折反向可以
    # 區間含 0：窄（損失上界 −下界 < 0.1%）才說沒有用到
    r = mk.a_reading(_rel(-0.0002, -0.0007, 0.0004), _seeds([-0.0002, 0.0001, -0.0003, 0.0, -0.0001]), _folds())
    assert r["reading"] == "沒有用到（區間窄）" and abs(r["loss_upper_bound"] - 0.0007) < 1e-12
    assert mk.a_reading(_rel(-0.0005, -0.0012, 0.0002), _seeds([-0.0005] * 5), _folds())["reading"] == "無法判定"  # 下界 −0.12%：不夠窄
    assert mk.a_reading(_rel(-0.001, -0.001, 0.001), _seeds([-0.0005] * 5), _folds())["reading"] == "無法判定"  # 恰好 0.1%：不算 < 0.1%
    # 拿掉反而顯著較好（對稱）
    pos = _seeds([0.01] * 5)
    rows = [{"lo": 0.004, "hi": 0.02, "value": 0.01} for _ in range(4)]
    assert mk.a_reading(_rel(0.01, 0.005, 0.015), pos, rows)["reading"] == "拿掉較好"
    # 區間排除 0 但種子不一致 → 無法判定
    assert mk.a_reading(_rel(0.01, 0.005, 0.015), _seeds([0.01, 0.01, -0.01, -0.01, 0.01]), rows)["reading"] == "無法判定"


def test_consistency_is_symmetric_and_counts_folds_on_the_other_side():
    pos_rows = [{"lo": 0.004, "hi": 0.02, "value": 0.01} for _ in range(4)]
    c = mk.consistency(_rel(0.01, 0.005, 0.015), _seeds([0.01] * 5), pos_rows)
    assert c["ok"] and c["direction"] == 1
    bad = list(pos_rows)
    bad[0] = {"lo": -0.02, "hi": -0.004, "value": -0.01}
    bad[1] = {"lo": -0.02, "hi": -0.004, "value": -0.01}
    assert not mk.consistency(_rel(0.01, 0.005, 0.015), _seeds([0.01] * 5), bad)["ok"]
    assert mk.consistency(_rel(0.0, -0.01, 0.01), _seeds([0.01] * 5), pos_rows)["direction"] == 0


def test_d_verdict_uses_only_the_four_words_and_threshold_is_inclusive():
    pos_rows = [{"lo": 0.0004, "hi": 0.02, "value": 0.01} for _ in range(4)]
    ok = _seeds([0.005] * 5)
    assert mk.d_verdict(_rel(0.005, 0.003, 0.007), ok, pos_rows)["verdict"] == "成功"
    assert mk.d_verdict(_rel(0.001, 0.0005, 0.002), ok, pos_rows)["verdict"] == "成功"  # 點估計 = 門檻 0.1%：成功
    assert mk.d_verdict(_rel(0.0009, 0.0005, 0.002), ok, pos_rows)["verdict"] == "未達門檻"
    assert mk.d_verdict(_rel(0.003, -0.001, 0.007), ok, pos_rows)["verdict"] == "無法判定"
    assert mk.d_verdict(_rel(0.005, 0.003, 0.007), _seeds([0.005, 0.005, 0.005, -0.001, -0.001]), pos_rows)["verdict"] == "無法判定"  # 種子不一致
    neg_rows = [{"lo": -0.02, "hi": -0.004, "value": -0.01} for _ in range(4)]
    assert mk.d_verdict(_rel(-0.01, -0.015, -0.005), _seeds([-0.01] * 5), neg_rows)["verdict"] == "較差"
    words = {mk.d_verdict(_rel(v, lo, hi), s, rows)["verdict"] for v, lo, hi, s, rows in [(0.005, 0.003, 0.007, ok, pos_rows), (-0.01, -0.015, -0.005, _seeds([-0.01] * 5), neg_rows), (0.0, -0.01, 0.01, ok, pos_rows)]}
    assert words <= {"成功", "未達門檻", "無法判定", "較差"} and not any("贏" in w or "輸" in w for w in words)
    assert mk.reading_for("D2", _rel(0.005, 0.003, 0.007), ok, pos_rows)["verdict"] == "成功"
    assert mk.reading_for("A1", _rel(-0.01, -0.015, -0.005), _seeds([-0.01] * 5), neg_rows)["reading"] == "有用到"


def test_split_report_counts_rows_and_has_no_verdict():
    rng = np.random.default_rng(0)
    n = 600
    week = rng.integers(0, 20, n)
    drop = np.zeros(20, bool)
    drop[[3, 11]] = True
    pair = {"cluster": rng.integers(0, 60, n), "week": week, "base": rng.random(n) + 1, "arm": rng.random(n) + 1, "base_k": rng.random((5, n)), "arm_k": rng.random((5, n))}
    out = mk.split_report(pair, drop, 50)
    m = drop[week]
    assert out["drop_weeks"]["rows"] == int(m.sum()) and out["other_weeks"]["rows"] == int((~m).sum()) and out["n_drop_weeks"] == len(np.unique(week[m]))
    assert out["drop_weeks"]["rows"] + out["other_weeks"]["rows"] == n
    assert "verdict" not in str(out) and "reading" not in out
    sub = mk.subset_pair(pair, m)
    assert sub["base_k"].shape == (5, int(m.sum())) and len(sub["cluster"]) == int(m.sum())


def test_half_report_runs_end_to_end_on_synthetic_pairs():
    rng = np.random.default_rng(2)
    pairs = []
    for q, off in (("2021Q1", 0), ("2021Q2", 1000)):
        n = 400
        base_k = 3 + rng.normal(0, 0.1, (5, n))
        arm_k = base_k + 0.05 + rng.normal(0, 0.02, (5, n))  # 臂較差（NLL 較高）
        pair = {"cluster": rng.integers(0, 80, n) + off, "week": rng.integers(0, 20, n), "base": base_k.mean(0), "arm": arm_k.mean(0), "base_k": base_k, "arm_k": arm_k, "ref_base0": base_k[0]}
        for s in tr.STAGES:
            pair[f"base_{s}"], pair[f"arm_{s}"] = base_k.mean(0) / 5, arm_k.mean(0) / 5
        pairs.append(pair)
    drop = np.zeros(20, bool)
    drop[[2, 9]] = True
    rep = mk.half_report("A1", pairs, ("2021Q1", "2021Q2"), 100, drop)
    assert rep["reading"]["reading"] == "有用到" and rep["pooled"]["joint"]["rel"]["value"] < 0 and len(rep["pooled"]["per_seed"]) == 5
    assert set(rep["pooled"]["stages"]) == set(tr.STAGES) and rep["drop_split"]["drop_weeks"]["rows"] > 0
    rep_d = mk.half_report("D2", pairs, ("2021Q1", "2021Q2"), 100, drop)
    assert rep_d["reading"]["verdict"] == "較差"


# ---------------------------------------------------------------------------------------------
# S1：A0 與 DS1
# ---------------------------------------------------------------------------------------------


def _s1_env(tmp_path, n=50, W=12):
    rng = np.random.default_rng(0)
    jd = SimpleNamespace(beh=(rng.normal(size=(n, len(fm.BEH))) + 5).astype(np.float32), cid=rng.integers(0, 4, n), week=rng.integers(0, W, n))
    p1 = SimpleNamespace(panel_beh=jd.beh.copy())
    df = mk.DFeatures.__new__(mk.DFeatures)
    df.F = rng.random((4, W, 3)).astype(np.float32)
    df.drop = rng.random(W) < 0.3
    df.depth = rng.random(W) * 0.05
    env = SimpleNamespace(jd=jd, p1=p1, mpaths=tr.Paths(False, tmp_path), store=lambda arm: SimpleNamespace(dfeat=df))
    return env, df


def test_s1_matrix_wiring_normal_no_market_and_d1(tmp_path):
    env, df = _s1_env(tmp_path)
    rows = np.arange(0, 40, 4)
    jd = env.jd
    xn = mk.s1_matrix(env, rows, "normal")
    assert np.array_equal(xn, jd.beh[rows]) and xn.shape[1] == len(fm.BEH)
    xd = mk.s1_matrix(env, rows, "d1")
    assert xd.shape == (len(rows), len(fm.BEH) + 7) and np.array_equal(xd[:, :len(fm.BEH)], jd.beh[rows])
    assert np.array_equal(xd[:, len(fm.BEH):], df.matrix(jd.cid[rows], jd.week[rows], True))
    with mk.zero_market(jd, env.p1):  # no_market：矩陣照 normal 組，只是三個指數欄是 0
        xm = mk.s1_matrix(env, rows, "no_market")
        assert (xm[:, mk.MARKET_COLS] == 0).all() and xm.shape == xn.shape
    assert np.array_equal(mk.s1_matrix(env, rows, "normal"), xn)
    with pytest.raises(KeyError):
        mk.s1_nll(env, SimpleNamespace(q="2021Q4", per=None), "bogus", 0)


def test_a0_and_ds1_share_one_normal_baseline_cache_file_and_other_variants_differ(tmp_path):
    env, _ = _s1_env(tmp_path)
    p_a0 = mk.s1_cache_path(env, "2021Q4", "normal", 2)
    assert p_a0 == mk.s1_cache_path(env, "2021Q4", "normal", 2)  # run_s1_arm 兩個臂都讀 "normal"；路徑與臂無關
    assert len({p_a0, mk.s1_cache_path(env, "2021Q4", "no_market", 2), mk.s1_cache_path(env, "2021Q4", "d1", 2), mk.s1_cache_path(env, "2021Q4", "normal", 3), mk.s1_cache_path(env, "2020Q4", "normal", 2)}) == 5
    assert str(tmp_path) in str(p_a0)  # 不在 outputs/far_train 底下
    import inspect

    src = inspect.getsource(mk.run_s1_arm)
    assert 's1_nll(env, fc, "normal", k)' in src and "other = {S1_ARM" in src


def test_ds1_verdict_path_uses_d_words_and_split_by_origin_week():
    pos_rows = [{"lo": 0.0004, "hi": 0.02, "value": 0.01} for _ in range(4)]
    assert mk.reading_for("DS1", _rel(0.005, 0.003, 0.007), _seeds([0.005] * 5), pos_rows)["verdict"] == "成功"
    assert mk.reading_for("DS1", _rel(0.0004, 0.0002, 0.0007), _seeds([0.0004] * 5), pos_rows)["verdict"] == "未達門檻"
    assert "reading" not in mk.reading_for("DS1", _rel(0.0, -0.01, 0.01), _seeds([0.0] * 5), pos_rows)
    assert mk.reading_for("A0", _rel(-0.01, -0.015, -0.005), _seeds([-0.01] * 5), [{"lo": -0.02, "hi": -0.004, "value": -0.01}] * 4)["reading"] == "有用到"
    # 重挫週列 = 原點週 t 是重挫週的列
    rng = np.random.default_rng(0)
    week = rng.integers(0, 10, 300)
    drop = np.zeros(10, bool)
    drop[[2, 7]] = True
    pair = {"cluster": rng.integers(0, 40, 300), "week": week, "base": rng.random(300) + 1, "arm": rng.random(300) + 1}
    out = mk.split_report(pair, drop, 50)
    assert out["drop_weeks"]["rows"] == int(drop[week].sum()) and out["n_drop_weeks"] == 2


def test_d_arm_cache_dirs_carry_the_feature_definition_version(tmp_path):
    env = SimpleNamespace(mpaths=tr.Paths(False, tmp_path))
    assert str(mk.MEnv.arm_paths(env, "D1").root).endswith(f"D1-{mk.D_VERSION}") and str(mk.MEnv.arm_paths(env, "A1").root).endswith("A1")

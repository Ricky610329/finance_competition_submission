"""scripts/experiments/far_s3seq.py（S3 序列推薦模型）的測試：全部用合成小資料，CPU 可跑，不連網；環境沒有 torch 就整個略過
（`uv run --with "torch==2.14.1+cu130" --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match pytest tests/test_far_s3seq.py`）。
涵蓋：因果性（改第 t 週之後的事件，該列的 h 與分數不變；改第 t 週的事件會變）、候選內 softmax 損失與獨立計算一致、候選外的目標被跳過、
DH 不進訓練與早停、2022 年的事件與遮罩被擋、load_scorer 讀回與模型直接算一致、沒訓練過的資產 = NaN、檔案不存在丟 FileNotFoundError、CPU 上固定種子可重現。
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))
import far_s3seq as s3  # noqa: E402

DEV = torch.device("cpu")
A, N_CUST, N_WEEKS = 10, 6, 40
CAT_OF = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 2])
DH_CID = 5
EMB_T, HID_T = 8, 16


def gen_raw(seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    cid, week, day, asset, side, val = [], [], [], [], [], []
    for c in range(N_CUST):
        n = int(rng.integers(8, 40))
        w = np.sort(rng.integers(0, 34, n))
        cid += [c] * n
        week += w.tolist()
        day += rng.integers(0, 5, n).tolist()
        asset += rng.integers(0, A, n).tolist()
        side += rng.integers(0, 2, n).tolist()
        val += np.exp(rng.normal(7.5, 1.5, n)).tolist()
    cid, week, day = np.array(cid), np.array(week), np.array(day)
    date = np.array((pd.Timestamp("2018-01-01") + pd.to_timedelta(week * 7 + day, unit="D")).to_numpy())
    is_open = np.zeros(len(cid), bool)
    return {"cid": cid, "date": date, "asset": np.array(asset), "side": np.array(side), "is_open": is_open, "value": np.array(val)}


def events_of(raw: dict[str, np.ndarray]) -> s3.Events:
    return s3.build_events(raw["cid"], raw["date"], raw["asset"], raw["side"], raw["is_open"], raw["value"], CAT_OF, N_CUST, N_WEEKS)


def make_prep(seed: int = 0, raw: dict[str, np.ndarray] | None = None, untrained_asset: int | None = 9) -> s3.Prep:
    rng = np.random.default_rng(seed + 100)
    raw = raw or gen_raw(seed)
    ev = events_of(raw)
    cid, week = np.repeat(np.arange(N_CUST), 31), np.tile(np.arange(2, 33), N_CUST)
    n = len(cid)
    buy = rng.random(n) < 0.45
    target = np.where(buy, rng.integers(0, A, n), -1).astype(np.int64)
    if untrained_asset is not None:
        target = np.where(target == untrained_asset, 0, target)
    cm = rng.random((A, N_WEEKS)) < 0.7
    keep = rng.random(n) < 0.9  # 約一成的買進列，目標不在候選集（要被跳過）
    cm[target[buy & keep], week[buy & keep]] = True
    if untrained_asset is not None:
        cm[untrained_asset, :] = False
    t_end = (pd.Timestamp("2018-01-01") + pd.to_timedelta((week + 1) * 7 + 6, unit="D")).to_numpy()
    cluster = np.array([0, 0, 1, 2, 3, 4])[cid]  # 客戶 0、1 同群；客戶 5（DH）自成一群
    return s3.Prep(ev, cid, week, target, cid == DH_CID, t_end, np.zeros(n, np.int8), cm, lambda c, w, a: (c + w + a) % 3 == 0, cluster)


def make_masks(prep: s3.Prep) -> s3.Masks:
    w, dh = prep.week, prep.is_dh
    return s3.Masks(train=(w <= 18) & ~dh, cal=(w >= 19) & (w <= 25) & ~dh, ev=(w >= 26) & (w <= 32) & ~dh, dh_extra=(w >= 19) & dh)


def make_net(seed: int = 0):
    _, SeqRec = s3._nn()
    torch.manual_seed(seed)
    return SeqRec(A, np.arange(A + 1), EMB_T, HID_T)


def h_of(net, ev: s3.Events, cid, week, max_len: int = s3.MAX_LEN) -> np.ndarray:
    start, n, _ = s3.row_windows(ev, np.atleast_1d(cid), np.atleast_1d(week), max_len)
    return s3.encode_rowset(net, s3.EventTensors(ev, DEV), start, n, np.atleast_1d(week))


# ---------------------------------------------------------------------------------------------
# 事件表與視窗
# ---------------------------------------------------------------------------------------------


def test_events_sorted_by_customer_and_date_and_types():
    raw = gen_raw()
    raw["is_open"][:3] = True
    raw["date"][:3] = np.datetime64("2018-01-02")
    ev = events_of(raw)
    assert np.all(np.diff(ev.key) >= 0) and np.all(np.diff(ev.cid) >= 0)
    assert (ev.typ == s3.TYPE_OPEN).sum() == 3 and set(np.unique(ev.typ)) <= {s3.TYPE_BUY, s3.TYPE_SELL, s3.TYPE_OPEN}
    first = ev.ptr[:-1]
    assert np.all(ev.gap[first[first < len(ev)]] == 0)  # 每位客戶的第一筆沒有上一筆
    assert ev.week.max() < N_WEEKS and np.array_equal(ev.cat, CAT_OF[ev.asset])


def test_gap_and_amount_buckets():
    g = s3.gap_bucket(np.zeros(9, int), np.array([0, 1, 2, 3, 4, 5, 8, 9, 100]), np.ones(9, bool))
    assert g.tolist() == [1, 2, 3, 4, 4, 5, 5, 6, 9]
    assert s3.gap_bucket(np.array([0]), np.array([5]), np.array([False]))[0] == 0
    a = s3.amount_bucket(np.array([1.0, 99.0, 100.0, 1e5, 1e9]))
    assert a.tolist() == [0, 0, 1, 7, 7] and a.max() < s3.N_AMT


def test_window_counts_only_events_up_to_week_t_and_truncates():
    ev = events_of(gen_raw())
    for c, t in [(0, 10), (2, 20), (3, 0), (4, 33)]:
        start, n, n_all = s3.row_windows(ev, np.array([c]), np.array([t]), max_len=5)
        lo, hi = ev.ptr[c], ev.ptr[c + 1]
        expect = int((ev.week[lo:hi] <= t).sum())
        assert n_all[0] == expect and n[0] == min(expect, 5)
        idx = np.arange(start[0], start[0] + n[0])
        assert np.all(ev.cid[idx] == c) and np.all(ev.week[idx] <= t)
        assert n[0] == 0 or idx[-1] == lo + expect - 1  # 視窗的最後一筆 = 第 t 週（含）以前的最後一筆


# ---------------------------------------------------------------------------------------------
# 因果性：走真實的「列 → 視窗 → h」路徑
# ---------------------------------------------------------------------------------------------


def alter_future(raw: dict[str, np.ndarray], c: int, t: int, seed: int = 1) -> dict[str, np.ndarray]:
    """客戶 c 在第 t 週之後（week > t）的事件：換資產、改金額、改買賣、刪掉一部分，再多加幾筆。"""
    rng = np.random.default_rng(seed)
    week = ((pd.to_datetime(raw["date"]) - pd.Timestamp("2018-01-01")).days // 7).to_numpy()
    fut = (raw["cid"] == c) & (week > t)
    assert fut.any()
    out = {k: v.copy() for k, v in raw.items()}
    out["asset"][fut] = (out["asset"][fut] + 3) % A
    out["value"][fut] *= 50.0
    out["side"][fut] = 1 - out["side"][fut]
    drop = fut & (rng.random(len(fut)) < 0.3)
    extra_n = 4
    extra = {"cid": np.full(extra_n, c), "date": (pd.Timestamp("2018-01-01") + pd.to_timedelta((t + 1 + np.arange(extra_n)) * 7 + 1, unit="D")).to_numpy(),
             "asset": rng.integers(0, A, extra_n), "side": rng.integers(0, 2, extra_n), "is_open": np.zeros(extra_n, bool), "value": np.full(extra_n, 3e4)}
    return {k: np.concatenate([out[k][~drop], extra[k]]) for k in out}


@pytest.mark.parametrize("max_len", [s3.MAX_LEN, 4])
def test_causal_changing_future_events_leaves_h_and_scores_unchanged(max_len):
    raw = gen_raw()
    net = make_net()
    ev0 = events_of(raw)
    for c, t in [(0, 12), (1, 20), (3, 7)]:
        ev1 = events_of(alter_future(raw, c, t))
        assert len(ev1) != len(ev0)
        h0, h1 = h_of(net, ev0, c, t, max_len), h_of(net, ev1, c, t, max_len)
        assert np.allclose(h0, h1, atol=1e-6)
        e_out = net.E_out.detach().numpy()
        a = np.arange(A)
        s0, s1 = h0 @ e_out.T, h1 @ e_out.T
        assert np.allclose(s0, s1, atol=1e-6) and a.shape == (A,)


def test_causal_check_has_teeth_changing_week_t_or_earlier_changes_h():
    raw = gen_raw()
    net = make_net()
    ev0 = events_of(raw)
    week = ((pd.to_datetime(raw["date"]) - pd.Timestamp("2018-01-01")).days // 7).to_numpy()
    c = 1
    t = int(np.sort(week[raw["cid"] == c])[len(week[raw["cid"] == c]) // 2])  # 該客戶中間的一週，第 t 週一定有事件
    h0 = h_of(net, ev0, c, t)
    for sel in (week == t, week == t - 1, week < t):  # 第 t 週、前一週、更早的事件
        m = (raw["cid"] == c) & sel
        if not m.any():
            continue
        r2 = {k: v.copy() for k, v in raw.items()}
        r2["asset"][m] = (r2["asset"][m] + 1) % A
        r2["value"][m] *= 100.0
        assert not np.allclose(h0, h_of(net, events_of(r2), c, t), atol=1e-4)
    # 其他客戶的事件不影響這一列
    r3 = {k: v.copy() for k, v in raw.items()}
    m = raw["cid"] == 0
    r3["asset"][m] = (r3["asset"][m] + 1) % A
    assert np.allclose(h0, h_of(net, events_of(r3), c, t), atol=1e-6)


def test_query_token_gap_bucket_and_layout():
    raw = gen_raw()
    m = raw["cid"] == 2
    raw["date"][m] = raw["date"][m] + np.timedelta64(35, "D")
    ev = events_of(raw)
    et = s3.EventTensors(ev, DEV)
    c = 1
    wk = ev.week[ev.ptr[c]:ev.ptr[c + 1]]
    t_last = int(wk[len(wk) // 2])
    rows = [(c, t_last), (c, t_last + 1), (c, t_last + 2), (c, t_last + 4), (c, t_last + 30), (2, 0)]
    cid = np.array([r[0] for r in rows])
    week = np.array([r[1] for r in rows])
    start, n, n_all = s3.row_windows(ev, cid, week, max_len=5)
    asset, typ, cat, gap, amt, last = [x.numpy() for x in et.batch(start, n, week)]
    for i in range(len(rows)):
        q = last[i]
        assert q == n[i] + 1 and typ[i, q] == s3.TYPE_QUERY and typ[i, 0] == s3.TYPE_START
        assert asset[i, q] == A and cat[i, q] == s3.N_CAT - 1 and amt[i, q] == s3.N_AMT  # QUERY 的資產、類別、金額都是「沒有」
        assert (typ[i, 1:q] != s3.TYPE_QUERY).all()  # QUERY 不佔事件的名額：事件仍是 n（≤ max_len）個
    last_w = ev.week[start[:5] + n[:5] - 1]  # 每列自己視窗的最後一筆事件的週（該列 t 以前）
    assert (last_w <= week[:5]).all()
    expect = s3.gap_bucket(last_w, week[:5], np.ones(5, bool))
    assert gap[np.arange(5), last[:5]].tolist() == expect.tolist() and expect[0] == 1 and expect.max() > 1
    assert n[5] == 0 and gap[5, last[5]] == s3.N_GAP - 1  # 沒有任何事件 = 最大的桶


def test_query_token_moving_origin_week_without_new_events_changes_h():
    raw = gen_raw()
    net, ev = make_net(), events_of(raw)
    c = 1
    wk = ev.week[ev.ptr[c]:ev.ptr[c + 1]]
    w0 = next(int(w) for w in wk if int(w) + 3 < N_WEEKS and not np.any((wk > w) & (wk <= w + 3)))
    s0, n0, _ = s3.row_windows(ev, np.array([c, c, c]), np.array([w0, w0 + 2, w0 + 3]))
    assert (s0 == s0[0]).all() and (n0 == n0[0]).all()  # 三列的視窗完全一樣（沒有新事件）
    h = h_of(net, ev, np.array([c, c, c]), np.array([w0, w0 + 2, w0 + 3]))
    assert not np.allclose(h[0], h[1], atol=1e-4) and not np.allclose(h[0], h[2], atol=1e-4)  # 只有原點週變 → 靠 QUERY 的間隔，h 會變
    e_out = net.E_out.detach().numpy()
    assert not np.allclose(h[0] @ e_out.T, h[1] @ e_out.T, atol=1e-4)  # 分數也變


def test_row_with_no_events_yet_uses_start_token():
    raw = gen_raw()
    m = raw["cid"] == 2
    raw["date"][m] = raw["date"][m] + np.timedelta64(35, "D")  # 客戶 2 的第一筆事件至少在第 5 週
    net, ev = make_net(), events_of(raw)
    first_week = int(ev.week[ev.ptr[2]])
    assert first_week >= 5
    start, n, n_all = s3.row_windows(ev, np.array([2]), np.array([first_week - 1]))
    assert n[0] == 0 and n_all[0] == 0  # 視窗只有起點 token
    h = h_of(net, ev, 2, first_week - 1)
    assert h.shape == (1, HID_T) and np.isfinite(h).all()
    # 起點 token 的 h 與其他客戶、其他週（也是零事件）的相同 → 只由模型決定，不洩漏任何事件
    assert np.allclose(h, h_of(net, ev, 2, 0), atol=1e-7)


# ---------------------------------------------------------------------------------------------
# 損失
# ---------------------------------------------------------------------------------------------


def test_softmax_nll_matches_independent_loop_and_skips_unscored_targets():
    rng = np.random.default_rng(3)
    R = 30
    sc = rng.normal(size=(R, A))
    cand = rng.random((R, A)) < 0.6
    scored = np.ones(A, bool)
    scored[[2, 7]] = False
    tg = rng.integers(0, A, R)
    nll, n = s3.softmax_nll_np(sc, cand, scored, tg)
    for i in range(R):
        idx = [a for a in range(A) if cand[i, a] and scored[a]]
        assert n[i] == len(idx)
        if tg[i] in idx:
            z = math.log(sum(math.exp(sc[i, a]) for a in idx))
            assert nll[i] == pytest.approx(z - sc[i, tg[i]], abs=1e-9)
        else:
            assert np.isnan(nll[i])  # 目標不在（候選 ∩ 有分數）→ 跳過
    assert np.isnan(nll).any() and np.isfinite(nll).any()


def test_training_loss_equals_candidate_softmax_cross_entropy():
    import torch.nn.functional as F

    rng = np.random.default_rng(4)
    R = 12
    sc = rng.normal(size=(R, A)).astype(np.float32)
    cand = rng.random((R, A)) < 0.7
    tg = rng.integers(0, A, R)
    cand[np.arange(R), tg] = True
    lg = torch.as_tensor(sc).masked_fill(~torch.as_tensor(cand), float("-inf"))
    ce = float(F.cross_entropy(lg, torch.as_tensor(tg)))
    nll, _ = s3.softmax_nll_np(sc, cand, np.ones(A, bool), tg)
    assert ce == pytest.approx(float(nll.mean()), abs=1e-5)


def test_rowset_skips_targets_outside_candidates_and_counts_truncation():
    prep = make_prep()
    rows = np.flatnonzero((prep.target >= 0) & ~prep.is_dh)
    out_of_cand = ~prep.cm[prep.target[rows], prep.week[rows]]
    assert out_of_cand.any()
    rs = s3.make_rowset(prep, rows, max_len=5)
    assert rs.stats["rows_skipped_target_not_in_candidates"] == int(out_of_cand.sum())
    assert len(rs.rows) == len(rows) - int(out_of_cand.sum()) and np.all(prep.cm[rs.target, rs.week])
    assert rs.stats["rows_truncated"] > 0 and rs.n.max() <= 5
    with pytest.raises(ValueError):
        s3.make_rowset(prep, np.flatnonzero(prep.target < 0)[:3])


# ---------------------------------------------------------------------------------------------
# DH 與 2022
# ---------------------------------------------------------------------------------------------


def test_dh_rows_are_not_in_training_or_early_stopping_sets():
    prep = make_prep()
    m = make_masks(prep)
    s3.check_masks(prep, m)  # 正常的遮罩通過
    tr = s3.make_rowset(prep, np.flatnonzero(m.train & (prep.target >= 0)))
    ca = s3.make_rowset(prep, np.flatnonzero(m.cal & (prep.target >= 0)))
    assert not prep.is_dh[tr.rows].any() and not prep.is_dh[ca.rows].any()
    bad_train = s3.Masks(m.train | (prep.is_dh & (prep.week <= 18)), m.cal, m.ev, m.dh_extra)
    bad_cal = s3.Masks(m.train, m.cal | (prep.is_dh & (prep.week == 20)), m.ev, m.dh_extra)
    for bad in (bad_train, bad_cal):
        with pytest.raises(AssertionError, match="DH"):
            s3.check_masks(prep, bad)
        with pytest.raises(AssertionError):
            s3.train_fold(prep, bad, "2020Q1", False, DEV, root=Path("unused"), max_epochs=1, emb=EMB_T, hidden=HID_T)


def test_events_and_masks_after_2021_are_blocked():
    raw = gen_raw()
    raw2 = {k: v.copy() for k, v in raw.items()}
    raw2["date"][0] = np.datetime64("2022-01-03")
    with pytest.raises(AssertionError, match="2021-12-31"):
        s3.build_events(raw2["cid"], raw2["date"], raw2["asset"], raw2["side"], raw2["is_open"], raw2["value"], CAT_OF, N_CUST, 400)
    s3.build_events(raw["cid"], raw["date"], raw["asset"], raw["side"], raw["is_open"], raw["value"], CAT_OF, N_CUST, N_WEEKS)  # 合法的通過
    prep = make_prep()
    m = make_masks(prep)
    late = prep.t_end.copy()
    late[np.flatnonzero(m.ev)[0]] = np.datetime64("2022-01-09")
    p_late = s3.Prep(prep.ev, prep.cid, prep.week, prep.target, prep.is_dh, late, prep.split1, prep.cm)
    with pytest.raises(AssertionError, match="2021-12-31"):
        s3.check_masks(p_late, m)
    sp = prep.split1.copy()
    sp[np.flatnonzero(m.train)[0]] = 2
    with pytest.raises(AssertionError, match="測試期"):
        s3.check_masks(s3.Prep(prep.ev, prep.cid, prep.week, prep.target, prep.is_dh, prep.t_end, sp, prep.cm), m)
    ev_late = events_of(raw)
    ev_late.max_date = pd.Timestamp("2022-02-01")
    with pytest.raises(AssertionError, match="序列事件"):
        s3.check_masks(s3.Prep(ev_late, prep.cid, prep.week, prep.target, prep.is_dh, prep.t_end, prep.split1, prep.cm), m)


def test_needed_rows_are_buy_rows_of_masks_plus_dh_period_rows():
    prep = make_prep()
    m = make_masks(prep)
    need = s3.needed_rows(prep, m)
    assert np.all(prep.target[need] >= 0) and np.array_equal(need, np.unique(need))
    dh_buy = np.flatnonzero(m.dh_extra & (prep.target >= 0))
    assert len(dh_buy) and np.isin(dh_buy, need).all()
    assert not prep.is_dh[need][~np.isin(need, dh_buy)].any()  # 其餘都是非 DH


# ---------------------------------------------------------------------------------------------
# 訓練、存檔、讀檔
# ---------------------------------------------------------------------------------------------


def fit_small(prep: s3.Prep, m: s3.Masks, seed: int = 42, **kw):
    tr = s3.make_rowset(prep, np.flatnonzero(m.train & (prep.target >= 0)))
    ca = s3.make_rowset(prep, np.flatnonzero(m.cal & (prep.target >= 0)))
    return tr, ca, s3.fit_model(prep, tr, ca, DEV, seed=seed, max_epochs=kw.pop("max_epochs", 3), emb=EMB_T, hidden=HID_T, bs=16, **kw)


def test_fixed_seed_is_reproducible_on_cpu():
    prep = make_prep()
    m = make_masks(prep)
    _, _, f1 = fit_small(prep, m)
    _, _, f2 = fit_small(prep, m)
    _, _, f3 = fit_small(prep, m, seed=7)
    s1, s2, s3_ = f1.net.state_dict(), f2.net.state_dict(), f3.net.state_dict()
    assert all(torch.equal(s1[k], s2[k]) for k in s1)
    assert not all(torch.equal(s1[k], s3_[k]) for k in s1)
    assert [r["train_nll"] for r in f1.info["history"]] == [r["train_nll"] for r in f2.info["history"]]


def test_training_runs_and_reduces_train_loss():
    prep = make_prep()
    m = make_masks(prep)
    _, _, f = fit_small(prep, m, max_epochs=8)
    h = f.info["history"]
    assert h[-1]["train_nll"] < h[0]["train_nll"] and np.isfinite([r["cal_nll"] for r in h]).all()
    assert f.info["best_epoch"] >= 1 and f.info["epochs_run"] <= 8


def test_trained_mask_and_input_map():
    prep = make_prep()
    m = make_masks(prep)
    tr, _, f = fit_small(prep, m)
    expect = np.zeros(A, bool)
    expect[np.flatnonzero(prep.cm[:, tr.week].any(1))] = True
    assert np.array_equal(f.trained, expect) and not f.trained[9]  # 資產 9 從沒進過任何訓練列的候選集
    im = s3.input_map(prep, tr)
    used = s3.used_event_mask(len(prep.ev), tr.start, tr.n)
    seen = set(prep.ev.asset[used].tolist())
    assert all((im[a] == a) == (a in seen) for a in range(A)) and im[A] == A
    # 資產 9 的事件只出現在訓練視窗之後 → 輸入向量對到零向量（不用沒訓練過的隨機初始值）
    raw = gen_raw()
    raw["asset"] = np.where((raw["asset"] == 9) & (((pd.to_datetime(raw["date"]) - pd.Timestamp("2018-01-01")).days // 7) < 25), 8, raw["asset"])
    p2 = make_prep(raw=raw)
    tr2 = s3.make_rowset(p2, np.flatnonzero(make_masks(p2).train & (p2.target >= 0)))
    assert (p2.ev.asset == 9).any() and s3.input_map(p2, tr2)[9] == A


def test_load_scorer_matches_model_direct_and_nan_for_untrained(tmp_path):
    prep = make_prep()
    m = make_masks(prep)
    tr, ca, fit = fit_small(prep, m)
    need = s3.needed_rows(prep, m)
    start, n, _ = s3.row_windows(prep.ev, prep.cid[need], prep.week[need])
    h = s3.encode_rowset(fit.net, s3.EventTensors(prep.ev, DEV), start, n, prep.week[need])
    s3.save_fold(s3.fold_dir("2020Q1", False, True, tmp_path), fit, need, h, {"x": 1})
    score = s3.load_scorer("2020Q1", False, quick=True, root=tmp_path)
    rng = np.random.default_rng(0)
    rows = rng.choice(need, 200)
    assets = rng.integers(0, A, 200)
    got = score(rows, assets)
    with torch.no_grad():
        hd = s3.encode_rowset(fit.net, s3.EventTensors(prep.ev, DEV), *s3.row_windows(prep.ev, prep.cid[rows], prep.week[rows])[:2], prep.week[rows])
        direct = fit.net.logits(torch.as_tensor(hd)).numpy()[np.arange(200), assets]
    ok = fit.trained[assets]
    assert ok.any() and (~ok).any()
    assert got.dtype == np.float32 and np.allclose(got[ok], direct[ok], atol=1e-5)
    assert np.isnan(got[~ok]).all() and np.isfinite(got[ok]).all()  # 沒訓練過的資產 = NaN
    assert np.isnan(score(np.array([need.max() + 1]), np.array([0]))).all()  # 沒存 h 的列 = NaN
    with pytest.raises(KeyError):
        score(np.array([need.max() + 1]), np.array([0]), strict=True)
    with pytest.raises(ValueError):
        score(rows, assets[:-1])
    # DH 的列也能算分數（h 來自它自己第 t 週以前的事件）
    dh_row = np.flatnonzero(m.dh_extra & (prep.target >= 0))[0]
    assert np.isfinite(score(np.array([dh_row]), np.array([int(np.flatnonzero(fit.trained)[0])]))).all()
    # float16 存檔：差距很小
    s3.save_fold(s3.fold_dir("2020Q1", False, True, tmp_path / "f16"), fit, need, h, {"x": 1}, "float16")
    got16 = s3.load_scorer("2020Q1", False, quick=True, root=tmp_path / "f16")(rows, assets)
    assert np.allclose(got16[ok], got[ok], atol=5e-2)


def test_load_scorer_missing_files_raise_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        s3.load_scorer("2020Q1", False, quick=True, root=tmp_path)
    d = s3.fold_dir("2020Q1", True, False, tmp_path)
    d.mkdir(parents=True)
    (d / "scorer.npz").write_bytes(b"")  # 沒有完成記號 info.json → 視為不存在
    with pytest.raises(FileNotFoundError):
        s3.load_scorer("2020Q1", True, quick=False, root=tmp_path)
    assert s3.fold_dir("2021Q4", True, True, tmp_path) == tmp_path / "quick" / "2021Q4_retrain"
    assert s3.fold_dir("2021Q4", False, False, tmp_path) == tmp_path / "2021Q4"


def test_train_fold_end_to_end_resume_retrain_and_report(tmp_path):
    prep = make_prep()
    m = make_masks(prep)
    kw = dict(root=tmp_path, quick=True, max_epochs=3, emb=EMB_T, hidden=HID_T)
    with pytest.raises(FileNotFoundError):  # 重訓版需要先有非重訓版（要用它的 epoch 數）
        s3.train_fold(prep, m, "2020Q4", True, DEV, **kw)
    i0 = s3.train_fold(prep, m, "2020Q4", False, DEV, **kw)
    i1 = s3.train_fold(prep, m, "2020Q4", True, DEV, **kw)
    assert i1["best_epoch"] == i0["best_epoch"] and i1["epochs_run"] == i0["best_epoch"] and i1["retrain"] and not i0["retrain"]
    assert i0["oof"]["k"] == 3 and i0["oof"]["epochs"] == i0["best_epoch"] == i1["oof"]["epochs"] and len(i0["oof"]["parts"]) == 3
    again = s3.train_fold(prep, m, "2020Q4", False, DEV, **kw)  # 續跑：已完成的直接讀回，不重訓
    assert again["train_seconds"] == i0["train_seconds"]
    need = s3.needed_rows(prep, m)
    assert i0["h_rows"] == len(need) == i1["h_rows"]
    z0, z1 = s3.load_arrays("2020Q4", False, True, tmp_path), s3.load_arrays("2020Q4", True, True, tmp_path)
    assert np.array_equal(z0["h_rows"], need) and z0["h"].shape == (len(need), HID_T) and z1["E_out"].shape == (A, HID_T)
    rep = s3.fold_report(prep, m, "2020Q4", True, tmp_path)
    for key in ("base", "retrain"):
        for part in ("cal", "ev"):
            r = rep[key][part]
            tot = sum(r["by_prior"][nm]["rows"] for nm in s3.PRIOR_NAMES)
            assert tot == r["overall"]["rows"] and r["overall"]["nll"] > 0
            assert r["coverage"]["target_in_candidates"] <= 1.0
    with pytest.raises(AssertionError, match="DH"):  # 報告不得含 DH 的列
        s3.report_rows(prep, z0, np.flatnonzero(m.dh_extra & (prep.target >= 0)), "dh")


def test_prior_class_splits_held_prev_bought_never_bought():
    prep = make_prep()
    rows = np.flatnonzero((prep.target >= 0) & ~prep.is_dh)
    cls = s3.prior_class(prep, rows)
    held = prep.held_fn(prep.cid[rows], prep.week[rows], prep.target[rows])
    seen = prep.ev.pair_seen(prep.cid[rows], prep.target[rows], prep.week[rows], buys_only=True)
    assert np.all(cls[held] == s3.HELD) and np.all(cls[~held & seen] == s3.PREV) and np.all(cls[~held & ~seen] == s3.NEVER)
    # pair_seen 與直接掃描一致
    for i in rng_pick(rows, 15):
        c, t, a = prep.cid[i], prep.week[i], prep.target[i]
        lo, hi = prep.ev.ptr[c], prep.ev.ptr[c + 1]
        direct = bool(np.any((prep.ev.asset[lo:hi] == a) & (prep.ev.week[lo:hi] <= t)))
        direct_buy = bool(np.any((prep.ev.asset[lo:hi] == a) & (prep.ev.week[lo:hi] <= t) & (prep.ev.typ[lo:hi] == s3.TYPE_BUY)))
        one = (np.array([c]), np.array([a]), np.array([t]))
        assert bool(prep.ev.pair_seen(*one)[0]) == direct and bool(prep.ev.pair_seen(*one, buys_only=True)[0]) == direct_buy


def rng_pick(rows: np.ndarray, k: int) -> np.ndarray:
    return np.random.default_rng(0).choice(rows, k, replace=False)


# ---------------------------------------------------------------------------------------------
# 訓練列的折外分數
# ---------------------------------------------------------------------------------------------


def train_rows_of(prep: s3.Prep, m: s3.Masks, retrain: bool = False) -> np.ndarray:
    return np.flatnonzero((m.train | m.cal if retrain else m.train) & (prep.target >= 0))


def test_oof_parts_are_reproducible_group_level_and_exclude_dh():
    prep = make_prep()
    m = make_masks(prep)
    rows = train_rows_of(prep, m)
    p1, p2 = s3.oof_parts(prep.cluster[rows]), s3.oof_parts(prep.cluster[rows])
    assert np.array_equal(p1, p2) and set(p1.tolist()) == {0, 1, 2}  # 固定種子、可重現
    for c in np.unique(prep.cluster[rows]):
        assert len(np.unique(p1[prep.cluster[rows] == c])) == 1  # 同一群的所有列同一份
    assert 4 not in np.unique(prep.cluster[rows]) and not prep.is_dh[rows].any()  # DH 的群（4）不在任何一份裡
    dh_rows = np.flatnonzero(prep.is_dh & (prep.target >= 0))
    with pytest.raises(AssertionError, match="DH"):
        s3.fit_oof(prep, np.r_[rows, dh_rows], 2, DEV, emb=EMB_T, hidden=HID_T)
    prep_nc = s3.Prep(prep.ev, prep.cid, prep.week, prep.target, prep.is_dh, prep.t_end, prep.split1, prep.cm)
    with pytest.raises(ValueError):
        s3.fit_oof(prep_nc, rows, 2, DEV, emb=EMB_T, hidden=HID_T)


def test_oof_score_of_a_part_does_not_depend_on_that_parts_labels():
    prep = make_prep()
    m = make_masks(prep)
    rows = train_rows_of(prep, m)
    base = s3.fit_oof(prep, rows, 3, DEV, emb=EMB_T, hidden=HID_T)
    part = dict(zip(base["rows"].tolist(), base["part"].tolist()))
    p = 1
    tgt = prep.target.copy()
    changed = 0
    for r in rows[np.array([part[int(x)] for x in rows]) == p]:
        cand = np.flatnonzero(prep.cm[:, prep.week[r]])
        alt = cand[cand != tgt[r]]
        if len(alt):
            tgt[r] = alt[0]
            changed += 1
    assert changed > 0
    prep2 = s3.Prep(prep.ev, prep.cid, prep.week, tgt, prep.is_dh, prep.t_end, prep.split1, prep.cm, prep.held_fn, prep.cluster)
    new = s3.fit_oof(prep2, rows, 3, DEV, emb=EMB_T, hidden=HID_T)
    held = base["part"] == p
    assert np.array_equal(base["rows"], new["rows"]) and np.array_equal(base["part"], new["part"])
    # 沒看過第 p 份的折外模型 p：權重、h、有分數的遮罩全部逐位相同 → 第 p 份的列的折外分數不變
    assert np.array_equal(base["E_out"][p], new["E_out"][p]) and np.array_equal(base["b"][p], new["b"][p]) and np.array_equal(base["trained"][p], new["trained"][p])
    assert np.array_equal(base["h"][held], new["h"][held])
    # 有牙齒：別的份的模型看過第 p 份，標籤改了它們就變
    assert not np.array_equal(base["E_out"][0], new["E_out"][0]) and not np.array_equal(base["E_out"][2], new["E_out"][2])
    assert [q["rows_held_out"] for q in base["info"]["parts"]] == [int((base["part"] == q).sum()) for q in range(3)]


@pytest.mark.parametrize("retrain", [False, True])
def test_scorer_uses_oof_for_training_rows_and_full_model_for_the_rest(tmp_path, retrain):
    prep = make_prep()
    m = make_masks(prep)
    kw = dict(root=tmp_path, quick=True, max_epochs=3, emb=EMB_T, hidden=HID_T)
    info0 = s3.train_fold(prep, m, "2020Q4", False, DEV, **kw)
    if retrain:
        s3.train_fold(prep, m, "2020Q4", True, DEV, **kw)
    score = s3.load_scorer("2020Q4", retrain, True, tmp_path)
    z = s3.load_arrays("2020Q4", retrain, True, tmp_path)
    assert score.has_oof and info0["oof"]["rows"] == len(train_rows_of(prep, m))
    tr = train_rows_of(prep, m, retrain)
    has_buy = prep.target >= 0
    cal = np.flatnonzero(m.cal & has_buy)
    ev = np.flatnonzero(m.ev & has_buy)
    dh = np.flatnonzero(m.dh_extra & has_buy)
    assert np.array_equal(z["oof_rows"], tr)
    rng = np.random.default_rng(1)
    rows = np.concatenate([rng.choice(tr, 60), rng.choice(cal, 40), rng.choice(ev, 60), rng.choice(dh, 20)])
    assets = rng.integers(0, A, len(rows))
    got = score(rows, assets)  # 同一次呼叫混合
    full_only = score(rows, assets, oof=False)
    in_tr = np.isin(rows, tr)
    # 評估列、DH 列（與非重訓版的校準列）：與全量模型逐位相同（= 修改前的做法 pair_scores(全量 h, E_out, b)）
    old_way = np.full(len(rows), np.nan, np.float32)
    pos = np.searchsorted(z["h_rows"], rows)
    ok = z["trained"][assets]
    old_way[ok] = s3.pair_scores(z["h"], z["E_out"], z["b"], pos[ok], assets[ok])
    assert np.array_equal(full_only, old_way, equal_nan=True)
    assert np.array_equal(got[~in_tr], old_way[~in_tr], equal_nan=True)
    # 訓練列：用折外模型的 h、E_out、b、有分數的遮罩
    po = np.searchsorted(z["oof_rows"], rows[in_tr])
    part = z["oof_part"][po]
    exp = np.full(in_tr.sum(), np.nan, np.float32)
    for i, (pi, a) in enumerate(zip(part, assets[in_tr])):
        if z["oof_trained"][pi][a]:
            exp[i] = s3.pair_scores(z["oof_h"], z["oof_E_out"][pi], z["oof_b"][pi], po[i:i + 1], np.array([a]))[0]
    assert np.array_equal(got[in_tr], exp, equal_nan=True)
    both = np.isfinite(got[in_tr]) & np.isfinite(full_only[in_tr])
    assert both.any() and not np.allclose(got[in_tr][both], full_only[in_tr][both], atol=1e-4)  # 折外 ≠ 樣本內
    if not retrain:
        assert not np.isin(cal, tr).any()  # 非重訓版：校準列不是訓練用列，走全量模型
    else:
        assert np.isin(cal, tr).all()  # 重訓版：校準列併進訓練，走折外模型


def test_adding_oof_to_an_old_full_model_only_save_keeps_the_full_model_bitwise(tmp_path):
    prep = make_prep()
    m = make_masks(prep)
    kw = dict(root=tmp_path, quick=True, max_epochs=3, emb=EMB_T, hidden=HID_T)
    s3.train_fold(prep, m, "2020Q4", False, DEV, **kw)
    d = s3.fold_dir("2020Q4", False, True, tmp_path)
    z_new = s3.load_arrays("2020Q4", False, True, tmp_path)
    old = {k: v for k, v in z_new.items() if not k.startswith("oof_")}
    s3._put(d, "scorer.npz", **old)  # 還原成「只有全量模型」的舊存檔
    import json

    info = {k: v for k, v in json.loads((d / "info.json").read_text(encoding="utf-8")).items() if k != "oof"}
    s3._write_info(d, info)
    assert not s3.has_oof(d) and not s3.load_scorer("2020Q4", False, True, tmp_path).has_oof
    s3.train_fold(prep, m, "2020Q4", False, DEV, **kw)  # 補折外模型
    z2 = s3.load_arrays("2020Q4", False, True, tmp_path)
    assert s3.has_oof(d)
    for k, v in old.items():
        assert np.array_equal(z2[k], v), k  # 全量模型的陣列逐位相同
    for k in z_new:
        assert np.array_equal(z2[k], z_new[k]), k  # 折外部分也可重現（CPU、固定種子）


def test_report_has_train_rows_in_sample_vs_oof(tmp_path):
    prep = make_prep()
    m = make_masks(prep)
    kw = dict(root=tmp_path, quick=True, max_epochs=3, emb=EMB_T, hidden=HID_T)
    s3.train_fold(prep, m, "2020Q4", False, DEV, **kw)
    s3.train_fold(prep, m, "2020Q4", True, DEV, **kw)
    rep = s3.fold_report(prep, m, "2020Q4", True, tmp_path)
    for key in ("base", "retrain"):
        t = rep[key]["train_rows"]
        assert t["in_sample"]["overall"]["rows"] == t["oof"]["overall"]["rows"] > 0
        assert t["oof"]["overall"]["nll"] > 0 and t["in_sample"]["overall"]["nll"] > 0
    z = s3.load_arrays("2020Q4", False, True, tmp_path)
    with pytest.raises(KeyError):  # 折外報告只能給版本的訓練用列
        s3.report_rows(prep, z, np.flatnonzero(m.ev & (prep.target >= 0)), "ev", oof=True)

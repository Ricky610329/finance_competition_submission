"""scripts/experiments/far_seq.py 的測試：在很小的合成序列上檢查因果遮罩（含滯後動作的建法）、T2a 損失遮罩、形狀、評分區塊的切法、ARI/NMI。
只用 CPU；環境沒有 torch 就整個略過（預設環境不含 torch：`uv run --with torch pytest tests/test_far_seq.py`）。
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))
import far_models as fm  # noqa: E402
import far_seq as fs  # noqa: E402

DEV = torch.device("cpu")


def make_panel(n_cust=4, weeks=40, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_cust):
        n = weeks - 3 * c
        w = np.arange(n) + c
        d = {"cid": np.full(n, c), "cluster": np.full(n, c), "week": w}
        for col in fm.BEH:
            d[col] = rng.normal(size=n).astype(np.float32)
        d["y_trade"] = (rng.random(n) < 0.3).astype(np.int8)
        d["y_class"] = np.where(d["y_trade"] == 1, rng.integers(0, 3, n), -1).astype(np.int8)
        bv = rng.random((n, 3)) * (d["y_trade"] == 1)[:, None] * (d["y_class"] != 1)[:, None]
        for i, col in enumerate(fs.BV_COLS):
            d[col] = bv[:, i].astype(np.float32)
        d["split1"] = np.where(w < 25, 0, np.where(w < 32, 1, 2)).astype(np.int8)
        rows.append(pd.DataFrame(d))
    return pd.concat(rows, ignore_index=True)


@pytest.fixture(autouse=True)
def small_window(monkeypatch):
    """窗口縮小，才能在短序列上測到多個區塊與暖機。"""
    monkeypatch.setattr(fs, "WINDOW", 10)
    monkeypatch.setattr(fs, "BURN", 3)
    monkeypatch.setattr(fs, "STRIDE", 7)


def fit_prep(panel):
    return fm.Prep(fm.BEH).fit(panel[fm.BEH].to_numpy(np.float32))


def predict_all(panel, prep, model):
    X = fs.build_inputs(panel, prep)
    inv, r0, r1 = fs.customer_index(panel["cid"].to_numpy())
    n = len(panel)
    D = fs.SeqData(X, panel["y_trade"].to_numpy(), panel["y_class"].to_numpy(), np.ones(n, bool), inv, np.ones(n, bool), DEV)
    D.ar = torch.arange(fs.WINDOW)
    blocks = fs.make_blocks(r0, r1, r0)
    p1, p3, _, _ = fs.score(model, D, blocks, bs=4)
    return p1, p3


def test_lag_actions_uses_previous_row_targets_only():
    panel = make_panel()
    a = fs.lag_actions(panel["cid"].to_numpy(), panel["week"].to_numpy(), panel["y_trade"].to_numpy(), panel["y_class"].to_numpy(), panel[fs.BV_COLS].to_numpy(np.float64))
    assert a.shape == (len(panel), len(fs.ACTION_COLS))
    first = np.r_[True, panel["cid"].to_numpy()[1:] != panel["cid"].to_numpy()[:-1]]
    assert (a[first, :7] == 0).all() and (a[first, 7] == 1).all() and (a[~first, 7] == 0).all()
    yt, yc = panel["y_trade"].to_numpy(), panel["y_class"].to_numpy()
    idx = np.flatnonzero(~first)
    assert (a[idx, 0] == yt[idx - 1]).all()
    assert ((a[idx, 1] == (yc[idx - 1] == 0)) & (a[idx, 2] == (yc[idx - 1] == 1)) & (a[idx, 3] == (yc[idx - 1] == 2))).all()
    tot = a[:, 4:7].sum(1)
    assert np.all((np.abs(tot - 1) < 1e-5) | (tot == 0))


def test_causal_prediction_ignores_future_rows_and_uses_lagged_actions():
    panel = make_panel()
    prep = fit_prep(panel)
    torch.manual_seed(0)
    model = fs.SeqNet(len(fm.BEH) + len(prep.nan_cols) + len(fs.ACTION_COLS), hidden=16, layers=2).eval()
    p1, p3 = predict_all(panel, prep, model)
    assert np.isfinite(p1).all() and np.isfinite(p3).all()
    c = 0
    rows = np.flatnonzero(panel["cid"].to_numpy() == c)
    t = rows[20]  # 第 20 列
    # 1) 第 t 列以後的特徵、第 t−1 列以後的目標全部改掉：t−1 列（含）以前的預測不變
    p2 = panel.copy()
    rng = np.random.default_rng(1)
    for col in fm.BEH:
        p2.loc[rows[rows >= t], col] = rng.normal(size=int((rows >= t).sum())).astype(np.float32) * 5
    fut = rows[rows >= t - 1]
    p2.loc[fut, "y_trade"] = 1 - p2.loc[fut, "y_trade"]
    p2.loc[fut, "y_class"] = rng.integers(0, 3, len(fut)).astype(np.int8)
    for col in fs.BV_COLS:
        p2.loc[fut, col] = rng.random(len(fut)).astype(np.float32)
    q1, q3 = predict_all(p2, prep, model)
    before = rows[rows <= t - 1]
    assert np.allclose(p1[before], q1[before], atol=1e-6) and np.allclose(p3[before], q3[before], atol=1e-6)
    assert not np.allclose(p1[t], q1[t])  # 之後的列確實有變（不是測試沒有擾動到東西）
    # 2) 只改第 t−1 列的目標（= t 週發生的動作）：t 列的預測會變（動作有被當輸入、而且對齊在 t），t−1 列不變
    p3_ = panel.copy()
    p3_.loc[t - 1, "y_trade"] = 1 - p3_.loc[t - 1, "y_trade"]
    r1, _ = predict_all(p3_, prep, model)
    assert r1[t - 1] == pytest.approx(p1[t - 1], abs=1e-7)
    assert abs(r1[t] - p1[t]) > 1e-7
    # 3) 其他客戶不受影響
    other = panel["cid"].to_numpy() != c
    assert np.allclose(p1[other], q1[other], atol=1e-6)


def test_block_coverage_each_row_scored_once_with_context_cap():
    lo, hi, fl = np.array([0, 100]), np.array([30, 118]), np.array([0, 90])
    s, e, ss = fs.make_blocks(lo, hi, fl, first_len=np.array([3, 5]))
    covered = np.concatenate([np.arange(a, b + 1) for a, b in zip(ss, e)])
    assert sorted(covered.tolist()) == list(range(0, 31)) + list(range(100, 119))
    assert (e - s + 1 <= fs.WINDOW).all() and (s <= ss).all() and (ss <= e).all()
    assert (s >= np.where(e <= 30, 0, 90)).all()  # 不越過客戶第一列
    # 第一塊的長度由 first_len 決定
    assert (e[0] - ss[0] + 1) == 3


def test_masked_losses_ignore_rows_without_trade_and_unselected_rows():
    torch.manual_seed(0)
    B, T = 3, 6
    lg1 = torch.randn(B, T, requires_grad=True)
    lg3 = torch.randn(B, T, 3, requires_grad=True)
    y1 = torch.randint(0, 2, (B, T)).float()
    ycls = torch.randint(-1, 3, (B, T))
    m1 = (torch.rand(B, T) > 0.3).float()
    m2 = m1 * (ycls >= 0).float()
    l1, l2 = fs.masked_losses(lg1, lg3, y1, ycls, m1, m2)
    (l1 + l2).backward()
    assert (lg3.grad[m2 == 0] == 0).all()  # 沒有交易（或不在損失範圍）的位置，T2a 沒有梯度
    assert (lg1.grad[m1 == 0] == 0).all()
    # 手算
    ref = -(torch.log(torch.softmax(lg3.detach(), -1))[torch.arange(B)[:, None], torch.arange(T)[None, :], ycls.clamp(min=0)] * m2).sum() / m2.sum()
    assert float(l2) == pytest.approx(float(ref), rel=1e-5)
    # 全部遮掉也不會是 NaN
    z1, z2 = fs.masked_losses(lg1, lg3, y1, ycls, m1 * 0, m2 * 0)
    assert float(z1) == 0.0 and float(z2) == 0.0


def test_shapes_and_parameter_budget():
    for h, nl in fs.GRID:
        net = fs.SeqNet(40, h, nl)
        a, b = net(torch.randn(5, fs.WINDOW, 40))
        assert a.shape == (5, fs.WINDOW) and b.shape == (5, fs.WINDOW, 3)
        assert sum(p.numel() for p in net.parameters()) < 2_000_000
    _, _, hdn = net(torch.randn(2, 7, 40), return_hidden=True)
    assert hdn.shape == (2, 7, 128)


def test_train_smoke_runs_on_cpu_and_predicts_probabilities():
    panel = make_panel(n_cust=6, weeks=45)
    prep = fit_prep(panel)
    X = fs.build_inputs(panel, prep)
    inv, r0, r1 = fs.customer_index(panel["cid"].to_numpy())
    split = panel["split1"].to_numpy()
    n = len(panel)
    D = fs.SeqData(X, panel["y_trade"].to_numpy(), panel["y_class"].to_numpy(), split == 0, inv, split == 2, DEV)
    D.ar = torch.arange(fs.WINDOW)
    tr = fs.spans_for(inv, r0, split == 0)[1:]
    va = fs.spans_for(inv, r0, split == 1)[1:]
    va_rows = np.flatnonzero(split == 1)
    model, info = fs.train_model(D, tr, va, va_rows, panel["y_trade"].to_numpy(), 8, 1, 42, 2, "smoke", bs=16)
    assert info["epochs_run"] >= 1 and np.isfinite(info["best_val_logloss"])
    p1, p3, emb, cnt = fs.score(model, D, fs.make_blocks(*fs.spans_for(inv, r0, split >= 1)[1:]), want_emb=True, n_cust=len(r0))
    rows = np.flatnonzero(split >= 1)
    assert ((p1[rows] > 0) & (p1[rows] < 1)).all() and np.allclose(p3[rows].sum(1), 1, atol=1e-5)
    assert emb.shape == (len(r0), 8) and (cnt > 0).all()


def test_ari_nmi_match_sklearn_and_alignment_detects_structure():
    metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 4, 500), rng.integers(0, 3, 500)
    ari, nmi = fs.ari_nmi(a, b)
    assert ari == pytest.approx(metrics.adjusted_rand_score(a, b), abs=1e-9)
    assert nmi == pytest.approx(metrics.normalized_mutual_info_score(a, b), abs=1e-9)
    lab = rng.integers(0, 4, 400)
    risk = np.where(rng.random(400) < 0.9, lab, rng.integers(0, 4, 400))
    strata = rng.integers(0, 5, 400)
    r = fs.alignment(lab, risk, strata, perms=200)
    assert r["ari"] > r["null_global"]["ari_p95"] and r["null_global"]["p_value_ari"] < 0.05
    r0 = fs.alignment(rng.integers(0, 4, 400), rng.integers(0, 4, 400), strata, perms=200)
    assert r0["null_global"]["p_value_ari"] > 0.01


def test_span_requires_contiguous_rows():
    inv = np.array([0, 0, 0, 1, 1])
    f, la = fs.span(inv, np.array([1, 1, 0, 1, 0], bool), 2)
    assert f.tolist() == [0, 3] and la.tolist() == [1, 3]
    with pytest.raises(ValueError):
        fs.span(inv, np.array([1, 0, 1, 0, 0], bool), 2)

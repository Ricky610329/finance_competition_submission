"""scripts/experiments/far_models.py 的評估零件（不需要 sklearn、lightgbm）：群 bootstrap、log loss／Brier／ECE／AUC、配對差值、Beta 平滑、Dirichlet 平滑、
處分效果指標、回傳值的 JSON 化。模型本身（LightGBM、邏輯迴歸）由 `far_models.py --quick` 冒煙測試，這裡不訓練。
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))
import far_models as fm  # noqa: E402


def make(n=6000, k=300, seed=0):
    rng = np.random.default_rng(seed)
    cluster = rng.integers(0, k, n)
    z = rng.normal(size=n)
    p = 1 / (1 + np.exp(-(z - 2.0)))
    y = (rng.random(n) < p).astype(int)
    return cluster, y, p, z


def test_boot_point_matches_plain_formulas_and_ci_contains_it():
    cluster, y, p, _ = make()
    boot = fm.Boot(cluster, 300)
    m = fm.binary_metrics(boot, y, p)
    ll = -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
    assert m["logloss"].point == pytest.approx(ll, rel=1e-9)
    assert m["brier"].point == pytest.approx(((p - y) ** 2).mean(), rel=1e-9)
    lo, hi = m["logloss"].ci()
    assert lo < ll < hi and hi - lo < 0.1
    # 預測 = 真機率 → 校準誤差很小；AUC 與精確值（排名法）接近
    assert m["ece"].point < 0.02
    from itertools import product  # 精確 AUC（小樣本用成對比較）

    pos, neg = p[y == 1], p[y == 0]
    exact = np.mean([(a > b) + 0.5 * (a == b) for a, b in product(pos[:300], neg[:300])])
    assert abs(m["auc"].point - exact) < 0.05
    assert sum(r["n"] for r in m["reliability"]) == len(y)


def test_paired_difference_and_perfect_or_constant_scores():
    cluster, y, p, z = make(seed=1)
    boot = fm.Boot(cluster, 200)
    good = fm.binary_metrics(boot, y, p)
    const = fm.binary_metrics(boot, y, np.full(len(y), y.mean()))
    assert const["auc"].point == pytest.approx(0.5)
    gain = (const["logloss"] - good["logloss"]).to_dict()
    assert gain["value"] > 0 and gain["lo"] > 0  # 有訊號的模型贏過常數，區間排除 0
    assert (const["auc"] - const["auc"]).point == 0
    perfect = fm.binary_metrics(boot, y, np.where(y == 1, 0.99, 0.01))
    assert perfect["auc"].point == pytest.approx(1.0)
    # 同一個 Boot 的權重共用：差值的抽樣值逐一相減（配對）
    d = const["logloss"] - good["logloss"]
    assert np.allclose(d.draws, const["logloss"].draws - good["logloss"].draws)


def test_bootstrap_resamples_whole_clusters():
    cluster = np.repeat(np.arange(50), 20)
    boot = fm.Boot(cluster, 100)
    assert boot.K == 50 and boot.W.shape == (100, 50)
    assert (boot.W.sum(1) == 50).all()  # 每次抽 K 個群
    # 群內全部列一起進出：用「群內全 0 或全 1」的結果，bootstrap 平均的抽樣值只取決於群的組成
    y = (np.arange(50) % 2 == 0).repeat(20).astype(float)
    est = boot.mean(y)
    assert est.point == pytest.approx(0.5) and est.draws.std() > 0.03  # 若以列為單位重抽，標準差會小得多（約 0.011）


def test_beta_smoothing_picks_stronger_prior_when_history_is_short():
    rng = np.random.default_rng(0)
    n = rng.integers(1, 4, 20000).astype(float)  # 歷史很短
    true_p = 0.1
    k = rng.binomial(n.astype(int), true_p).astype(float)
    y = (rng.random(20000) < true_p).astype(float)
    a, grid = fm.pick_beta(y, k, n, 0.1)
    assert a >= 20 and grid[a] <= grid[1]


def test_dirichlet_smoothing_limits():
    prior = np.array([0.5, 0.3, 0.2])
    counts = np.array([[0.0, 0.0, 0.0], [90.0, 5.0, 5.0]])
    p = fm.dirichlet_own(counts, prior, 5.0)
    assert np.allclose(p[0], prior) and p[1, 0] > 0.8 and p.sum(1) == pytest.approx([1, 1])
    q = fm.dirichlet_own(np.array([[3.0, 1.0, 0.0]]), prior, 2.0, mass=np.array([4.0]))  # 比例 × 有效樣本數
    assert q.sum() == pytest.approx(1.0) and q[0, 0] > prior[0]


def test_disposition_detects_gain_over_loss_and_within_customer_week():
    rng = np.random.default_rng(3)
    n_cw = 4000
    rows = []
    for i in range(n_cw):  # 每個客戶週各一個獲利、一個虧損部位；獲利的賣出率 0.2、虧損 0.05
        for gain in (1, 0):
            rows.append((i % 400, i, 1.0 * gain, int(rng.random() < (0.2 if gain else 0.05)), i % 100))
    d = pd.DataFrame(rows, columns=["cid", "week", "is_gain", "y", "cluster"])
    boot = fm.Boot(d["cluster"].to_numpy(), 200)
    res = fm.disposition(boot, d, np.ones(len(d), bool))
    assert res["p_sell_gain"]["value"] == pytest.approx(0.2, abs=0.03) and res["p_sell_loss"]["value"] == pytest.approx(0.05, abs=0.03)
    assert res["diff_gain_minus_loss"]["lo"] > 0 and res["ratio_gain_over_loss"]["lo"] > 1
    w = res["within_customer_week"]
    assert w["n_customer_weeks"] == n_cw and w["diff_gain_minus_loss"]["lo"] > 0


def test_rj_serialises_numpy_and_nan():
    out = fm.rj({"a": np.float32(1.23456789), "b": np.array([1, 2]), "c": float("nan"), "d": [np.int64(3)], "e": np.bool_(True)}, 3)
    assert out == {"a": 1.235, "b": [1, 2], "c": None, "d": [3], "e": True}

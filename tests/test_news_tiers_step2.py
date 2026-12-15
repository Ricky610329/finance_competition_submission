"""scripts/experiments/news_tiers_step2.py：市場消息後的行為分級，步驟 2（真人近期水準加 AI 的消息反應）。全部離線，不連網、不讀 data/curated/。

檢查：
- 沿用近期只讀列 t−4 到 t−1（把 t 以後的列改成亂數，結果不變）；邊界會丟錯
- AI 乘數的對齊：m(t) = p(t) ÷ 前 4 週的平均；t < 8 沒有乘數；質感權重
- react_v2 的驗證與 5 級轉換（週數範圍、負值、和、型別）
- 最大概似擬合能還原已知參數（二項加 offset、多項的 δ）
- 移動區塊 bootstrap：形狀、可重現、判定的邊界
- real_table 對 t > 128 沒解鎖就丟錯；ceiling 拒絕 t > 128
- Runner2（續跑、無效重問一次、花費上限）、Sonnet 的替身路徑、R1 完成檢查
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))
import news_tiers_agents as na  # noqa: E402
import news_tiers_real as nt  # noqa: E402
import news_tiers_step2 as s2  # noqa: E402


# ---------------------------------------------------------------------------------------------
# 合成資料
# ---------------------------------------------------------------------------------------------

def synth_dense(T: int = 30, t0: int = 0, seed: int = 0) -> s2.Dense:
    rng = np.random.default_rng(seed)
    n = rng.integers(200, 400, size=(T, 8)).astype(float)
    k = np.floor(n * rng.uniform(0.01, 0.1, size=(T, 8)))
    W = np.zeros((T, 8, 5))
    for t in range(T):
        for c in range(8):
            kk = int(k[t, c])
            moves = rng.multinomial(kk, [0.2, 0.3, 0.3, 0.2])
            W[t, c, [0, 1, 3, 4]] = moves
            W[t, c, 2] = n[t, c] - kk
    return s2.Dense(t0, n, k, W)


# ---------------------------------------------------------------------------------------------
# 沿用近期
# ---------------------------------------------------------------------------------------------

def test_carry_forward_hand_computed():
    d = synth_dense(20)
    p, q = s2.carry_forward(d, np.array([10]))
    nn, kk = d.n[6:10].sum(0), d.k[6:10].sum(0)
    assert np.allclose(p[0], (kk + 1) / (nn + 2))
    ww = d.W[6:10][:, :, [0, 1, 3, 4]].sum(0)
    assert np.allclose(q[0], (ww + 1) / (kk[:, None] + 4))
    assert np.allclose(q[0].sum(-1), 1.0)  # 4 級權重和 = 有交易列數，所以分母 + 4 剛好歸一


def test_carry_forward_no_lookahead():
    d = synth_dense(20)
    p1, q1 = s2.carry_forward(d, np.array([8, 12]))
    d2 = s2.Dense(d.t0, d.n.copy(), d.k.copy(), d.W.copy())
    d2.n[12:], d2.k[12:], d2.W[12:] = 1e6, 1e5, 1e5  # 破壞 t = 12 以後的列（含列 12 本身）
    p2, q2 = s2.carry_forward(d2, np.array([8, 12]))
    assert np.array_equal(p1, p2) and np.array_equal(q1, q2)  # 週 12 只讀列 8 到 11；週 8 只讀列 4 到 7
    d3 = s2.Dense(d.t0, d.n.copy(), d.k.copy(), d.W.copy())
    d3.n[11] += 50
    d3.k[11] += 5
    assert not np.array_equal(p1[1], s2.carry_forward(d3, np.array([12]))[0][0])  # 列 11 是會被讀到的


def test_carry_forward_edges():
    d = synth_dense(20, t0=5)
    with pytest.raises(IndexError):
        s2.carry_forward(d, np.array([8]))  # 需要列 4 到 7，表從 5 開始
    with pytest.raises(IndexError):
        s2.carry_forward(d, np.array([30]))  # 超出表
    p, _ = s2.carry_forward(d, np.array([9, 24]))  # 24 需要列 20 到 23，表到 24
    assert p.shape == (2, 8)


def test_concat_dense_requires_adjacent():
    a, b = synth_dense(10), synth_dense(5, t0=10)
    assert s2.concat_dense(a, b).t1 == 14
    with pytest.raises(AssertionError):
        s2.concat_dense(a, synth_dense(5, t0=11))


# ---------------------------------------------------------------------------------------------
# AI 的值
# ---------------------------------------------------------------------------------------------

def synth_week_array(T: int = 40, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    X = np.full((2, 4, 3, T, 5), np.nan)
    p = rng.dirichlet([1, 1, 8, 1, 1], size=(2, 4, 3, T - 4))
    X[:, :, :, 4:] = p
    return X


def test_ai_multiplier_alignment():
    X = synth_week_array()
    tw = np.array([[0.8, 0.15, 0.05]] * 4)
    ai = s2.ai_values(X, tw)
    D = s2.weighted_levels(X, tw)
    p = 1 - D[..., 2]
    for t in (8, 9, 25, 39):
        want = np.log(p[..., t]) - np.log(p[..., t - 4:t].mean(-1))
        assert np.allclose(ai.logm[..., t], want)  # 本週 ÷ 前 4 週（t−4 到 t−1）的平均
    assert np.all(ai.logm[..., :8] == 0)  # t < 8 沒有乘數
    assert np.allclose(np.exp(ai.logm[..., 8]), p[..., 8] / p[..., 4:8].mean(-1))
    lq = np.log(ai.q)
    assert np.allclose(ai.dlogq[..., 10, :], lq[..., 10, :] - lq[..., 6:10, :].mean(-2))
    assert np.allclose(ai.q.sum(-1)[..., 4:], 1.0)
    assert ai.n_missing_p == 0 and ai.n_missing_m == 0


def test_weighted_levels_reweights_missing_texture():
    X = synth_week_array(10)
    tw = np.array([[0.5, 0.3, 0.2]] * 4)
    X[0, 1, 0, 6] = np.nan  # 一位代理人缺漏：把權重分給其餘兩種質感
    D = s2.weighted_levels(X, tw)
    w = np.array([0.3, 0.2]) / 0.5
    assert np.allclose(D[0, 1, 6], (X[0, 1, 1:, 6] * w[:, None]).sum(0))
    X[0, 1, :, 7] = np.nan  # 整週都缺：NaN，乘數當作沒有資訊（log m = 0）
    ai = s2.ai_values(X, tw)
    assert np.isnan(ai.p[0, 1, 7]) and ai.n_missing_p >= 1


def test_ai_floor_counts():
    X = synth_week_array(20)
    X[..., 12, :] = np.array([0.0, 0.0, 0.9, 0.1, 0.0])  # 3 個有動級是 0 → q 碰到下限
    ai = s2.ai_values(X, np.array([[0.8, 0.15, 0.05]] * 4))
    assert ai.n_floor_q > 0 and np.all(ai.q[..., 4:, :] > 0)


def test_build_week_array_alignment():
    agents = na.load_agents()
    rows = [{"kind": "ok", "agent": agents[3]["id"], "msg": s2.week_key(17), "probs": [0.1, 0.1, 0.6, 0.1, 0.1]},
            {"kind": "invalid", "agent": agents[3]["id"], "msg": s2.week_key(18), "probs": None}]
    X = s2.build_week_array(rows, agents, 30)
    w, r, t = na.WORDINGS.index(agents[3]["wording"]), na.RISKS.index(agents[3]["risk"]), na.TEXTURES.index(agents[3]["texture"])
    assert np.allclose(X[w, r, t, 17], [0.1, 0.1, 0.6, 0.1, 0.1]) and np.isnan(X[w, r, t, 18, 0])
    assert int(np.isnan(X[..., 0]).sum()) == 2 * 4 * 3 * 30 - 1


def test_frame_alignment_of_ai_values_to_units():
    """單位的順序是（週, 格）；AI 的值依格的風險等級對應（同一風險的賺、賠兩格用同一個值）。"""
    d = synth_dense(30)
    X = synth_week_array(30)
    ai = s2.ai_values(X, np.array([[0.8, 0.15, 0.05]] * 4))
    stim = pd.DataFrame({"t": np.arange(30), "r1": np.linspace(-0.05, 0.05, 30), "r4": np.linspace(-0.1, 0.1, 30)})
    stim["bin"] = nt.stimulus_bin(stim["r1"].to_numpy())
    f = s2.make_frame(d, np.arange(10, 14), stim, ai)
    assert len(f.n) == 4 * 8
    i = 8 * 2 + 5  # 第 3 週（t = 12）、cell 5 = 平衡 × 賺（風險 2）
    assert f.wk[i] == 2 and f.cell[i] == 5 and f.risk[i] == 2 and f.gain[i] == 1
    assert f.n[i] == d.n[12, 5] and f.k[i] == d.k[12, 5]
    assert np.isclose(f.logm["explicit"][i], ai.logm[0, 2, 12]) and np.isclose(f.logm["background"][i], ai.logm[1, 2, 12])
    assert f.logm["explicit"][i] == f.logm["explicit"][i - 1]  # 同風險的賠、賺兩格同值
    assert np.allclose(f.dlogq["explicit"][i], ai.dlogq[0, 2, 12])
    assert np.isclose(f.ret1[i], 100 * stim["r1"][12])
    assert np.allclose(f.q_cf[i], s2.carry_forward(d, np.array([12]))[1][0, 5])


# ---------------------------------------------------------------------------------------------
# react_v2
# ---------------------------------------------------------------------------------------------

def v2_text(weeks=40, shares=(0.1, 0.2, 0.3, 0.4), reason="ok") -> str:
    import json

    return json.dumps({s2.V2_WEEKS: weeks, "if_orders": dict(zip(s2.V2_KEYS, shares)), "reason": reason})


def test_v2_valid_and_conversion():
    p, reason, why = s2.validate_v2(v2_text(50, (0.1, 0.2, 0.3, 0.4)))
    assert why == "ok" and reason == "ok"
    assert np.allclose(p, [0.005, 0.01, 0.95, 0.015, 0.02]) and np.isclose(p.sum(), 1.0)  # 交易機率 0.05；各級 = 0.05 × 比例；不動 = 0.95
    p0, _, why0 = s2.validate_v2(v2_text(0, (0.25, 0.25, 0.25, 0.25)))
    assert why0 == "ok" and np.allclose(p0, [0, 0, 1, 0, 0])
    p1, _, _ = s2.validate_v2(v2_text(1000, (0, 0, 0, 1)))
    assert np.allclose(p1, [0, 0, 0, 0, 1])
    pn, _, whyn = s2.validate_v2(v2_text(100, (0.1, 0.2, 0.3, 0.41)))  # 和 1.01，在 0.02 內：除以和
    assert whyn == "ok" and np.isclose(pn.sum(), 1.0) and np.isclose(pn[4], 0.1 * 0.41 / 1.01)


@pytest.mark.parametrize("text,why", [
    (v2_text(1001), "range"), (v2_text(-1), "range"),
    (v2_text(10, (-0.1, 0.4, 0.4, 0.3)), "negative"),
    (v2_text(10, (0.1, 0.2, 0.3, 0.45)), "sum"), (v2_text(10, (0.1, 0.2, 0.3, 0.35)), "sum"),
    ("not json", "json"), ("[1, 2]", "schema"),
    ('{"weeks_with_orders_per_1000": 12.5, "if_orders": {"large_reduce": 0.25, "small_reduce": 0.25, "small_add": 0.25, "large_add": 0.25}, "reason": ""}', "schema"),
    ('{"weeks_with_orders_per_1000": true, "if_orders": {"large_reduce": 0.25, "small_reduce": 0.25, "small_add": 0.25, "large_add": 0.25}, "reason": ""}', "schema"),
    ('{"weeks_with_orders_per_1000": 10, "if_orders": {"large_reduce": 0.5, "small_reduce": 0.5, "small_add": 0}, "reason": ""}', "schema"),
    ('{"weeks_with_orders_per_1000": 10, "reason": ""}', "schema"),
])
def test_v2_invalid(text, why):
    p, _, got = s2.validate_v2(text)
    assert p is None and got == why


def test_v2_schema_shape():
    sc = s2.schema_v2()
    assert sc["required"] == [s2.V2_WEEKS, "if_orders", "reason"] and sc["additionalProperties"] is False
    assert sc["properties"][s2.V2_WEEKS]["type"] == "integer"
    assert sc["properties"]["if_orders"]["required"] == list(s2.V2_KEYS)


# ---------------------------------------------------------------------------------------------
# 擬合
# ---------------------------------------------------------------------------------------------

def test_fit_logit_recovers_known_parameters():
    rng = np.random.default_rng(1)
    N = 4000
    x1, x2 = rng.normal(size=N), rng.normal(size=N) * 5
    off = rng.normal(-3, 0.5, size=N)
    n = np.full(N, 400.0)
    true = np.array([0.3, -0.8, 0.15])
    X = np.column_stack([np.ones(N), x1, x2])
    k = rng.binomial(400, expit(X @ true + off)).astype(float)
    b = s2.fit_logit(X, k, n, off)
    assert np.allclose(b, true, atol=0.03)
    assert s2.fit_logit(X[:, :1], k, n, off).shape == (1,)  # 只有截距也能跑


def test_fit_logit_exact_constant_with_offset():
    """只有截距、offset = 0：ML 的 a 就是合併率的 logit。"""
    k, n = np.array([10.0, 30.0, 60.0]), np.array([100.0, 200.0, 300.0])
    b = s2.fit_logit(np.ones((3, 1)), k, n, np.zeros(3))
    assert np.isclose(expit(b[0]), k.sum() / n.sum(), atol=1e-8)


def test_fit_logit_collinear_columns_do_not_crash():
    rng = np.random.default_rng(2)
    x = rng.normal(size=300)
    X = np.column_stack([np.ones(300), x, 2 * x])  # 完全共線
    n = np.full(300, 100.0)
    k = rng.binomial(100, expit(0.5 * x - 2)).astype(float)
    b = s2.fit_logit(X, k, n, np.zeros(300))
    assert np.all(np.isfinite(b)) and abs(b[1] + 2 * b[2] - 0.5) < 0.1


def test_fit_delta_recovers_known_delta():
    rng = np.random.default_rng(3)
    N = 3000
    lc = np.log(rng.dirichlet([2, 3, 3, 2], size=N))
    dq = rng.normal(size=(N, 4))
    true = 0.6
    q = s2.q_model(lc, dq, true)
    Wm = np.array([rng.multinomial(20, qi) for qi in q], float)
    assert abs(s2.fit_delta(lc, dq, Wm) - true) < 0.05
    assert np.allclose(s2.q_model(lc, dq, 0.0), np.exp(lc) / np.exp(lc).sum(1, keepdims=True))  # δ = 0 就是 q_CF


def test_gamma_zero_equals_cf_plus_a():
    """γ = 0 時 AI-E 等於 CF+a（11.6 的備註）：用不帶資訊的 AI（全部週的乘數為 0）擬合，γ 的係數不影響預測。"""
    d = synth_dense(40)
    X = np.full((2, 4, 3, 40, 5), np.nan)
    X[..., 4:, :] = np.array([0.02, 0.03, 0.9, 0.04, 0.01])  # 每週都一樣 → log m = 0
    ai = s2.ai_values(X, np.array([[0.8, 0.15, 0.05]] * 4))
    stim = pd.DataFrame({"t": np.arange(40), "r1": 0.0, "r4": 0.0, "bin": 2})
    f = s2.make_frame(d, np.arange(8, 40), stim, ai)
    prm = s2.fit_all(f)
    assert np.allclose(s2.predict_binom(f, prm)["AI-E"], s2.predict_binom(f, prm)["CF+a"], atol=1e-9)


# ---------------------------------------------------------------------------------------------
# bootstrap 與判定
# ---------------------------------------------------------------------------------------------

def test_block_indices():
    idx = s2.block_indices(77)
    assert idx.shape == (2000, 77) and idx.min() >= 0 and idx.max() <= 76
    assert np.array_equal(idx, s2.block_indices(77))  # 種子 0 可重現
    assert not np.array_equal(idx, s2.block_indices(77, seed=1))
    first = idx[0, :4]
    assert np.all(np.diff(first) == 1)  # 區塊內是連續的週
    assert idx[:, 76].max() <= 76


def test_improvement_and_ci():
    idx = s2.block_indices(40)
    base = np.abs(np.random.default_rng(0).normal(10, 1, 40))
    same = s2.paired_improvement(base, base, idx)
    assert same["improvement_pct"] == 0 and same["ci"] == [0.0, 0.0]
    better = s2.paired_improvement(base * 0.9, base, idx)
    assert abs(better["improvement_pct"] - 10.0) < 1e-9 and better["ci"][0] > 9.9  # 每週都小 10%：區間很窄
    noisy = base * np.random.default_rng(5).choice([0.7, 1.3], size=40)
    noisy *= base.sum() / noisy.sum()  # 總和相同：點估計 0，區間要跨 0
    r = s2.paired_improvement(noisy, base, idx)
    assert r["ci"][0] < 0 < r["ci"][1]
    d = s2.improvement(noisy, base, idx)
    assert d.shape == (2000,)


def test_verdict_boundaries():
    assert s2.verdict_of(0.01, 0.5) == "成功"
    assert s2.verdict_of(0.0, 0.5) == "未達門檻"  # 下界剛好 0（例如 γ = 0）不算成功
    assert s2.verdict_of(0.0, 0.0) == "未達門檻"
    assert s2.verdict_of(-0.2, 0.3) == "未達門檻"
    assert s2.verdict_of(-0.5, -0.01) == "較差"
    assert s2.verdict_of(float("nan"), 0.1) == "無法判定"


# ---------------------------------------------------------------------------------------------
# 真人表的測試期鎖與 ceiling 的開發期限制
# ---------------------------------------------------------------------------------------------

def tiny_population(t_max: int = 140, n_cust: int = 6) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    rows = []
    for c in range(n_cust):
        for t in range(t_max + 1):
            rows.append((c, t, True, c % 4, c % 2, 1000.0))
    P = pd.DataFrame(rows, columns=["cid", "t", "primary", "risk", "gl", "V"])
    arr = {k: np.zeros((n_cust, t_max + 2)) for k in ("B", "S", "NB", "NS")}
    arr["B"][0, 11], arr["NB"][0, 11] = 400.0, 1  # 客戶 0 在週 11 買進 400（週 t = 10 的行為）
    arr["S"][1, 11], arr["NS"][1, 11] = 500.0, 1
    return P, arr


THR = {"t_sell": 0.30, "t_buy": 0.11}


def test_real_table_refuses_test_period_without_unlock():
    P, arr = tiny_population()
    d, _ = s2.real_table(P, arr, THR, 0, 128)  # 開發期沒問題
    assert d.t1 == 128
    with pytest.raises(s2.TestLocked):
        s2.real_table(P, arr, THR, 129, 140)
    with pytest.raises(s2.TestLocked):
        s2.real_table(P, arr, THR, 0, 129)
    d2, _ = s2.real_table(P, arr, THR, 129, 140, unlocked=True)
    assert d2.t0 == 129 and len(d2.n) == 12


def test_real_table_counts_and_levels():
    P, arr = tiny_population()
    d, allw = s2.real_table(P, arr, THR, 0, 128)
    # 客戶 0：風險 0、gl 0 → cell 0；週 t = 10 的行為是週 11 的買進 400，占 V = 1000 的 40% ≥ 11% → 大幅加碼
    assert d.k[10, 0] == 1 and d.W[10, 0, 4] == 1 and d.W[10, 0, 2] == d.n[10, 0] - 1
    # 客戶 1：風險 1、gl 1 → cell 3；賣出 500 占 50% ≥ 30% → 大幅減碼
    assert d.k[10, 3] == 1 and d.W[10, 3, 0] == 1
    assert d.k.sum() == 2 and np.allclose(d.W.sum(-1), d.n)
    assert allw["trade"][10] == 2 and allw["rows"][10] == 6


def test_real_table_excludes_unknown_risk_and_gain_loss():
    P, arr = tiny_population()
    P.loc[P["cid"] == 0, "risk"] = -1
    P.loc[P["cid"] == 1, "gl"] = -1
    d, allw = s2.real_table(P, arr, THR, 0, 20)
    assert d.k.sum() == 0 and allw["trade"].sum() == 2  # 8 格只含已知者；主要母體全部列仍算交易


def test_ceiling_refuses_test_period():
    g = pd.DataFrame({"t": [4, 5, 129], "risk": 0, "gl": 0, "n": 10.0, "trade": 1.0, "ret1": 0.0, "ret4": 0.0, "bin": 2, "cell": 0})
    with pytest.raises(AssertionError):
        s2.ceiling_core(g)
    d = synth_dense(140)
    stim = pd.DataFrame({"t": np.arange(140), "r1": 0.0, "r4": 0.0, "bin": 2})
    with pytest.raises(AssertionError):
        s2.dev_long_table(d, stim)


def test_stimulus_text_uses_step1_format():
    stim = pd.DataFrame({"t": [0, 1], "r1": [np.nan, -0.127089], "r4": [np.nan, -0.108], "bin": [-1, 0]})
    assert s2.market_for_week(stim, 1) == na.market_text("strong_drop", -0.127089, -0.108)


# ---------------------------------------------------------------------------------------------
# Runner2、Sonnet 替身、R1 完成檢查
# ---------------------------------------------------------------------------------------------

class FakePrompt:
    def __init__(self, h: str):
        self.system, self.user, self.prompt_hash = ["sys"], "user", h


def fake_setup(tmp_path, n=6):
    agents = na.load_agents()[:2]
    tasks = [na.Task(a["id"], "I0", f"D{i}", 1) for a in agents for i in range(n // 2)]
    prompts = {(t.agent, t.cond, t.msg): FakePrompt(f"h{t.key}") for t in tasks}
    return tasks, prompts, na.Store(tmp_path / "x.jsonl")


def test_runner2_retries_once_then_missing(tmp_path):
    tasks, prompts, store = fake_setup(tmp_path)
    bad_key = tasks[0].msg
    calls = {"n": 0}

    def call(prompt):
        calls["n"] += 1
        text = "garbage" if prompt.prompt_hash.endswith(f"{tasks[0].agent}|I0|{bad_key}|1") else v2_text(20)
        return {"text": text, "stop_reason": "end_turn", "model": "x", "seconds": 0, "usage": {"input": 10, "output": 10, "cache_read": 0, "cache_write": 0}}

    r = s2.Runner2(store, prompts, call, cap=None, workers=2, stage="t", validate_fn=s2.validate_v2, cost_fn=lambda u: 0.001, log=lambda s: None)
    r.run(tasks)
    assert store.state(tasks[0].key) == ("done", 2)  # 無效 2 次 → 缺漏
    assert all(store.state(t.key)[0] == "done" for t in tasks)
    assert calls["n"] == len(tasks) + 1  # 壞的那個多問 1 次
    n_ok = sum(1 for t in tasks if any(x["kind"] == "ok" for x in store.by_key[t.key]))
    assert n_ok == len(tasks) - 1
    r.run(tasks)  # 續跑：不再呼叫
    assert calls["n"] == len(tasks) + 1


def test_runner2_respects_cap(tmp_path):
    tasks, prompts, store = fake_setup(tmp_path, n=8)
    call = lambda p: {"text": v2_text(20), "stop_reason": "end_turn", "model": "x", "seconds": 0, "usage": {"input": 1, "output": 1, "cache_read": 0, "cache_write": 0}}  # noqa: E731
    r = s2.Runner2(store, prompts, call, cap=0.0035, workers=1, stage="t", validate_fn=s2.validate_v2, cost_fn=lambda u: 0.001, worst_cost=0.001, log=lambda s: None)
    r.run(tasks)
    assert store.spent() <= 0.0035 + 1e-12 and r.stop


def test_sonnet_cost_and_mock_batch(tmp_path):
    assert np.isclose(s2.sonnet_cost({"input": 1000, "output": 1000, "cache_read": 0, "cache_write": 0}), (1000 * 2 + 1000 * 10) / 1e6 * 0.5)
    tasks, prompts, store = fake_setup(tmp_path)
    s2.run_sonnet(store, tasks, prompts, "v2", tmp_path, "t", mock=True, cap=None, log=lambda s: None)
    assert all(store.state(t.key)[0] == "done" for t in tasks)
    assert all(r["kind"] == "ok" for r in store.rows) and len(store.rows) == len(tasks)
    assert all(len(k.replace("|", "_")) <= 64 for k in (t.key for t in tasks))


def test_sonnet_custom_ids_fit_batch_rules():
    agents = na.load_agents()
    ids = [t.key.replace("|", "_") for t in s2.tasks_msgs(agents, (1, 2))]
    assert max(len(i) for i in ids) <= 64 and len(set(ids)) == len(ids)
    import re

    assert all(re.fullmatch(r"[A-Za-z0-9_-]+", i) for i in ids)


def test_r1_complete_check(tmp_path):
    agents = na.load_agents()
    tasks = s2.tasks_r1(agents)
    assert len(tasks) == 4872 and tasks[0].msg == "W004" and tasks[-1].msg == "W206"
    store = na.Store(tmp_path / "r1.jsonl")
    ok, n_todo = s2.r1_complete(store, tasks)
    assert not ok and n_todo == 4872
    for t in tasks:
        store.by_key[t.key] = [{"kind": "ok"}]
    assert s2.r1_complete(store, tasks) == (True, 0)


def test_gain_minus_loss_aggregation():
    tw = np.array([[1.0, 0.0, 0.0]] * 4)
    rw = np.array([1.0, 1.0, 1.0, 1.0])
    a = np.zeros((1, 2, 4, 3, 5))
    b = np.zeros((1, 2, 4, 3, 5))
    a[..., 0] = 0.1  # 賺：大幅減碼 0.1
    b[..., 1] = 0.3  # 賠：小幅減碼 0.3
    g = s2.agg_gain_loss(a, b, tw, rw)
    assert np.allclose(g["explicit"], -0.2) and np.allclose(g["both"], -0.2)


def test_format_summary_v6_logic():
    real_json = __import__("json").loads(nt.OUT_JSON.read_text(encoding="utf-8"))
    real = na.Real(real_json)
    tw = np.array([[0.8, 0.15, 0.05]] * 4)
    R = np.zeros((2, 4, 3, 6, 2, 5))
    R[..., 2] = 0.99
    R[..., 3] = 0.01
    out = s2.format_summary(R, tw, real)
    e = out["by_wording"]["explicit"]
    assert np.isclose(e["rare_agents_m2_move_prob_mean"], 0.01)
    assert np.isclose(e["min_weighted_trade_rate"], 0.01) and np.isclose(e["d1_over_m2_trade_rate"], 1.0)
    assert e["v1_rule"]["verdict"] == "未達門檻"  # 三種質感完全一樣，分不開
    assert e["share_of_responses_with_any_move_outcome_zero"] == 1.0 and e["share_of_move_outcome_cells_zero"] == 0.75
    assert np.isclose(e["add_share_by_msg"]["D1"], 1.0)

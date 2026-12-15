"""指標：處分效果（手算）、時間加權報酬、MockAgent 的已知答案檢查。"""

import pandas as pd
import pytest

from invest.metrics import (analyze, bootstrap_disposition, compare_runs, confidence_outcomes, disposition_counts, pgr_plr,
                            returns_frame)
from invest.sim import SimConfig, Simulation


def rec(day, before, sold, aid="X", persona="P1", seg="s", rep=0):
    fills = [{"asset": a, "side": "sell", "shares": 1, "price": before[a]["price"], "gross": before[a]["price"]} for a in sold]
    return {"day": day, "agent_id": aid, "persona_id": persona, "segment": seg, "rep": rep, "confidence": 50,
            "execution": {"day": day, "positions_before": before if fills else {}, "fills": fills}}


def pos(price, cost):
    return {"shares": 10, "avg_cost": cost, "price": price}


def test_pgr_plr_by_hand():
    decisions = [
        # 第 1 天賣 A（賺）；B 帳面賠、C 帳面賺 → RG 1、PL 1、PG 1
        rec(1, {"A": pos(110, 100), "B": pos(90, 100), "C": pos(105, 100)}, ["A"]),
        # 第 2 天賣 B（賠）；C 帳面賺 → RL 1、PG 1
        rec(2, {"B": pos(80, 100), "C": pos(120, 100)}, ["B"]),
        # 第 3 天沒賣 → 不計
        rec(3, {"C": pos(130, 100)}, []),
        # 價格等於成本的不計
        rec(4, {"C": pos(100, 100), "D": pos(100, 100)}, ["C"]),
    ]
    counts = disposition_counts(decisions)
    assert counts[["RG", "RL", "PG", "PL"]].sum().to_dict() == {"RG": 1, "RL": 1, "PG": 2, "PL": 1}
    r = pgr_plr(counts)
    assert r["PGR"] == pytest.approx(1 / 3) and r["PLR"] == pytest.approx(1 / 2)
    assert r["diff"] == pytest.approx(-1 / 6) and r["ratio"] == pytest.approx(2 / 3)


def test_bootstrap_clusters_by_persona():
    decisions = [rec(1, {"A": pos(110, 100), "B": pos(90, 100)}, ["A"], aid=f"P{i}-r{r}", persona=f"P{i}", rep=r)
                 for i in range(5) for r in range(2)]
    b = bootstrap_disposition(disposition_counts(decisions), n_boot=200)
    assert b["diff"] == pytest.approx(1.0) and b["lo"] == pytest.approx(1.0) and b["hi"] == pytest.approx(1.0)


def test_returns_exclude_inflows():
    ledger = [
        {"day": 1, "agent_id": "X", "persona_id": "P", "segment": "s", "rep": 0, "nav": 110.0, "cash": 10.0,
         "equity_share": 0.9, "deposits": 100.0, "fees": 1.0, "taxes": 0.0},
        {"day": 2, "agent_id": "X", "persona_id": "P", "segment": "s", "rep": 0, "nav": 131.0, "cash": 31.0,
         "equity_share": 0.76, "deposits": 120.0, "fees": 1.0, "taxes": 0.0},
    ]
    df = returns_frame(ledger, {"X": 100.0})
    assert df["ret"].tolist() == pytest.approx([0.10, (131 - 20) / 110 - 1])
    assert df["ret_gross"].iloc[0] == pytest.approx(0.11)  # 加回當天的手續費 1 元


def test_confidence_outcomes_sign():
    market = [{"day": d, "prices": {"A": 100.0 + d}} for d in range(1, 12)]
    buy = {"day": 1, "agent_id": "X", "segment": "s", "confidence": 80,
           "execution": {"day": 1, "fills": [{"asset": "A", "side": "buy"}]}}
    sell = {"day": 2, "agent_id": "X", "segment": "s", "confidence": 20,
            "execution": {"day": 2, "fills": [{"asset": "A", "side": "sell"}]}}
    df = confidence_outcomes([buy, sell], market, horizon=5)
    assert df["fwd"].tolist() == pytest.approx([106 / 101 - 1, -(107 / 102 - 1)])


@pytest.fixture(scope="module")
def population():
    from memory.layers import load_layer
    from personas.store import load_persona_set
    return load_persona_set("tw-adult-v2"), load_layer("tw-adult-v2", "life-v2")


def test_mock_known_answer_disposition(tmp_path, population):
    """MockAgent 的處分傾向開著時 PGR − PLR 明顯為正，關掉時接近 0（區間含 0）。"""
    personas, life = population
    results = {}
    for d in (0.8, 0.0):
        cfg = SimConfig(days=60, reps=5, mock=(("disposition", d),))
        out = Simulation(cfg, out_dir=tmp_path / f"d{d}", personas=personas, life=life).run()
        results[d] = analyze(out, n_boot=500)
    on, off = results[0.8]["overall"]["disposition"], results[0.0]["overall"]["disposition"]
    assert on["diff"] > 0.15 and on["lo"] > 0
    assert abs(off["diff"]) < 0.1 and off["lo"] < 0 < off["hi"]
    table = compare_runs([results[0.8], results[0.0]])
    assert "mock" in table.columns and len(table) == 2
    # 客群與輸出齊全
    res = results[0.8]
    assert set(res["segments"]) == {"young_growth", "mid_dividend", "pre_retire", "salary_dca", "social_short"}
    assert res["reproducibility"] and res["memory_distortion"]["lessons_checked"] > 0
    assert 0 <= res["overall"]["invalid"]["rate"] < 0.05


def test_reflect_errors_show_up_as_distortion(tmp_path, population):
    personas, life = population
    cfg = SimConfig(days=30, agents_per_segment=3, mock=(("reflect_error_rate", 1.0),))
    out = Simulation(cfg, out_dir=tmp_path / "rf", personas=personas, life=life).run()
    dist = analyze(out, n_boot=50)["memory_distortion"]
    assert dist["lessons_checked"] > 0 and dist["rate"] > 0.5

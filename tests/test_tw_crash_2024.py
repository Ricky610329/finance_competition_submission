"""台灣 2024-08 急跌指標的測試（合成資料，不打網路）。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import tw_crash_2024 as tc  # noqa: E402


def _write_run(tmp: Path, crash_trade: bool, crash_side: str = "buy", invalid_day: int | None = None) -> Path:
    run = tmp / "run"
    run.mkdir()
    (run / "run.json").write_text(json.dumps({"run_id": "t", "status": "complete", "usage": {}}), encoding="utf-8")
    dec, led = [], []
    for p in range(4):
        for rep in range(2):
            aid = f"P{p}-r{rep}"
            for day in range(1, 41):
                fills = []
                if day in tc.PRE_DAYS and day % 5 == 0:  # 前 20 天裡交易 4 天
                    fills = [{"side": "buy", "gross": 1000.0}]
                if crash_trade and day in tc.CRASH_DAYS:
                    fills = [{"side": crash_side, "gross": 5000.0}]
                dec.append({"day": day, "agent_id": aid, "persona_id": f"P{p}", "segment": "s", "valid": day != invalid_day,
                            "execution": {"fills": fills}})
                led.append({"day": day, "agent_id": aid, "persona_id": f"P{p}", "segment": "s", "nav": 100000.0,
                            "positions": {"A": {"shares": 100 + (10 if day >= tc.REBOUND_DAY else 0)}}})
    (run / "decisions.jsonl").write_text("\n".join(json.dumps(x) for x in dec), encoding="utf-8")
    (run / "ledger.jsonl").write_text("\n".join(json.dumps(x) for x in led), encoding="utf-8")
    return run


def test_windows_match_preregistration():
    assert tc.CRASH_DAYS == (34, 35)
    assert tc.PRE_DAYS[0] == 14 and tc.PRE_DAYS[-1] == 33 and len(tc.PRE_DAYS) == 20
    assert tc.BASE_DAY == 33 and tc.REBOUND_DAY == 36


def test_ratios_and_net_flow(tmp_path):
    dec, led = tc.load_run(_write_run(tmp_path, crash_trade=True, crash_side="buy"))
    ps = tc.persona_sums(dec, led)
    s = tc.stats_from(ps[tc.SUM_COLS].sum())
    # 前期每天成交 4/20 = 0.2 筆；急跌日每天 1 筆 → 放大 5 倍
    assert s["S1_count_ratio"] == pytest.approx(5.0)
    assert s["S1b_any_ratio"] == pytest.approx(5.0)
    # 8 個代理人 × 2 天 × 5000 ÷ (8 × 100000)
    assert s["S2_net_over_nav"] == pytest.approx(0.1)
    assert s["S4_shares_change"] == pytest.approx(0.1)
    res = tc.bootstrap(ps, n_boot=200)
    assert tc.judge(res) == {"R1": "一致（交易放大）", "R2": "一致（淨買）", "overall": "成立"}


def test_net_sell_is_opposite(tmp_path):
    dec, led = tc.load_run(_write_run(tmp_path, crash_trade=True, crash_side="sell"))
    res = tc.bootstrap(tc.persona_sums(dec, led), n_boot=200)
    v = tc.judge(res)
    assert v["R2"].startswith("方向相反") and v["overall"] == "不成立"


def test_no_crash_trading_is_not_amplified(tmp_path):
    dec, led = tc.load_run(_write_run(tmp_path, crash_trade=False))
    res = tc.bootstrap(tc.persona_sums(dec, led), n_boot=200)
    assert res["S1_count_ratio"]["value"] == pytest.approx(0.0)
    assert tc.judge(res)["R1"] == "不一致或無法判定"
    assert tc.judge(res)["R2"].startswith("無法判定")


def test_bootstrap_resamples_personas_not_agents(tmp_path):
    dec, led = tc.load_run(_write_run(tmp_path, crash_trade=True))
    ps = tc.persona_sums(dec, led)
    assert len(ps) == 4  # 2 次重複合併在同一位人格
    assert ps["crash_ad"].tolist() == [4, 4, 4, 4]


def test_invalid_counted(tmp_path):
    dec, led = tc.load_run(_write_run(tmp_path, crash_trade=True, invalid_day=20))
    ps = tc.persona_sums(dec, led)
    assert ps["invalid"].sum() == 8 and ps["decisions"].sum() == 8 * 40


def test_main_refuses_incomplete_run(tmp_path):
    run = _write_run(tmp_path, crash_trade=True)
    (run / "run.json").write_text(json.dumps({"run_id": "t", "status": "partial"}), encoding="utf-8")
    assert tc.main([str(run), "--out", str(tmp_path / "o.json")]) == 1


def test_main_writes_json(tmp_path):
    run = _write_run(tmp_path, crash_trade=True)
    out = tmp_path / "o.json"
    assert tc.main([str(run), "--n-boot", "100", "--out", str(out)]) == 0
    j = json.loads(out.read_text(encoding="utf-8"))
    assert j["verdict"]["overall"] == "成立" and np.isfinite(j["metrics"]["S1_count_ratio"]["value"])


def test_segment_breakdown(tmp_path):
    dec, led = tc.load_run(_write_run(tmp_path, crash_trade=True, crash_side="sell"))
    b = tc.segment_breakdown(dec, led)
    s = b["by_segment"]["s"]
    assert s["personas_net_sell"] == 4 and s["personas_net_buy"] == 0
    assert s["net_over_nav"] == pytest.approx(-0.1) and s["nav_share"] == pytest.approx(1.0)
    assert s["pre_fills"] == 8 * 4 and s["pre_agent_days"] == 8 * 20
    assert b["agents_crash_net"] == {"buy": 0, "sell": 8, "zero": 0}
    assert b["by_day"][35]["net_over_nav"] == pytest.approx(-0.05)


def test_forum_mentions(tmp_path):
    run = _write_run(tmp_path, crash_trade=True)
    lines = (run / "decisions.jsonl").read_text(encoding="utf-8").splitlines()
    out = []
    for x in map(json.loads, lines):
        x["reason"] = "討論區都在喊出場" if x["agent_id"] == "P0-r0" else "照計畫"
        out.append(json.dumps(x, ensure_ascii=False))
    (run / "decisions.jsonl").write_text("\n".join(out), encoding="utf-8")
    m = tc.forum_mentions(run)
    assert m["35"]["s|buy"] == [1, 8]

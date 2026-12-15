"""旋鈕敏感度研究（docs/sim-knobs.md）：scripts/experiments/sim_knobs.py、討論區關閉的行情變體、客群變體。

不打網路、不呼叫 API。含：
- 行情 digest 不變（既有 run 要靠它載入與續跑）；討論區變體和原行情只差社群句子
- 渲染出來的 prompt：關掉討論區只改「消息」那一塊、只影響看得到社群頻道的兩群（MockAgent 不看消息，所以直接比 prompt）
- 客群變體挑到同一批人格；新旋鈕格的 run_id 和 C0 只差一個因子
- 截短的 run = 完整 run 的前綴（prompt 與決策逐天相同，含 full 記憶的反思日）；M1 到 M3 的事件數在切到第 57 天後不變
- 配對 bootstrap 用同一批索引；不可算不補值；熱圖渲染四種狀態；2024 機制檢查的判定
"""

import json
import sys
import xml.etree.ElementTree as ET
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
import sim_knobs as sk  # noqa: E402
import sim_vs_real as sv  # noqa: E402

from invest.agents import MockAgent  # noqa: E402
from invest.market import MARKETS_DIR, load_market  # noqa: E402
from invest.sim import SimConfig, Simulation, _r5  # noqa: E402

CONFIGS = ROOT / "configs" / "invest"
C0_DIR = ROOT / "outputs" / "invest" / "taiex_replay_dall_x2_llm-ehigh_mem-ledger_c0"
requires_taiex = pytest.mark.skipif(
    not (ROOT / "data/lived/taiex_daily.csv").exists(),
    reason="需先以 scripts/build_lived_data.py 抓取加權指數日收盤資料",
)


@pytest.fixture(scope="module")
def population():
    from memory.layers import load_layer
    from personas.store import load_persona_set
    return load_persona_set("tw-adult-v2"), load_layer("tw-adult-v2", "life-v2")


def yml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- 行情：digest 與變體

@requires_taiex
def test_existing_market_digests_unchanged():
    # 既有 run 的 run.json 記著這些 digest；load_sim 與續跑都要比對，改了就全部載不進來
    assert load_market("taiex_replay").digest == "0ed7ce25bdf01245"
    assert load_market("taiex_2024_crash").digest == "00eebe1a3f6a3154"


@pytest.mark.parametrize("base", ["taiex_replay", "taiex_2024_crash"])
def test_noforum_differs_from_base_only_in_social_lines(base):
    a, b = yml(MARKETS_DIR / f"{base}.yaml"), yml(MARKETS_DIR / f"{base}_noforum.yaml")
    assert b["id"] == f"{base}_noforum" and a["id"] == base
    a2, b2 = json.loads(json.dumps(a)), json.loads(json.dumps(b))
    for d in (a2, b2):
        d.pop("id")
        for mood in ("hot", "panic", "calm"):
            d["social"].pop(mood)
    assert a2 == b2  # 門檻、日期、標的、種子全部相同
    assert all(a["social"][m] for m in ("hot", "panic", "calm"))
    assert all(b["social"][m] == [] for m in ("hot", "panic", "calm"))


@requires_taiex
@pytest.mark.parametrize("base", ["taiex_replay", "taiex_2024_crash"])
def test_noforum_prices_equal_but_digest_and_id_differ(base):
    m0, m1 = load_market(base), load_market(f"{base}_noforum")
    assert np.array_equal(m0.prices, m1.prices) and np.array_equal(m0.volumes, m1.volumes) and m0.dates == m1.dates
    assert m1.forum_off and not m0.forum_off
    assert m0.digest != m1.digest and m0.id != m1.id  # 快取與 run 不會混
    assert not any(n["channel"] == "social" for r in m1.records() for n in r["news"])
    assert any(n["channel"] == "social" for r in m0.records() for n in r["news"])


def test_run_ids_differ_between_base_and_noforum():
    a = SimConfig(market="taiex_replay", agent="llm", effort="high", memory="ledger", reps=2, tag="x")
    b = SimConfig(market="taiex_replay_noforum", agent="llm", effort="high", memory="ledger", reps=2, tag="x")
    assert a.run_id != b.run_id


# ---------------------------------------------------------------- 討論區怎麼進 prompt

def day_prompts(population, market, segments="segments", day=35, memory="ledger"):
    personas, life = population
    sim = Simulation(SimConfig(market=market, segments=segments, memory=memory, agent="mock"), personas=personas, life=life, write=False)
    sim._init_state()
    info = sim.market.day_info(day, True)
    out = {}
    for a in sim.agents:
        ctx = sim._context(a, day, info, sim.market.prices_on(day), [], 0.0, _r5(info))
        rp = sim.builder.decide(ctx)
        out[a.agent_id] = (a.segment, "".join(rp.system), rp.user)
    return out


@requires_taiex
@pytest.mark.parametrize("day", [28, 35, 3])  # 恐慌、恐慌、平淡
def test_forum_lines_reach_only_social_channel_segments(population, day):
    base, off = day_prompts(population, "taiex_replay", day=day), day_prompts(population, "taiex_replay_noforum", day=day)
    market = load_market("taiex_replay")
    line = next(n["text"] for n in market.day_info(day, True)["news"] if n["channel"] == "social")
    exposed = {s["id"] for s in yml(CONFIGS / "segments.yaml")["segments"] if "social" in s["agent"]["channels"]}
    assert exposed == {"young_growth", "social_short"}
    for aid, (seg, sys_a, user_a) in base.items():
        _, sys_b, user_b = off[aid]
        assert sys_a == sys_b  # 系統提示完全相同
        if seg in exposed:
            assert user_a != user_b and line in user_a and line not in user_b
            # 差異只在「今天看到的消息」那一塊
            assert user_a.replace(f"今天看到的消息：\n\n- {line}\n", "今天沒有看到特別的消息。\n") == user_b or \
                user_a.replace(f"今天看到的消息：\n- {line}", "今天沒有看到特別的消息。") == user_b
        else:
            assert user_a == user_b  # 其他三群的 prompt 逐字相同


@requires_taiex
def test_noforum_gives_the_no_news_sentence(population):
    off = day_prompts(population, "taiex_replay_noforum", day=35)
    seg, _, user = next(v for v in off.values() if v[0] == "social_short")
    assert "今天沒有看到特別的消息" in user and "討論區" not in user.split("# 今天")[1]


# ---------------------------------------------------------------- 客群變體

def strip(cfg: dict, keys=()) -> dict:
    out = json.loads(json.dumps(cfg))
    for k in keys:
        out.pop(k, None)
    return out


@requires_taiex
def test_forumall_differs_only_in_channels_and_keeps_personas(population):
    a, b = yml(CONFIGS / "segments.yaml"), yml(CONFIGS / "segments_forumall.yaml")
    for s in (a, b):
        for seg in s["segments"]:
            seg["agent"].pop("channels")
    assert a == b
    for seg in yml(CONFIGS / "segments_forumall.yaml")["segments"]:
        assert "social" in seg["agent"]["channels"]
    d0, d1 = day_prompts(population, "taiex_replay"), day_prompts(population, "taiex_replay", "segments_forumall")
    assert list(d0) == list(d1)  # 同一批人格、同樣的順序
    for aid in d0:
        assert (d0[aid][2] == d1[aid][2]) == (d0[aid][0] in ("young_growth", "social_short"))


def test_forum_exposed_keeps_the_same_personas_as_default(population):
    a, b = yml(CONFIGS / "segments.yaml"), yml(CONFIGS / "segments_forum_exposed.yaml")
    assert strip(b, ("only_segments",)) == a and b["only_segments"] == ["young_growth", "social_short"]
    personas, life = population
    full = Simulation(SimConfig(segments="segments", agent="mock", reps=2), personas=personas, life=life, write=False).agents
    part = Simulation(SimConfig(segments="segments_forum_exposed", agent="mock", reps=2), personas=personas, life=life, write=False).agents
    expect = [x.agent_id for x in full if x.segment in ("young_growth", "social_short")]
    assert [x.agent_id for x in part] == expect and len(part) == 16
    assert {x.persona_id for x in part if x.segment == "social_short"} == {"P0020", "P0081", "P0548", "P0974"}


# ---------------------------------------------------------------- 旋鈕格

def test_cell_registry_changes_one_factor_from_c0():
    reg = sk.cell_registry()
    assert reg["base"]["run_id"] == "taiex_replay_dall_x2_llm-ehigh_mem-ledger_c0"
    base = asdict(reg["base"]["config"])
    expect = {"effort_medium": {"effort"}, "effort_low": {"effort"}, "memory_none": {"memory"}, "memory_full": {"memory"},
              "style_intuitive": {"style"}, "forum_off": {"market"}, "forum_all": {"segments"}}
    assert set(expect) == set(reg) - {"base"}
    for k, fields in expect.items():
        diff = {f for f, v in asdict(reg[k]["config"]).items() if v != base[f]} - {"tag"}
        assert diff == fields, k
        assert reg[k]["run_id"] != reg["base"]["run_id"]
    assert len({v["run_id"] for v in reg.values()}) == len(reg)  # 沒有兩格共用資料夾


# ---------------------------------------------------------------- 截短 = 前綴

class Recorder:
    """包住 MockAgent，記下每天每位代理人實際渲染出來的 prompt 與決策。"""

    kind = "mock"

    def __init__(self, builder):
        self.inner, self.builder, self.log = MockAgent(0, {}), builder, []

    def decide(self, contexts):
        replies = self.inner.decide(contexts)
        for aid, ctx in contexts.items():
            rp = self.builder.decide(ctx)
            self.log.append(("decide", ctx.day, aid, "".join(rp.system), rp.user, json.dumps(replies[aid].raw, sort_keys=True, default=str)))
        return replies

    def reflect(self, contexts):
        replies = self.inner.reflect(contexts)
        for aid, ctx in contexts.items():
            rp = self.builder.reflect(ctx)
            self.log.append(("reflect", ctx.day, aid, "".join(rp.system), rp.user, json.dumps(replies[aid].raw, sort_keys=True, default=str)))
        return replies


def record(population, until=None, **kw):
    personas, life = population
    sim = Simulation(SimConfig(**{"agent": "mock", "agents_per_segment": 1, "reps": 2, "market": "taiex_replay", **kw}), personas=personas, life=life, write=False)
    sim.agent = Recorder(sim.builder)
    sim.run(until=until)
    return sim, sim.agent.log


@requires_taiex
@pytest.mark.parametrize("memory", ["ledger", "full"])
def test_truncated_run_is_prefix_of_longer_run(population, memory):
    # full 記憶：反思日 10、20、30 都在前 35 天內；用 --until 跑的前綴和 --days 35 的短 run 逐天相同
    _, long = record(population, until=35, memory=memory)
    _, short = record(population, days=35, memory=memory)
    assert len(long) == len(short) > 0
    assert long == short
    if memory == "full":
        assert {r[1] for r in long if r[0] == "reflect"} == {10, 20, 30}
    # 比 35 天更長的 run，前 35 天也相同
    _, longer = record(population, until=50, memory=memory)
    assert [r for r in longer if r[1] <= 35] == long


@requires_taiex
def test_truncated_market_is_prefix_of_full_market():
    full, cut = load_market("taiex_replay"), load_market("taiex_replay", days=57)
    assert np.array_equal(full.prices[: cut.warmup + 58], cut.prices) and np.array_equal(full.volumes[: cut.warmup + 58], cut.volumes)
    assert full.dates[full.warmup + 57] == "2020-04-01" and full.dates[full.warmup + 58] == "2020-04-06"  # 04-02、04-03 休市


def toy_source(extra_late_trades: bool) -> sv.Source:
    bdays = pd.bdate_range("2019-10-01", "2020-07-31")
    prices = pd.DataFrame([(a, d, 100.0 - (0 if d < pd.Timestamp("2020-02-24") else 15)) for a in ("A", "B") for d in bdays], columns=["asset", "date", "close"])
    ts = pd.Timestamp
    rows = [("u1", "p1", "Aggressive", np.nan, ts("2020-01-02"), "A", "buy", 10, 1000.0, True, True),
            ("u1", "p1", "Aggressive", np.nan, ts("2020-01-13"), "A", "buy", 1, 100.0, False, True),
            ("u1", "p1", "Aggressive", np.nan, ts("2020-03-03"), "A", "sell", 1, 85.0, False, True),
            ("u1", "p1", "Aggressive", np.nan, ts("2020-03-10"), "B", "buy", 1, 85.0, False, True)]
    if extra_late_trades:
        rows += [("u1", "p1", "Aggressive", np.nan, ts("2020-05-11"), "A", "sell", 1, 90.0, False, True),
                 ("u1", "p1", "Aggressive", np.nan, ts("2020-06-01"), "B", "buy", 1, 90.0, False, True)]
    t = pd.DataFrame(rows, columns=["unit", "person", "group", "segment", "date", "asset", "side", "units", "value", "is_open", "equity"])
    persons = pd.DataFrame([{"person": "p1", "unit": "u1", "group": "Aggressive", "segment": np.nan}])
    return sv.Source("toy", t, prices, persons, ts("2020-01-02"), ts("2020-07-06"), {})


def test_cut_source_leaves_m1_to_m3_unchanged_when_window_ends_before_cut():
    full, with_late = toy_source(False), toy_source(True)
    cut_date = pd.Timestamp("2020-04-01")
    a, _ = sv.person_stats(sk.cut_source(with_late, cut_date))
    b, _ = sv.person_stats(sk.cut_source(full, cut_date))
    c, _ = sv.person_stats(full)
    cols = ["n_pre", "k_pre", "n_crash", "k_crash", "trades_crash", "sells_crash", "buys_crash", "buy_val", "dip_val"]
    assert a[cols].equals(b[cols]) and a[cols].equals(c[cols])
    cut = sk.cut_source(with_late, cut_date)
    assert cut.trades["date"].max() <= cut_date and cut.prices["date"].max() <= cut_date and cut.last_date == cut_date
    assert len(with_late.trades) == 6  # 原來源沒被改


@pytest.mark.skipif(not C0_DIR.exists(), reason="沒有 C0 的 run 輸出（outputs/ 不進 git）")
def test_c0_cut_at_57_reproduces_known_counts_and_full_run():
    d57, d120 = sk.agent_frame(C0_DIR.name, 57), sk.agent_frame(C0_DIR.name, 120)
    t57, t120 = d57[sv.COUNTS].sum(), d120[sv.COUNTS].sum()
    for col, v in {"k_pre": 77, "n_pre": 280, "k_crash": 102, "n_crash": 240, "sells_crash": 62, "trades_crash": 195, "buys_crash": 133}.items():
        assert t57[col] == v and t120[col] == v
    assert d57.attrs["day"] == 57 and len(d57) == 40 and d57["unit"].nunique() == 20
    with pytest.raises(ValueError):
        sk.agent_frame(C0_DIR.name, 121)


# ---------------------------------------------------------------- 配對 bootstrap 與不可算

def arrays(n=10, seed=0, scale=1.0):
    rng = np.random.default_rng(seed)
    a = np.zeros((n, len(sk.COLS)))
    col = {c: i for i, c in enumerate(sk.COLS)}
    a[:, col["n_pre"]], a[:, col["n_crash"]] = 14, 12
    a[:, col["k_pre"]] = rng.binomial(14, 0.25, n)
    a[:, col["k_crash"]] = rng.binomial(12, 0.35 * scale, n)
    a[:, col["trades_crash"]] = rng.integers(8, 14, n)
    a[:, col["sells_crash"]] = rng.binomial(a[:, col["trades_crash"]].astype(int), 0.3)
    a[:, col["buys_crash"]] = a[:, col["trades_crash"]] - a[:, col["sells_crash"]]
    a[:, col["buy_val"]] = a[:, col["buys_crash"]] * 1000.0
    a[:, col["dip_val"]] = a[:, col["buy_val"]] * 0.7
    a[:, col["agent_days"]], a[:, col["trade_days"]], a[:, col["value"]], a[:, col["nav_days"]] = 57, 8, 5e4, 57e5
    a[:, col["n_agents"]], a[:, col["conf_sum"]], a[:, col["conf_n"]] = 2, 120, 2
    a[:, col["RG"]], a[:, col["RL"]], a[:, col["PG"]], a[:, col["PL"]] = 2, 1, 3, 3
    return a


def test_paired_bootstrap_uses_same_indices_for_both_runs():
    a = arrays()
    res = sk.paired_compare(a, a.copy(), n_boot=300, n_adj=300, seed=3)
    for k, e in res.items():
        assert e["effect"] == 0 and e["lo"] == 0 and e["hi"] == 0, k  # 同一批人格索引 → 完全相同的輸入差恆為 0
        assert e["class"] in ("無明顯移動", "不可算") and not e["excludes_0"]
    # 只改一邊的一位人格：區間仍是配對（比各自獨立重抽窄得多），而且可重現
    b = a.copy()
    b[0, sk.COLS.index("k_crash")] += 6
    r1, r2 = sk.paired_compare(a, b, n_boot=300, n_adj=300, seed=3), sk.paired_compare(a, b, n_boot=300, n_adj=300, seed=3)
    assert r1["m1_ratio"] == r2["m1_ratio"] and r1["m1_ratio"]["effect"] > 0 and r1["m1_ratio"]["lo"] >= 0


def test_paired_compare_rejects_different_persona_sets():
    with pytest.raises(ValueError):
        sk.paired_compare(arrays(10), arrays(9), n_boot=50, n_adj=50)


def test_uncomputable_cells_are_not_imputed():
    a, b = arrays(), arrays()
    col = {c: i for i, c in enumerate(sk.COLS)}
    for c in ("trades_crash", "sells_crash", "buys_crash", "buy_val", "dip_val", "k_crash", "k_pre"):
        b[:, col[c]] = 0
    b[0, col["k_pre"]], b[0, col["trades_crash"]], b[0, col["buys_crash"]] = 1, 2, 2
    res = sk.paired_compare(a, b, n_boot=100, n_adj=100, targets={"m1_ratio": 1.66, "m2": 0.33, "m3": 0.97})
    for k in ("m1_pre", "m1_ratio", "m2", "m3"):
        e = res[k]
        assert not e["computable"] and e["effect"] is None and e["lo"] is None and e["class"] == "不可算" and not e["excludes_0"]
    assert res["trade_day_rate"]["computable"]  # 描述性指標沒受影響
    assert res["m2"]["verdict"] == "不可算"
    # 沒有日曆的行情：M1 到 M3 全部沒有定義
    nc = sk.paired_compare(a, a.copy(), calendar=False, n_boot=50, n_adj=50)
    assert not any(nc[k]["computable"] for k in ("m1_pre", "m1_ratio", "m2", "m3"))


def test_effect_class_and_verdict_rules():
    thr = 0.10
    assert sk.effect_class(0.15, 0.05, 0.25, thr, True) == "移動"
    assert sk.effect_class(0.06, 0.02, 0.09, thr, True) == "微動"
    assert sk.effect_class(0.01, -0.05, 0.07, thr, True) == "無明顯移動"
    assert sk.effect_class(0.01, -0.20, 0.25, thr, True) == "無法判定"
    assert sk.effect_class(None, None, None, thr, False) == "不可算"
    assert sk.verdict(0.12, 0.03, 0.2, 0.10) == "成功"
    assert sk.verdict(-0.3, -0.5, -0.2, 0.10) == "較差"
    assert sk.verdict(-0.02, -0.08, 0.04, 0.10) == "未達門檻"  # 非劣但不是成功
    assert sk.verdict(-0.1, -0.4, 0.2, 0.10) == "無法判定"  # 區間含 0 且跨過界線：不寫成輸
    assert sk.verdict(None, None, None, 0.10) == "不可算"


def test_aa_permutation_is_centered_and_finite():
    df = pd.DataFrame([{"unit": f"u{i}", "rep": r, **dict(zip(sk.COLS, row))} for i in range(8)
                       for r, row in enumerate(arrays(2, seed=i, scale=1.0))])
    perm = sk.aa_permutation(df, n_perm=400)
    assert perm["trade_day_rate"]["n_finite"] == 400 and perm["m1_ratio"]["sd"] > 0
    assert perm["m1_pre"]["q025"] < 0 < perm["m1_pre"]["q975"]


# ---------------------------------------------------------------- 熱圖

def fake_rows():
    a, b = arrays(), arrays(seed=1, scale=1.6)
    ok = {"block": "A", "label": "旋鈕甲", "base_label": "C0", "status": "ok", "calendar": True, "agents_base": 40, "agents_cell": 40,
          "metrics": sk.paired_compare(a, b, n_boot=100, n_adj=100, targets={"m1_ratio": 1.66, "m2": 0.33, "m3": 0.97})}
    c = b.copy()
    c[:, sk.COLS.index("trades_crash")] = 0
    c[:, sk.COLS.index("buys_crash")] = 0
    low = {"block": "A", "label": "旋鈕乙（事件太少）", "base_label": "C0", "status": "ok", "calendar": True, "agents_base": 40, "agents_cell": 40,
           "metrics": sk.paired_compare(a, c, n_boot=100, n_adj=100)}
    nocal = {"block": "B", "label": "旋鈕丙（無日曆）", "base_label": "x", "status": "ok", "calendar": False, "agents_base": 20, "agents_cell": 20,
             "metrics": sk.paired_compare(a, b, calendar=False, n_boot=100, n_adj=100)}
    missing = {"block": "B", "label": "旋鈕丁", "base_label": "C0", "status": "missing", "metrics": None}
    return [ok, low, nocal, missing]


def test_heatmap_renders_all_four_cell_states():
    svg = sk.render_heatmap_svg(fake_rows(), title="標題", subtitle="副標", notes=["家族=21", "備註"])
    root = ET.fromstring(svg)  # 是合法的 XML／SVG
    assert root.tag.endswith("svg") and "viewBox" in root.attrib
    text = "".join(root.itertext())
    for s in ("標題", "旋鈕甲", "不可算", "無定義", "尚未施測", "備註", "M2 崩盤賣出占比"):
        assert s in text
    n_cols = len(sk.METRICS)
    rects = [e for e in root.iter() if e.tag.endswith("rect") and e.attrib.get("rx") == "3" and "width" in e.attrib]
    assert len(rects) >= 4 * n_cols
    assert svg.count('fill="url(#hatch)"') >= 3  # 事件太少的格是斜線，不是顏色
    assert "＊" in svg  # 有區間排除 0 的格
    assert sk.render_heatmap_svg([], title="空") .startswith("<svg")


def test_every_cell_tooltip_is_inside_its_own_group():
    root = ET.fromstring(sk.render_heatmap_svg(fake_rows(), title="t"))
    parent = {c: p for p in root.iter() for c in p}
    titles = [e for e in root.iter() if e.tag.endswith("title")]
    assert len(titles) == 4 * len(sk.METRICS)  # 每格一個
    assert all(parent[t].tag.endswith("g") for t in titles)  # 在自己的 <g> 裡；放在根層級時瀏覽器對整張圖只顯示第一個
    assert len({"".join(t.itertext()) for t in titles}) == len(titles)


def test_forum_subset_rows_and_null_row_definitions(monkeypatch):
    reg = sk.cell_registry()
    rows = sk.forum_subset_rows(reg)
    assert [r["segments"] for r in rows] == [sk.EXPOSED_SEGS, sk.UNEXPOSED_SEGS]
    assert set(sk.EXPOSED_SEGS) | set(sk.UNEXPOSED_SEGS) == {s["id"] for s in yml(CONFIGS / "segments.yaml")["segments"]}
    assert not set(sk.EXPOSED_SEGS) & set(sk.UNEXPOSED_SEGS)
    assert [r["cell"] for r in rows] == [reg["forum_off"]["run_id"], reg["forum_all"]["run_id"]]
    # run 不存在：處理組限定列與噪音列都是「尚未施測」，不補值
    monkeypatch.setattr(sk, "INVEST_OUT", Path("/nonexistent-dir"))
    assert sk.untreated_null_row(reg, {})["status"] == "missing"
    assert all(r["status"] == "missing" for r in sk.evaluate_rows(rows))


def test_forum_check_respects_the_null_band():
    base, cell = fake_run(True), fake_run(False, seed=1)
    wide = sk.forum_check(base, cell, n_boot=200, null_band={"max_abs_D1": 0.5, "max_abs_D2": 0.5})
    assert wide["D2_social_short"]["beyond_null_band"] is False and wide["decision"]["verdict"].startswith("無法判定")
    tight = sk.forum_check(base, cell, n_boot=200, null_band={"max_abs_D1": 0.001, "max_abs_D2": 0.001})
    assert tight["D2_social_short"]["beyond_null_band"] is True and tight["decision"]["verdict"].startswith("討論區是主因")


def test_forum_null_band_has_ten_splits_and_is_small_when_nothing_differs():
    pair = fake_run(True)
    band = sk.forum_null_band(pair)
    assert len(band["splits"]) == 10
    assert band["max_abs_D2"] < 0.05  # 同設定的不同重複，S2 差很小
    eff = sk.forum_point_effects(pair, fake_run(False, seed=2))
    assert eff["D2"] > band["max_abs_D2"]  # 真的關掉賣出，效果遠超過噪音帶


def test_effect_color_is_signed_and_neutral_at_zero():
    assert sk.effect_color(0.0, 0.1)[0] == "#f0efec"
    red, blue = sk.effect_color(0.2, 0.1)[0], sk.effect_color(-0.2, 0.1)[0]
    assert red != blue and int(red[1:3], 16) > int(red[5:7], 16) and int(blue[5:7], 16) > int(blue[1:3], 16)
    assert sk.effect_color(5.0, 0.1) == sk.effect_color(0.2, 0.1)  # 超過 2 倍門檻就封頂


# ---------------------------------------------------------------- 2024 機制檢查與迴歸

def fake_run(forum_on: bool, seed=0):
    """exposed 兩群 × 4 位人格 × 6 次重複；第 34、35 天：forum_on 時 social_short 賣出、關掉時不賣。"""
    rng = np.random.default_rng(seed)
    drows, lrows = [], []
    for seg, ids in (("young_growth", ["P1", "P2", "P3", "P4"]), ("social_short", ["P5", "P6", "P7", "P8"])):
        for p in ids:
            for r in range(6):
                agent = f"{p}-r{r}"
                for day in range(14, 37):
                    n = buy = sell = 0
                    if day in (20, 25, 30) and r % 2 == 0:
                        n = 1  # 急跌前有一點交易（S1 的分母不為 0）
                    if day in (34, 35) and seg == "social_short" and forum_on:
                        n, sell = 1, 5000.0 + float(rng.integers(0, 500))
                    drows.append({"day": day, "agent": agent, "persona": p, "segment": seg, "valid": True, "n": n, "buy": float(buy), "sell": sell})
                    lrows.append({"day": day, "agent": agent, "persona": p, "segment": seg, "nav": 100000.0, "shares": 100.0})
    return pd.DataFrame(drows), pd.DataFrame(lrows)


def test_forum_check_flags_main_cause_when_selling_disappears():
    res = sk.forum_check(fake_run(True), fake_run(False, seed=1), n_boot=300)
    d2 = res["D2_social_short"]
    assert d2["S2_base"] < 0 and abs(d2["S2_cell"]) < 1e-9 and d2["effect"] > 0 and d2["lo"] > 0 and d2["personas_up"] == 4
    assert res["decision"]["verdict"].startswith("討論區是主因")
    assert res["D1_exposed_pooled"]["personas"] == 8


def test_forum_check_cannot_judge_when_nothing_changes():
    res = sk.forum_check(fake_run(True), fake_run(True, seed=1), n_boot=300)
    assert res["decision"]["verdict"].startswith("無法判定")
    assert res["D2_social_short"]["effect"] == pytest.approx(0, abs=0.02)
    assert res["D2_social_short"]["personas_up"] <= 4


def test_forum_check_requires_same_personas():
    a = fake_run(True)
    b = (a[0].assign(persona=lambda d: d["persona"] + "x", agent=lambda d: d["agent"].str.replace("-r", "x-r")), a[1].assign(persona=lambda d: d["persona"] + "x", agent=lambda d: d["agent"].str.replace("-r", "x-r")))
    with pytest.raises(ValueError):
        sk.forum_check(a, b, n_boot=50)


def test_cluster_ols_recovers_coefficients():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(20), 6)
    x = rng.integers(0, 2, len(g)).astype(float)
    y = 1.0 + 0.5 * x + rng.normal(0, 0.1, len(g)) + rng.normal(0, 0.3, 20)[g]
    res = sk.cluster_ols(y, np.column_stack([np.ones(len(g)), x]), g)
    assert abs(res["beta"][1] - 0.5) < 0.15 and res["lo"][1] < 0.5 < res["hi"][1] and res["clusters"] == 20


def test_pooled_regression_runs_on_two_cells():
    def frame(shift):
        rows = []
        for i in range(20):
            for r in range(2):
                rows.append({"unit": f"u{i}", "rep": r, "segment": ["a", "b", "c", "d", "e"][i % 5], "trade_days": 8 + shift + (i % 3), "agent_days": 57,
                             "k_pre": 2, "n_pre": 7})
        return pd.DataFrame(rows)
    res = sk.pooled_regression({"base": frame(0), "cellA": frame(4)}, "trade_day_rate")
    term = next(t for t in res["terms"] if t["term"] == "旋鈕:cellA")
    assert term["coef"] == pytest.approx(4 / 57, abs=1e-9) and term["delta_r2"] > 0 and res["clusters"] == 20


# ---------------------------------------------------------------- 階段 B：第二批人格

DRAW2_IDS = ["P0171", "P0179", "P0184", "P0195", "P0245", "P0375", "P0495", "P0534", "P0567", "P0657", "P0670", "P0675", "P0723", "P0808", "P0839",
             "P0843", "P0874", "P0940", "P0965", "P0985"]


def test_draw2_segment_files_differ_only_in_select_seed():
    a, b = yml(CONFIGS / "segments.yaml"), yml(CONFIGS / "segments_draw2.yaml")
    assert b["select_seed"] != a["select_seed"] and strip(b, ("select_seed",)) == strip(a, ("select_seed",))
    c, d = yml(CONFIGS / "segments_forumall.yaml"), yml(CONFIGS / "segments_draw2_forumall.yaml")
    assert strip(d, ("select_seed",)) == strip(c, ("select_seed",)) and d["select_seed"] == b["select_seed"]
    # draw2 的 forumall 版和 draw2 只差 channels
    for x in (b, d):
        for seg in x["segments"]:
            seg["agent"].pop("channels")
    assert b == d


def test_draw2_personas_are_disjoint_from_c0_and_frozen(population):
    personas, life = population

    def draw(name):
        return Simulation(SimConfig(segments=name, agent="mock", reps=1), personas=personas, life=life, write=False).agents

    c0, d2, d2f = draw("segments"), draw("segments_draw2"), draw("segments_draw2_forumall")
    ids0, ids2 = {a.persona_id for a in c0}, [a.persona_id for a in d2]
    assert len(ids0) == 20 and len(ids2) == 20 and len(set(ids2)) == 20
    assert not set(ids2) & ids0  # 和 C0 的 20 位完全不重疊
    assert sorted(ids2) == DRAW2_IDS  # 事先登錄的名單：種子或篩選被改動就會失敗
    assert [a.persona_id for a in d2f] == ids2
    for seg in ("young_growth", "mid_dividend", "pre_retire", "salary_dca", "social_short"):
        assert sum(1 for a in d2 if a.segment == seg) == 4
        assert {a.persona_id for a in d2 if a.segment == seg}.isdisjoint({a.persona_id for a in c0 if a.segment == seg})


def test_draw2_seed_is_the_first_disjoint_seed_above_the_default(population):
    from invest.segments import load_segments, select
    personas, life = population
    meta, segs = load_segments("segments")
    c0 = {p["persona_id"] for _, p in select(segs, personas, life, 4, int(meta["select_seed"]))}
    seed2 = yml(CONFIGS / "segments_draw2.yaml")["select_seed"]
    for seed in range(int(meta["select_seed"]) + 1, seed2):
        assert {p["persona_id"] for _, p in select(segs, personas, life, 4, seed)} & c0, seed  # 前面的種子都有重疊


def test_stage_b_registry_changes_only_segments_and_tag():
    a, b = sk.cell_registry(), sk.stage_b_registry()
    assert set(b) == set(a) - set() and b["base"]["run_id"] == "taiex_replay_dall_segments_draw2_x2_llm-ehigh_mem-ledger_knob-d2-c0"
    for key in sk.STAGE_A_KEYS:
        da, db = asdict(a[key]["config"]), asdict(b[key]["config"])
        diff = {f for f in da if da[f] != db[f]}
        assert diff == {"segments", "tag"}, key
        assert db["segments"] == ("segments_draw2_forumall" if key == "forum_all" else "segments_draw2")
        assert db["effort"] == da["effort"] and db["memory"] == da["memory"] and db["style"] == da["style"] and db["market"] == da["market"]
    assert len({v["run_id"] for v in b.values()}) == len(b) and not {v["run_id"] for v in b.values()} & {v["run_id"] for v in a.values()}
    assert "--segments segments_draw2 " in sk.cli_for(b["effort_low"]["config"]) and "--until 57" in sk.cli_for(b["effort_low"]["config"])
    assert "--market taiex_replay_noforum" in sk.cli_for(b["forum_off"]["config"])
    assert "--confirm" not in sk.cli_for(b["effort_low"]["config"], confirm=False)


def metrics_with(effects: dict[str, float | None]):
    return {k: {"computable": effects.get(k) is not None, "effect": effects.get(k)} for k in sk.PRIMARY} | {"m3": {"computable": True, "effect": 9.0}}


def test_stage_a_score_and_selection_rule():
    thr = {k: sk.METRICS[k]["thr"] for k in sk.PRIMARY}
    s = sk.stage_a_score(metrics_with({"m1_pre": -0.07, "m1_ratio": 0.15, "m2": 0.05}))
    assert s == pytest.approx(max(0.07 / thr["m1_pre"], 0.15 / thr["m1_ratio"], 0.05 / thr["m2"]))  # M3 與描述指標不算
    assert sk.stage_a_score(metrics_with({})) is None and sk.stage_a_score(None) is None
    keys = sk.STAGE_A_KEYS
    scores = {k: 0.1 * i for i, k in enumerate(keys)}  # 越後面越大
    assert sk.select_stage_b(scores) == [keys[6], keys[5], keys[4]]
    tie = {k: 1.0 for k in keys}
    assert sk.select_stage_b(tie) == keys[:3]  # 同分依固定順序
    none_last = {k: None for k in keys} | {keys[5]: 0.2, keys[2]: 0.1}
    assert sk.select_stage_b(none_last) == [keys[5], keys[2], keys[0]]  # None 排最後（其間依固定順序）
    with pytest.raises(ValueError):
        sk.select_stage_b({k: 1.0 for k in keys[:-1]})
    with pytest.raises(ValueError):
        sk.select_stage_b({**scores, "forum_off_treated": 9.0})  # 處理組限定列與噪音列不是候選


def test_replication_status_rules():
    b = lambda eff, ex, ok=True: {"computable": ok, "effect": eff, "excludes_0": ex}  # noqa: E731
    assert sk.replication_status(0.2, b(0.15, True)) == "重現"
    assert sk.replication_status(-0.2, b(-0.05, True)) == "重現"
    assert sk.replication_status(0.2, b(0.15, False)) == "方向一致、未達"  # 同號但區間含 0
    assert sk.replication_status(0.2, b(-0.15, True)) == "未重現"  # 反號：即使區間排除 0 也是未重現
    assert sk.replication_status(0.2, b(-0.01, False)) == "未重現"
    assert sk.replication_status(None, b(0.1, True)) == "不可算" and sk.replication_status(0.2, b(None, False, ok=False)) == "不可算"
    assert sk.replication_status(0.2, None) == "不可算"


def test_pooled_estimate_stacks_both_draws_for_forty_personas():
    a1, a2 = arrays(20, seed=1), arrays(20, seed=2, scale=1.5)
    b1, b2 = arrays(20, seed=3), arrays(20, seed=4, scale=1.5)
    pooled = sk.pooled_compare([(a1, a2), (b1, b2)], family=9)
    direct = sk.paired_compare(np.vstack([a1, b1]), np.vstack([a2, b2]), family=9)
    assert pooled["m1_ratio"] == direct["m1_ratio"] and pooled["m2"]["effect"] == direct["m2"]["effect"]
    only1 = sk.paired_compare(a1, a2, family=9)
    assert pooled["m1_ratio"]["cell"] != only1["m1_ratio"]["cell"]  # 合併不等於只看第一批


def test_stage_b_rows_are_missing_when_runs_do_not_exist(monkeypatch):
    monkeypatch.setattr(sk, "INVEST_OUT", Path("/nonexistent-dir"))
    rows, summary = sk.stage_b_rows(["effort_low"], {})
    assert len(rows) == 3 and all(r["status"] == "missing" for r in rows) and summary["effort_low"]["status"] == "missing"
    svg = sk.render_heatmap_svg(rows, columns=["m1_pre", "m2"], title="t")
    assert "尚未施測" in svg and ET.fromstring(svg) is not None


def test_main_prints_unicode_even_when_console_encoding_is_cp950():
    """導向檔案時主控台編碼是 cp950，印「−」「＊」會 UnicodeEncodeError；main() 一開始把 stdout 與 stderr 改成 UTF-8。"""
    import subprocess
    code = ("import sys; sys.path.insert(0, 'scripts/experiments'); sys.path.insert(0, 'src'); import sim_knobs as sk; "
            "sk.cmd_aa = lambda a: (print('效果 −0.12 ＊＊ ×1.35'), print('−', file=sys.stderr), 0)[2]; sys.argv = ['sim_knobs', 'aa']; raise SystemExit(sk.main())")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, env={**__import__("os").environ, "PYTHONIOENCODING": "cp950"}, timeout=120)
    assert r.returncode == 0, r.stderr.decode("utf-8", "replace")
    assert "效果 −0.12 ＊＊ ×1.35" in r.stdout.decode("utf-8")

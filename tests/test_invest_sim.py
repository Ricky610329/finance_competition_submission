"""模擬流程：輸出齊全、整體可重現、續跑、客群挑選、prompt 不洩漏設計假設、LLMAgent（假的 complete_many）、花費估計。

全部不打網路。
"""

import json
from pathlib import Path

import pytest

from invest.agents import LLMAgent, MockAgent
from invest.segments import PRIVATE_KEYS, build_agents, load_segments, matches
from invest.sim import FILES, SimConfig, Simulation, _r5, estimate
from llm.client import LLMResult


@pytest.fixture(scope="module")
def population():
    from memory.layers import load_layer
    from personas.store import load_persona_set
    return load_persona_set("tw-adult-v2"), load_layer("tw-adult-v2", "life-v2")


def run(tmp_path: Path, population, name="run", until=None, **kw) -> Path:
    personas, life = population
    cfg = SimConfig(**{"days": 20, "agents_per_segment": 2, **kw})
    return Simulation(cfg, out_dir=tmp_path / name, personas=personas, life=life).run(until=until)


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_outputs_complete(tmp_path, population):
    out = run(tmp_path, population)
    for name in (*FILES, "market.jsonl", "run.json", "state.json"):
        assert (out / name).exists(), name
    meta = json.loads(read(out / "run.json"))
    assert meta["status"] == "complete" and meta["days_done"] == 20 and len(meta["agents"]) == 10
    assert "invest/decide.system" in meta["prompt_versions"]
    decisions = [json.loads(x) for x in read(out / "decisions.jsonl").splitlines()]
    assert len(decisions) == 20 * 10
    assert {"reason", "confidence", "orders", "valid", "errors", "action", "execution"} <= set(decisions[0])
    ledger = [json.loads(x) for x in read(out / "ledger.jsonl").splitlines()]
    assert all(r["cash"] >= -1e-6 for r in ledger)
    memory = [json.loads(x) for x in read(out / "memory.jsonl").splitlines()]
    assert {m["day"] for m in memory} == {10, 20}


def test_reproducible(tmp_path, population):
    a, b = run(tmp_path, population, "a"), run(tmp_path, population, "b")
    for name in (*FILES, "market.jsonl"):
        assert read(a / name) == read(b / name), name
    c = run(tmp_path, population, "c", seed=1)
    assert read(a / "decisions.jsonl") != read(c / "decisions.jsonl")


def test_resume_matches_straight_run(tmp_path, population):
    straight = run(tmp_path, population, "straight")
    part = run(tmp_path, population, "resumed", until=7)
    assert json.loads(read(part / "run.json"))["status"] == "partial"
    # 模擬中斷時多寫了半天：續跑要截掉
    with (part / "decisions.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"day": 8, "agent_id": "garbage"}) + "\n")
    resumed = run(tmp_path, population, "resumed")
    for name in (*FILES, "market.jsonl"):
        assert read(straight / name) == read(resumed / name), name
    # 跑完的 run 再跑一次直接沿用
    assert run(tmp_path, population, "resumed") == resumed


def test_resume_rejects_changed_config(tmp_path, population):
    personas, life = population
    out = tmp_path / "x"
    Simulation(SimConfig(days=10, agents_per_segment=2), out_dir=out, personas=personas, life=life).run(until=3)
    with pytest.raises(RuntimeError):
        Simulation(SimConfig(days=10, agents_per_segment=2, seed=5), out_dir=out, personas=personas, life=life).run()


def test_run_id_reflects_config():
    base = SimConfig()
    assert base.run_id == "synthetic_cycle_dall_mock-s0_mem-full_rf10-k3"
    ids = {base.run_id, SimConfig(memory="none").run_id, SimConfig(mask=False).run_id,
           SimConfig(mock=(("disposition", 0.0),)).run_id, SimConfig(agent="llm", provider="ollama", model="qwen2.5:7b").run_id}
    assert len(ids) == 5
    assert "ollama-qwen2.5_7b" in SimConfig(agent="llm", provider="ollama", model="qwen2.5:7b").run_id
    with pytest.raises(ValueError):
        SimConfig(memory="all")


def test_segments_selection(population):
    personas, life = population
    meta, segs = load_segments()
    assert len(segs) >= 5
    agents = build_agents(personas, life, segs, 4, meta["select_seed"])
    assert len(agents) == 4 * len(segs)
    assert len({a.persona_id for a in agents}) == len(agents)  # 不重複
    by_id = {p["persona_id"]: p for p in personas}
    seg_by_id = {s.id: s for s in segs}
    for a in agents:
        assert matches(by_id[a.persona_id], life[a.persona_id], seg_by_id[a.segment].filter)
        assert life[a.persona_id]["investing"]
    # 固定種子
    again = build_agents(personas, life, segs, 4, meta["select_seed"])
    assert [a.persona_id for a in again] == [a.persona_id for a in agents]
    for s in segs:  # 六個面向都寫了
        assert {"age_income", "knowledge", "assets_goals", "risk", "info", "basis"} <= set(s.design) and s.design_biases


FORBIDDEN = ("偏誤", "處分", "趨避", "過度自信", "從眾", "定錨", "心理帳戶", "研究目的", "這項研究", "受試", "實驗", "行為財務", "追漲殺跌", "模擬", "競賽")


def test_prompts_do_not_leak_design(tmp_path, population):
    personas, life = population
    sim = Simulation(SimConfig(days=25, agents_per_segment=2), personas=personas, life=life, write=False)
    sim.run(until=21)
    info = sim.market.day_info(22)
    texts = []
    for a in sim.agents:
        ctx = sim._context(a, 22, info, sim.market.prices_on(22), [], 0.0, _r5(info))
        rp = sim.builder.decide(ctx)
        texts.append("\n".join(rp.system) + rp.user)
    from invest.agents import ReflectContext
    snap = sim.ledgers[sim.agents[0].agent_id].snapshot(sim.market.prices_on(21))
    rctx = ReflectContext(agent=sim.agents[0], day=21, label="第 21 天", account={"cash": 1, "positions": [], "detail": False},
                          snapshot=snap, events=[], lessons=None, traded=set(), codes=sim.market.codes)
    rp = sim.builder.reflect(rctx)
    texts.append("\n".join(rp.system) + rp.user)
    biases = [b for s in sim.segments for b in s.design_biases] + [s.name for s in sim.segments]
    for t in texts:
        for word in (*FORBIDDEN, *biases):
            assert word not in t, word
        assert "中華電信" not in t and "0050" not in t  # 遮蔽
    for a in sim.agents:
        assert not set(PRIVATE_KEYS) & set(a.setup)


def fake_complete_many(calls, bad_first=()):
    def fn(items, *, provider, model, settings, output_schema, max_tokens):
        calls.append({"ids": list(items), "provider": provider, "model": model, "effort": settings.anthropic_effort,
                      "schema": output_schema})
        out = {}
        for cid in items:
            agent = cid.split("-d")[0].split("-rf")[0]
            text = "{壞掉" if cid.endswith("-a1") and agent in bad_first else json.dumps(
                {"lessons": []} if "-rf" in cid else {"reason": "觀望", "orders": [], "confidence": 40})
            out[cid] = LLMResult(text=text, model=model or "fake", stop_reason="end_turn", input_tokens=100,
                                 output_tokens=20, cache_read_tokens=0, cache_write_tokens=0)
        return out
    return fn


def test_llm_agent_passes_provider_and_retries(tmp_path, population):
    personas, life = population
    cfg = SimConfig(days=10, agents_per_segment=1, agent="llm", provider="ollama", model="qwen2.5:7b", effort="medium")
    sim = Simulation(cfg, out_dir=tmp_path / "llm", personas=personas, life=life)
    calls = []
    first = sim.agents[0].agent_id
    sim.agent = LLMAgent(sim.builder, provider=cfg.provider, model=cfg.model, effort=cfg.effort,
                         complete_many_fn=fake_complete_many(calls, bad_first={first}))
    out = sim.run()
    assert all(c["provider"] == "ollama" and c["model"] == "qwen2.5:7b" and c["effort"] == "medium" for c in calls)
    decisions = [json.loads(x) for x in read(out / "decisions.jsonl").splitlines()]
    assert all(d["valid"] for d in decisions)
    assert {d["attempts"] for d in decisions if d["agent_id"] == first} == {2}  # 壞 JSON 重試一次
    meta = json.loads(read(out / "run.json"))
    assert meta["usage"]["calls"] == len(decisions) + 10 + 5 + 1  # 決策＋每天重試 1 次＋第 10 天的反思＋反思重試 1 次
    assert calls[0]["schema"]["properties"]["orders"]["items"]["properties"]["asset"]["enum"] == ["A", "B", "C"]


def test_llm_agent_gives_up_after_retries(tmp_path, population):
    personas, life = population
    cfg = SimConfig(days=3, agents_per_segment=1, agent="llm", memory="ledger")
    sim = Simulation(cfg, out_dir=tmp_path / "llm2", personas=personas, life=life)

    def broken(items, **kw):
        return {cid: LLMResult("not json", "fake", "end_turn", 1, 1, 0, 0) for cid in items}

    sim.agent = LLMAgent(sim.builder, retries=1, complete_many_fn=broken)
    out = sim.run()
    decisions = [json.loads(x) for x in read(out / "decisions.jsonl").splitlines()]
    assert all(not d["valid"] and d["errors"][0]["code"] == "format" and d["action"] == "hold" for d in decisions)


def test_estimate(population):
    personas, life = population
    haiku = estimate(SimConfig(days=20, agents_per_segment=2, agent="llm", effort="high"), personas=personas, life=life)
    assert haiku["decide"]["calls"] == round(20 * 10 * 1.02) and haiku["reflect"]["calls"] == round(2 * 10 * 1.02)
    assert haiku["cost_usd"] > 0 and haiku["decide"]["user_tokens_mean"] > 200
    ollama = estimate(SimConfig(days=20, agents_per_segment=2, agent="llm", provider="ollama"), personas=personas, life=life)
    assert ollama["cost_usd"] == 0 and ollama["decide"]["input_tokens"] == haiku["decide"]["input_tokens"]
    none = estimate(SimConfig(days=20, agents_per_segment=2, agent="llm", memory="none"), personas=personas, life=life)
    assert none["reflect"]["calls"] == 0 and none["decide"]["user_tokens_mean"] < haiku["decide"]["user_tokens_mean"]


def test_memory_modes_change_prompt(tmp_path, population):
    personas, life = population
    sizes = {}
    for mode in ("none", "ledger", "full"):
        sim = Simulation(SimConfig(days=25, agents_per_segment=1, memory=mode), personas=personas, life=life, write=False)
        sim.run(until=21)
        info = sim.market.day_info(22)
        a = sim.agents[0]
        user = sim.builder.decide(sim._context(a, 22, info, sim.market.prices_on(22), [], 0.0, _r5(info))).user
        sizes[mode] = user
    assert "平均成本" not in sizes["none"] and "平均成本" in sizes["ledger"]
    assert "上一次的決定" not in sizes["none"] and "上一次的決定" in sizes["ledger"]
    assert "投資心得" in sizes["full"] and "投資心得" not in sizes["ledger"]


def test_next_close_fill(tmp_path, population):
    out = run(tmp_path, population, "nc", fill="next_close", days=15)
    decisions = [json.loads(x) for x in read(out / "decisions.jsonl").splitlines()]
    placed = {(d["agent_id"], d["day"]) for d in decisions if d["pending"]}
    filled = {(d["agent_id"], d["execution"]["day"] - 1) for d in decisions if d["execution"]["fills"]}
    assert placed and filled
    assert filled <= placed  # 每筆成交都是前一天下的單
    assert all(not d["execution"]["fills"] for d in decisions if d["day"] == 1)  # 第 1 天下的單第 2 天才成交


def test_style_and_tendencies_switches():
    # 第二批（2026-11-15）：作答風格與客群傾向，預設關閉、run_id 要分得開
    base = SimConfig()
    assert "style" not in base.run_id and "tend" not in base.run_id
    assert SimConfig(style="intuitive").run_id.endswith("style-intuitive")
    assert SimConfig(tendencies=True).run_id.endswith("tend")
    from invest.segments import load_segments, setup
    _, segs = load_segments()
    assert all(setup(s)["tendency"] for s in segs)  # 每群都有白話描述
    for s in segs:  # 描述裡不點名偏誤
        assert not any(w in setup(s)["tendency"] for w in ("處分", "偏誤", "效應", "bias"))

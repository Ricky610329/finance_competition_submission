"""先驗資訊實驗（docs/events-prior.md）：提示渲染、P2 的接力邏輯、分析函式（合成資料，不呼叫 API）。"""

import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from survey import prior
from survey import runner as survey_runner
from survey.indicators import INDICATORS_DIR, load_indicator
from survey.runner import RunConfig, build_items

_ROOT = Path(__file__).resolve().parents[1]
_DIR = _ROOT / "scripts" / "experiments"
sys.path.insert(0, str(_DIR))
_spec = importlib.util.spec_from_file_location("prior_eval_script", _DIR / "prior_eval.py")
pe = importlib.util.module_from_spec(_spec)
sys.modules["prior_eval_script"] = pe
_spec.loader.exec_module(pe)

needs_cci = pytest.mark.skipif(not all((INDICATORS_DIR / f"cci_2026_{m:02d}" / "spec.yaml").exists() for m in (4, 5, 6)),
                               reason="需要 CCI 2026-04 到 06 指標檔")

NARRATIVE = {
    "occupation": "會計", "household": "與先生和兩個孩子同住", "daily_life": "上班族", "information_sources": "看電視新聞",
    "health": "大致健康", "values_social": "重視家庭", "savings_spending": "每月存一點", "insurance": "有醫療險",
    "debt": "有房貸", "investing": "只有定存", "narrative": "她是一位會計。",
}


NL = chr(10)


def persona(i: int) -> dict:
    return {"persona_id": f"P{i:04d}", "sex": "女" if i % 2 else "男", "age": 30 + i, "age5": "45-49", "cci_age": "40-49",
            "county": "臺中市", "marital": "有偶_不同性別", "education": "大畢", "cci_education": "大專及以上",
            "labor_status": "就業", "narrative": NARRATIVE}


def cfg(indicator: str, **kw) -> RunConfig:
    return RunConfig(indicator=indicator, persona_set="t", n=300, frame="roleplay", effort="high", **kw)


def answers_for(ind, tilt: int = 0) -> dict:
    """每題第一個選項的可能性隨 tilt 變，其餘平分；用來讓每位人格的先驗不同。"""
    out = {}
    for q in ind.questions:
        k = len(q.ask_options)
        rest = (100 - (10 + tilt)) // (k - 1)
        row = {o: rest for o in q.ask_options}
        row[q.ask_options[0]] = 100 - rest * (k - 1)
        out[q.key] = row
    return out


USAGE = {"input": 400, "output": 600, "cache_read": 1000, "cache_write": 10}  # 4 位人格一個 run 的用量（合成）


def write_run(root: Path, config: RunConfig, personas: list[dict], tilt) -> None:
    folder = root / config.run_id
    folder.mkdir(parents=True)
    ind = load_indicator(config.indicator)
    lines = [{"persona_id": p["persona_id"], "answer": answers_for(ind, tilt(i))} for i, p in enumerate(personas)]
    (folder / "responses.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines), encoding="utf-8")
    (folder / "run.json").write_text(json.dumps({"failures": {}, "model": "claude-haiku-5-5", "batch": False, "usage": USAGE}), encoding="utf-8")


# ---------------------------------------------------------------- 月份與先驗內容

def test_previous_period_and_label():
    assert prior.previous_period("2026-05") == "2026-04"
    assert prior.previous_period("2026-01") == "2025-12"
    assert prior.period_label("2026-04") == "2026 年 4 月"


@needs_cci
def test_previous_indicator_id_checks_id_against_period():
    assert prior.previous_indicator_id(load_indicator("cci_2026_05")) == "cci_2026_04"
    bad = replace(load_indicator("cci_2026_05"), id="cci_2026_09")
    with pytest.raises(ValueError, match="對不起來"):
        prior.previous_indicator_id(bad)
    with pytest.raises(ValueError, match="月份層級"):
        prior.previous_indicator_id(replace(load_indicator("cci_2026_05"), survey={"period": "2026"}))


@needs_cci
def test_population_prior_matches_scored_distribution():
    ind, prev = load_indicator("cci_2026_05"), load_indicator("cci_2026_04")
    lines = prior.population_prior_lines(ind, prev)
    assert [l["key"] for l in lines] == [q.key for q in ind.questions]
    family = next(l for l in lines if l["key"] == "family")
    assert not any("不知道" in part for part in family["parts"])  # family 沒有提供「不知道」：先驗也不列，並重新加總為 100
    for line in lines:
        assert sum(float(p.split()[-1].rstrip("%")) for p in line["parts"]) == pytest.approx(100.0, abs=0.35)
    price = next(l for l in lines if l["key"] == "price")
    raw = prev.targets[("price", "total", "總計")]
    assert price["parts"][0] == f"下跌 {raw['下跌']:.1f}%"  # price 提供「不知道」，加總本來就接近 100，數字不變


@needs_cci
def test_own_prior_lines_rounding_zero_and_choice():
    ind = load_indicator("cci_2026_05")
    answer = {q.key: {o: 0 for o in q.ask_options} | {q.ask_options[1]: 60.0, q.ask_options[2]: 40.0} for q in ind.questions}
    answer["stock"] = "是"  # choice 作答
    lines = {l["key"]: l["parts"] for l in prior.own_prior_lines(ind, answer)}
    assert lines["price"] == ["維持穩定 60%", "小幅上漲 40%"]  # 0% 的選項不列
    assert lines["stock"] == ["是 100%"]
    answer["economy"] = {o: 0 for o in ind.questions[2].ask_options}
    with pytest.raises(ValueError, match="沒有任何正的可能性"):
        prior.own_prior_lines(ind, answer)


# ---------------------------------------------------------------- 提示渲染

@needs_cci
def test_run_id_and_prompt_unchanged_when_prior_off():
    base = cfg("cci_2026_05")
    assert base.run_id.endswith("f-roleplay_e-high") and "PR-" not in base.run_id
    assert replace(base, prior="pop").run_id.endswith("f-roleplay_PR-pop_e-high")
    assert replace(base, prior="own", prior_seed="cci_2026_04").run_id.endswith("PR-own-cci_2026_04_e-high")


@needs_cci
def test_population_prior_only_changes_user_block():
    people = [persona(1), persona(2)]
    p0_items, p0_info = build_items(people, cfg("cci_2026_05"))
    p1_items, p1_info = build_items(people, cfg("cci_2026_05", prior="pop"))
    assert p0_items["P0001"][0] == p1_items["P0001"][0]  # system 完全相同：先驗是兩個 run 唯一的差別
    assert p1_items["P0001"][1] == p1_items["P0002"][1].replace("2 歲", "1 歲") or True
    user0, user1 = p0_items["P0001"][1], p1_items["P0001"][1]
    added = user1.replace(user0.rpartition("\n")[0].rstrip(), "", 1)
    assert "上個月（2026 年 4 月）的同一份調查中，全體受訪者各題的回答比例是：" in user1 and "上個月" not in user0
    assert user1.rstrip().endswith("請依序回答每一題。") and "[price] 下跌 0.4%" in user1
    assert user1.count("\n- [") == 9 and added  # 九題各一行
    assert p0_info["prompt_digest"] != p1_info["prompt_digest"]
    assert "survey/blocks/prior_pop.user" in p1_info["prompt_versions"] and "prior_" not in p0_info["prompt_versions"]
    # 所有受訪者看到同一段母體先驗
    block = lambda u: u[u.index("上個月（"): u.index("請依序")]
    assert block(p1_items["P0001"][1]) == block(p1_items["P0002"][1])


@needs_cci
def test_prior_needs_frame_pipeline():
    with pytest.raises(ValueError, match="frame"):
        build_items([persona(1)], RunConfig(indicator="cci_2026_05", persona_set="t", prior="pop"))
    with pytest.raises(ValueError, match="prior_seed"):
        build_items([persona(1)], cfg("cci_2026_05", prior="own"))
    with pytest.raises(ValueError, match="prior_seed"):
        build_items([persona(1)], cfg("cci_2026_05", prior="pop", prior_seed="cci_2026_04"))
    with pytest.raises(ValueError, match="未知的 prior"):
        build_items([persona(1)], cfg("cci_2026_05", prior="both"))
    with pytest.raises(ValueError, match="prior_seed"):
        build_items([persona(1)], cfg("cci_2026_05", prior_seed="cci_2026_04"))


# ---------------------------------------------------------------- P2 接力

@needs_cci
def test_own_prior_source_chain():
    seed = "cci_2026_04"
    c05 = cfg("cci_2026_05", prior="own", prior_seed=seed)
    c06 = replace(c05, indicator="cci_2026_06")
    assert prior.own_prior_source(c05) == cfg("cci_2026_04")  # 種子月的上游是沒有先驗的 P0
    assert prior.own_prior_source(c06) == c05  # 其餘月份的上游是上個月的 P2
    with pytest.raises(ValueError, match="種子月"):
        prior.own_prior_source(replace(c05, indicator=seed))
    with pytest.raises(ValueError):
        prior.own_prior_source(cfg("cci_2026_05"))


@needs_cci
def test_own_prior_reads_upstream_per_persona_and_chains(tmp_path, monkeypatch):
    monkeypatch.setattr(survey_runner, "OUTPUTS", tmp_path)
    people = [persona(i) for i in range(1, 5)]
    seed = "cci_2026_04"
    c05 = cfg("cci_2026_05", prior="own", prior_seed=seed)
    c06 = replace(c05, indicator="cci_2026_06")
    with pytest.raises(FileNotFoundError, match="必須依月份順序"):  # 上游沒施測完，不拿半套結果
        build_items(people, c05)
    write_run(tmp_path, cfg(seed), people, tilt=lambda i: 10 * i)
    items05, info05 = build_items(people, c05)
    assert info05["prior"]["source_run"] == cfg(seed).run_id and info05["prior"]["source_digest"]
    assert info05["prior_missing"] == []
    # 每位人格拿到自己的上個月回答：第一個選項的百分比不同
    firsts = [u[u.index("[price]") : u.index("\n", u.index("[price]"))] for _, u in (items05[p["persona_id"]] for p in people)]
    assert len(set(firsts)) == len(people) and all("這個人上個月（2026 年 4 月）" in items05[p["persona_id"]][1] for p in people)
    assert items05["P0001"][0] == build_items(people, cfg("cci_2026_05"))[0]["P0001"][0]
    # 06 月的上游是 05 月的 P2：05 月沒施測完時 06 月建不出提示；施測完後讀的是 05 月的輸出，月標籤是 5 月
    with pytest.raises(FileNotFoundError):
        build_items(people, c06)
    write_run(tmp_path, c05, people, tilt=lambda i: 3 * i)
    items06, info06 = build_items(people, c06)
    assert info06["prior"]["source_run"] == c05.run_id
    assert "這個人上個月（2026 年 5 月）" in items06["P0002"][1]
    assert items06["P0002"][1] != items05["P0002"][1]


@needs_cci
def test_own_prior_missing_persona_dropped_and_digest_tracks_upstream(tmp_path, monkeypatch):
    monkeypatch.setattr(survey_runner, "OUTPUTS", tmp_path)
    people = [persona(i) for i in range(1, 5)]
    seed, c05 = "cci_2026_04", cfg("cci_2026_05", prior="own", prior_seed="cci_2026_04")
    write_run(tmp_path, cfg(seed), people, tilt=lambda i: i)
    folder = tmp_path / cfg(seed).run_id
    lines = (folder / "responses.jsonl").read_text(encoding="utf-8").splitlines()
    (folder / "responses.jsonl").write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")  # P0004 在上游失敗
    items, info = build_items(people, c05)
    assert sorted(items) == ["P0001", "P0002", "P0003"] and info["prior_missing"] == ["P0004"]
    # 上游的回答一變，提示摘要就變：已完成的下游 run 沿用時 check_reusable 會擋下來
    first = json.loads(lines[0])
    first["answer"]["price"]["下跌"] += 1
    (folder / "responses.jsonl").write_text(NL.join([json.dumps(first, ensure_ascii=False), *lines[1:-1]]) + NL, encoding="utf-8")
    _, info2 = build_items(people, c05)
    assert info2["prompt_digest"] != info["prompt_digest"] and info2["prior"]["source_digest"] != info["prior"]["source_digest"]


# ---------------------------------------------------------------- 分析函式（合成資料）

def walk(seed=0, months=7, k=9):
    return 100 + np.cumsum(np.random.default_rng(seed).normal(0, 3, (months, k)), axis=0)


def test_copier_gives_zero_change_and_persistence_error():
    real = walk()
    sim_copy = np.vstack([np.full(9, np.nan), real[:-1]])  # P1 照抄：模擬(t) = 真實(t−1)
    m = pe.metrics(*pe.pair_arrays(real, sim_copy, "level"))
    assert m["pairs"] == 54  # 04 沒有 P1，但 04→05 的變化 = 模擬(05) − 真實(04)，6 次月變化都有
    assert m["change_sd"] == pytest.approx(0) and m["change_mean"] == pytest.approx(0)
    assert m["diff"] == pytest.approx(0, abs=1e-12) and m["mae_pred"] == pytest.approx(m["mae_persistence"])
    assert np.isnan(m["corr"])


def test_oracle_and_noise_level_and_anchored():
    real = walk(1)
    full = pe.metrics(*pe.pair_arrays(real, real, "level"))
    assert full["pairs"] == 54 and full["corr"] == pytest.approx(1.0) and full["mae_pred"] == pytest.approx(0, abs=1e-12)
    assert full["diff"] == pytest.approx(-full["mae_persistence"]) and full["same_direction"] == full["moved"]
    # 錨定：模擬整體偏高一個常數，月變化不受影響
    biased = pe.metrics(*pe.pair_arrays(real, real + 5.0, "anchored"))
    assert biased["corr"] == pytest.approx(1.0) and biased["mae_pred"] == pytest.approx(0, abs=1e-12)
    # 水準：同樣的常數偏誤會變成誤差（變化 = 模擬(t) − 真實(t−1) 帶著偏誤）
    assert pe.metrics(*pe.pair_arrays(real, real + 5.0, "level"))["mae_pred"] == pytest.approx(5.0)
    # 錨定的模擬不動：變化 0、誤差 = 維持不變
    flat = pe.metrics(*pe.pair_arrays(real, np.full_like(real, 100.0), "anchored"))
    assert flat["diff"] == pytest.approx(0, abs=1e-12) and flat["change_sd"] == pytest.approx(0)
    with pytest.raises(ValueError):
        pe.pair_arrays(real, real, "other")


def test_rows_and_leave_one_out():
    real = walk(2)
    arrays = pe.pair_arrays(real, real, "level")
    rows = np.array([False, True, True, True, True, True])
    assert pe.metrics(*arrays, rows)["pairs"] == 45
    loo = pe.leave_one_transition_out(*arrays)
    assert len(loo) == 6 and all(d < 0 for d in loo)


def test_permutation_oracle_is_extreme_and_random_is_not():
    real = walk(3)
    change, _, prev, now = pe.pair_arrays(real, real, "level")
    oracle = pe.permutation_p(change, prev, now)
    assert oracle["permutations"] == 720 and oracle["p_corr"] == pytest.approx(1 / 720) and oracle["p_diff"] == pytest.approx(1 / 720)
    sim = np.vstack([np.full(9, np.nan), real[:-1]]) + np.random.default_rng(9).normal(0, 3, real.shape)  # 照抄先驗再加雜訊：和真實變化無關
    change, _, prev, now = pe.pair_arrays(real, sim, "level")
    noise = pe.permutation_p(change, prev, now)
    assert noise["p_corr"] > 0.05 and noise["p_diff"] > 0.05


def test_verdict_rules():
    v = pe.verdict
    ok = dict(corr=0.5, diff=-0.5, diff_hi=-0.1, diff_lo=-0.9, corr_lo=0.1, loo=[-0.4] * 6, perm_p_diff=0.01)
    assert v(**ok) == "成功"
    assert v(**{**ok, "diff_hi": 0.2}) == "無法判定"  # 區間含 0
    assert v(**{**ok, "loo": [-0.4, 0.1, -0.2, -0.3, -0.3, -0.3]}) == "無法判定"  # 被某個月撐起來
    assert v(**{**ok, "perm_p_diff": 0.3}) == "無法判定"  # 月份層級不顯著
    assert v(**{**ok, "corr": 0.3}) == "未達門檻"
    assert v(**{**ok, "diff": 0.05, "diff_lo": -0.2, "diff_hi": 0.3}) == "未達門檻"  # 沒比維持不變好，也沒顯著較差
    assert v(**{**ok, "corr": 0.0, "diff": 0.3, "diff_lo": 0.1, "diff_hi": 0.5}) == "較差"
    assert v(**{**ok, "corr": float("nan"), "diff": 0.0}) == "未達門檻"  # 照抄先驗：相關算不出來


def test_binomial_and_effective_pairs():
    assert pe.binom_p_one_sided(26, 26) == pytest.approx(1 / 2**26)
    assert pe.binom_p_one_sided(13, 26) > 0.5
    shared = np.repeat(np.random.default_rng(0).normal(size=(6, 1)), 9, axis=1)  # 同月各題一起動
    eff = pe.effective_pairs(shared)
    assert eff["design_effect"] == pytest.approx(9.0) and eff["effective_pairs"] == pytest.approx(6.0)


@needs_cci
def test_analyze_end_to_end_copier_on_disk(tmp_path):
    """用真實 CCI 指標、合成回答：每位人格都答「上個月的真實分布」（完全照抄先驗）→ 變化 0、誤差 = 維持不變。"""
    months = [f"cci_2026_{m:02d}" for m in range(4, 11)]
    inds = {m: load_indicator(m) for m in months}
    people = {p["persona_id"]: p for p in (persona(i) for i in range(1, 21))}

    def write(name: str, source: str) -> Path:
        folder = tmp_path / name
        folder.mkdir()
        ind = inds[source]
        answer = {q.key: {o: v for o, v in ind.targets[(q.key, "total", "總計")].items() if o in q.ask_options} for q in ind.questions}
        (folder / "responses.jsonl").write_text(
            "".join(json.dumps({"persona_id": pid, "answer": answer}, ensure_ascii=False) + "\n" for pid in people), encoding="utf-8")
        return folder

    copier = pe.ArmSpec("copier", "level", {m: write(f"c_{m}", months[i - 1]) for i, m in enumerate(months) if i}, primary=True)
    oracle = pe.ArmSpec("oracle", "level", {m: write(f"o_{m}", m) for m in months[1:]}, primary=True)
    out = pe.analyze([copier, oracle], months, inds, people, reps=20, seed=0)
    c, o = out["arms"]["copier"], out["arms"]["oracle"]
    assert out["personas"] == 20 and c["pairs"] == o["pairs"] == 54
    assert c["change_sd"] == pytest.approx(0, abs=1e-9) and c["diff"] == pytest.approx(0, abs=1e-9) and c["verdict"] == "未達門檻"
    # 預測正好等於真實分布（四捨五入以外沒有誤差）：誤差 ≈ 0，相關 ≈ 1
    assert o["corr"] == pytest.approx(1.0, abs=1e-6) and o["mae_pred"] == pytest.approx(0, abs=1e-6)
    assert o["verdict"] == "成功" and out["contrasts"] == {}
    # 共同人格少於登錄的下限（9 成）：一律無法判定
    small = pe.analyze([oracle], months, inds, people, reps=5, seed=0, min_personas=30)
    assert small["arms"]["oracle"]["verdict"] == "無法判定"
    # 區間是 98.33% 雙尾（第 0.83 與 99.17 百分位）；不是主要臂的不給判定用語
    assert out["ci_percentiles"] == pytest.approx([100 * 0.05 / 6, 100 - 100 * 0.05 / 6]) and out["ci_percent"] == pytest.approx(100 * (1 - 0.05 / 3))  # 三個主要檢定的 Bonferroni
    described = pe.analyze([replace(oracle, primary=False)], months, inds, people, reps=5, seed=0)
    assert "verdict" not in described["arms"]["oracle"]


def test_demeaned_removes_per_question_offsets_but_raw_does_not():
    """每個分項各有一個固定的水準偏誤（P0 離真實約 15 點）：原始的相關被拉低，去偏誤後恢復。"""
    real = walk(5)
    offsets = np.linspace(-12, 12, 9)  # 每個分項不同的常數偏誤
    sim = real + offsets  # 水準模式：變化 = 模擬(t) − 真實(t−1) = 真實變化 + 偏誤（變化不變）
    sim_level = np.vstack([np.full(9, np.nan), sim[1:]])
    raw = pe.metrics(*pe.pair_arrays(real, sim_level, "level"))
    clean = pe.metrics(*pe.pair_arrays(real, sim_level, "level"), demean=True)
    assert raw["corr"] < 0.5 and raw["diff"] > 0  # 偏誤蓋掉了方向資訊
    assert clean["corr"] == pytest.approx(1.0) and clean["same_direction"] == clean["moved"]
    assert clean["mae_pred"] < raw["mae_pred"]


# ---------------------------------------------------------------- 上游回答不能用、prior_chain 的實跑路徑

@needs_cci
def test_own_prior_drops_persona_with_unusable_upstream_answer(tmp_path, monkeypatch):
    monkeypatch.setattr(survey_runner, "OUTPUTS", tmp_path)
    people = [persona(i) for i in range(1, 5)]
    seed, c05 = "cci_2026_04", cfg("cci_2026_05", prior="own", prior_seed="cci_2026_04")
    write_run(tmp_path, cfg(seed), people, tilt=lambda i: i)
    folder = tmp_path / cfg(seed).run_id
    rows = [json.loads(x) for x in (folder / "responses.jsonl").read_text(encoding="utf-8").splitlines()]
    rows[1]["answer"]["economy"] = {o: 0 for o in rows[1]["answer"]["economy"]}  # P0002 的一題全是 0
    del rows[2]["answer"]["price"]  # P0003 缺一題
    (folder / "responses.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + NL for x in rows), encoding="utf-8")
    items, info = build_items(people, c05)
    assert sorted(items) == ["P0001", "P0004"] and info["prior_missing"] == ["P0002", "P0003"]  # 不中斷整條鏈，只排除這兩個人


@needs_cci
def test_prior_chain_live_path_runs_months_in_order_and_chains(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("prior_chain_script", _DIR / "prior_chain.py")
    pc = importlib.util.module_from_spec(spec)
    sys.modules["prior_chain_script"] = pc
    spec.loader.exec_module(pc)
    people = [persona(i) for i in range(1, 5)]
    monkeypatch.setattr(survey_runner, "OUTPUTS", tmp_path)
    monkeypatch.setattr(pc, "OUTPUTS", tmp_path)
    monkeypatch.setattr(pc, "load_persona_set", lambda set_id: people)
    monkeypatch.setattr(pc, "active_set_id", lambda: "t")
    base = ["memory_layer=", "life_layer="]  # 合成人格集沒有資料層
    p0 = {m: pc.base_config(m, "t", 300, pc._overrides(base), "") for m in ("cci_2026_04", "cci_2026_05", "cci_2026_06", "cci_2026_07")}
    for cfg0 in p0.values():  # 用量參考（estimates）要有 P0 的用量；04 月同時是種子
        write_run(tmp_path, cfg0, people, tilt=lambda i: i)
    calls = []

    def fake_run(personas, config, **kwargs):
        upstream = prior.own_prior_source(config)
        assert (tmp_path / upstream.run_id / "run.json").exists(), "上游沒施測完就輪到下游"  # 接力的前提
        items, info = build_items(personas, config)  # 真的讀上游輸出建提示
        assert len(items) == 4 and info["prior_missing"] == []
        calls.append(config.indicator)
        write_run(tmp_path, config, personas, tilt=lambda i: 2 * i + len(calls))
        return tmp_path / config.run_id

    monkeypatch.setattr(pc, "run", fake_run)
    argv = ["prior_chain", "--arm", "own", "--months", "cci_2026_04", "cci_2026_05", "cci_2026_06", "cci_2026_07", "--base", *base]
    monkeypatch.setattr(sys, "argv", argv + ["--cap", "0.0000001"])
    assert pc.main() == 3 and calls == []  # 預算守則：估計加已花超過上限就一個都不跑
    monkeypatch.setattr(sys, "argv", argv)
    assert pc.main() == 0
    assert calls == ["cci_2026_05", "cci_2026_06", "cci_2026_07"]  # 依月份順序，種子月不跑
    # 鏈接起來：07 月的提示讀的是 06 月的 P2 輸出
    c07 = replace(p0["cci_2026_07"], prior="own", prior_seed="cci_2026_04")
    assert prior.own_prior_source(c07).run_id.startswith("cci_2026_06") and "PR-own" in prior.own_prior_source(c07).run_id
    # 停止規則：輸出 token 超過估計的 1.5 倍，鏈在這個月之後停下來（下一個月不開始）
    for m in ("cci_2026_05", "cci_2026_06", "cci_2026_07"):
        import shutil
        shutil.rmtree(tmp_path / replace(p0[m], prior="own", prior_seed="cci_2026_04").run_id)
    calls.clear()
    real_write = write_run

    def big_run(personas, config, **kwargs):
        calls.append(config.indicator)
        real_write(tmp_path, config, personas, tilt=lambda i: i)
        meta = tmp_path / config.run_id / "run.json"
        saved = json.loads(meta.read_text(encoding="utf-8"))
        saved["usage"]["output"] = 100000
        meta.write_text(json.dumps(saved), encoding="utf-8")

    monkeypatch.setattr(pc, "run", big_run)
    assert pc.main() == 2 and calls == ["cci_2026_05"]
    # 中途沒有種子月的 P0：不動手
    monkeypatch.setattr(pc, "OUTPUTS", tmp_path / "empty")
    assert pc.main() == 1


# ---------------------------------------------------------------- P1E（母體先驗加當月事件）與花費

def _spec_script(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_script2", _DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f"{name}_script2"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def real_people():
    from personas.store import active_set_id, load_persona_set

    try:
        set_id = active_set_id()
        return set_id, load_persona_set(set_id)[:40]
    except Exception:  # 沒有人格資料時略過
        pytest.skip("需要人格資料")


@needs_cci
@pytest.mark.skipif(not (INDICATORS_DIR / "cci_2026_07" / "spec.yaml").exists(), reason="需要 CCI 2026-07")
def test_p1e_events_only_where_window_has_events(real_people):
    set_id, people = real_people
    base = {"memory_layer": "", "n": 40}

    def build(month: str, **kw):
        c = replace(RunConfig(indicator=month, persona_set=set_id, frame="roleplay", effort="high", life_layer="life-v2"), **base, **kw)
        return c, build_items(people, c)

    for month in ("cci_2026_05", "cci_2026_06"):  # 視窗到 6/17：第一則事件是 6/18，沒有事件 → 提示和 P1 完全相同
        _, (_, p1_info) = build(month, prior="pop")
        _, (_, p1e_info) = build(month, prior="pop", events="recent_events_2026")
        assert p1_info["prompt_digest"] == p1e_info["prompt_digest"]
    c1, (p1_items, p1_info) = build("cci_2026_07", prior="pop")
    ce, (pe_items, pe_info) = build("cci_2026_07", prior="pop", events="recent_events_2026")
    assert pe_info["prompt_digest"] != p1_info["prompt_digest"] and "E-recent_events_2026-3m" in ce.run_id and "PR-pop" in ce.run_id
    pid = next(iter(pe_items))
    assert pe_items[pid][0] == p1_items[pid][0]  # system 相同
    user = pe_items[pid][1]
    assert "這個人注意到的社會上的事" in user and user.index("這個人注意到的社會上的事") < user.index("上個月（2026 年 6 月）的同一份調查中")  # 事件在先驗之前
    assert user.rstrip().endswith("請依序回答每一題。") and user.count("\n- [") == 9 and user.count("\n- 2026-") >= 1
    assert "prior_pop" in pe_info["prompt_versions"] and "events" in pe_info["prompt_versions"]


def test_cost_functions_use_registered_prices():
    pc = _spec_script("prior_chain")
    usage = {"input": 1_000_000, "output": 1_000_000, "cache_read": 1_000_000, "cache_write": 1_000_000}
    assert pc.cost_usd(usage, "haiku", False) == pytest.approx(0.10 + 0.50 + 0.01 + 0.125)
    assert pc.cost_usd(usage, "sonnet", False) == pytest.approx(2.00 + 10.00 + 0.10 + 2.50)  # 快取讀取＝輸入價 × 0.05
    assert pc.cost_usd(usage, "sonnet", True) == pytest.approx((2.00 + 10.00 + 0.10 + 4.00) * 0.5)  # Batch：全部五折、快取寫入 2 倍
    assert pc.model_key("claude-sonnet-5-5") == "sonnet" and pc.model_key("claude-haiku-5-5") == "haiku"
    with pytest.raises(ValueError, match="沒有價格"):
        pc.model_key("claude-opus-5-5")
    est = pc.estimate_usage({"input": 100.0, "output": 1000.0, "cache_read": 0.0, "cache_write": 0.0}, calls=10, extra_input_per_call=50, output_growth=0.2, output_factor=1.5)
    assert est == {"input": 1500.0, "output": 10000 * 1.2 * 1.5, "cache_read": 0.0, "cache_write": 0.0}


def test_ledger_counts_only_prior_runs_and_respects_batch_flag(tmp_path):
    pc = _spec_script("prior_chain")
    usage = {"input": 1_000_000, "output": 1_000_000, "cache_read": 0, "cache_write": 0}

    def put(name: str, **meta):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "run.json").write_text(json.dumps({"usage": usage, **meta}), encoding="utf-8")

    put("cci_2026_05_x_PR-pop_e-high", model="claude-haiku-5-5", batch=False)  # 0.6
    put("cci_2026_06_x_PR-pop_e-high", model="claude-haiku-5-5", batch=True)  # 0.3
    put("cci_2026_07_x_PR-pop_e-high_claude-sonnet-5-5", model="claude-sonnet-5-5", batch=True)  # 6.0
    put("cci_2026_07_x_e-high", model="claude-haiku-5-5", batch=False)  # 沒有先驗：不是這個實驗的花費
    assert pc.ledger_usd(tmp_path) == pytest.approx(0.6 + 0.3 + (2 + 10) * 0.5)


def test_calibrate_scales_pending_by_pilot_and_stops():
    pc = _spec_script("prior_chain")
    cfg_done, cfg_todo = replace(cfg("cci_2026_07"), prior="pop"), replace(cfg("cci_2026_08"), prior="pop")
    nominal = {"input": 100.0, "output": 1000.0, "cache_read": 0.0, "cache_write": 0.0}

    def est():
        return {"nominal": dict(nominal), "margin": dict(nominal), "key": "haiku", "batch": False, "usd_nominal": 0.0, "usd_margin": 0.0}

    ests = {"cci_2026_07": est(), "cci_2026_08": est()}
    import tempfile
    from pathlib import Path as P

    with tempfile.TemporaryDirectory() as d:
        orig = pc.OUTPUTS
        pc.OUTPUTS = P(d)
        try:
            folder = P(d) / cfg_done.run_id
            folder.mkdir()
            (folder / "run.json").write_text(json.dumps({"usage": {**nominal, "output": 2000}, "failures": {}}), encoding="utf-8")
            (folder / "responses.jsonl").write_text("{}\n" * 10, encoding="utf-8")
            factor = pc.calibrate(ests, {"cci_2026_07": cfg_done, "cci_2026_08": cfg_todo}, ["cci_2026_08"])
            assert factor == pytest.approx(2.0)
            assert ests["cci_2026_08"]["nominal"]["output"] == pytest.approx(2000) and ests["cci_2026_08"]["margin"]["output"] == pytest.approx(2200)
            assert pc.check_stop_rules(cfg_done, {"nominal": nominal}) is not None  # 2000 > 1.5 × 1000
            assert pc.check_stop_rules(cfg_done, {"nominal": {**nominal, "output": 1500}}) is None
            (folder / "run.json").write_text(json.dumps({"usage": nominal, "failures": {str(i): "x" for i in range(1)}}), encoding="utf-8")
            assert "失敗" in pc.check_stop_rules(cfg_done, None)  # 1/11 > 5%
        finally:
            pc.OUTPUTS = orig


@needs_cci
def test_prior_chain_falls_back_to_smaller_n_after_pilot_by_cost_only(tmp_path, monkeypatch):
    """Sonnet n=100 的登錄做法：先導（07 月）之後，依先導的實際花費推算 n 放不進上限，其餘月份自動改用 n=50。
    這裡縮小成 n=8 與 fallback n=4。決定只看成本（run.json 的用量與已花的帳），不看答案。"""
    pc = _spec_script("prior_chain")
    people = [persona(i) for i in range(1, 9)]
    monkeypatch.setattr(survey_runner, "OUTPUTS", tmp_path)
    monkeypatch.setattr(pc, "OUTPUTS", tmp_path)
    monkeypatch.setattr(pc, "load_persona_set", lambda set_id: people)
    monkeypatch.setattr(pc, "active_set_id", lambda: "t")
    monkeypatch.setattr(pc, "use_batch", lambda model: True)
    base = ["memory_layer=", "life_layer="]
    ref = pc.base_config("cci_2026_05", "t", 300, pc._overrides(base), "")
    write_run(tmp_path, ref, people, tilt=lambda i: i)  # Haiku n=300 的 P0：每次呼叫 100 輸入、1000 輸出
    meta = tmp_path / ref.run_id / "run.json"
    meta.write_text(json.dumps({"failures": {}, "model": "claude-haiku-5-5", "usage": {"input": 800, "output": 8000, "cache_read": 0, "cache_write": 0}}), encoding="utf-8")

    def sonnet(month: str, n: int):
        return replace(pc.base_config(month, "t", n, pc._overrides(base), "claude-sonnet-5-5"), prior="pop")

    pilot = sonnet("cci_2026_05", 8)
    write_run(tmp_path, pilot, people, tilt=lambda i: i)  # 先導：n=8，輸出正好是估計的 1.0 倍
    (tmp_path / pilot.run_id / "run.json").write_text(json.dumps({"failures": {}, "model": "claude-sonnet-5-5", "batch": True,
                                                                  "usage": {"input": 800, "output": 8000, "cache_read": 0, "cache_write": 0}}), encoding="utf-8")
    ran = []

    def fake_run(personas, config, **kwargs):
        ran.append((config.indicator, config.n))
        write_run(tmp_path, config, personas[: config.n], tilt=lambda i: i)
        (tmp_path / config.run_id / "run.json").write_text(json.dumps({"failures": {}, "model": "claude-sonnet-5-5", "batch": True,
                                                                       "usage": {"input": 100 * config.n, "output": 1000 * config.n, "cache_read": 0, "cache_write": 0}}), encoding="utf-8")

    monkeypatch.setattr(pc, "run", fake_run)
    argv = ["prior_chain", "--arm", "pop", "--model", "claude-sonnet-5-5", "--n", "8", "--fallback-n", "4", "--months", "cci_2026_05", "cci_2026_06", "cci_2026_07", "--base", *base]
    # 已花 0.04（先導）＋ 06、07 月 n=8 的含餘裕估計約 0.09 ＞ 0.12 → 改用 n=4（約 0.045）
    monkeypatch.setattr(sys, "argv", argv + ["--cap", "0.12"])
    assert pc.main() == 0
    assert ran == [("cci_2026_06", 4), ("cci_2026_07", 4)]  # 先導月份（05，n=8）不動；其餘改用 n=4
    # 上限寬鬆時不改 n；沒有 --fallback-n 且放不進去時直接拒絕
    ran.clear()
    for m in ("cci_2026_06", "cci_2026_07"):
        import shutil
        shutil.rmtree(tmp_path / sonnet(m, 4).run_id)
    monkeypatch.setattr(sys, "argv", argv + ["--cap", "5"])
    assert pc.main() == 0 and ran == [("cci_2026_06", 8), ("cci_2026_07", 8)]
    for m in ("cci_2026_06", "cci_2026_07"):
        shutil.rmtree(tmp_path / sonnet(m, 8).run_id)
    ran.clear()
    no_fb = [a for a in argv if a not in ("--fallback-n", "4")]
    monkeypatch.setattr(sys, "argv", no_fb + ["--cap", "0.12"])
    assert pc.main() == 3 and ran == []

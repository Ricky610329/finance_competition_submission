"""scripts/experiments/config_transfer.py：選設定的邏輯、家族留一的切分、bootstrap、設定網格（不呼叫 API、不讀 run）。"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "experiments" / "config_transfer.py"
_spec = importlib.util.spec_from_file_location("config_transfer_script", _PATH)
ct = importlib.util.module_from_spec(_spec)
sys.modules["config_transfer_script"] = ct
_spec.loader.exec_module(ct)

SETTINGS = ("base", "life", "medium")


def _meta(rows):
    """rows: (id, domain, group, survey, population, qtype, mode)"""
    return {r[0]: {"id": r[0], "family": ct.family(r[0]), "domain": r[1], "group": r[2], "survey": r[3],
                   "population": r[4], "qtype": r[5], "mode": r[6]} for r in rows}


META = _meta([
    ("cci_2026_08", "economy", "金融", "cci", "20+", "ordinal", "phone"),
    ("cci_2026_09", "economy", "金融", "cci", "20+", "ordinal", "phone"),
    ("cci_2026_10", "economy", "金融", "cci", "20+", "ordinal", "phone"),
    ("mohw_a", "economy", "金融", "mohw", "55+", "nominal", "face"),
    ("mohw_b", "savings", "金融", "mohw", "55+", "binary", "face"),
    ("tfls_a", "savings", "金融", "tfls", "20+", "binary", "phone"),
    ("sports_a", "health", "生活與社會", "sports", "20+", "ordinal", "phone"),
])


def test_family_merges_cci_months():
    assert ct.family("cci_2026_08") == ct.family("cci_2026_10") == "cci"
    assert ct.family("mohw_a") == "mohw_a"


def test_peers_exclude_own_family_and_match_rule():
    # 留一：CCI 的另外兩個月不能當同類
    assert ct.peers_for("cci_2026_08", "domain", META) == ["mohw_a"]
    assert ct.peers_for("cci_2026_08", "all", META) == ["mohw_a", "mohw_b", "tfls_a", "sports_a"]
    assert ct.peers_for("mohw_a", "survey", META) == ["mohw_b"]  # 同一份調查，不含自己
    assert ct.peers_for("mohw_a", "population", META) == ["mohw_b"]
    assert ct.peers_for("tfls_a", "survey", META) == []  # 沒有同類
    assert ct.peers_for("tfls_a", "group", META) == ["cci_2026_08", "cci_2026_09", "cci_2026_10", "mohw_a", "mohw_b"]
    assert "sports_a" not in ct.peers_for("tfls_a", "group", META)
    assert ct.peers_for("mohw_b", "qtype", META) == ["tfls_a"]


def test_select_setting_averages_within_family_then_across():
    tvd = {
        "cci_2026_08": {"base": 0.30, "life": 0.18, "medium": 0.25},
        "cci_2026_09": {"base": 0.30, "life": 0.18, "medium": 0.25},
        "cci_2026_10": {"base": 0.30, "life": 0.18, "medium": 0.25},
        "mohw_a": {"base": 0.10, "life": 0.40, "medium": 0.30},
    }
    # CCI 三個月只算一票：life 平均 (0.18+0.40)/2 = 0.29、base (0.30+0.10)/2 = 0.20，選 base
    peers = ["cci_2026_08", "cci_2026_09", "cci_2026_10", "mohw_a"]
    assert ct.select_setting(peers, tvd, META, SETTINGS) == "base"
    flat = {s: np.mean([tvd[p][s] for p in peers]) for s in SETTINGS}
    assert min(flat, key=flat.get) == "life"  # 逐題組平均（CCI 算三票）會選 life，兩種算法不同


def test_select_setting_ties_and_empty():
    tvd = {"a": {"base": 0.2, "life": 0.2, "medium": 0.2}}
    meta = _meta([("a", "economy", "金融", "x", "20+", "binary", "phone")])
    assert ct.select_setting(["a"], tvd, meta, SETTINGS) == "base"  # 平手取網格順序在前
    assert ct.select_setting(["a"], tvd, meta, ("medium", "base")) == "medium"
    assert ct.select_setting([], tvd, meta, SETTINGS) is None


def test_oracle_picks_target_best():
    tvd = {"t": {"base": 0.3, "life": 0.1, "medium": 0.2}}
    assert ct.oracle_setting("t", tvd, SETTINGS) == "life"


def test_family_deltas_average_within_family():
    chosen = {"cci_2026_08": 0.10, "cci_2026_09": 0.20, "mohw_a": 0.30}
    route = {"cci_2026_08": 0.20, "cci_2026_09": 0.20, "mohw_a": 0.25}
    d = ct.family_deltas(chosen, route, META)
    assert d["cci"] == pytest.approx(-0.05)
    assert d["mohw_a"] == pytest.approx(0.05)


def test_boot_ci_is_deterministic_and_brackets_mean():
    idx = ct.boot_indices(10, 2000, 0)
    assert (idx == ct.boot_indices(10, 2000, 0)).all()
    m, lo, hi = ct.boot_ci([-0.01] * 10, idx)
    assert m == pytest.approx(-0.01) and lo == pytest.approx(-0.01) and hi == pytest.approx(-0.01)
    m, lo, hi = ct.boot_ci(np.linspace(-0.05, 0.03, 10), idx)
    assert lo < m < hi


def test_adoption_criteria():
    assert ct.adoption(-0.01, -0.002, 8, 12)
    assert not ct.adoption(-0.01, 0.001, 8, 12)  # 區間含 0
    assert not ct.adoption(-0.01, -0.002, 6, 12)  # 勝過的家族沒有過半（6/12 不算過半）
    assert not ct.adoption(0.0, -0.002, 9, 12)  # 平均沒有比現行路由低


def _synthetic(n_domains=4, per=3, seed=0):
    """每個領域各有一個最適合的設定；其餘設定較差。現行路由固定用 base。"""
    rng = np.random.default_rng(seed)
    best = ["base", "life", "medium", "life"]
    rows, tvd, route = [], {}, {}
    for d in range(n_domains):
        for k in range(per):
            i = f"d{d}_{k}"
            rows.append((i, f"dom{d}", "金融", f"s{d}", "20+", "binary", "phone"))
            tvd[i] = {s: 0.10 + (0.0 if s == best[d] else 0.05) + float(rng.normal(0, 0.002)) for s in SETTINGS}
            route[i] = tvd[i]["base"]
    return _meta(rows), tvd, route, best


def test_analyze_domain_rule_recovers_best_setting_and_oracle_is_bound():
    meta, tvd, route, best = _synthetic()
    res = ct.analyze(tvd, route, meta, SETTINGS, reps=500, seed=1)
    dom = res["rules"]["domain"]
    for i, s in dom["chosen"].items():
        assert s == best[int(i[1])]
    assert dom["mean_delta"] < 0
    assert dom["gap_to_oracle"] >= -1e-12  # oracle 是上限
    assert res["rules"]["oracle"]["mean_delta"] <= min(r["mean_delta"] for n, r in res["rules"].items() if n not in ("oracle", "route"))
    # 領域 0 的最佳設定就是現行路由 base：選到 base → 平手
    assert res["rules"]["domain"]["ties"] >= 1
    # 家族數與每個規則的家族數一致
    assert res["rules"]["domain"]["n_families"] == 4 * 3  # 這個合成資料沒有 CCI，每個題組自成一個家族


def test_analyze_no_peers_falls_back_to_route():
    meta, tvd, route, _ = _synthetic(per=1)
    res = ct.analyze(tvd, route, meta, SETTINGS, reps=200)
    sv = res["rules"]["survey"]  # 每個領域各自一份調查、各只有一題 → 沒有同類
    assert set(sv["chosen"].values()) == {ct.ROUTE}
    assert sv["mean_delta"] == 0 and sv["ties"] == sv["n_families"] and sv["n_families_with_peers"] == 0


def test_analyze_excludes_own_family_from_selection():
    # 目標是 CCI：它的另外兩個月和它一模一樣，若沒排除就會選到 life；排除後只看 mohw（base 最好）
    meta = META
    ids = ["cci_2026_08", "cci_2026_09", "cci_2026_10", "mohw_a", "mohw_b"]
    tvd = {i: {"base": 0.3, "life": 0.1, "medium": 0.3} for i in ids[:3]} | {i: {"base": 0.1, "life": 0.3, "medium": 0.3} for i in ids[3:]}
    res = ct.analyze(tvd, {i: tvd[i]["base"] for i in ids}, {i: meta[i] for i in ids}, SETTINGS, reps=100)
    assert res["rules"]["all"]["chosen"]["cci_2026_08"] == "base"
    assert res["families"] == ["cci", "mohw_a", "mohw_b"]


def test_settings_are_valid_runconfigs():
    for name, fields in ct.SETTINGS.items():
        # 生活知識層已含持有狀態層的三項，兩者不可同時開
        assert not (fields.get("life_layer") and fields.get("holdings_layer")), name
        ct.RunConfig(indicator="x", persona_set="p", n=300, **(ct.BASE | fields))
    assert 6 <= len(ct.SETTINGS) <= 8
    assert next(iter(ct.SETTINGS)) == "base" and ct.SETTINGS["base"] == {}
    assert set(ct.LABELS) == set(ct.SETTINGS)


def test_cost_of_uses_haiku_prices():
    assert ct.cost_of({"input": 1_000_000}) == pytest.approx(0.10)
    assert ct.cost_of({"output": 1_000_000}) == pytest.approx(0.50)
    assert ct.cost_of({"cache_read": 1_000_000}) == pytest.approx(0.01)


# ---- 以下讀 data/indicators 與記憶池 manifest（本機檔案，不打網路）

def test_survey_groups_match_library():
    assert ct.survey_key("cci_2026_09") == "cci"
    assert ct.survey_key("mohw_elderly_insurance_2022") == "mohw_elderly"
    assert ct.survey_key("party_id_2025") == ct.survey_key("tongdu_2025")
    assert ct.survey_key("nhis_health_2021") == "nhis_health_2021"
    ids = ct.library_indicators()
    groups = {}
    for i in ids:
        groups.setdefault(ct.survey_key(i), []).append(i)
    assert len(groups["mohw_elderly"]) == 5 and len(groups["twnic"]) == 4 and len(groups["tfls"]) == 3
    assert len(groups["labor"]) == 3 and len(groups["sports"]) == 2 and len(groups["cci"]) == 3


def test_population_and_question_type_on_real_specs():
    mohw, labor, cci = (ct.load_indicator(i) for i in ("mohw_elderly_insurance_2022", "labor_job_satisfaction_2025", "cci_2026_10"))
    assert ct.population_key(mohw) == "55+"
    assert ct.population_key(cci) == "20+"
    assert ct.population_key(labor).startswith("20+|labor_status=")
    assert ct.question_type(mohw) == "binary"


def test_cell_config_drops_memory_when_not_applicable_and_keeps_tag():
    party, cci, retire = (ct.load_indicator(i) for i in ("party_id_2025", "cci_2026_10", "labor_retirement_plan_2025"))
    cfg, ok = ct.cell_config(party, "tw-adult-v2", 300, "life_memory")
    assert not ok and cfg.memory_layer == "" and cfg.life_layer == "life-v2"
    assert cfg.run_id == ct.cell_config(party, "tw-adult-v2", 300, "life")[0].run_id  # 併入「＋生活知識」
    cfg, ok = ct.cell_config(cci, "tw-adult-v2", 300, "life_memory")
    assert ok and cfg.memory_layer == "bank-v2"
    # 現行路由的 CCI 就是「生活知識＋記憶池」
    assert cfg.run_id == ct.config_for(cci, "tw-adult-v2", 300).run_id
    cfg, _ = ct.cell_config(retire, "tw-adult-v2", 300, "base", {"tag": "spec-v2"})
    assert cfg.tag == "spec-v2" and cfg.effort == "high" and cfg.frame == "roleplay"

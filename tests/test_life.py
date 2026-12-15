from survey.runner import RunConfig, _card_skip

from memory.life import INCOME_BANDS, LIFE_ROLES, NEW_FACTS, cell_key, cell_of, life_lines, life_roles, sample_life


def _people(n=4000):
    return [{"persona_id": f"p{i:04d}", "age": 45, "sex": "男", "education": "大畢", "labor_status": "就業",
             "marital": "有偶_不同性別"} for i in range(n)]


def _rates():
    return {"home_owner": 0.8, "mortgage": 0.4, "consumer_debt": 0.2, "vehicle": 0.9, "minor_children": 0.5,
            "caregiving": 0.1, "investing": 0.5, "income": [0.0, 0.1, 0.4, 0.3, 0.2]}


def test_cell_has_marital():
    assert cell_key(cell_of(_people(1)[0])) == "45-49 歲|男|大專以上|有工作|有偶"


def test_sampling_rates_nesting_and_income():
    people = _people()
    key = cell_key(cell_of(people[0]))
    traits = {p["persona_id"]: {"financial_attention": (i % 99) + 1} for i, p in enumerate(people)}
    holdings = {p["persona_id"]: {"commercial_insurance": True, "reimbursement_medical": False, "savings_or_property": True}
                for p in people}
    out = sample_life(people, {key: _rates()}, traits, holdings)
    share = lambda k: sum(r[k] for r in out.values()) / len(out)
    for f in NEW_FACTS:
        assert abs(share(f.key) - _rates()[f.key]) < 0.03, f.key
    assert all(r["home_owner"] for r in out.values() if r["mortgage"])  # 房貸以自有房屋為前提
    assert all(r["commercial_insurance"] and not r["reimbursement_medical"] for r in out.values())  # 照抄持有狀態層
    income = [sum(r["income"] == b for r in out.values()) / len(out) for b in INCOME_BANDS]
    assert all(abs(a - b) < 0.03 for a, b in zip(income, _rates()["income"]))
    assert sample_life(people, {key: _rates()}, traits, holdings) == out


def test_lines_and_roles():
    rec = {"income": "3 到 5 萬元", "home_owner": False, "mortgage": False, "consumer_debt": True, "vehicle": True,
           "minor_children": False, "caregiving": False, "investing": True, "commercial_insurance": False,
           "reimbursement_medical": False, "savings_or_property": True}
    lines = dict(life_lines(rec))
    assert lines["個人每月收入"] == "大約 3 到 5 萬元"
    assert lines["住的房子"] == "租屋或住宿舍" and "房貸" not in lines  # 租屋就不列房貸
    roles = life_roles({"有商業保險", "有房貸", "退休", "家有未成年子女"}, rec)
    assert roles == {"退休", "租屋", "有車或機車", "有投資股票或基金"}
    assert LIFE_ROLES >= {"有商業保險", "租屋", "有房貸", "有車或機車", "家有未成年子女", "照顧長輩或病人", "有投資股票或基金"}


def test_config():
    cfg = RunConfig(indicator="x", persona_set="s", life_layer="life-v1")
    assert "L-life-v1" in cfg.run_id and "L-" not in RunConfig(indicator="x", persona_set="s").run_id
    assert _card_skip(cfg) == ("insurance", "debt", "investing")

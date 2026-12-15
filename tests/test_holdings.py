from survey.runner import RunConfig

from memory.holdings import INSURANCE_ROLE, age_band, cell_key, cell_of, memory_roles, sample_holdings


def _people(n=4000):
    return [{"persona_id": f"p{i:04d}", "age": 72, "sex": "女", "education": "國中畢", "labor_status": "非勞動力"}
            for i in range(n)]


def test_cells():
    assert age_band(20) == "20-24 歲" and age_band(84) == "80-84 歲" and age_band(96) == "85 歲以上"
    cell = cell_of({"age": 33, "sex": "男", "education": "碩畢", "labor_status": "就業"})
    assert cell_key(cell) == "30-34 歲|男|大專以上|有工作"


def test_sampling_keeps_cell_rates_and_nesting():
    people = _people()
    key = cell_key(cell_of(people[0]))
    rates = {key: {"commercial_insurance": 0.4, "reimbursement_medical": 0.2, "savings_or_property": 0.9}}
    traits = {p["persona_id"]: {"financial_attention": (i % 99) + 1} for i, p in enumerate(people)}
    out = sample_holdings(people, rates, traits)
    share = lambda k: sum(r[k] for r in out.values()) / len(out)
    assert abs(share("commercial_insurance") - 0.4) < 0.03
    assert abs(share("reimbursement_medical") - 0.2) < 0.03
    assert abs(share("savings_or_property") - 0.9) < 0.02
    assert all(r["commercial_insurance"] for r in out.values() if r["reimbursement_medical"])
    # 同一格子裡，對金錢越在意的人越可能持有
    hi = [out[p["persona_id"]]["commercial_insurance"] for p in people if traits[p["persona_id"]]["financial_attention"] > 66]
    lo = [out[p["persona_id"]]["commercial_insurance"] for p in people if traits[p["persona_id"]]["financial_attention"] < 34]
    assert sum(hi) / len(hi) > sum(lo) / len(lo) + 0.1
    assert sample_holdings(people, rates, traits) == out  # 抽樣可重現


def test_memory_roles_follow_holdings():
    roles = {INSURANCE_ROLE, "退休"}
    assert memory_roles(roles, {"commercial_insurance": False}) == {"退休"}
    assert memory_roles({"退休"}, {"commercial_insurance": True}) == {INSURANCE_ROLE, "退休"}


def test_run_id_unchanged_without_holdings():
    base = RunConfig(indicator="x", persona_set="s", n=300, frame="roleplay", effort="high")
    assert "H-" not in base.run_id
    assert "H-holdings-v1" in RunConfig(indicator="x", persona_set="s", holdings_layer="holdings-v1").run_id

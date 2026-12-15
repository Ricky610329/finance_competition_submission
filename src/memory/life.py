"""生活知識：這個人自己生活中確定的事實（絕對、不隨月份變），和「外部事件」「短期記憶」並列為記憶的三個模組。

- 生活知識：收入級距、住自有房或租屋、房貸、其他貸款、交通工具、未成年子女、照顧家人、投資、保險、儲蓄。
  有就是有、沒有就是沒有，和特質層的百分等級（相對位置）不同。
- 外部事件：記憶池裡的公共事件（scope=public），依月份。
- 短期記憶：記憶池裡的個人事件（scope=personal），依月份。

生活知識不讓人格敘事自由發揮（敘事會替多數人編出保單，見持有狀態層 holdings.py），改成：
1. LLM 估每個人口格子（年齡 × 性別 × 教育 × 就業 × 婚姻）各項事實的比例與收入級距的分布；
2. 依格子比例替每位人格抽樣；
3. 抽到的事實放進受訪者提示（和敘事不一致時以這裡為準），也決定記憶池抽樣用的生活角色。
保險、儲蓄三項直接沿用持有狀態層的抽樣結果，兩層的這三項完全一致。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from llm import get_settings, load_prompt

from .generate import _run
from .holdings import HOLDINGS, _latent, cell_of as holdings_cell_of


@dataclass(frozen=True)
class Fact:
    key: str
    definition: str  # 給 LLM 估格子比例的定義
    label: str  # 受訪者提示的項目名稱
    yes: str
    no: str
    role: str = ""  # 記憶池角色層裡對應的角色
    role_if: bool = True  # 事實為 True（或 False）時具備這個角色
    requires: str = ""  # 前提事實：條件機率＝本項比例 ÷ 前提比例
    attention_rho: float = 0.0  # 和「對金錢的在意程度」的相關（高斯 copula）


# 沿用持有狀態層（holdings-v1）的三項
HOLDING_FACTS = (
    Fact("commercial_insurance", "", "商業保險（壽險、醫療險、意外險、癌症險、儲蓄險等，不含健保、勞保等社會保險）",
         "有", "沒有，只有健保、勞保等社會保險", role="有商業保險"),
    Fact("reimbursement_medical", "", "實支實付醫療險", "有", "沒有"),
    Fact("savings_or_property", "", "本人或配偶的儲蓄或財產（存款、房子或土地、股票、基金等）", "有", "都沒有"),
)
# 生活知識層新增的項目（由 LLM 依格子估比例）
NEW_FACTS = (
    Fact("home_owner", "住在自己、配偶或家人擁有的房子（不是租屋、宿舍）", "住的房子", "自己或家人擁有的房子", "租屋或住宿舍",
         role="租屋", role_if=False),
    Fact("mortgage", "本人或配偶目前有房貸還在繳（這一項不能高於 home_owner）", "房貸", "有，每月要繳", "沒有",
         role="有房貸", requires="home_owner"),
    Fact("consumer_debt", "本人目前有房貸以外的貸款或欠款（信用貸款、車貸、學貸、卡債、分期付款等）", "房貸以外的貸款（信貸、車貸、學貸、卡債等）",
         "有", "沒有"),
    Fact("vehicle", "本人平常有機車或汽車可以使用（自己或家裡的都算）", "交通工具", "有機車或汽車可以用", "沒有，靠大眾運輸或家人接送",
         role="有車或機車"),
    Fact("minor_children", "家裡有未滿 18 歲的子女（本人的子女）", "家裡未滿 18 歲的子女", "有", "沒有", role="家有未成年子女"),
    Fact("caregiving", "目前需要照顧家中長輩、身障或生病的家人", "照顧家中長輩或病人", "要", "不用", role="照顧長輩或病人"),
    Fact("investing", "本人目前有投資股票、基金或 ETF（含定期定額）", "股票、基金或 ETF", "有投資", "沒有投資",
         role="有投資股票或基金", attention_rho=0.4),
)
FACTS = {f.key: f for f in (*HOLDING_FACTS, *NEW_FACTS)}
INCOME_BANDS = ("沒有收入", "3 萬元以下", "3 到 5 萬元", "5 到 8 萬元", "8 萬元以上")
INCOME_RHO = 0.3
LIFE_ROLES = {f.role for f in FACTS.values() if f.role}
LIFE_SCHEMA = {
    "type": "object",
    "properties": {
        "rationale": {"type": "string"},
        **{f.key: {"type": "integer"} for f in NEW_FACTS},
        "income": {"type": "object", "properties": {f"band{i}": {"type": "integer"} for i in range(len(INCOME_BANDS))},
                   "required": [f"band{i}" for i in range(len(INCOME_BANDS))], "additionalProperties": False},
    },
    "required": ["rationale", *(f.key for f in NEW_FACTS), "income"],
    "additionalProperties": False,
}


def marital_group(marital: str) -> str:
    return "有偶" if marital.startswith("有偶") else "未婚" if marital == "未婚" else "離婚或喪偶"


def cell_of(persona: Mapping[str, Any]) -> dict[str, str]:
    return {**holdings_cell_of(persona), "marital": marital_group(persona["marital"])}


def cell_key(cell: Mapping[str, str]) -> str:
    return "|".join(cell[k] for k in ("age", "sex", "education", "labor", "marital"))


def estimate_cells(cells: Sequence[Mapping[str, str]], reps: int = 2, effort: str = "high", cache: Path | None = None,
                   model: str | None = None) -> tuple[dict[str, dict[str, Any]], dict[str, str], dict[str, int]]:
    """每個格子問 reps 次取平均。回傳 (格子 → {事實比例 0–1, income: 各級距比例}, 仍失敗的格子, usage)。"""
    prompt = load_prompt("memory/life")
    items = {}
    for cell in cells:
        rp = prompt.render(cell=cell)
        for r in range(reps):
            items[f"{cell_key(cell)}#{r}"] = (rp.system, rp.user + ("" if r == 0 else f"\n（第 {r + 1} 次估計）"))

    def check(_id: str, data: dict) -> list[str]:
        issues = [f"{f.key} 超出 0–100" for f in NEW_FACTS if not 0 <= data[f.key] <= 100]
        if data["mortgage"] > data["home_owner"]:
            issues.append("房貸不能高於自有房屋")
        total = sum(data["income"].values())
        if not 95 <= total <= 105:
            issues.append(f"收入級距加總 {total}")
        return issues

    settings = replace(get_settings(), anthropic_effort=effort)
    done, problems, usage = _run(items, LIFE_SCHEMA, check, max_tokens=4000, cache=cache, model=model, settings=settings)
    rates: dict[str, dict[str, Any]] = {}
    for cell in cells:
        key = cell_key(cell)
        got = [done[k] for k in done if k.split("#")[0] == key]
        if not got:
            continue
        income = [sum(g["income"][f"band{i}"] for g in got) for i in range(len(INCOME_BANDS))]
        rates[key] = {**{f.key: sum(g[f.key] for g in got) / len(got) / 100 for f in NEW_FACTS},
                      "income": [v / sum(income) for v in income]}
    failed = {cell_key(c): "沒有合格的估計" for c in cells if cell_key(c) not in rates}
    return rates, failed, usage


def sample_life(personas: Sequence[Mapping[str, Any]], rates: Mapping[str, Mapping[str, Any]],
                traits: Mapping[str, Mapping[str, Any]], holdings: Mapping[str, Mapping[str, Any]], seed: int = 0,
                ) -> dict[str, dict[str, Any]]:
    """依格子比例替每位人格抽樣；保險、儲蓄三項照抄持有狀態層。"""
    out = {}
    for p in personas:
        pid, key = p["persona_id"], cell_key(cell_of(p))
        r, att = rates[key], traits[p["persona_id"]]["financial_attention"]
        rec: dict[str, Any] = {"cell": key, **{h: holdings[pid][h] for h in HOLDINGS}}
        for f in NEW_FACTS:
            prob = r[f.key]
            if f.requires:
                base = r[f.requires]
                prob = min(1.0, prob / base) if base > 0 else 0.0
                if not rec[f.requires]:
                    rec[f.key] = False
                    continue
            rec[f.key] = _latent(pid, f.key, att, f.attention_rho, seed) > 1 - prob
        u, acc = _latent(pid, "income", att, INCOME_RHO, seed), 0.0
        rec["income"] = INCOME_BANDS[-1]
        for band, share in zip(INCOME_BANDS, r["income"]):
            acc += share
            if u <= acc:
                rec["income"] = band
                break
        out[pid] = rec
    return out


def life_lines(record: Mapping[str, Any]) -> list[tuple[str, str]]:
    """受訪者提示的生活知識條列（項目名稱, 內容）。"""
    lines = [("個人每月收入", f"大約 {record['income']}" if record["income"] != INCOME_BANDS[0] else "沒有收入")]
    for f in (*NEW_FACTS, *HOLDING_FACTS):
        if f.requires and not record[f.requires]:
            continue
        lines.append((f.label, f.yes if record[f.key] else f.no))
    return lines


def life_roles(roles: set[str], record: Mapping[str, Any]) -> set[str]:
    """記憶池抽樣用的角色：生活知識涵蓋的角色改由這一層決定，其他角色（職業身分等）沿用。"""
    own = {f.role for f in FACTS.values() if f.role and record[f.key] == f.role_if}
    return (roles - LIFE_ROLES) | own


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def _shift_to(probs: Sequence[float], target: float) -> float:
    """找 δ，使 mean(sigmoid(logit(p) + δ)) = target（二分法）。"""
    lo, hi = -10.0, 10.0
    logits = [_logit(p) for p in probs]
    for _ in range(80):
        mid = (lo + hi) / 2
        mean = sum(1 / (1 + math.exp(-(x + mid))) for x in logits) / len(logits)
        lo, hi = (mid, hi) if mean < target else (lo, mid)
    return (lo + hi) / 2


def calibrate(rates: Mapping[str, Mapping[str, Any]], personas: Sequence[Mapping[str, Any]],
              targets: Mapping[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """水準校準：保留格子之間的相對差異（logit 尺度），把人格集全體的平均調到 targets。

    二元事實：整體 logit 平移一個 δ。收入（有序類別）：每個累積門檻各自平移，再保證各格子的累積機率單調。
    回傳 (校準後的格子比例, 各項的 δ)。
    """
    keys = [cell_key(cell_of(p)) for p in personas]
    out = {k: {**v, "income": list(v["income"])} for k, v in rates.items()}
    deltas: dict[str, Any] = {}
    for fact, spec in targets.items():
        if fact == "income":
            continue
        d = _shift_to([rates[k][fact] for k in keys], spec["target"])
        deltas[fact] = d
        for k in out:
            out[k][fact] = 1 / (1 + math.exp(-(_logit(rates[k][fact]) + d)))
    if "income" in targets:
        goal = targets["income"]["target"]
        goal_cum = [sum(goal[: i + 1]) / sum(goal) for i in range(len(goal) - 1)]
        cum = {k: [sum(rates[k]["income"][: i + 1]) for i in range(len(goal) - 1)] for k in rates}
        ds = [_shift_to([cum[k][i] for k in keys], goal_cum[i]) for i in range(len(goal_cum))]
        deltas["income"] = ds
        for k in out:
            c = [1 / (1 + math.exp(-(_logit(cum[k][i]) + ds[i]))) for i in range(len(ds))]
            for i in range(1, len(c)):
                c[i] = max(c[i], c[i - 1])
            edges = [0.0, *c, 1.0]
            out[k]["income"] = [edges[i + 1] - edges[i] for i in range(len(goal))]
    return out, deltas


RELEVANCE_FILE = "life_relevance.json"


def fact_descriptions() -> list[tuple[str, str]]:
    """可供篩選的生活事實（代碼, 說明），收入排第一。"""
    return [("income", "個人每月收入"), *((f.key, f.definition or f.label) for f in (*NEW_FACTS, *HOLDING_FACTS))]


def life_lines_for(record: Mapping[str, Any], keep: Sequence[str] | None) -> list[tuple[str, str]]:
    """只留下相關的事實；keep 為 None 時全部列出。"""
    if keep is None:
        return life_lines(record)
    labels = {"income": "個人每月收入", **{f.key: f.label for f in FACTS.values()}}
    wanted = {labels[k] for k in keep}
    return [(label, text) for label, text in life_lines(record) if label in wanted]

"""用任一外部指標的問卷施測凍結的人格集，存下原始回應。

可調的只有施測方式（抽樣與額外 prompt），人格集本身不動：
- condition：narrative（結構化欄位 + 敘事）、fields（只給結構化欄位）、none（不給人格的對照基準，只有舊管線 frame="" 支援）
- answer_format：distribution（各選項可能性，彙總時取平均或抽樣）或 choice（單選）
- guidance：prompts/survey/guidance/<name>.system.j2 的額外指示，插在問卷前面
- frame（作答框架實驗，prompts/survey/frames/）：roleplay 第一人稱扮演、observer 第三人稱預測、
  peer 估計身邊相近的人、pollster 資深民調員預測、group 直接估計族群比例；空字串為原本的 interview 管線
- self_aware：作答前先自我定位（附資料檔中的台灣參照點）
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from llm import PartialFailure, complete_many, get_settings, load_prompt
from llm.config import use_batch
from memory.bank import bank_requires_all_roles, load_bank, select as select_memories
from memory.events import events_for, load_perception, select_events
from memory.holdings import memory_roles
from memory.life import RELEVANCE_FILE, life_lines_for, life_roles
from memory.lived import INDUSTRY_LAYER, lived_lines
from memory.scope import load_scope, scope_lines
from memory.lived import load_rules as load_lived_rules
from memory.layers import load_layer
from personas.narrative import CARD_FIELDS, display_fields

from . import prior as prior_info
from .indicators import INDICATORS_DIR, TOTAL, Indicator, _spec_dir, load_indicator

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs" / "survey"
REFERENCE_POINTS = ROOT / "data" / "reference" / "tw_reference_points.yaml"
STATES = ROOT / "data" / "states" / "states.yaml"
NONE_BASELINE_CALLS = 50
GROUP_REPS = 5  # group 框架每個族群重複詢問的次數
MEMORY_MONTHS = 24  # 逐人生成記憶層的預設時間範圍
BANK_MONTHS = 6  # 記憶池的預設時間範圍
MEMORY_TRAITS = "traits-v1"  # 記憶池 f(x) 用的特質層
HOLDINGS_CARD_SKIP = ("insurance",)
LIFE_CARD_SKIP = ("insurance", "debt", "investing")  # 生活知識層涵蓋保險、貸款、投資
LIFE_CARD_FACTS = {"insurance": {"commercial_insurance", "reimbursement_medical"}, "debt": {"mortgage", "consumer_debt"},
                   "investing": {"investing"}}  # 開了持有狀態層時，人格卡不再列敘事裡的保險欄位，避免和抽樣結果打架
MEMORY_ROLES = "roles-v1"  # 記憶池 f(x) 用的角色層
RECENT_RATE = 2.0  # 從記憶池抽近況時，受訪月份平均抽幾則
FRAMES = ("roleplay", "observer", "peer", "pollster", "group")


def survey_period(ind: Indicator) -> str:
    """把指標期間寫成受訪情境的時間，例如 2026-10 → 2026 年 10 月、2025 → 2025 年。"""
    period = ind.period
    if len(period) == 7:
        return f"{period[:4]} 年 {int(period[5:])} 月"
    return f"{period} 年" if period else "最近"


def schema(ind: Indicator, answer_format: str, self_aware: bool = False) -> dict[str, Any]:
    # self_assessment 放第一個欄位，讓模型先寫自我定位再作答
    properties: dict[str, Any] = {"self_assessment": {"type": "string"}} if self_aware else {}
    for q in ind.questions:
        options = list(q.ask_options)
        if answer_format == "choice":
            properties[q.key] = {"type": "string", "enum": options}
        else:
            properties[q.key] = {
                "type": "object",
                "properties": {o: {"type": "integer"} for o in options},
                "required": options,
                "additionalProperties": False,
            }
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


@dataclass(frozen=True)
class RunConfig:
    indicator: str
    persona_set: str
    condition: str = "narrative"
    answer_format: str = "distribution"
    guidance: tuple[str, ...] = ()
    n: int | None = None
    tag: str = ""
    provider: str = ""  # 空字串 = 用 .env 的預設（開發預設為 Claude Haiku）
    model: str = ""
    frame: str = ""
    self_aware: bool = False
    # 人格之上的資料層（data/layers/<persona_set>/），只在 frame 管線使用
    traits_layer: str = ""  # 例如 traits-v1
    holdings_layer: str = ""  # 例如 holdings-v1：保險、儲蓄的持有狀態（抽樣決定，蓋過敘事）
    # 生活知識（記憶模組一），例如 life-v1：收入、住房、貸款、交通工具、子女、照顧、投資、保險、儲蓄。
    # 開啟時記憶分成三個模組呈現：生活知識、外部事件、短期記憶；生活角色也改由這一層決定。已含持有狀態層的三項，兩者不同時開
    life_layer: str = ""
    life_select: str = ""  # ""＝列出全部生活事實；relevant＝只列 data/indicators/<id>/life_relevance.json 判定相關的事實
    # 外部事件注入：data/events/<檔名>.yaml，或「檔名@事件id+事件id」只放指定事件；events_all=True 時窗內事件每個人都注意到
    events: str = ""
    events_months: int = 3
    events_all: bool = False
    events_cutoff_day: int = 17  # 調查月份的事件截止日（CCI 多在 18–21 日電訪）
    scope: str = ""  # 知識範圍參照（docs/knowledge-scope.md），例如 edu-v1
    omit_education: bool = False  # 基本資料不列教育程度（知識範圍實驗的 C 組）
    lived: str = ""  # 生活經驗層（docs/lived-experience.md）：configs/lived_rules.yaml 的版本，例如 lived-v1；需要 life_layer 才能依車、房、投資、房貸分人
    events_perception: str = ""  # 外部事件的感知層：data/events/perception/<名稱>.json（一般人接觸到的版本、家庭注意度）
    state: str = ""  # 短期認知：data/states/states.yaml 的狀態名稱（邊界測試用）
    # 先驗資訊（docs/events-prior.md）：pop＝上個月全體的真實分布（P1）；own＝這個人上個月的模擬回答（P2，需要 prior_seed）。只在 frame 管線使用
    prior: str = ""
    prior_seed: str = ""  # prior=own 時，鏈的起點（種子月的指標 id）；種子月用沒有先驗的施測（P0）
    memory_layer: str = ""  # 例如 memory-v1
    memory_mode: str = "monthly"  # monthly：只給逐月記憶；full：再加長期偏好摘要（只適用逐人生成的記憶層）
    memory_months: int = 0  # 記憶的時間範圍（月）；0 = 預設（記憶池 6 個月，逐人記憶層 24 個月）
    memory_rate: float = 1.5  # 記憶池：每月平均記得幾則（f(x) 的期望值）
    recent_layer: str = ""  # 例如 recent-v1（實際讀 recent-v1-<指標期間>）
    effort: str = ""  # 推理檔位（low / medium / high）；空字串 = 用 .env 的設定
    # 示範蒸餾：用較強模型（teacher）在同一指標的作答，挑 teacher_k 位當範例放進 system；評估時排除這些人
    teacher: str = ""  # 例如 claude-sonnet-5-5
    teacher_k: int = 6

    @property
    def run_id(self) -> str:
        parts = [self.indicator, self.persona_set, self.condition, self.answer_format,
                 "+".join(self.guidance) or "base", f"n{self.n or 'all'}"]
        if self.frame:
            parts.append(f"f-{self.frame}")
        if self.self_aware:
            parts.append("sa")
        if self.traits_layer:
            parts.append(f"T-{self.traits_layer}")
        if self.holdings_layer:
            parts.append(f"H-{self.holdings_layer}")
        if self.life_layer:
            parts.append(f"L-{self.life_layer}" + ("-rel" if self.life_select == "relevant" else ""))
        if self.scope:
            parts.append(f"K-{self.scope}")
        if self.omit_education:
            parts.append("noedu")
        if self.lived:
            parts.append(f"X-{self.lived}")
        if self.memory_layer.startswith("bank-"):
            parts.append(f"M-{self.memory_layer}-{self.memory_months or BANK_MONTHS}m-r{self.memory_rate:g}")
        elif self.memory_layer:
            parts.append(f"M-{self.memory_layer}-{self.memory_mode}" + (f"-{self.memory_months}m" if self.memory_months else ""))
        if self.recent_layer:
            parts.append(f"R-{self.recent_layer}")
        if self.events:
            parts.append(f"E-{self.events.replace(',', '+')}-{self.events_months}m" + ("-all" if self.events_all else "")
                         + (f"-d{self.events_cutoff_day}" if self.events_cutoff_day != 17 else "")
                         + (f"-P{self.events_perception}" if self.events_perception else ""))
        if self.state:
            parts.append(f"S-{self.state}")
        if self.prior:
            parts.append(f"PR-{self.prior}" + (f"-{self.prior_seed}" if self.prior_seed else ""))
        if self.effort:
            parts.append(f"e-{self.effort}")
        if self.teacher:
            parts.append(f"t-{self.teacher}-k{self.teacher_k}")
        if self.provider not in ("", "anthropic"):
            parts.append(f"p-{self.provider}")
        if self.model:
            parts.append(self.model.replace(":", "-").replace("/", "-"))  # ollama 的 qwen2.5:3b 含冒號，不能當路徑
        return "_".join(parts + ([self.tag] if self.tag else []))


def _card(narrative: dict[str, str], skip: tuple[str, ...] = ()) -> list[tuple[str, str]]:
    return [(label, narrative[key]) for key, label in CARD_FIELDS.items() if narrative.get(key) and key not in skip]


def _memory_roles(config: RunConfig) -> dict[str, set[str]]:
    """記憶池抽樣用的角色；開了生活知識層時生活角色由該層決定，只開持有狀態層時只有「有商業保險」由該層決定。"""
    roles = {pid: set(r["roles"]) for pid, r in load_layer(config.persona_set, MEMORY_ROLES).items()}
    if config.life_layer:
        life = load_layer(config.persona_set, config.life_layer)
        roles = {pid: life_roles(r, life[pid]) for pid, r in roles.items()}
    elif config.holdings_layer:
        holdings = load_layer(config.persona_set, config.holdings_layer)
        roles = {pid: memory_roles(r, holdings[pid]) for pid, r in roles.items()}
    return roles


def _life_keep(config: RunConfig, ind: Indicator) -> list[str] | None:
    """生活知識要列哪些事實：None＝全部；life_select=relevant 時讀指標的 life_relevance.json。"""
    if config.life_select != "relevant":
        return None
    path = _spec_dir(ind.id, INDICATORS_DIR) / RELEVANCE_FILE
    if not path.exists():
        raise ValueError(f"{ind.id} 沒有 {RELEVANCE_FILE}；先跑 scripts/build_life_relevance.py")
    return json.loads(path.read_text(encoding="utf-8"))["relevant"]


def _card_skip(config: RunConfig, keep: list[str] | None = None) -> tuple[str, ...]:
    """人格卡不再列敘事裡和抽樣結果相衝的欄位；只篩相關事實時，只拿掉實際列出的事實所對應的欄位。"""
    if config.life_layer:
        return LIFE_CARD_SKIP if keep is None else tuple(f for f, facts in LIFE_CARD_FACTS.items() if facts & set(keep))
    return HOLDINGS_CARD_SKIP if config.holdings_layer else ()


def respondents(personas: list[dict[str, Any]], ind: Indicator, n: int | None,
                life: Mapping[str, Mapping[str, Any]] | None = None) -> list[dict[str, Any]]:
    """開發子樣本取前 n 位，再依指標母體（年齡、母體條件）篩選。

    指標的 survey.life_filter（例如 {mortgage: true}）要求生活知識層的事實相符；這時要傳 life（生活知識層的紀錄）。
    """
    pool = [p for p in (personas[:n] if n else personas) if ind.eligible(p)]
    wanted = ind.survey.get("life_filter") or {}
    if not wanted:
        return pool
    if life is None:
        raise ValueError(f"{ind.id} 有 life_filter {wanted}，需要生活知識層")
    return [p for p in pool if all(life.get(p["persona_id"], {}).get(k) == v for k, v in wanted.items())]


def _filter_life(config: "RunConfig", ind: Indicator):
    """有 life_filter 的指標用來篩選的生活知識層（沒開生活知識層時用 life-v2）。"""
    return _layer(config.persona_set, config.life_layer or "life-v2") if ind.survey.get("life_filter") else None


def group_label(ind: Indicator, group_type: str, label: str) -> str:
    population = ind.survey.get("population", "成年民眾")
    if group_type == "total":
        return f"全體受訪者（{population}）"
    if group_type == "sex":
        return f"{label}性" if label in ("男", "女") else label
    if group_type == "age":
        return f"{label.rstrip('+')} 歲以上" if label.endswith("+") else f"{label} 歲"
    if group_type == "education":
        return f"教育程度為「{label}」的民眾"
    if group_type == "county":
        return f"居住在{label}的民眾"
    return f"{group_type}：{label}"


def _months_before(period: str, count: int) -> list[str]:
    """period 之前（不含）的 count 個月，例如 2026-10, 24 → 2024-10 … 2026-09。"""
    y, m = map(int, period.split("-"))
    out = []
    for _ in range(count):
        y, m = (y - 1, 12) if m == 1 else (y, m - 1)
        out.append(f"{y:04d}-{m:02d}")
    return out[::-1]


def _prior_answers(config: RunConfig) -> dict[str, dict[str, Any]]:
    """P2 的先驗：上游 run（上個月）每位人格的回答。"""
    return prior_info.load_own_answers(OUTPUTS / prior_info.own_prior_source(config).run_id)


def _own_prior_lines(ind: Indicator, answers: Mapping[str, Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """P2 的先驗內容（persona_id → 各題的文字）。上個月的回答不能用（缺題、全是 0）的人不放進來，由呼叫端排除。"""
    lines = {}
    for pid, answer in answers.items():
        try:
            lines[pid] = prior_info.own_prior_lines(ind, answer)
        except (KeyError, ValueError, TypeError, AttributeError):
            continue
    return lines


def _layer_blocks(config: RunConfig, ind: Indicator, personas_for_blocks: list[dict[str, Any]],
                  prior_lines: Mapping[str, list[dict[str, Any]]] | None = None) -> list:
    """依超參數組出各資料層的區塊渲染函式（persona_id → RenderedPrompt）。

    prior_lines：P2 的先驗內容（persona_id → 各題的文字，見 _own_prior_lines）；prior='own' 時必須提供。
    """
    blocks = []
    if config.scope:
        cells, scope_prompt = load_scope(config.scope), load_prompt("survey/blocks/scope")
        by_id_scope = {p["persona_id"]: p for p in personas_for_blocks}

        def scope_block(pid: str):
            lines = scope_lines(by_id_scope[pid], cells)
            return scope_prompt.render(lines=lines) if lines else None

        blocks.append(scope_block)
    if config.life_layer and config.holdings_layer:
        raise ValueError("生活知識層已含持有狀態層的三項，life_layer 與 holdings_layer 不同時開")
    if config.traits_layer:
        traits, traits_prompt = load_layer(config.persona_set, config.traits_layer), load_prompt("survey/blocks/traits")
        blocks.append(lambda pid: traits_prompt.render(traits=traits[pid]))
    if config.holdings_layer:
        holdings, holdings_prompt = load_layer(config.persona_set, config.holdings_layer), load_prompt("survey/blocks/holdings")
        blocks.append(lambda pid: holdings_prompt.render(holdings=holdings[pid]))
    if config.life_layer:
        life, life_prompt = load_layer(config.persona_set, config.life_layer), load_prompt("survey/blocks/life")
        keep = _life_keep(config, ind)
        if keep != []:  # 一項都不相關時整個區塊不放
            blocks.append(lambda pid: life_prompt.render(lines=life_lines_for(life[pid], keep)))
    if config.lived:
        rules = load_lived_rules()
        if rules["version"] != config.lived:
            raise ValueError(f"lived={config.lived}，但 configs/lived_rules.yaml 是 {rules['version']}")
        if len(ind.period) != 7:
            raise ValueError(f"生活經驗層需要月份層級的指標期間，{ind.id} 是 {ind.period}")
        lived_life = load_layer(config.persona_set, config.life_layer) if config.life_layer else {}
        industries, lived_prompt = load_layer(config.persona_set, INDUSTRY_LAYER), load_prompt("survey/blocks/lived")
        by_id_lived = {p["persona_id"]: p for p in personas_for_blocks}

        def lived_block(pid: str):
            lines = lived_lines(by_id_lived[pid], lived_life.get(pid), industries[pid]["industry"], ind.period, rules)
            return lived_prompt.render(lines=lines) if lines else None

        blocks.append(lived_block)
    if config.memory_layer.startswith("bank-"):
        if len(ind.period) != 7:
            raise ValueError(f"記憶層需要月份層級的指標期間，{ind.id} 是 {ind.period}")
        bank = load_bank(config.memory_layer)
        all_roles = bank_requires_all_roles(config.memory_layer)
        months = _months_before(ind.period, config.memory_months or BANK_MONTHS)
        missing = [m for m in months if m not in bank]
        if missing:
            raise ValueError(f"記憶池 {config.memory_layer} 缺少月份 {missing}；請先補建（記憶池只能追加）")
        traits = load_layer(config.persona_set, MEMORY_TRAITS)
        roles = _memory_roles(config)
        bank_prompt = load_prompt("survey/blocks/memory_modules" if config.life_layer else "survey/blocks/memory")
        by_id = {p["persona_id"]: p for p in personas_for_blocks}

        def bank_block(pid: str):
            memories = select_memories(by_id[pid], traits[pid], roles[pid], bank, months, rate=config.memory_rate,
                                       require_all_roles=all_roles)
            injected = _injected_events(config, ind, by_id[pid], traits[pid])
            if config.life_layer:  # 三個模組：外部事件（記憶池的公共記憶＋注入的真實事件）與短期記憶分開列
                events = sorted([m for m in memories if m["scope"] == "public"] + injected, key=lambda m: m["month"])
                return bank_prompt.render(events=events, personal=[m for m in memories if m["scope"] != "public"])
            return bank_prompt.render(memories=sorted(memories + injected, key=lambda m: m["month"]), long_term=None)

        blocks.append(bank_block)
    elif config.memory_layer:
        if len(ind.period) != 7:
            raise ValueError(f"記憶層需要月份層級的指標期間，{ind.id} 是 {ind.period}")
        streams, memory_prompt = load_layer(config.persona_set, config.memory_layer), load_prompt("survey/blocks/memory")
        window = set(_months_before(ind.period, config.memory_months or MEMORY_MONTHS))
        keep_summary = config.memory_mode == "full"

        def memory_block(pid: str):
            stream = streams[pid]
            memories = [m for m in stream["memories"] if m["month"] in window]
            return memory_prompt.render(memories=memories, long_term=stream["long_term"] if keep_summary else None)

        blocks.append(memory_block)
    if config.events and not config.memory_layer.startswith("bank-"):
        event_traits, events_prompt = load_layer(config.persona_set, MEMORY_TRAITS), load_prompt("survey/blocks/events")
        by_id_events = {p["persona_id"]: p for p in personas_for_blocks}

        def events_block(pid: str):
            events = _injected_events(config, ind, by_id_events[pid], event_traits[pid])
            return events_prompt.render(events=events) if events else None

        blocks.append(events_block)
    if config.recent_layer.startswith("bank-"):
        # 近況也從記憶池來：受訪月份的個人事件，以 f(x) 抽 1 到 3 則（與長期記憶用不同的種子）
        bank = load_bank(config.recent_layer)
        if ind.period not in bank:
            raise ValueError(f"記憶池 {config.recent_layer} 缺少受訪月份 {ind.period}；請先補建")
        month_pool = {ind.period: [i for i in bank[ind.period] if i["scope"] == "personal"]}
        traits = load_layer(config.persona_set, MEMORY_TRAITS)
        roles = _memory_roles(config)
        all_roles_recent = bank_requires_all_roles(config.recent_layer)
        recent_prompt = load_prompt("survey/blocks/recent_bank")
        by_id_recent = {p["persona_id"]: p for p in personas_for_blocks}

        def bank_recent(pid: str):
            events = select_memories(by_id_recent[pid], traits[pid], roles[pid], month_pool, [ind.period],
                                     rate=RECENT_RATE, cap=3, seed=1, require_all_roles=all_roles_recent)
            return recent_prompt.render(events=[e["text"] for e in events])

        blocks.append(bank_recent)
    elif config.recent_layer:
        recent = load_layer(config.persona_set, f"{config.recent_layer}-{ind.period}")
        recent_prompt = load_prompt("survey/blocks/recent")
        blocks.append(lambda pid: recent_prompt.render(recent=recent[pid]))
    if config.state:
        states = yaml.safe_load(STATES.read_text(encoding="utf-8"))
        if config.state not in states:
            raise ValueError(f"未知的狀態 {config.state}；可用：{sorted(states)}")
        state_prompt = load_prompt("survey/blocks/state").render(text=states[config.state])
        blocks.append(lambda pid: state_prompt)
    if config.prior:
        # 先驗放在最後：最靠近題目，且是這個 run 和 P0 唯一的差別
        label = prior_info.period_label(prior_info.previous_period(ind.period))
        if config.prior == "pop":
            pop_block = load_prompt("survey/blocks/prior_pop").render(period=label, lines=prior_info.population_prior(ind))
            blocks.append(lambda pid: pop_block)
        else:
            own_prompt = load_prompt("survey/blocks/prior_own")
            blocks.append(lambda pid: own_prompt.render(period=label, lines=prior_lines[pid]))
    return blocks


@lru_cache(maxsize=None)
def _layer(persona_set: str, layer_id: str) -> dict[str, dict[str, Any]]:
    return load_layer(persona_set, layer_id)


def _injected_events(config: RunConfig, ind: Indicator, persona: dict[str, Any], traits: dict[str, Any]) -> list[dict]:
    if not config.events:
        return []
    perception = load_perception(config.events_perception) if config.events_perception else None
    life = _layer(config.persona_set, config.life_layer).get(persona["persona_id"]) if perception and config.life_layer else None
    return select_events(persona, traits, events_for(config.events), ind.period, months=config.events_months,
                         cutoff_day=config.events_cutoff_day, notice_all=config.events_all, perception=perception, life=life)


def _teacher_examples(config: RunConfig, ind: Indicator, personas: list[dict[str, Any]]) -> tuple[list[dict], set[str]]:
    """從 teacher 模型在同一指標、同一人格集上的作答，依年齡分層挑 teacher_k 位當範例。"""
    teacher_run = RunConfig(indicator=ind.id, persona_set=config.persona_set, n=300, frame="roleplay", model=config.teacher)
    path = OUTPUTS / teacher_run.run_id / "responses.jsonl"
    if not path.exists():
        raise ValueError(f"找不到 teacher 的作答 {teacher_run.run_id}；請先用 {config.teacher} 跑一次")
    by_id = {p["persona_id"]: p for p in personas}
    answers = {r["persona_id"]: r["answer"] for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if r}
    ordered = sorted((pid for pid in answers if pid in by_id), key=lambda pid: (by_id[pid]["age"], pid))
    step = len(ordered) / config.teacher_k
    chosen = [ordered[int(step * (i + 0.5))] for i in range(config.teacher_k)]
    examples = []
    for pid in chosen:
        p, story = display_fields(by_id[pid]), by_id[pid]["narrative"]
        card = (f"{p['sex']}性，{p['age']} 歲，住在{p['county']}，{p['education']}，{p['labor_status']}；"
                f"{story['occupation']}。{story['savings_spending']}")
        rows = []
        for q in ind.questions:
            a = answers[pid][q.key]
            if isinstance(a, str):
                dist = [(a, 100)]
            else:
                total = sum(max(float(v), 0.0) for v in a.values()) or 1.0
                dist = [(o, round(100 * max(float(v), 0.0) / total)) for o, v in a.items()]
            rows.append({"key": q.key, "dist": dist})
        examples.append({"card": card, "answers": rows})
    return examples, set(chosen)


def _check_prior(config: RunConfig) -> None:
    if not config.prior:
        if config.prior_seed:
            raise ValueError("prior_seed 只在 prior='own' 時有意義")
        return
    if config.prior not in prior_info.PRIOR_KINDS:
        raise ValueError(f"未知的 prior：{config.prior!r}；可用：{prior_info.PRIOR_KINDS}")
    if config.frame in ("", "group") or config.condition == "none":
        raise ValueError(f"{config.run_id}：prior 只支援 frame 管線的逐人施測（不含 group 與 condition='none'）")
    if (config.prior == "own") != bool(config.prior_seed):
        raise ValueError("prior='own' 需要 prior_seed；prior='pop' 不能有 prior_seed")


def _build_frame_items(personas: list[dict[str, Any]], config: RunConfig, ind: Indicator, questions: list[dict],
                       prior_answers: Mapping[str, Mapping[str, Any]] | None = None):
    """框架實驗的新管線：共用背景 + 框架 + 問卷本體（全部可快取），受訪者或族群放 user。"""
    if config.frame not in FRAMES:
        raise ValueError(f"未知的 frame：{config.frame}")
    _check_prior(config)
    if config.condition == "none":
        # 新管線只認 narrative 與 fields；none 以前會悄悄當成 fields（只給結構化欄位），結果名實不符
        raise ValueError(
            f"{config.run_id}：frame={config.frame!r} 的新管線不支援 condition='none'（不給人格的基準）。"
            "none 基準目前只在舊管線有，需要時請用 frame=\"\"。"
        )
    reference_points = yaml.safe_load(REFERENCE_POINTS.read_text(encoding="utf-8")) if config.self_aware else []
    background = load_prompt("shared/simulator_background").render()
    frame = load_prompt(f"survey/frames/{config.frame}").render(
        survey_period=survey_period(ind), mode=ind.mode, **({"population": ind.survey.get("population", "成年民眾")} if config.frame == "group" else {})
    )
    body = load_prompt("survey/frame_questionnaire").render(
        questions=questions, frame=config.frame, self_aware=config.self_aware, reference_points=reference_points
    )
    system = background.system + frame.system + body.system
    subject = load_prompt("survey/subject_noedu" if config.omit_education else "survey/subject")
    items, hashes, extra = {}, [background.prompt_hash, frame.prompt_hash, body.prompt_hash], {}
    guidance = [load_prompt(f"survey/guidance/{name}").render() for name in config.guidance]
    for g in guidance:  # 作答指示接在問卷本體之後（同樣可快取）
        system = system + g.system
        hashes.append(g.prompt_hash)
    teacher_ids: set[str] = set()
    if config.teacher:
        examples, teacher_ids = _teacher_examples(config, ind, personas)
        teacher_block = load_prompt("survey/blocks/teacher").render(examples=examples)
        system = system + teacher_block.system
        hashes.append(teacher_block.prompt_hash)
        extra["teacher_ids"] = sorted(teacher_ids)
    if config.frame == "group":
        cells = [TOTAL] + [(g.group_type, label) for g in ind.groups for label in g.labels]
        group_items = {}
        for ci, (gt, label) in enumerate(cells, 1):
            rp = subject.render(persona=None, narrative=None, card=[], group_label=group_label(ind, gt, label))
            for rep in range(1, GROUP_REPS + 1):
                item_id = f"G{ci:03d}r{rep}"
                items[item_id] = (system, rp.user)
                group_items[item_id] = [gt, label]
            hashes.append(rp.prompt_hash)
        extra["group_items"] = group_items
    else:
        prior_lines = None
        if config.prior == "own":
            prior_lines = _own_prior_lines(ind, prior_answers if prior_answers is not None else _prior_answers(config))
        layers = _layer_blocks(config, ind, personas, prior_lines)
        card_skip = _card_skip(config, _life_keep(config, ind) if config.life_layer else None)
        # 上個月沒有可用回答的人（P2：上游失敗、無法解析、全是 0）沒有先驗，整個鏈都不再施測他；評估只用共同的人格
        no_prior = {p["persona_id"] for p in personas if prior_lines is not None and p["persona_id"] not in prior_lines}
        if config.prior == "own":
            extra["prior_missing"] = sorted(no_prior & {p["persona_id"] for p in respondents(personas, ind, config.n, _filter_life(config, ind))})
        # 被拿去當範例的人不參與評估，避免直接照抄
        for persona in (p for p in respondents(personas, ind, config.n, _filter_life(config, ind))
                        if p["persona_id"] not in teacher_ids and p["persona_id"] not in no_prior):
            narrative = persona.get("narrative") if config.condition == "narrative" else None
            rp = subject.render(persona=display_fields(persona), narrative=narrative,
                                card=_card(narrative, skip=card_skip) if narrative else [],
                                group_label=None)
            blocks = [b for b in (render(persona["persona_id"]) for render in layers) if b is not None]
            # 資料層區塊插在受訪者資料之後、最後一行作答指示之前
            head, _, last = rp.user.rpartition("\n")
            user = "\n\n".join([head.rstrip(), *(b.user for b in blocks), last]) if blocks else rp.user
            items[persona["persona_id"]] = (system, user)
            hashes.extend([rp.prompt_hash, *(b.prompt_hash for b in blocks)])
    versions = dict(background.versions) | dict(frame.versions) | dict(body.versions) | {subject.user.id: subject.user.version}
    for g in guidance:
        versions |= dict(g.versions)
    if config.teacher:
        versions |= dict(teacher_block.versions)
    if config.prior:
        template = load_prompt(f"survey/blocks/prior_{config.prior}").user
        versions[template.id] = template.version
        source = prior_info.own_prior_source(config) if config.prior == "own" else None
        extra["prior"] = {"kind": config.prior, "seed": config.prior_seed or None, "source_run": source.run_id if source else None}
        if source and (OUTPUTS / source.run_id / "responses.jsonl").exists():
            extra["prior"]["source_digest"] = prior_info.responses_digest(OUTPUTS / source.run_id)
    for extra_block, on in (("events", config.events and not config.memory_layer.startswith("bank-")), ("state", config.state),
                            ("lived", config.lived), ("scope", config.scope)):
        if on:
            template = load_prompt(f"survey/blocks/{extra_block}").user
            versions[template.id] = template.version
    for block in ("traits", "holdings", "life", "memory", "recent"):
        layer = getattr(config, f"{block}_layer")
        if layer:
            name = "recent_bank" if block == "recent" and layer.startswith("bank-") else block
            name = "memory_modules" if block == "memory" and config.life_layer and layer.startswith("bank-") else name
            template = load_prompt(f"survey/blocks/{name}").user
            versions[template.id] = template.version
    digest = hashlib.sha256("".join(hashes).encode()).hexdigest()
    return items, {"prompt_versions": json.dumps(versions, ensure_ascii=False), "prompt_digest": digest, **extra}


def build_items(personas: list[dict[str, Any]], config: RunConfig, *,
                prior_answers: Mapping[str, Mapping[str, Any]] | None = None) -> tuple[dict[str, tuple], dict[str, Any]]:
    """prior_answers 只給預覽與測試用：沒有上游 run 時，指定 P2 的先驗（persona_id → 上個月的回答）。"""
    ind = load_indicator(config.indicator)
    questions = [{"key": q.key, "text": q.text, "options": q.ask_options} for q in ind.questions]
    if config.frame:
        return _build_frame_items(personas, config, ind, questions, prior_answers)
    if config.prior:
        raise ValueError(f"{config.run_id}：prior 需要 frame 管線（frame 不能是空字串）")
    prompt = load_prompt("survey/questionnaire")
    respondent = load_prompt("survey/respondent")
    guidance = [load_prompt(f"survey/guidance/{name}").render() for name in config.guidance]
    common = {"questions": questions, "answer_format": config.answer_format, "survey_period": survey_period(ind), "mode": ind.mode}
    system_rp = prompt.render(**common)
    # 順序：共用背景、受訪情境、額外指示（合成一段）、問卷本體 → 全部固定可快取；受訪者放 user
    extra = ("\n\n".join(text for g in guidance for text in g.system),) if guidance else ()
    system = system_rp.system[:-1] + extra + system_rp.system[-1:]

    items, hashes = {}, [system_rp.prompt_hash] + [g.prompt_hash for g in guidance]
    if config.condition == "none":
        user = respondent.render(persona=None, narrative=None, card=[]).user
        items = {f"R{i:04d}": (system, user) for i in range(1, NONE_BASELINE_CALLS + 1)}
        hashes.append(hashlib.sha256(user.encode()).hexdigest())
    else:
        for persona in respondents(personas, ind, config.n, _filter_life(config, ind)):
            narrative = persona.get("narrative") if config.condition == "narrative" else None
            rp = respondent.render(persona=display_fields(persona), narrative=narrative, card=_card(narrative) if narrative else [])
            items[persona["persona_id"]] = (system, rp.user)
            hashes.append(rp.prompt_hash)
    digest = hashlib.sha256("".join(hashes).encode()).hexdigest()
    versions = dict(system_rp.versions) | {respondent.user.id: respondent.user.version}
    return items, {"prompt_versions": json.dumps(versions, ensure_ascii=False), "prompt_digest": digest}


def _atomic_write(path: Path, text: str) -> None:
    """先寫暫存檔再 rename：中途中斷時，目標檔要嘛是舊的完整內容，要嘛是新的完整內容。"""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _warn(message: str) -> None:
    print(f"[survey.run] {message}", file=sys.stderr, flush=True)


def _call_llm(items: Mapping[str, tuple], config: RunConfig, ind: Indicator, max_tokens: int,
              batch_state: Path) -> tuple[dict, dict[str, str]]:
    """送出 items，回傳 (成功的結果, 失敗)；部分失敗不中斷，其他例外照常往上拋。"""
    settings = get_settings()
    if config.effort:
        settings = replace(settings, anthropic_effort=config.effort, openai_reasoning_effort=config.effort)
    try:
        return complete_many(
            dict(items), provider=config.provider or None, model=config.model or None, settings=settings,
            output_schema=schema(ind, config.answer_format, config.self_aware), max_tokens=max_tokens,
            batch_state=batch_state,
        ), {}
    except PartialFailure as exc:
        return exc.results, dict(exc.failures)


def _answer_rows(results: Mapping[str, Any], failures: dict[str, str]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """把 LLM 結果整理成 responses.jsonl 的列與用量；無法解析的回應記進 failures（就地修改）。"""
    usage = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
    rows = []
    for pid in sorted(results):
        r = results[pid]
        usage["input"] += r.input_tokens
        usage["output"] += r.output_tokens
        usage["cache_read"] += r.cache_read_tokens
        usage["cache_write"] += r.cache_write_tokens
        try:
            answer = json.loads(r.text)
        except json.JSONDecodeError:  # 弱模型可能給出不合格的 JSON：記成失敗，不中斷整個 run
            failures[pid] = f"invalid JSON: {r.text[:80]!r}"
            continue
        rows.append({"persona_id": pid, "answer": answer, "stop_reason": r.stop_reason})
    return rows, usage


def _jsonl(rows: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def _retry_failed(out: Path, saved: dict[str, Any], items: Mapping[str, tuple], config: RunConfig, ind: Indicator,
                  max_tokens: int, batch_state: Path) -> Path:
    """只重送 run.json 記錄的失敗者；成功的附加到 responses.jsonl，累加用量並更新 failures。"""
    todo = {pid: items[pid] for pid in saved["failures"] if pid in items}
    if not todo:
        _warn(f"{config.run_id} 的失敗名單不在這次的受訪者裡，沒有東西可補跑")
        return out
    _warn(f"{config.run_id}：補跑 {len(todo)} 筆失敗")
    results, new_failures = _call_llm(todo, config, ind, max_tokens, batch_state)
    rows, usage = _answer_rows(results, new_failures)

    responses_path = out / "responses.jsonl"
    # 舊檔裡若已有補跑對象的列（上次寫完 responses 還沒更新 run.json 就中斷），先去掉，避免重複
    kept = [line for line in responses_path.read_text(encoding="utf-8").splitlines()
            if line and json.loads(line)["persona_id"] not in todo]
    _atomic_write(responses_path, "".join(line + "\n" for line in kept) + _jsonl(rows))
    meta = dict(saved)
    meta["failures"] = {pid: msg for pid, msg in saved["failures"].items() if pid not in todo} | new_failures
    meta["usage"] = {k: saved["usage"].get(k, 0) + v for k, v in usage.items()}
    meta["model"] = saved.get("model") or (next(iter(results.values())).model if results else None)
    meta["retries"] = saved.get("retries", 0) + 1
    _atomic_write(out / "run.json", json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    batch_state.unlink(missing_ok=True)
    if meta["failures"]:
        _warn(f"{config.run_id}：補跑後仍有 {len(meta['failures'])} 筆失敗")
    return out


DEFAULT_MAX_TOKENS = 4000
LLM_KEYS = ("provider", "model", "effort", "max_tokens")  # run.json 的 llm 欄位；沿用時逐項比對


def effective_llm(config: RunConfig, max_tokens: int = DEFAULT_MAX_TOKENS) -> dict[str, Any]:
    """這次實際會用的 provider、模型、推理檔位與 max_tokens（config 沒指定的，補上 .env 的設定）。

    和 client.complete_many 的解析規則一致；ollama 沒有推理檔位，記成空字串。
    """
    settings = get_settings()
    provider = config.provider or settings.provider
    model = config.model or {"anthropic": settings.anthropic_model, "openai": settings.openai_model,
                             "ollama": settings.ollama_model}.get(provider, "")
    effort = config.effort or {"anthropic": settings.anthropic_effort, "openai": settings.openai_reasoning_effort}.get(provider, "")
    return {"provider": provider, "model": model, "effort": effort, "max_tokens": max_tokens}


def check_reusable(run_dir: Path, config: RunConfig, *, prompt_digest: str | None = None, max_tokens: int | None = None) -> None:
    """已完成的 run 能不能沿用：prompt 摘要、模型、推理檔位、provider、max_tokens 都要和現在一致，否則拋 RuntimeError。

    - run.json 不存在：沒有東西要比，直接通過。
    - prompt_digest、max_tokens 傳 None 就不比那一項。
    - run.json 沒記錄 llm 欄位（舊的 run）：該項不比，照舊沿用。
    """
    meta_path = run_dir / "run.json"
    if not meta_path.exists():
        return
    saved = json.loads(meta_path.read_text(encoding="utf-8"))
    if prompt_digest is not None and saved["prompt_digest"] != prompt_digest:
        raise RuntimeError(f"{config.run_id} 已存在但 prompt 已改版；請換 --tag 另開一個 run")
    recorded = saved.get("llm") or {}
    now = effective_llm(config, DEFAULT_MAX_TOKENS if max_tokens is None else max_tokens)
    diffs = [f"{key}：run.json 記錄 {recorded[key]!r}，現在是 {now[key]!r}" for key in LLM_KEYS
             if key in recorded and not (key == "max_tokens" and max_tokens is None) and recorded[key] != now[key]]
    if diffs:
        raise RuntimeError(f"{config.run_id} 已存在，但當時的設定和現在不同（{'；'.join(diffs)}）。"
                           "沿用會把舊設定的答案當成新設定的結果；請換 --tag（或 run_id）另開一個 run，或先刪掉這個 run 資料夾")


def run(personas: list[dict[str, Any]], config: RunConfig, *, max_tokens: int = DEFAULT_MAX_TOKENS, retry_failures: bool = False) -> Path:
    """施測並把原始回應寫到 outputs/survey/<run_id>/；已完成且 prompt 相同的 run 直接沿用。

    - 完成的判斷是 run.json 存在。兩個檔都先寫暫存檔再 rename，responses.jsonl 先、run.json 最後。
      只有 responses.jsonl 沒有 run.json 的資料夾是中斷留下的半套，會清掉重來。
    - 沿用的 run 如果 run.json 的 failures 非空，只印警告、不自動補跑（避免意外花錢）；
      retry_failures=True 才只重送失敗者，結果附加到 responses.jsonl，並累加 run.json 的用量。
    - 走 Batches API 時，batch id 記在 <run_id>/batch.json；中斷後重跑會續取而不是重送。
    """
    out = OUTPUTS / config.run_id
    responses_path, meta_path, batch_state = out / "responses.jsonl", out / "run.json", out / "batch.json"
    items, prompt_info = build_items(personas, config)
    if meta_path.exists():
        saved = json.loads(meta_path.read_text(encoding="utf-8"))
        check_reusable(out, config, prompt_digest=prompt_info["prompt_digest"], max_tokens=max_tokens)
        if not responses_path.exists():
            raise RuntimeError(f"{config.run_id} 有 run.json 但沒有 responses.jsonl，資料不完整；請人工檢查，不會自動處理")
        failures = saved.get("failures") or {}
        if not failures:
            return out
        if not retry_failures:
            _warn(f"警告：{config.run_id} 沿用既有結果，其中 {len(failures)} 筆失敗（例：{sorted(failures)[:3]}）；"
                  "沒有自動補跑。要補跑請加 --retry-failures（run(..., retry_failures=True)），只會重送失敗者")
            return out
        return _retry_failed(out, saved, items, config, load_indicator(config.indicator), max_tokens, batch_state)
    if responses_path.exists():
        _warn(f"{config.run_id} 只有 responses.jsonl 沒有 run.json，是上次中斷留下的半套結果；清掉重跑"
              "（若有 batch.json 會續取已送出的批次，不會重複計費）")
        responses_path.unlink()

    ind = load_indicator(config.indicator)
    results, failures = _call_llm(items, config, ind, max_tokens, batch_state)
    rows, usage = _answer_rows(results, failures)
    out.mkdir(parents=True, exist_ok=True)
    llm = effective_llm(config, max_tokens)
    meta = {
        "config": asdict(config) | {"run_id": config.run_id},
        "model": next(iter(results.values())).model if results else None,
        "llm": llm,  # 當時實際的 provider / 模型 / 檔位 / max_tokens，沿用時比對
        "batch": bool(llm["provider"] == "anthropic" and use_batch(llm["model"])),  # 有沒有走 Batch（算花費用，不參與沿用比對）
        "usage": usage,
        "failures": failures,
        **prompt_info,
    }
    _atomic_write(responses_path, _jsonl(rows))
    _atomic_write(meta_path, json.dumps(meta, ensure_ascii=False, indent=2) + "\n")  # 最後寫：存在才算完成
    batch_state.unlink(missing_ok=True)
    return out

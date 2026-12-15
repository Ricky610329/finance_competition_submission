"""白話版報告的「prompt 組裝器」資料：用系統實際送給 AI 的 prompt，拆成有標籤的區塊。

不呼叫 API，只渲染 prompt（survey.runner.build_items）。區塊的切法是用 runner 自己的渲染函式重組：
- 前半段（system）：背景說明、受訪情境、問卷題目、作答提醒，各自渲染後與 build_items 的 system 逐段比對。
- 後半段（user）：受訪者資料、生活描述（subject 模板）＋ _layer_blocks 的各資料層區塊＋結尾指示，
  用和 runner 相同的方式（"\\n\\n" 相接）組回去，必須和 build_items 的字串完全相同；不同就丟 AssertionError，建置失敗。
"""

from __future__ import annotations

import statistics
from dataclasses import replace
from itertools import product
from typing import Any

import yaml

from llm import load_prompt
from personas.narrative import display_fields
from survey.indicators import Indicator, load_indicator
from survey.routing import config_for
from survey.runner import (
    FRAMES,
    STATES,
    RunConfig,
    _card,
    _card_skip,
    _layer_blocks,
    _life_keep,
    build_items,
    respondents,
    survey_period,
)

INDICATOR = "cci_2026_08"
NEWS_FILE = "recent_events_2026"
PERCEPTION = "perceived-v1"
GUIDANCE = "lay_expectations"
SEP = "\n\n"  # runner 組 user 時各區塊之間的分隔

# 區塊標籤 → 顏色類別（前端用 CSS 類別上色；每個區塊另外有文字標籤，不只靠顏色）
LABEL_CLASS = {
    "背景說明": "k1", "受訪情境": "k1", "問卷題目": "k2", "作答提醒": "k3",
    "基本資料": "k4", "生活描述": "k4", "生活事實": "k5", "社會上的事": "k6", "自己最近的事": "k7",
    "記憶（社會與個人混在一起）": "k7", "當下狀態": "k8", "結尾指示": "k9",
}
MEMORY_HEADS = (("最近幾個月，這個人注意到的社會上的事", "社會上的事"), ("最近幾個月，這個人自己生活中發生的事", "自己最近的事"))
STATE_NAMES = ("drunk", "fatigue")


def join_blocks(blocks: list[tuple[str, str]]) -> str:
    """區塊 → 完整字串（和 runner 組 user 的方式相同）。"""
    return SEP.join(text for _, text in blocks)


def split_memory_modules(text: str) -> list[tuple[str, str]]:
    """memory_modules 模板的輸出（社會上的事、自己最近的事兩段）→ 帶標籤的兩段。

    注意：事件內文可能自帶換行（原始新聞的 facts 結尾有換行），所以不能單純用空行切，
    要用標題位置切。兩段之間必須剛好是 runner 分隔區塊用的空行（SEP），接回去必須等於原字串；對不上就丟錯，不猜。
    """
    found = sorted((text.index(head), name) for head, name in MEMORY_HEADS if head in text)
    if not found or found[0][0] != 0:
        raise ValueError(f"記憶區塊的開頭認不得：{text[:30]!r}")
    out = []
    for i, (start, name) in enumerate(found):
        end = found[i + 1][0] - len(SEP) if i + 1 < len(found) else len(text)
        if i + 1 < len(found) and text[end:found[i + 1][0]] != SEP:
            raise ValueError("記憶區塊兩段之間不是預期的空行")
        out.append((name, text[start:end]))
    assert join_blocks(out) == text
    return out


def split_subject(head: str) -> list[tuple[str, str]]:
    """subject 模板的人物段 → 基本資料、生活描述（有敘事時以「關於這個人：」起頭）。"""
    marker = SEP + "關於這個人："
    if marker not in head:
        return [("基本資料", head)]
    basic, _, rest = head.partition(marker)
    out = [("基本資料", basic), ("生活描述", "關於這個人：" + rest)]
    assert join_blocks(out) == head
    return out


def toggle_config(base: RunConfig, desc: int, life: int, mem: int, news: int, state: int, hint: int) -> RunConfig:
    """開關組合 → RunConfig。news：0 不放、1 原始新聞、2 口語版；state：0 無、1 喝醉、2 疲勞。"""
    over: dict[str, Any] = {}
    if not desc:
        over["condition"] = "fields"
    if not life:
        over["life_layer"] = ""
    if not mem:
        over["memory_layer"] = ""
    if news:
        over["events"] = NEWS_FILE
    if news == 2:
        over["events_perception"] = PERCEPTION
    if state:
        over["state"] = STATE_NAMES[state - 1]
    if hint:
        over["guidance"] = (GUIDANCE,)
    cfg = replace(base, **over)
    if cfg.life_layer and cfg.holdings_layer:  # runner 會擋；這裡的路由沒有 holdings，保險起見
        cfg = replace(cfg, holdings_layer="")
    return cfg


def _layer_labels(cfg: RunConfig, ind: Indicator) -> list[str]:
    """_layer_blocks 產生的區塊順序對應的標籤；對不上時由呼叫端的斷言擋下。"""
    labels = []
    if cfg.traits_layer or cfg.holdings_layer:
        raise ValueError("這個組裝器只處理生活知識／記憶池／事件／狀態四種資料層")
    if cfg.life_layer and _life_keep(cfg, ind) != []:
        labels.append("生活事實")
    if cfg.memory_layer.startswith("bank-"):
        labels.append("記憶")
    elif cfg.memory_layer:
        raise ValueError("只支援記憶池")
    if cfg.events and not cfg.memory_layer.startswith("bank-"):
        labels.append("社會上的事")
    if cfg.recent_layer:
        raise ValueError("不支援近況層")
    if cfg.state:
        labels.append("當下狀態")
    return labels


def build_blocks(persona: dict[str, Any], cfg: RunConfig) -> dict[str, list[tuple[str, str]]]:
    """一位受訪者在這組設定下的完整 prompt，拆成 {system: [(標籤, 文字)], user: [(標籤, 文字)]}。

    重組後與 build_items 的輸出逐字相同，否則 AssertionError。
    """
    ind = load_indicator(cfg.indicator)
    items, _ = build_items([persona], cfg)
    (real_system, real_user), = items.values()

    # 前半段
    questions = [{"key": q.key, "text": q.text, "options": q.ask_options} for q in ind.questions]
    parts = [("背景說明", load_prompt("shared/simulator_background").render().system),
             ("受訪情境", load_prompt(f"survey/frames/{cfg.frame}").render(survey_period=survey_period(ind), mode=ind.mode).system),
             ("問卷題目", load_prompt("survey/frame_questionnaire").render(questions=questions, frame=cfg.frame, self_aware=cfg.self_aware,
                                                                         reference_points=[]).system)]
    parts += [("作答提醒", load_prompt(f"survey/guidance/{g}").render().system) for g in cfg.guidance]
    system = [(label, text) for label, texts in parts for text in texts]
    assert tuple(t for _, t in system) == tuple(real_system), "前半段（system）重組後和 build_items 不同"

    # 後半段
    narrative = persona.get("narrative") if cfg.condition == "narrative" else None
    card_skip = _card_skip(cfg, _life_keep(cfg, ind) if cfg.life_layer else None)
    rp = load_prompt("survey/subject").render(persona=display_fields(persona), narrative=narrative,
                                              card=_card(narrative, skip=card_skip) if narrative else [], group_label=None)
    head, _, last = rp.user.rpartition("\n")
    user = split_subject(head.rstrip())
    rendered = [b for b in (render(persona["persona_id"]) for render in _layer_blocks(cfg, ind, [persona])) if b is not None]
    labels = _layer_labels(cfg, ind)
    assert len(rendered) == len(labels), f"資料層區塊數 {len(rendered)} 和標籤數 {len(labels)} 對不上"
    for label, block in zip(labels, rendered):
        if not block.user:
            raise ValueError(f"{label} 區塊是空的（這位受訪者在此設定下沒有內容）")
        if label == "記憶":
            user += split_memory_modules(block.user) if cfg.life_layer else [("記憶（社會與個人混在一起）", block.user)]
        else:
            user.append((label, block.user))
    user.append(("結尾指示", last))
    assert join_blocks(user) == real_user, "後半段（user）重組後和 build_items 不同"
    return {"system": system, "user": user}


def _sections(text: str) -> dict[str, int]:
    """挑選受訪者用：user prompt 裡各段的條列數（只用在挑人，不用在區塊切分）。"""
    heads = [("生活事實", "這個人自己生活中確定的狀況"), *((name, head) for head, name in MEMORY_HEADS)]
    found = sorted((text.index(head), name) for name, head in heads if head in text)
    end_all = text.rfind(SEP)  # 最後一段是結尾指示
    return {name: sum(1 for line in text[start:(found[i + 1][0] if i + 1 < len(found) else end_all)].splitlines() if line.startswith("- "))
            for i, (start, name) in enumerate(found)}


def pick_sample_persona(personas: list[dict[str, Any]], base: RunConfig) -> dict[str, Any]:
    """挑示範用的受訪者（前 300 位、在 CCI 母體內）。

    條件：生活事實 ≥ 8 條；個人記憶 ≥ 2 則；開「原始新聞」與「口語版」時，社會上的事各 ≥ 3 則
    （這樣切換新聞時，畫面上看得出差別）。符合的人很多時，取 prompt 總長最接近中位數的那位，
    避免示範的 prompt 特別長或特別短；長度相同時取排序在前的。
    """
    stats: dict[str, dict[str, dict[str, int]]] = {}
    for key, news in (("raw", 1), ("lay", 2)):
        items, _ = build_items(personas, toggle_config(base, 1, 1, 1, news, 0, 0))
        stats[key] = {pid: {**_sections(user), "len": len(user)} for pid, (_, user) in items.items()}
    ok = [pid for pid in stats["raw"]
          if stats["raw"][pid].get("生活事實", 0) >= 8 and stats["raw"][pid].get("自己最近的事", 0) >= 2
          and stats["raw"][pid].get("社會上的事", 0) >= 3 and stats["lay"][pid].get("社會上的事", 0) >= 3]
    if not ok:
        raise RuntimeError("找不到符合條件的示範受訪者")
    mid = statistics.median(stats["raw"][pid]["len"] for pid in ok)
    best = min(ok, key=lambda pid: (abs(stats["raw"][pid]["len"] - mid), pid))
    return next(p for p in personas if p["persona_id"] == best)


def prompt_widget_data(personas: list[dict[str, Any]], set_id: str, n: int = 300) -> dict[str, Any]:
    """prompt 組裝器要內嵌的資料：區塊表（去重）＋每個開關組合用到的區塊代號。

    開關順序（鍵的每一位）：生活描述、生活事實、記憶（0/1）、新聞（0 不放/1 原始/2 口語版）、狀態（0/1 喝醉/2 疲勞）、提醒（0/1）。
    """
    ind = load_indicator(INDICATOR)
    base = config_for(ind, set_id, n)
    assert base.frame in FRAMES and base.life_layer and base.memory_layer.startswith("bank-"), f"路由設定和預期不同：{base}"
    pool = respondents(personas[:n], ind, n)
    persona = pick_sample_persona(pool, base)
    states = yaml.safe_load(STATES.read_text(encoding="utf-8"))
    table: dict[tuple[str, str], str] = {}
    combos: dict[str, dict[str, list[str]]] = {}
    for desc, life, mem, news, state, hint in product((1, 0), (1, 0), (1, 0), (0, 1, 2), (0, 1, 2), (0, 1)):
        blocks = build_blocks(persona, toggle_config(base, desc, life, mem, news, state, hint))
        ids = {}
        for half, rows in blocks.items():
            ids[half] = [table.setdefault((label, text), f"b{len(table)}") for label, text in rows]
        combos[f"{desc}{life}{mem}{news}{state}{hint}"] = ids
    p = display_fields(persona)
    return {
        "persona": {"id": persona["persona_id"], "sex": p["sex"], "age": p["age"], "county": p["county"],
                    "education": p["education"], "labor": p["labor_status"]},
        "indicator": {"id": ind.id, "title": ind.title},
        "route": {"effort": base.effort, "life_layer": base.life_layer, "memory_layer": base.memory_layer, "frame": base.frame},
        "state_text": {name: states[name] for name in STATE_NAMES},
        "classes": LABEL_CLASS,
        "blocks": {bid: [label, text] for (label, text), bid in table.items()},
        "combos": combos,
    }

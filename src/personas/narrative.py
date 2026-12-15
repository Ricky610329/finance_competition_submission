"""用 LLM 把結構化人格寫成繁中敘事，並檢查與勞動狀態的一致性、整體多樣性。"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from llm import PartialFailure, complete_many, load_prompt
from llm.client import LLMResult

PROMPT_ID = "persona/narrative"
FIELDS = (
    "occupation", "household", "daily_life", "information_sources", "health", "values_social",
    "savings_spending", "insurance", "debt", "investing", "narrative",
)
# 給問卷用的人格卡欄位（依序呈現；narrative 另外整段呈現）
CARD_FIELDS = {
    "occupation": "職業或身分", "household": "家庭", "daily_life": "日常生活", "information_sources": "資訊來源",
    "health": "健康", "values_social": "價值觀與社會參與", "savings_spending": "收入、儲蓄與消費",
    "insurance": "保險", "debt": "負債", "investing": "投資理財",
}
SCHEMA = {
    "type": "object",
    "properties": {field: {"type": "string"} for field in FIELDS},
    "required": list(FIELDS),
    "additionalProperties": False,
}

EDUCATION_LABEL = {
    "國小畢以下": "國小畢業或以下",
    "國中畢": "國中畢業",
    "高中畢": "高中（職）畢業",
    "專畢": "專科畢業",
    "大畢": "大學畢業",
    "碩畢": "碩士畢業",
    "博畢": "博士畢業",
}

MARITAL_LABEL = {
    "未婚": "未婚",
    "有偶_不同性別": "已婚（有配偶）",
    "有偶_相同性別": "已婚（同性配偶）",
    "離婚_不同性別": "離婚",
    "離婚_相同性別": "離婚（曾有同性配偶）",
    "喪偶_不同性別": "喪偶",
    "喪偶_相同性別": "喪偶（曾有同性配偶）",
}

# 各生活面向在完整敘事中被提到的比例，用來檢查是否偏重某一面（例如只談投資）
TOPIC_KEYWORDS = {
    "保險": ("保險", "保單", "壽險", "醫療險", "意外險", "癌症險"),
    "儲蓄": ("存錢", "存款", "儲蓄", "預備金", "存下"),
    "負債": ("房貸", "車貸", "信貸", "學貸", "卡債", "貸款", "負債", "分期"),
    "投資": ("股票", "ETF", "基金", "投資"),
    "股票": ("股票",),
    "健康": ("健康", "慢性", "睡眠", "運動", "看醫生", "血壓"),
    "資訊": ("新聞", "LINE", "YouTube", "Facebook", "電視"),
}
# 財務欄位中寫「沒有」的比例：真實社會中很多人沒有商業保險、負債或投資
NONE_FIELDS = ("insurance", "debt", "investing")

# 主計總處的非勞動力包含求學、準備升學或考試、料理家務、高齡、身心因素等
_NOT_WORKING = re.compile(
    r"學生|在學|研究生|進修|準備|考試|待考|重考|家管|主婦|主夫|退休|照顧|休養|養病|待業|無業|失業|求職|找工作|志工|服兵役|待役"
)
_PAID_WORK = re.compile(r"兼職|打工|兼差|兼課|代課|回任|顧問|顧店|經營|務農")
_JOB_SEEKING = re.compile(r"待業|失業|求職|找工作|無業")


def display_fields(persona: Mapping[str, Any]) -> dict[str, Any]:
    """給 prompt 用的人格欄位（教育程度、婚姻狀況換成自然說法；原始欄位不變）。"""
    return {
        **persona,
        "education": EDUCATION_LABEL.get(persona["education"], persona["education"]),
        "marital": MARITAL_LABEL.get(persona["marital"], persona["marital"]),
    }


def consistency_problems(persona: Mapping[str, Any], narrative: Mapping[str, str]) -> list[str]:
    """以職業欄位檢查與勞動狀態是否矛盾（規則式，寧可多報）。"""
    occupation = narrative["occupation"]
    status = persona["labor_status"]
    if status == "就業" and _NOT_WORKING.search(occupation) and not _PAID_WORK.search(occupation):
        return [f"就業卻寫成「{occupation}」"]
    if status == "失業" and not _JOB_SEEKING.search(occupation + narrative["narrative"][:60]):
        return [f"失業但職業寫成「{occupation}」且未提到求職"]
    if status == "非勞動力" and not _NOT_WORKING.search(occupation):
        return [f"非勞動力卻寫成「{occupation}」"]
    return []


def attribute_lines(attributes: Mapping[str, str] | None) -> list[tuple[str, str]]:
    """把生活屬性轉成（題目, 選項）給 prompt；沒有屬性時回傳空清單。"""
    from .attributes import ATTRIBUTES

    return [(ATTRIBUTES[k]["question"], v) for k, v in (attributes or {}).items()]


def generate(personas: Sequence[Mapping[str, Any]], *, max_tokens: int = 4000) -> tuple[dict[str, dict], dict[str, LLMResult], dict[str, str]]:
    """回傳 (persona_id → 敘事欄位, persona_id → LLMResult, persona_id → 失敗原因)。

    人格帶有 attributes（依條件分布抽樣的生活屬性）時，敘事必須符合這些屬性。
    """
    prompt = load_prompt(PROMPT_ID)
    items = {}
    for persona in personas:
        rp = prompt.render(persona=display_fields(persona), attributes=attribute_lines(persona.get("attributes")))
        items[persona["persona_id"]] = (rp.system, rp.user)
    try:
        results = complete_many(items, output_schema=SCHEMA, max_tokens=max_tokens)
        failures: dict[str, str] = {}
    except PartialFailure as exc:
        results, failures = exc.results, dict(exc.failures)
    narratives = {}
    for pid, result in results.items():
        try:
            narratives[pid] = json.loads(result.text)
        except json.JSONDecodeError as exc:
            failures[pid] = f"JSON 解析失敗：{exc}"
    return narratives, results, failures


def prompt_hash(persona: Mapping[str, Any]) -> str:
    return load_prompt(PROMPT_ID).render(persona=display_fields(persona), attributes=attribute_lines(persona.get("attributes"))).prompt_hash


def generate_all(personas: Sequence[Mapping[str, Any]], cache_path: Path, max_retries: int = 2) -> tuple[dict[str, dict], dict]:
    """生成敘事；失敗或和勞動狀態矛盾的重跑，最多 max_retries 次。

    結果以 (persona_id, prompt_hash) 快取在 cache_path，重跑只補缺的，不重複花錢。
    """
    by_id = {p["persona_id"]: p for p in personas}
    hashes = {pid: prompt_hash(p) for pid, p in by_id.items()}
    done: dict[str, dict] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            pid = row["persona_id"]
            if pid in by_id and row["prompt_hash"] == hashes[pid] and not consistency_problems(by_id[pid], row["narrative"]):
                done[pid] = row["narrative"]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    usage = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0, "calls": 0}
    pending = [pid for pid in by_id if pid not in done]
    print(f"快取命中 {len(done)}，需生成 {len(pending)}")
    narratives: dict[str, dict] = {}
    for attempt in range(max_retries + 1):
        if not pending:
            break
        narratives, results, failures = generate([by_id[pid] for pid in pending])
        with cache_path.open("a", encoding="utf-8", newline="\n") as f:
            for pid, n in narratives.items():
                f.write(json.dumps({"persona_id": pid, "prompt_hash": hashes[pid], "narrative": n}, ensure_ascii=False) + "\n")
        for r in results.values():
            usage["input"] += r.input_tokens
            usage["output"] += r.output_tokens
            usage["cache_read"] += r.cache_read_tokens
            usage["cache_write"] += r.cache_write_tokens
            usage["calls"] += 1
        retry = list(failures)
        for pid, n in narratives.items():
            if consistency_problems(by_id[pid], n):
                retry.append(pid)
            else:
                done[pid] = n
        print(f"第 {attempt + 1} 輪：完成 {len(done)}，需重跑 {len(retry)}")
        if not retry:
            break
        pending = retry
    for pid in pending:
        if pid not in done and pid in narratives:
            print(f"  仍矛盾：{pid} {consistency_problems(by_id[pid], narratives[pid])}")
    return done, usage


def diversity(narratives: Mapping[str, Mapping[str, str]]) -> dict[str, float]:
    """多樣性：職業種類數、最常見職業占比、敘事的字元 bigram 不重複比例（distinct-2）。"""
    occupations = Counter(n["occupation"] for n in narratives.values())
    bigrams = Counter()
    for n in narratives.values():
        text = re.sub(r"\s", "", n["narrative"])
        bigrams.update(text[i : i + 2] for i in range(len(text) - 1))
    total = sum(bigrams.values())
    top, top_count = occupations.most_common(1)[0]
    texts = [n["narrative"] for n in narratives.values()]
    return {
        "n": len(narratives),
        "distinct_occupations": len(occupations),
        "top_occupation": top,
        "top_occupation_share": round(top_count / len(narratives), 4),
        "distinct_2": round(len(bigrams) / total, 4) if total else 0.0,
        "topic_share": {
            topic: round(sum(any(k in t for k in keys) for t in texts) / len(texts), 3)
            for topic, keys in TOPIC_KEYWORDS.items()
        },
        "none_share": {
            field: round(sum("沒有" in n.get(field, "") for n in narratives.values()) / len(narratives), 3)
            for field in NONE_FIELDS
        },
    }

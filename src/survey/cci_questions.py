"""中央大學台灣經濟發展研究中心 CCI 調查的題目、選項、計分權重與分組定義。

題目順序即報告中的問卷順序。權重取自報告「台灣消費者信心指數計算方法說明」與
「台灣民眾健康自評指數計算方法說明」：
    index = 100 + sum(weight_i * pct_i) / 100   （pct 為百分比，不知道的權重為 0）
總得點數 = 六項核心子指標（in_cci=True）之平均。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class Question:
    key: str
    text: str  # 報告中的題目原文
    options: tuple[str, ...]  # 依報告欄位順序
    weights: tuple[float, ...]  # 與 options 對齊；不知道為 0
    title: str  # 報告各題標題（敘述頁「」內的指標名稱）
    table_keyword: str  # 交叉表頁標題中的關鍵字，用來定位頁面
    in_cci: bool = True  # 是否納入總得點數（六項核心子指標）


_FIVE = (100.0, 50.0, 0.0, -50.0, -100.0)

QUESTIONS: tuple[Question, ...] = (
    Question(
        key="price",
        text="請問您認為未來半年國內的「物價水準」是會下跌、維持穩定或是上漲？",
        options=("下跌", "維持穩定", "小幅上漲", "大幅上漲", "不知道"),
        weights=(100.0, 50.0, -50.0, -100.0, 0.0),
        title="未來半年國內物價水準",
        table_keyword="物價水準",
    ),
    Question(
        key="family",
        text="請問您認為未來半年您的家庭經濟狀況與目前比較是較好、維持不變、或是較壞？",
        options=("好很多", "稍好", "不變", "稍壞", "壞很多", "不知道"),
        weights=_FIVE + (0.0,),
        title="未來半年家庭經濟狀況",
        table_keyword="家庭經濟狀況",
    ),
    Question(
        key="economy",
        text="請問您認為未來半年國內的「經濟景氣」與目前比較，是會較好、維持不變、或是較壞？",
        options=("好很多", "稍好", "不變", "稍壞", "壞很多", "不知道"),
        weights=_FIVE + (0.0,),
        title="未來半年國內經濟景氣",
        table_keyword="經濟景氣",
    ),
    Question(
        key="employment",
        text="請問您認為未來半年國內的「就業機會」與目前比較是較好、維持不變、或是較壞？",
        options=("好很多", "稍好", "不變", "稍壞", "壞很多", "不知道"),
        weights=_FIVE + (0.0,),
        title="未來半年國內就業機會",
        table_keyword="就業機會",
    ),
    Question(
        key="stock",
        text="請問您認為未來半年是不是「投資股票」的好時機？",
        options=("是", "不是", "不知道"),
        weights=(100.0, -100.0, 0.0),
        title="未來半年投資股票時機",
        table_keyword="投資股票時機",
    ),
    Question(
        key="durable",
        text="請問您認為未來半年是不是購買「耐久性財貨」的好時機？",
        options=("很好", "稍好", "不變", "稍壞", "很壞", "不知道"),
        weights=_FIVE + (0.0,),
        title="未來半年購買耐久性財貨時機",
        table_keyword="耐久性財貨",
    ),
    # 房地產與健康不納入總得點數；房地產沿用耐久性財貨的公式（驗算與報告值相符）
    Question(
        key="housing",
        text="請問您認為未來半年是不是購買「房地產」的好時機？",
        options=("很好", "稍好", "不變", "稍壞", "很壞", "不知道"),
        weights=_FIVE + (0.0,),
        title="購買房地產時機",
        table_keyword="購買房地產時機",
        in_cci=False,
    ),
    Question(
        key="health",
        text="一般來說，您認為您目前的健康狀況是？",
        options=("很好", "好", "普通", "不好", "很不好"),
        weights=_FIVE,
        title="目前健康狀況",
        table_keyword="目前健康狀況評估",
        in_cci=False,
    ),
    Question(
        key="health_change",
        text="和一個月前比較，您看您目前的健康狀況是？",
        options=("好很多", "好一些", "差不多", "差一些", "差很多"),
        weights=_FIVE,
        title="預期健康狀況",
        table_keyword="健康改善狀況",
        in_cci=False,
    ),
)

QUESTION_BY_KEY: dict[str, Question] = {q.key: q for q in QUESTIONS}
CORE_KEYS: tuple[str, ...] = tuple(q.key for q in QUESTIONS if q.in_cci)

# 分組定義：group_type -> 依報告順序的組別；PDF 標籤（去空白後）對應到標準組名
GROUP_LABELS: dict[str, dict[str, str]] = {
    "total": {"總計": "總計"},
    "sex": {"男性": "男", "女性": "女"},
    "age": {
        "20-29歲": "20-29",
        "30-39歲": "30-39",
        "40-49歲": "40-49",
        "50-59歲": "50-59",
        "60歲以上": "60+",
    },
    "education": {
        "國小及以下": "國小及以下",
        "國初中": "國初中",
        "高中高職": "高中高職",
        "專科": "專科",
        "大專及以上": "大專及以上",
    },
}
GROUPS: dict[str, tuple[str, ...]] = {gt: tuple(m.values()) for gt, m in GROUP_LABELS.items()}
AGE_GROUPS = GROUPS["age"]
EDUCATION_GROUPS = GROUPS["education"]
SEX_GROUPS = GROUPS["sex"]


def compute_index(question: Question, pcts: Mapping[str, float]) -> float:
    """依官方公式由各選項百分比（0-100）計算指數；缺少的選項視為 0。"""
    return 100.0 + sum(w * pcts.get(o, 0.0) for o, w in zip(question.options, question.weights)) / 100.0

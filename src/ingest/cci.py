"""解析中央大學台灣經濟發展研究中心的消費者信心指數（CCI）月報 PDF。

做法：用 pdfplumber 取每頁文字，依頁面標題關鍵字定位各題的「與基本資料交叉表」
（不寫死頁碼），逐列依位置對應選項。已公布的指數取自「分項指標之比較表」與各題敘述頁。
本月報全部為可擷取文字，沒有需要手抄的表。
"""

from __future__ import annotations

import math
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import pandas as pd
import pdfplumber

from survey.cci_questions import (
    CORE_KEYS,
    GROUP_LABELS,
    GROUPS,
    QUESTION_BY_KEY,
    QUESTIONS,
    Question,
    compute_index,
)

COLUMNS = ["period", "question", "group_type", "group", "option", "pct"]
SUM_TOL = 0.3  # 各選項四捨五入到小數一位，加總容許誤差
INDEX_TOL = 0.15  # 由百分比重算的指數與報告公布值的容許差

# 「分項指標之比較表」第一列數字的欄位順序
_TABLE_KEYS = ("cci", "price", "family", "economy", "employment", "stock", "durable", "housing", "health", "health_change")

# 舊版報告（2020 年 4 月以前）沒有房地產題；其餘題目各月都有。核心六題缺任何一題仍視為錯誤。
_OPTIONAL_KEYS = ("housing",)

# 舊版報告把最高學歷一組寫成「大學及以上」，內容與現行的「大專及以上」相同（專科另列一組）
_LABEL_ALIASES = {"大學及以上": "大專及以上"}

_ROW = re.compile(r"^(\S+)\s+((?:-?\d+(?:\.\d+)?\s*)+)$")
_NUM = r"(-?\d+(?:\.\d+)?)"


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", text)


_COMPAT_IDEOGRAPHS = re.compile(r"[\uf900-\ufaff]")


def _fold_compat(text: str) -> str:
    """舊版報告（2022/2 以前）的字型會輸出 CJK 相容字（如 U+F98E 年），折回一般字才比對得到。
    只處理相容表意文字區；全形標點等維持原樣，不影響既有月份的比對。"""
    return _COMPAT_IDEOGRAPHS.sub(lambda m: unicodedata.normalize("NFKC", m.group()), text)


@lru_cache(maxsize=8)
def _pages(pdf_path: str) -> tuple[str, ...]:
    with pdfplumber.open(pdf_path) as pdf:
        return tuple(_fold_compat(page.extract_text() or "") for page in pdf.pages)


def report_period(pdf_path: str | Path) -> str:
    """由封面「中華民國115年10月」取得調查月份，回傳 YYYY-MM。"""
    m = re.search(r"中華民國(\d+)年(\d+)月", _compact(_pages(str(pdf_path))[0]))
    if not m:
        raise ValueError(f"找不到封面的調查月份: {pdf_path}")
    return f"{int(m.group(1)) + 1911}-{int(m.group(2)):02d}"


def _table_page(pages: tuple[str, ...], q: Question) -> str | None:
    hits = []
    for text in pages:
        head = text.split("合計")[0]
        if "交叉表" in _compact(head) and q.table_keyword in _compact(head):
            hits.append(text)
    if not hits and q.key in _OPTIONAL_KEYS:
        return None
    if len(hits) != 1:
        raise ValueError(f"題目 {q.key} 的交叉表應恰好 1 頁，實際 {len(hits)} 頁")
    return hits[0]


def _parse_table(text: str, q: Question, period: str) -> list[dict]:
    lines = text.split("\n")
    header = next((i for i, ln in enumerate(lines) if ln.rstrip().endswith("合計")), None)
    has_total = header is not None
    if header is None:  # 少數舊版頁面沒有「合計」欄，表頭只列選項
        header = next((i for i, ln in enumerate(lines) if ln.split() == list(q.options)), None)
    if header is None:
        raise ValueError(f"題目 {q.key}: 找不到表頭")
    n_cols = len(lines[header].split()) - (1 if has_total else 0)  # 扣掉「合計」
    if n_cols != len(q.options):
        raise ValueError(f"題目 {q.key}: 表頭有 {n_cols} 欄，預期 {len(q.options)} 欄")

    rows: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for ln in lines[header + 1 :]:
        m = _ROW.match(re.sub(r"(\d) (歲)", r"\1\2", ln.strip()))  # 舊版有「20-29 歲」這種多一個空白的寫法
        if not m:
            continue
        label = _LABEL_ALIASES.get(_compact(m.group(1)), _compact(m.group(1)))
        nums = [float(x) for x in m.group(2).split()]
        found = [(gt, labels[label]) for gt, labels in GROUP_LABELS.items() if label in labels]
        if not found:
            continue
        group_type, group = found[0]
        expected = n_cols + (1 if has_total else 0)
        if len(nums) != expected:
            raise ValueError(f"題目 {q.key} 列 {label}: 有 {len(nums)} 個數字，預期 {expected}")
        if (group_type, group) in seen:
            raise ValueError(f"題目 {q.key}: 組別 {group_type}/{group} 重複")
        seen.add((group_type, group))
        for option, pct in zip(q.options, nums[:n_cols]):
            rows.append(
                {"period": period, "question": q.key, "group_type": group_type, "group": group, "option": option, "pct": pct}
            )
    return rows


def parse_report(pdf_path: str | Path) -> pd.DataFrame:
    """回傳長表，欄位 period/question/group_type/group/option/pct。"""
    pages = _pages(str(pdf_path))
    period = report_period(pdf_path)
    rows: list[dict] = []
    for q in QUESTIONS:
        page = _table_page(pages, q)
        if page is not None:
            rows.extend(_parse_table(page, q, period))
    return pd.DataFrame(rows, columns=COLUMNS)


def published_indices(pdf_path: str | Path) -> dict[tuple[str, str, str], float]:
    """報告公布的指數，key 為 (question|"cci", group_type, group)。

    總計：「分項指標之比較表」當月列（含總得點數 cci 與 10 項子指標）。
    性別：封面後第 2 頁的總得點數敘述，以及各題敘述頁的「男性…為 X 點，而女性為 Y 點」（健康題沒有）。
    """
    pages = _pages(str(pdf_path))
    out: dict[tuple[str, str, str], float] = {}

    table = next((t for t in pages if re.search(r"(分項|六項子)指標之比較表", _compact(t))), None)
    if table is None:
        raise ValueError("找不到「分項指標之比較表」")
    lines = table.split("\n")
    first = next((ln for ln in lines if re.match(r"^\d+/\d+\s", ln)), None)
    if first is not None:
        nums = [float(x) for x in first.split()[1:]]  # 新版：月份在列首
    else:  # 舊版：數字列在前，月份（例如 111/3）單獨一列在後
        i = next((i for i, ln in enumerate(lines) if re.match(r"^\d+/\d+$", ln.strip())), 0)
        nums = [float(x) for x in lines[i - 1].split()] if i else []
    # 舊版比較表只有總得點數與六項核心指標（7 個數字）；房地產與健康總計改由敘述頁補
    if len(nums) not in (len(_TABLE_KEYS), 7):
        raise ValueError(f"比較表當月列應有 {len(_TABLE_KEYS)} 或 7 個數字，實際 {len(nums)}")
    for key, val in zip(_TABLE_KEYS, nums):
        out[(key, "total", "總計")] = val
    for q in QUESTIONS:
        if (q.key, "total", "總計") in out:
            continue
        pat = re.compile(rf"「{q.title}」指標部分，本月調查結果為{_NUM}點")
        for text in pages:
            m = pat.search(_compact(text))
            if m:
                out[(q.key, "total", "總計")] = float(m.group(1))
                break

    for text in pages[:3]:
        m = re.search(rf"男性消費者指數為{_NUM}點，女性為{_NUM}點", _compact(text))
        if m:
            out[("cci", "sex", "男")], out[("cci", "sex", "女")] = float(m.group(1)), float(m.group(2))
            break

    for q in QUESTIONS:
        pat = re.compile(
            rf"「{q.title}」指標.{{0,6}}?調查結果為{_NUM}點.*?男性在此項指標為{_NUM}點，而女性為{_NUM}點"
        )
        for text in pages:
            m = pat.search(_compact(text))
            if m:
                out[(q.key, "sex", "男")], out[(q.key, "sex", "女")] = float(m.group(2)), float(m.group(3))
                break
    return out


def compute_indices(df: pd.DataFrame) -> dict[tuple[str, str, str], float]:
    """由長表重算各 (題目, 組別) 的指數，以及六項核心指標平均的總得點數（key 為 "cci"）。"""
    out: dict[tuple[str, str, str], float] = {}
    for (question, gt, group), sub in df.groupby(["question", "group_type", "group"], sort=False):
        out[(question, gt, group)] = compute_index(QUESTION_BY_KEY[question], dict(zip(sub["option"], sub["pct"])))
    for gt, group in {(k[1], k[2]) for k in out}:
        if all((k, gt, group) in out for k in CORE_KEYS):
            out[("cci", gt, group)] = sum(out[(k, gt, group)] for k in CORE_KEYS) / len(CORE_KEYS)
    return out


def validate(df: pd.DataFrame, indices: dict[tuple[str, str, str], float]) -> list[str]:
    """回傳問題清單（空清單代表通過）。

    檢查：欄位與空值、題目/組別/選項齊全、每列加總 100 ± 0.3、
    有公布的指數（總計與性別）與重算值差距 ≤ 0.15。
    """
    problems: list[str] = []
    missing_cols = [c for c in COLUMNS if c not in df.columns]
    if missing_cols:
        return [f"缺少欄位: {missing_cols}"]
    if df.empty:
        return ["資料為空"]
    if df["pct"].isna().any() or not all(math.isfinite(x) for x in df["pct"]):
        problems.append("pct 含空值或非有限數")
    if df["period"].nunique() != 1:
        problems.append(f"period 不唯一: {sorted(df['period'].unique())}")
    if df.duplicated(["question", "group_type", "group", "option"]).any():
        problems.append("有重複的 (question, group_type, group, option)")

    expected_groups = [(gt, g) for gt, gs in GROUPS.items() for g in gs]
    for q in QUESTIONS:
        sub = df[df["question"] == q.key]
        if sub.empty:
            if q.key not in _OPTIONAL_KEYS:
                problems.append(f"{q.key}: 缺少題目")
            continue
        have = {(gt, g) for gt, g in zip(sub["group_type"], sub["group"])}
        for gt, g in expected_groups:
            if (gt, g) not in have:
                problems.append(f"{q.key}: 缺少組別 {gt}/{g}")
        for extra in sorted(have - set(expected_groups)):
            problems.append(f"{q.key}: 多出組別 {extra[0]}/{extra[1]}")
        for (gt, g), rows in sub.groupby(["group_type", "group"], sort=False):
            if list(rows["option"]) != list(q.options):
                problems.append(f"{q.key} {gt}/{g}: 選項 {list(rows['option'])} 與預期 {list(q.options)} 不符")
                continue
            total = rows["pct"].sum()
            if abs(total - 100.0) > SUM_TOL:
                problems.append(f"{q.key} {gt}/{g}: 加總 {total:.1f} 不是 100")

    if not problems:
        computed = compute_indices(df)
        for key, published in sorted(indices.items()):
            if key not in computed:
                continue
            diff = computed[key] - published
            if abs(diff) > INDEX_TOL:
                problems.append(
                    f"{key[0]} {key[1]}/{key[2]}: 重算指數 {computed[key]:.2f} 與公布值 {published:.2f} 差 {diff:+.2f}"
                )
        asked = set(df["question"])
        for key in ("cci", *(q.key for q in QUESTIONS if q.key in asked)):
            if (key, "total", "總計") not in indices:
                problems.append(f"{key}: 報告未公布總計指數，無法驗證")
    return problems


def write_curated(df: pd.DataFrame, out_dir: str | Path) -> Path:
    """寫出 <out_dir>/cci_<YYYYMM>.csv（UTF-8、LF）。"""
    period = df["period"].iloc[0]
    out = Path(out_dir) / f"cci_{period.replace('-', '')}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8", lineterminator="\n")
    return out

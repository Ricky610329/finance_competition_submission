"""下載 CCI 月報 PDF、解析、驗證，輸出 data/curated/cci_<YYYYMM>.csv 與
data/indicators/cci_<YYYY>_<MM>/（通用指標格式），並印出各題總計分布與指數。

用法：uv run python scripts/build_cci_targets.py
任何一個月驗證有問題就以非零狀態結束。
"""

import re
import sys
from pathlib import Path

import pdfplumber
import requests
import yaml

from ingest.cci import compute_indices, parse_report, published_indices, validate, write_curated
from survey.cci_questions import GROUP_LABELS, QUESTIONS

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "cci"
CURATED_DIR = ROOT / "data" / "curated"
INDICATORS_DIR = ROOT / "data" / "indicators"
# CCI 只有物價與股票題的「不知道」比例不是 0，其他題施測時不提供這個選項
KEEP_DONT_KNOW = ("price", "stock")
# 股票時機與情緒、長期記憶較相關，不納入一般指標主分數
NON_PRIMARY = ("stock",)
EDUCATION_MAP = {
    "國小及以下": ["國小畢以下"],
    "國初中": ["國中畢"],
    "高中高職": ["高中畢"],
    "專科": ["專畢"],
    "大專及以上": ["大畢", "碩畢", "博畢"],
}
AGE_BINS = {"20-29": [20, 29], "30-39": [30, 39], "40-49": [40, 49], "50-59": [50, 59], "60+": [60, 200]}
BASE_URL = "https://rcted.ncu.edu.tw/cci/"
# 調查月份 -> 報告檔名（民國年月日為發布日，不一定等於月底）
REPORTS = {
    "2026-10": "cci_1151027.pdf",  # 擬合目標
    "2026-09": "cci_1150929.pdf",  # 留出驗證
    "2026-08": "cci_1150827.pdf",
    # 擴充月份：近期月份與事件窗口
    "2026-07": "cci_1150727.pdf",
    "2026-06": "cci_1150629.pdf",
    "2026-05": "cci_1150527.pdf",
    "2026-04": "cci_1150427.pdf",
    "2025-04": "cci_1140428.pdf",  # 美國對等關稅公布後
    "2025-03": "cci_1140327.pdf",
    "2024-08": "cci_1130827.pdf",  # 8/5 台股崩跌
    "2024-07": "cci_1130729.pdf",
    # 2023 全年：生活經驗層的鎖定測試序列
    # 2023-12 (cci_1121227.pdf) 略過：經濟景氣指數公布 81.33，交叉表算得 81.80（差 0.47，超過容許 0.15）；性別交叉最多差 0.91（cci 女）
    "2023-11": "cci_1121127.pdf",
    "2023-10": "cci_1121027.pdf",
    "2023-09": "cci_1120927.pdf",
    "2023-08": "cci_1120828.pdf",
    "2023-07": "cci_1120727.pdf",
    "2023-06": "cci_1120627.pdf",
    "2023-05": "cci_1120529.pdf",
    "2023-04": "cci_1120427.pdf",
    # 2023-03 (cci_1120327.pdf) 略過：交叉表「男性」列與「國小及以下」列數字完全相同（疑似複製錯誤），男性指數重算與公布值最多差 8.20（price 男）、cci 男差 4.81
    "2023-02": "cci_1120301.pdf",
    "2023-01": "cci_1120130.pdf",
    "2022-03": "cci_1110328.pdf",  # Fed 與央行開始升息
    # 2022-02 (cci_1110301.pdf) 略過：報告敘述頁房地產指數印 115.1，但交叉表算得 122.85（次月報告也寫 122.85），為原報告筆誤
    "2021-06": "cci_1100628.pdf",
    "2021-05": "cci_1100527.pdf",  # 本土疫情三級警戒
    # 2021-04 (cci_1100427.pdf) 略過：目前健康狀況公布 88.5，交叉表算得 88.05（差 0.45，超過容許 0.15）
    "2020-03": "cci_1090327.pdf",  # COVID-19
    "2020-02": "cci_1090227.pdf",
}


def download(name: str) -> Path:
    path = RAW_DIR / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        resp = requests.get(BASE_URL + name, timeout=60)
        resp.raise_for_status()
        path.write_bytes(resp.content)
        print(f"下載 {name} ({len(resp.content):,} bytes)")
    return path


def sample_size(pdf: Path) -> int | None:
    """從報告的調查說明頁抽出訪問人數，例如「共訪問3162位台灣地區20歲以上的民眾」。"""
    with pdfplumber.open(pdf) as doc:
        for page in doc.pages:
            match = re.search(r"共訪問\s*([\d,]+)\s*位", page.extract_text() or "")
            if match:
                return int(match.group(1).replace(",", ""))
    return None


def write_indicator(df, month: str, report: str, n: int | None) -> Path:
    """把解析結果寫成通用指標格式（spec.yaml + targets.csv）。"""
    out = INDICATORS_DIR / f"cci_{month.replace('-', '_')}"
    out.mkdir(parents=True, exist_ok=True)
    questions = []
    for q in QUESTIONS:
        if q.key not in set(df["question"]):  # 舊版報告沒有的題（例如 2020/4 以前的房地產）
            continue
        has_dk = "不知道" in q.options
        questions.append({
            "key": q.key,
            "text": q.text,
            "wording": "verbatim",
            "options": list(q.options),
            "ask_options": list(q.options if q.key in KEEP_DONT_KNOW else [o for o in q.options if o != "不知道"]),
            "dont_know": ["不知道"] if has_dk else [],
            "ordinal": q.key != "stock",
            "weights": list(q.weights),
            "primary": q.key not in NON_PRIMARY,
        })
    spec = {
        "id": out.name,
        "title": f"消費者信心指數調查 {month}",
        "domain": "economy",
        "source": {
            "organization": "國立中央大學台灣經濟發展研究中心",
            "url": "https://rcted.ncu.edu.tw/cci.asp",
            "document": f"https://rcted.ncu.edu.tw/cci/{report}",
            "license": "未載明，引用須註明出處",
        },
        "survey": {
            "mode": "phone",
            "population": "20歲以上臺灣民眾",
            "age_min": 20,
            "period": month,
            "weighted": True,
            **({"n": n} if n else {}),
        },
        "questions": questions,
        "groups": {
            "sex": {"field": "sex", "map": {label: [label] for label in GROUP_LABELS["sex"].values()}},
            "age": {"field": "age", "bins": AGE_BINS},
            "education": {"field": "education", "map": EDUCATION_MAP},
        },
        "notes": "物價、股票以外的題目「不知道」為 0%，施測時不提供；股票時機題不納入一般指標主分數。",
    }
    (out / "spec.yaml").write_text(
        yaml.safe_dump(spec, allow_unicode=True, sort_keys=False, width=200), encoding="utf-8", newline="\n"
    )
    df[["question", "group_type", "group", "option", "pct"]].to_csv(out / "targets.csv", index=False, lineterminator="\n")
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows 管線預設不是 UTF-8
    failed = False
    for month, name in REPORTS.items():
        pdf = download(name)
        try:
            df = parse_report(pdf)
            published = published_indices(pdf)
        except ValueError as e:  # 版面不支援：記錄後繼續下一個月，最後仍以非零狀態結束
            failed = True
            print(f"\n=== {month} ({name}) ===\n解析失敗: {e}")
            continue
        problems = validate(df, published)
        print(f"\n=== {df['period'].iloc[0]} ({name}) ===")
        if df["period"].iloc[0] != month:
            problems.append(f"報告月份 {df['period'].iloc[0]} 與預期 {month} 不符")
        if problems:
            failed = True
            print("驗證失敗:")
            for p in problems:
                print("  -", p)
            continue
        out = write_curated(df, CURATED_DIR)
        indicator = write_indicator(df, month, name, sample_size(pdf))
        print(f"驗證通過，寫入 {out} 與 {indicator}")

        computed = compute_indices(df)
        total = df[df["group_type"] == "total"]
        for q in QUESTIONS:
            sub = total[total["question"] == q.key]
            if sub.empty:  # 舊版報告沒有這題
                continue
            dist = " / ".join(f"{o} {p:.1f}" for o, p in zip(sub["option"], sub["pct"]))
            key = (q.key, "total", "總計")
            print(f"{q.key:<14}{dist}  | 指數 重算 {computed[key]:.2f} 公布 {published[key]:.2f}")
        key = ("cci", "total", "總計")
        print(f"{'cci':<14}重算 {computed[key]:.2f} 公布 {published[key]:.2f}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

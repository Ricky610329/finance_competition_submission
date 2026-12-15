"""步驟 2：FAR-Trans（希臘國家銀行的真實零售客戶）。流程與步驟 0、1 相同，資料與欄位不同。

設計與事先寫定的規則：docs/behavior-profile.md 第 14 節。用 `behavior_profile.py --step 2 ...` 執行（本檔提供資料、遮蔽、欄位與離線分析）。

- 欄位：data/reference/mifid_profile.yaml（銀行 MiFID 問卷 25 題、5 個區段 + 3 個 KYC 直接欄位），由 questionnaires.csv 解析。
- 切分：每位客戶的觀察期（第一筆交易日到資料集最後一天）的日曆中點；前半段 = 切分日以前的交易。
- 離線分析（--offline，不需要 API）：全部合格客戶，銀行的 KYC 能不能預測後半段的交易行為。
"""

from __future__ import annotations

import hashlib
import math
import re
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import behavior_profile as bp  # noqa: E402

lp = bp.lp
ROOT = bp.ROOT
RAW_DIR = ROOT / "data" / "raw" / "glasgow_far_trans" / "x" / "FAR-Trans"
QUESTIONNAIRE = "questionnaires.csv"
MIFID_PATH = ROOT / "data" / "reference" / "mifid_profile.yaml"

STATS2 = ("trade_days", "buys", "sells", "stock_buy_share", "size_band", "gain_share")
FEATURES2 = (*STATS2, "front_weeks", "back_weeks")
SIZE_EDGES = (250.0, 1000.0, 5000.0, 25000.0)  # size_band 0 到 4
MAX_ORDERS = 20000.0  # buys、sells 的截尾上限
MAX_FRONT_ORDERS = 150  # 前半段紀錄最多逐筆列出幾筆（更早的以摘要代替）
MIN_TX, MIN_DATES, MIN_FRONT_DATES = 20, 10, 3
SAMPLE_SIZE = 500
SAMPLE_SEED = 0
TIE_TOL = 1e-6
UNIT_EPS = 1e-9
DEFAULT_CONDITIONS2 = "N,Q,I,H,I-demographics,I-knowledge,I-finance,I-risk,I-objectives"
# 步驟 0 試跑（80 次呼叫，Haiku high）的實測用量，估計花費用
PILOT = {"calls": 80, "input": 226_396, "output": 74_555, "cache_read": 139_812, "cache_write": 0}
SCALE_FLOOR = {"stock_buy_share": 0.1, "gain_share": 0.1, "size_band": 0.4}  # 尺度的下限 = 自然範圍的 10%（stock_buy_share 幾乎都是 1，P90 − P10 只有約 0.01）
OUT_TOKENS2 = {"low": 600, "mid": round(PILOT["output"] / PILOT["calls"]), "high": 2000}
FORBIDDEN_IN_INFER2 = ("disposition", "bias", "predict", "forecast", "hypothes", "second part")  # 問卷題目本身有 future、later 這類字，不列入

CHANNEL = {"Internet Banking": "internet", "Phone Banking": "phone", "Branch": "branch"}
CAPACITY_ID = {"CAP_LT30K": "lt_30k", "CAP_LT_30K": "lt_30k", "CAP_30K_80K": "30k_80k", "CAP_80K_300K": "80k_300k", "CAP_GT300K": "gt_300k"}
RISK_ID = {"Conservative": "conservative", "Income": "income", "Balanced": "balanced", "Aggressive": "aggressive"}
TYPE_ID = {"Mass": "mass", "Premium": "premium"}
CATEGORY_WORD = {"Stock": "stock", "Bond": "bond", "MTF": "fund"}
CATEGORY_LABEL = {"Stock": "Stocks", "Bond": "Bonds", "MTF": "Funds"}
CATEGORY_LETTER = {"Stock": "S", "Bond": "B", "MTF": "F"}


# ----------------------------------------------------------------------------------------------
# MiFID 問卷 → YAML
# ----------------------------------------------------------------------------------------------

SECTIONS = [
    ("demographics", "Demographics", "人口", range(1, 6)),
    ("knowledge", "Investment Knowledge and Experience", "知識與經驗", range(6, 9)),
    ("finance", "Financial Independence and Liquidity", "財務獨立與流動性", range(9, 16)),
    ("risk", "Risk Tolerance", "風險承受", range(16, 23)),
    ("objectives", "Objectives, Time Horizon & Portfolio Structure", "目標與期間", range(23, 26)),
]
# 序位欄位：選項由低到高單調（只用在 Spearman 與「差一級」；MiFID 25 題沒有真實答案，這裡純粹是標記）
ORDINAL_QUESTIONS = {1, 4, 6, 7, 8, 9, 11, 12, 13, 16, 17, 18, 19, 20, 22, 24, 25}
ZH_QUESTIONS = {
    1: "年齡層", 2: "性別", 3: "婚姻狀況", 4: "教育程度", 5: "目前的職業狀態", 6: "投資知識的程度", 7: "投資經驗", 8: "近三年的平均交易頻率",
    9: "年收入", 10: "固定收入的主要來源", 11: "緊急預備金可以撐多久", 12: "必要支出占月收入的比例", 13: "已投資或可投資的金額",
    14: "是否打算動用大部分資金做大額支出", 15: "是否擁有房產", 16: "風險胃納", 17: "最符合的投資期望", 18: "做財務決策時較在意損失還是獲利",
    19: "投資價值短期跌 20% 時的反應", 20: "股票投資短期漲 20% 且預期續漲時的反應", 21: "一般而言偏好", 22: "穩定低薪與不穩定高薪工作的選擇",
    23: "主要投資目標", 24: "願意投入資金的期間", 25: "目前資金配置最接近的組合",
}
KYC_FIELDS = [
    ("customer_type", "客戶類型（銀行分類）", "Customer type in the bank's own classification", False,
     [("mass", "Mass: less than 60,000 euros invested"), ("premium", "Premium: more than 60,000 euros invested")]),
    ("risk_level", "風險等級（銀行依問卷給的分類）", "Risk profile the bank assigned to the customer from the questionnaire, from lower to higher risk", True,
     [("conservative", "Conservative"), ("income", "Income"), ("balanced", "Balanced"), ("aggressive", "Aggressive")]),
    ("investment_capacity", "投資能力（銀行分類）", "Amount of money the customer might invest, in the bank's own classification", True,
     [("lt_30k", "less than 30,000 euros"), ("30k_80k", "between 30,000 and 80,000 euros"), ("80k_300k", "between 80,000 and 300,000 euros"),
      ("gt_300k", "more than 300,000 euros")]),
]


def parse_questionnaire(text: str) -> list[dict[str, Any]]:
    """questionnaires.csv（不是 CSV，是題目清單）→ [{title, questions: [{no, text, options: [(字母, 文字)]}]}]。

    區段標題用已知的 5 個；題目 `N. 文字`；選項 `a. 文字`；其他非空行是上一行的接續（例如第 20 題的題目折行）。
    """
    titles = {s[1].lower(): s[1] for s in SECTIONS}
    sections: list[dict[str, Any]] = []
    cur_q = None
    for raw in text.replace("﻿", "").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.lower() in titles:
            sections.append({"title": titles[line.lower()], "questions": []})
            cur_q = None
            continue
        if not sections:
            raise ValueError(f"第一個區段標題之前有內容：{line!r}")
        m_q = re.fullmatch(r"(\d+)\.\s+(.*)", line)
        m_o = re.fullmatch(r"([a-z])\.\s+(.*)", line)
        if m_q:
            cur_q = {"no": int(m_q.group(1)), "text": m_q.group(2).strip(), "options": []}
            sections[-1]["questions"].append(cur_q)
        elif m_o and cur_q is not None:
            cur_q["options"].append([m_o.group(1), m_o.group(2).strip()])
        elif cur_q is not None and cur_q["options"]:
            cur_q["options"][-1][1] += " " + line
        elif cur_q is not None:
            cur_q["text"] += " " + line
        else:
            raise ValueError(f"看不懂的行：{line!r}")
    return sections


def build_mifid_yaml(sections: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """解析結果 → 與 collectible_profile.yaml 同結構的 dict（5 個 MiFID 區段 + kyc 組）。"""
    if [s["title"] for s in sections] != [s[1] for s in SECTIONS]:
        raise ValueError("區段標題與預期不符")
    groups = {gid: {"zh": zh, "en": en} for gid, en, zh, _ in SECTIONS}
    groups["kyc"] = {"zh": "銀行分類", "en": "bank classification"}
    fields: list[dict[str, Any]] = []
    for (gid, _, _, numbers), sec in zip(SECTIONS, sections):
        if [q["no"] for q in sec["questions"]] != list(numbers):
            raise ValueError(f"區段 {gid} 的題號不是 {list(numbers)}")
        for q in sec["questions"]:
            if len(q["options"]) < 2 or [o[0] for o in q["options"]] != list("abcde")[:len(q["options"])]:
                raise ValueError(f"第 {q['no']} 題的選項字母不連續")
            fields.append({
                "id": f"q{q['no']:02d}", "group": gid, "type": "single", "ordinal": q["no"] in ORDINAL_QUESTIONS, "zh": f"第 {q['no']} 題：{ZH_QUESTIONS[q['no']]}",
                "en": q["text"], "options": [{"id": k, "zh": v, "en": v} for k, v in q["options"]],  # 選項沒有翻譯：zh 欄放英文原文
            })
    for fid, zh, en, ordinal, opts in KYC_FIELDS:
        fields.append({"id": fid, "group": "kyc", "type": "single", "ordinal": ordinal, "zh": zh, "en": en,
                       "options": [{"id": k, "zh": v, "en": v} for k, v in opts]})
    return {"version": 1, "groups": groups, "confidence_levels": [{"id": "low", "zh": "低", "en": "low"}, {"id": "medium", "zh": "中", "en": "medium"}, {"id": "high", "zh": "高", "en": "high"}],
            "fields": fields}


MIFID_HEADER = """# 銀行 MiFID 風險問卷（FAR-Trans 的 questionnaires.csv）加 3 個 KYC 直接欄位。實驗設計見 docs/behavior-profile.md 第 14 節。
#
# 由 scripts/experiments/behavior_profile_far.py 的 parse_questionnaire / build_mifid_yaml 產生（`--write-schema`），測試會和原始檔比對。
# - q01 到 q25：題目與選項原文（英文）；選項沒有翻譯，zh 欄放英文原文。資料集沒有提供答案。
# - customer_type、risk_level、investment_capacity：銀行自己的分類，有真實答案（來自 customer_information.csv）。
# - 結構與 collectible_profile.yaml 相同（bp.load_schema 可直接讀）。
"""


def write_mifid_yaml(raw_dir: Path = RAW_DIR, path: Path = MIFID_PATH) -> dict[str, Any]:
    data = build_mifid_yaml(parse_questionnaire((raw_dir / QUESTIONNAIRE).read_text(encoding="utf-8-sig")))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(MIFID_HEADER + yaml.safe_dump(data, allow_unicode=True, sort_keys=False, width=200), encoding="utf-8", newline="\n")
    return data


def fields_for_prompt(schema: bp.Schema) -> list[dict[str, Any]]:
    """A 的題目清單，附區段標題（每個區段第一題 section_start = True）。"""
    out, last = [], None
    for f in schema.fields:
        out.append({"id": f.id, "type": f.type, "question": f.en, "options": [{"id": o.id, "en": o.en} for o in f.options],
                    "section": SECTION_EN[f.group], "section_start": f.group != last})
        last = f.group
    return out


SECTION_EN = {gid: en for gid, en, _, _ in SECTIONS} | {"kyc": "How the bank classifies the customer"}


# ----------------------------------------------------------------------------------------------
# 資料：合格客戶、切分、訂單、持倉
# ----------------------------------------------------------------------------------------------


@dataclass
class Assets:
    cat: dict[str, str]  # ISIN → Stock | Bond | MTF
    code: dict[str, str]  # ISIN → S017 這類遮蔽代碼
    desc: dict[str, str]  # ISIN → "stock, Technology"


def build_assets(ai: pd.DataFrame) -> Assets:
    """每個 ISIN 取最新一列；代碼依 ISIN 的 sha256 排序後編號（不洩漏原本的順序），股票 S、債券 B、基金 F。"""
    a = ai.sort_values("timestamp").groupby("ISIN").tail(1)
    cat, code, desc = {}, {}, {}
    for category, letter in CATEGORY_LETTER.items():
        sub = a[a["assetCategory"] == category].copy()
        sub["h"] = sub["ISIN"].map(lambda x: hashlib.sha256(x.encode("utf-8")).hexdigest())
        for rank, row in enumerate(sub.sort_values("h").itertuples(index=False), start=1):
            isin = row.ISIN
            cat[isin], code[isin] = category, f"{letter}{rank:03d}"
            detail = row.sector if category in ("Stock", "Bond") and isinstance(row.sector, str) and row.sector else \
                (row.assetSubCategory if isinstance(row.assetSubCategory, str) and row.assetSubCategory else "other")
            desc[isin] = f"{CATEGORY_WORD[category]}, {detail}"
    return Assets(cat, code, desc)


class SeriesLookup:
    """ISIN（或指數）→ 某日（含）以前最近一天的值。"""

    def __init__(self, df: pd.DataFrame, key: str, value: str):
        self.s: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for k, g in df.sort_values("date").groupby(key):
            self.s[k] = (g["date"].to_numpy("datetime64[ns]"), g[value].to_numpy(float))

    def at(self, key: str, date: pd.Timestamp) -> float:
        if key not in self.s:
            return math.nan
        d, v = self.s[key]
        i = int(np.searchsorted(d, np.datetime64(date), side="right")) - 1
        return float(v[i]) if i >= 0 else math.nan


def build_market_index(cp: pd.DataFrame, ai: pd.DataFrame, max_abs_return: float = 0.5) -> pd.Series:
    """資料集內全部股票的等權重指數：各檔日報酬（連續兩個有價格的日子）取平均，|報酬| > 50% 視為資料錯誤而排除；第一天 = 100。"""
    stocks = set(ai.loc[ai["assetCategory"] == "Stock", "ISIN"])
    px = cp[cp["ISIN"].isin(stocks)].pivot_table(index="date", columns="ISIN", values="closePrice").sort_index()
    ret = px.pct_change(fill_method=None)
    ret = ret.where(ret.abs() <= max_abs_return)
    daily = ret.mean(axis=1, skipna=True).fillna(0.0)
    return 100.0 * (1.0 + daily).cumprod()


@dataclass
class Order:
    date: pd.Timestamp
    isin: str
    side: str  # Buy | Sell
    value: float
    units: float
    channel: str
    gain: int | None = None  # 賣單：1 賺、0 賠、None = 平手或成本未知
    ret: float | None = None  # 賣單：價格相對平均成本的報酬（成本未知 = None）


@dataclass
class History:
    orders: list[Order]
    snapshot: dict[str, tuple[float, float]]  # 切分日結束時：ISIN → (單位數, 平均成本)


def build_history(txc: pd.DataFrame, split: pd.Timestamp) -> History:
    """一位客戶的交易 → 訂單（同日同資產同方向合併）與持倉；平均成本只用資料裡的買進重建。

    同一天先評估賣出（用日初的平均成本）、再計入買進。賣出時沒有已知部位（2018 年以前買的）→ gain、ret 為 None。
    價格 = 金額 ÷ 單位數；價格與平均成本的相對差在 TIE_TOL 內算平手。
    """
    agg = txc.groupby(["date", "ISIN", "transactionType"], sort=False).agg(value=("totalValue", "sum"), units=("units", "sum"), channel=("channel", "first")).reset_index()
    agg["_o"] = (agg["transactionType"] == "Buy").astype(int)  # 同一天賣出排在買進前面
    agg = agg.sort_values(["date", "_o", "ISIN"], kind="stable")
    pos: dict[str, list[float]] = {}
    orders: list[Order] = []
    snap: dict[str, tuple[float, float]] | None = None
    for r in agg.itertuples(index=False):
        if snap is None and r.date > split:
            snap = {k: (v[0], v[1]) for k, v in pos.items() if v[0] > UNIT_EPS}
        o = Order(r.date, r.ISIN, r.transactionType, float(r.value), float(r.units), CHANNEL.get(r.channel, str(r.channel).lower()))
        price = o.value / o.units if o.units > 0 else math.nan
        if o.side == "Buy":
            u, avg = pos.get(o.isin, [0.0, 0.0])
            if math.isfinite(price):
                pos[o.isin] = [u + o.units, (avg * u + price * o.units) / (u + o.units)]
        else:
            u, avg = pos.get(o.isin, [0.0, 0.0])
            if u > UNIT_EPS and avg > 0 and math.isfinite(price):
                o.ret = price / avg - 1.0
                o.gain = 1 if o.ret > TIE_TOL else 0 if o.ret < -TIE_TOL else None
                left = u - min(o.units, u)
                if left <= UNIT_EPS:
                    pos.pop(o.isin, None)
                else:
                    pos[o.isin] = [left, avg]
        orders.append(o)
    if snap is None:
        snap = {k: (v[0], v[1]) for k, v in pos.items() if v[0] > UNIT_EPS}
    return History(orders, snap)


def half_stats(orders: Sequence[Order], cat: Mapping[str, str], in_half) -> dict[str, float]:
    o = [x for x in orders if in_half(x.date)]
    buys, sells = [x for x in o if x.side == "Buy"], [x for x in o if x.side == "Sell"]
    buy_value = sum(x.value for x in buys)
    gains, losses = sum(1 for x in sells if x.gain == 1), sum(1 for x in sells if x.gain == 0)
    med = float(np.median([x.value for x in o])) if o else math.nan
    return {
        "trade_days": float(len({x.date for x in o})), "buys": float(len(buys)), "sells": float(len(sells)),
        "stock_buy_share": sum(x.value for x in buys if cat[x.isin] == "Stock") / buy_value if buy_value > 0 else math.nan,
        "size_band": float(sum(med >= e for e in SIZE_EDGES)) if o else math.nan,
        "gain_share": gains / (gains + losses) if gains + losses else math.nan,
    }


def split_date(first: pd.Timestamp, end: pd.Timestamp) -> pd.Timestamp:
    """觀察期（第一筆交易日到資料集最後一天）的日曆中點，天數無條件捨去。"""
    return first + pd.Timedelta(days=(end - first).days // 2)


def profile_rows(ci: pd.DataFrame, splits: pd.Series) -> pd.DataFrame:
    """每位客戶切分日當下有效的資料列：時間戳 ≤ 切分日中最新的一列；沒有就取最早的一列。"""
    m = ci.merge(splits.rename("split"), left_on="customerID", right_index=True)
    ok = m[m["timestamp"] <= m["split"]].sort_values("timestamp", kind="stable").groupby("customerID").tail(1)
    rest = m[~m["customerID"].isin(ok["customerID"])].sort_values("timestamp", kind="stable").groupby("customerID").head(1)
    return pd.concat([ok, rest]).set_index("customerID")


def eligibility(ci: pd.DataFrame, tx: pd.DataFrame, end: pd.Timestamp | None = None) -> tuple[pd.DataFrame, dict[str, int]]:
    """合格客戶表（index = customerID）與逐步篩選的人數。條件見 docs/behavior-profile.md 第 14.1 節。"""
    end = end or tx["date"].max()
    tx = tx.assign(_buy=(tx["transactionType"] == "Buy").astype(int))
    g = tx.groupby("customerID").agg(first=("date", "min"), last=("date", "max"), n_tx=("transactionID", "size"), n_dates=("date", "nunique"), n_buy=("_buy", "sum"))
    g["n_sell"] = g["n_tx"] - g["n_buy"]
    g["split"] = [split_date(f, end) for f in g["first"]]
    prof = profile_rows(ci, g["split"])
    t = g.join(prof[["customerType", "riskLevel", "investmentCapacity", "lastQuestionnaireDate"]], how="inner")
    front_dates = tx.merge(g["split"], left_on="customerID", right_index=True)
    front_dates = front_dates[front_dates["date"] <= front_dates["split"]].groupby("customerID")["date"].nunique()
    t["front_dates"] = front_dates.reindex(t.index).fillna(0).astype(int)
    funnel = {"customers_with_transactions": int(len(g)), "with_profile_row": int(len(t))}
    t = t[t["customerType"].isin(TYPE_ID)]
    funnel["type_mass_or_premium"] = int(len(t))
    label_ok = t["riskLevel"].isin(RISK_ID) & t["investmentCapacity"].isin(CAPACITY_ID)
    t = t[label_ok]
    funnel["labels_from_questionnaire"] = int(len(t))
    t = t[(t["n_tx"] >= MIN_TX) & (t["n_dates"] >= MIN_DATES) & (t["n_buy"] > 0) & (t["n_sell"] > 0)]
    funnel["enough_transactions_and_both_sides"] = int(len(t))
    t = t[t["front_dates"] >= MIN_FRONT_DATES]
    funnel["front_half_at_least_3_dates"] = int(len(t))
    t = t.copy()
    t["front_weeks"] = [math.ceil(((s - f).days + 1) / 7) for f, s in zip(t["first"], t["split"])]
    t["back_weeks"] = [math.ceil((end - s).days / 7) for s in t["split"]]
    t["q_before_split"] = pd.to_datetime(t["lastQuestionnaireDate"], errors="coerce") <= t["split"]
    return t, funnel


# ---- 文字：前半段紀錄、行情、持倉 -----------------------------------------------------------


def _eur(x: float) -> str:
    return f"{x:,.0f}"


def fmt_order(o: Order, assets: Assets) -> str:
    extra = [o.channel] + ([f"{o.ret * 100:+.0f}% vs average cost"] if o.side == "Sell" and o.ret is not None else [])
    return f"{'BUY' if o.side == 'Buy' else 'SELL'} {assets.code[o.isin]} [{assets.desc[o.isin]}] {_eur(o.value)} EUR ({'; '.join(extra)})"


def front_orders_text(orders: Sequence[Order], first: pd.Timestamp, assets: Assets, max_orders: int = MAX_FRONT_ORDERS) -> str:
    by_date: dict[pd.Timestamp, list[Order]] = defaultdict(list)
    for o in orders:
        by_date[o.date].append(o)
    dates = sorted(by_date)
    keep, n = [], 0
    for d in reversed(dates):  # 從最近的日子往前取，整天整天地取，直到夠 max_orders 筆
        if n >= max_orders:
            break
        keep.append(d)
        n += len(by_date[d])
    keep = sorted(keep)
    head = ""
    older = [o for d in dates if d not in set(keep) for o in by_date[d]]
    if older:
        bv = sum(o.value for o in older if o.side == "Buy")
        sv = sum(o.value for o in older if o.side == "Sell")
        mix = ", ".join(f"{CATEGORY_LABEL[c].lower()} {sum(o.value for o in older if o.side == 'Buy' and assets.cat[o.isin] == c) / bv:.0%}" for c in CATEGORY_LABEL) if bv else "no purchases"
        head = (f"Earlier activity, not listed one by one: {len(older)} orders on {len({o.date for o in older})} days "
                f"({sum(o.side == 'Buy' for o in older)} buys totalling {_eur(bv)} EUR, {sum(o.side == 'Sell' for o in older)} sells totalling {_eur(sv)} EUR; purchase amounts by category: {mix}).\n\n")
    lines = []
    for d in keep:
        day = (d - first).days + 1
        lines.append(f"Week {(day - 1) // 7 + 1}, day {day}: " + "; ".join(fmt_order(o, assets) for o in by_date[d]))
    return head + "\n".join(lines)


def positions_text(snap: Mapping[str, tuple[float, float]], when: pd.Timestamp, assets: Assets, prices: SeriesLookup, top: int = 8) -> str:
    """持倉（資料裡買進、尚未賣出的部位）依類別彙總，加市值最大的 top 個部位。成本用客戶自己的買進重建；現價 = 切分日（含）以前最近的收盤價。"""
    rows = []
    for isin, (u, avg) in snap.items():
        px = prices.at(isin, when)
        rows.append({"isin": isin, "units": u, "avg": avg, "px": px if math.isfinite(px) else avg, "known": math.isfinite(px)})
    if not rows:
        return "No open positions are visible in the record (the customer's cash and holdings at other institutions are not known)."
    lines = ["Positions rebuilt from the customer's own purchases in the record (positions bought before the record started and cash are not visible):"]
    for c, label in CATEGORY_LABEL.items():
        rs = [r for r in rows if assets.cat[r["isin"]] == c]
        if rs:
            cost = sum(r["units"] * r["avg"] for r in rs)
            val = sum(r["units"] * r["px"] for r in rs)
            lines.append(f"- {label}: {len(rs)} positions, cost {_eur(cost)} EUR, market value {_eur(val)} EUR ({(val / cost - 1) * 100:+.1f}% vs cost)")
    lines.append("Largest positions by market value:")
    for r in sorted(rows, key=lambda r: -r["units"] * r["px"])[:top]:
        lines.append(f"- {assets.code[r['isin']]} [{assets.desc[r['isin']]}]: {r['units']:,.0f} units, average cost {r['avg']:.2f}, price {r['px']:.2f} "
                     f"({(r['px'] / r['avg'] - 1) * 100:+.1f}%), value {_eur(r['units'] * r['px'])} EUR")
    return "\n".join(lines)


def index_blocks_text(index: SeriesLookup, first: pd.Timestamp, split: pd.Timestamp) -> str:
    base = index.at("idx", first)
    ends = [first + pd.Timedelta(days=28 * k) for k in range(1, (split - first).days // 28 + 1)]
    pts = [f"week {(e - first).days // 7}: {index.at('idx', e) / base * 100:.1f}" for e in ends]
    last = f"end of the record (week {math.ceil(((split - first).days + 1) / 7)}): {index.at('idx', split) / base * 100:.1f}"
    return "Market index (equal-weight stocks; 100 = the customer's first day), every 4 weeks: " + ", ".join([*pts, last]) + "."


def back_market_text(index: SeriesLookup, split: pd.Timestamp, end: pd.Timestamp, back_weeks: int) -> str:
    base = index.at("idx", split)
    lines = [f"The second part is {back_weeks} weeks long ({(end - split).days} days). Market index (equal-weight stocks; 100 = the start of the second part), by week:",
             "| Week | Index | Weekly return |", "|---|---|---|"]
    prev = 100.0
    for w in range(1, back_weeks + 1):
        level = index.at("idx", min(split + pd.Timedelta(days=7 * w), end)) / base * 100
        lines.append(f"| {w} | {level:.1f} | {(level / prev - 1) * 100:+.1f}% |")
        prev = level
    return "\n".join(lines)


# ---- 全部合格客戶 → Person ---------------------------------------------------------------------


@dataclass
class FarData:
    people: list[bp.Person]
    meta: dict[str, dict[str, Any]]  # pid → {risk, capacity, type, q_before_split, ...}（離線分析用）
    funnel: dict[str, int]
    strata: dict[str, int] = field(default_factory=dict)


def kyc_truth(row: Mapping[str, Any]) -> dict[str, bp.Truth]:
    return {"customer_type": bp.truth(TYPE_ID[row["customerType"]]), "risk_level": bp.truth(RISK_ID[row["riskLevel"]]),
            "investment_capacity": bp.truth(CAPACITY_ID[row["investmentCapacity"]])}


def build_far(ci: pd.DataFrame, tx: pd.DataFrame, ai: pd.DataFrame, cp: pd.DataFrame) -> FarData:
    """原始四張表（日期欄已轉成 datetime，交易表的時間欄叫 date）→ 全部合格客戶的 Person。"""
    end = tx["date"].max()
    elig, funnel = eligibility(ci, tx, end)
    assets = build_assets(ai)
    missing = set(tx["ISIN"]) - set(assets.cat)
    if missing:
        raise ValueError(f"交易裡有 {len(missing)} 個 ISIN 不在資產表")
    prices = SeriesLookup(cp[["ISIN", "date", "closePrice"]], "ISIN", "closePrice")
    idx = build_market_index(cp, ai)
    index = SeriesLookup(pd.DataFrame({"k": "idx", "date": idx.index, "v": idx.to_numpy()}), "k", "v")
    sub = tx[tx["customerID"].isin(elig.index)]
    people, meta = [], {}
    for cid, txc in sub.groupby("customerID", sort=True):
        row = elig.loc[cid]
        first, split = row["first"], row["split"]
        hist = build_history(txc, split)
        fstats = half_stats(hist.orders, assets.cat, lambda d: d <= split)
        bstats = half_stats(hist.orders, assets.cat, lambda d: d > split)
        fstats["front_weeks"], fstats["back_weeks"] = float(row["front_weeks"]), float(row["back_weeks"])
        front_orders = [o for o in hist.orders if o.date <= split]
        pos_text = positions_text(hist.snapshot, split, assets, prices)
        record = (f"Record window: the customer's first {int(row['front_weeks'])} weeks (day 1 to day {(split - first).days + 1}); "
                  f"{len(front_orders)} orders on {int(fstats['trade_days'])} days.\n\n{index_blocks_text(index, first, split)}\n\n"
                  f"Orders:\n\n{front_orders_text(front_orders, first, assets)}\n\nPosition at the end of the record:\n{pos_text}")
        person = bp.Person(
            pid=cid, step="s2", group=f"{row['riskLevel']}|{row['investmentCapacity']}", unit="day", n_units=(end - split).days, n_assets=1, ranking=None,
            front=record, market=back_market_text(index, split, end, int(row["back_weeks"])), start=pos_text, truth=kyc_truth(row),
            stats=bstats, front_stats=fstats,
        )
        people.append(person)
        meta[cid] = {"risk": row["riskLevel"], "capacity": row["investmentCapacity"], "type": row["customerType"], "q_before_split": bool(row["q_before_split"]),
                     "n_tx": int(row["n_tx"])}
    strata: dict[str, int] = defaultdict(int)
    for p in people:
        strata[p.group] += 1
    return FarData(people, meta, funnel, dict(sorted(strata.items())))


def load_far(raw_dir: Path = RAW_DIR) -> FarData:
    if not (raw_dir / "transactions.csv").exists():
        raise FileNotFoundError(f"找不到 {raw_dir}（data/raw 不進 git；下載方式見 data/raw/glasgow_far_trans/README.txt）")
    ci = pd.read_csv(raw_dir / "customer_information.csv", parse_dates=["timestamp"])
    tx = pd.read_csv(raw_dir / "transactions.csv", parse_dates=["timestamp"]).rename(columns={"timestamp": "date"})
    ai = pd.read_csv(raw_dir / "asset_information.csv", parse_dates=["timestamp"])
    cp = pd.read_csv(raw_dir / "close_prices.csv", parse_dates=["timestamp"]).rename(columns={"timestamp": "date"})
    return build_far(ci, tx, ai, cp)


# ----------------------------------------------------------------------------------------------
# 抽樣、Prompt、Task
# ----------------------------------------------------------------------------------------------


def stratified_sample(people: Sequence[bp.Person], n: int = SAMPLE_SIZE, seed: int = SAMPLE_SEED) -> list[int]:
    """依 person.group（風險等級 | 投資能力）分層：各層分到同樣的人數，某層不夠就全取，剩下的名額平均分給還沒取完的層；層內用固定種子抽。回傳索引（遞增）。"""
    strata: dict[str, list[int]] = defaultdict(list)
    for i, p in enumerate(people):
        strata[p.group].append(i)
    keys = sorted(strata)
    rng = np.random.default_rng(seed)
    alloc = {k: 0 for k in keys}
    remaining = min(n, len(people))
    while remaining > 0:
        active = [k for k in keys if alloc[k] < len(strata[k])]
        share = remaining // len(active)
        if share == 0:  # 不夠每層一人：隨機挑 remaining 層各給一人
            for k in [active[i] for i in rng.permutation(len(active))[:remaining]]:
                alloc[k] += 1
            break
        for k in active:
            add = min(share, len(strata[k]) - alloc[k])
            alloc[k] += add
            remaining -= add
    picked: list[int] = []
    for k in keys:
        picked += [strata[k][i] for i in rng.permutation(len(strata[k]))[:alloc[k]]]
    return sorted(picked)


def far_bounds(person: bp.Person) -> dict[str, tuple[float, float]]:
    return {"trade_days": (0.0, float(person.n_units)), "buys": (0.0, MAX_ORDERS), "sells": (0.0, MAX_ORDERS), "stock_buy_share": (0.0, 1.0),
            "size_band": (0.0, float(len(SIZE_EDGES))), "gain_share": (0.0, 1.0)}


def render_infer2(schema: bp.Schema, person: bp.Person):
    from llm import load_prompt

    return load_prompt("behavior_profile/infer2").render(fields=fields_for_prompt(schema), record=person.front)


def render_predict2(schema: bp.Schema, person: bp.Person, cond: str, inferred: Mapping[str, tuple[str, ...]] | None = None):
    from llm import load_prompt

    return load_prompt("behavior_profile/predict2").render(
        profile=bp.profile_lines(bp.profile_answers(cond, person, inferred, schema), schema),
        record=person.front if cond in bp.RECORD_CONDITIONS else None, market=person.market, start=person.start,
    )


TASK2 = bp.Task(stats=STATS2, features=FEATURES2, bounds=far_bounds, infer=render_infer2, predict=render_predict2, robust_scale=True,
                tendency_fields=(), out_tokens=OUT_TOKENS2, scale_floor=SCALE_FLOOR)


# ----------------------------------------------------------------------------------------------
# 離線分析：銀行的 KYC 能不能預測後半段的交易行為（全部合格客戶，不需要 API）
# ----------------------------------------------------------------------------------------------

KYC_ORDINALS = ("risk_level", "investment_capacity")


def kyc_matrix(people: Sequence[bp.Person], schema: bp.Schema) -> tuple[np.ndarray, list[str]]:
    """KYC 特徵：Premium、風險等級（0 到 3）、投資能力（0 到 3），加兩者各自的虛擬變數（以最低級為基準）。"""
    risk_ids, cap_ids = schema.field("risk_level").option_ids, schema.field("investment_capacity").option_ids
    rows, names = [], ["premium", "risk", "capacity", *[f"risk_{o}" for o in risk_ids[1:]], *[f"capacity_{o}" for o in cap_ids[1:]]]
    for p in people:
        r, c = risk_ids.index(p.truth["risk_level"].value[0]), cap_ids.index(p.truth["investment_capacity"].value[0])
        rows.append([float(p.truth["customer_type"].value[0] == "premium"), float(r), float(c), *[float(r == k) for k in range(1, len(risk_ids))],
                     *[float(c == k) for k in range(1, len(cap_ids))]])
    return np.array(rows, float), names


def cell_baseline(Y: np.ndarray, cells: Sequence[str], B: np.ndarray, base: tuple[np.ndarray, np.ndarray, np.ndarray], min_n: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """留一人：同（風險等級 × 投資能力）格子其他客戶的中位數、10 與 90 百分位；格子（扣掉自己）少於 min_n 人就用 base（pop）。"""
    P, L, U = (b.copy() for b in base)
    groups: dict[str, np.ndarray] = {}
    for c in set(cells):
        groups[c] = np.array([i for i, x in enumerate(cells) if x == c])
    for i, c in enumerate(cells):
        mates = groups[c][groups[c] != i]
        for j in range(Y.shape[1]):
            v = Y[mates, j]
            v = v[~np.isnan(v)]
            if v.size >= min_n:
                P[i, j], L[i, j], U[i, j] = np.median(v), np.percentile(v, 10), np.percentile(v, 90)
    return bp._clip(P, L, U, B)


def offline_analysis(data: FarData, schema: bp.Schema, reps: int = bp.REPS) -> dict[str, Any]:
    people = data.people
    n = len(people)
    Y = bp.truth_matrix(people, STATS2)
    B = bp.bounds_matrix(people, STATS2, far_bounds)
    floors = [SCALE_FLOOR.get(s, 0.0) for s in STATS2]
    scale = bp.scales(Y, robust=True, floors=floors)
    Fs = bp.front_matrix(people, STATS2)
    length = bp.front_matrix(people, ("front_weeks", "back_weeks"))
    K, kyc_names = kyc_matrix(people, schema)
    cells = [p.group for p in people]
    pop = bp.pop_baseline(Y, B)
    methods = {
        "pop": pop,
        "len": bp.lin_baseline(Y, length, B),
        "kyc": bp.lin_baseline(Y, np.hstack([length, K]), B),
        "cell": cell_baseline(Y, cells, B, pop),
        "front": bp.lin_baseline(Y, np.hstack([length, Fs]), B),
        "front_kyc": bp.lin_baseline(Y, np.hstack([length, Fs, K]), B),
    }
    q_ok = np.array([data.meta[p.pid]["q_before_split"] for p in people])

    def evaluate(mask: np.ndarray, names: Sequence[str], scale: np.ndarray = scale) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        sub = np.flatnonzero(mask)
        idx = bp.boot_index(len(sub), reps)
        loss, summary = {}, {}
        for name in names:
            P, L, U = methods[name]
            ae, isc, cov, wid = bp.abs_error(Y, P, scale), bp.interval_score(Y, L, U, scale), bp.coverage(Y, L, U), bp.width(Y, L, U, scale)
            loss[name] = bp.per_person(isc)[sub]
            summary[name] = {
                "interval_score": bp.ci_dict(bp.per_person(isc)[sub], idx), "abs_error": bp.ci_dict(bp.per_person(ae)[sub], idx),
                "coverage_80": bp.ci_dict(bp.per_person(cov)[sub], idx), "width": bp.ci_dict(bp.per_person(wid)[sub], idx),
                "per_stat": {s: {"abs_error": bp._r4(bp._nanmean(ae[sub, j])), "interval_score": bp._r4(bp._nanmean(isc[sub, j])),
                                 "coverage_80": bp._r4(bp._nanmean(cov[sub, j]))} for j, s in enumerate(STATS2)},
            }
        pairs = {"kyc vs len": ("kyc", "len"), "cell vs pop": ("cell", "pop"), "len vs pop": ("len", "pop"), "front vs len": ("front", "len"),
                 "front_kyc vs front": ("front_kyc", "front"), "front_kyc vs len": ("front_kyc", "len")}
        comps = {k: bp.ci_dict(loss[y] - loss[x], idx) for k, (x, y) in pairs.items() if x in loss and y in loss}  # 正值 = x 較好
        # 每個統計量的 kyc vs len（探索）
        per_stat = {}
        for j, s in enumerate(STATS2):
            P1, L1, U1 = methods["kyc"]
            P0, L0, U0 = methods["len"]
            a = bp.interval_score(Y, L1, U1, scale)[sub, j]
            b = bp.interval_score(Y, L0, U0, scale)[sub, j]
            per_stat[s] = bp.ci_dict(b - a, idx)
        return {"methods": summary, "comparisons": comps, "kyc_vs_len_by_stat": per_stat, "n": int(len(sub))}, loss

    main, _ = evaluate(np.ones(n, bool), list(methods))
    scale0 = bp.scales(Y, robust=True)  # 第一次登錄的規則（沒有下限）：敏感度，stock_buy_share 會主導合併分數
    no_floor, _ = evaluate(np.ones(n, bool), ["pop", "len", "kyc", "front", "front_kyc"], scale0)
    sens, _ = evaluate(q_ok, ["len", "kyc", "front", "front_kyc"]) if q_ok.sum() >= 30 else ({"n": int(q_ok.sum()), "note": "人數太少，不做"}, {})

    def ci_ge0(c: Mapping[str, Any]) -> bool | None:
        return None if c["lo"] is None else c["lo"] > 0

    comps = main["comparisons"]
    criteria = {"O1_kyc_beats_len": ci_ge0(comps["kyc vs len"]), "O2_cell_beats_pop": ci_ge0(comps["cell vs pop"]), "O3_front_beats_len": ci_ge0(comps["front vs len"]),
                "O4_kyc_adds_to_front": ci_ge0(comps["front_kyc vs front"])}

    # 群組比較與 Spearman
    def group_table(key: str, order: Sequence[str]) -> dict[str, Any]:
        out = {}
        for g in order:
            idx_g = [i for i, p in enumerate(people) if data.meta[p.pid][key] == g]
            if not idx_g:
                continue
            out[g] = {"n": len(idx_g), **{s: bp._r4(float(np.nanmedian(Y[idx_g, j]))) if (~np.isnan(Y[idx_g, j])).any() else None for j, s in enumerate(STATS2)}}
        return out

    rng_idx = bp.boot_index(n, min(reps, 1000), seed=1)
    spearman = {}
    for col, name in ((1, "risk_level"), (2, "investment_capacity"), (0, "premium")):
        x = K[:, col]
        spearman[name] = {}
        for j, s in enumerate(STATS2):
            point = lp.spearman(x, Y[:, j])
            draws = np.array([lp.spearman(x[i], Y[i, j]) for i in rng_idx])
            draws = draws[~np.isnan(draws)]
            spearman[name][s] = {"value": None if math.isnan(point) else round(float(point), 4), "lo": round(float(np.percentile(draws, 2.5)), 4) if draws.size else None,
                                 "hi": round(float(np.percentile(draws, 97.5)), 4) if draws.size else None, "n": int((~np.isnan(Y[:, j])).sum())}
    return {
        "experiment": "behavior_profile_step2_offline", "design": "docs/behavior-profile.md 第 14 節", "people": n, "funnel": data.funnel, "strata": data.strata,
        "customer_type": {t: sum(m["type"] == t for m in data.meta.values()) for t in TYPE_ID},
        "questionnaire_on_or_before_split": int(q_ok.sum()), "normalizer_p90_minus_p10": {s: round(float(scale[j]), 4) for j, s in enumerate(STATS2)},
        "truth_summary": {s: {"mean": bp._r4(bp._nanmean(Y[:, j])), "median": bp._r4(float(np.nanmedian(Y[:, j]))), "p10": bp._r4(float(np.nanpercentile(Y[:, j], 10))),
                              "p90": bp._r4(float(np.nanpercentile(Y[:, j], 90))), "max": float(np.nanmax(Y[:, j])), "defined": int((~np.isnan(Y[:, j])).sum())}
                          for j, s in enumerate(STATS2)},
        "kyc_features": kyc_names, "all_customers": main, "scale_without_floor_sensitivity": no_floor,
        "scale_floor": SCALE_FLOOR, "questionnaire_before_split_only": sens, "criteria": criteria,
        "medians_by_risk_level": group_table("risk", list(RISK_ID)),
        "medians_by_investment_capacity": group_table("capacity", ["CAP_LT30K", "CAP_30K_80K", "CAP_80K_300K", "CAP_GT300K"]),
        "medians_by_customer_type": group_table("type", list(TYPE_ID)),
        "spearman_with_stats": spearman, "ridge_lambda": bp.RIDGE_LAMBDA, "bootstrap": {"reps": reps, "seed": bp.SEED, "unit": "customer"},
    }


def print_offline(res: Mapping[str, Any]) -> None:
    print(f"\n== 步驟 2 離線：銀行 KYC 能不能預測後半段交易（{res['people']} 位合格客戶；區間分數越低越好；差值正值 = 前者較好）==")
    print("篩選：", res["funnel"])
    print("分層（風險等級|投資能力）：", res["strata"])
    m = res["all_customers"]
    print(f"{'模型':<12}{'區間分數':>26}{'點估計誤差':>26}{'覆蓋率 80%':>24}{'寬度':>22}")
    for name, e in m["methods"].items():
        print(f"{name:<12}{bp.fmt_ci(e['interval_score']):>26}{bp.fmt_ci(e['abs_error']):>26}{bp.fmt_ci(e['coverage_80'], 2):>24}{bp.fmt_ci(e['width'], 2):>22}")
    for k, c in m["comparisons"].items():
        print(f"{k:<22}{bp.fmt_ci(c, 4):>34}")
    print("kyc vs len，各統計量：", {s: bp.fmt_ci(c, 4) for s, c in m["kyc_vs_len_by_stat"].items()})
    sens = res["questionnaire_before_split_only"]
    if "comparisons" in sens:
        print(f"問卷日期 ≤ 切分日的子集（{sens['n']} 人）：", {k: bp.fmt_ci(c, 4) for k, c in sens["comparisons"].items()})
    print("判定：", res["criteria"])


# ----------------------------------------------------------------------------------------------
# CLI（由 behavior_profile.py --step 2 呼叫）
# ----------------------------------------------------------------------------------------------


def print_dry_run2(data: FarData, subset: Sequence[int], schema: bp.Schema, conditions: Sequence[str], args) -> dict[str, Any]:
    plan = bp.dry_run_plan(data.people, schema, conditions, args.samples, subset, TASK2)
    c = plan["calls"]
    picked: dict[str, int] = defaultdict(int)
    for i in subset:
        picked[data.people[i].group] += 1
    print(f"\n== 步驟 2（FAR-Trans 真實客戶）：合格 {len(data.people):,} 位，抽樣 {plan['people']} 位 × {args.samples} 次抽樣 ==")
    print("篩選：", data.funnel)
    print("各層（風險等級|投資能力）合格 → 抽到：", {k: f"{v} → {picked.get(k, 0)}" for k, v in data.strata.items()})
    print(f"  A（推論 MiFID 問卷）：{c['A']:,} 次呼叫；system {plan['A']['system_tokens']} tokens，user 平均 {plan['A']['user_tokens_mean']:,}；"
          f"{plan['A']['cost_mid']:.2f} 美元（範圍 {plan['A']['cost_low']:.2f} 到 {plan['A']['cost_high']:.2f}）")
    print(f"  B（預測後半段）：{c['B']:,} 次呼叫（" + "、".join(f"{k} {v}" for k, v in c["B_by_condition"].items()) + f"）；system {plan['B']['system_tokens']} tokens，"
          f"user 平均 {plan['B']['user_tokens_mean']:,}；{plan['B']['cost_mid']:.2f} 美元（範圍 {plan['B']['cost_low']:.2f} 到 {plan['B']['cost_high']:.2f}）")
    t = plan["total"]
    pilot_per_call = lp.usage_cost(PILOT) / PILOT["calls"]
    print(f"  合計：{t['calls']:,} 次呼叫，約 {t['cost_mid']:.2f} 美元（範圍 {t['cost_low']:.2f} 到 {t['cost_high']:.2f}）；走 Batch 約半價 {t['cost_mid'] / 2:.2f}")
    print(f"  對照：每次都和步驟 0 試跑一樣貴（{pilot_per_call:.5f} 美元 / 次）→ {pilot_per_call * t['calls']:.2f} 美元")
    print(f"估計方式：輸出每次 {OUT_TOKENS2['low']} / {OUT_TOKENS2['mid']}（步驟 0 試跑實測：{PILOT['output']:,} ÷ {PILOT['calls']}）/ {OUT_TOKENS2['high']} tokens（低 / 中 / 高）；"
          f"輸入依實際渲染的 prompt（{lp.CHARS_PER_TOKEN} 字元 / token）；Haiku 輸入 {lp.PRICE_IN}、輸出 {lp.PRICE_OUT} 美元 / 百萬 tokens。")
    if args.show_prompt and subset:
        p = data.people[subset[0]]
        for rp in (render_infer2(schema, p), render_predict2(schema, p, "I", bp.placeholder_profile(schema))):
            print("=" * 30, rp.id, "SYSTEM", "=" * 30, *rp.system, "=" * 30, "USER", "=" * 30, rp.user, sep="\n")
    return plan


def main_step2(args, complete_fn=None) -> int:
    """behavior_profile.py --step 2 的實作：--write-schema、--offline、--dry-run、--run、--score。"""
    raw_dir = Path(args.far_dir)
    if getattr(args, "write_schema", False):
        write_mifid_yaml(raw_dir)
        print(f"已寫入 {MIFID_PATH}")
        return 0
    schema = bp.load_schema(MIFID_PATH)
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()] if args.conditions != bp.DEFAULT_CONDITIONS else DEFAULT_CONDITIONS2.split(",")
    bad = [c for c in conditions if c not in bp.valid_conditions(schema)]
    if bad:
        raise SystemExit(f"未知的條件：{bad}；可用 {bp.valid_conditions(schema)}")
    data = load_far(raw_dir)
    out_dir = Path(args.out_dir)
    if args.offline:
        res = offline_analysis(data, schema, args.reps)
        print_offline(res)
        out = out_dir / "behavior_profile_step2_offline.json"
        bp.write_json(out, res)
        print(f"已寫入 {out}")
        return 0
    subset = stratified_sample(data.people, args.limit or SAMPLE_SIZE)
    if args.run or args.score:
        result = bp.run_step("2", data.people, subset, schema, conditions, args, complete_fn, live=args.run, task=TASK2)
        result["funnel"], result["strata"] = data.funnel, data.strata
        out = out_dir / "behavior_profile_step2.json"
        bp.write_json(out, result)
        print(f"已寫入 {out}")
    else:
        print_dry_run2(data, subset, schema, conditions, args)
    return 0

"""白話版報告（docs/report/index.html）的資料整理：markdown 轉 HTML、各互動圖表要內嵌的資料。

這裡只做「整理成前端好用的形狀」，不重算任何實驗；資料來源由 scripts/build_report.py 讀進來傳入。
"""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any

from markdown_it import MarkdownIt

# ---------- markdown ----------

TECH_LINK = re.compile(r"<code>docs/report/technical\.html</code>")

# 可信度標記：文字裡的 [記號] → chip（圖示由 CSS 的 ::before 提供，所以不只靠顏色）
CHIPS = {
    "可信": "ok", "只看方向": "part", "不能信": "fail",
    "通過": "ok", "沒過": "fail", "進行中": "test", "構想": "test",
}
CHIP_MARK = re.compile(r"\[(" + "|".join(CHIPS) + r")\]")
# 程式碼（行內與區塊）裡的 [記號] 要原樣保留
CODE_SPAN = re.compile(r"(<pre[ >].*?</pre>|<code[ >].*?</code>)", re.S)

# 表格欄位全是數字（可帶正負號、單位、區間）時靠右對齊
NUMERIC_CELL = re.compile(
    r"^[約~≈]?\s*[+\-−±]?\d[\d,]*(?:\.\d+)?\s*(?:(?:到|~|–|-|—)\s*[+\-−]?\d[\d,]*(?:\.\d+)?)?"
    r"\s*(?:[%％]|個百分點|百分點|點|元|美元|人|題|倍|級|分|組|份|筆|位|項|輪|萬|億|次)?$")


def add_chips(html_text: str) -> str:
    """把 [可信]、[只看方向]、[不能信]、[通過]、[沒過]、[進行中]、[構想] 換成 chip（跳過程式碼區塊）。"""
    parts = CODE_SPAN.split(html_text)
    for i in range(0, len(parts), 2):
        parts[i] = CHIP_MARK.sub(lambda m: f'<span class="chip {CHIPS[m.group(1)]}">{m.group(1)}</span>', parts[i])
    return "".join(parts)


def _plain(text: str) -> str:
    return re.sub(r"[`*_]", "", text).strip()


def _mark_numeric_columns(tokens: list) -> None:
    """表格欄位的內容（不含表頭）都是數字時，該欄的 th／td 加上 class="num"（靠右、等寬數字）。"""
    i = 0
    while i < len(tokens):
        if tokens[i].type != "table_open":
            i += 1
            continue
        j = i
        while tokens[j].type != "table_close":
            j += 1
        cells: dict[int, list[str]] = {}
        tokens[i].meta = {"cols": sum(1 for t in tokens[i:j] if t.type == "th_open")}  # 表頭只有一列
        col = -1
        for k in range(i, j):
            t = tokens[k]
            if t.type == "tr_open":
                col = -1
            elif t.type in ("th_open", "td_open"):
                col += 1
                if t.type == "td_open":
                    cells.setdefault(col, []).append(_plain(tokens[k + 1].content))
        numeric = {c for c, vals in cells.items() if vals and all(v and NUMERIC_CELL.match(v) for v in vals)}
        col = -1
        for k in range(i, j):
            t = tokens[k]
            if t.type == "tr_open":
                col = -1
            elif t.type in ("th_open", "td_open"):
                col += 1
                if col in numeric:
                    t.attrJoin("class", "num")
        i = j + 1


def _mark_callouts(tokens: list) -> None:
    """第一行是 **重點** 的 blockquote → class="key"（醒目的重點框）；其他 blockquote 維持淡色引言樣式。"""
    for i, tok in enumerate(tokens):
        if tok.type == "blockquote_open" and i + 2 < len(tokens) and tokens[i + 1].type == "paragraph_open":
            first = tokens[i + 2].content.strip()
            if first.startswith("**重點**"):
                tok.attrJoin("class", "key")
                if first == "**重點**":  # 標籤獨立一行：排成小標籤
                    tokens[i + 1].attrJoin("class", "key-label")


def _table_open(self, tokens, idx, options, env) -> str:
    """表格外包一層可左右捲動的容器；--cols 讓窄螢幕上依欄數決定最小寬度（欄少的表格不必捲動）。"""
    return f'<div class="tbl"><table style="--cols:{tokens[idx].meta.get("cols", 3)}">\n'


INCLUDE_SVG = re.compile(r"^<!-- include-svg: (\S+\.svg) -->$", re.M)


def include_svgs(text: str, path: Path) -> str:
    """把獨立一行的 `<!-- include-svg: docs/....svg -->` 換成該 SVG 的內容（單一 HTML 檔、離線可看）。
    路徑相對於 repo 根目錄（overview.md 的上兩層）；找不到檔案時保留註解。"""
    root = path.resolve().parent.parent

    def repl(m: re.Match[str]) -> str:
        f = root / m.group(1)
        if not f.exists():
            return m.group(0)
        svg = re.sub(r"^<\?xml[^>]*>\s*", "", f.read_text(encoding="utf-8"))
        svg = re.sub(r"\n\s*\n", "\n", svg.strip())  # HTML 區塊遇到空行就結束，所以拿掉空行
        return '<div class="svgfig" style="overflow-x:auto">' + svg + "</div>"

    return INCLUDE_SVG.sub(repl, text)


def render_markdown(path: Path) -> tuple[str, str, str]:
    """overview.md → (第一個 h1 的文字, 內文 HTML, 目錄 HTML)。

    - 表格外面包一層可左右捲動的容器（手機上寬表格不會把頁面撐寬）；全是數字的欄靠右。
    - h2 加上 id（#s1、#s2…）與章節編號，目錄由 h2 產生（編號相同）。
    - 第一行是 **重點** 的 blockquote 變成重點框（class="key"）。
    - [可信] 等標記換成 chip（見 CHIPS）。
    - `<details>`／`<summary>` 原樣保留，裡面的 markdown 照常轉換（需要 `<details>` 後空一行）。
    - 內文裡寫到技術版的路徑時，改成連到 technical.html。
    - `<div class="widget" data-widget="…">` 原樣保留，由前端填入。
    """
    md = MarkdownIt("commonmark", {"html": True}).enable("table")
    md.add_render_rule("table_open", _table_open)
    md.add_render_rule("table_close", lambda self, tokens, idx, options, env: "</table></div>\n")
    tokens = md.parse(include_svgs(path.read_text(encoding="utf-8"), path))
    _mark_numeric_columns(tokens)
    _mark_callouts(tokens)
    toc, title = [], ""
    for i, tok in enumerate(tokens):
        if tok.type == "heading_open" and tok.tag == "h1" and not title:
            title = tokens[i + 1].content
        if tok.type == "heading_open" and tok.tag == "h2":
            num = len(toc) + 1
            tok.attrSet("id", f"s{num}")
            inline = tokens[i + 1]
            toc.append((f"s{num}", inline.content))
            badge = type(inline)("html_inline", "", 0, content=f'<span class="num">{num}</span>')
            inline.children = [badge, *(inline.children or [])]
    body = md.renderer.render(tokens, md.options, {})
    body = TECH_LINK.sub('<a href="technical.html"><code>docs/report/technical.html</code></a>', body)
    body = add_chips(body)
    nav = "".join(f'<a href="#{sid}"><span class="n">{k}</span>{html.escape(re.sub(r"[`*]", "", text))}</a>'
                  for k, (sid, text) in enumerate(toc, 1))
    return title, body, nav


# ---------- 真實 vs 模擬 ----------

# 領域 → 圖上的顏色群（共 6 群，每群另有不同的形狀，不只靠顏色）
DOMAIN_GROUP = {
    "economy": "景氣與家計", "savings": "儲蓄與退休", "insurance": "保險與投資", "investing": "保險與投資",
    "digital": "上網與數位", "other": "上網與數位", "politics": "政治立場",
    "health": "健康與生活", "life": "健康與生活", "transport": "健康與生活", "work": "健康與生活",
}
GROUPS = ["景氣與家計", "儲蓄與退休", "保險與投資", "上網與數位", "政治立場", "健康與生活"]


def short_question(text: str, limit: int = 40) -> str:
    """題目原文 → 提示框用的短版：去掉開頭的「請問您」與括號裡的選項說明。"""
    t = re.sub(r"^請問(您|，您)?", "", text.strip())
    t = re.sub(r"[（(][^）)]*[）)]", "", t).strip("？? ")
    return t if len(t) <= limit else t[:limit] + "…"


def realsim_points(indicators: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """每個指標、每個主要題目、每個選項一個點（只取全體受訪者）。"""
    out = []
    for ind in indicators:
        for q in ind["questions"]:
            if not q["primary"]:
                continue
            total = next((g for g in q["groups"] if g["type"] == "全體"), None)
            if total is None:
                continue
            for opt, real, sim in zip(q["options"], total["real"], total["sim"]):
                if real is None or sim is None:
                    continue
                out.append({"t": ind["title"], "q": short_question(q["text"]), "o": opt, "r": real, "s": sim,
                            "g": GROUPS.index(DOMAIN_GROUP.get(ind["domain"], "健康與生活"))})
    return out


# ---------- 事件反應 ----------

SUBINDEX = [("price", "物價"), ("family", "家庭經濟"), ("economy", "國內景氣"), ("employment", "就業機會"), ("stock", "股票投資時機"),
            ("durable", "耐久財購買時機"), ("housing", "房地產購買時機"), ("health", "目前健康"), ("health_change", "和上月比的健康")]
# 4C 歷史事件窗：資料檔裡的名稱 → (顯示名稱, 事件前月 → 事件後月)；期間取自 docs/stage4-events.md 的 4C 表
WINDOWS = {
    "2025 關稅": ("2025 年美國宣布對台關稅", "2025-03 → 2025-04"),
    "2024 台股崩跌": ("2024 年 8 月台股崩跌", "2024-07 → 2024-08"),
    "2020 疫情": ("2020 年疫情", "2020-02 → 2020-03"),
    "2021 三級警戒": ("2021 年三級警戒", "2021-05 → 2021-06"),
}


def events_cases(study: dict, study_lay: dict | None, series: dict | None, series_lay: dict | None) -> dict[str, Any]:
    """事件反應各案例的真實／AI（原始新聞）／AI（口語版）月變化，單位是指數點。

    study、study_lay：docs/experiments/event_study(.|_perceived).json（4C 四個歷史事件窗）；
    series、series_lay：anchored_series_events／anchored_series_perceived.json（2026 年逐月）。
    """
    cases = []
    lay_rows = {(r["window"], r["question"]): r for r in (study_lay or {}).get("rows", [])}
    for window in study["windows"]:
        name, span = WINDOWS.get(window, (window, ""))
        rows = [{"q": r["question"], "real": r["real_change"], "raw": r["sim_change_with_event"],
                 "lay": lay_rows[(window, r["question"])]["sim_change_with_event"] if (window, r["question"]) in lay_rows else None}
                for r in study["rows"] if r["window"] == window]
        cases.append({"id": window, "group": "歷史上的大事", "label": name, "span": span, "rows": rows,
                      "no_event": window in study.get("windows_without_events", [])})
    if series:
        lay = {(r["from"], r["to"], r["question"]): r for r in (series_lay or {}).get("rows", [])}
        pairs = []
        for r in series["rows"]:
            if (r["from"], r["to"]) not in pairs:
                pairs.append((r["from"], r["to"]))
        for a, b in pairs:
            rows = [{"q": r["question"], "real": r["real_change"], "raw": r["sim_change"],
                     "lay": lay[(a, b, r["question"])]["sim_change"] if (a, b, r["question"]) in lay else None}
                    for r in series["rows"] if (r["from"], r["to"]) == (a, b)]
            cases.append({"id": f"{a}>{b}", "group": "2026 年逐月", "label": f"{int(a[5:])} 月 → {int(b[5:])} 月", "span": f"{a} → {b}",
                          "rows": rows, "no_event": False})
    return {"sub": [{"key": k, "name": n} for k, n in SUBINDEX], "cases": cases}


# ---------- 當下狀態 ----------

# 測量的白話說明：(題目在問什麼, 數字往上代表, 數字往下代表, 單位)；單位為「級」的是 1–5 或 1–10 的選項序號
PLAIN_MEASURE = {
    "be_risk_gain": ("有賺頭的賭局：穩拿一筆，還是賭一把拿更多", "更敢賭", "更保守", "級"),
    "be_loss_aversion_mixed": ("輸贏金額一樣大的賭局（各 50%），接不接受", "更願意接受", "更不願意接受", "個百分點"),
    "be_present_bias_now": ("現在拿 vs 晚一點拿更多：要多少錢才肯等（現在）", "更有耐心", "更沒耐心", "級"),
    "be_present_bias_future": ("兩個時間點都在未來：要多少錢才肯等", "更有耐心", "更沒耐心", "級"),
    "be_risk_loss": ("可能賠錢的賭局：認賠一筆，還是賭一把", "更願意賭一把", "更願意認賠", "級"),
    "be_endowment_wtp": ("最多願意花多少錢，消除一個風險", "願付更多", "願付更少", "級"),
    "be_endowment_wta": ("至少要多少報酬，才肯承擔一個風險", "要求更多", "要求更少", "級"),
    "be_anchor_africa_low": ("先看到小數字，再估非洲有幾個國家", "估得更大", "估得更小（被小數字拉走）", "級"),
    "be_anchor_africa_high": ("先看到大數字，再估非洲有幾個國家", "估得更大（被大數字拉走）", "估得更小", "級"),
    "be_framing_gain": ("同一個方案說成「救活 200 人」，選確定方案的機率", "更多人選確定方案", "更少人選確定方案", "個百分點"),
    "be_framing_loss": ("同一個方案說成「死掉 400 人」，選確定方案的機率", "更多人選確定方案", "更少人選確定方案", "個百分點"),
    "be_baserate_30_engineers": ("看完描述後，猜這個人是工程師的機率（團體裡 30 位工程師）", "猜得更高", "猜得更低", "級"),
    "be_baserate_70_engineers": ("看完描述後，猜這個人是工程師的機率（團體裡 70 位工程師）", "猜得更高", "猜得更低", "級"),
}


def states_data(boundary: dict[str, Any]) -> dict[str, Any]:
    """邊界測試資料 → 白話版：每個狀態一份清單，每個測量有 AI 的變化與人類預期（有的話）。"""
    measures = []
    for m in boundary["measures"]:
        what, up, down, unit = PLAIN_MEASURE.get(m["id"], (m["label"], "往上", "往下", "個百分點" if m["scale"] >= 100 else "級"))
        measures.append({
            "id": m["id"], "what": what, "up": up, "down": down, "unit": unit, "scale": m["scale"], "control": m["control"],
            "cells": m["cells"], "expect": m["expect"],
        })
    return {"states": boundary["states"], "measures": measures}


# ---------- 準確度承諾 ----------

# 領域 → 題目大類（和 scripts/experiments/accuracy_promise.py 的 GROUPS 一致）
PROMISE_GROUP = {
    "economy": "金融", "savings": "金融", "insurance": "金融", "investing": "金融", "other": "金融",
    "life": "生活與社會", "work": "生活與社會", "health": "生活與社會", "transport": "生活與社會", "digital": "生活與社會",
    "politics": "政治",
}
PROMISE_ORDER = ["金融", "生活與社會", "政治", "全部"]
PROMISE_LEVELS = (50, 80, 90)


def option_errors(indicators: list[dict[str, Any]]) -> dict[str, list[float]]:
    """每個選項的誤差 |模擬 − 真實|（百分點），依題目大類分；做法同 accuracy_promise.option_errors（二選一只算一次）。"""
    out: dict[str, list[float]] = {g: [] for g in PROMISE_ORDER}
    for ind in indicators:
        g = PROMISE_GROUP.get(ind["domain"], "其他")
        for q in ind["questions"]:
            if not q["primary"]:
                continue
            total = next((x for x in q["groups"] if x["type"] == "全體"), None)
            if total is None:
                continue
            pairs = [(r, s) for r, s in zip(total["real"], total["sim"]) if r is not None and s is not None]
            if len(q["options"]) == 2:
                pairs = pairs[:1]
            for r, s in pairs:
                out["全部"].append(abs(s - r))
                if g in out:
                    out[g].append(abs(s - r))
    return {g: sorted(round(float(e), 2) for e in v) for g, v in out.items()}


def _group_coverage(conf: dict[str, Any], group: str, level: int) -> dict[str, Any] | None:
    """留一驗證的實際覆蓋率：全部 → 依大類校準的整體數字；單一大類 → 該大類各題組家族依選項數加權，
    沒有（政治只有 2 個家族，依大類校準不夠樣本）就用不分類校準的同一組家族。"""
    for key, basis in ((f"by_group_{level}", "依大類校準"), (f"pooled_{level}", "不分類校準")):
        block = conf.get(key)
        if not block:
            continue
        if group == "全部":
            if basis == "依大類校準" and block.get("coverage") is not None:
                return {"coverage": block["coverage"], "options": block["options"], "families": len(block["per_family"]), "basis": basis}
            continue
        fams = [f for f in block["per_family"].values() if f["group"] == group]
        if fams:
            n = sum(f["options"] for f in fams)
            return {"coverage": sum(f["coverage"] * f["options"] for f in fams) / n, "options": n, "families": len(fams), "basis": basis}
    return None


def promise_data(indicators: list[dict[str, Any]], ap: dict[str, Any] | None) -> dict[str, Any] | None:
    """準確度承諾 widget：每個大類的選項誤差分布、各承諾程度的誤差範圍（accuracy_promise.json 的分位數）與留一驗證覆蓋率。"""
    if not ap:
        return None
    errs = option_errors(indicators)
    groups = []
    for g in PROMISE_ORDER:
        qs = ap["quantiles"].get(g)
        if not qs:
            continue
        groups.append({
            "name": g, "options": qs["options"], "mean": qs["mean"], "errs": errs.get(g, []),
            "x": {str(lv): qs[f"q{lv}"] for lv in PROMISE_LEVELS},
            "cov": {str(lv): _group_coverage(ap["conformal"], g, lv) for lv in PROMISE_LEVELS},
        })
    return {"levels": list(PROMISE_LEVELS), "groups": groups}


# ---------- 關鍵數字 ----------

EVENT_ROUNDS = 6  # 事件反應：docs/stage4-events.md 的五輪加生活經驗層（docs/lived-experience.md），都沒達到事先訂的標準


def keynums_data(n_ind: int, points: list[dict[str, Any]], ap: dict[str, Any] | None, validity: list[dict[str, Any]] | None) -> dict[str, Any]:
    """頁首的關鍵數字磚：驗證題組數與平均差、九成誤差範圍與實際覆蓋、年齡差異、事件反應。缺資料的磚留 None（前端略過）。"""
    out: dict[str, Any] = {"validated": {"n_ind": n_ind, "points": len(points),
                                         "mae": sum(abs(p["s"] - p["r"]) for p in points) / len(points) if points else None},
                           "events": {"rounds": EVENT_ROUNDS, "passed": 0}}
    if ap:
        out["promise"] = {"q90": ap["quantiles"]["全部"]["q90"], "coverage": ap["conformal"]["by_group_90"]["coverage"],
                          "options": ap["conformal"]["by_group_90"]["options"]}
    age = next((v for v in validity or [] if v.get("group_type") == "age"), None)
    if age:
        out["age"] = {"beats_flat": age["beats_flat"], "indicators": age["indicators"], "verdict": age.get("verdict")}
    return out


def esc(s: str) -> str:
    return html.escape(s, quote=True)

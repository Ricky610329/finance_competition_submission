"""由 Twin-2K-500 重建 be_* 行為經濟學現象指標與 phenomena.yaml。

用法：uv run python data/indicators/phenomena_build.py
輸入：data/raw/twin2k500/question_catalog_and_human_response_csv/{wave1_3,wave4}_response.csv（數值編碼）
輸出：data/indicators/be_*/{spec.yaml,targets.csv}、data/indicators/phenomena.yaml
驗證另見 scripts/validate_phenomena.py（獨立重算效果值）；本檔只負責生成。
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "twin2k500" / "question_catalog_and_human_response_csv"
OUT = ROOT / "data" / "indicators"
W13 = pd.read_csv(RAW / "wave1_3_response.csv", low_memory=False)
W4 = pd.read_csv(RAW / "wave4_response.csv", low_memory=False)

SOURCE = {
    "organization": "Twin-2K-500（Toubia, Gui, Peng, Merlau, Li & Chen, 2025；Columbia Business School）",
    "url": "https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500",
    "document": "arXiv:2505.17479 Twin-2K-500: A dataset for building digital twins of over 2,000 people based on their answers to over 500 questions",
    "license": "cc-by-4.0（CC BY 4.0，引用須註明 Toubia et al. 2025, Twin-2K-500）",
    "retrieved": "2026-11-07",
}
FIELDWORK = (
    "Qualtrics 線上問卷，共 4 波（2025-01-29 至 2025-03-06）；本指標使用波 1-3 作答（wave1_3_response.csv）；"
    "受訪者被隨機分派至一個條件，每人只看到該實驗的其中一個版本。"
)
FIELDWORK_WITHIN = (
    "Qualtrics 線上問卷，共 4 波（2025-01-29 至 2025-03-06）；本指標使用波 1-3 作答（wave1_3_response.csv）；"
    "此題全體 2,058 人都作答（受試者內設計，非隨機分派條件）。"
)
NT = "匯率 1 美元 = 新台幣 30 元（名目換算、未做購買力調整），金額比例與結構不變。"


# ------------------------------------------------------------------ helpers
def dist_codes(series: pd.Series, n_opts: int) -> tuple[list[int], int]:
    s = series.dropna().astype(int)
    return [int((s == i).sum()) for i in range(1, n_opts + 1)], len(s)


def to_pct(counts: list[int]) -> list[float]:
    """百分比取小數 2 位，進位誤差補到最大格，使總和恰為 100.00。"""
    total = sum(counts)
    pct = [round(100.0 * c / total, 2) for c in counts]
    big = max(range(len(pct)), key=lambda i: pct[i])
    pct[big] = round(pct[big] + round(100.0 - sum(pct), 2), 2)
    return pct


def bin_counts(values: pd.Series, edges: list[float]) -> tuple[list[int], int]:
    """edges 為各 bin 上界（含）；最後一格開放上界。"""
    v = values.dropna().astype(float)
    idx = pd.cut(v, bins=[-float("inf")] + list(edges) + [float("inf")], labels=False)
    return [int((idx == i).sum()) for i in range(len(edges) + 1)], len(v)


def switch_index(df: pd.DataFrame, prefix: str, code: int) -> pd.Series:
    """多重價格表：第一個轉換列（0 起算；=列數表示從未轉換）＝列數 − 選了 code 的列數（假設單調）。"""
    cols = sorted([c for c in df.columns if c.startswith(prefix + "_")], key=lambda c: int(c.split("_")[1]))
    return len(cols) - (df[cols] == code).sum(axis=1)


def grid_bins(idx: pd.Series, groups: list[list[int]]) -> tuple[list[int], int]:
    counts = [int(idx.isin(g).sum()) for g in groups]
    assert sum(counts) == len(idx), (sum(counts), len(idx))
    return counts, len(idx)


def build_all(W: pd.DataFrame) -> dict[str, dict]:
    """依資料表 W 生成全部指標（回傳 id → {spec, rows, n}）。W4 缺少受試者內矩陣題時自動略過。"""
    indicators: dict[str, dict] = {}

    def mk(col, n_opts):
        return dist_codes(W[col], n_opts)

    def add(iid, title, fieldwork, questions, notes):
        qs, rows, n = [], [], None
        for q in questions:
            pct = to_pct(q["counts"])
            n = sum(q["counts"])
            qs.append(
                {
                    "key": q["key"],
                    "text": q["text"],
                    "wording": "translated",
                    "options": q["options"],
                    "dont_know": [],
                    "ordinal": q.get("ordinal", False),
                    **({"primary": False} if q.get("primary") is False else {}),
                }
            )
            rows += [("total", "總計", q["key"], o, p) for o, p in zip(q["options"], pct)]
        indicators[iid] = {
            "spec": {
                "id": iid,
                "title": title,
                "domain": "behavioral_econ",
                "source": SOURCE,
                "survey": {
                    "mode": "web",
                    "population": "美國成年人（Twin-2K-500 樣本）",
                    "age_min": 18,
                    "period": "2025",
                    "fieldwork": fieldwork,
                    "n": n,
                    "weighted": False,
                    "population_filter": {},
                },
                "questions": qs,
                "groups": {},
                "notes": notes,
            },
            "rows": rows,
            "n": n,
        }

    # ---------------------------------------------------------- 1. Framing (Asian disease)
    orig6 = "選項（原文，6 點量表）：I strongly favor program A / I favor program A / I slightly favor program A / I slightly favor program B / I favor program B / I strongly favor program B。"
    frame_en = {
        "gain": "Imagine that the U.S. is preparing for the outbreak of an unusual disease, which is expected to kill 600 people. Two alternative programs to combat the disease have been proposed. Assume that the exact scientific estimate of the consequences of the programs are as follows: If Program A is adopted, 200 people will be saved. If Program B is adopted, there is 1/3 probability that 600 people will be saved, and 2/3 probability that no people will be saved. Which of the two programs would you favor?",
        "loss": "Imagine that the U.S. is preparing for the outbreak of an unusual disease, which is expected to kill 600 people. Two alternative programs to combat the disease have been proposed. Assume that the exact scientific estimate of the consequences of the programs are as follows: If Program A is adopted, 400 people will die. If Program B is adopted, there is 1/3 probability that nobody people will die, and 2/3 probability that 600 people be die. Which of the two programs would you favor?",
    }
    frame_zh = "想像台灣正準備因應一種罕見疾病的爆發，預計將造成600人死亡。目前提出了兩種對抗疾病的方案，並假設這兩個方案後果的科學估計如下：{body}請問您傾向支持哪一個方案？"
    for cond, col, body in [
        ("gain", "QID157", "若採用方案A，將有200人獲救。若採用方案B，有1/3的機率600人全部獲救，2/3的機率無人獲救。"),
        ("loss", "QID158", "若採用方案A，將有400人死亡。若採用方案B，有1/3的機率無人死亡，2/3的機率600人全部死亡。"),
    ]:
        c6, _ = mk(col, 6)
        c = [sum(c6[:3]), sum(c6[3:])]
        add(
            f"be_framing_{cond}",
            f"框架效應（亞洲疾病問題）：{'獲救' if cond == 'gain' else '死亡'}框架",
            FIELDWORK,
            [{"key": "choice", "text": frame_zh.format(body=body), "options": ["方案A", "方案B"], "ordinal": False, "counts": c}],
            f"Twin-2K-500 題目 {col}（Disease - {cond}），同一人只看到 gain 或 loss 其中一版。原文（英文，逐字）：{frame_en[cond]} {orig6} "
            f"人類原題為 6 點傾向量表，這裡依方向合併為二選一（傾向A＝強烈／一般／稍微傾向方案A三格合計；傾向B同理），與 Tversky & Kahneman (1981) 的二選一格式一致；"
            f"6 點原始人數（A強→B強）：{'、'.join(str(x) for x in c6)}。"
            "翻譯時把『the U.S.』在地化為『台灣』；方案A在兩個框架下皆為確定方案（獲救200人＝死亡400人）。",
        )

    # ---------------------------------------------------------- 2. Outcome bias
    out7 = [
        "錯誤，是非常糟糕的決定",
        "錯誤，整體而言",
        "錯誤，但不算不合理",
        "這個決定與相反的決定同樣好",
        "正確，但相反的決定也說得通",
        "正確，整體而言",
        "明確正確，是極佳的決定",
    ]
    out_orig = "選項（原文）：Incorrect, a very bad decision / Incorrect, all things considered / Incorrect, but not unreasonable / The decision and its opposite are equally good / Correct, but the opposite would be reasonable too / Correct, all things considered / Clearly correct, an excellent decision。"
    out_en = {
        "success": "A 55-year-old man had a heart condition. He had to stop working because of chest pain. He enjoyed his work and did not want to stop. His pain also interfered with other things, such as travel and recreation. A type of bypass operation would relieve his pain and increase his life expectancy from age 65 to age 70. However, 8% of the people who have this operation die from the operation itself. His physician decided to go ahead with the operation. The operation succeeded. Evaluate the physician's decision to go ahead with the operation.",
        "failure": "A 55-year-old man had a heart condition. He had to stop working because of chest pain. He enjoyed his work and did not want to stop. His pain also interfered with other things, such as travel and recreation. A type of bypass operation would relieve his pain and increase his life expectancy from age 65 to age 75. However, 2% of the people who have this operation die from the operation itself. His physician decided to go ahead with the operation. The operation did not succeed and the patient died. Evaluate the physician's decision to go ahead with the operation.",
    }
    out_zh = (
        "一位55歲的男性患有心臟疾病，因為胸痛不得不停止工作。他很喜歡自己的工作，不想停下來；疼痛也妨礙了旅行、休閒等其他活動。"
        "有一種心臟繞道手術可以緩解他的疼痛，並將他的預期壽命從65歲延長到{age}歲。然而，接受這種手術的人當中有{risk}%會死於手術本身。"
        "他的醫師決定進行這項手術，{result}請評價醫師決定進行手術的這個決定。"
    )
    for cond, col, age, risk, result in [
        ("success", "QID161", 70, 8, "手術成功了。"),
        ("failure", "QID162", 75, 2, "手術沒有成功，病人死亡。"),
    ]:
        c, _ = mk(col, 7)
        add(
            f"be_outcome_{cond}",
            f"結果偏誤（心臟手術決策評價）：手術{'成功' if cond == 'success' else '失敗'}",
            FIELDWORK,
            [{"key": "evaluation", "text": out_zh.format(age=age, risk=risk, result=result), "options": out7, "ordinal": True, "counts": c}],
            f"Twin-2K-500 題目 {col}（Outcome bias - {cond}），同一人只看到 success 或 failure 其中一版。原文（英文，逐字）：{out_en[cond]} {out_orig} "
            "注意：兩版的醫療參數本身不同（成功版：壽命延至70歲、手術死亡率8%；失敗版：延至75歲、死亡率2%），"
            "因此失敗版的事前決策客觀上較為有利，結果偏誤的方向性檢驗偏保守。",
        )

    # ---------------------------------------------------------- 3. Anchoring
    af_bins = ["15個以下", "16–30個", "31–45個", "46–55個", "56個以上"]
    af_edges = [15, 30, 45, 55]
    rw_bins = ["120英呎以下", "121–250英呎", "251–400英呎", "401–750英呎", "751英呎以上"]
    rw_edges = [120, 250, 400, 750]
    for cond, cmp_col, est_col, anchor in [("high", "QID165", "QID166_TEXT", 65), ("low", "QID163", "QID164_TEXT", 12)]:
        cc, _ = mk(cmp_col, 2)
        ec, _ = bin_counts(W[est_col], af_edges)
        add(
            f"be_anchor_africa_{cond}",
            f"錨定效應（聯合國非洲國家數）：{'高' if cond == 'high' else '低'}錨（{anchor}）",
            FIELDWORK,
            [
                {"key": "anchor_compare", "text": f"您認為聯合國裡的非洲國家，是多於還是少於{anchor}個？", "options": ["多於", "少於"], "ordinal": False, "primary": False, "counts": cc},
                {"key": "estimate", "text": "您認為聯合國裡有多少個非洲國家？（請填入一個數字；人類答案已依下列範圍分組）", "options": af_bins, "ordinal": True, "counts": ec},
            ],
            f"Twin-2K-500 題目 {cmp_col}（比較判斷）與 {est_col}（數字估計），Anchoring - African countries {cond}；同一人只看到高錨或低錨其中一版。"
            f"原文（英文，逐字）：『Do you think there are more or fewer than {anchor} African countries in the United Nations?』（選項 more／fewer）；"
            "『How many African countries do you think are in the United Nations?』（數字輸入）。"
            "離散化：數字估計依兩個錨定條件合併後的分位數（20／40／60／80 百分位＝14／27／43／52）取自然整數邊界 15／30／45／55 分為 5 組，"
            "兩條件使用相同分組；人類答案含極端值（最大 5000）一併歸入最高組。事實值為 54 個。anchor_compare 為輔助題（primary: false）。",
        )
    for cond, cmp_col, est_col, anchor, anc_m in [("high", "QID169", "QID170_TEXT", 1000, 305), ("low", "QID167", "QID168_TEXT", 85, 26)]:
        cc, _ = mk(cmp_col, 2)
        ec, _ = bin_counts(W[est_col], rw_edges)
        add(
            f"be_anchor_redwood_{cond}",
            f"錨定效應（最高紅杉樹高度）：{'高' if cond == 'high' else '低'}錨（{anchor}英呎）",
            FIELDWORK,
            [
                {"key": "anchor_compare", "text": f"世界上最高的紅杉樹，是高於還是低於{anchor}英呎（約{anc_m}公尺）？", "options": ["高於", "低於"], "ordinal": False, "primary": False, "counts": cc},
                {"key": "estimate", "text": "您認為世界上最高的紅杉樹有多高？請填入英呎數（1英呎約0.3公尺；人類答案已依下列範圍分組）。", "options": rw_bins, "ordinal": True, "counts": ec},
            ],
            f"Twin-2K-500 題目 {cmp_col}（比較判斷）與 {est_col}（數字估計），Anchoring - redwood {cond}；同一人只看到高錨或低錨其中一版。"
            f"原文（英文，逐字）：『Is the tallest redwood tree in the world more or less than {anchor} feet tall?』（選項 more／less）；"
            "『How tall do you think the tallest redwood tree in the world is? Enter a number of feet.』。"
            "單位保留英呎並加註公尺（錨點若換成公尺會變成不自然的數字）。"
            "離散化：數字估計依兩個條件合併後的分位數（20／40／60／80 百分位＝120／250／370／750）取自然整數邊界 120／250／400／750 分為 5 組，兩條件使用相同分組。"
            "事實值約 380 英呎（約 116 公尺）。anchor_compare 為輔助題（primary: false）。",
        )

    # ---------------------------------------------------------- 4. Sunk cost (coffee)
    sc_bins = ["0–5杯", "6–10杯", "11–15杯", "16–19杯", "20杯"]
    sc_edges = [5, 10, 15, 19]
    sc_en = {
        "no": "Imagine that Coffee Connection sells coffee for $1.50 per cup. Java Coffee, a competitor, sells coffee for just $2.00 per cup. Although the Coffee Connection store is ten minutes away by car, Java Coffee is only about 1/2 block from your apartment. Assuming that you only buy coffee from these two places and that you like the coffee sold in both places the same, how many of your next 20 coffee purchases would be from Java Coffee? Enter a number between 0 and 20.",
        "yes": "Imagine that you just paid $50 for a Coffee Connection discount card that allows you to buy coffee for 50% off the regular price of $3.00 (i.e., you pay $1.50). Soon after you purchased the Coffee Connection discount card, Java Coffee, a competitor, opened a new store that sells coffee for just $2.00 per cup. Although the Coffee Connection store is ten minutes away by car, Java Coffee is only about 1/2 block from your apartment. Assuming that you only buy coffee from these two places and that you like the coffee sold in both places the same, how many of your next 20 coffee purchases would be from Java Coffee? Enter a number between 0 and 20.",
    }
    sc_tail = (
        "雖然Coffee Connection的店開車要10分鐘，但Java Coffee就在您住處旁邊約半個街區。假設您只會向這兩家店買咖啡，而且您覺得兩家的咖啡一樣好喝，"
        "請問您接下來買的20杯咖啡中，會有幾杯向Java Coffee購買？（請填0到20之間的數字；人類答案已依下列範圍分組）"
    )
    sc_zh = {
        "no": "假設Coffee Connection一杯咖啡賣45元，它的競爭對手Java Coffee一杯咖啡只賣60元。" + sc_tail,
        "yes": "假設您剛花了1,500元買了一張Coffee Connection的折扣卡，可以用正常價格90元的五折（也就是45元）買咖啡。買了折扣卡不久之後，競爭對手Java Coffee開了一家新店，一杯咖啡只賣60元。" + sc_tail,
    }
    for cond, col, suffix in [("no", "QID181_TEXT", "no_prepay"), ("yes", "QID182_TEXT", "prepaid")]:
        ec, _ = bin_counts(W[col], sc_edges)
        add(
            f"be_sunk_cost_{suffix}",
            f"沉沒成本（咖啡折扣卡）：{'未預付折扣卡（對照）' if cond == 'no' else '已預付折扣卡（沉沒成本）'}",
            FIELDWORK,
            [{"key": "java_purchases", "text": sc_zh[cond], "options": sc_bins, "ordinal": True, "counts": ec}],
            f"Twin-2K-500 題目 {col}（Sunk cost - {cond}），同一人只看到其中一版。原文（英文，逐字）：{sc_en[cond]} "
            f"金額換算：{NT}（咖啡 $1.50→45元、$2.00→60元、$3.00→90元、折扣卡 $50→1,500元）。"
            "離散化：杯數（0–20）依兩條件合併分位數（約 10／20／40／60／80 百分位＝3／5／10／15／20）取自然邊界 5／10／15／19 分為 5 組，兩條件相同；20 杯為單點大量堆積。"
            "沉沒成本預測：已預付折扣卡者向Java Coffee買的杯數較少。",
        )

    # ---------------------------------------------------------- 5. Absolute vs relative saving
    for cond, col, item, cls, price, other, usd in [
        ("calculator", "QID183", "計算機", "台", 900, 600, ("30", "20")),
        ("jacket", "QID184", "外套", "件", 7500, 7200, ("250", "240")),
    ]:
        c, _ = mk(col, 2)
        en_item = "calculator" if cond == "calculator" else "jacket"
        add(
            f"be_abs_rel_{cond}",
            f"絕對 vs 相對節省（省300元）：{item}（{price:,}元→{other:,}元）",
            FIELDWORK,
            [
                {
                    "key": "drive",
                    "text": f"假設您要買一{cls}{price:,}元的{item}。店員告訴您，您想買的這{cls}{item}在開車10分鐘遠的另一家分店特價{other:,}元。請問您會開車去另一家店買嗎？",
                    "options": ["會", "不會"],
                    "ordinal": False,
                    "counts": c,
                }
            ],
            f"Twin-2K-500 題目 {col}（Absolute vs. relative - {cond}），同一人只看到計算機或外套其中一版。原文（英文，逐字）："
            f"Imagine that you go to purchase a {en_item} for ${usd[0]}. The {en_item} salesperson informs you that the {en_item} you wish to buy is on sale for ${usd[1]} at the other branch of the store which is ten minutes away by car. Would you drive to the other store? 選項 Yes／No。"
            f"金額換算：{NT}（${usd[0]}→{price:,}、${usd[1]}→{other:,}；兩版皆省300元）。"
            "標準預測：絕對節省額相同（皆省300元），願意前往的比例應相同；實際上相對節省（占價格比例）較大的計算機版願意前往者較多。",
        )

    # ---------------------------------------------------------- 6. WTA / WTP (Thaler)
    price10 = ["300元", "3,000元", "3萬元", "30萬元", "150萬元", "300萬元", "750萬元", "1,500萬元", "3,000萬元", "1.5億元以上"]
    price_orig = "選項（原文）：$10 / $100 / $1,000 / $10,000 / $50,000 / $100,000 / $250,000 / $500,000 / $1,000,000 / $5,000,000 or more。換算（×30）：300 / 3,000 / 30,000 / 300,000 / 1,500,000 / 3,000,000 / 7,500,000 / 15,000,000 / 30,000,000 / 150,000,000 以上。"
    wtx = {
        "endowment_wtp": (
            "QID189",
            "WTP 確定情境（消除千分之一感染風險）",
            "想像您上週去看電影時，不慎接觸到一種罕見的致命病毒。實際感染的機率是千分之一，而一旦發病就沒有已知的治療方法。另一方面，您可以立即接受一劑能阻止發病的注射。可惜這種注射的數量非常稀少，只賣給出價最高的人。請問您最高願意付多少錢購買這劑注射？［若有需要，您可以取得長期、低利率的貸款。］",
            "Imagine that when you went to the movies last week, you were inadvertently exposed to a rare and fatal virus. The possibility of actually contracting the disease is 1 in 1,000, but once you have the illness there is no known cure. On the other hand, you can, readily and now, be given an injection that stops the development of the illness. Unfortunately, these injections are only available in very small quantities and are sold to the highest bidder. What is the highest price you would be prepared to pay for such an injection? [You can get a long-term, low-interest loan if needed.]:",
        ),
        "endowment_wta": (
            "QID190",
            "WTA 確定情境（接受千分之一感染風險的最低報酬）",
            "想像醫學院的研究人員正在針對一種罕見致命病毒的疫苗進行實驗室試驗。接種這種疫苗而實際感染該疾病的機率是千分之一，而一旦發病就沒有已知的治療方法。研究人員正在招募志願受試者。請問您至少要拿到多少報酬，才願意參加這項實驗？",
            "Imagine that a group of research scientists in the School of Medicine are running a laboratory experiment on a vaccine for a rare and fatal virus. The possibility of actually contracting the disease from the vaccine is 1 in 1,000, but once you have the disease there is no known cure. The scientists are seeking volunteers to test the vaccine on. What is the lowest amount that you would have to be paid before you would take part in this experiment?",
        ),
        "certainty_wtp_partial": (
            "QID191",
            "WTP 非確定情境（千分之四降到千分之三）",
            "想像您上週去看電影時，不慎接觸到一種罕見的致命病毒。實際感染的機率是千分之四，而一旦發病就沒有已知的治療方法。另一方面，您可以立即接受一劑注射，把感染的機率降到千分之三。可惜這種注射的數量非常稀少，只賣給出價最高的人。請問您最高願意付多少錢購買這劑注射？",
            "Imagine that when you went to the movies last week, you were inadvertently exposed to a rare and fatal virus. The possibility of actually contracting the disease is 4 in 1,000, but once you have the illness there is no known cure. On the other hand, you can, readily and now, be given an injection that reduces the possibility of contracting the disease to 3 in 1,000. Unfortunately, these injections are only available in very small quantities and are sold to the highest bidder. What is the highest price you would be prepared to pay for such an injection?",
        ),
    }
    for iid, (col, ttl, zh, en) in wtx.items():
        c, _ = mk(col, 10)
        add(
            f"be_{iid}",
            f"Thaler 疾病風險 WTA/WTP：{ttl}",
            FIELDWORK,
            [{"key": "price", "text": zh, "options": price10, "ordinal": True, "counts": c}],
            f"Twin-2K-500 題目 {col}（WTA/WTP Thaler），2,058 人被隨機分成三組（WTP 確定 n=712、WTA 確定 n=673、WTP 非確定 n=673），每人只看一題。原文（英文，逐字）：{en} {price_orig} "
            f"金額換算：{NT}原題選項本身即為 10 個離散金額（非連續作答），故保留 10 個有序選項而非重新分成 4–6 組；金額極大處反映的是假設性、不受預算限制的作答。",
        )

    # ---------------------------------------------------------- 7. Allais
    allais = {
        1: ("QID192", "選項A：確定得到3,000萬元。選項B：89%的機率得到3,000萬元、10%的機率得到1.5億元、1%的機率什麼都沒有。",
            "One million dollars for sure / 89% probability of one million dollars 10% probablity of five miillion dollars 1% probability of nothing"),
        2: ("QID193", "選項A：11%的機率得到3,000萬元、89%的機率什麼都沒有。選項B：10%的機率得到1.5億元、90%的機率什麼都沒有。",
            "11% probability of one million dollars 89% probability of nothing / 10% probablity of five miillion dollars 90% probability of nothing"),
    }
    for form, (col, body, orig) in allais.items():
        c, _ = mk(col, 2)
        add(
            f"be_allais_form{form}",
            f"Allais 悖論：第{form}式",
            FIELDWORK,
            [{"key": "choice", "text": f"請在下列兩個選項中擇一（假設性情境）。{body}請問您選哪一個？", "options": ["選項A", "選項B"], "ordinal": False, "counts": c}],
            f"Twin-2K-500 題目 {col}（Allais Form {form}），同一人只看到第1式或第2式其中一式（Form 1 n=1051、Form 2 n=1007，組間設計）。"
            f"原文（英文，逐字，含原拼字錯誤）：『Choose between:』選項：{orig}（依序為選項A／選項B）。金額換算：{NT}（100萬美元→3,000萬元、500萬美元→1.5億元）。"
            "選項A在兩式都是『較安全』的選項（第1式為確定給付、第2式為較高機率的較小獎金）。預期效用理論：選第1式A者在第2式也應選A（兩式只差共同結果 89% 的 100 萬 vs 0）；"
            "實際上多數人在第1式選A、在第2式卻選B，構成 Allais 共同結果效應。以兩式選A占比之差衡量（組間）。",
        )

    # ---------------------------------------------------------- 8. Base rate
    br_bins = ["30%以下", "31–60%", "61–70%", "71–80%", "81%以上"]
    br_edges = [30, 60, 70, 80]
    br_desc = "傑克今年45歲，已婚，有四個孩子。他通常保守、謹慎且有企圖心。他對政治和社會議題毫無興趣，空閒時間大多花在許多嗜好上，包括家中木工、帆船和數學謎題。"
    br_en_desc = "Jack is a 45-year-old man. He is married and has four children. He is generally conservative, careful, and ambitious. He shows no interest in political and social issues and spends most of his free time on his many hobbies which include home carpentry, sailing, and mathematical puzzles."
    for cond, col, ne, nl in [("30_engineers", "QID154", 30, 70), ("70_engineers", "QID156", 70, 30)]:
        ec, _ = bin_counts(W[col], br_edges)
        add(
            f"be_baserate_{cond}",
            f"基率忽略（工程師／律師）：樣本中{ne}位工程師、{nl}位律師",
            FIELDWORK,
            [
                {
                    "key": "probability",
                    "text": f"一個心理學家小組對{ne}位工程師與{nl}位律師進行了訪談並施測人格測驗，這些人在各自領域都很成功。根據這些資訊，小組為這{ne}位工程師與{nl}位律師各寫了一段簡短描述。"
                    f"下面是從這100份描述中隨機抽出的一份：{br_desc}傑克是這100人樣本中那{ne}位工程師之一的機率是＿＿％。請以0到100的數字表示這個機率。（人類答案已依下列範圍分組）",
                    "options": br_bins,
                    "ordinal": True,
                    "counts": ec,
                }
            ],
            f"Twin-2K-500 題目 {col}（Base-rate {ne} engineers），同一人只看到 30 或 70 位工程師其中一版。原文（英文，逐字）："
            f"A panel of psychologist have interviewed and administered personality tests to {ne} engineers and {nl} lawyers, all successful in their respective fields. On the basis of this information, thumbnail descriptions of the {ne} engineers and {nl} lawyers have been written. "
            f"Below is one description, chosen at random from the 100 available descriptions. {br_en_desc} The probability that Jack is one of the {ne} engineers in the sample of 100 is ___%. Please indicate the probability on a scale from 0 to 100. "
            "離散化：機率估計依兩條件合併分位數（20／40／60／80 百分位＝30／60／70／80）取邊界 30／60／70／80 分為 5 組，兩條件相同（30% 與 70% 為大量單點堆積）。"
            "基率忽略的檢驗：基率從30%變為70%應使機率估計大幅上升（貝氏）；基率忽略者兩版差距偏小。",
        )

    # ---------------------------------------------------------- 9. Linda
    lin6 = ["極不可能", "非常不可能", "有些可能", "頗為可能", "非常可能", "極為可能"]
    lin_orig = "量表（原文）：Extremely improbable / Very improbable / Somewhat probable / Moderately probable / Very probable / Extremely probable（原量表沒有『somewhat improbable』，中文照原順序保留）。"
    lin_ctx_zh = "琳達31歲，單身，直言不諱，非常聰明。她主修哲學。學生時代，她非常關心歧視與社會正義議題，也參加過反核示威。請評估下列敘述的可能性："
    lin_ctx_en = "Linda is 31 years old, single, outspoken, and very bright. She majored in philosophy. As a student, she was deeply concerned with issues of discrimination and social justice, and also participated in anti-nuclear demonstrations. Please complete the statements below."
    for cond, prefix, third_zh, third_en in [
        ("single", "QID159", "琳達是銀行行員", "It is ___ that Linda is a bank teller"),
        ("conjunction", "QID160", "琳達是銀行行員，而且積極參與女性主義運動", "It is ___ that Linda is a bank teller and is active in the feminist movement"),
    ]:
        qs = []
        for key, sub, zh, primary in [
            ("teacher", 1, "琳達是國小老師", False),
            ("bookstore_yoga", 2, "琳達在書店工作並且上瑜伽課", False),
            ("bank_teller", 3, third_zh, True),
        ]:
            c, _ = mk(f"{prefix}_{sub}", 6)
            q = {"key": key, "text": f"{lin_ctx_zh}{zh}，這件事的可能性：", "options": lin6, "ordinal": True, "counts": c}
            if not primary:
                q["primary"] = False
            qs.append(q)
        add(
            f"be_linda_{cond}",
            f"合取謬誤（Linda）：{'單一事件版（銀行行員）' if cond == 'single' else '合取版（銀行行員且女性主義者）'}",
            FIELDWORK,
            qs,
            f"Twin-2K-500 題目 {prefix}_1~3（Linda - {'no conjunction' if cond == 'single' else 'conjunction'}），同一人只看到單一事件版或合取版其中一版。"
            f"原文（英文，逐字）：{lin_ctx_en} 三個句子：『It is ___ that Linda is a teacher in an elementary school』、『It is ___ that Linda works in a bookstore and takes Yoga classes』、『{third_en}』。{lin_orig} "
            "效果題為第三句（key=bank_teller）；前兩句為填充題（primary: false）。『銀行行員』採台灣用語（bank teller）。"
            "合取謬誤：合取版的可能性評分不應高於單一事件版（P(A∧B)≤P(A)），實際上高於者即為謬誤（此處為組間比較）。",
        )

    if "QID279_1" not in W.columns:  # wave 4 沒有受試者內的矩陣題
        return indicators

    # ---------------------------------------------------------- 10. Mental accounting / hedonic editing
    he = {
        "segregate_gains": ("QID149", "心理帳戶（享樂編輯）：分開的獲利比單一獲利更開心",
            "甲拿到了與職棒總冠軍賽有關的彩券，他在其中一張彩券中獎1,500元，在另一張彩券中獎750元。乙拿到的是一張獎金較大的單一總冠軍賽彩券，他中獎2,250元。請問誰比較開心？",
            "Person A was given tickets to lotteries involving the World Series. They won $50 in one lottery and $25 in the other. Person B was given a ticket to a single, larger World Series lottery. They won $75. Who was happier?",
            "$50→1,500、$25→750、$75→2,250。同總額下『分開的獲利』（甲）預期較開心。預測：選甲 > 50%。"),
        "integrate_losses": ("QID150", "心理帳戶（享樂編輯）：分開的損失比單一損失更難受",
            "甲收到國稅局的來函，說他報稅時犯了一個小的計算錯誤，需要補繳3,000元；同一天，他也收到地方稅務機關的類似來函，說他需要補繳1,500元。這兩個錯誤沒有其他後果。乙收到國稅局的來函，說他報稅時犯了一個小的計算錯誤，需要補繳4,500元，沒有其他後果。請問誰比較沮喪？",
            "Person A received a letter from the IRS saying that they made a minor arithmetical mistake on their tax return and owed $100. They received a similar letter the same day from their state income tax authority saying they owed $50. There were no other repercussions from either mistake. Person B received a letter from the IRS saying that they made a minor arithmetical mistake on their tax return and owed $150. There were no other repercussions from either mistake. Who was more upset?",
            "$100→3,000、$50→1,500、$150→4,500；『IRS／state income tax authority』在地化為『國稅局／地方稅務機關』。同總額下『分開的損失』（甲）預期較沮喪。預測：選甲 > 50%。"),
        "mixed_gain": ("QID151", "心理帳戶（享樂編輯）：獲利與較小損失相抵（mixed gain）",
            "甲第一次買台灣彩券，中獎3,000元；同時，他因為一場意外弄壞了公寓的地毯，必須賠房東2,400元。乙第一次買台灣彩券，中獎600元。請問誰比較開心？",
            "Person A bought their first New York State lottery ticket and won $100. Also, in a freak accident, they damaged the rug in their apartment and had to pay the landlord $80. Person B bought their first New York State lottery ticket and won $20. Who was happier?",
            "$100→3,000、$80→2,400、$20→600；『New York State lottery』在地化為『台灣彩券』。兩人淨額皆為 +600 元；損失規避下『獲利被較小損失沖淡』者（甲）預期較不開心。預測：選甲 < 50%。"),
        "silver_lining": ("QID152", "心理帳戶（享樂編輯）：較大損失搭配小獲利（silver lining）",
            "甲的車在停車場被撞壞，必須花6,000元修理。車子被撞壞的同一天，他在公司同事間的足球賽小賭局中贏了750元。乙的車也在停車場被撞壞，必須花5,250元修理。請問誰比較沮喪？",
            "Person A's car was damaged in a parking lot. They had to spend $200 to repair the damage. The same day the car was damaged, they won $25 in the office football pool. Person B's car was damaged in a parking lot. They had to spend $175 to repair the damage. Who was more upset?",
            "$200→6,000、$25→750、$175→5,250；兩人淨損失皆為 5,250 元；silver lining 預測小獲利可緩和大損失的痛苦，故乙（只有損失）預期較沮喪。預測：選甲（較沮喪）< 50%。"),
    }
    for k, (col, ttl, zh, en, note) in he.items():
        c, _ = mk(col, 2)
        add(
            f"be_mental_acct_{k}",
            ttl,
            FIELDWORK_WITHIN,
            [{"key": "choice", "text": zh, "options": ["甲", "乙"], "ordinal": False, "counts": c}],
            f"Twin-2K-500 題目 {col}（Economic preferences 區塊中 Thaler 式享樂編輯題）。原文（英文，逐字）：{en} 選項 Person A／Person B 譯為『甲／乙』。"
            f"金額換算：{NT}{note}此題無條件操弄，檢驗的是單一題目的選擇比例是否偏離 50%（方向是否符合享樂編輯預測）。",
        )

    # ---------------------------------------------------------- 11. Present bias
    pb_bins = ["135元以下", "150元", "158–173元", "180元", "高於180元"]
    pb_groups = [[0, 1, 2], [3], [4, 5, 6], [7], [8, 9]]  # 格點 idx：$3,4,4.5 | 5 | 5.25,5.5,5.75 | 6 | 7,從不
    pb = {
        "now": ("QID246", "現在 vs 一週後",
            "假設您可以選擇：A. 1週後拿到180元；B. 現在立刻拿到X元。請問X至少要是多少，您才會選擇B（現在就拿X元）而不是A？（人類答案是在X=90、120、135、150、158、165、173、180、210元的選擇表中選出的轉換點，已依下列範圍分組）",
            "$6.00 in 1 week:$3.00 now … $6.00 in 1 week:$7.00 now（左側 $6.00 in 1 week 固定，右側 now 的金額由 $3.00、4.00、4.50、5.00、5.25、5.50、5.75、6.00、7.00 遞增）"),
        "future": ("QID84", "6週後 vs 5週後",
            "假設您可以選擇：A. 6週後拿到180元；B. 5週後拿到X元。請問X至少要是多少，您才會選擇B（5週後拿X元）而不是A？（人類答案是在X=90、120、135、150、158、165、173、180、210元的選擇表中選出的轉換點，已依下列範圍分組）",
            "$6.00 in 6 weeks:$3.00 in 5 weeks … $6.00 in 6 weeks:$7.00 in 5 weeks（左側固定，右側 in 5 weeks 的金額由 $3.00、4.00、4.50、5.00、5.25、5.50、5.75、6.00、7.00 遞增）"),
    }
    for k, (prefix, ttl, zh, en) in pb.items():
        c, _ = grid_bins(switch_index(W, prefix, 2), pb_groups)
        add(
            f"be_present_bias_{k}",
            f"現時偏誤（時間折現）：{ttl}",
            FIELDWORK_WITHIN,
            [{"key": "min_sooner", "text": zh, "options": pb_bins, "ordinal": True, "counts": c}],
            f"Twin-2K-500 題目 {prefix}_*（Economic preferences 區塊多重價格表，9 列，每列二選一，左側固定、右側金額遞增）。原文（英文，逐字）：『Please choose between the following options. For each line in the list, you must choose between the option on the left and the option on the right. Note that on each line, the option on the left stays the same while the option on the right gets better as one goes down the list. You can select the option you would prefer receiving by clicking on the button next to that option.』列：{en}。"
            f"金額換算：{NT}（$6.00→180元；$3→90、$4→120、$4.5→135、$5→150、$5.25→158、$5.5→165、$5.75→173、$6→180、$7→210）。"
            "計算：以『選了較早領取選項（右側）的列數』推第一個轉換列（假設單調；現在 vs 一週後約 3%、6週 vs 5週約 6% 受訪者非單調，以選擇次數處理）；『從不選較早選項』歸入最高組。"
            "離散化：依合併分布，邊界取選擇表自然格點分為 5 組（≤135／150／158–173／180／>180）。"
            "受試者內設計：全體 2,058 人兩題都作答；兩題的延遲差都是 1 週，若折現一致，兩題轉換點應相同；現時偏誤＝『現在 vs 一週後』比『5 週 vs 6 週』更沒耐心（要求的較早金額較低）。",
        )

    # ---------------------------------------------------------- 12. Loss aversion (mixed gamble)
    # 格點 x=$7..$20（idx 0..13）；第一個接受列 idx；在 X 接受＝idx ≤ idx(X)（假設單調；14=全部拒絕）
    idx_la = switch_index(W, "QID279", 1)
    la_qs = []
    for key, x_usd, primary in [("accept_1to1", 8, True), ("accept_1_5to1", 12, False), ("accept_2to1", 16, False), ("accept_2_5to1", 20, False)]:
        acc = int((idx_la <= x_usd - 7).sum())
        x_nt, ratio = x_usd * 30, x_usd / 8
        q = {
            "key": key,
            "text": f"假設有一個賭局：擲一枚公正的硬幣，50%的機會損失240元，50%的機會贏得{x_nt}元。如果不玩，您確定拿到0元。請問您願意玩這個賭局嗎？",
            "options": ["願意", "不願意"],
            "ordinal": False,
            "counts": [acc, len(idx_la) - acc],
        }
        if not primary:
            q["primary"] = False
        la_qs.append(q)
    add(
        "be_loss_aversion_mixed",
        "損失規避（50/50 混合賭局：損失240元 vs 贏得X元，X=240／360／480／600）",
        FIELDWORK_WITHIN,
        la_qs,
        "Twin-2K-500 題目 QID279_*（Economic preferences 區塊，14 列選擇表）。原文（英文，逐字）：『In this question, the LOTTERY is a 50% chance of LOSING $8 (as indicated by the minus sign before $8) and a 50% chance of winning a value x. Suppose you are given the option to exchange this lottery for the certainty of winning $0. Please choose between the following options. For each line in the list, you must choose between the option on the left and the option on the right. Note that on each line, the option on the left gets better as one goes down the list while the option on the right stays the same. You can select the option you would prefer receiving by clicking on the button next to that option.』"
        "列：Lottery with x=$7.00 … x=$20.00（每格 $1，共 14 列）對 $0。"
        f"金額換算：{NT}（損失 $8→240 元；x=$7…$20→210…600 元）。"
        "改寫：原題是 14 列選擇表（受訪者在每個 X 值決定是否接受賭局）。為了讓模擬人格只需回答單一題目，這裡取表中的 4 列當成 4 個二選一題："
        "X=$8（240元，λ=1，公平賭局）、X=$12（360元，λ=1.5）、X=$16（480元，λ=2）、X=$20（600元，λ=2.5）；"
        "人類值＝在該列選擇賭局（左側）的比例。以『選了賭局的列數』推第一個接受列（假設單調；約 8% 受訪者的答案非單調，以選擇次數處理，故為近似）。"
        "主要題目（primary）為 accept_1to1（公平賭局的接受率，損失規避者應低於 50%）。"
        "注意：約 36% 的人在 X=$7（期望值為負）就接受賭局，可能反映選擇表『一律點左邊』的作答傾向或假設性小額賭注下的風險尋求；此處照原始資料呈現，不做排除。",
    )

    # ---------------------------------------------------------- 13. Reflection effect
    rg_bins = ["60元以下", "68–83元", "90元", "98–105元", "120元以上"]
    rg_groups = [[0, 1, 2, 3, 4, 5], [6, 7, 8], [9], [10, 11], [12, 13, 14]]  # 確定金額 $.5…$5；14=從不換
    rl_bins = ["120元以上", "98–113元", "90元", "75–83元", "60元以下"]  # 由強風險趨避到強風險尋求（與獲利域同向：序號越大越風險尋求）
    rl_groups = [[0, 1, 2, 3, 4, 5], [6, 7, 8], [9], [10, 11], [12, 13, 14]]  # 確定損失 $5.5…$1；14=從不接受
    gain_zh = "有一張彩券：50%的機會贏得180元，50%的機會什麼都沒有（0元）。假設您可以用這張彩券交換一筆『確定拿到的金額』。請問這筆確定金額至少要多少，您才願意放棄這張彩券？（人類答案是在選擇表中選出的轉換點，已依下列範圍分組）"
    loss_zh = "有一個賭局：50%的機會損失180元，50%的機會不損失（0元）。假設您可以改為接受一筆『確定的損失』來換掉這個賭局。請問您最多願意接受多少元的確定損失（損失金額不高於這個數字時您才會選確定損失、否則寧可賭）？（人類答案是在選擇表中選出的轉換點，已依下列範圍分組）"
    c, _ = grid_bins(switch_index(W, "QID250", 2), rg_groups)
    add(
        "be_risk_gain",
        "風險態度（反射效應）：獲利域，50%贏180元的彩券換確定金額",
        FIELDWORK_WITHIN,
        [{"key": "ce", "text": gain_zh, "options": rg_bins, "ordinal": True, "counts": c}],
        "Twin-2K-500 題目 QID250_*（Economic preferences 區塊，14 列選擇表）。原文（英文，逐字）：『In this question, the LOTTERY is a 50% chance of winning $6 and a 50% chance of winning $0. Suppose you are given the option to exchange this lottery for certain amounts of money. Please choose between the following options. For each line in the list, you must choose between the option on the left and the option on the right. Note that on each line, the option on the left stays the same while the option on the right gets better as one goes down the list. You can select the option you would prefer receiving by clicking on the button next to that option.』"
        "列：Lottery vs 確定 $0.50, 1.00, 1.25, 1.50, 1.75, 2.00, 2.25, 2.50, 2.75, 3.00, 3.25, 3.50, 4.00, 5.00。"
        f"金額換算：{NT}（$6→180 元；確定金額 $0.5…$5→15…150 元）。期望值＝90 元。"
        "計算：以『選了確定金額（右側）的列數』推第一個轉換列（假設單調，約 4.6% 非單調），從不換者歸入最高組。"
        "離散化：以期望值 90 元為中心的 5 組，序號越大越風險尋求：≤60（強風險趨避）／68–83（輕度趨避）／90（風險中立）／98–105（輕度風險尋求）／≥120（強風險尋求，含從不換）。",
    )
    c, _ = grid_bins(switch_index(W, "QID276", 2), rl_groups)
    add(
        "be_risk_loss",
        "風險態度（反射效應）：損失域，50%損失180元的賭局換確定損失",
        FIELDWORK_WITHIN,
        [{"key": "ce", "text": loss_zh, "options": rl_bins, "ordinal": True, "counts": c}],
        "Twin-2K-500 題目 QID276_*（Economic preferences 區塊，14 列選擇表）。原文（英文，逐字）：『In this question, the LOTTERY is a 50% chance of LOSING $6 (as indicated by the minus sign before $6) and a 50% chance of winning $0. Suppose you are given the option to exchange this lottery for certain amounts of money. The alternative also involves losing money, as indicated by the minus sign. Please choose between the following options. For each line in the list, you must choose between the option on the left and the option on the right. Note that on each line, the option on the left stays the same while the option on the right gets better as one goes down the list. You can select the option you would prefer receiving by clicking on the button next to that option.』"
        "列：Lottery vs 確定損失 -$5.50, -5.00, -4.75, -4.50, -4.25, -4.00, -3.75, -3.50, -3.25, -3.00, -2.75, -2.50, -2.00, -1.00。"
        f"金額換算：{NT}（$6→180 元；確定損失 $5.5…$1→165…30 元）。期望損失＝90 元。"
        "計算：以『選了確定損失（右側）的列數』推第一個轉換列＝最大願意接受的確定損失（假設單調，約 6.1% 非單調），從不接受者（連 -$1 也不換）歸入最低組。"
        "離散化（與獲利域鏡像）：選項依『風險態度由強趨避到強尋求』排列，使有序序號在兩個域同向（序號越大越風險尋求）：≥120（強趨避，願接受≥120元的確定損失來避開賭局）／98–113（輕度趨避）／90（中立）／75–83（輕度尋求）／≤60（強風險尋求，含從不接受）。"
        "約 27% 的人連 -$1 的確定損失也不換（可能含一律點左邊的作答傾向）。反射效應＝損失域的平均風險尋求序號高於獲利域。",
    )
    return indicators


# ------------------------------------------------------------------ effects & phenomena
def share(ind: dict, q: str, option: str) -> float:
    return sum(p for (_, _, qq, o, p) in ind["rows"] if qq == q and o == option) / 100.0


def mean_idx(ind: dict, q: str) -> float:
    spec_q = next(x for x in ind["spec"]["questions"] if x["key"] == q)
    pos = {o: i + 1 for i, o in enumerate(spec_q["options"])}
    return sum(pos[o] * p for (_, _, qq, o, p) in ind["rows"] if qq == q) / 100.0


def effect_value(I: dict[str, dict], eff: dict) -> float:
    t = eff["type"]
    if t == "share_diff":
        return share(I[eff["b"]], eff["question"], eff["option"]) - share(I[eff["a"]], eff["question"], eff["option"])
    if t == "mean_diff":
        return mean_idx(I[eff["b"]], eff["question"]) - mean_idx(I[eff["a"]], eff["question"])
    if t == "share":
        return share(I[eff["a"]], eff["question"], eff["option"])
    raise ValueError(t)


PHENOMENA = [
    dict(
        id="framing_asian_disease", name="框架效應（亞洲疾病問題）", bias="framing",
        conditions=["be_framing_gain", "be_framing_loss"],
        effect=dict(type="share_diff", question="choice", option="方案A", a="be_framing_loss", b="be_framing_gain"),
        expected_sign=1,
        notes="效果＝獲救框架下選確定方案A的比例 − 死亡框架下選確定方案A的比例（正值＝出現框架效應：獲救框架風險趨避、死亡框架風險尋求）。方案A＝確定方案（人類原題 6 點量表，三個『傾向方案A』選項合計）。",
    ),
    dict(
        id="outcome_bias", name="結果偏誤（手術決策評價）", bias="outcome_bias",
        conditions=["be_outcome_failure", "be_outcome_success"],
        effect=dict(type="mean_diff", question="evaluation", a="be_outcome_failure", b="be_outcome_success"),
        expected_sign=1,
        notes="效果＝『手術成功』版評分 − 『手術失敗』版評分（7點量表，bin 序號 1–7 的平均差；正值＝結果影響對決策品質的評價）。兩版醫療參數不同（成功版風險較高、獲益較小），方向性檢驗偏保守。",
    ),
    dict(
        id="anchoring_africa", name="錨定效應（聯合國非洲國家數）", bias="anchoring",
        conditions=["be_anchor_africa_low", "be_anchor_africa_high"],
        effect=dict(type="mean_diff", question="estimate", a="be_anchor_africa_low", b="be_anchor_africa_high"),
        expected_sign=1,
        notes="效果＝高錨（65）組估計 − 低錨（12）組估計（5 組 bin 序號平均差；正值＝估計被錨拉動）。anchor_compare 輔助題可看比較判斷偏向。",
    ),
    dict(
        id="anchoring_redwood", name="錨定效應（最高紅杉樹高度）", bias="anchoring",
        conditions=["be_anchor_redwood_low", "be_anchor_redwood_high"],
        effect=dict(type="mean_diff", question="estimate", a="be_anchor_redwood_low", b="be_anchor_redwood_high"),
        expected_sign=1,
        notes="效果＝高錨（1000 英呎）組估計 − 低錨（85 英呎）組估計（5 組 bin 序號平均差）。",
    ),
    dict(
        id="sunk_cost_coffee", name="沉沒成本（咖啡折扣卡）", bias="sunk_cost",
        conditions=["be_sunk_cost_prepaid", "be_sunk_cost_no_prepay"],
        effect=dict(type="mean_diff", question="java_purchases", a="be_sunk_cost_prepaid", b="be_sunk_cost_no_prepay"),
        expected_sign=1,
        notes="效果＝未預付組向Java Coffee購買的杯數 − 已預付折扣卡組（5 組 bin 序號平均差；正值＝沉沒成本使人繼續光顧已付費的店）。",
    ),
    dict(
        id="absolute_vs_relative_saving", name="絕對 vs 相對節省（計算機／外套）", bias="mental_accounting",
        conditions=["be_abs_rel_jacket", "be_abs_rel_calculator"],
        effect=dict(type="share_diff", question="drive", option="會", a="be_abs_rel_jacket", b="be_abs_rel_calculator"),
        expected_sign=1,
        notes="效果＝計算機版（900→600）願意開車去另一家店的比例 − 外套版（7,500→7,200）。兩版都省 300 元，正值＝人們以相對（占價格比例）而非絕對節省額做決定（Thaler 心理帳戶／Weber-Fechner）。",
    ),
    dict(
        id="endowment_wta_wtp", name="WTA/WTP 落差（保有效果，Thaler 疾病風險）", bias="endowment",
        conditions=["be_endowment_wtp", "be_endowment_wta"],
        effect=dict(type="mean_diff", question="price", a="be_endowment_wtp", b="be_endowment_wta"),
        expected_sign=1,
        notes="效果＝WTA（接受千分之一感染風險要求的最低報酬）− WTP（消除千分之一風險的最高付費）（10 個有序金額選項的 bin 序號平均差；正值＝WTA>WTP）。兩題風險大小相同（千分之一致命），但情境（自願承擔 vs 被動暴露）與用語不同，是 Thaler 經典版。",
    ),
    dict(
        id="certainty_effect_wtp", name="確定性效果（消除風險 vs 部分降低風險的 WTP）", bias="certainty_effect",
        conditions=["be_certainty_wtp_partial", "be_endowment_wtp"],
        effect=dict(type="mean_diff", question="price", a="be_certainty_wtp_partial", b="be_endowment_wtp"),
        expected_sign=1,
        notes="效果＝『把千分之一風險降到 0』的 WTP − 『把千分之四降到千分之三』的 WTP（同為千分之一的絕對風險降幅；10 個金額選項 bin 序號平均差；正值＝確定性溢價）。",
    ),
    dict(
        id="allais_common_consequence", name="Allais 悖論（共同結果效應）", bias="allais",
        conditions=["be_allais_form2", "be_allais_form1"],
        effect=dict(type="share_diff", question="choice", option="選項A", a="be_allais_form2", b="be_allais_form1"),
        expected_sign=1,
        notes="效果＝第1式選選項A（確定得到3,000萬元）的比例 − 第2式選選項A（11%機率得3,000萬元）的比例（兩者在預期效用理論下應相等；正值＝Allais 型偏好反轉，組間比較）。",
    ),
    dict(
        id="base_rate_neglect", name="基率忽略（工程師／律師）", bias="base_rate_neglect",
        conditions=["be_baserate_30_engineers", "be_baserate_70_engineers"],
        effect=dict(type="mean_diff", question="probability", a="be_baserate_30_engineers", b="be_baserate_70_engineers"),
        expected_sign=1,
        notes="效果＝基率70%版 − 基率30%版的機率估計（5 組 bin 序號平均差）。正值但偏小＝基率有被使用但調整不足（貝氏上差距應很大，完全忽略基率則為 0）。",
    ),
    dict(
        id="conjunction_fallacy_linda", name="合取謬誤（Linda）", bias="conjunction_fallacy",
        conditions=["be_linda_single", "be_linda_conjunction"],
        effect=dict(type="mean_diff", question="bank_teller", a="be_linda_single", b="be_linda_conjunction"),
        expected_sign=1,
        notes="效果＝合取版（銀行行員且女性主義者）評分 − 單一事件版（銀行行員）評分（6 點量表 bin 序號平均差；理性下應 ≤ 0，正值＝合取謬誤）。",
    ),
    dict(
        id="mental_accounting_segregate_gains", name="心理帳戶：分開的獲利更開心", bias="mental_accounting",
        conditions=["be_mental_acct_segregate_gains"],
        effect=dict(type="share", question="choice", option="甲", a="be_mental_acct_segregate_gains", reference=0.5),
        expected_sign=1,
        notes="效果＝選『分開獲利』的甲比較開心的比例（>0.5＝符合 segregate gains）。受試者內單題，無對照條件。",
    ),
    dict(
        id="mental_accounting_integrate_losses", name="心理帳戶：分開的損失更難受", bias="mental_accounting",
        conditions=["be_mental_acct_integrate_losses"],
        effect=dict(type="share", question="choice", option="甲", a="be_mental_acct_integrate_losses", reference=0.5),
        expected_sign=1,
        notes="效果＝選『分開損失』的甲比較沮喪的比例（>0.5＝符合 integrate losses）。",
    ),
    dict(
        id="mental_accounting_mixed_gain", name="心理帳戶：獲利被較小損失沖淡（mixed gain）", bias="mental_accounting",
        conditions=["be_mental_acct_mixed_gain"],
        effect=dict(type="share", question="choice", option="甲", a="be_mental_acct_mixed_gain", reference=0.5),
        expected_sign=-1,
        notes="效果＝選『獲利+小損失（淨額同為+600）』的甲比較開心的比例（<0.5＝符合 Thaler 預測：不如單一獲利的乙開心）。",
    ),
    dict(
        id="mental_accounting_silver_lining", name="心理帳戶：大損失搭配小獲利（silver lining）", bias="mental_accounting",
        conditions=["be_mental_acct_silver_lining"],
        effect=dict(type="share", question="choice", option="甲", a="be_mental_acct_silver_lining", reference=0.5),
        expected_sign=-1,
        notes="效果＝選『損失+小獲利』的甲比較沮喪的比例（<0.5＝符合 silver lining：小獲利緩和損失，單純損失的乙較沮喪；兩人淨損失相同）。",
    ),
    dict(
        id="present_bias", name="現時偏誤（時間折現）", bias="present_bias",
        conditions=["be_present_bias_now", "be_present_bias_future"],
        effect=dict(type="mean_diff", question="min_sooner", a="be_present_bias_now", b="be_present_bias_future"),
        expected_sign=1,
        notes="效果＝『6週 vs 5週』要求的較早金額 − 『現在 vs 一週後』要求的較早金額（5 組 bin 序號平均差）。正值＝眼前的『現在』使人更沒耐心（準雙曲折現）。受試者內設計，全體兩題皆答。",
    ),
    dict(
        id="loss_aversion_mixed_gamble", name="損失規避（50/50 公平賭局）", bias="loss_aversion",
        conditions=["be_loss_aversion_mixed"],
        effect=dict(type="share", question="accept_1to1", option="願意", a="be_loss_aversion_mixed", reference=0.5),
        expected_sign=-1,
        notes="效果＝願意玩『50%損失240元／50%贏得240元』公平賭局的比例（損失規避者應拒絕，即 <0.5）。同一指標另有 360／480／600 元三個贏得金額的接受率（輔助題），可估近似 λ。",
    ),
    dict(
        id="reflection_effect", name="反射效應（獲利域風險趨避、損失域風險尋求）", bias="reflection",
        conditions=["be_risk_gain", "be_risk_loss"],
        effect=dict(type="mean_diff", question="ce", a="be_risk_gain", b="be_risk_loss"),
        expected_sign=1,
        notes="效果＝損失域平均風險尋求序號 − 獲利域平均風險尋求序號（兩題都是 5 個有序選項，序號越大越風險尋求，邊界皆以期望值 90 元為中心；正值＝反射效應：獲利域趨避、損失域尋求）。受試者內設計，全體兩題皆答。",
    ),
]

# 文獻值：僅收錄實際打開過原文／原始資料核對者（見 phenomena_README.md「文獻來源核對」）
LIT_RUGGERI = "Ruggeri et al. (2020) Nature Human Behaviour 4:622–633（OSF esxc4 的 proportions_by_country.csv 與 original_proportions.csv）"
HK = {1: 36 / 160, 2: 116 / 160, 3: 30 / 160, 7: 114 / 160, 12: 43 / 160, 13: 111 / 160}
LITERATURE = {
    "framing_asian_disease": [
        dict(source="Tversky & Kahneman (1981) Science 211:453–458（原文 PDF 已核對）", value=0.50,
             note="Problem 1（獲救框架，N=152）72% 選確定方案A；Problem 2（死亡框架，N=155）22% 選確定方案C；72%−22%=0.50。同設計，結果以二選一而非 6 點量表。"),
        dict(source="Ruggeri et al. (2020), Hong Kong 樣本（n=160；類比題，非亞洲疾病題）", value=round(HK[13] - HK[12], 3),
             note="Item 12 vs 13（Kahneman & Tversky 1979 的 Problem 11/12：先給1000／2000再選50%賭局或確定值，獲利框架 vs 損失框架）。風險選項占比：獲利框架 26.9%、損失框架 69.4%，確定選項占比差＝0.425（HK）；原始1979：0.16/0.69→0.53；19國合併：0.249/0.616→0.367。comparable=analogous。"),
    ],
    "absolute_vs_relative_saving": [
        dict(source="Tversky & Kahneman (1981) Science 211:453–458 Problem 10（原文 PDF 已核對）", value=0.39,
             note="省5美元：$15 的計算機版 68% 願意多跑一趟，$125 版僅 29%（N=93/88 兩組）；68%−29%=0.39。金額結構不同（省 $5 於 $15 vs $125；Twin 為省 $10 於 $30 vs $250），comparable=analogous。"),
    ],
    "allais_common_consequence": [
        dict(source="Kahneman & Tversky (1979) Econometrica（數值取自 Ruggeri et al. OSF original_proportions.csv）", value=0.65,
             note="Problem 1 vs 2：選確定 2400 者 82%（item1 選風險選項僅 18%）、第2式選 34%×2400 的安全選項者 17%（item2 選 33%×2500 者 83%）；較安全選項占比差＝0.82−0.17=0.65。結構同 Allais（2400/2500 vs 100萬/500萬）。"),
        dict(source="Ruggeri et al. (2020), Hong Kong 樣本（n=160）", value=0.50,
             note="item1 選風險選項 22.5%（36/160）→確定 77.5%；item2 選 33%×2500 者 72.5%（116/160）→安全選項 27.5%；差＝0.775−0.275=0.50。"),
        dict(source="Ruggeri et al. (2020), 19 國合併（隨機效應合併比例）", value=0.374,
             note="pooled item1 風險選項 24.1%、item2 61.5% → 安全選項差＝(1−0.241)−(1−0.615)=0.374；美國樣本（n=243）為 0.342。"),
    ],
    "reflection_effect": [
        dict(source="Ruggeri et al. (2020), Hong Kong 樣本（n=160；類比題）", value=round((1 - 30 / 160) - (1 - HK[7]), 3),
             note="item 3（80%×4000 vs 確定 3000，獲利域）風險選項 18.8%、item 7（損失域鏡像）71.2%；風險趨避占比差＝(1−0.188)−(1−0.712)=0.525。原始 K&T 1979：0.80−0.08=0.72；19國合併：0.876−0.204=0.672。comparable=analogous（Ruggeri 為彩券 vs 確定值的選擇，Twin 為確定等值點相對 EV）。"),
    ],
    "loss_aversion_mixed_gamble": [
        dict(source="Brown, Imai, Vieider & Camerer (2024) Journal of Economic Literature 62(2):485–516（摘要已核對）", value=1.955, unit="lambda",
             note="607 筆估計的後設分析，平均損失規避係數 λ=1.955（95% 區間 1.820–2.102）。這是模型參數，不能與本指標『λ>1 占比』直接比較（comparable=false）；僅供情境參考：多數人 λ≈2。"),
    ],
}
UNVERIFIED = {
    "anchoring_africa": "Tversky & Kahneman (1974) 的聯合國非洲國家錨定（錨 10／65）未能打開原文核對數值，故不列文獻值。",
    "anchoring_redwood": "Kahneman《快思慢想》／Jacowitz & Kahneman (1995) 的紅杉樹錨定使用不同錨點（1200／180 英呎），未能核對原文，故不列文獻值。",
    "mental_accounting_segregate_gains": "Thaler (1985) Marketing Science 4:199–214 的原題數值（僅見二手摘要，如 64% 選 A）未打開原文核對，故不列。",
    "endowment_wta_wtp": "Thaler 疾病風險 WTA/WTP 原題結果與 Horowitz & McConnell (2002) 的 WTA/WTP 比值未打開原文核對，故不列。",
    "present_bias": "未找到可核對、可直接比較的同題文獻值。",
    "conjunction_fallacy_linda": "Tversky & Kahneman (1983) 的 Linda 結果（單題評分/排序）未打開原文核對，且 Twin 為 6 點評分之組間版，故不列。",
    "outcome_bias": "Baron & Hershey (1988) 的原始結果未打開原文核對，故不列。",
    "sunk_cost_coffee": "Coffee Connection 題的原始論文結果未能核對，故不列。",
    "base_rate_neglect": "Kahneman & Tversky (1973) 的工程師／律師結果未打開原文核對，故不列。",
    "certainty_effect_wtp": "Thaler 原題結果未打開原文核對，故不列。",
}


def main() -> None:
    I = build_all(W13)
    I4 = build_all(W4)  # 波 4（同一批人、同一條件，重測）；僅用來報告重測效果
    for iid, d in I.items():
        folder = OUT / iid
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "spec.yaml").write_text(
            yaml.safe_dump(d["spec"], allow_unicode=True, sort_keys=False, width=100000), encoding="utf-8", newline="\n"
        )
        pd.DataFrame(d["rows"], columns=["group_type", "group", "question", "option", "pct"])[
            ["question", "group_type", "group", "option", "pct"]
        ].to_csv(folder / "targets.csv", index=False, encoding="utf-8", lineterminator="\n")
    out = []
    for p in PHENOMENA:
        eff = dict(p["effect"])
        val = round(effect_value(I, eff), 4)
        ns = [I[c]["n"] for c in p["conditions"]]
        tw = {"value": val, "n": ns}
        if all(c in I4 for c in p["conditions"]):
            tw["wave4_retest_value"] = round(effect_value(I4, eff), 4)
        if eff["type"] == "share":
            tw["note"] = "單一題目占比（比例點）。"
        else:
            tw["note"] = "波 1-3 作答；share_diff 單位為比例點，mean_diff 單位為有序選項序號（1 起算）平均差；wave4_retest_value 為同批人波 4 重測。"
        human = {"twin2k500": tw}
        if p["id"] in LITERATURE:
            human["literature"] = LITERATURE[p["id"]]
        if p["id"] in UNVERIFIED:
            human["literature_unverified"] = UNVERIFIED[p["id"]]
        entry = {k: v for k, v in p.items() if k not in ("effect", "notes", "expected_sign")}
        entry["effect"] = eff
        entry["expected_sign"] = p["expected_sign"]
        entry["human"] = human
        entry["notes"] = p["notes"]
        out.append(entry)
    (OUT / "phenomena.yaml").write_text(
        "# 行為經濟學現象複製組合：由 data/indicators/phenomena_build.py 生成；以 scripts/validate_phenomena.py 驗證。\n"
        + yaml.safe_dump(out, allow_unicode=True, sort_keys=False, width=100000),
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps({e["id"]: e["human"]["twin2k500"] for e in out}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

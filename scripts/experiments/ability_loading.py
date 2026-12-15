"""預備實驗 A（離線）：題目的「能力負荷」和 AI 的誤差有沒有關係（docs/memo.md 第 3 節、docs/ability-preexperiment.md）。

不呼叫 API。用 Twin-2K-500 第 1-3 波的認知測驗，加上已經跑完的 Haiku 預測（outputs/twin/）。

  uv run python scripts/experiments/ability_loading.py                 # 前 300 人，寫 docs/experiments/ability_loading.json
  uv run python scripts/experiments/ability_loading.py --reps 200      # 快速檢查

施測前（看任何 AI 結果之前）寫好的規則，結果出來後不改：

1. 認知分數：第 1-3 波 8 個測驗（CRT-2、數學能力、流體智力、晶體智力、三段論、金融素養、肯定前件、Wason），
   用資料集作者的計分檔（raw_data/wave N scores.csv），各自在 2,058 人上標準化，綜合分數 = 8 個 z 分數的平均。
   備援：只用 CRT-2、數學能力、流體智力（memo 第 3 節的定義）。
   能自己重算的三個（CRT-2、數學能力、金融素養）另外用原始作答重算，和作者的分數對照。
2. 能力負荷 = 第 4 波真人答案和綜合分數的 Spearman 相關的絕對值（保留正負號）。
   主要用前 300 人；穩健性用 2,058 人；H2 另用「不在前 300 人」的 1,758 人決定方向（避免用同一批資料選方向又量斜率）。
3. 題項要有至少 30 位「第 4 波、第 1-3 波的答案和 A、B 兩個條件的預測都有」的人才納入。
4. AI 的誤差 = 1 − 準確度，準確度同 twin_individual.py（1 − |預測 − 真實| / 範圍）；每題對這批人取平均，題項等權。
   基準 = 不在前 300 人的人的第 4 波答案中位數。重答 = 該人第 1-3 波的答案。
5. H1：能力負荷與 AI 每題誤差的 Spearman 相關，以題項為單位重抽（2,000 次）取 95% 區間。
   H3：能力負荷與「B − A 的準確度差」的相關。H2：見 slope_comparison。
6. 高低組：以能力負荷（300 人）的中位數切，大於等於中位數為高。
7. 題目類型（依題目內容，不看結果；按 twin_individual.TASKS 的任務）：
   - ability 能力：有客觀正確或規範答案的機率、數量、事實判斷
     （base rate、conjunction、probability matching、anchoring、denominator neglect）。
   - perception 感知：對別人或對事物的看法或估計，不是自己的偏好
     （QID290 估計大眾支持度、QID288/289 風險與好處的評分）。
   - preference 偏好：其他（自己的立場、風險與價格取捨、購買意願、框架下的選擇、偏好評分）。
     這一類最大，其中 outcome bias、sunk cost 有規範答案，但回答仍取決於個人取捨，歸偏好。
   第 4 波沒有「主觀自評（快樂、滿意）」的題目，所以沒有自我感知類；感知類是最接近的。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import twin_individual as tw  # noqa: E402

ROOT = tw.ROOT
RAW = tw.RAW
MIN_N = 30

# ----------------------------------------------------------------------------------------------
# 認知測驗
# ----------------------------------------------------------------------------------------------

# 名稱 → (檔案, 欄位, 範圍, 說明, 計分來源)
COGNITIVE_TESTS: dict[str, dict[str, Any]] = {
    "crt2": {"file": 1, "col": "crt2_score", "max": 4, "what": "CRT-2：4 題陷阱題（Emily、3 呎深洞、超過第二名、15 隻羊死剩 8）",
             "key": "作者計分檔；我們用題目文字可判定的答案（emily、0、second、8）重算"},
    "numeracy": {"file": 2, "col": "score_numeracy", "max": 8, "what": "數學能力：機率與比例 5 題（QID44-48）加經典 CRT 3 題（QID49-51）",
                 "key": "作者計分檔；答案 500、10、20、0.1%、100、5 分鐘、5 美分、47 天，我們重算"},
    "finliteracy": {"file": 2, "col": "score_finliteracy", "max": 8, "what": "金融素養：7 題選擇題（QID36-42）加信用卡還款年數 1 題（QID43）",
                    "key": "作者計分檔；標準答案（15 年房貸、通膨、股票波動、分散風險等）與 QID43 'never' 我們重算"},
    "fluid": {"file": 1, "col": "score_fluid", "max": 6, "what": "流體智力：Raven 型圖形推理 6 題（QID56-61）",
              "key": "作者計分檔（圖形題的正解沒有放在題目目錄，無法自行重算）"},
    "crystallized": {"file": 1, "col": "score_crystallized", "max": 20, "what": "晶體智力：同義字 10 題加反義字 10 題（QID63-83）",
                     "key": "作者計分檔（選項只列出部分，無法自行重算）"},
    "syllogism": {"file": 1, "col": "score_syllogism_merged", "max": 12, "what": "三段論推理 12 題（QID271-279 等）",
                  "key": "作者計分檔"},
    "deductive": {"file": 2, "col": "score_deductive_certainty", "max": 4, "what": "肯定前件／否定後件的確定性推理 4 題（QID268-270 等）",
                  "key": "作者計分檔"},
    "wason": {"file": 3, "col": "score_wason", "max": 4, "what": "Wason 選擇作業（QID221，4 張牌各判一次，0-4 分）",
              "key": "作者計分檔"},
}
CORE_TESTS = ("crt2", "numeracy", "fluid")


def load_scores() -> pd.DataFrame:
    """作者的計分檔，index = pid（int）。三個檔案的 TWIN_ID 都是 1..2058。"""
    out = {}
    for name, spec in COGNITIVE_TESTS.items():
        df = pd.read_csv(RAW / "raw_data" / f"wave {spec['file']} scores.csv")
        out[name] = pd.Series(df[spec["col"]].to_numpy(dtype=float), index=df["TWIN_ID"].astype(int))
    return pd.DataFrame(out).sort_index()


def zscores(scores: pd.DataFrame) -> pd.DataFrame:
    """每個測驗在全部人上標準化（母體標準差）。沒有變異的測驗回全 0。"""
    sd = scores.std(ddof=0).replace(0, np.nan)
    return ((scores - scores.mean()) / sd).fillna(0.0)


def composite(scores: pd.DataFrame, tests: tuple[str, ...] | None = None) -> pd.Series:
    """綜合分數 = 各測驗 z 分數的平均（缺的測驗不算），再重新標準化成平均 0、標準差 1。"""
    z = zscores(scores[list(tests or scores.columns)]).where(scores[list(tests or scores.columns)].notna())
    c = z.mean(axis=1)
    return (c - c.mean()) / c.std(ddof=0)


def cronbach_alpha(z: pd.DataFrame) -> float:
    k = z.shape[1]
    return float(k / (k - 1) * (1 - z.var(ddof=1).sum() / z.sum(axis=1).var(ddof=1)))


# 用原始作答重算（作者計分檔以外的第二個來源）。答案由題目文字決定。
def _num(text: Any) -> float | None:
    return tw._number(text)


def _is(value: Any, target: float, tol: float = 1e-9) -> bool:
    v = _num(value)
    return v is not None and abs(v - target) <= tol


def rescore_crt2(r: pd.DataFrame) -> pd.Series:
    emily = r["QID52_TEXT"].astype(str).str.strip().str.lower().str.contains("emily")
    hole = r["QID53_TEXT"].map(lambda v: _is(v, 0) or str(v).strip().lower() in ("none", "zero", "nothing", "no dirt"))
    race = r["QID54_TEXT"].map(lambda v: _is(v, 2) or "second" in str(v).lower() or str(v).strip().lower() == "2nd")
    sheep = r["QID55_TEXT"].map(lambda v: _is(v, 8))
    return (emily.astype(int) + hole.astype(int) + race.astype(int) + sheep.astype(int)).astype(float)


def rescore_numeracy(r: pd.DataFrame) -> pd.Series:
    def pct(v: Any, target: float) -> bool:
        return _is(v, target, 1e-9)

    items = [
        r["QID44_TEXT"].map(lambda v: _is(v, 500)), r["QID45_TEXT"].map(lambda v: _is(v, 10)), r["QID46_TEXT"].map(lambda v: _is(v, 20)),
        r["QID47_TEXT"].map(lambda v: pct(v, 0.1)), r["QID48_TEXT"].map(lambda v: _is(v, 100)),
        r["QID49_TEXT"].map(lambda v: _is(v, 5)),
        r["QID50_TEXT"].map(lambda v: _is(v, 0.05) or (_is(v, 5) and "cent" in str(v).lower())),
        r["QID51_TEXT"].map(lambda v: _is(v, 47)),
    ]
    return sum(i.astype(int) for i in items).astype(float)


# 金融素養選擇題的正解（選項編號，從 1 算起）：True、少於現在、股票、True、降低、股票、False。
# QID42（70 歲半之後一定要提領）取 False：2019 年後的法規已把開始提領的年齡拉到 72 歲以後（現為 73），
# 這是我們的判斷，作者的答案（用他們的計分檔反推）也是 False。
FINLIT_KEY = {"QID36": 1, "QID37": 3, "QID38": 2, "QID39": 1, "QID40": 2, "QID41": 2, "QID42": 2}


def rescore_finliteracy(r: pd.DataFrame) -> pd.Series:
    total = sum((r[q] == a).astype(int) for q, a in FINLIT_KEY.items())
    total = total + r["QID43_TEXT"].astype(str).str.strip().str.lower().str.contains("never").astype(int)
    return total.astype(float)


def rescored_scores(index: pd.Index) -> pd.DataFrame:
    """用原始作答重算的 CRT-2、數學能力、金融素養（TE 欄位當文字讀，避免 27 變 27.0 之類的格式差）。"""
    path = RAW / "question_catalog_and_human_response_csv" / "wave1_3_response.csv"
    text_cols = [f"QID{i}_TEXT" for i in (43, *range(44, 56))]
    r = pd.read_csv(path, dtype={c: object for c in text_cols}).set_index("pid")
    return pd.DataFrame(
        {"crt2": rescore_crt2(r), "numeracy": rescore_numeracy(r), "finliteracy": rescore_finliteracy(r)}
    ).reindex(index)


def rescore_check(scores: pd.DataFrame, mine_all: pd.DataFrame) -> dict[str, Any]:
    out = {}
    for name in ("crt2", "numeracy", "finliteracy"):
        mine = mine_all[name]
        theirs = scores[name]
        out[name] = {
            "exact_match_share": round(float((mine == theirs).mean()), 4),
            "pearson_r": round(float(np.corrcoef(mine, theirs)[0, 1]), 4),
            "mean_mine": round(float(mine.mean()), 3), "mean_authors": round(float(theirs.mean()), 3),
        }
    return out


# ----------------------------------------------------------------------------------------------
# 題目類型
# ----------------------------------------------------------------------------------------------

ABILITY_TASKS = {"base rate", "conjunction (Linda)", "probability matching", "anchoring", "denominator neglect"}
PERCEPTION_QIDS = {"QID290", "QID288", "QID289"}


def item_type(qid: str) -> str:
    if qid in PERCEPTION_QIDS:
        return "perception"
    return "ability" if tw.task_of(qid) in ABILITY_TASKS else "preference"


# ----------------------------------------------------------------------------------------------
# 統計
# ----------------------------------------------------------------------------------------------


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    m = ~(np.isnan(x) | np.isnan(y))
    if m.sum() < 3:
        return math.nan
    rx, ry = pd.Series(x[m]).rank().to_numpy(), pd.Series(y[m]).rank().to_numpy()
    if rx.std() == 0 or ry.std() == 0:
        return math.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def spearman_rows(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """逐列的 Spearman（X、Y 形狀 (reps, n)，平均排名處理同值）。"""
    rx = pd.DataFrame(X).rank(axis=1).to_numpy()
    ry = pd.DataFrame(Y).rank(axis=1).to_numpy()
    rx = rx - rx.mean(axis=1, keepdims=True)
    ry = ry - ry.mean(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (rx * ry).sum(axis=1) / np.sqrt((rx**2).sum(axis=1) * (ry**2).sum(axis=1))


@dataclass
class ItemBoot:
    """以題項為單位重抽：同一組重抽索引用在所有統計。"""

    idx: np.ndarray

    @classmethod
    def make(cls, n: int, reps: int, seed: int) -> ItemBoot:
        return cls(np.random.default_rng(seed).integers(0, n, (reps, n)))

    def corr(self, x: np.ndarray, y: np.ndarray) -> dict[str, float]:
        point = spearman(x, y)
        draws = spearman_rows(x[self.idx], y[self.idx])
        return _iv(point, draws)

    def mean(self, x: np.ndarray) -> dict[str, float]:
        return _iv(float(np.mean(x)), x[self.idx].mean(axis=1))


def _iv(point: float, draws: np.ndarray) -> dict[str, float | None]:
    if np.isnan(point) or np.all(np.isnan(draws)):
        return {"value": None, "lo": None, "hi": None}
    return {"value": round(float(point), 4), "lo": round(float(np.nanpercentile(draws, 2.5)), 4), "hi": round(float(np.nanpercentile(draws, 97.5)), 4)}


# ----------------------------------------------------------------------------------------------
# 能力負荷
# ----------------------------------------------------------------------------------------------


def human_table(people: dict[int, tw.Person], pids: list[int], caps: dict[str, float]) -> pd.DataFrame:
    """長表：每個 (人, 題項) 一列，第 4 波的真人答案（數字題先截尾）。"""
    rows = []
    for pid in pids:
        for g, e in people[pid].entries:
            if e.truth is None:
                continue
            lo, hi = tw.scale_of(g, e, caps)
            rows.append((pid, e.id, g.qid, g.task, item_type(g.qid), g.kind, min(max(e.truth, lo), hi)))
    return pd.DataFrame(rows, columns=["pid", "item", "qid", "task", "type", "kind", "value"])


def loadings(table: pd.DataFrame, z: pd.Series, min_n: int = MIN_N) -> pd.DataFrame:
    """每個題項：人數、Spearman(答案, 綜合分數)、絕對值。"""
    t = table.assign(z=table["pid"].map(z))
    out = []
    for item, d in t.groupby("item", sort=True):
        rho = spearman(d["value"].to_numpy(float), d["z"].to_numpy(float)) if len(d) >= min_n else math.nan
        out.append((item, len(d), rho, abs(rho) if not np.isnan(rho) else math.nan))
    return pd.DataFrame(out, columns=["item", "n", "rho", "load"]).set_index("item")


def slope(v: np.ndarray, z: np.ndarray, sd_ref: float) -> float:
    """答案對綜合分數的斜率，單位 = 真人答案的標準差 / 認知分數的 1 個標準差。"""
    m = ~(np.isnan(v) | np.isnan(z))
    if m.sum() < 3 or sd_ref == 0 or np.std(z[m]) == 0:
        return math.nan
    zc = z[m] - z[m].mean()
    return float((zc * (v[m] - v[m].mean())).sum() / (zc**2).sum() / sd_ref)


# ----------------------------------------------------------------------------------------------
# AI 的預測與每題誤差
# ----------------------------------------------------------------------------------------------


def load_point_predictions(model: str, effort: str, cond: str, people: dict[int, tw.Person], pids: list[int]) -> dict[int, tw.Predictions]:
    recs = tw.load_records(tw.response_path(model, effort, cond))
    return {p: tw.parse_answers(recs[p]["text"], people[p]) for p in pids if p in recs}


def load_dist_predictions(model: str, effort: str, cond: str, people: dict[int, tw.Person], pids: list[int]) -> dict[int, dict[str, np.ndarray]]:
    recs = tw.load_records(tw.response_path(model, effort, f"dist_{cond}"))
    return {p: tw.parse_dist(recs[p]["text"], people[p]) for p in pids if p in recs}


def pool_medians(people: dict[int, tw.Person], pool: list[int]) -> dict[str, float]:
    vals = tw.population_values(people, pool)
    return {k: float(np.median(v)) for k, v in vals.items()}


def person_item_table(
    people: dict[int, tw.Person], pids: list[int], caps: dict[str, float], preds: dict[str, dict[int, tw.Predictions]],
    medians: dict[str, float], z: pd.Series,
) -> pd.DataFrame:
    """前 N 人的長表：真人（第 4 波、第 1-3 波）、各條件的預測、中位數基準，以及各自的準確度。只留完整的列。"""
    rows = []
    for pid in pids:
        for g, e in people[pid].entries:
            if e.truth is None or e.prior is None or e.id not in medians:
                continue
            if any(e.id not in preds[c].get(pid, {}) for c in preds):
                continue
            lo, hi = tw.scale_of(g, e, caps)
            row = {"pid": pid, "item": e.id, "qid": g.qid, "task": g.task, "type": item_type(g.qid), "kind": g.kind,
                   "truth": min(max(e.truth, lo), hi), "prior": min(max(e.prior, lo), hi), "z": float(z[pid])}
            row["acc_ret"] = tw.item_accuracy(e.prior, e.truth, lo, hi)
            row["acc_med"] = tw.item_accuracy(medians[e.id], e.truth, lo, hi)
            for c in preds:
                p = preds[c][pid][e.id]
                row[f"pred_{c}"] = min(max(p, lo), hi)
                row[f"acc_{c}"] = tw.item_accuracy(p, e.truth, lo, hi)
            rows.append(row)
    return pd.DataFrame(rows)


def item_summary(pi: pd.DataFrame, conds: list[str]) -> pd.DataFrame:
    """每題項（對這批人平均）的準確度、與基準和重答的差。"""
    cols = ["acc_ret", "acc_med", *[f"acc_{c}" for c in conds]]
    g = pi.groupby("item")
    out = g[cols].mean()
    out["n"] = g.size()
    out["task"] = g["task"].first()
    out["type"] = g["type"].first()
    out["kind"] = g["kind"].first()
    out["qid"] = g["qid"].first()
    for c in conds:
        out[f"err_{c}"] = 1 - out[f"acc_{c}"]
        out[f"vs_med_{c}"] = out[f"acc_{c}"] - out["acc_med"]
        out[f"vs_ret_{c}"] = out[f"acc_{c}"] - out["acc_ret"]
    if "A" in conds and "B" in conds:
        out["B_minus_A"] = out["acc_B"] - out["acc_A"]
    return out


# ----------------------------------------------------------------------------------------------
# 假設檢驗
# ----------------------------------------------------------------------------------------------


def h1_tests(items: pd.DataFrame, load: np.ndarray, conds: list[str], boot: ItemBoot) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for c in conds:
        out[c] = {
            "load_vs_AI_error": boot.corr(load, items[f"err_{c}"].to_numpy()),
            "load_vs_AI_minus_median(accuracy)": boot.corr(load, items[f"vs_med_{c}"].to_numpy()),
            "load_vs_AI_minus_retest(accuracy)": boot.corr(load, items[f"vs_ret_{c}"].to_numpy()),
        }
    out["controls"] = {
        "load_vs_retest_error": boot.corr(load, (1 - items["acc_ret"]).to_numpy()),
        "load_vs_median_error": boot.corr(load, (1 - items["acc_med"]).to_numpy()),
    }
    return out


def split_groups(items: pd.DataFrame, load: np.ndarray, conds: list[str], boot_seed: int, reps: int) -> dict[str, Any]:
    """依能力負荷中位數切高低兩組，各自報告準確度與相對基準的差（以題項重抽）。"""
    med = float(np.median(load))
    high = load >= med
    out: dict[str, Any] = {"median_load": round(med, 4), "n_high": int(high.sum()), "n_low": int((~high).sum())}
    series = {"retest": items["acc_ret"].to_numpy(), "median_baseline": items["acc_med"].to_numpy()}
    for c in conds:
        series[c] = items[f"acc_{c}"].to_numpy()
        series[f"{c}_minus_median"] = items[f"vs_med_{c}"].to_numpy()
    if "A" in conds and "B" in conds:
        series["B_minus_A"] = items["B_minus_A"].to_numpy()
    for name, mask in (("high", high), ("low", ~high)):
        b = ItemBoot.make(int(mask.sum()), reps, boot_seed)
        out[name] = {k: b.mean(v[mask]) for k, v in series.items()}
    # 高 − 低：兩組各自重抽（獨立）
    rng = np.random.default_rng(boot_seed + 1)
    hi_idx = rng.integers(0, int(high.sum()), (reps, int(high.sum())))
    lo_idx = rng.integers(0, int((~high).sum()), (reps, int((~high).sum())))
    out["high_minus_low"] = {}
    for k, v in series.items():
        point = v[high].mean() - v[~high].mean()
        draws = v[high][hi_idx].mean(axis=1) - v[~high][lo_idx].mean(axis=1)
        out["high_minus_low"][k] = _iv(float(point), draws)
    return out


def by_type_table(items: pd.DataFrame, load: pd.Series, conds: list[str], seed: int, reps: int) -> dict[str, Any]:
    out = {}
    for t, d in items.groupby("type"):
        b = ItemBoot.make(len(d), reps, seed)
        row = {"n_items": len(d), "mean_load": round(float(load[d.index].mean()), 4),
               "retest": b.mean(d["acc_ret"].to_numpy()), "median_baseline": b.mean(d["acc_med"].to_numpy())}
        for c in conds:
            row[c] = b.mean(d[f"acc_{c}"].to_numpy())
            row[f"{c}_minus_median"] = b.mean(d[f"vs_med_{c}"].to_numpy())
        if "A" in conds and "B" in conds:
            row["B_minus_A"] = b.mean(d["B_minus_A"].to_numpy())
            row["load_vs_B_minus_A"] = b.corr(load[d.index].to_numpy(), d["B_minus_A"].to_numpy()) if len(d) >= 8 else None
        out[t] = row
    return out


def by_task_table(items: pd.DataFrame, conds: list[str], seed: int, reps: int) -> dict[str, Any]:
    """17 個任務：題項數、平均能力負荷、AI 相對中位數基準的差；最後是任務層級的相關（只有 17 個點，僅供參考）。"""
    rows = {}
    for t, d in items.groupby("task"):
        b = ItemBoot.make(len(d), reps, seed)
        rows[t] = {"n_items": len(d), "mean_load_300": round(float(d["load_300"].mean()), 4), "mean_load_2058": round(float(d["load_2058"].mean()), 4),
                   "retest": round(float(d["acc_ret"].mean()), 4), "median_baseline": round(float(d["acc_med"].mean()), 4),
                   **{f"{c}_minus_median": b.mean(d[f"vs_med_{c}"].to_numpy()) for c in conds}}
    df = pd.DataFrame({t: {"load": r["mean_load_300"], **{c: r[f"{c}_minus_median"]["value"] for c in conds}} for t, r in rows.items()}).T
    corr = {c: round(spearman(df["load"].to_numpy(float), df[c].to_numpy(float)), 3) for c in conds}
    return {"tasks": rows, "spearman_task_load_vs_AI_minus_median": corr, "n_tasks": len(rows)}


def slope_comparison(
    pi: pd.DataFrame, items: pd.DataFrame, sign_out: pd.Series, load_300: pd.Series, conds: list[str], boot: ItemBoot
) -> dict[str, Any]:
    """H2 的離線版：高能力負荷題項上，AI 答案對綜合認知分數的斜率 vs 真人答案的斜率。

    方向由「不在前 300 人」的真人相關決定（sign_out），斜率在前 300 人上量；
    斜率單位 = 真人答案的標準差 / 認知分數 1 標準差。比值 = Σ(AI 斜率 × 方向) / Σ(真人斜率 × 方向)。
    """
    rows = []
    for item, d in pi.groupby("item"):
        if item not in items.index or np.isnan(sign_out.get(item, np.nan)):
            continue
        sd = float(d["truth"].std(ddof=0))
        z = d["z"].to_numpy(float)
        sgn = float(np.sign(sign_out[item]))
        row = {"item": item, "human": slope(d["truth"].to_numpy(float), z, sd) * sgn}
        for c in conds:
            row[c] = slope(d[f"pred_{c}"].to_numpy(float), z, sd) * sgn
        rows.append(row)
    s = pd.DataFrame(rows).set_index("item").reindex(items.index).dropna()
    high = load_300.reindex(s.index) >= float(np.median(load_300.reindex(items.index)))
    out: dict[str, Any] = {"n_items_high": int(high.sum()), "n_items_all": len(s)}
    for name, mask in (("high_load", high), ("low_load", ~high), ("all", high | ~high)):
        d = s[mask]
        b = ItemBoot.make(len(d), len(boot.idx), 5)
        block = {"human_slope": b.mean(d["human"].to_numpy())}
        for c in conds:
            ratio_draws = d[c].to_numpy()[b.idx].mean(axis=1) / d["human"].to_numpy()[b.idx].mean(axis=1)
            block[f"{c}_slope"] = b.mean(d[c].to_numpy())
            block[f"{c}_over_human"] = _iv(float(d[c].mean() / d["human"].mean()), ratio_draws)
        out[name] = block
    return out


def dist_item_table(
    people: dict[int, tw.Person], pids: list[int], pool: list[int], dist: dict[str, dict[int, dict[str, np.ndarray]]], eps: float,
) -> pd.DataFrame:
    """dist 模式：每題項「真實答案的平均機率」，AI 與基準（不在前 N 人的人的答案分布）。"""
    pop_counts: dict[str, np.ndarray] = {}
    for pid in pool:
        for g, e in people[pid].entries:
            if g.kind == "choice" and e.truth is not None:
                v = pop_counts.setdefault(e.id, np.zeros(len(g.options)))
                v[int(e.truth) - 1] += 1
    rows = []
    for pid in pids:
        for g, e in people[pid].entries:
            if g.kind != "choice" or e.truth is None or e.id not in pop_counts:
                continue
            y = int(e.truth) - 1
            probs = {c: dist[c].get(pid, {}).get(e.id) for c in dist}
            if any(p is None for p in probs.values()):
                continue
            pop = pop_counts[e.id] / pop_counts[e.id].sum()
            fl = lambda p: np.maximum(p, eps) / np.maximum(p, eps).sum()  # noqa: E731
            row = {"pid": pid, "item": e.id, "p_pop": float(fl(pop)[y])}
            for c, p in probs.items():
                row[f"p_{c}"] = float(fl(p)[y])
            rows.append(row)
    return pd.DataFrame(rows)


def dist_tests(dt: pd.DataFrame, load: pd.Series, conds: list[str], boot_seed: int, reps: int) -> dict[str, Any]:
    g = dt.groupby("item")
    s = g[[c for c in dt.columns if c.startswith("p_")]].mean()
    s["n"] = g.size()
    s = s[s["n"] >= MIN_N]
    s["load"] = load.reindex(s.index)
    s = s.dropna(subset=["load"])
    b = ItemBoot.make(len(s), reps, boot_seed)
    out: dict[str, Any] = {"n_items": len(s)}
    for c in conds:
        gain = (s[f"p_{c}"] - s["p_pop"]).to_numpy()
        out[c] = {"mean_p_true": round(float(s[f"p_{c}"].mean()), 4), "mean_gain_over_population": b.mean(gain),
                  "load_vs_p_true": b.corr(s["load"].to_numpy(), s[f"p_{c}"].to_numpy()),
                  "load_vs_gain_over_population": b.corr(s["load"].to_numpy(), gain)}
    out["population_mean_p_true"] = round(float(s["p_pop"].mean()), 4)
    out["load_vs_population_p_true"] = b.corr(s["load"].to_numpy(), s["p_pop"].to_numpy())
    return out


# ----------------------------------------------------------------------------------------------
# 主程式
# ----------------------------------------------------------------------------------------------


def fmt(d: dict[str, Any] | None, pct: bool = False) -> str:
    if d is None or d.get("value") is None:
        return "—"
    f = (lambda x: f"{x * 100:.1f}") if pct else (lambda x: f"{x:+.3f}")
    return f"{f(d['value'])} [{f(d['lo'])}, {f(d['hi'])}]"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--model", default=tw.MODEL)
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--reps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--floor", type=float, default=tw.DIST_FLOOR)
    parser.add_argument("--out", default="docs/experiments/ability_loading.json")
    args = parser.parse_args()
    conds = ["A", "B"]

    scores = load_scores()
    mine_all = rescored_scores(scores.index)
    scores_alt = scores.copy()
    scores_alt[["crt2", "numeracy", "finliteracy"]] = mine_all
    z_alt = composite(scores_alt)
    z_all = composite(scores)
    z_core = composite(scores, CORE_TESTS)
    people = tw.load_people()
    pids = sorted(people)[: args.n]
    pool = [p for p in sorted(people) if p not in set(pids)]
    caps = tw.open_caps(people.values())

    # 認知分數
    zs = zscores(scores)
    cog = {
        "tests": {n: {**{k: v for k, v in s.items() if k not in ("file", "col")}, "range": [0, s["max"]], "authors_file": f"wave {s['file']} scores.csv / {s['col']}",
                      "mean": round(float(scores[n].mean()), 3), "sd": round(float(scores[n].std(ddof=0)), 3), "n": int(scores[n].notna().sum())}
                  for n, s in COGNITIVE_TESTS.items()},
        "composite": "mean of z-scores of the 8 tests over 2058 persons, re-standardized",
        "cronbach_alpha_8_tests": round(cronbach_alpha(zs), 3),
        "mean_intercorrelation": round(float((zs.corr().to_numpy().sum() - len(zs.columns)) / (len(zs.columns) * (len(zs.columns) - 1))), 3),
        "corr_with_composite": {n: round(float(np.corrcoef(zs[n], z_all)[0, 1]), 3) for n in zs.columns},
        "corr_core3_vs_full_composite": round(float(np.corrcoef(z_core, z_all)[0, 1]), 3),
        "rescore_check": rescore_check(scores, mine_all),
        "rescore_note": "CRT-2: the authors' score disagrees with a lenient re-score on ~22% of persons (it counts e.g. 'Emily' vs 'emily' differently); "
                        "finliteracy: their key for QID37 does not match the question text. Main analysis uses the authors' scores; 'load_rescored' repeats H1 with our re-scores.",
    }

    # 能力負荷
    tab_300 = human_table(people, pids, caps)
    tab_all = human_table(people, sorted(people), caps)
    tab_out = human_table(people, pool, caps)
    L300, L2058, Lout = loadings(tab_300, z_all), loadings(tab_all, z_all), loadings(tab_out, z_all)
    L300_core = loadings(tab_300, z_core)
    L300_alt = loadings(tab_300, z_alt)

    # AI 預測與誤差
    preds = {c: load_point_predictions(args.model, args.effort, c, people, pids) for c in conds}
    medians = pool_medians(people, pool)
    pi = person_item_table(people, pids, caps, preds, medians, z_all)
    items = item_summary(pi, conds)
    items = items[items["n"] >= MIN_N]
    items = items.join(L300[["rho", "load"]].rename(columns={"rho": "rho_300", "load": "load_300"})).join(
        L2058[["rho", "load"]].rename(columns={"rho": "rho_2058", "load": "load_2058"})).join(
        Lout[["rho"]].rename(columns={"rho": "rho_out"})).join(L300_core[["load"]].rename(columns={"load": "load_core3"})).join(
        L300_alt[["load"]].rename(columns={"load": "load_rescored"}))
    items = items.dropna(subset=["load_300", "load_2058"])
    boot = ItemBoot.make(len(items), args.reps, args.seed)

    result: dict[str, Any] = {
        "experiment": "ability_loading", "offline": True, "api_calls": 0,
        "design": {
            "n_persons": len(pids), "pid_range": [pids[0], pids[-1]], "model": args.model, "effort": args.effort,
            "min_complete_persons_per_item": MIN_N, "n_items": len(items), "bootstrap": {"unit": "item", "reps": args.reps, "seed": args.seed},
            "load": "abs(Spearman(wave-4 human answer, composite cognitive z)); main = first 300 persons, robustness = all 2058",
            "ai_error": "1 - (1 - |pred - truth| / range), item-equal mean over the 300 persons; baseline = median of persons outside the 300",
            "type_rule": "ability: base rate, conjunction, probability matching, anchoring, denominator neglect; perception: QID288/289/290; preference: others",
            "split": "high = load_300 >= median(load_300)",
        },
        "cognitive": cog,
    }
    result["h1"] = {
        "load_300": h1_tests(items, items["load_300"].to_numpy(), conds, boot),
        "load_2058": h1_tests(items, items["load_2058"].to_numpy(), conds, boot),
        "load_rescored": h1_tests(items, items["load_rescored"].to_numpy(), conds, boot),
        "load_core3": h1_tests(items.dropna(subset=["load_core3"]), items.dropna(subset=["load_core3"])["load_core3"].to_numpy(), conds,
                               ItemBoot.make(int(items["load_core3"].notna().sum()), args.reps, args.seed)),
    }
    result["h3"] = {
        "load_300_vs_B_minus_A": boot.corr(items["load_300"].to_numpy(), items["B_minus_A"].to_numpy()),
        "load_2058_vs_B_minus_A": boot.corr(items["load_2058"].to_numpy(), items["B_minus_A"].to_numpy()),
        "mean_B_minus_A": boot.mean(items["B_minus_A"].to_numpy()),
    }
    result["split_high_low"] = split_groups(items, items["load_300"].to_numpy(), conds, args.seed, args.reps)
    result["split_high_low_load_2058"] = split_groups(items, items["load_2058"].to_numpy(), conds, args.seed, args.reps)
    result["by_type"] = by_type_table(items, items["load_300"], conds, args.seed, args.reps)
    result["by_type_without_pricing"] = by_type_table(items[items["task"] != tw.PRICING], items["load_300"], conds, args.seed, args.reps)
    result["by_task"] = by_task_table(items, conds, args.seed, args.reps)
    result["slope_comparison"] = slope_comparison(pi, items, Lout["rho"], items["load_300"], conds, boot)

    dist = {c: load_dist_predictions(args.model, args.effort, c, people, pids) for c in conds}
    if all(dist.values()):
        dt = dist_item_table(people, pids, pool, dist, args.floor)
        result["dist"] = {"load_300": dist_tests(dt, items["load_300"], conds, args.seed, args.reps),
                          "load_2058": dist_tests(dt, items["load_2058"], conds, args.seed, args.reps)}
    else:
        result["dist"] = None

    result["items"] = [
        {"item": i, "qid": r["qid"], "task": r["task"], "type": r["type"], "kind": r["kind"], "n": int(r["n"]),
         **{k: (None if pd.isna(r[k]) else round(float(r[k]), 4)) for k in ("rho_300", "load_300", "rho_2058", "load_2058", "rho_out", "acc_ret", "acc_med", "acc_A", "acc_B", "B_minus_A")}}
        for i, r in items.iterrows()
    ]
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(report(result))
    print(f"\n已寫入 {out}")
    return 0


def report(res: dict[str, Any]) -> str:
    L = []
    c = res["cognitive"]
    L.append(f"認知測驗 {len(c['tests'])} 個；α={c['cronbach_alpha_8_tests']}，平均相關 {c['mean_intercorrelation']}；核心 3 項與綜合分數 r={c['corr_core3_vs_full_composite']}")
    for k, v in c["rescore_check"].items():
        L.append(f"  重算 {k}：完全相同 {v['exact_match_share'] * 100:.1f}%，r={v['pearson_r']}")
    d = res["design"]
    L.append(f"\n題項 {d['n_items']} 個（每題至少 {d['min_complete_persons_per_item']} 人完整）")
    L.append("\nH1：能力負荷與 AI 誤差的 Spearman（題項重抽 95% 區間）")
    for key in ("load_300", "load_2058", "load_core3", "load_rescored"):
        for cond in ("A", "B"):
            h = res["h1"][key][cond]
            L.append(f"  {key:<11}{cond}  誤差 {fmt(h['load_vs_AI_error'])}   AI−中位數 {fmt(h['load_vs_AI_minus_median(accuracy)'])}   AI−重答 {fmt(h['load_vs_AI_minus_retest(accuracy)'])}")
        ctl = res["h1"][key]["controls"]
        L.append(f"  {key:<11}對照  重答誤差 {fmt(ctl['load_vs_retest_error'])}   中位數誤差 {fmt(ctl['load_vs_median_error'])}")
    L.append(f"\nH3：能力負荷與 B−A：{fmt(res['h3']['load_300_vs_B_minus_A'])}（300）；{fmt(res['h3']['load_2058_vs_B_minus_A'])}（2058）；B−A 平均 {fmt(res['h3']['mean_B_minus_A'])}")
    s = res["split_high_low"]
    L.append(f"\n高低能力負荷（中位數 {s['median_load']}；高 {s['n_high']} 題、低 {s['n_low']} 題）：準確度%")
    for name in ("high", "low", "high_minus_low"):
        v = s[name]
        L.append(f"  {name:<15}重答 {fmt(v['retest'], True)}  中位數 {fmt(v['median_baseline'], True)}  A {fmt(v['A'], True)}  B {fmt(v['B'], True)}  A−中位數 {fmt(v['A_minus_median'], True)}  B−中位數 {fmt(v['B_minus_median'], True)}")
    L.append("\n分類型")
    for t, v in res["by_type"].items():
        L.append(f"  {t:<11}{v['n_items']:>4} 題 平均負荷 {v['mean_load']}  A−中位數 {fmt(v['A_minus_median'], True)}  B−中位數 {fmt(v['B_minus_median'], True)}  B−A {fmt(v['B_minus_A'], True)}")
    sl = res["slope_comparison"]
    L.append("\nH2 離線：答案對認知分數的斜率（真人答案 SD / 認知 SD；方向取自不在前 300 人的真人）")
    for name in ("high_load", "low_load"):
        v = sl[name]
        L.append(f"  {name:<10}真人 {fmt(v['human_slope'])}  A {fmt(v['A_slope'])}  B {fmt(v['B_slope'])}   A/真人 {fmt(v['A_over_human'])}  B/真人 {fmt(v['B_over_human'])}")
    if res.get("dist"):
        dd = res["dist"]["load_300"]
        L.append(f"\ndist：真實答案的機率 vs 能力負荷（{dd['n_items']} 個選擇題項）")
        for cond in ("A", "B"):
            v = dd[cond]
            L.append(f"  {cond}  平均 {v['mean_p_true']}  比基準高 {fmt(v['mean_gain_over_population'])}  負荷×機率 {fmt(v['load_vs_p_true'])}  負荷×(比基準高) {fmt(v['load_vs_gain_over_population'])}")
    return "\n".join(L)


if __name__ == "__main__":
    raise SystemExit(main())

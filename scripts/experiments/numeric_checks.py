"""數值檢查（事先登錄）：G2a 標準化效果量、G2b 處分效果 PGR − PLR（代理人 vs 真實客戶）、G4 下單金額的整數堆積。
設計與事先登錄的規則：docs/numeric-checks.md（階段 1 先寫定規則與程式；階段 2 才施測）。

只讀既有的結果檔，不呼叫 LLM、不連網：
- G2a：outputs/survey/be_*（行為經濟學現象，Haiku）、data/indicators/be_*（人類分布）、data/indicators/phenomena.yaml。
- G2b、G4 的代理人：outputs/invest/*（多日投資模擬的 run.json、decisions.jsonl）。
- G2b、G4 的真實客戶：data/raw/glasgow_far_trans/（FAR-Trans，只用 2018 到 2021 年，排除 DH 客戶）。

用法：
    uv run python scripts/experiments/numeric_checks.py --dry-run            # 只印資料盤點（筆數、run、客戶數），不算任何目標統計
    uv run python scripts/experiments/numeric_checks.py [--part g2a,g2b,g4]  # 階段 2：施測，寫 docs/experiments/numeric_checks.json

硬性範圍：真實資料的日期晚於 2021-12-31 的列一律不讀進來（分塊讀取時就丟掉），並在計算前斷言；DH 客戶排除，名單由
far_horizon.double_holdout 在 panel.parquet 的群上產生（會核對 configs/far_trans.lock.json 的指紋）。輸出只有彙總，沒有客戶 ID。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from invest.metrics import EPS, disposition_counts, load_run  # noqa: E402
from survey.indicators import INDICATORS_DIR, load_indicator  # noqa: E402

SURVEY_OUT = ROOT / "outputs" / "survey"
INVEST_OUT = ROOT / "outputs" / "invest"
RAW_DIR = ROOT / "data" / "raw" / "glasgow_far_trans" / "x" / "FAR-Trans"
CURATED = ROOT / "data" / "curated" / "far_trans"
OUT_JSON = ROOT / "docs" / "experiments" / "numeric_checks.json"
BE_DOCS = ROOT / "docs" / "behavioral-econ"

# ---------------------------------------------------------------------------------------------
# 事先寫定的常數（改動要在 docs/numeric-checks.md 記一筆偏離）
# ---------------------------------------------------------------------------------------------
SEED = 0
REPS = 2000
CI_LEVEL = 95.0
PERSONA_SET = "tw-adult-v2"
SIM_N = 300
EFFORTS = ("medium", "high", "low")  # 第一個是主要檔位
PRIMARY_EFFORT = "medium"
REPRO_TOL = 0.0015  # 重算的原始效果和 docs/behavioral-econ/<檔位>.md 的差距上限（文件取 3 位小數）

CUTOFF = pd.Timestamp("2021-12-31")  # FAR-Trans 只用到這一天（2022 年是測試期，不碰）
OPEN_DATE = pd.Timestamp("2018-01-02")  # 期初載入日（不是下單）
W_FULL = (pd.Timestamp("2018-01-03"), CUTOFF)
W_2020 = (pd.Timestamp("2020-01-02"), pd.Timestamp("2020-07-06"))  # taiex_replay 第 1 到 120 天對應的真實日期
STALE_DAYS = 7  # 帳面部位的價格：當日或之前最近一個收盤價，不得超過 7 個日曆日，否則剔除並計數
UNIT_EPS = 1e-9  # 與 far_panel.UNIT_EPS 相同
MIN_REALISED = 5  # G2b：已實現部位至少 5 個才算得出來
MIN_AGENT_ORDERS = 100  # G4：共同支撐內的代理人買單至少 100 筆
MIN_BAND_N = 30  # G4：金額量級帶，兩邊都至少 30 筆才納入
MAX_SIG = 2  # 「整數」＝有效位數 ≤ 2
TWD_PER_EUR = 34.0  # 只用來決定「金額大小」的量級帶（不換算金額本身，換算會破壞整數）
MIN_BAND = 2  # 量級帶下限：相當於 100 歐元以上（10^2）
MAX_BAND = 8  # 量級帶上限（含以上）
CAT_NAME = {0: "stock", 1: "fund", 2: "bond"}
CAT_CODE = {"Stock": 0, "MTF": 1, "Bond": 2}


# =============================================================================================
# 共用：bootstrap 與摘要
# =============================================================================================

def pct_ci(draws: np.ndarray, level: float = CI_LEVEL) -> tuple[float, float]:
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    if not len(d):
        return float("nan"), float("nan")
    a = (100 - level) / 2
    lo, hi = np.percentile(d, [a, 100 - a])
    return float(lo), float(hi)


def summarize(point: float, draws: np.ndarray) -> dict[str, float | None]:
    lo, hi = pct_ci(draws)
    return {"value": _f(point), "lo": _f(lo), "hi": _f(hi), "finite_share": _f(float(np.isfinite(draws).mean())) if len(draws) else None}


def _f(x: Any) -> float | None:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def excludes_zero(lo: float | None, hi: float | None) -> bool:
    return lo is not None and hi is not None and (lo > 0 or hi < 0)


def sign(x: float | None) -> int:
    return 0 if x is None or x == 0 else (1 if x > 0 else -1)


# =============================================================================================
# G2a：標準化效果量
# =============================================================================================
# 定義（細節見 docs/numeric-checks.md 第 3.1 節）
# - 比例型（share_diff）：Cohen's h = 2·asin(√p_b) − 2·asin(√p_a)；p 是該選項的比例（人類：targets.csv；模擬：各人格機率的平均）。
# - 有序型（mean_diff）：Cohen's d = (m_b − m_a) ÷ √((s_a² + s_b²) / 2)；m、s 用選項序號（1 起算，與人類同一組分箱）從分布算。
#   模擬的主要 s = 「彙總分布」的標準差（各人格的機率向量取平均，等於每人依自己的機率抽一次答案的調查）；
#   敏感度：s_between = 各人格期望位置的標準差（下限）、s_mode = 各人格最可能選項的位置的標準差。
# - 人類的區間：依各條件人數對分布做多項式重抽；模擬的區間：以人格為單位重抽（兩個條件同一批人格）。


def cohens_h(p_a: Any, p_b: Any) -> Any:
    return phi(p_b) - phi(p_a)


def phi(p: Any) -> Any:
    return 2.0 * np.arcsin(np.sqrt(np.clip(p, 0.0, 1.0)))


def dist_moments(dist: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """分布（最後一軸是選項）的平均與變異數。"""
    m = dist @ scores
    v = dist @ (scores ** 2) - m * m
    return m, np.maximum(v, 0.0)


def cohens_d(m_a: Any, v_a: Any, m_b: Any, v_b: Any) -> Any:
    """b − a 的標準化差，分母是兩個條件變異數的平均的平方根（兩條件人數接近，等權）。變異數為 0 時回傳 nan。"""
    with np.errstate(invalid="ignore", divide="ignore"):
        denom = np.sqrt((np.asarray(v_a, float) + np.asarray(v_b, float)) / 2.0)
        return np.where(denom > 0, (np.asarray(m_b, float) - np.asarray(m_a, float)) / np.where(denom > 0, denom, 1.0), np.nan)


@dataclass(frozen=True)
class Phen:
    id: str
    name: str
    kind: str  # share_diff／mean_diff／share
    qkey: str
    option: str | None
    a: str | None
    b: str | None

    @property
    def standardisable(self) -> bool:
        return self.kind in ("share_diff", "mean_diff")


def load_phens(path: Path | None = None) -> list[Phen]:
    raw = yaml.safe_load((path or INDICATORS_DIR / "phenomena.yaml").read_text(encoding="utf-8")) or []
    out = []
    for p in raw:
        e = p["effect"]
        out.append(Phen(p["id"], p.get("name", p["id"]), e["type"], e["question"], e.get("option"), e.get("a"), e.get("b")))
    return out


def survey_run_dir(ind_id: str, effort: str, n: int = SIM_N) -> Path:
    return SURVEY_OUT / f"{ind_id}_{PERSONA_SET}_narrative_distribution_base_n{n}_f-roleplay_e-{effort}"


def load_sim_probs(run_dir: Path, ask_options: tuple[str, ...], qkey: str) -> tuple[list[str], np.ndarray]:
    """每位人格在 ask_options 上的機率向量（和 survey.bootstrap.run_matrix 相同的正規化）。"""
    ids, rows = [], []
    for line in (run_dir / "responses.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        ans = (r.get("answer") or {}).get(qkey)
        if ans is None:
            continue
        if isinstance(ans, str):
            vec = np.zeros(len(ask_options))
            vec[ask_options.index(ans)] = 1.0
        else:
            vec = np.array([max(float(ans.get(o, 0)), 0.0) for o in ask_options])
            vec = vec / vec.sum() if vec.sum() > 0 else vec
        ids.append(r["persona_id"])
        rows.append(vec)
    return ids, np.array(rows)


def human_dist(ind, qkey: str) -> np.ndarray:
    q = next(q for q in ind.questions if q.key == qkey)
    raw = ind.targets[(qkey, "total", "總計")]
    vec = np.array([raw.get(o, 0.0) for o in q.ask_options], float)
    return vec / vec.sum()


def sim_scales(P_a: np.ndarray, P_b: np.ndarray, w: np.ndarray, kind: str, scores: np.ndarray, opt: int | None) -> dict[str, np.ndarray]:
    """P_a、P_b：(U, k) 以人格全集 U 為列（缺的人格補 0，權重為 0）；w：(R, U) 每次重抽的人格權重（已含共同人格遮罩）。
    回傳每次重抽的原始效果與標準化效果。w 全為 1 就是點估計。"""
    sw = w.sum(1)
    da, db = (w @ P_a) / sw[:, None], (w @ P_b) / sw[:, None]
    if kind == "share_diff":
        pa, pb = da[:, opt], db[:, opt]
        return {"raw": pb - pa, "std": cohens_h(pa, pb)}
    ma, va = dist_moments(da, scores)
    mb, vb = dist_moments(db, scores)
    out = {"raw": mb - ma, "std": cohens_d(ma, va, mb, vb)}
    # 敏感度：只換分母（分子仍是彙總分布的平均差）。between＝各人格期望位置的變異（把每位人格當成只給一個「平均答案」）；
    # mode＝各人格最可能選項的位置的變異（貪婪解碼式的單一答案）。兩者的變異都不大於彙總分布的變異，所以標準化效果較大。
    for tag, ea, eb in (("std_between", P_a @ scores, P_b @ scores),
                        ("std_mode", scores[np.argmax(P_a, 1)], scores[np.argmax(P_b, 1)])):
        mea, meb = (w @ ea) / sw, (w @ eb) / sw
        vea, veb = (w @ (ea ** 2)) / sw - mea ** 2, (w @ (eb ** 2)) / sw - meb ** 2
        out[tag] = cohens_d_raw(mb - ma, np.maximum(vea, 0.0), np.maximum(veb, 0.0))
    return out


def cohens_d_raw(raw: Any, v_a: Any, v_b: Any) -> Any:
    """分子用分布平均的差（和主要口徑相同的原始效果），分母用另一種變異數估計。"""
    with np.errstate(invalid="ignore", divide="ignore"):
        denom = np.sqrt((np.asarray(v_a, float) + np.asarray(v_b, float)) / 2.0)
        return np.where(denom > 0, np.asarray(raw, float) / np.where(denom > 0, denom, 1.0), np.nan)


def human_scales(p_a: np.ndarray, p_b: np.ndarray, n_a: int, n_b: int, kind: str, scores: np.ndarray, opt: int | None,
                 rng: np.random.Generator, reps: int) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """人類的點估計與重抽（對各條件的分布做多項式重抽）。"""
    def one(da: np.ndarray, db: np.ndarray) -> dict[str, np.ndarray]:
        da, db = np.atleast_2d(da), np.atleast_2d(db)
        if kind == "share_diff":
            return {"raw": db[:, opt] - da[:, opt], "std": cohens_h(da[:, opt], db[:, opt])}
        ma, va = dist_moments(da, scores)
        mb, vb = dist_moments(db, scores)
        return {"raw": mb - ma, "std": cohens_d(ma, va, mb, vb)}

    point = {k: float(v[0]) for k, v in one(p_a, p_b).items()}
    draws = one(rng.multinomial(n_a, p_a, size=reps) / n_a, rng.multinomial(n_b, p_b, size=reps) / n_b)
    return point, draws


def classify_ratios(raw_ci: tuple[float | None, float | None], std_ci: tuple[float | None, float | None]) -> str:
    """倍數（模擬 ÷ 人類）兩個尺度的類別。區間都是 95%。
    A：標準化倍數的下界 > 1，原始倍數的上界 < 1（標準化把「偏弱」翻成「偏強」）。
    B：兩個尺度的上界都 < 1（兩個尺度都偏弱，含方向相反）。
    C：兩個尺度的下界都 > 1（兩個尺度都偏強）。
    D：其他（至少一個尺度的區間跨過 1）→ 無法判定。"""
    (rl, rh), (sl, sh) = raw_ci, std_ci
    if None in (rl, rh, sl, sh):
        return "D"
    if sl > 1 and rh < 1:
        return "A"
    if sh < 1 and rh < 1:
        return "B"
    if sl > 1 and rl > 1:
        return "C"
    return "D"


def parse_doc_effects(text: str) -> dict[str, float]:
    """docs/behavioral-econ/<檔位>.md 的表格：現象名稱 → 模擬的原始效果（第 4 欄的第一個數字）。"""
    out = {}
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 6 and (m := re.match(r"^([+-]?\d+\.\d+)\s*\[", cells[3])):
            out[cells[0]] = float(m.group(1).replace("−", "-"))
    return out


def g2a_one_effort(phens: list[Phen], effort: str, reps: int, seed: int) -> dict[str, Any]:
    """一個推理檔位的全部結果。需要 outputs/survey/be_* 與 data/indicators/be_*。"""
    docs = parse_doc_effects((BE_DOCS / f"{effort}.md").read_text(encoding="utf-8")) if (BE_DOCS / f"{effort}.md").exists() else {}
    cache: dict[str, tuple[Any, list[str], np.ndarray]] = {}

    def sim(ind_id: str, qkey: str):
        if ind_id not in cache:
            ind = load_indicator(ind_id)
            q = next(q for q in ind.questions if q.key == qkey)
            ids, P = load_sim_probs(survey_run_dir(ind_id, effort), q.ask_options, qkey)
            cache[ind_id] = (ind, ids, P)
        return cache[ind_id]

    std_phens = [p for p in phens if p.standardisable]
    universe = sorted({pid for p in std_phens for c in (p.a, p.b) for pid in sim(c, p.qkey)[1]})
    pos = {pid: i for i, pid in enumerate(universe)}
    U = len(universe)
    rng = np.random.default_rng([seed, 1])
    idx = rng.integers(0, U, size=(reps, U))
    boot_w = np.stack([np.bincount(r, minlength=U) for r in idx]).astype(float)  # (R, U) 全部現象共用同一批重抽的人格
    h_rng = np.random.default_rng([seed, 2])

    rows: dict[str, Any] = {}
    draws_all: dict[str, dict[str, np.ndarray]] = {}
    for p in std_phens:
        ind_a, ids_a, Pa = sim(p.a, p.qkey)
        ind_b, ids_b, Pb = sim(p.b, p.qkey)
        q = next(q for q in ind_a.questions if q.key == p.qkey)
        k = len(q.ask_options)
        scores = np.arange(1, k + 1, dtype=float)
        opt = q.ask_options.index(p.option) if p.kind == "share_diff" else None
        Fa, Fb = np.zeros((U, k)), np.zeros((U, k))
        ma, mb = np.zeros(U), np.zeros(U)
        for ids, P, F, m in ((ids_a, Pa, Fa, ma), (ids_b, Pb, Fb, mb)):
            ii = np.array([pos[i] for i in ids])
            F[ii], m[ii] = P, 1.0
        common = ma * mb  # 兩個條件都有答案的人格
        w_point = common[None, :].copy()
        sim_point = {kk: float(v[0]) for kk, v in sim_scales(Fa, Fb, w_point, p.kind, scores, opt).items()}
        sim_draws = sim_scales(Fa, Fb, boot_w * common[None, :], p.kind, scores, opt)
        pa, pb = human_dist(ind_a, p.qkey), human_dist(ind_b, p.qkey)
        n_a, n_b = int(ind_a.survey["n"]), int(ind_b.survey["n"])
        h_point, h_draws = human_scales(pa, pb, n_a, n_b, p.kind, scores, opt, h_rng, reps)
        with np.errstate(invalid="ignore", divide="ignore"):
            ratios = {s: sim_draws[s] / h_draws["std" if s.startswith("std") else "raw"] for s in sim_draws}
            ratio_pt = {s: sim_point[s] / h_point["std" if s.startswith("std") else "raw"] for s in sim_point}
        rcls = classify_ratios(pct_ci(ratios["raw"]), pct_ci(ratios["std"]))
        sd_h = _f(h_point["raw"] / h_point["std"]) if p.kind == "mean_diff" else None
        sd_s = _f(sim_point["raw"] / sim_point["std"]) if p.kind == "mean_diff" else None
        rows[p.id] = {
            "name": p.name, "kind": p.kind, "conditions": [p.a, p.b], "n_personas": int(common.sum()), "human_n": [n_a, n_b],
            "effect": {"human": summarize(h_point["raw"], h_draws["raw"]), "sim": summarize(sim_point["raw"], sim_draws["raw"])},
            "standardised": {"human": summarize(h_point["std"], h_draws["std"]), "sim": summarize(sim_point["std"], sim_draws["std"])},
            "ratio_raw": summarize(ratio_pt["raw"], ratios["raw"]),
            "ratio_std": summarize(ratio_pt["std"], ratios["std"]),
            "pooled_sd": {"human": sd_h, "sim": sd_s, "human_over_sim": _f(sd_h / sd_s) if sd_h and sd_s else None},
            "sensitivity": ({s: {"sim_std": summarize(sim_point[s], sim_draws[s]), "ratio_std": summarize(ratio_pt[s], ratios[s])}
                             for s in ("std_between", "std_mode")} if p.kind == "mean_diff" else None),
            "class": rcls,
            "reversed": bool(sim_point["raw"] < 0),
            "doc_effect": docs.get(p.name), "doc_gap": _f(sim_point["raw"] - docs[p.name]) if p.name in docs else None,
        }
        draws_all[p.id] = {"raw": ratios["raw"], "std": ratios["std"]}
    # 彙總：類別次數、倍數中位數（每次重抽取各現象倍數的中位數）
    agg = {}
    for label, members in (("all13", [p.id for p in std_phens]), ("d10", [p.id for p in std_phens if p.kind == "mean_diff"])):
        classes = [rows[i]["class"] for i in members]
        med = {s: np.nanmedian(np.stack([draws_all[i][s] for i in members]), axis=0) for s in ("raw", "std")}
        med_pt = {s: float(np.nanmedian([rows[i][f"ratio_{s}"]["value"] for i in members if rows[i][f"ratio_{s}"]["value"] is not None])) for s in ("raw", "std")}
        agg[label] = {"n": len(members), "classes": {c: classes.count(c) for c in "ABCD"},
                      "median_ratio_raw": summarize(med_pt["raw"], med["raw"]), "median_ratio_std": summarize(med_pt["std"], med["std"]),
                      "same_direction_n": sum(1 for i in members if not rows[i]["reversed"])}
    return {"effort": effort, "phenomena": rows, "aggregate": agg,
            "repro_gate": {"tol": REPRO_TOL, "max_abs_gap": _f(max((abs(r["doc_gap"]) for r in rows.values() if r["doc_gap"] is not None), default=float("nan"))),
                           "n_checked": sum(1 for r in rows.values() if r["doc_gap"] is not None)}}


def g2a_sentence(agg: dict[str, Any]) -> dict[str, str]:
    """事先寫定的句子規則（第 3.1 節）：以 10 個有序型現象為準（比例型的 h 沒有變異數項，不能檢驗變異數放大的說法）。"""
    d10 = agg["d10"]
    c = d10["classes"]
    n = d10["n"]
    maj = n // 2 + 1
    if c["A"] >= maj:
        s = "標準化倍數大於 1、原始倍數小於 1（多數現象）"
    elif c["B"] >= maj:
        s = "兩個尺度的倍數都小於 1（多數現象）"
    elif c["C"] >= maj:
        s = "兩個尺度的倍數都大於 1（多數現象）"
    else:
        s = "混合：沒有任何一類達到多數，逐一描述"
    return {"sentence": s, "majority_threshold": str(maj), "classes": json.dumps(c)}


# =============================================================================================
# G2b：處分效果 PGR − PLR（Odean 1998）
# =============================================================================================
# 每個有賣出的日子，對賣出前持有的每一檔：賣掉的 → 已實現（價格高於平均成本是 RG，低於是 RL）；沒賣的 → 帳面（PG、PL）。
# 價格等於平均成本的不計。PGR = RG/(RG+PG)，PLR = RL/(RL+PL)。每檔每天算一次，與專案 src/invest/metrics.py 相同。

def classify_gl(ref: np.ndarray, avg: np.ndarray) -> np.ndarray:
    """+1 獲利、−1 虧損、0 持平（與 invest.metrics 相同的 EPS）。"""
    ref, avg = np.asarray(ref, float), np.asarray(avg, float)
    return np.where(ref > avg + EPS, 1, np.where(ref < avg - EPS, -1, 0))


def count_odean(rows: pd.DataFrame) -> pd.DataFrame:
    """rows 欄位：unit、realised（bool）、ref（比較價格）、avg_cost。回傳每個 unit 的 RG、RL、PG、PL。
    ref 為 nan 的列不計（呼叫端先統計剔除數）。"""
    r = rows[np.isfinite(rows["ref"].to_numpy(float))]
    gl = classify_gl(r["ref"].to_numpy(), r["avg_cost"].to_numpy())
    real = r["realised"].to_numpy(bool)
    d = pd.DataFrame({"unit": r["unit"].to_numpy(), "RG": real & (gl > 0), "RL": real & (gl < 0), "PG": ~real & (gl > 0), "PL": ~real & (gl < 0)})
    return d.groupby("unit")[["RG", "RL", "PG", "PL"]].sum().astype(float)


def pgr_plr_of(c: np.ndarray | pd.Series | dict) -> dict[str, float]:
    v = np.asarray([c[k] for k in ("RG", "RL", "PG", "PL")], float) if isinstance(c, (dict, pd.Series)) else np.asarray(c, float)
    rg, rl, pg, pl = v
    pgr = rg / (rg + pg) if rg + pg else float("nan")
    plr = rl / (rl + pl) if rl + pl else float("nan")
    return {"RG": rg, "RL": rl, "PG": pg, "PL": pl, "PGR": pgr, "PLR": plr, "diff": pgr - plr}


def boot_diff(arr: np.ndarray, reps: int, seed: int, chunk_cells: int = 4_000_000) -> np.ndarray:
    """arr：(單位數, 4) 的 RG、RL、PG、PL。以單位為單位重抽，回傳每次的 PGR − PLR（未定義為 nan）。
    單位數 × 重抽次數不大時一次抽完（與 invest.metrics.bootstrap_disposition 逐位相同）。"""
    rng = np.random.default_rng(seed)
    n = len(arr)
    if n == 0:
        return np.full(reps, np.nan)
    step = reps if reps * n <= chunk_cells else max(1, chunk_cells // max(n, 1))
    out = []
    done = 0
    while done < reps:
        c = min(step, reps - done)
        idx = rng.integers(0, n, size=(c, n))
        s = arr[idx].sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out.append(s[:, 0] / (s[:, 0] + s[:, 2]) - s[:, 1] / (s[:, 1] + s[:, 3]))
        done += c
    return np.concatenate(out)


def boot_unit_mean(arr: np.ndarray, reps: int, seed: int) -> tuple[float, np.ndarray]:
    """每個單位各自的 PGR − PLR（兩個分母都 > 0 才有定義），再對有定義的單位取平均；以單位重抽。"""
    with np.errstate(invalid="ignore", divide="ignore"):
        per = arr[:, 0] / (arr[:, 0] + arr[:, 2]) - arr[:, 1] / (arr[:, 1] + arr[:, 3])
    ok = np.isfinite(per)
    rng = np.random.default_rng(seed)
    n = len(arr)
    draws = np.full(reps, np.nan)
    for r in range(reps):
        i = rng.integers(0, n, size=n)
        v = per[i][ok[i]]
        draws[r] = v.mean() if len(v) else np.nan
    return (float(per[ok].mean()) if ok.any() else float("nan")), draws


def g2b_group(arr: np.ndarray, reps: int, seed: int) -> dict[str, Any]:
    """一組（代理人或真實客戶）的主要結果與規則檢查。arr：(單位數, 4)。"""
    tot = pgr_plr_of(arr.sum(0))
    draws = boot_diff(arr, reps, seed)
    lo, hi = pct_ci(draws)
    n_real = tot["RG"] + tot["RL"]
    ok = bool(n_real >= MIN_REALISED and tot["RG"] + tot["PG"] > 0 and tot["RL"] + tot["PL"] > 0 and np.isfinite(draws).mean() >= 0.9)
    um, ud = boot_unit_mean(arr, min(reps, 1000), seed + 100)
    return {"units": int(len(arr)), "counts": {k: int(tot[k]) for k in ("RG", "RL", "PG", "PL")}, "PGR": _f(tot["PGR"]), "PLR": _f(tot["PLR"]),
            "diff": summarize(tot["diff"], draws), "computable": ok, "realised_positions": int(n_real),
            "unit_mean": summarize(um, ud)}, draws


def g2b_verdict(agent: dict[str, Any], real: dict[str, Any], diff_draws: np.ndarray | None) -> dict[str, str]:
    """事先寫定的決策樹（docs/numeric-checks.md 3.2）。"""
    if not agent["computable"]:
        return {"label": "無法判定", "why": "代理人的事件數不足（已實現部位 < 5，或有一邊分母為 0，或重抽有定義的比例 < 90%）"}
    if not real["computable"]:
        return {"label": "無法判定", "why": "真實客戶的事件數不足"}
    a, r = agent["diff"], real["diff"]
    a_ex, r_ex = excludes_zero(a["lo"], a["hi"]), excludes_zero(r["lo"], r["hi"])
    if not r_ex:
        return {"label": "無法判定", "why": "真實客戶的 PGR − PLR 區間含 0，沒有可對照的方向"}
    if a_ex and sign(a["value"]) == sign(r["value"]):
        return {"label": "成功", "why": "方向一致，兩個區間都不含 0"}
    if a_ex:
        return {"label": "較差", "why": "方向相反，兩個區間都不含 0"}
    lo, hi = pct_ci(diff_draws) if diff_draws is not None else (float("nan"), float("nan"))
    smaller = (r["value"] > 0 and lo > 0) or (r["value"] < 0 and hi < 0)  # diff_draws = 真實 − 代理人；區間排除 0 且代理人的值較接近 0
    if smaller:
        return {"label": "未達門檻", "why": "代理人的區間含 0，且比真實客戶顯著偏小"}
    return {"label": "無法判定", "why": "代理人的區間含 0，也不能和真實客戶區分"}


# ---- 代理人 --------------------------------------------------------------------------------

def agent_position_rows(decisions: list[dict[str, Any]]) -> pd.DataFrame:
    """賣出日的每個持股一列（unit = persona_id；ref = 當日價格）。與 invest.metrics.disposition_counts 的計法相同。"""
    rows = []
    for d in decisions:
        ex = d.get("execution") or {}
        sold = {f["asset"] for f in (ex.get("fills") or []) if f["side"] == "sell"}
        if not sold:
            continue
        for asset, pos in (ex.get("positions_before") or {}).items():
            if pos["shares"] <= 0:
                continue
            rows.append((d["persona_id"], asset in sold, pos["price"], pos["avg_cost"]))
    return pd.DataFrame(rows, columns=["unit", "realised", "ref", "avg_cost"])


def agent_counts_by_persona(decisions: list[dict[str, Any]], all_units: list[str]) -> pd.DataFrame:
    c = count_odean(agent_position_rows(decisions)) if decisions else pd.DataFrame(columns=["RG", "RL", "PG", "PL"], dtype=float)
    return c.reindex(all_units).fillna(0.0)


def check_against_project(decisions: list[dict[str, Any]]) -> bool:
    """共用計數函式和專案 invest.metrics.disposition_counts 的逐人格計數相同（階段 2 對每個 run 都檢查）。"""
    ref = disposition_counts(decisions)
    units = sorted({d["persona_id"] for d in decisions})
    mine = agent_counts_by_persona(decisions, units)
    theirs = (ref.groupby("persona_id")[["RG", "RL", "PG", "PL"]].sum().reindex(units).fillna(0.0).astype(float)
              if len(ref) else pd.DataFrame(0.0, index=units, columns=["RG", "RL", "PG", "PL"]))
    return bool(np.array_equal(mine.to_numpy(), theirs.to_numpy()))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def run_roles(meta: dict[str, Any]) -> dict[str, Any]:
    """依 run.json 的設定決定這個 run 屬於哪些集合（規則寫在 docs/numeric-checks.md 2.2）。"""
    cfg = meta.get("config", {})
    tag = str(cfg.get("tag") or "")
    llm = meta.get("agent_kind") == "llm"
    haiku = not cfg.get("model")
    complete = bool(meta.get("days") and meta.get("days_done") == meta.get("days"))
    pilot = "pilot" in tag.lower()
    knob = tag.lower().startswith("knob")
    default_cards = (cfg.get("segments") == "segments" and not cfg.get("tendencies") and not cfg.get("style") and cfg.get("mask") is True
                     and not knob)
    market_ok = cfg.get("market") in ("synthetic_cycle", "taiex_replay")
    a3 = bool(llm and haiku and complete and not pilot and default_cards and market_ok)
    return {"llm": llm, "haiku": haiku, "complete": complete, "pilot": pilot, "knob": knob, "default_cards": default_cards,
            "a3": a3, "market": cfg.get("market")}


A1_RUN = "synthetic_cycle_dall_llm-emedium_mem-full_rf10-k3"  # 報告 5.11 的主實驗（build_appendix_e.py 的預設）
A2_RUN = "taiex_replay_dall_x2_llm-ehigh_mem-ledger_c0"  # 日曆對齊 2020 年、sim-vs-real 的 C0 對照


def list_invest_runs(base: Path = INVEST_OUT) -> list[dict[str, Any]]:
    out = []
    for d in sorted(base.glob("*")):
        p = d / "run.json"
        if not p.exists():
            continue
        meta = json.loads(p.read_text(encoding="utf-8"))
        roles = run_roles(meta)
        if not roles["llm"]:
            continue  # 假代理人（mock）不納入
        out.append({"run_id": d.name, "dir": d, "meta": meta, "roles": roles, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()[:16]})
    return out


def agent_sets(runs: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    by = {r["run_id"]: r for r in runs}
    sets = {"A1": [by[A1_RUN]] if A1_RUN in by else [], "A2": [by[A2_RUN]] if A2_RUN in by else [],
            "A3": [r for r in runs if r["roles"]["a3"]]}
    return sets


# ---- 真實客戶 ------------------------------------------------------------------------------

class Closes:
    """每個 ISIN 的收盤價序列，查「當日或之前最近一個收盤價」。"""

    def __init__(self, cp: pd.DataFrame):
        self.s: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        cp = cp.sort_values(["ISIN", "date"])
        days = cp["date"].values.astype("datetime64[D]").astype(np.int64)
        px = cp["closePrice"].to_numpy(float)
        for isin, lo, hi in _runs(cp["ISIN"].to_numpy()):
            self.s[isin] = (days[lo:hi], px[lo:hi])

    def asof(self, isin: str, day: int, stale: int = STALE_DAYS) -> float:
        s = self.s.get(isin)
        if s is None:
            return float("nan")
        i = int(np.searchsorted(s[0], day, side="right")) - 1
        return float(s[1][i]) if i >= 0 and day - s[0][i] <= stale else float("nan")


def _runs(a: np.ndarray):
    start = 0
    for i in range(1, len(a) + 1):
        if i == len(a) or a[i] != a[start]:
            yield a[start], start, i
            start = i


def odean_position_rows(tr: pd.DataFrame, closes: Closes, win: tuple[pd.Timestamp, pd.Timestamp]) -> tuple[pd.DataFrame, dict[str, int]]:
    """真實客戶：逐日重建平均成本（同日先賣後買），在「窗口內、有行為賣出的日子」對賣出前持有的每一檔記一列。

    tr 欄位：cid、date、isin、side（0 賣、1 買）、units、value、is_open（期初載入）、cat。
    回傳：賣出日的持股列（cid、date、isin、cat、cost_open、realised、avg_cost、sale_price、close）與診斷計數。
    歷史從 tr 的第一天算起（窗口只決定哪些賣出日要記錄），所以窗口前的買進會進平均成本。"""
    tr = tr.sort_values(["cid", "date", "side"], kind="stable")
    cid = tr["cid"].to_numpy()
    day = tr["date"].values.astype("datetime64[D]").astype(np.int64)
    isin = tr["isin"].to_numpy()
    cat_of = dict(zip(tr["isin"].to_numpy(), tr["cat"].to_numpy()))  # 同一個 ISIN 只有一個類別
    side, units, value = tr["side"].to_numpy(), tr["units"].to_numpy(float), tr["value"].to_numpy(float)
    is_open = tr["is_open"].to_numpy(bool)
    lo, hi = (int(w.to_datetime64().astype("datetime64[D]").astype(np.int64)) for w in win)
    n = len(tr)
    out: list[tuple] = []
    diag = {"sale_days": 0, "sells_without_position": 0}
    i = 0
    while i < n:
        j = i
        while j < n and cid[j] == cid[i]:
            j += 1
        pos: dict[str, list] = {}  # isin → [units, avg_cost, 有過行為買進]
        k = i
        while k < j:
            d, m = day[k], k
            while m < j and day[m] == d:
                m += 1
            sells: dict[str, list[float]] = {}
            if lo <= d <= hi:
                for r in range(k, m):
                    if side[r] == 0 and not is_open[r] and units[r] > 0 and math.isfinite(value[r]):
                        s = sells.setdefault(isin[r], [0.0, 0.0])
                        s[0] += units[r]
                        s[1] += value[r]
            if sells:
                diag["sale_days"] += 1
                for a in sells:
                    if a not in pos or pos[a][0] <= UNIT_EPS:
                        diag["sells_without_position"] += 1
                for a, (u, avg, beh) in pos.items():
                    if u <= UNIT_EPS:
                        continue
                    sp = sells[a][1] / sells[a][0] if a in sells else float("nan")
                    out.append((cid[k], d, a, cat_of[a], not beh, a in sells, avg, sp, closes.asof(a, int(d))))
            for r in range(k, m):
                if not (units[r] > 0 and math.isfinite(value[r])):
                    continue
                price = value[r] / units[r]
                p = pos.setdefault(isin[r], [0.0, 0.0, False])
                if side[r] == 1:
                    if p[0] <= UNIT_EPS:
                        p[0], p[1], p[2] = 0.0, 0.0, False
                    p[1] = (p[1] * p[0] + price * units[r]) / (p[0] + units[r])
                    p[0] += units[r]
                    p[2] = p[2] or not is_open[r]
                elif p[0] > UNIT_EPS:
                    left = p[0] - units[r]
                    p[0] = left if left > UNIT_EPS * max(1.0, p[0]) else 0.0
            k = m
        i = j
    df = pd.DataFrame(out, columns=["cid", "day", "isin", "cat", "cost_open", "realised", "avg_cost", "sale_price", "close"])
    df["date"] = pd.to_datetime(df["day"], unit="D")
    return df.drop(columns="day"), diag


def real_variant_counts(rows: pd.DataFrame, cid_to_unit: dict[int, int], all_units: np.ndarray, *, stock_only: bool = True,
                        drop_cost_open: bool = False, realised_ref: str = "sale", win: tuple[pd.Timestamp, pd.Timestamp] = W_FULL
                        ) -> tuple[np.ndarray, dict[str, int]]:
    """把賣出日的持股列依變體算成 (群數, 4) 的 RG、RL、PG、PL，並回報剔除數（價格缺值）。"""
    r = rows[(rows["date"] >= win[0]) & (rows["date"] <= win[1])]
    if stock_only:
        r = r[r["cat"] == 0]
    if drop_cost_open:
        r = r[~r["cost_open"]]
    ref = np.where(r["realised"].to_numpy(bool) & (realised_ref == "sale"), r["sale_price"].to_numpy(float), r["close"].to_numpy(float))
    d = pd.DataFrame({"unit": r["cid"].map(cid_to_unit).to_numpy(), "realised": r["realised"].to_numpy(bool), "ref": ref,
                      "avg_cost": r["avg_cost"].to_numpy(float)})
    dropped = int((~np.isfinite(d["ref"].to_numpy(float))).sum())
    c = count_odean(d).reindex(all_units).fillna(0.0)
    return c.to_numpy(), {"positions": int(len(d)), "dropped_missing_price": dropped}


# =============================================================================================
# G4：下單金額的整數堆積
# =============================================================================================
# 全部用「整數分」算有效位數（不用浮點數的小數）。有效位數 ≤ 2 ＝ 整數（例如 50,000、25,000、1,200）。
# 量級帶 = floor(log10(金額 ÷ 匯率)) 的十進位（代理人用 TWD ÷ 34 換成歐元當量；只用來決定量級帶，不換算金額本身）。

def to_cents(x: Any) -> np.ndarray:
    return np.rint(np.asarray(x, float) * 100.0).astype(np.int64)


def _digits(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, np.int64)
    n = np.ones(c.shape, np.int64)
    for k in range(1, 18):
        n += c >= 10 ** k
    return n


def strip_zeros(cents: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """去掉尾端的 0：回傳（尾端 0 的個數，去掉後的整數）。金額 ≤ 0 的回傳 0。"""
    cur = np.maximum(np.asarray(cents, np.int64), 0).copy()
    tz = np.zeros(cur.shape, np.int64)
    for _ in range(17):
        m = (cur > 0) & (cur % 10 == 0)
        tz += m
        cur = np.where(m, cur // 10, cur)
    return tz, cur


def sig_digits(cents: np.ndarray) -> np.ndarray:
    _, s = strip_zeros(cents)
    return np.where(s > 0, _digits(np.maximum(s, 1)), 0)


def last_sig_digit(cents: np.ndarray) -> np.ndarray:
    _, s = strip_zeros(cents)
    return np.where(s > 0, s % 10, -1)


def units_digit(cents: np.ndarray) -> np.ndarray:
    """整數部分的個位數（金額 ≥ 1 才有意義）。"""
    return (np.asarray(cents, np.int64) // 100) % 10


def is_heaped(cents: np.ndarray, max_sig: int = MAX_SIG) -> np.ndarray:
    s = sig_digits(cents)
    return (s > 0) & (s <= max_sig)


def econ_band(amount: np.ndarray, currency: str) -> np.ndarray:
    """金額大小的量級帶（歐元當量的 floor(log10)）。"""
    a = np.asarray(amount, float)
    eur = a / TWD_PER_EUR if currency == "TWD" else a
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(eur > 0, np.floor(np.log10(np.where(eur > 0, eur, 1.0))), -99).astype(int)


def unit_matrix(unit: np.ndarray, all_units: np.ndarray, col: np.ndarray, ncol: int, weight: np.ndarray | None = None) -> np.ndarray:
    """(單位數, ncol) 的計數矩陣；all_units 是有序的單位全集（含沒有任何單的單位，重抽時要算進去）。"""
    pos = np.searchsorted(all_units, unit)
    m = np.zeros((len(all_units), ncol))
    np.add.at(m, (pos, col), 1.0 if weight is None else weight)
    return m


def boot_matrix_sums(mats: list[np.ndarray], reps: int, seed: int, chunk_cells: int = 2_000_000):
    """對共用同一批單位的多個矩陣（單位數 × ?）做單位重抽，逐次產生各矩陣的加總。"""
    n = mats[0].shape[0]
    rng = np.random.default_rng(seed)
    step = reps if reps * n <= chunk_cells else max(1, chunk_cells // max(n, 1))
    done = 0
    while done < reps:
        c = min(step, reps - done)
        idx = rng.integers(0, n, size=(c, n))
        yield [m[idx].sum(axis=1) for m in mats]  # 各 (c, ?)
        done += c


def std_share(n_b: np.ndarray, k_b: np.ndarray, w: np.ndarray) -> np.ndarray:
    """量級帶標準化的整數比例：Σ w_b · k_b/n_b（沒有觀察的帶不計並重新正規化）。n_b、k_b 的最後一軸是量級帶。"""
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(n_b > 0, k_b / np.where(n_b > 0, n_b, 1), np.nan)
    ok = np.isfinite(share)
    num = np.where(ok, share * w, 0.0).sum(-1)
    den = np.where(ok, w, 0.0).sum(-1)
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def common_bands(n_agent: np.ndarray, n_real: np.ndarray, bands: np.ndarray) -> np.ndarray:
    """兩邊都至少 MIN_BAND_N 筆、且量級帶 ≥ MIN_BAND 的量級帶（只看筆數，不看整數與否）。"""
    return (n_agent >= MIN_BAND_N) & (n_real >= MIN_BAND_N) & (bands >= MIN_BAND)


def g4_compare(agent: dict[str, np.ndarray], real: dict[str, np.ndarray], reps: int, seed: int) -> dict[str, Any]:
    """代理人 vs 真實客戶的整數比例差（量級帶標準化，權重 = 代理人在共同支撐內的筆數比例）。

    agent、real：unit（單位 ID，陣列）、cents、band（量級帶）。回傳點估計、區間與規則檢查。"""
    bands = np.arange(MIN_BAND, MAX_BAND + 1)  # 量級帶 2 到 8（8 以上併入 8）
    all_a, all_r = np.unique(agent["unit"]), np.unique(real["unit"])
    ba, br = (np.where(x["band"] >= MIN_BAND, np.minimum(x["band"], MAX_BAND) - MIN_BAND, -1) for x in (agent, real))
    nb = len(bands)
    ka = ba >= 0
    kr = br >= 0
    hs_a, hs_r = is_heaped(agent["cents"]), is_heaped(real["cents"])
    Na = unit_matrix(agent["unit"][ka], all_a, ba[ka], nb)
    Ka = unit_matrix(agent["unit"][ka], all_a, ba[ka], nb, hs_a[ka].astype(float))
    Nr = unit_matrix(real["unit"][kr], all_r, br[kr], nb)
    Kr = unit_matrix(real["unit"][kr], all_r, br[kr], nb, hs_r[kr].astype(float))
    cb = common_bands(Na.sum(0), Nr.sum(0), bands)
    w = np.where(cb, Na.sum(0), 0.0)
    w = w / w.sum() if w.sum() else w
    n_agent_common = int(Na.sum(0)[cb].sum())
    ok = bool(cb.sum() >= 1 and n_agent_common >= MIN_AGENT_ORDERS)
    res: dict[str, Any] = {"common_bands": [int(b) for b in bands[cb]], "agent_orders_in_common": n_agent_common,
                           "real_in_common": int(Nr.sum(0)[cb].sum()), "computable": ok}
    if not ok:
        return {**res, "label": "無法判定"}
    pa = float(std_share(Na.sum(0), Ka.sum(0), w))
    pr = float(std_share(Nr.sum(0), Kr.sum(0), w))
    da, dr = [], []
    for (na_s, ka_s) in boot_matrix_sums([Na, Ka], reps, seed):
        da.append(std_share(na_s, ka_s, w))
    for (nr_s, kr_s) in boot_matrix_sums([Nr, Kr], reps, seed + 1):
        dr.append(std_share(nr_s, kr_s, w))
    da, dr = np.concatenate(da), np.concatenate(dr)
    diff = da - dr
    lo, hi = pct_ci(diff)
    label = "成功" if lo > 0 else ("較差" if hi < 0 else "未達門檻")
    return {**res, "agents": summarize(pa, da), "real": summarize(pr, dr), "diff": summarize(pa - pr, diff), "label": label}


def pooled_share(unit: np.ndarray, cents: np.ndarray, mask: np.ndarray, reps: int, seed: int, max_sig: int = MAX_SIG) -> dict[str, Any]:
    """沒有標準化的整數比例（mask 內的筆數），以單位重抽。"""
    u, c = unit[mask], cents[mask]
    all_u = np.unique(unit)
    if not len(c):
        return {"n": 0}
    h = is_heaped(c, max_sig)
    col = np.zeros(len(c), int)
    N, K = unit_matrix(u, all_u, col, 1), unit_matrix(u, all_u, col, 1, h.astype(float))
    point = float(K.sum() / N.sum())
    d = np.concatenate([ks / ns for ns, ks in boot_matrix_sums([N, K], reps, seed)]).ravel()
    return {"n": int(len(c)), "units": int(len(all_u)), "share": summarize(point, d)}


def digit_dist(unit: np.ndarray, digit: np.ndarray, ncol: int, reps: int, seed: int, offset: int = 0) -> dict[str, Any]:
    """最後有效位數（1–9）或個位數（0–9）的分布，單位重抽的區間。"""
    all_u = np.unique(unit)
    col = digit - offset
    ok = (col >= 0) & (col < ncol)
    M = unit_matrix(unit[ok], all_u, col[ok], ncol)
    tot = M.sum(0)
    out = []
    draws = np.concatenate([s / s.sum(1, keepdims=True) for (s,) in boot_matrix_sums([M], reps, seed)])
    for i in range(ncol):
        lo, hi = pct_ci(draws[:, i])
        out.append({"digit": i + offset, "share": _f(tot[i] / tot.sum()), "lo": _f(lo), "hi": _f(hi)})
    return {"n": int(tot.sum()), "dist": out}


def g4_verdict_headline(primary: dict[str, Any], fund: dict[str, Any] | None) -> str:
    """標題句：主要比較（全部買進）與基金買進層的標籤一致才下結論；不一致就寫「取決於層」。"""
    if primary.get("label") == "無法判定":
        return "無法判定"
    if fund is None or fund.get("label") == "無法判定":
        return primary["label"] + "（基金層無法判定，只能寫全部買進）"
    return primary["label"] if primary["label"] == fund["label"] else "取決於層"


# =============================================================================================
# 資料載入（真實客戶）
# =============================================================================================

def load_real(raw_dir: Path = RAW_DIR, curated: Path = CURATED, cutoff: pd.Timestamp = CUTOFF) -> dict[str, Any]:
    """讀 FAR-Trans：只留 ≤ cutoff 的列、排除 DH 與沒有面板群的客戶。回傳 trades、closes 資料與盤點數字。"""
    import far_horizon as fh  # noqa: PLC0415  （重依賴在函式內才 import）
    import far_panel as fp  # noqa: PLC0415

    if raw_dir.resolve() == fp.RAW_DIR.resolve():
        import os  # noqa: PLC0415
        if os.environ.get("FAR_TRANS_SKIP_SHA") != "1":
            fp.verify_raw(raw_dir)
    tx = pd.concat([ch[ch["timestamp"] <= cutoff] for ch in pd.read_csv(
        raw_dir / "transactions.csv", parse_dates=["timestamp"], chunksize=200_000,
        usecols=["customerID", "ISIN", "transactionType", "timestamp", "totalValue", "units"])], ignore_index=True)
    cp = pd.concat([ch[ch["timestamp"] <= cutoff] for ch in pd.read_csv(
        raw_dir / "close_prices.csv", parse_dates=["timestamp"], chunksize=200_000)], ignore_index=True).rename(columns={"timestamp": "date"})
    ai = pd.read_csv(raw_dir / "asset_information.csv", parse_dates=["timestamp"])
    assert tx["timestamp"].max() <= cutoff and cp["date"].max() <= cutoff, "資料超出 2021-12-31"
    cust = pd.read_parquet(curated / "customers.parquet", columns=["customerID", "cid"])
    panel = pd.read_parquet(curated / "panel.parquet", columns=["cid", "cluster"]).drop_duplicates("cid")
    dh = fh.double_holdout(panel["cluster"].to_numpy())  # 會核對 configs/far_trans.lock.json 的指紋
    cid_map = cust.set_index("customerID")["cid"]
    cluster_map = panel.set_index("cid")["cluster"]
    t = tx.rename(columns={"timestamp": "date", "ISIN": "isin", "totalValue": "value"})
    t["cid"] = t["customerID"].map(cid_map)
    t["cluster"] = t["cid"].map(cluster_map)
    n_all = len(t)
    no_cluster = t["cluster"].isna() | t["cid"].isna()
    t = t[~no_cluster]
    is_dh = t["cluster"].isin(dh)
    cats = ai.sort_values("timestamp").groupby("ISIN").tail(1).set_index("ISIN")["assetCategory"].map(CAT_CODE)
    t = t[~is_dh].copy()
    t["cat"] = t["isin"].map(cats).fillna(-1).astype(int)
    t["side"] = (t["transactionType"] == "Buy").astype(np.int8)
    t["is_open"] = t["date"] == OPEN_DATE
    t["cid"], t["cluster"] = t["cid"].astype(np.int64), t["cluster"].astype(np.int64)
    assert t["date"].max() <= cutoff
    info = {"transactions_total_to_2021": int(n_all), "dropped_no_panel_cluster": int(no_cluster.sum()), "dropped_dh": int(is_dh.sum()),
            "transactions_used": int(len(t)), "customers_used": int(t["cid"].nunique()), "clusters_used": int(t["cluster"].nunique()),
            "dh_clusters": int(len(dh)), "panel_clusters": int(panel["cluster"].nunique()), "close_price_rows": int(len(cp)),
            "unknown_category_rows": int((t["cat"] < 0).sum())}
    return {"trades": t[["cid", "cluster", "date", "isin", "side", "units", "value", "is_open", "cat"]].reset_index(drop=True),
            "closes": Closes(cp), "info": info}


def load_agent_orders(run: dict[str, Any], valid_only: bool = False) -> pd.DataFrame:
    """代理人的買單（金額是代理人自己選的；賣出只選比例，所以不納入）。"""
    rows = []
    for d in read_jsonl(run["dir"] / "decisions.jsonl"):
        if valid_only and not d.get("valid"):
            continue
        for o in d.get("orders") or []:
            if o.get("side") == "buy" and float(o.get("amount") or 0) > 0:
                rows.append((d["persona_id"], float(o["amount"]), bool(d.get("valid"))))
    return pd.DataFrame(rows, columns=["unit", "amount", "valid"])


# =============================================================================================
# 盤點與主程式
# =============================================================================================

def inventory() -> dict[str, Any]:
    """只印資料的筆數與結構，不算任何目標統計（不印 RG／RL／PG／PL、整數比例、位數分布、效果量）。"""
    inv: dict[str, Any] = {}
    phens = load_phens()
    inv["phenomena"] = {"total": len(phens), "standardisable": [p.id for p in phens if p.standardisable],
                        "not_standardisable": [p.id for p in phens if not p.standardisable]}
    sim_rows = []
    for effort in EFFORTS:
        miss, n_rows = [], []
        for p in phens:
            if not p.standardisable:
                continue
            for c in (p.a, p.b):
                d = survey_run_dir(c, effort)
                f = d / "responses.jsonl"
                if not f.exists():
                    miss.append(c)
                    continue
                ind = load_indicator(c)
                q = next(q for q in ind.questions if q.key == p.qkey)
                ids, P = load_sim_probs(d, q.ask_options, p.qkey)
                n_rows.append(len(ids))
                human_dist(ind, p.qkey)
        sim_rows.append({"effort": effort, "conditions_found": len(n_rows), "missing": miss,
                         "personas_min": min(n_rows) if n_rows else None, "personas_max": max(n_rows) if n_rows else None})
    inv["survey_runs"] = sim_rows
    inv["docs_effect_tables"] = {e: len(parse_doc_effects((BE_DOCS / f"{e}.md").read_text(encoding="utf-8"))) for e in EFFORTS if (BE_DOCS / f"{e}.md").exists()}
    runs = list_invest_runs()
    table = []
    for r in runs:
        dec = read_jsonl(r["dir"] / "decisions.jsonl")
        n_buy = n_sell = 0
        for d in dec:
            for o in d.get("orders") or []:
                n_buy += o.get("side") == "buy" and float(o.get("amount") or 0) > 0
                n_sell += o.get("side") == "sell"
        meta = r["meta"]
        table.append({"run_id": r["run_id"], "sha256_16": r["sha256"], "market": r["roles"]["market"], "model": meta["config"].get("model") or "haiku",
                      "effort": meta["config"].get("effort"), "memory": meta["config"].get("memory"), "agents": len(meta["agents"]),
                      "personas": len({a["persona_id"] for a in meta["agents"]}), "days_done": meta["days_done"], "days": meta["days"],
                      "decisions": len(dec), "buy_orders": int(n_buy), "sell_orders": int(n_sell),
                      "complete": r["roles"]["complete"], "pilot": r["roles"]["pilot"], "default_cards": r["roles"]["default_cards"], "A3": r["roles"]["a3"]})
    inv["invest_runs"] = table
    sets = agent_sets(runs)
    inv["agent_sets"] = {k: [r["run_id"] for r in v] for k, v in sets.items()}
    try:
        real = load_real()
        inv["real"] = real["info"]
        t = real["trades"]
        w = t[(t["date"] >= W_FULL[0]) & (~t["is_open"])]
        inv["real"].update({"behavioural_buys_2018_2021": int((w["side"] == 1).sum()), "behavioural_sells_2018_2021": int((w["side"] == 0).sum()),
                            "behavioural_buys_by_category": {CAT_NAME.get(c, str(c)): int(((w["side"] == 1) & (w["cat"] == c)).sum()) for c in sorted(w["cat"].unique())},
                            "behavioural_sells_in_2020_window": int(((w["side"] == 0) & (w["date"] >= W_2020[0]) & (w["date"] <= W_2020[1])).sum()),
                            "opening_load_rows": int(t["is_open"].sum()), "date_min": str(t["date"].min().date()), "date_max": str(t["date"].max().date())})
    except FileNotFoundError as e:  # 沒有原始資料的電腦
        inv["real"] = {"error": str(e)}
    return inv


def print_inventory(inv: dict[str, Any]) -> None:
    print("== 現象 ==")
    print(json.dumps(inv["phenomena"], ensure_ascii=False))
    print("== 行為經濟學 run（outputs/survey，n=300）==")
    for r in inv["survey_runs"]:
        print(json.dumps(r, ensure_ascii=False))
    print("docs 效果表列數:", json.dumps(inv["docs_effect_tables"], ensure_ascii=False))
    print("== 多日模擬 run（LLM；不含 mock）==")
    for r in inv["invest_runs"]:
        print(json.dumps(r, ensure_ascii=False))
    print("== 代理人集合 ==")
    print(json.dumps(inv["agent_sets"], ensure_ascii=False, indent=1))
    print("== 真實客戶（FAR-Trans，≤ 2021-12-31，排除 DH）==")
    print(json.dumps(inv["real"], ensure_ascii=False, indent=1))


def run_g2b(runs: list[dict[str, Any]], runs_sets: dict[str, list[dict[str, Any]]], real: dict[str, Any], reps: int, seed: int) -> dict[str, Any]:
    """G2b 全部結果。"""
    trades, closes = real["trades"], real["closes"]
    units = np.sort(trades["cluster"].unique())
    cid_to_unit = trades.drop_duplicates("cid").set_index("cid")["cluster"].to_dict()
    diag_all = {}
    rows_full, d1 = odean_position_rows(trades, closes, W_FULL)
    rows_2020, d2 = odean_position_rows(trades, closes, W_2020)
    diag_all.update({"W_FULL": d1, "W_2020": d2})

    def agent_arr(rs: list[dict[str, Any]]) -> tuple[np.ndarray, bool]:
        decisions, ok = [], True
        for r in rs:
            dec = read_jsonl(r["dir"] / "decisions.jsonl")
            ok &= check_against_project(dec)
            decisions += dec
        pers = sorted({d["persona_id"] for d in decisions})
        return agent_counts_by_persona(decisions, pers).to_numpy(), ok

    out: dict[str, Any] = {"real_diag": diag_all, "pairs": {}, "per_run": {}}
    real_variants = {
        "primary": dict(),
        "s1_close_for_realised": dict(realised_ref="close"),
        "s2_drop_open_cost": dict(drop_cost_open=True),
        "s3_all_assets": dict(stock_only=False),
    }
    real_res: dict[tuple[str, str], tuple[dict[str, Any], np.ndarray, dict[str, int]]] = {}
    for wname, (rows, win) in {"W_FULL": (rows_full, W_FULL), "W_2020": (rows_2020, W_2020)}.items():
        for vname, kw in real_variants.items():
            arr, dg = real_variant_counts(rows, cid_to_unit, units, win=win, **kw)
            res, draws = g2b_group(arr, reps, seed + 1)
            real_res[(wname, vname)] = (res, draws, dg)
    out["real"] = {f"{w}/{v}": {**res, "diagnostics": dg} for (w, v), (res, _d, dg) in real_res.items()}
    pairs = {"A1_vs_W_FULL": ("A1", "W_FULL"), "A2_vs_W_2020": ("A2", "W_2020"), "A3_vs_W_FULL": ("A3", "W_FULL")}
    for pname, (aset, wname) in pairs.items():
        rs = runs_sets.get(aset, [])
        if not rs:
            out["pairs"][pname] = {"error": "找不到代理人 run"}
            continue
        arr, same = agent_arr(rs)
        ares, adraws = g2b_group(arr, reps, seed)
        rres, rdraws, _ = real_res[(wname, "primary")]
        diff = rdraws - adraws
        out["pairs"][pname] = {"runs": [r["run_id"] for r in rs], "agents": ares, "real": rres, "matches_project_counts": same,
                               "real_minus_agents": summarize(rres["diff"]["value"] - ares["diff"]["value"], diff),
                               "verdict": g2b_verdict(ares, rres, diff)}
        # 敏感度：真實的其他變體對同一組代理人
        out["pairs"][pname]["real_variants"] = {v: {"diff": real_res[(wname, v)][0]["diff"], "unit_mean": real_res[(wname, v)][0]["unit_mean"],
                                                    "verdict": g2b_verdict(ares, real_res[(wname, v)][0], real_res[(wname, v)][1] - adraws)}
                                                for v in real_variants}
    for r in runs:  # 描述用：每個 LLM run 各自的結果（含部分完成的 knob run），不下判定
        arr, same = agent_arr([r])
        res, _ = g2b_group(arr, reps, seed)
        out["per_run"][r["run_id"]] = {"complete": r["roles"]["complete"], "days_done": r["meta"]["days_done"], "matches_project_counts": same,
                                      "counts": res["counts"], "diff": res["diff"], "computable": res["computable"]}
    return out


def run_g4(runs_sets: dict[str, list[dict[str, Any]]], real: dict[str, Any], reps: int, seed: int) -> dict[str, Any]:
    t = real["trades"]
    buys = t[(t["side"] == 1) & (~t["is_open"]) & (t["date"] >= W_FULL[0])].copy()
    buys = buys[np.isfinite(buys["value"]) & (buys["value"] > 0)]
    out: dict[str, Any] = {"real_buys": int(len(buys)), "sets": {}}
    strata = {"all": buys, "stock": buys[buys["cat"] == 0], "fund": buys[buys["cat"] == 1], "bond": buys[buys["cat"] == 2]}

    def real_arr(df: pd.DataFrame, agg_order: bool = False) -> dict[str, np.ndarray]:
        if agg_order:
            df = df.groupby(["cid", "cluster", "isin", "date"], as_index=False)["value"].sum()
        return {"unit": df["cluster"].to_numpy(), "cents": to_cents(df["value"].to_numpy()), "band": econ_band(df["value"].to_numpy(), "EUR")}

    for sname in ("A3", "A1", "A2"):
        rs = runs_sets.get(sname, [])
        if not rs:
            out["sets"][sname] = {"error": "找不到代理人 run"}
            continue
        orders = pd.concat([load_agent_orders(r) for r in rs], ignore_index=True)
        ag = {"unit": orders["unit"].to_numpy(), "cents": to_cents(orders["amount"].to_numpy()), "band": econ_band(orders["amount"].to_numpy(), "TWD")}
        res = {"runs": [r["run_id"] for r in rs], "agent_orders": int(len(orders)), "invalid_orders": int((~orders["valid"]).sum()), "strata": {}}
        for stname, df in strata.items():
            res["strata"][stname] = g4_compare(ag, real_arr(df), reps, seed)
        res["headline"] = g4_verdict_headline(res["strata"]["all"], res["strata"].get("fund"))
        if sname == "A3":
            res["sensitivity"] = {
                "valid_orders_only": g4_compare({k: v[orders["valid"].to_numpy()] for k, v in ag.items()}, real_arr(strata["all"]), reps, seed),
                "real_aggregated_by_customer_isin_day": g4_compare(ag, real_arr(strata["all"], agg_order=True), reps, seed),
            }
            amt = orders["amount"].to_numpy()
            ra = strata["all"]
            res["unstandardised"] = {
                "agents_min1000": pooled_share(ag["unit"], ag["cents"], amt >= 1000, reps, seed),
                "real_min1000": pooled_share(ra["cluster"].to_numpy(), to_cents(ra["value"].to_numpy()), ra["value"].to_numpy() >= 1000, reps, seed + 1),
                "agents_max1sig": pooled_share(ag["unit"], ag["cents"], amt >= 1000, reps, seed, max_sig=1),
                "real_max1sig": pooled_share(ra["cluster"].to_numpy(), to_cents(ra["value"].to_numpy()), ra["value"].to_numpy() >= 1000, reps, seed + 1, max_sig=1),
            }
            rs_stock = strata["stock"]
            res["real_units_stock_buys"] = pooled_share(rs_stock["cluster"].to_numpy(), to_cents(rs_stock["units"].to_numpy()),
                                                        rs_stock["units"].to_numpy() >= 100, reps, seed + 2)
            # 最後有效位數與個位數的分布（金額 ≥ 1,000 的買單）
            m_a, m_r = amt >= 1000, ra["value"].to_numpy() >= 1000
            ca, cr = ag["cents"][m_a], to_cents(ra["value"].to_numpy()[m_r])
            res["last_digit"] = {
                "last_nonzero": {"agents": digit_dist(ag["unit"][m_a], last_sig_digit(ca), 9, reps, seed, offset=1),
                                 "real": digit_dist(ra["cluster"].to_numpy()[m_r], last_sig_digit(cr), 9, reps, seed + 1, offset=1)},
                "units_place": {"agents": digit_dist(ag["unit"][m_a], units_digit(ca), 10, reps, seed),
                                "real": digit_dist(ra["cluster"].to_numpy()[m_r], units_digit(cr), 10, reps, seed + 1)}}
        out["sets"][sname] = res
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="只印資料盤點，不算任何目標統計")
    ap.add_argument("--part", default="g2a,g2b,g4")
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", default=str(OUT_JSON))
    args = ap.parse_args()

    if args.dry_run:
        print_inventory(inventory())
        return 0

    parts = set(args.part.split(","))
    result: dict[str, Any] = {"meta": {"seed": args.seed, "reps": args.reps, "ci": CI_LEVEL, "primary_effort": PRIMARY_EFFORT,
                                       "cutoff": str(CUTOFF.date()), "registration": "docs/numeric-checks.md"}}
    if "g2a" in parts:
        phens = load_phens()
        result["g2a"] = {e: g2a_one_effort(phens, e, args.reps, args.seed) for e in EFFORTS}
        result["g2a"]["sentence"] = {e: g2a_sentence(result["g2a"][e]["aggregate"]) for e in EFFORTS}
        result["g2a"]["not_standardised"] = [p.id for p in phens if not p.standardisable]
    if parts & {"g2b", "g4"}:
        runs = list_invest_runs()
        sets = agent_sets(runs)
        real = load_real()
        result["real_inventory"] = real["info"]
        if "g2b" in parts:
            result["g2b"] = run_g2b(runs, sets, real, args.reps, args.seed)
        if "g4" in parts:
            result["g4"] = run_g4(sets, real, args.reps, args.seed)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"寫入 {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

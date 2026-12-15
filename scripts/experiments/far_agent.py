"""FAR-Trans 階段 7：把 AI 代理人（Haiku）放到和階段 6 聯合行動模型同一把尺上，並測試「整合」。
設計與事先登錄的規則：docs/far-trans-agent.md。階段 6 的程式（far_joint 與其他 far_*.py）只 import、不修改。

    uv run --with scikit-learn --with lightgbm --with pyarrow python scripts/experiments/far_agent_export.py val      # 匯出驗證期各層的機率向量
    uv run python scripts/experiments/far_agent.py --stage pilot|val                                                  # 第一步：先導與驗證期校準（付費，上限 2 美元）
    uv run python scripts/experiments/far_agent.py --stage test --confirm-final                                       # 第二步：2022 抽樣，一次（上限 6 美元）

單位 = 有交易的客戶週（y_trade = 1，main = 非 DH）。計分 S2 到 S6（條件階段，不含 S1），指標 = 每列條件負對數似然（nats）的平均。
四個臂都經過同一個「截斷格式 → 展開 → 地板 → 計分器」：R 簡單規則、M 模型、A 代理人（只看簡單規則看得到的資訊）、AM 代理人加模型的估計。
這個檔案不載入面板；面板與各層的完整機率向量由 far_agent_export.py 先匯出成 JSONL。
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import far_joint as fj  # noqa: E402  （計分器、地板、選項集常數；只 import）

ROOT = fj.ROOT
DEFAULT_OUT_DIR = ROOT / "outputs" / "far_agent"
OUT_DIR = DEFAULT_OUT_DIR
OUT_JSON = ROOT / "docs" / "experiments" / "far_agent.json"
PROMPT_ID = "far_agent/forecast"
MODEL = "claude-haiku-5-5"
EFFORT = "high"
MAX_TOKENS = 16000  # 思考加 JSON；足夠大，避免思考把 JSON 截斷
REPS, BOOT_SEED = 2000, 42

STAGES5 = ("S2", "S3", "S4", "S5", "S6")
S2_NAMES = tuple(fj.S2_CHOICES)
S4_NAMES = ("b0", "b1", "b2", "b3", "b4")
S6_NAMES = tuple(fj.S6_CHOICES)
OTHER_BUY = tuple(fj.OTHER_BUY)
OTHER_SELL = fj.OTHER_SELL
K_NAMED = 10  # S3、S5 最多點名幾個
POP_LIST, OWN_LIST, HOLD_LIST = 30, 20, 25  # 候選清單：人氣前 30 + 自己交易過的 20；持倉清單最多 25 檔
ARMS = ("A", "AM")
TIERS = ("R", "M")

# 格式規則（登錄）
SUM_TOL = 0.02  # 機率總和與 1 差在這之內：視為 1，不記錄
SUM_RANGE = (0.5, 2.0)  # 總和在這個範圍內：正規化並記錄；範圍外：這個階段無效
# 校準格點（登錄）：p ← (1 − λ)·正規化(p^τ) + λ·均勻（均勻 = 完整選項集）
TAUS = (1.0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.15, 1.3, 1.5, 2.0)
LAMS = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2)
# 花費上限（美元）。帳本跨執行、含重試
CAP = {"step1": 2.0, "step2": 6.0}

# 第二步釘死的常數（第一步結束時填入；--stage test 與這份不符就拒絕）。None = 還沒填
PINNED: dict[str, Any] | None = {
    "template_digest": "ce3ae2542760b0f248d4b70efabd73a57738673979337e0401fa9313c03c1670",
    "model": "claude-haiku-5-5",
    "effort": "high",
    "prompt_id": "far_agent/forecast",
    "n": 1000,
    "seed": 20261119,
    "sample_sha256": "7836a4e5f7142bc270abeaffe78f1037124865df8b23d18d9ffbc06010da6d8b",
    "export_test_sha256": "97b31b03b7c123560783ef889211d6b0ae148883268b7dddfc0ab4977bcb0647",
    "ctx_test_sha256": "4c43bb7a01fd9aa65be9d74ff3b802509ec3283238dc95c7b41e5c08a230fd2c",  # prompt 脈絡檔（2022 樣本 1,000 列的結構化脈絡；每個測試 prompt 都由它渲染）
    # 驗證期替代抽樣前 500 列（2021H2、main、每群一列、種子 20261118）上、整批擬合的 (τ, λ)；2022 不參與
    "calibration": {
        "A": {"S2": (0.7, 0.2), "S3": (0.8, 0.02), "S4": (1.0, 0.0), "S5": (1.3, 0.0), "S6": (2.0, 0.2)},
        "AM": {"S2": (1.3, 0.0), "S3": (1.0, 0.02), "S4": (0.9, 0.0), "S5": (1.15, 0.0), "S6": (1.0, 0.0)},
        "R": {"S2": (0.9, 0.0), "S3": (0.9, 0.1), "S4": (1.0, 0.0), "S5": (0.9, 0.0), "S6": (2.0, 0.2)},
        "M": {"S2": (1.15, 0.02), "S3": (0.8, 0.1), "S4": (0.8, 0.0), "S5": (1.0, 0.0), "S6": (1.0, 0.0)},
    },
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------
# 列資料與截斷格式（四個臂共用）
# ---------------------------------------------------------------------------------------------
# row = {"id", "cid", "week", "cluster", "split", "truth": {S2..S6}, "cands": [碼], "hold": [碼], "tiers": {"R": {...}, "M": {...}}, "ctx": {...}}
# tiers[層] = {"S2": [3], "S3": [候選數 + 3], "S4": [5], "S5": [持股數 + 1], "S6": [持股數 × [3]]}（未加地板、總和 1）
# 預測（Forecast，桶格式）= {"S2": 向量, "S3": {"named": {碼: p}, "other": p, "oth": [3]}, "S4": 向量,
#                           "S5": {"named": {碼: p}, "other": p, "sell": p}, "S6": {"named": {碼: [3]}, "other": [3]}}


def choices3(row: dict[str, Any]) -> list[str]:
    return [*row["cands"], *OTHER_BUY]


def choices5(row: dict[str, Any]) -> list[str]:
    return [*row["hold"], OTHER_SELL]


def top_order(p: np.ndarray, k: int = K_NAMED) -> np.ndarray:
    """機率最大的 k 個位置；平手取清單位置較前者（清單依資產編號排序，所以平手 = 資產編號小者先），登錄的平手規則。"""
    p = np.asarray(p, np.float64)
    return np.lexsort((np.arange(len(p)), -p))[:k]


def truncate_tier(row: dict[str, Any], tier: str | dict[str, Any], l0: dict[str, Any] | None = None) -> dict[str, Any]:
    """一層的完整機率向量 → 桶格式：各層用自己的前 10 名，其餘候選（持股）的質量併進「其他」，OTHER 質量保留。"""
    t = row["tiers"][tier] if isinstance(tier, str) else tier
    nc, nh = len(row["cands"]), len(row["hold"])
    fc: dict[str, Any] = {"S2": np.asarray(t["S2"], np.float64), "S4": np.asarray(t["S4"], np.float64)}
    p3 = np.asarray(t["S3"], np.float64)
    pc, oth = p3[:nc], p3[nc:]
    idx = top_order(pc)
    fc["S3"] = {"named": {row["cands"][i]: float(pc[i]) for i in idx}, "other": float(pc.sum() - pc[idx].sum()), "oth": oth.copy()}
    p5 = np.asarray(t["S5"], np.float64)
    ph, sell = p5[:nh], float(p5[nh])
    idx5 = top_order(ph)
    fc["S5"] = {"named": {row["hold"][i]: float(ph[i]) for i in idx5}, "other": float(ph.sum() - ph[idx5].sum()), "sell": sell}
    if nh == 0:
        fc["S6"] = None
    else:
        s6 = np.asarray(t["S6"], np.float64).reshape(nh, 3)
        rest = np.setdiff1d(np.arange(nh), idx5)
        fc["S6"] = {"named": {row["hold"][i]: s6[i].copy() for i in idx5}, "other": (s6[rest].mean(0) if len(rest) else s6[idx5].mean(0))}
    return fc


def _power(v: np.ndarray, tau: float) -> np.ndarray:
    v = np.maximum(np.asarray(v, np.float64), 0.0)
    if tau != 1.0:
        v = v ** tau
    s = v.sum()
    return v / s if s > 0 else np.full(len(v), 1.0 / len(v))


def _mix(v: np.ndarray, lam: float) -> np.ndarray:
    return (1.0 - lam) * v + lam / len(v)


def expand_stage(stage: str, fc: dict[str, Any], row: dict[str, Any], tau: float = 1.0, lam: float = 0.0) -> Any:
    """桶格式 → 完整選項集上的向量（未加地板）。tau、lam：校準（桶質量取 τ 次方後正規化，展開，再與完整選項集的均勻混合）。"""
    if stage in ("S2", "S4"):
        return _mix(_power(fc[stage], tau), lam)
    if stage == "S3":
        names = row["cands"]
        pos = {c: i for i, c in enumerate(names)}
        named = {c: p for c, p in fc["S3"]["named"].items() if c in pos}
        extra = sum(p for c, p in fc["S3"]["named"].items() if c not in pos)
        m = len(names) - len(named)
        other = fc["S3"]["other"] + extra
        buckets = np.array([*named.values(), other if m > 0 else 0.0, *fc["S3"]["oth"]], np.float64)
        b = _power(buckets, tau)
        full = np.zeros(len(names) + 3)
        for (c, _), pb in zip(named.items(), b[:len(named)]):
            full[pos[c]] = pb
        if m > 0:
            rest = np.ones(len(names), bool)
            rest[[pos[c] for c in named]] = False
            full[:len(names)][rest] = b[len(named)] / m
        full[len(names):] = b[len(named) + 1:]
        return _mix(full, lam)
    if stage == "S5":
        names = row["hold"]
        if not names:
            return np.array([1.0])
        pos = {c: i for i, c in enumerate(names)}
        named = {c: p for c, p in fc["S5"]["named"].items() if c in pos}
        extra = sum(p for c, p in fc["S5"]["named"].items() if c not in pos)
        m = len(names) - len(named)
        other = fc["S5"]["other"] + extra
        buckets = np.array([*named.values(), other if m > 0 else 0.0, fc["S5"]["sell"]], np.float64)
        b = _power(buckets, tau)
        full = np.zeros(len(names) + 1)
        for (c, _), pb in zip(named.items(), b[:len(named)]):
            full[pos[c]] = pb
        if m > 0:
            rest = np.ones(len(names), bool)
            rest[[pos[c] for c in named]] = False
            full[:len(names)][rest] = b[len(named)] / m
        full[len(names)] = b[-1]
        return _mix(full, lam)
    if stage == "S6":
        names = row["hold"]
        if not names or fc["S6"] is None:
            return None
        out = np.zeros((len(names), 3))
        for i, c in enumerate(names):
            v = fc["S6"]["named"].get(c, fc["S6"]["other"])
            out[i] = _mix(_power(v, tau), lam)
        return out
    raise ValueError(stage)


def expand_forecast(fc: dict[str, Any], row: dict[str, Any], cal: dict[str, tuple[float, float]] | None = None) -> dict[str, Any]:
    cal = cal or {}
    return {s: expand_stage(s, fc, row, *cal.get(s, (1.0, 0.0))) for s in STAGES5}


def finalize(p: np.ndarray) -> list[float]:
    """所有臂共用的最後一步：去掉負值、正規化成 1、加計分器的地板 (1 − Kε)·p + ε。"""
    v = np.maximum(np.asarray(p, np.float64), 0.0)
    v = v / v.sum()
    return [float(x) for x in fj.floor_mix(v)]


def score_vectors(row: dict[str, Any], vecs: dict[str, Any]) -> dict[str, float]:
    """完整向量 → 計分器（fj.score_record）。回傳各階段的對數機率（只含適用的階段）與 cond。"""
    tr = row["truth"]
    rec: dict[str, Any] = {"S2": {"choices": list(S2_NAMES), "p": finalize(vecs["S2"]), "outcome": tr["S2"]}}
    if tr["S3"] is not None:
        rec["S3"] = {"choices": choices3(row), "p": finalize(vecs["S3"]), "outcome": tr["S3"]}
    if tr["S4"] is not None:
        rec["S4"] = {"choices": list(S4_NAMES), "p": finalize(vecs["S4"]), "outcome": S4_NAMES[tr["S4"]]}
    if tr["S5"] is not None:
        rec["S5"] = {"choices": choices5(row), "p": finalize(vecs["S5"]), "outcome": tr["S5"]}
    if tr["S6"] is not None:
        rec["S6"] = {"choices": list(S6_NAMES), "p": finalize(np.asarray(vecs["S6"])[row["hold"].index(tr["S5"])]), "outcome": S6_NAMES[tr["S6"]]}
    sc = fj.score_record(rec)
    return {k: v for k, v in sc.items() if k != "total"}


def full_vecs(row: dict[str, Any], tier: str | dict[str, Any]) -> dict[str, Any]:
    """未截斷的完整向量（只供「截斷的代價」那一欄）。"""
    t = row["tiers"][tier] if isinstance(tier, str) else tier
    nh = len(row["hold"])
    return {"S2": t["S2"], "S3": t["S3"], "S4": t["S4"], "S5": t["S5"], "S6": np.asarray(t["S6"], np.float64).reshape(nh, 3) if nh else None}


def tier_scores(row: dict[str, Any], tier: str, truncated: bool = True, cal: dict[str, tuple[float, float]] | None = None) -> dict[str, float]:
    if truncated:
        return score_vectors(row, expand_forecast(truncate_tier(row, tier), row, cal))
    return score_vectors(row, full_vecs(row, tier))


def l0_forecast(row: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
    """登錄的備用分數：L0（訓練期頻率）。S3、S5 在選項集內均勻，加訓練期的 OTHER 比例。"""
    l0 = meta["L0"]
    nh = len(row["hold"])
    fc: dict[str, Any] = {"S2": np.asarray(l0["S2"], np.float64), "S4": np.asarray(l0["S4"], np.float64)}
    q3, sh3 = float(l0["S3"]["q"]), np.asarray(l0["S3"]["shares"], np.float64)
    fc["S3"] = {"named": {}, "other": 1.0 - q3, "oth": q3 * sh3}
    q5 = float(l0["S5"]["q"])
    fc["S5"] = {"named": {}, "other": (1.0 - q5) if nh else 0.0, "sell": q5 if nh else 1.0}
    fc["S6"] = None if nh == 0 else {"named": {}, "other": np.asarray(l0["S6"], np.float64)}
    return fc


def kl_stage(p_shown: np.ndarray, q_out: np.ndarray) -> float:
    """KL(顯示的模型分布 ‖ AM 的輸出)，兩邊都已加地板並正規化（nats）。"""
    p = np.asarray(finalize(p_shown))
    q = np.asarray(finalize(q_out))
    return float(np.sum(p * (np.log(p) - np.log(q))))


def kl_movement(row: dict[str, Any], am_fc: dict[str, Any]) -> dict[str, float]:
    """顯示的模型分布（截斷後展開）→ AM 的輸出的 KL，逐階段。S6 取每檔持股的平均。"""
    shown = expand_forecast(truncate_tier(row, "M"), row)
    out = expand_forecast(am_fc, row)
    res = {s: kl_stage(shown[s], out[s]) for s in ("S2", "S3", "S4")}
    if row["hold"]:
        res["S5"] = kl_stage(shown["S5"], out["S5"])
        res["S6"] = float(np.mean([kl_stage(a, b) for a, b in zip(shown["S6"], out["S6"])]))
    return res


# ---------------------------------------------------------------------------------------------
# 校準：每臂每階段一個（τ, λ），在驗證期的校準樣本上以對數似然擬合
# ---------------------------------------------------------------------------------------------


def stage_lp(row: dict[str, Any], fc: dict[str, Any], stage: str, tau: float, lam: float) -> float | None:
    """一個階段的實際結果的對數機率（含地板）；這列不適用 → None。"""
    tr = row["truth"]
    if tr[stage] is None:
        return None
    v = expand_stage(stage, fc, row, tau, lam)
    if stage == "S2":
        return math.log(finalize(v)[S2_NAMES.index(tr["S2"])])
    if stage == "S3":
        return math.log(finalize(v)[choices3(row).index(tr["S3"])])
    if stage == "S4":
        return math.log(finalize(v)[tr["S4"]])
    if stage == "S5":
        return math.log(finalize(v)[choices5(row).index(tr["S5"])])
    return math.log(finalize(np.asarray(v)[row["hold"].index(tr["S5"])])[tr["S6"]])


def fit_calibration(rows: list[dict[str, Any]], fcs: list[dict[str, Any]]) -> dict[str, tuple[float, float]]:
    """每個階段在格點上取平均對數似然最大者；平手取格點裡先出現的（(1, 0) 在最前面，所以平手 = 不校準）。"""
    out: dict[str, tuple[float, float]] = {}
    for s in STAGES5:
        app = [(r, f) for r, f in zip(rows, fcs) if r["truth"][s] is not None]
        if not app:
            out[s] = (1.0, 0.0)
            continue
        best, best_ll = (1.0, 0.0), -math.inf
        for tau in TAUS:
            for lam in LAMS:
                ll = float(np.mean([stage_lp(r, f, s, tau, lam) for r, f in app]))
                if ll > best_ll + 1e-12:
                    best, best_ll = (tau, lam), ll
        out[s] = best
    return out


def crossfit_calibration(rows: list[dict[str, Any]], fcs: list[dict[str, Any]]) -> list[dict[str, tuple[float, float]]]:
    """週奇偶交叉擬合：偶數週的列用奇數週擬合的校準，反之亦然（驗證期報告用；測試期用整個驗證期的擬合）。"""
    par = np.array([r["week"] % 2 for r in rows])
    cals: dict[int, dict[str, tuple[float, float]]] = {}
    for a in (0, 1):
        tr = [i for i in range(len(rows)) if par[i] != a]
        cals[a] = fit_calibration([rows[i] for i in tr], [fcs[i] for i in tr])
    return [cals[int(par[i])] for i in range(len(rows))]


# ---------------------------------------------------------------------------------------------
# 回應的剖析（嚴格 JSON）
# ---------------------------------------------------------------------------------------------


class StageInvalid(ValueError):
    pass


def output_schema() -> dict[str, Any]:
    num = {"type": "number"}

    def obj(keys, extra=None):
        props = {k: num for k in keys}
        props.update(extra or {})
        return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}

    item = obj(["p"], {"code": {"type": "string"}})
    s6_item = obj(S6_NAMES, {"code": {"type": "string"}})
    return obj([], {
        "S2": obj(S2_NAMES),
        "S3": obj(["other_candidates", *OTHER_BUY], {"assets": {"type": "array", "items": item}}),
        "S4": obj(["bin1", "bin2", "bin3", "bin4", "bin5"]),
        "S5": obj(["other_holdings", OTHER_SELL], {"holdings": {"type": "array", "items": item}}),
        "S6": obj([], {"holdings": {"type": "array", "items": s6_item}, "other_holdings": obj(S6_NAMES)}),
    })


def strip_fence(text: str) -> tuple[str, bool]:
    t = text.strip()
    m = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", t, re.S)
    return (m.group(1), True) if m else (t, False)


def _vec(d: Any, keys: tuple[str, ...] | list[str]) -> np.ndarray:
    if not isinstance(d, dict):
        raise StageInvalid("不是物件")
    try:
        v = np.array([float(d[k]) for k in keys], np.float64)
    except (KeyError, TypeError, ValueError):
        raise StageInvalid("缺欄位或不是數字") from None
    return v


def _normalise(v: np.ndarray, info: dict[str, Any], stage: str) -> np.ndarray:
    """有限、非負、總和在範圍內才有效；總和與 1 差超過 SUM_TOL 就正規化並記錄。"""
    if not np.all(np.isfinite(v)) or np.any(v < 0):
        raise StageInvalid("有非有限或負的機率")
    s = float(v.sum())
    if s <= 0 or not (SUM_RANGE[0] <= s <= SUM_RANGE[1]):
        raise StageInvalid(f"總和 {s:.3f} 超出可接受範圍")
    if abs(s - 1.0) > SUM_TOL:
        info["renormalised"].append(stage)
    return v / s


def _named(entries: Any, allowed: set[str], info: dict[str, Any]) -> tuple[dict[str, float], float]:
    """點名清單 → ({碼: p}, 被移到「其他」的質量)。未知碼：質量移到其他並記錄；重複碼：加總並記錄；超過 K_NAMED：取機率最大的，其餘移到其他。"""
    if not isinstance(entries, list):
        raise StageInvalid("名單不是陣列")
    named: dict[str, float] = {}
    moved = 0.0
    for e in entries:
        try:
            code, p = str(e["code"]), float(e["p"])
        except (KeyError, TypeError, ValueError):
            raise StageInvalid("名單項目格式錯誤") from None
        if not math.isfinite(p) or p < 0:
            raise StageInvalid("名單有非有限或負的機率")
        if code not in allowed:
            info["unknown_codes"] += 1
            moved += p
        elif code in named:
            info["duplicate_codes"] += 1
            named[code] += p
        else:
            named[code] = p
    if len(named) > K_NAMED:
        info["excess_named"] += len(named) - K_NAMED
        keep = sorted(named, key=lambda c: (-named[c], c))[:K_NAMED]
        moved += sum(p for c, p in named.items() if c not in keep)
        named = {c: named[c] for c in keep}
    return named, moved


def parse_response(text: str, row: dict[str, Any], allowed3: set[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    """回應文字 → ({階段: 預測片段 或 None（無效）}, 紀錄)。持股數為 0 的列，S5、S6 不問（確定性的 OTHER_SELL）。"""
    info: dict[str, Any] = {"json_ok": False, "fence": False, "stages_invalid": [], "renormalised": [], "unknown_codes": 0, "duplicate_codes": 0, "excess_named": 0}
    body, info["fence"] = strip_fence(text or "")
    try:
        obj = json.loads(body)
        if not isinstance(obj, dict):
            raise ValueError("不是物件")
    except ValueError:
        return {s: None for s in STAGES5}, info
    info["json_ok"] = True
    nh = len(row["hold"])
    hold_set = set(row["hold"])
    out: dict[str, Any] = {}
    for s in STAGES5:
        try:
            d = obj.get(s)
            if s == "S2":
                out[s] = _normalise(_vec(d, S2_NAMES), info, s)
            elif s == "S4":
                out[s] = _normalise(_vec(d, [f"bin{i}" for i in range(1, 6)]), info, s)
            elif s == "S3":
                named, moved = _named(d.get("assets") if isinstance(d, dict) else None, allowed3, info)
                rest = _vec(d, ["other_candidates", *OTHER_BUY])
                v = _normalise(np.array([*named.values(), rest[0] + moved, *rest[1:]]), info, s)
                k = len(named)
                out[s] = {"named": dict(zip(named, v[:k])), "other": float(v[k]), "oth": v[k + 1:]}
            elif s == "S5":
                if nh == 0:
                    out[s] = {"named": {}, "other": 0.0, "sell": 1.0}
                    continue
                named, moved = _named(d.get("holdings") if isinstance(d, dict) else None, hold_set, info)
                rest = _vec(d, ["other_holdings", OTHER_SELL])
                v = _normalise(np.array([*named.values(), rest[0] + moved, rest[1]]), info, s)
                k = len(named)
                out[s] = {"named": dict(zip(named, v[:k])), "other": float(v[k]), "sell": float(v[k + 1])}
            else:
                if nh == 0:
                    out[s] = None
                    continue
                if not isinstance(d, dict) or not isinstance(d.get("holdings"), list):
                    raise StageInvalid("S6 格式錯誤")
                oth = _normalise(_vec(d.get("other_holdings"), S6_NAMES), info, s)
                named6: dict[str, np.ndarray] = {}
                for e in d["holdings"]:
                    try:
                        code = str(e["code"])
                        v6 = _vec(e, S6_NAMES)
                        if code not in hold_set:
                            info["unknown_codes"] += 1
                            continue
                        if code in named6:
                            info["duplicate_codes"] += 1
                            continue
                        if len(named6) >= K_NAMED:
                            info["excess_named"] += 1
                            continue
                        named6[code] = _normalise(v6, info, s)
                    except (KeyError, TypeError, StageInvalid):
                        continue  # 單一持股的 S6 項目壞掉：略過該項，該持股改用共用的 other_holdings
                out[s] = {"named": named6, "other": oth}
        except (StageInvalid, AttributeError):
            out[s] = None
            info["stages_invalid"].append(s)
    return out, info


def assemble_forecast(parsed: dict[str, Any], row: dict[str, Any], meta: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """無效的階段換成 L0（登錄的備用分數）。回傳（完整預測, 被換掉的階段）。"""
    base = l0_forecast(row, meta)
    fc, fallback = {}, []
    for s in STAGES5:
        if parsed.get(s) is None and not (s == "S6" and not row["hold"]):
            fc[s] = base[s]
            fallback.append(s)
        else:
            fc[s] = parsed[s]
    return fc, fallback


# ---------------------------------------------------------------------------------------------
# 抽樣（先固定，再呼叫）
# ---------------------------------------------------------------------------------------------


def draw_sample(ids: np.ndarray, clusters: np.ndarray, seed: int, n: int | None = None) -> list[int]:
    """每群最多一列：把全部列隨機排序，每群取第一次出現的那一列，再依出現次序取前 n 群（群被抽中的機率與其交易列數成正比）。"""
    ids, clusters = np.asarray(ids, np.int64), np.asarray(clusters, np.int64)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ids))
    seen: set[int] = set()
    picked: list[int] = []
    for k in perm:
        c = int(clusters[k])
        if c not in seen:
            seen.add(c)
            picked.append(int(ids[k]))
    return picked if n is None else picked[:n]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_gz(path: Path) -> str:
    """gz 檔解壓後內容的 sha256（gzip 表頭有時間戳，壓縮檔本身的雜湊不可重現）。"""
    h = hashlib.sha256()
    with gzip.open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------------------------
# Prompt：文字區塊（只用「第 t 週以前」的結構化脈絡）與渲染
# ---------------------------------------------------------------------------------------------


def eur(x: float) -> str:
    return f"{x:,.0f}"


def pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:+.{digits}f}%"


def rel_week(w: int) -> str:
    return "week 0" if w == 0 else f"week {w}"


def block_activity(c: dict[str, Any]) -> str:
    since = "no order yet in the record" if c["weeks_since_last"] is None else f"the last order was {int(c['weeks_since_last'])} weeks before week 0" if c["weeks_since_last"] > 0 else "the last order was in week 0"
    return (f"The customer has been in the record for {c['tenure_wk']} weeks. The customer placed orders in {c['act_13w']} of the last 13 weeks and in {c['act_52w']} of the last 52 weeks; {since}. "
            f"The customer currently holds {c['n_hold']} position(s).")


def block_orders(c: dict[str, Any]) -> str:
    lines = []
    if c.get("older"):
        o = c["older"]
        mix = ", ".join(f"{k} {v:.0%}" for k, v in o["buy_mix"].items()) if o["buy_eur"] > 0 else "no purchases"
        lines.append(f"Earlier orders, not listed one by one: {o['n_orders']} orders in {o['n_weeks']} different weeks ({eur(o['buy_eur'])} EUR bought, {eur(o['sell_eur'])} EUR sold; purchase amounts by category: {mix}).")
    by_week: dict[int, list[dict[str, Any]]] = {}
    for o in c["orders"]:
        by_week.setdefault(o["w"], []).append(o)
    for w in sorted(by_week):
        lines.append(f"Week {w}: " + "; ".join(f"{o['side']} {o['code']} [{o['desc']}] {eur(o['eur'])} EUR" for o in by_week[w]))
    return "\n".join(lines) if lines else "No orders in the record."


def block_holdings(c: dict[str, Any]) -> str:
    if not c["holdings"]:
        return "The customer holds no positions (cash and holdings at other institutions are not known)."
    lines = ["Positions rebuilt from the customer's orders and the opening holdings, largest first (cash and holdings at other institutions are not known):"]
    for h in c["holdings"]:
        lines.append(f"- {h['code']} [{h['desc']}]: value {eur(h['eur'])} EUR ({h['share']:.0%} of the positions), return vs cost {pct(h['ret'])}, held for {int(h['age_wk'])} weeks")
    if c["n_hold"] > len(c["holdings"]):
        lines.append(f"- {c['n_hold'] - len(c['holdings'])} more smaller positions are not listed; they can only be covered by \"other_holdings\".")
    return "\n".join(lines)


def block_own_history(c: dict[str, Any], bins_eur: list[float]) -> str:
    bo, so, bt = c["own_class"]
    n = bo + so + bt
    lines = [f"Weeks with orders so far: {n} (only purchases: {bo}; only sales: {so}; both: {bt})."]
    edges = bins_text_short(bins_eur)
    am = c["own_amount"]
    if sum(am) > 0:
        lines.append("Total bought in a week with purchases, number of weeks by bin: " + ", ".join(f"bin{i + 1} {edges[i]}: {am[i]}" for i in range(5)) + ".")
    else:
        lines.append("No weeks with purchases so far.")
    fr = c["own_frac"]
    if sum(fr) > 0:
        lines.append(f"Share of the main sold position that was sold, number of weeks: less than half {fr[0]}; half or more but not all {fr[1]}; all {fr[2]}.")
    else:
        lines.append("No weeks with sales so far.")
    return "\n".join(lines)


def bins_text_short(bins_eur: list[float]) -> list[str]:
    e = [eur(x) for x in bins_eur]
    return [f"(under {e[0]} EUR)", f"({e[0]} to {e[1]})", f"({e[1]} to {e[2]})", f"({e[2]} to {e[3]})", f"({e[3]} EUR or more)"]


def block_bins(bins_eur: list[float]) -> str:
    s = bins_text_short(bins_eur)
    return "Q3 bins for the total amount bought in week +1: " + "; ".join(f"bin{i + 1} {s[i]}" for i in range(5)) + "."


def block_market(c: dict[str, Any]) -> str:
    m = c["market"]
    ws = ", ".join(pct(x) for x in m["weekly"])
    return (f"Equal-weight index of the stocks in the data. Weekly returns, oldest to newest (weeks {-(len(m['weekly']) - 1)} to 0): {ws}. "
            f"Last 4 weeks: {pct(m['ret_4w'])}; last 13 weeks: {pct(m['ret_13w'])}.")


def block_candidates(c: dict[str, Any]) -> str:
    shown = len(c["cands"])
    lines = [f"{c['n_cand']} candidate assets in total; the {shown} listed below are the only ones you may name in Q2. The other {c['n_cand'] - shown} can only be covered by \"other_candidates\". "
             "\"Popularity\" = number of bank customers who bought the asset in the last 4 weeks."]
    pop = [a for a in c["cands"] if a["pop_rank"]]
    own = [a for a in c["cands"] if not a["pop_rank"]]

    def own_txt(a: dict[str, Any]) -> str:
        o = a["own"]
        if not o:
            return "this customer: never traded"
        if o["last_w"] is None:
            return f"this customer: no orders in the record, {'held from before the record' if o['held'] else 'not held now'}"
        last = "in week 0" if o["last_w"] == 0 else f"in week {o['last_w']}"
        return f"this customer: bought {o['nbuy']}x, sold {o['nsell']}x, last order {last}, {'currently held' if o['held'] else 'not held now'}"

    lines.append("Most popular, from most to least popular:")
    lines += [f"- {a['code']} [{a['desc']}]: popularity {a['pop4']}; {own_txt(a)}" for a in pop]
    if own:
        lines.append("Other assets this customer has traded before, most recent first:")
        lines += [f"- {a['code']} [{a['desc']}]: popularity {a['pop4']}; {own_txt(a)}" for a in own]
    return "\n".join(lines)


def fmt_p(p: float) -> str:
    return f"{p:.3f}"


def block_model(row: dict[str, Any], fc: dict[str, Any], desc: dict[str, str]) -> str:
    """AM 臂看到的模型估計（用 M 層的截斷版本，也就是計分用的 M）。"""
    nh = len(row["hold"])
    lines = ["A statistical model, fitted on the past trading of other customers of the bank, gives these estimates for week +1 for this customer. They are estimates, not facts; use them as you see fit.",
             "Q1: " + ", ".join(f"{n} {fmt_p(p)}" for n, p in zip(S2_NAMES, fc["S2"]))]
    s3 = fc["S3"]
    m3 = len(row["cands"]) - len(s3["named"])
    lines.append("Q2 (main purchase, if the customer buys): " + "; ".join(f"{c} [{desc.get(c, '?')}] {fmt_p(p)}" for c, p in s3["named"].items())
                 + f"; other_candidates (spread over {m3} assets) {fmt_p(s3['other'])}; " + "; ".join(f"{n} {fmt_p(p)}" for n, p in zip(OTHER_BUY, s3["oth"])))
    lines.append("Q3 (amount, if the customer buys): " + ", ".join(f"bin{i + 1} {fmt_p(p)}" for i, p in enumerate(fc["S4"])))
    if nh:
        s5 = fc["S5"]
        m5 = nh - len(s5["named"])
        rest5 = f"; other_holdings (spread over {m5} positions) {fmt_p(s5['other'])}" if m5 > 0 else ""
        lines.append("Q4 (main sale, if the customer sells): " + "; ".join(f"{c} {fmt_p(p)}" for c, p in s5["named"].items()) + f"{rest5}; {OTHER_SELL} {fmt_p(s5['sell'])}")
        s6 = fc["S6"]
        rest6 = "; other_holdings: " + ", ".join(f"{n} {fmt_p(p)}" for n, p in zip(S6_NAMES, s6["other"])) if m5 > 0 else ""
        lines.append("Q5 (share sold, if that position is the main sale): " + "; ".join(f"{c}: " + ", ".join(f"{n} {fmt_p(p)}" for n, p in zip(S6_NAMES, v)) for c, v in s6["named"].items()) + rest6)
    else:
        lines.append("Q4 and Q5: the customer holds no positions, so OTHER_SELL is 1.")
    return "\n".join(lines)


def template_digest() -> str:
    """提示模板檔（system＋user）的 sha256；第二步釘死它，模板一改就拒絕。"""
    h = hashlib.sha256()
    for n in ("forecast.system.j2", "forecast.user.j2"):
        h.update((ROOT / "prompts" / "far_agent" / n).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def render_prompt(row: dict[str, Any], arm: str, meta: dict[str, Any]):
    """A：只看簡單規則看得到的資訊（row['ctx']）。AM：加上 M 層（截斷後）的估計。渲染不讀 row['truth']，也不讀 R 層。"""
    from llm import load_prompt

    c = row["ctx"]
    model_block = None
    if arm == "AM":
        model_block = block_model(row, truncate_tier(row, "M"), meta["asset_desc"])
    elif arm != "A":
        raise ValueError(arm)
    return load_prompt(PROMPT_ID).render(activity=block_activity(c), orders=block_orders(c), holdings=block_holdings(c), own_history=block_own_history(c, meta["bins_eur"]),
                                         market=block_market(c), candidates=block_candidates(c), bins=block_bins(meta["bins_eur"]), model_block=model_block)


def allowed_codes(row: dict[str, Any], arm: str) -> set[str]:
    """這個臂可以點名的 S3 資產碼：A = 看得到的清單；AM = 清單加上模型前 10 名（模型區塊裡顯示的）。"""
    s = {a["code"] for a in row["ctx"]["cands"]}
    if arm == "AM":
        s |= set(truncate_tier(row, "M")["S3"]["named"])
    return s


# ---------------------------------------------------------------------------------------------
# 帳本、快取與呼叫
# ---------------------------------------------------------------------------------------------


def usage_cost(u: dict[str, int]) -> float:
    """價格取自 lp_disposition（Haiku 每百萬 tokens 輸入 0.10、輸出 0.50，快取讀取一成、寫入 1.25 倍）。"""
    import lp_disposition as lpd

    return lpd.usage_cost(u)


class Ledger:
    """跨執行、含重試的花費帳本（JSONL，每次呼叫一行）。每個「步驟」有自己的上限。"""

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.rows: list[dict[str, Any]] = []
        if path.exists():
            self.rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]

    def spent(self, step: str | None = None) -> float:
        return float(sum(r["cost"] for r in self.rows if step is None or r["step"] == step))

    def add(self, rec: dict[str, Any]) -> None:
        with self.lock:
            self.rows.append(rec)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


class SpendCapReached(RuntimeError):
    pass


class CallFailures(RuntimeError):
    """有 API 呼叫出錯（連線、額度、重試用盡）。成功的結果已經寫進快取與帳本，重跑同一個指令會續跑。"""


class Cache:
    """回應快取：鍵 = prompt hash＋臂＋嘗試次序（重試用自己的鍵，否則會拿到快取的無效回應）。"""

    def __init__(self, path: Path):
        self.path = path
        self.data: dict[str, dict[str, Any]] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.data[r["key"]] = r

    def put(self, rec: dict[str, Any]) -> None:
        self.data[rec["key"]] = rec
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def call_key(prompt_hash: str, arm: str, attempt: int) -> str:
    return f"{prompt_hash}|{arm}|a{attempt}"


def live_call(prompt, concurrency: int = 4) -> dict[str, Any]:
    """一次真的 API 呼叫（Haiku，effort high，結構化輸出）。"""
    from dataclasses import replace

    import llm

    settings = replace(llm.get_settings(), anthropic_effort=EFFORT)
    t0 = time.time()
    try:
        r = llm.complete(list(prompt.system), prompt.user, model=MODEL, max_tokens=MAX_TOKENS, settings=settings, output_schema=output_schema())
    except llm.RefusalError:  # 拒答 = 一次無效的嘗試（重試一次，仍無效就換 L0）；用量未知，記 0
        return {"text": "", "stop_reason": "refusal", "seconds": round(time.time() - t0, 2), "usage": {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}}
    return {"text": r.text, "stop_reason": r.stop_reason, "seconds": round(time.time() - t0, 2),
            "usage": {"input": r.input_tokens, "output": r.output_tokens, "cache_read": r.cache_read_tokens, "cache_write": r.cache_write_tokens}}


def mock_call(prompt, row: dict[str, Any], arm: str, attempt: int) -> dict[str, Any]:
    """不打 API 的替身（測試與 --mock）：A 給隨機 Dirichlet，AM 回傳模型估計加一點雜訊。只依 row 與 prompt 雜湊決定，所以可重現。"""
    seed = int(hashlib.sha256(f"{prompt.prompt_hash}|{arm}|{attempt}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    out = mock_json(row, arm, rng)
    return {"text": json.dumps(out), "stop_reason": "end_turn", "seconds": 0.0, "usage": {"input": 4000, "output": 1500, "cache_read": 0, "cache_write": 0}}


def mock_json(row: dict[str, Any], arm: str, rng: np.random.Generator) -> dict[str, Any]:
    c = row["ctx"]
    codes = [a["code"] for a in c["cands"]][:K_NAMED]
    p3 = rng.dirichlet(np.ones(len(codes) + 4))
    hold = row["hold"][:K_NAMED]
    p5 = rng.dirichlet(np.ones(len(hold) + 2)) if hold else np.array([0.0, 0.0, 1.0])
    return {"S2": dict(zip(S2_NAMES, map(float, rng.dirichlet(np.ones(3))))),
            "S3": {"assets": [{"code": cd, "p": float(x)} for cd, x in zip(codes, p3)], "other_candidates": float(p3[len(codes)]), **{n: float(x) for n, x in zip(OTHER_BUY, p3[len(codes) + 1:])}},
            "S4": {f"bin{i + 1}": float(x) for i, x in enumerate(rng.dirichlet(np.ones(5)))},
            "S5": {"holdings": [{"code": cd, "p": float(x)} for cd, x in zip(hold, p5)], "other_holdings": float(p5[len(hold)]) if hold else 0.0, OTHER_SELL: float(p5[-1])},
            "S6": {"holdings": [{"code": cd, **dict(zip(S6_NAMES, map(float, rng.dirichlet(np.ones(3)))))} for cd in hold], "other_holdings": dict(zip(S6_NAMES, map(float, rng.dirichlet(np.ones(3)))))}}


@dataclass
class RunResult:
    forecast: dict[str, Any]
    info: dict[str, Any]


def run_arm_rows(rows: list[dict[str, Any]], arm: str, meta: dict[str, Any], cache: Cache, ledger: Ledger, step: str, mock: bool, workers: int, chunk: int = 16) -> dict[int, RunResult]:
    """對每一列呼叫（或讀快取）、剖析、必要時重試一次、仍無效就換 L0。花費超過上限就停（拋 SpendCapReached）。"""
    results: dict[int, RunResult] = {}
    state: dict[int, dict[str, Any]] = {}
    prompts = {r["id"]: render_prompt(r, arm, meta) for r in rows}
    by_id = {r["id"]: r for r in rows}

    def parse_cached(rid: int, attempt: int):
        rec = cache.data.get(call_key(prompts[rid].prompt_hash, arm, attempt))
        if rec is None:
            return None
        parsed, info = parse_response(rec["text"], by_id[rid], allowed_codes(by_id[rid], arm))
        info["stop_reason"] = rec.get("stop_reason")
        return rec, parsed, info

    for attempt in (0, 1):
        pending = []
        groups: dict[str, list[dict[str, Any]]] = {}  # 提示完全相同的列共用一次呼叫（回應依 prompt 雜湊快取）
        for r in rows:
            rid = r["id"]
            if attempt == 1 and (rid not in state or state[rid]["valid"]):
                continue
            got = parse_cached(rid, attempt)
            if got is None:
                k = call_key(prompts[rid].prompt_hash, arm, attempt)
                if k in groups:
                    groups[k].append(r)
                else:
                    groups[k] = [r]
                    pending.append(r)
            else:
                rec, parsed, info = got
                state[rid] = {"parsed": parsed, "info": info, "attempts": attempt + 1, "valid": info["json_ok"] and any(parsed[s] is not None for s in STAGES5 if not (s == "S6" and not r["hold"]))}
        avg = ledger.spent(step) / max(1, sum(1 for x in ledger.rows if x["step"] == step)) if ledger.rows else 0.01
        for c0 in range(0, len(pending), chunk):
            batch = pending[c0:c0 + chunk]
            proj = max(avg, 0.005) * len(batch) * 1.5
            if ledger.spent(step) + proj > CAP[step]:
                raise SpendCapReached(f"{step} 已花 {ledger.spent(step):.3f} 美元，下一批預估再花 {proj:.3f}，會超過上限 {CAP[step]:.2f}")
            def one(r):
                p = prompts[r["id"]]
                return mock_call(p, r, arm, attempt) if mock else live_call(p)

            failures: list[tuple[int, str]] = []
            done: list[dict[str, Any]] = []
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = {pool.submit(one, r): r for r in batch}
                for fut in as_completed(futs):  # 每個呼叫一回來就寫進快取與帳本，之後某個呼叫出錯也不會讓已付費的結果不見
                    r = futs[fut]
                    try:
                        res = fut.result()
                    except Exception as exc:  # noqa: BLE001  其他錯誤（連線、額度、重試用盡）：不快取，續跑時會重送
                        failures.append((r["id"], f"{type(exc).__name__}: {exc}"))
                        continue
                    p = prompts[r["id"]]
                    cache.put({"key": call_key(p.prompt_hash, arm, attempt), "row": r["id"], "arm": arm, "attempt": attempt, **res})
                    cost = 0.0 if mock else usage_cost(res["usage"])
                    ledger.add({"step": step, "row": r["id"], "arm": arm, "attempt": attempt, "cost": cost, "usage": res["usage"], "seconds": res["seconds"], "stop_reason": res["stop_reason"]})
                    done.append(r)
            avg = ledger.spent(step) / max(1, sum(1 for x in ledger.rows if x["step"] == step))
            for r0 in done:
                for r in groups[call_key(prompts[r0["id"]].prompt_hash, arm, attempt)]:
                    rec, parsed, info = parse_cached(r["id"], attempt)
                    state[r["id"]] = {"parsed": parsed, "info": info, "attempts": attempt + 1, "valid": info["json_ok"] and any(parsed[s] is not None for s in STAGES5 if not (s == "S6" and not r["hold"]))}
            if failures:
                raise CallFailures(f"{len(failures)} 個呼叫失敗（已快取的成功結果保留；重跑同一個指令續跑）：{failures[:3]}")
    for r in rows:
        st = state[r["id"]]
        if st["valid"]:
            fc, fb = assemble_forecast(st["parsed"], r, meta)
        else:
            fc, fb = l0_forecast(r, meta), list(STAGES5)
        results[r["id"]] = RunResult(fc, {**st["info"], "attempts": st["attempts"], "row_invalid": not st["valid"], "fallback_stages": fb})
    return results


# ---------------------------------------------------------------------------------------------
# 比較：配對的列 bootstrap 與判定
# ---------------------------------------------------------------------------------------------


def boot_rel(ref: np.ndarray, new: np.ndarray, reps: int = REPS, seed: int = BOOT_SEED) -> dict[str, float]:
    """ref、new：逐列的條件負對數似然（越小越好）。回傳平均、差（ref − new）與相對改善 (ref − new)/ref 的點估計與 95% 區間（同一批重抽）。"""
    ref, new = np.asarray(ref, np.float64), np.asarray(new, np.float64)
    n = len(ref)
    rng = np.random.default_rng(seed)
    d_draw, r_draw = np.empty(reps), np.empty(reps)
    step = max(1, 4_000_000 // n)
    for a in range(0, reps, step):
        b = min(reps, a + step)
        idx = rng.integers(0, n, size=(b - a, n))
        mr, mn = ref[idx].mean(1), new[idx].mean(1)
        d_draw[a:b], r_draw[a:b] = mr - mn, (mr - mn) / mr
    q = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]  # noqa: E731
    sd = float((ref - new).std(ddof=1)) if n > 1 else float("nan")
    return {"n": n, "sd_diff": sd, "ref_mean": float(ref.mean()), "new_mean": float(new.mean()), "diff": float(ref.mean() - new.mean()), "diff_ci": q(d_draw),
            "rel": float((ref.mean() - new.mean()) / ref.mean()), "rel_ci": q(r_draw)}


def verdict_superiority(c: dict[str, Any], margin: float = 0.02) -> dict[str, str]:
    """H1、H3：成功 = 相對改善 ≥ 2% 且下界 > 0；較差 = 上界 < −2%；未達門檻 = 非劣（下界 > −2%）但不是成功；其餘 無法判定。"""
    lo, hi = c["rel_ci"]
    if c["rel"] >= margin and lo > 0:
        return {"verdict": "成功", "noninferiority": "non-inferior"}
    if hi < -margin:
        return {"verdict": "較差", "noninferiority": "inferior"}
    if lo > -margin:
        return {"verdict": "未達門檻", "noninferiority": "non-inferior"}
    return {"verdict": "無法判定", "noninferiority": "inconclusive"}


def verdict_integration(c: dict[str, Any], margin: float = 0.02) -> dict[str, str]:
    """H2（AM 對 M）：better（下界 > 0）= 成功；non-inferior（下界 > −2%，不是 better）= 未達門檻；worse（上界 < −2%）= 較差；其餘 無法判定。"""
    lo, hi = c["rel_ci"]
    if lo > 0:
        return {"verdict": "成功", "label": "better"}
    if hi < -margin:
        return {"verdict": "較差", "label": "worse"}
    if lo > -margin:
        return {"verdict": "未達門檻", "label": "non-inferior"}
    return {"verdict": "無法判定", "label": "inconclusive"}


COPIED_KL = 0.05  # 登錄：每個階段的平均 KL 都低於這個值（nats），且 H2a 是平手（未達門檻或無法判定）→ 抄


def interpret_integration(h2a: dict[str, Any], h2b: dict[str, Any], kl_means: dict[str, float]) -> dict[str, Any]:
    """修訂 A2 的解讀規則。h2a、h2b 是帶 verdict 的比較。
    1. H2b 是 成功 或 未達門檻 → 整合對銀行有價值（相對於銀行實際會用的未截斷模型）。
    2. H2a 是 成功，但 H2b 是 較差 或 無法判定 → 「代理人只補回輸出格式的限制，沒有超過模型本身」。
    3. 每個階段的平均 KL 都 < COPIED_KL 且 H2a 是平手（未達門檻或無法判定）→ 抄，不是整合（和 1 可以同時成立：抄 = 沒有傷害，但也沒有加資訊）。"""
    v2a, v2b = h2a["verdict"]["verdict"], h2b["verdict"]["verdict"]
    copied = bool(kl_means) and max(kl_means.values()) < COPIED_KL and v2a in ("未達門檻", "無法判定")
    if v2b in ("成功", "未達門檻"):
        text = "整合對銀行有價值（H2b：" + v2b + "）"
        adds = True
    elif v2a == "成功" and v2b in ("較差", "無法判定"):
        text = "代理人只補回輸出格式的限制，沒有超過模型本身"
        adds = False
    else:
        text = f"整合沒有顯示出價值（H2a：{v2a}；H2b：{v2b}）"
        adds = False
    if copied:
        text += "；KL 接近 0 且 H2a 平手 = 抄，不是整合"
    return {"adds_value_for_bank": adds, "copied": copied, "H2a": v2a, "H2b": v2b, "text": text}


def cond_nll(scores: list[dict[str, float]]) -> np.ndarray:
    return -np.array([s["cond"] for s in scores], np.float64)


def stage_nll(scores: list[dict[str, float]], stage: str) -> np.ndarray:
    return np.array([-s[stage] if stage in s else np.nan for s in scores], np.float64)


def compare_arms(ref: list[dict[str, float]], new: list[dict[str, float]], reps: int = REPS) -> dict[str, Any]:
    out = {"cond": boot_rel(cond_nll(ref), cond_nll(new), reps)}
    for s in STAGES5:
        a, b = stage_nll(ref, s), stage_nll(new, s)
        ok = ~np.isnan(a) & ~np.isnan(b)
        out[s] = boot_rel(a[ok], b[ok], reps) if ok.sum() >= 5 else None
    return out


def half_width(sd: float, n: int) -> float:
    return 1.96 * sd / math.sqrt(n)


def n_for_half_width(sd: float, hw: float = 0.10) -> int:
    return int(math.ceil((1.96 * sd / hw) ** 2))


# ---------------------------------------------------------------------------------------------
# 讀檔
# ---------------------------------------------------------------------------------------------


def load_export(path: Path, ids: set[int] | None = None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """匯出檔（gz JSONL；第一行是 meta）。ids 給定時只留這些列（逐行解析，省記憶體）。"""
    rows: list[dict[str, Any]] = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        meta = json.loads(next(f))["meta"]
        for line in f:
            if ids is not None:
                # 先用字串前綴判斷 id，避免整行解析
                m = re.match(r'\{"id": (\d+),', line)
                if m and int(m.group(1)) not in ids:
                    continue
            rows.append(json.loads(line))
    return meta, rows


def attach_ctx(rows: list[dict[str, Any]], ctx_path: Path) -> list[dict[str, Any]]:
    ctxs = json.loads(ctx_path.read_text(encoding="utf-8"))
    out = []
    for r in rows:
        if str(r["id"]) in ctxs:
            out.append({**r, "ctx": ctxs[str(r["id"])]})
    return out


# ---------------------------------------------------------------------------------------------
# 報告
# ---------------------------------------------------------------------------------------------


def jf(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): jf(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jf(v) for v in x]
    if isinstance(x, np.ndarray):
        return jf(x.tolist())
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else round(float(x), 6)
    if isinstance(x, np.integer):
        return int(x)
    return x


def scores_of(rows: list[dict[str, Any]], fcs: list[dict[str, Any]], cals: list[dict[str, tuple[float, float]]] | dict[str, tuple[float, float]] | None = None) -> list[dict[str, float]]:
    out = []
    for i, (r, f) in enumerate(zip(rows, fcs)):
        cal = cals[i] if isinstance(cals, list) else cals
        out.append(score_vectors(r, expand_forecast(f, r, cal)))
    return out


def invalid_report(res: dict[int, RunResult], rows: list[dict[str, Any]]) -> dict[str, Any]:
    infos = [res[r["id"]].info for r in rows]
    n = len(infos)
    return {"n": n, "row_invalid_rate": sum(i["row_invalid"] for i in infos) / n, "retried_rate": sum(i["attempts"] > 1 for i in infos) / n,
            "stage_fallback_counts": {s: sum(s in i["fallback_stages"] for i in infos) for s in STAGES5},
            "renormalised_rows": sum(bool(i["renormalised"]) for i in infos), "unknown_codes_total": sum(i["unknown_codes"] for i in infos),
            "duplicate_codes_total": sum(i["duplicate_codes"] for i in infos), "excess_named_total": sum(i["excess_named"] for i in infos),
            "fenced_rows": sum(bool(i.get("fence")) for i in infos), "max_tokens_stops": sum(i.get("stop_reason") == "max_tokens" for i in infos)}


def cost_report(ledger: Ledger, step: str, keys: set[tuple[int, str]] | None = None) -> dict[str, Any]:
    rs = [x for x in ledger.rows if x["step"] == step and (keys is None or (x["row"], x["arm"]) in keys)]
    if not rs:
        return {"calls": 0}
    cost = np.array([x["cost"] for x in rs])
    sec = np.array([x["seconds"] for x in rs])
    return {"calls": len(rs), "cost_total": float(cost.sum()), "cost_per_call": float(cost.mean()), "input_tokens_mean": float(np.mean([x["usage"]["input"] + x["usage"]["cache_read"] for x in rs])),
            "output_tokens_mean": float(np.mean([x["usage"]["output"] for x in rs])), "seconds_mean": float(sec.mean()), "seconds_p90": float(np.percentile(sec, 90)),
            "retries": sum(x["attempt"] > 0 for x in rs)}


def build_report(rows: list[dict[str, Any]], results: dict[str, dict[int, RunResult]], cal_final: dict[str, dict[str, tuple[float, float]]] | None,
                 reps: int = REPS, crossfit: bool = True) -> dict[str, Any]:
    """四個臂（R、M、A、AM）在同一批列上的條件負對數似然、校準前後、三個比較、KL 移動。
    crossfit = True（驗證期）：校準用週奇偶交叉擬合；False（測試期）：用釘死的 cal_final。"""
    fc = {"R": [truncate_tier(r, "R") for r in rows], "M": [truncate_tier(r, "M") for r in rows]}
    for a in ARMS:
        fc[a] = [results[a][r["id"]].forecast for r in rows]
    raw = {k: scores_of(rows, v) for k, v in fc.items()}
    raw["R_full"] = [tier_scores(r, "R", truncated=False) for r in rows]
    raw["M_full"] = [tier_scores(r, "M", truncated=False) for r in rows]
    cal: dict[str, list[dict[str, float]]] = {}  # 鍵：A、AM（標題用）、R_cal、M_cal（次要：R、M 用和代理人同樣的格式校準）
    cal_params: dict[str, Any] = {}
    for k in ("A", "AM", "R", "M"):
        name = k if k in ARMS else f"{k}_cal"
        if crossfit:
            cs = crossfit_calibration(rows, fc[k])
            cal[name] = scores_of(rows, fc[k], cs)
            cal_params[k] = {"in_sample": fit_calibration(rows, fc[k]), "crossfit_pairs": sorted({json.dumps(c) for c in cs})}
        else:
            cal[name] = scores_of(rows, fc[k], cal_final[k])
            cal_params[k] = {"pinned": cal_final[k]}
    nll = lambda sc: float(cond_nll(sc).mean())  # noqa: E731
    table = {"raw": {k: nll(v) for k, v in raw.items()}, "calibrated": {k: nll(v) for k, v in cal.items()}}
    per_stage = {"raw": {k: {s: float(np.nanmean(stage_nll(v, s))) for s in STAGES5} for k, v in raw.items()},
                 "calibrated": {k: {s: float(np.nanmean(stage_nll(v, s))) for s in STAGES5} for k, v in cal.items()}}
    comps: dict[str, Any] = {}
    # 標題（修訂 A1、A2）：校準後的代理人 vs 同樣截斷、同樣校準的 R+cal、M+cal（H1、H2a）；H2b = AM 對未截斷、未校準的 M_full；H3 = 校準後的 AM 對 A。
    # 未校準那一邊：全部未校準（R、M 截斷；M_full 未截斷）
    for tag, (r_, m_, a_, am_) in (("calibrated", (cal["R_cal"], cal["M_cal"], cal["A"], cal["AM"])), ("raw", (raw["R"], raw["M"], raw["A"], raw["AM"]))):
        h1, h2a, h2b, h3 = compare_arms(r_, a_, reps), compare_arms(m_, am_, reps), compare_arms(raw["M_full"], am_, reps), compare_arms(a_, am_, reps)
        comps[tag] = {"H1_A_vs_R": {**h1, "verdict": verdict_superiority(h1["cond"])}, "H2a_AM_vs_M": {**h2a, "verdict": verdict_integration(h2a["cond"])},
                      "H2b_AM_vs_Mfull": {**h2b, "verdict": verdict_integration(h2b["cond"])}, "H3_AM_vs_A": {**h3, "verdict": verdict_superiority(h3["cond"])}}
    # 次要：沒校準的 R、M（截斷）當參照；對未截斷的 R；截斷的代價；R+cal 對 M+cal
    comps["secondary"] = {"A_vs_Rraw_calibrated": compare_arms(raw["R"], cal["A"], reps)["cond"], "AM_vs_Mraw_calibrated": compare_arms(raw["M"], cal["AM"], reps)["cond"],
                          "A_vs_Rfull_calibrated": compare_arms(raw["R_full"], cal["A"], reps)["cond"],
                          "Mtrunc_vs_Rtrunc_raw": compare_arms(raw["R"], raw["M"], reps)["cond"], "truncation_cost_R": compare_arms(raw["R_full"], raw["R"], reps)["cond"],
                          "truncation_cost_M": compare_arms(raw["M_full"], raw["M"], reps)["cond"], "Mcal_vs_Rcal": compare_arms(cal["R_cal"], cal["M_cal"], reps)["cond"],
                          "Mcal_vs_Mraw": compare_arms(raw["M"], cal["M_cal"], reps)["cond"], "Mfull_vs_Mcal": compare_arms(cal["M_cal"], raw["M_full"], reps)["cond"]}
    kl: dict[str, list[float]] = {s: [] for s in STAGES5}
    for r in rows:
        for s, v in kl_movement(r, results["AM"][r["id"]].forecast).items():
            kl[s].append(v)
    kl_out = {s: {"mean": float(np.mean(v)), "n": len(v)} for s, v in kl.items() if v}
    for tag in ("calibrated", "raw"):
        comps[tag]["interpretation_H2"] = interpret_integration(comps[tag]["H2a_AM_vs_M"], comps[tag]["H2b_AM_vs_Mfull"], {s: v["mean"] for s, v in kl_out.items()})
    return {"n_rows": len(rows), "cond_nll": table, "per_stage_nll": per_stage, "comparisons": comps, "kl_movement_AM_from_M": kl_out, "calibration": cal_params,
            "invalid": {a: invalid_report(results[a], rows) for a in ARMS}}


def print_summary(rep: dict[str, Any], label: str) -> None:
    print(f"\n===== {label}：{rep['n_rows']} 列 =====")
    for tag in ("raw", "calibrated"):
        print(f"條件負對數似然（{tag}）：" + "、".join(f"{k} {v:.3f}" for k, v in rep["cond_nll"][tag].items()))
    for tag in ("calibrated", "raw"):
        for h, c in rep["comparisons"][tag].items():
            if h == "interpretation_H2":
                print(f"整合的解讀（{tag}）：{c['text']}")
                continue
            cc = c["cond"]
            v = c["verdict"]["verdict"]
            print(f"{h}（{tag}）：差 {cc['diff']:+.3f} nats [{cc['diff_ci'][0]:+.3f}, {cc['diff_ci'][1]:+.3f}]；相對 {cc['rel'] * 100:+.1f}% [{cc['rel_ci'][0] * 100:+.1f}, {cc['rel_ci'][1] * 100:+.1f}] → {v}；逐列配對標準差 {cc['sd_diff']:.3f}（要半寬 0.10 需 N = {n_for_half_width(cc['sd_diff'])}）")
    print("KL（M → AM）：" + "、".join(f"{s} {v['mean']:.3f}" for s, v in rep["kl_movement_AM_from_M"].items()))
    for a in ARMS:
        i = rep["invalid"][a]
        print(f"{a} 無效率：整列 {i['row_invalid_rate']:.1%}、重試 {i['retried_rate']:.1%}、改用 L0 的階段 {i['stage_fallback_counts']}、正規化 {i['renormalised_rows']} 列")


# ---------------------------------------------------------------------------------------------
# 規劃：樣本數
# ---------------------------------------------------------------------------------------------


def plan_report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """用驗證期全部有交易列的「M − R 截斷版」逐列配對標準差，決定 2022 樣本數 N。"""
    R = cond_nll(scores_of(rows, [truncate_tier(r, "R") for r in rows]))
    M = cond_nll(scores_of(rows, [truncate_tier(r, "M") for r in rows]))
    sd = float((R - M).std(ddof=1))
    n_need = n_for_half_width(sd, 0.10)
    out = {"n_val_rows": len(rows), "R_mean": float(R.mean()), "M_mean": float(M.mean()), "sd_R_minus_M": sd, "sd_R": float(R.std(ddof=1)), "sd_M": float(M.std(ddof=1)),
           "n_for_halfwidth_0.10": n_need, "halfwidth_at": {}}
    for n in sorted({500, 750, 1000, 1500, 2000, n_need}):
        out["halfwidth_at"][str(n)] = {"gap_halfwidth": half_width(sd, n)}
    out["margin_2pct_nats"] = 0.02 * float(R.mean())
    return out


# ---------------------------------------------------------------------------------------------
# 階段閘與主程式
# ---------------------------------------------------------------------------------------------

FORBIDDEN_STAGE_MSG = "pilot／val 階段不得碰測試期（split = 2）的列"


def check_pinned(sample: dict[str, Any], export_path: Path, ctx_path: Path | None = None) -> list[str]:
    """第二步釘死的常數和現況不符就回傳錯誤清單（空 = 通過）。"""
    if PINNED is None:
        return ["PINNED 還是空的：第一步結束時要把校準參數、樣本雜湊、模板雜湊填進 far_agent.py"]
    errs = []
    chk = {"template_digest": template_digest(), "model": MODEL, "effort": EFFORT, "prompt_id": PROMPT_ID, "n": sample.get("n"), "seed": sample.get("seed"), "sample_sha256": sample.get("sha256"),
           "export_test_sha256": sha256_gz(export_path)}
    if ctx_path is not None:
        chk["ctx_test_sha256"] = sha256_file(ctx_path)
    for k, v in chk.items():
        if PINNED.get(k) != v:
            errs.append(f"{k} 與釘死的值不同：{v!r} ≠ {PINNED.get(k)!r}")
    if sample.get("sha256") != sha256_json({"seed": sample.get("seed"), "ids": sample.get("ids")}):
        errs.append("樣本檔的 ids 和它自己的 sha256 不符")
    return errs


def select_rows(stage: str, n: int, quick: bool) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    pre = "quick_" if quick else ""
    if stage in ("pilot", "val"):
        smp = json.loads((OUT_DIR / f"{pre}sample_val.json").read_text(encoding="utf-8"))
        ids = smp["ids"][:n]
        meta, rows = load_export(OUT_DIR / f"{pre}export_val.jsonl.gz", set(ids))
        rows = attach_ctx(rows, OUT_DIR / f"{pre}ctx_val.json")
        by = {r["id"]: r for r in rows}
        rows = [by[i] for i in ids if i in by]
        if any(r["split"] == 2 for r in rows):
            raise AssertionError(FORBIDDEN_STAGE_MSG)
        if any(r["split"] != 1 for r in rows):
            raise AssertionError("驗證期樣本裡有非驗證期的列")
        return meta, rows, smp
    smp = json.loads((OUT_DIR / "sample_test.json").read_text(encoding="utf-8"))
    meta, rows = load_export(OUT_DIR / "export_test.jsonl.gz", set(smp["ids"]))
    rows = attach_ctx(rows, OUT_DIR / "ctx_test.json")
    by = {r["id"]: r for r in rows}
    rows = [by[i] for i in smp["ids"]]
    if any(r["split"] != 2 for r in rows):
        raise AssertionError("測試樣本裡有非測試期的列")
    return meta, rows, smp


def run_all_arms(rows, meta, cache, ledger, step, mock, workers):
    return {a: run_arm_rows(rows, a, meta, cache, ledger, step, mock, workers, chunk=max(16, 4 * workers)) for a in ARMS}


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows 管線預設不是 UTF-8
    ap = argparse.ArgumentParser(description="FAR-Trans 階段 7：代理人 vs 簡單規則 vs 模型，與整合（docs/far-trans-agent.md）")
    ap.add_argument("--stage", choices=("plan", "pilot", "val", "test"), required=True)
    ap.add_argument("--n", type=int, default=None, help="pilot 預設 30、val 預設 200（驗證期替代抽樣的前 n 列）")
    ap.add_argument("--confirm-final", action="store_true")
    ap.add_argument("--quick", action="store_true", help="用 10%% 面板的匯出檔（outputs/far_agent/quick_*）冒煙；不能搭配 --stage test")
    ap.add_argument("--mock", action="store_true", help="不打 API，用替身回應（測試流程）")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--reps", type=int, default=REPS)
    args = ap.parse_args()
    if args.stage == "test" and (not args.confirm_final or args.quick):
        ap.error("--stage test 需要 --confirm-final，且不能搭配 --quick")
    if args.stage == "test" and args.mock and Path(OUT_DIR).resolve() == DEFAULT_OUT_DIR.resolve():
        ap.error("--stage test --mock 不能讀真實的 2022 檔（會印出 2022 的 R、M 平均）；測試請用假資料")
    os.environ["LLM_MAX_CONCURRENCY"] = str(args.workers)
    pre = "quick_" if args.quick else ""
    suffix = "_mock" if args.mock else ""
    if args.stage == "plan":
        smp = json.loads((OUT_DIR / f"{pre}sample_val.json").read_text(encoding="utf-8"))
        meta, rows = load_export(OUT_DIR / f"{pre}export_val.jsonl.gz")
        if any(r["split"] != 1 for r in rows):
            raise AssertionError(FORBIDDEN_STAGE_MSG)
        out = plan_report(rows)
        (OUT_DIR / f"{pre}plan.json").write_text(json.dumps(jf(out), indent=1), encoding="utf-8")
        print(json.dumps(jf(out), indent=1))
        return 0
    step = "step2" if args.stage == "test" else "step1"
    ledger = Ledger(OUT_DIR / f"ledger{suffix}.jsonl")
    cache = Cache(OUT_DIR / f"cache{suffix}.jsonl")
    n = args.n if args.n is not None else (30 if args.stage == "pilot" else 200)
    if args.stage == "test":
        smp = json.loads((OUT_DIR / "sample_test.json").read_text(encoding="utf-8"))
        errs = check_pinned(smp, OUT_DIR / "export_test.jsonl.gz", OUT_DIR / "ctx_test.json")
        if errs and not args.mock:
            for e in errs:
                print("拒絕：" + e)
            return 2
    meta, rows, smp = select_rows(args.stage, n, args.quick)
    log(f"{args.stage}：{len(rows)} 列 × {len(ARMS)} 臂；上限 {CAP[step]:.2f} 美元（帳本已花 {ledger.spent(step):.3f}）")
    try:
        results = run_all_arms(rows, meta, cache, ledger, step, args.mock, args.workers)
    except SpendCapReached as exc:
        print(f"花費上限：{exc}")
        return 3
    except CallFailures as exc:
        print(f"呼叫失敗：{exc}")
        return 4
    cost = cost_report(ledger, step, {(r["id"], a) for r in rows for a in ARMS})
    if args.stage in ("pilot", "val"):
        rep = build_report(rows, results, None, args.reps, crossfit=True)
        rep["cost"], rep["stage"], rep["not_evidence"] = cost, args.stage, "驗證期的數字，不是證據"
        if args.stage == "val":
            fcs = {k: [results[k][r["id"]].forecast for r in rows] for k in ARMS}
            fcs["R"], fcs["M"] = [truncate_tier(r, "R") for r in rows], [truncate_tier(r, "M") for r in rows]
            rep["pinned_calibration"] = {k: {s: list(v) for s, v in fit_calibration(rows, fcs[k]).items()} for k in ("A", "AM", "R", "M")}
        (OUT_DIR / f"report_{args.stage}{pre and '_quick'}{suffix}.json").write_text(json.dumps(jf(rep), ensure_ascii=False, indent=1), encoding="utf-8")
        print_summary(rep, f"{args.stage}（驗證期，不是證據）")
        print(f"花費：{json.dumps(jf(cost), ensure_ascii=False)}；步驟 1 累計 {ledger.spent('step1'):.3f} 美元")
        return 0
    # ---- test ----
    cal_final = {k: {s: tuple(v) for s, v in d.items()} for k, d in (PINNED or {}).get("calibration", {}).items()}
    if args.mock and not cal_final:
        cal_final = {k: {s: (1.0, 0.0) for s in STAGES5} for k in ("A", "AM", "R", "M")}
    rep = build_report(rows, results, cal_final, args.reps, crossfit=False)
    meta_full, rows_full = load_export(OUT_DIR / "export_test.jsonl.gz")
    rep["population"] = {"n_trading_rows_main": len(rows_full), "R_trunc": float(np.mean([-tier_scores(r, "R")["cond"] for r in rows_full])), "M_trunc": float(np.mean([-tier_scores(r, "M")["cond"] for r in rows_full])),
                         "R_full": float(np.mean([-tier_scores(r, "R", truncated=False)["cond"] for r in rows_full])), "M_full": float(np.mean([-tier_scores(r, "M", truncated=False)["cond"] for r in rows_full])),
                         "sample_R_trunc": rep["cond_nll"]["raw"]["R"], "sample_M_trunc": rep["cond_nll"]["raw"]["M"]}
    rep["cost"], rep["stage"], rep["pinned"] = cost, "test", PINNED
    tmp = OUT_DIR / f"far_agent_test{suffix}.tmp.json"
    tmp.write_text(json.dumps(jf(rep), ensure_ascii=False, indent=1), encoding="utf-8")
    print_summary(rep, "test（2022 樣本）")
    print(f"花費：{json.dumps(jf(cost), ensure_ascii=False)}")
    if args.mock:
        return 0
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(tmp), str(OUT_JSON))
    log(f"完成：{OUT_JSON}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

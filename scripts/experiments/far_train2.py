"""FAR-Trans 聯合模型：訓練做法研究第二輪（事先登錄）。專攻 S3「買哪一檔」、換模型架構、加日曆特徵。
設計與事先登錄：docs/far-train2.md。第一輪：scripts/experiments/far_train.py（本檔 import 它，不修改它；第一輪的快取與成員模型只讀不寫）。

階段 A（寫設計、程式、測試；冒煙與基準錨點；**不跑任何槓桿在完整資料上**）：
    uv run --with lightgbm --with scikit-learn --with pyarrow --with optuna --with psutil python scripts/experiments/far_train2.py --part smoke --quick
    ... far_train2.py --part anchor                 # 完整資料：重現第一輪配方 +2.48%，並建 BASE2 五個種子的逐列快取
    ... far_train2.py --part sizes                  # 完整資料：N1 的列數與記憶體估計（不訓練）
階段 B（登錄文件 commit 之後才跑）：--part screen／confirm／recipe --registered。
最後的驗收（一次性）：--part final-dh --confirm-final --registered --recipe <配方 2>；演練 = --part rehearse-dh --quick（DH 換成假遮罩）。

不打 LLM、不連網、不碰 ollama；不用 2022 年（已用 11 次）。LightGBM 與 BLAS 執行緒上限 5。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import far_train as tr  # noqa: E402  （必須在 import numpy 之前：它先設好 BLAS 執行緒上限 5）

import argparse  # noqa: E402
import contextlib  # noqa: E402
import copy  # noqa: E402
import dataclasses  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from datetime import timedelta  # noqa: E402
from typing import Any, Callable, Iterator  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import far_horizon as fh  # noqa: E402
import far_joint as fj  # noqa: E402
import far_joint_tune as ft  # noqa: E402
import far_ladder as fl  # noqa: E402
import far_models as fm  # noqa: E402
import far_next as fn  # noqa: E402
import far_panel as fp  # noqa: E402

tr.apply_threads()  # far_joint_tune import 時把執行緒壓到 3，這裡改回 5

ROOT = tr.ROOT
OUT_DIR2 = ROOT / "outputs" / "far_train2"
OUT_DEV2 = ROOT / "docs" / "experiments" / "far_train2_dev.json"
FIRST_ROUND_DEV = ROOT / "docs" / "experiments" / "far_train_dev.json"
FOLDS = tr.FOLDS
SCREEN_FOLDS, CONFIRM_FOLDS = tr.SCREEN_FOLDS, tr.CONFIRM_FOLDS
SEED_OFFSETS = tr.SEED_OFFSETS
STAGES = tr.STAGES
LAST_ALLOWED = tr.LAST_ALLOWED  # 2021-12-31
REPS, QUICK_REPS = tr.REPS, tr.QUICK_REPS
ANCHOR_TOL = 2e-4  # 錨點：重現第一輪配方的相對改善（值、下界、上界各自）容差 0.02 個百分點
FULL_NEG = 10**9  # N1：不做負例抽樣（每個單位用全部候選）
CF_K, CF_SEED, CF_BLOCKS = 32, 20261123, 4  # N3
MLP_HIDDEN, MLP_BATCH, MLP_PATIENCE, MLP_MAX_EPOCHS = (64, 32), 512, 5, 60  # M1（batch 大小是我訂的，見文件偏離表）
RECIPE1_CODES = ("E", "R", "O3", "C1", "F")  # 第一輪的配方（對照用）
EXCLUSIVE2 = (("N4s", "N1"), ("N4s", "N2"), ("N4s", "N3"), ("N4s", "N4f"), ("M1", "M2"))
SCORER_TAG = ""  # 假的 scorer 注入時設成非空字串，使其快取與真的 scorer 永不相撞


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------
# 槓桿（Spec2）：第一輪的 Spec 加上第二輪的欄位；BASE2 = R + O3 + C1 + F（單一種子），槓桿一次開一個疊在 BASE2 上
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Spec2(tr.Spec):
    n1: bool = False  # S3 用完整候選集訓練與早停
    n2: bool = False  # S3 巢狀結構（類型閘 + 類型內選擇）
    n3: bool = False  # S3 加協同過濾向量特徵
    n4f: bool = False  # S3 加序列模型分數當排名特徵
    n4s: bool = False  # S3 直接用序列模型分數做 softmax
    m1: bool = False  # S2、S4、S6 換成 MLP
    m2: bool = False  # S2、S4、S6 GBM 與 MLP 機率平均
    kcal: bool = False  # S2、S4、S6 加目標週的日曆特徵


BASE2_FIELDS: dict[str, Any] = {"retrain": True, "s5_obj": "softmax", "c1": True, "feat_f": True}
LEVERS2: dict[str, dict[str, Any]] = {
    "E": {"seeds": SEED_OFFSETS},
    "R": {"retrain": True}, "O3": {"s5_obj": "softmax"}, "C1": {"c1": True}, "F": {"feat_f": True},  # 第一輪的槓桿（BASE2 已含；配方 1 與錨點用）
    "N1": {"n1": True}, "N2": {"n2": True}, "N3": {"n3": True}, "N4f": {"n4f": True}, "N4s": {"n4s": True},
    "M1": {"m1": True}, "M2": {"m2": True}, "K": {"kcal": True},
}
LEVER_ORDER2 = ("N1", "N2", "N3", "N4f", "N4s", "M1", "M2", "K")
LEVER_STAGES2: dict[str, tuple[str, ...]] = {
    "E": STAGES, "N1": ("S3",), "N2": ("S3",), "N3": ("S3",), "N4f": ("S3",), "N4s": ("S3",), "M1": ("S2", "S4", "S6"), "M2": ("S2", "S4", "S6"), "K": ("S2", "S4", "S6"),
}
FAMILIES2 = {"M": ("M1", "M2")}  # 同族只帶篩選點估計最好的一個進確認；N4s 與 S3 族的互斥另見 recipe_candidates


def spec2_of(codes: list[str] | tuple[str, ...], on_base2: bool = True) -> Spec2:
    """槓桿代號 → Spec2。on_base2 = True：疊在 BASE2 上（第二輪）；False：從第一輪的基準（全預設）起算（配方 1 與錨點）。互斥或不認得的丟錯。"""
    kw: dict[str, Any] = dict(BASE2_FIELDS) if on_base2 else {}
    for c in codes:
        if c not in LEVERS2:
            raise KeyError(f"不認得的槓桿：{c}")
        kw.update(LEVERS2[c])
    for a, b in EXCLUSIVE2:
        if a in codes and b in codes:
            raise ValueError(f"{a} 與 {b} 互斥")
    return Spec2(**kw)


def base2(seeds: tuple[int, ...] = (0,)) -> Spec2:
    return Spec2(seeds=seeds, **BASE2_FIELDS)


def as_spec(spec: Spec2) -> tr.Spec:
    """去掉第二輪欄位的第一輪 Spec（第一輪的函式只看得懂這些）。"""
    return tr.Spec(**{f.name: getattr(spec, f.name) for f in dataclasses.fields(tr.Spec)})


def _extra_parts(stage: str, spec: Spec2, member: bool = False) -> list[str]:
    parts: list[str] = []
    if stage == "S3":
        parts = [n for n, v in (("N1", spec.n1), ("N2", spec.n2 and not member), ("N3f", spec.n3), ("N4f", spec.n4f), ("N4s", spec.n4s)) if v]
        if SCORER_TAG and (spec.n4f or spec.n4s):
            parts.append(SCORER_TAG)
    elif stage in ("S2", "S4", "S6"):
        parts = [n for n, v in (("M1", spec.m1), ("M2", spec.m2), ("K", spec.kcal)) if v]
    return parts


def stage_tag2(stage: str, spec: Spec2, member: bool = False) -> str:
    """快取檔名用的標籤。第二輪欄位全關 = 第一輪的 tr.stage_tag（成員與快取可直接沿用）；member = True 時 N2 不算（N2 只是同一批分數的後處理）。"""
    if stage == "S3" and spec.n4s:
        spec = dataclasses.replace(spec, seeds=(0,))  # N4s 沒有任何種子相關的部分（分數是確定的）：五個種子與 E 共用同一份快取，不重複掃描
    base = tr.stage_tag(stage, as_spec(spec))
    ex = _extra_parts(stage, spec, member)
    if not ex:
        return base
    return "_".join(([] if base == "default" else [base]) + [x if x == SCORER_TAG else f"{x}-True" for x in ex])


def affected2(spec: Spec2, ref: Spec2) -> tuple[str, ...]:
    """spec 相對 ref（同一個種子）會改變的階段。"""
    a, b = dataclasses.replace(spec, seeds=(0,)), dataclasses.replace(ref, seeds=(0,))
    return tuple(s for s in STAGES if stage_tag2(s, a) != stage_tag2(s, b))


# ---------------------------------------------------------------------------------------------
# 防護：N3 的矩陣、N2 的類型計數的訓練、擬合、校準、評估，一律不得含 DH、測試期、2021-12-31 之後；final-dh 只放寬「評估」一項
# ---------------------------------------------------------------------------------------------


def assert_fit_mask(m: np.ndarray, jd: Any, name: str = "fit", dh_extra: np.ndarray | None = None) -> None:
    """任何擬合、校準、特徵分解用的列遮罩：不得含 DH（含演練的假 DH）、測試期（split 2）、目標週結束日晚於 2021-12-31 的列。所有路徑（含 final-dh）都適用。"""
    m = np.asarray(m, bool)
    if np.any(jd.is_dh[m]):
        raise AssertionError(f"{name}：擬合遮罩不得含 DH")
    if dh_extra is not None and np.any(np.asarray(dh_extra, bool)[m]):
        raise AssertionError(f"{name}：擬合遮罩不得含 DH（演練的假遮罩）")
    if np.any(jd.split1[m] == 2):
        raise AssertionError(f"{name}：擬合遮罩不得含測試期（split 2）")
    if np.any(jd.t_end[m] > LAST_ALLOWED):
        raise AssertionError(f"{name}：遮罩不得超過 {LAST_ALLOWED.date()}")


def assert_eval_mask(m: np.ndarray, jd: Any, name: str = "ev", dh_mask: np.ndarray | None = None) -> None:
    """評估遮罩。一般路徑：不得含 DH、測試期、2021-12-31 之後。final-dh 路徑（dh_mask 給定）：評估列必須全是 DH，其餘兩項仍然禁止。"""
    m = np.asarray(m, bool)
    if np.any(jd.split1[m] == 2):
        raise AssertionError(f"{name}：評估遮罩不得含測試期（split 2）")
    if np.any(jd.t_end[m] > LAST_ALLOWED):
        raise AssertionError(f"{name}：遮罩不得超過 {LAST_ALLOWED.date()}")
    if dh_mask is None:
        if np.any(jd.is_dh[m]):
            raise AssertionError(f"{name}：這條路徑的評估遮罩不得含 DH（只有 final-dh 可以）")
    else:
        if not m.any() or not np.all(np.asarray(dh_mask, bool)[m]):
            raise AssertionError(f"{name}：final-dh 的評估遮罩必須全是 DH 列")


def guard2(per: fj.Period, jd: Any, dh_mask: np.ndarray | None = None) -> None:
    """一個期間的三個遮罩。dh_mask = None：一般路徑（三個遮罩都不得含 DH）；dh_mask 給定（final-dh；演練時是假遮罩）：訓練與校準仍不得含 DH，評估必須全是 DH。"""
    fj.check_period(per, jd, "val") if dh_mask is None else None
    for nm in ("train", "cal"):
        assert_fit_mask(getattr(per, nm), jd, f"{per.name}.{nm}", dh_extra=dh_mask)
    assert_eval_mask(per.ev, jd, f"{per.name}.ev", dh_mask)


def assert_event_clean(cid: np.ndarray, week: np.ndarray, jd: Any, name: str = "events") -> None:
    """進 N3 矩陣的買進事件本身：客戶不是 DH、事件週的週日不晚於 2021-12-31。"""
    cid, week = np.asarray(cid, np.int64), np.asarray(week, np.int64)
    if len(cid) and np.any(jd.ctx.is_dh[cid]):
        raise AssertionError(f"{name}：矩陣的買進事件不得含 DH 客戶")
    if len(week) and np.any(fp.week_end(week, jd.cfg.start) > LAST_ALLOWED):
        raise AssertionError(f"{name}：買進事件不得晚於 {LAST_ALLOWED.date()}")


def make_fold2(jd: Any, q: str, sel: dict[str, str | None]) -> tr.FoldCtx:
    per = ft.period_fold_tune(jd, q)  # 不在 2020Q1–2021Q4 的季直接丟錯；評估列不含 DH
    return tr.make_ctx(jd, per, q, sel, lambda p: guard2(p, jd))


def period_final_dh(jd: Any, q: str, dh_mask: np.ndarray | None = None) -> tuple[fj.Period, np.ndarray]:
    """final-dh：訓練與校準 = 該折的（非 DH）遮罩；評估 = 測試季內的 DH 列。dh_mask 給定 = 演練（假的 DH：從非 DH 客戶抽一群，並把他們從訓練與校準拿掉）。"""
    per = ft.period_fold_tune(jd, q)
    dh = jd.is_dh if dh_mask is None else np.asarray(dh_mask, bool)
    qs, qe = fj.quarter_bounds(q)
    ev = (jd.t_start >= qs) & (jd.t_end <= qe) & dh
    per2 = fj.Period(f"finaldh_{q}", per.train & ~dh, per.cal & ~dh, ev, False, min(qe, ft.STEP1_END))
    guard2(per2, jd, dh)
    return per2, dh


# ---------------------------------------------------------------------------------------------
# 沿用第一輪的快取與成員模型（只讀 outputs/far_train/，寫到 outputs/far_train2/）
# ---------------------------------------------------------------------------------------------


REUSE_FIRST_ROUND = True  # False = 不沿用第一輪的成員與 BASE 快取（冒煙的「旗標全關 = 第一輪」核對用，兩邊都從頭訓練）


@contextlib.contextmanager
def no_reuse() -> Iterator[None]:
    global REUSE_FIRST_ROUND
    old = REUSE_FIRST_ROUND
    REUSE_FIRST_ROUND = False
    try:
        yield
    finally:
        REUSE_FIRST_ROUND = old


@contextlib.contextmanager
def deterministic_lgb() -> Iterator[None]:
    """「旗標全關 = 第一輪」的核對用：暫時把兩種 GBM 設定強制成 row-wise 並要求確定性，離開一定還原。
    背景（**推測**，沒有進一步驗證）：LightGBM 預設在第一次迭代用計時決定 row-wise 或 col-wise 建直方圖，機器忙時選擇會變。觀察到的證據：同一個 S5 成員重訓，
    強制 col-wise 與強制 row-wise 各自可重現（重跑 2 次逐位相等）但彼此不同；第一輪存的成員和兩者都不完全相等，與「原模型與重訓兩次呼叫各自自動選」相容。"""
    keys = {"force_row_wise": True, "deterministic": True}
    old = (dict(fn.RANK_PARAMS), dict(fm.GBM_PARAMS))
    fn.RANK_PARAMS.update(keys)
    fm.GBM_PARAMS.update(keys)
    try:
        yield
    finally:
        for d, o in ((fn.RANK_PARAMS, old[0]), (fm.GBM_PARAMS, old[1])):
            d.clear()
            d.update(o)


def old_paths(paths: tr.Paths) -> tr.Paths:
    return tr.Paths(paths.quick)


def _copy_if_missing(src: Path, dst: Path) -> bool:
    if dst.exists() or not src.exists():
        return dst.exists()
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return True


def import_base(paths: tr.Paths, q: str) -> None:
    if not REUSE_FIRST_ROUND:
        return
    _copy_if_missing(tr.base_path(old_paths(paths), q), tr.base_path(paths, q))


def import_member(paths: tr.Paths, q: str, stage: str, tag: str) -> None:
    if not REUSE_FIRST_ROUND:
        return
    old = old_paths(paths)
    srcs, dsts = tr._member_files(old, q, stage, tag), tr._member_files(paths, q, stage, tag)
    if all(s.exists() for s in srcs[:2]):
        for s, d in zip(srcs, dsts):
            _copy_if_missing(s, d)


@contextlib.contextmanager
def first_round_reuse() -> Iterator[None]:
    """在這個範圍內，第一輪的 get_member／run_base 先把第一輪已存的成員模型與 BASE 快取複製到本輪的目錄（讀舊寫新）；離開一定還原。"""
    og_member, og_base = tr.get_member, tr.run_base

    def get_member(paths, q, stage, spec1, build):
        import_member(paths, q, stage, tr.stage_tag(stage, spec1))
        return og_member(paths, q, stage, spec1, build)

    def run_base(jd, p1, q, paths, force=False):
        import_base(paths, q)
        return og_base(jd, p1, q, paths, force)

    tr.get_member, tr.run_base = get_member, run_base
    try:
        yield
    finally:
        tr.get_member, tr.run_base = og_member, og_base


def get_member2(paths: tr.Paths, q: str, stage: str, spec1: Spec2, build: Callable[[], dict[str, Any]], fingerprint: str | None = None) -> dict[str, Any]:
    """第二輪的 S3 成員（單一種子）：標籤 = stage_tag2(member=True)（N2 不算）。第一輪相容的標籤先從第一輪複製。"""
    import lightgbm as lgb

    if len(spec1.seeds) != 1:
        raise ValueError("get_member2 只處理單一種子")
    tag = stage_tag2(stage, spec1, member=True)
    import_member(paths, q, stage, tag)
    jf, of, nf = tr._member_files(paths, q, stage, tag)
    meta0 = json.loads(jf.read_text(encoding="utf-8")) if jf.exists() else {}
    stale = fingerprint is not None and meta0.get("fp") != fingerprint  # N4f：分數檔重訓過 → 成員作廢重訓
    if jf.exists() and of.exists() and (not spec1.retrain or nf.exists()) and not stale:
        meta = meta0
        orig = (lgb.Booster(model_file=str(of)), int(meta["it"]))
        new = (lgb.Booster(model_file=str(nf)), int(meta["it_new"])) if spec1.retrain else orig
        return {"orig": orig, "new": new, "n_tr": meta["n_tr"], "n_va": meta["n_va"], "seconds": meta.get("seconds"), "cached": True}
    t0 = time.time()
    r = build()
    sec = round(time.time() - t0, 1)
    jf.parent.mkdir(parents=True, exist_ok=True)
    b, it = r["orig"]
    b.save_model(str(of), num_iteration=it)
    if spec1.retrain:
        r["new"][0].save_model(str(nf), num_iteration=r["new"][1])
    jf.write_text(json.dumps({"it": it, "it_new": r["new"][1], "n_tr": r["n_tr"], "n_va": r["n_va"], "seconds": sec, **({"fp": fingerprint} if fingerprint is not None else {})}), encoding="utf-8")
    r["seconds"], r["cached"] = sec, False
    return r


# ---------------------------------------------------------------------------------------------
# K：日曆特徵（目標週；只用日期算術，事先就知道）
# ---------------------------------------------------------------------------------------------

K_NAMES = ["k_open_days", "k_has_holiday", "k_holy_week", "k_easter_monday", "k_xmas_newyear", "k_month_end", "k_quarter_end", "k_dec_last2", "k_jan_first2", "k_aug"]


def calendar_matrix(n_weeks: int, start: pd.Timestamp) -> np.ndarray:
    """(n_weeks, 10)：第 w 週（編號 0 起，週一到週日）的日曆特徵。
    開市日數 = 5 − 平日國定假日數（far_horizon 的希臘假日近似）；含國定假日；聖週（含東正教耶穌受難日）；含復活節星期一；含 12/25 或 1/1；含月底；含季末；
    12 月最後兩週與 1 月前兩週（週四落在 12/18–12/31、1/1–1/14，剛好各兩週）；8 月（週四在 8 月）。"""
    from dateutil.easter import EASTER_ORTHODOX, easter

    days = pd.date_range(start, periods=n_weeks * 7, freq="D")
    tab = fh.calendar_table(n_weeks, start)
    years = range(days[0].year, days[-1].year + 1)
    gf = {easter(y, EASTER_ORTHODOX) - timedelta(days=2) for y in years}
    em = {easter(y, EASTER_ORTHODOX) + timedelta(days=1) for y in years}
    dates = np.array([d.date() for d in days]).reshape(n_weeks, 7)
    in_set = lambda s: np.array([any(d in s for d in row) for row in dates])  # noqa: E731
    mon, dom = days.month.to_numpy().reshape(n_weeks, 7), days.day.to_numpy().reshape(n_weeks, 7)
    thu_m, thu_d = mon[:, 3], dom[:, 3]
    cols = [5.0 - tab["n_hol"], (tab["n_hol"] > 0).astype(float), in_set(gf).astype(float), in_set(em).astype(float),
            (((mon == 12) & (dom == 25)) | ((mon == 1) & (dom == 1))).any(1).astype(float), tab["month_end"], tab["qtr_end"],
            ((thu_m == 12) & (thu_d >= 18)).astype(float), ((thu_m == 1) & (thu_d <= 14)).astype(float), (thu_m == 8).astype(float)]
    return np.stack(cols, axis=1).astype(np.float32)


class CalStore:
    """原點週 t 的列 → 目標週（t + 1）的日曆特徵。"""

    def __init__(self, n_weeks: int, start: pd.Timestamp):
        self.mat = calendar_matrix(n_weeks + 2, start)

    def feats(self, origin_week: np.ndarray) -> np.ndarray:
        return self.mat[np.asarray(origin_week, np.int64) + 1]


# ---------------------------------------------------------------------------------------------
# M1／M2：表格階段的 MLP（用 partial_fit 逐 epoch 訓練，看校準期 logloss 早停）
# ---------------------------------------------------------------------------------------------


def fit_epochs(step: Callable[[], None], evaluate: Callable[[], float], snapshot: Callable[[], Any], patience: int, max_epochs: int) -> tuple[int, list[float], Any]:
    """逐 epoch 訓練 + 早停（越小越好）。step() 跑一個 epoch；evaluate() 回傳校準期損失；snapshot() 在刷新最佳時呼叫並回傳要保留的狀態。
    回傳（最佳 epoch，逐 epoch 損失，最佳狀態）。連續 patience 個 epoch 沒有刷新就停；最多 max_epochs。"""
    best, best_ep, bad, losses, state = math.inf, 0, 0, [], None
    for ep in range(1, max_epochs + 1):
        step()
        loss = float(evaluate())
        losses.append(loss)
        if loss < best:
            best, best_ep, bad, state = loss, ep, 0, snapshot()
        else:
            bad += 1
            if bad >= patience:
                break
    return best_ep, losses, state


class MlpModel:
    """MLPClassifier + fm.Prep；predict 回傳 (n, K) 機率（沒見過的類別 = 0）。介面和 LightGBM 的 predict 對齊（num_iteration 被忽略）。"""

    def __init__(self, prep: Any, clf: Any, K: int):
        self.prep, self.clf, self.K = prep, clf, K

    def predict(self, X: np.ndarray, num_iteration: int | None = None, raw_score: bool = False) -> np.ndarray:
        P = np.zeros((len(X), self.K))
        P[:, self.clf.classes_.astype(int)] = self.clf.predict_proba(self.prep.transform(X))
        return P


class Blend:
    """機率的線性平均（M2：GBM 與 MLP 各 0.5）。"""

    def __init__(self, models: list[Any], weights: list[float] | None = None):
        self.models = models
        self.w = weights or [1.0 / len(models)] * len(models)

    def predict(self, X: np.ndarray, num_iteration: int | None = None, raw_score: bool = False) -> np.ndarray:
        return sum(w * m.predict(X) for w, m in zip(self.w, self.models))


class GbmProb:
    """LightGBM 多類 booster + 棵數 → predict 回傳 (n, K)。"""

    def __init__(self, b: Any, it: int, K: int):
        self.b, self.it, self.K = b, it, K

    def predict(self, X: np.ndarray, num_iteration: int | None = None, raw_score: bool = False) -> np.ndarray:
        return self.b.predict(X, num_iteration=self.it).reshape(len(X), self.K)


def _new_mlp(seed: int) -> Any:
    from sklearn.neural_network import MLPClassifier

    return MLPClassifier(hidden_layer_sizes=MLP_HIDDEN, batch_size=MLP_BATCH, random_state=int(seed), shuffle=True)


def _logloss(P: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(np.maximum(P[np.arange(len(y)), y], 1e-12)).mean())


def train_mlp(Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, yva: np.ndarray, names: list[str], K: int, seed: int, retrain: bool) -> dict[str, Any]:
    """前處理沿用 fm.Prep；隱藏層 (64, 32)；partial_fit 一次 = 一個 epoch；校準期 logloss 早停（耐心 5、最多 60 epoch），還原最佳 epoch 的權重。
    retrain：用 訓練 ∪ 校準 從頭再訓最佳 epoch 數（Prep 也在聯集上重擬合）。回傳 {"orig": (MlpModel, 最佳 epoch), "new": (MlpModel, epoch 數)}。"""
    prep = fm.Prep(list(names)).fit(Xtr)
    A, B = prep.transform(Xtr), prep.transform(Xva)
    clf = _new_mlp(seed)
    classes = np.arange(K)
    yva = np.asarray(yva, np.int64)
    ytr = np.asarray(ytr, np.int64)

    def evaluate() -> float:
        P = np.zeros((len(B), K))
        P[:, clf.classes_.astype(int)] = clf.predict_proba(B)
        return _logloss(P, yva)

    best_ep, losses, state = fit_epochs(lambda: clf.partial_fit(A, ytr, classes=classes), evaluate, lambda: copy.deepcopy(clf), MLP_PATIENCE, MLP_MAX_EPOCHS)
    best = state if state is not None else clf
    orig = MlpModel(prep, best, K)
    out: dict[str, Any] = {"orig": (orig, best_ep), "new": (orig, best_ep), "losses": losses, "n_tr": int(len(ytr)), "n_va": int(len(yva))}
    if retrain:
        X2, y2 = np.concatenate([Xtr, Xva]), np.concatenate([ytr, yva])
        prep2 = fm.Prep(list(names)).fit(X2)
        A2 = prep2.transform(X2)
        clf2 = _new_mlp(seed)
        for _ in range(max(best_ep, 1)):
            clf2.partial_fit(A2, y2, classes=classes)
        out["new"] = (MlpModel(prep2, clf2, K), best_ep)
    return out


@contextlib.contextmanager
def patched_tab_fit2(spec: Spec2, cap: dict[str, Any]) -> Iterator[None]:
    """fj.tab_stage 內只有 L3 用 fm.fit_gbm。在這個範圍內換成依 spec 訓練的版本（GBM／MLP／兩者平均；種子平均、重訓）；離開一定還原。"""
    orig = fm.fit_gbm

    def fit(X_tr, y_tr, X_va, y_va, names, objective="binary", num_class=None, w_tr=None, w_va=None):
        if objective != "multiclass":
            raise AssertionError("patched_tab_fit2 只處理表格階段的多類 GBM")
        if spec.tau is not None or spec.last_weeks is not None:
            raise AssertionError("第二輪不用近期加權與視窗")
        K = int(num_class)
        origs, news = [], []
        for k in spec.seeds:
            members_o, members_n, its = [], [], []
            if not spec.m1:
                g = tr.train_one("multi", tr.Data(X_tr, y_tr, X_va, y_va, list(names), None, None, None, K), fm.SEED + k, spec.retrain)
                members_o.append(GbmProb(g["orig"][0], g["orig"][1], K))
                members_n.append(GbmProb(g["new"][0], g["new"][1], K))
                its.append((g["orig"][1], g["new"][1]))
            if spec.m1 or spec.m2:
                m = train_mlp(X_tr, y_tr, X_va, y_va, list(names), K, fm.SEED + k, spec.retrain)
                members_o.append(m["orig"][0])
                members_n.append(m["new"][0])
                its.append((m["orig"][1], m["new"][1]))
            wrap = (lambda ms: ms[0]) if len(members_o) == 1 else (lambda ms: Blend(ms))
            origs.append((wrap(members_o), its[0][0]))
            news.append((wrap(members_n), its[0][1]))
            cap.setdefault("rounds_parts", []).append(its)
            if spec.m1 or spec.m2:
                cap.setdefault("mlp_epochs", []).append(int(its[-1][0]))
        cap["rounds"] = [m[1] for m in origs]
        cap["rounds_new"] = [m[1] for m in news]
        return tr.Scorer(news), tr.mean_rounds(news)

    fm.fit_gbm = fit
    try:
        yield
    finally:
        fm.fit_gbm = orig


# ---------------------------------------------------------------------------------------------
# 表格階段（S2、S4、S6）：和 tr.tab_arm 同一份邏輯，多了 K 的日曆特徵與 M1／M2 的模型
# ---------------------------------------------------------------------------------------------


def tab_arm2(stage: str, jd: Any, p1: Any, fc: tr.FoldCtx, spec: Spec2, fs: tr.FeatureStore, cal: CalStore, diag: bool = False) -> tr.StageRes:
    t0 = time.time()
    per = fc.per_for(jd, spec)
    o = jd.out
    extras: list[tuple[list[str], Callable[[np.ndarray], np.ndarray]]] = []
    if stage == "S2":
        y, pop, K = jd.y_class.astype(np.int64), jd.y_class >= 0, 3
        names = [*fm.BEH, *fp.OWN_HISTORY]

        def base_x(r):
            return np.hstack([jd.beh[r], jd.own[r]])
    elif stage == "S4":
        y, pop, K = fc.y4, o.has_buy, fj.S4_BINS
        names = [*fm.BEH, *fl.AMT]

        def base_x(r):
            return np.hstack([jd.beh[r], jd.amt_feat[r]])
        if spec.c1:
            extras.append((tr.C1_NAMES, fs.c1_feats))
    elif stage == "S6":
        y, pop, K = jd.s6_bin.astype(np.int64), jd.s6_bin >= 0, 3
        names = list(fj.S5_NAMES)

        def base_x(r):
            return np.hstack([jd.beh[r], fj.holding_feats(jd, p1, r, jd.prim_pos[r])])
        if spec.c2:
            extras.append((tr.C2_NAMES, lambda r: tr.c2_flag(jd.y_class[r])))
    else:
        raise KeyError(stage)
    if spec.feat_f:
        extras.insert(0, (tr.F_NAMES, fs.f_feats))
    if spec.kcal:
        extras.append((K_NAMES, lambda r: cal.feats(jd.week[r])))
    names = [*names, *[n for ns, _f in extras for n in ns]]

    def xfn(r: np.ndarray) -> np.ndarray:
        return np.hstack([base_x(r)] + [f(r) for _ns, f in extras]) if extras else base_x(r)

    pr = fc.ev_rows[pop[fc.ev_rows]]
    tr_rows = np.flatnonzero(pop & per.train)
    cap: dict[str, Any] = {}
    with patched_tab_fit2(spec, cap):
        r = fj.tab_stage(stage, jd, per, xfn, names, y, pop, None, K, pr, locked_model=fc.sel.get(stage))
    if r["info"].get("dropped"):
        raise tr.StageDropped(f"{fc.q} {stage}：訓練列太少")
    P = r["P"]["model"]
    tr.check_probs(P)
    info: dict[str, Any] = {"rounds": cap.get("rounds"), "rounds_new": cap.get("rounds_new"), "n_train": int(len(tr_rows)), "locked_model": fc.sel.get(stage), "would_select": r["info"].get("model_selected_this_run"),
                            "cal_nll_by_model": r["info"].get("cal_nll_by_model"), "seconds": round(time.time() - t0, 1), "n_features": len(names)}
    if cap.get("mlp_epochs"):
        info["mlp_epochs"] = cap["mlp_epochs"]
    lp = fj.stage_lp(P, y[pr])
    return tr.StageRes(fc.align(pr, lp), {}, info)


# ---------------------------------------------------------------------------------------------
# S3 的共用零件：選項集的訓練集（含額外特徵）、掃描（含類型統計）、N1 的完整候選集訓練與早停
# ---------------------------------------------------------------------------------------------

ROLE_TRAIN, ROLE_CAL, ROLE_EV, ROLE_EV_UNION = "train", "cal", "ev", "ev_union"


class Extras:
    """排名模型的額外特徵來源（N3、N4f）。feats(sub, u, a, role) → (n, m)。"""

    names: list[str] = []

    def feats(self, sub: np.ndarray, u: np.ndarray, a: np.ndarray, role: str) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def coverage(self) -> dict[str, Any]:
        return {}


class ComboExtras(Extras):
    def __init__(self, parts: list[Extras]):
        self.parts = parts
        self.names = [n for p in parts for n in p.names]

    def feats(self, sub, u, a, role):
        return np.hstack([p.feats(sub, u, a, role) for p in self.parts])

    def coverage(self):
        return {k: v for p in self.parts for k, v in p.coverage().items()}


def train_set2(p1: Any, uidx: np.ndarray, n_back: int, seed: int, neg: int, ex: Extras | None = None, role: str = ROLE_TRAIN, chunk: int = 3000) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """tr.p1_train_set_x 的複本，多了額外特徵。ex = None 且 neg 相同時與它逐位相等（測試）。neg = FULL_NEG：每個單位用全部候選（N1）。"""
    rng = np.random.default_rng(seed)
    Xs, ys, gs, ug = [], [], [], []
    for c0 in range(0, len(uidx), chunk):
        sub = uidx[c0:c0 + chunk]
        u, a = p1.gen_pairs(sub, n_back)
        if len(u) == 0:
            continue
        truth = p1.truth_flag(sub, u, a)
        npos = np.bincount(u, weights=truth, minlength=len(sub))
        r = rng.random(len(u))
        r[truth] = -1.0
        o = np.lexsort((r, u))
        ustart = np.r_[0, np.flatnonzero(np.diff(u[o])) + 1]
        cnt = np.diff(np.r_[ustart, len(u)])
        pos_in = np.arange(len(u)) - np.repeat(ustart, cnt)
        take = np.zeros(len(u), bool)
        take[o] = pos_in < (neg + np.repeat(npos[u[o][ustart]], cnt)).astype(np.int64)
        take &= (npos[u] > 0)
        if not take.any():
            continue
        u, a, truth = u[take], a[take], truth[take]
        f = p1.features(sub, u, a)
        X = p1.matrix(f)
        if ex is not None:
            X = np.hstack([X, ex.feats(sub, u, a, role)])
        Xs.append(X)
        ys.append(truth.astype(np.int8))
        bc = np.bincount(u)
        keep = np.flatnonzero(bc > 0)
        gs.append(bc[keep])
        ug.append(sub[keep])
    n_feat = len(fn.P1_FEATURES) + (len(ex.names) if ex is not None else 0)
    if not Xs:
        return np.zeros((0, n_feat), np.float32), np.zeros(0, np.int8), np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(gs), np.concatenate(ug)


def make_feval_min_t(y: np.ndarray, sizes: np.ndarray, temps: tuple[float, ...] | None = None) -> Callable:
    """N1 的早停：校準期完整候選集的群內 softmax 負對數似然，對溫度格點取最小。"""
    temps = tuple(temps if temps is not None else tr.TEMPS_EXT)
    y = np.asarray(y, np.float64)
    starts, gid = tr._group_index(sizes)
    ysum = np.add.reduceat(y, starts)
    has = ysum > 0

    def feval(preds: np.ndarray, _ds: Any) -> tuple[str, float, bool]:
        s = np.asarray(preds, np.float64)
        m = np.maximum.reduceat(s, starts)
        st = np.add.reduceat(y * s, starts) / np.where(has, ysum, 1.0)
        best = math.inf
        for T in temps:
            Z = np.add.reduceat(np.exp((s - m[gid]) / T), starts)
            nll = -(st / T - (m / T + np.log(Z)))
            best = min(best, float(nll[has].mean()))
        return "softmax_nll_minT", best, False

    return feval


def train_rank_full(d: tr.Data, seed: int, retrain: bool) -> dict[str, Any]:
    """N1：lambdarank 目標、完整候選集；早停看校準期完整候選集的 softmax 負對數似然（溫度格點取最小）。其餘同 tr.train_one 的排名設定。"""
    import lightgbm as lgb

    params = {**fn.RANK_PARAMS, "verbose": -1, "num_threads": fn.THREADS, "seed": int(seed), "objective": "lambdarank", "metric": "None"}
    dtr = lgb.Dataset(d.Xtr, d.ytr, group=d.gtr, feature_name=list(d.names), free_raw_data=True)
    dva = lgb.Dataset(d.Xva, d.yva, group=d.gva, reference=dtr)
    b = lgb.train(params, dtr, tr.ROUNDS_RANK, valid_sets=[dva], feval=make_feval_min_t(d.yva, d.gva), callbacks=[lgb.early_stopping(fn.RANK_PATIENCE, verbose=False)])
    it = int(b.best_iteration)
    out: dict[str, Any] = {"orig": (b, it), "new": (b, it), "n_tr": int(len(d.ytr)), "n_va": int(len(d.yva))}
    if retrain:
        r2 = tr.retrain_rounds(it, len(d.ytr), len(d.yva))
        X2, y2, g2 = np.concatenate([d.Xtr, d.Xva]), np.concatenate([d.ytr, d.yva]), np.concatenate([d.gtr, d.gva])
        dtr2 = lgb.Dataset(X2, y2, group=g2, feature_name=list(d.names), free_raw_data=True)
        out["new"] = (lgb.train(params, dtr2, r2), r2)
    return out


# ---- N2：類型 ----

TYPE_NAMES = ("held", "prev_bought", "never_bought")
GATE_EXTRA = ["g_cum_held", "g_cum_prev", "g_cum_new", "g_ncand_held", "g_ncand_prev", "g_ncand_new"]


def pair_types(held: np.ndarray, ln_buy: np.ndarray) -> np.ndarray:
    """候選資產對該客戶、在第 t 週的類型：0 = 現在持有、1 = 以前（行為）買過但現在沒持有、2 = 從沒買過（也沒持有）。ln_buy = log1p(到第 t 週買過幾次)。"""
    return np.where(np.asarray(held) > 0, 0, np.where(np.asarray(ln_buy) > 0, 1, 2)).astype(np.int64)


def cum_type_counts(ev_cid: np.ndarray, ev_week: np.ndarray, ev_type: np.ndarray, n_cust: int, n_weeks: int) -> np.ndarray:
    """cs[客戶, 類型, 週] = 到該週（含）為止，三種類型的買進事件累計次數。事件週 w 的類型是用原點週 w − 1 以前的資訊判的，所以到第 t 週的累計不含任何第 t 週之後的事件。"""
    flat = (np.asarray(ev_cid, np.int64) * 3 + np.asarray(ev_type, np.int64)) * n_weeks + np.asarray(ev_week, np.int64)
    cnt = np.bincount(flat, minlength=n_cust * 3 * n_weeks).reshape(n_cust, 3, n_weeks)
    return np.cumsum(cnt, axis=2, dtype=np.int32)


class TypeStore:
    """每個有買進的面板列：候選集內三種類型各幾檔、實際買進那一檔的類型（不在候選集 = −1）、到第 t 週為止三種類型的累計買進次數。
    這些量只用第 t 週以前的資訊，與折無關，所以對全部有買進的列算一次、存檔。"""

    def __init__(self, n_c: np.ndarray, ttype: np.ndarray, cum: np.ndarray):
        self.n_c, self.ttype, self.cum = n_c, ttype, cum

    @staticmethod
    def build(jd: Any, p1: Any, chunk: int = 4000) -> "TypeStore":
        o = jd.out
        n = jd.n
        n_c, ttype = np.zeros((n, 3), np.int16), np.full(n, -1, np.int8)
        rows = np.flatnonzero(o.has_buy)
        for c0 in range(0, len(rows), chunk):
            sub = rows[c0:c0 + chunk]
            u, a = p1.gen_pairs(sub, fj.N_BACK)
            if len(u) == 0:
                continue
            f = p1.features(sub, u, a, light=True)
            pt = pair_types(f["p_held"], f["p_lnbuy"])
            n_c[sub] = np.bincount(u * 3 + pt, minlength=len(sub) * 3).reshape(len(sub), 3)
            truth = p1.truth_flag(sub, u, a)
            ttype[sub[u[truth]]] = pt[truth]
        ev = p1.ctx.ev
        b = ev[(~ev["is_open"].to_numpy()) & (ev["side"].to_numpy() == 1)].drop_duplicates(["cid", "isin", "week"])
        ecid, easset, eweek = b["cid"].to_numpy(np.int64), b["isin"].to_numpy(np.int64), b["week"].to_numpy(np.int64)
        ok = eweek >= 1
        ecid, easset, eweek = ecid[ok], easset[ok], eweek[ok]
        held, _r, _g = p1.posi.query(ecid, easset, eweek - 1)
        nb, _l = p1.pi_buy.query(ecid, easset, eweek - 1)
        et = pair_types(held, np.log1p(nb))
        cs = cum_type_counts(ecid, eweek, et, len(jd.ctx.customers), jd.W)
        cum = np.zeros((n, 3), np.float32)
        cum[:] = cs[jd.cid, :, jd.week]
        return TypeStore(n_c, ttype, cum)

    def gate_x(self, jd: Any, rows: np.ndarray) -> np.ndarray:
        return np.hstack([jd.beh[rows], self.cum[rows], self.n_c[rows].astype(np.float32)])

    def save(self, path: Path) -> None:
        tr.save_npz(path, {"n_c": self.n_c, "ttype": self.ttype, "cum": self.cum}, {"n": int(len(self.ttype))})

    @staticmethod
    def load(path: Path) -> "TypeStore":
        a, _ = tr.load_npz(path)
        return TypeStore(a["n_c"], a["ttype"], a["cum"])


def typed_stats(u: np.ndarray, n_units: int, truth: np.ndarray, score: np.ndarray, ptype: np.ndarray, temps: tuple[float, ...]) -> dict[str, np.ndarray]:
    """每個單位、每個類型、每個溫度的 log Σ exp(s/T)（該類型沒有候選 = −inf）、各類型的候選數、實際買進那一檔的類型（不在候選 = −1）。"""
    J = len(temps)
    u, ptype = np.asarray(u, np.int64), np.asarray(ptype, np.int64)
    tl = np.full((n_units, 3, J), -np.inf)
    n_c = np.bincount(u * 3 + ptype, minlength=n_units * 3).reshape(n_units, 3) if len(u) else np.zeros((n_units, 3), np.int64)
    tt = np.full(n_units, -1, np.int8)
    if len(u):
        truth = np.asarray(truth, bool)
        tt[u[truth]] = ptype[truth]
        s = np.asarray(score, np.float64)
        key = u * 3 + ptype
        o = np.argsort(key, kind="stable")
        ks, ss = key[o], s[o]
        starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
        gk = ks[starts]
        gid = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(ks)]))
        m = np.maximum.reduceat(ss, starts)
        for j, T in enumerate(temps):
            Z = np.add.reduceat(np.exp((ss - m[gid]) / T), starts)
            tl[gk // 3, gk % 3, j] = m / T + np.log(Z)
    return {"tlogz": tl, "n_c": n_c.astype(np.int64), "ttype": tt}


def scan2(p1: Any, rows: np.ndarray, score_fn: Callable, ex: Extras | None, role: str, typed: bool = False, need_feat: bool = True, chunk: int = 2000) -> dict[str, np.ndarray]:
    """rows 的選項集統計（tr.s3_scan 的複本，多了額外特徵、類型統計、可換掉模型的 score_fn(X, sub, u, a)）。"""
    parts, tparts = [], []
    for c0 in range(0, len(rows), chunk):
        sub = rows[c0:c0 + chunk]
        u, a = p1.gen_pairs(sub, fj.N_BACK)
        if len(u) == 0:
            parts.append(fj.pair_stats(np.zeros(0, np.int64), len(sub), np.zeros(0, bool), np.zeros(0), {}))
            if typed:
                tparts.append(typed_stats(np.zeros(0, np.int64), len(sub), np.zeros(0, bool), np.zeros(0), np.zeros(0, np.int64), tuple(fj.TEMPS)))
            continue
        f = X = None
        if need_feat or typed:
            f = p1.features(sub, u, a)
        if need_feat:
            X = p1.matrix(f)
            if ex is not None:
                X = np.hstack([X, ex.feats(sub, u, a, role)])
        elif ex is not None:
            raise AssertionError("scan2：需要額外特徵時不能略過特徵")
        s = score_fn(X, sub, u, a)
        truth = p1.truth_flag(sub, u, a)
        parts.append(fj.pair_stats(u, len(sub), truth, s, {}))
        if typed:
            tparts.append(typed_stats(u, len(sub), truth, s, pair_types(f["p_held"], f["p_lnbuy"]), tuple(fj.TEMPS)))
    st = fj.concat_stats(parts)
    if typed:
        st.update({k: np.concatenate([p[k] for p in tparts]) for k in tparts[0]})
    return st


def typed_asset_probs(scores: np.ndarray, ptype: np.ndarray, p_type: np.ndarray, temps_by_type: np.ndarray) -> np.ndarray:
    """N2 對一個單位（一列）在候選集內每一檔的機率 = P(類型) × 該類型內的 softmax（該類型自己的溫度）。沒有候選的類型機率 0（p_type 已重新正規化）。定義用，測試拿來對照封閉式。"""
    scores, ptype = np.asarray(scores, np.float64), np.asarray(ptype, np.int64)
    out = np.zeros(len(scores))
    for c in range(3):
        m = ptype == c
        if not m.any():
            continue
        z = scores[m] / temps_by_type[c]
        z = np.exp(z - z.max())
        out[m] = p_type[c] * z / z.sum()
    return out


def type_probs(Pg: np.ndarray, n_c: np.ndarray) -> np.ndarray:
    """閘的機率 → 只在有候選的類型上重新正規化（沒有候選的類型 = 0）。整列都沒有候選 = 均勻（那種列不在候選集內，不會用到）。"""
    P = np.asarray(Pg, np.float64) * (np.asarray(n_c) > 0)
    z = P.sum(1, keepdims=True)
    return np.where(z > 0, P / np.where(z > 0, z, 1.0), 1.0 / 3.0)


def pick_type_temps(st: dict[str, np.ndarray], cal_pos: np.ndarray, temps: np.ndarray) -> np.ndarray:
    """每個類型各自的溫度格點：在校準期、實際買進那一檔屬於該類型的單位上，類型內 softmax 負對數似然最小的那一格。該類型在校準期沒有單位 → 中間那格。"""
    j = np.full(3, len(temps) // 2, np.int64)
    for c in range(3):
        sel = cal_pos[st["in_set"][cal_pos] & (st["ttype"][cal_pos] == c)]
        if len(sel):
            nll = -(st["s_true"][sel, None] / temps[None, :] - st["tlogz"][sel, c, :]).mean(0)
            j[c] = int(np.argmin(nll))
    return j


def typed_within(st: dict[str, np.ndarray], ev_pos: np.ndarray, jT: np.ndarray, temps: np.ndarray, p_type: np.ndarray) -> np.ndarray:
    """ev_pos 的單位：log P(類型) + log P(資產 | 類型)（只對實際結果在候選集內的單位有意義；其餘填 0）。"""
    ins = st["in_set"][ev_pos]
    tt = np.clip(st["ttype"][ev_pos], 0, 2).astype(np.int64)
    j = jT[tt]
    within = st["s_true"][ev_pos] / temps[j] - st["tlogz"][ev_pos, tt, j]
    lp = np.log(np.maximum(p_type[np.arange(len(ev_pos)), tt], 1e-300)) + within
    return np.where(ins, lp, 0.0)


# ---- N3：協同過濾向量 ----

CF_NAMES = ["cf_score", "cf_sim_max", "cf_sim_mean"]


def buy_events(p1: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """全部（行為）買進事件（去重到 客戶 × 資產 × 週，不含期初載入）。N3 的「買進」= 這一週買的任何一檔，不是只有主要買進。"""
    ev = p1.ctx.ev
    b = ev[(~ev["is_open"].to_numpy()) & (ev["side"].to_numpy() == 1)].drop_duplicates(["cid", "isin", "week"])
    return b["cid"].to_numpy(np.int64), b["isin"].to_numpy(np.int64), b["week"].to_numpy(np.int64)


def row_grid(jd: Any, mask: np.ndarray) -> np.ndarray:
    """(客戶, 原點週) 的布林格：遮罩內的面板列。事件週 w 的買進屬於原點週 w − 1 的列。"""
    g = np.zeros((len(jd.ctx.customers), jd.W), bool)
    m = np.asarray(mask, bool)
    g[jd.cid[m], jd.week[m]] = True
    return g


def events_in_mask(ev: tuple[np.ndarray, np.ndarray, np.ndarray], grid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    c, a, w = ev
    ok = w >= 1
    ok[ok] = grid[c[ok], w[ok] - 1]
    return c[ok], a[ok], w[ok]


CF_NNZ_BUDGET = 20_000  # 一批單位的「買過的資產」總數上限（相似度最大值要取 nnz × 資產數 的稠密列，限制記憶體）


def expand_ranges(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[lo_i, hi_i) 區間展開：回傳（位置, 區間編號）。"""
    n = np.maximum(np.asarray(hi, np.int64) - np.asarray(lo, np.int64), 0)
    tot = int(n.sum())
    grp = np.repeat(np.arange(len(n)), n)
    pos = np.arange(tot) - np.repeat(np.cumsum(n) - n, n) + np.repeat(np.asarray(lo, np.int64), n)
    return pos, grp


class HistIndex:
    """客戶自己的買進歷史（任何客戶，含 DH；只當「他自己的」輸入特徵用，不進任何擬合）：bought(客戶, 週 t, 資產可用遮罩) → 0／1 稀疏矩陣（單位 × 資產），
    = 該客戶到第 t 週（含）為止買過的資產（事件週 ≤ t）。"""

    def __init__(self, ev: tuple[np.ndarray, np.ndarray, np.ndarray], n_weeks: int, n_assets: int):
        c, a, w = (np.asarray(x, np.int64) for x in ev)
        key = c * n_weeks + w
        o = np.argsort(key, kind="stable")
        self.key, self.asset, self.W, self.A = key[o], a[o], int(n_weeks), int(n_assets)

    def ranges(self, cid: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cid, t = np.asarray(cid, np.int64), np.asarray(t, np.int64)
        return np.searchsorted(self.key, cid * self.W, "left"), np.searchsorted(self.key, cid * self.W + t, "right")

    def bought(self, cid: np.ndarray, t: np.ndarray, usable: np.ndarray):
        from scipy import sparse

        lo, hi = self.ranges(cid, t)
        pos, grp = expand_ranges(lo, hi)
        a = self.asset[pos]
        ok = usable[a]
        M = sparse.coo_matrix((np.ones(int(ok.sum()), np.float32), (grp[ok], a[ok])), shape=(len(cid), self.A)).tocsr()
        M.data[:] = 1.0
        return M


class FoldInModel:
    """一個（客戶 × 資產）0／1 矩陣的截斷 SVD（k = 32，固定種子），只取資產因子 V（`components_.T`，資產 × k）與資產向量的餘弦表。
    客戶向量是「折入」的：u = x · V，x = 該客戶到第 t 週為止買過的（矩陣裡出現過的）資產的 0／1 向量；**不除以奇異值**，所以 u 等於 SVD 的 U·Σ（同一個客戶若在矩陣裡，折入的向量與分解的向量一致）。
    三個特徵：cf_score = u · v_a（v_a = V 的第 a 列，未正規化）；cf_sim_max／cf_sim_mean = 候選資產與該客戶「買過的集合去掉候選自己」的餘弦相似度的最大值與平均值
    （餘弦 = 資產向量正規化後的內積）。矩陣裡沒出現過的資產當候選 → 三個都是 NaN；客戶沒有任何（矩陣裡出現過的）買進歷史 → 三個都是 NaN；
    去掉候選自己之後買過的集合是空的 → 兩個相似度 NaN（cf_score 照算）。"""

    def __init__(self, cid: np.ndarray, asset: np.ndarray, n_cust: int, n_assets: int, k: int = CF_K, seed: int = CF_SEED):
        from scipy import sparse
        from sklearn.decomposition import TruncatedSVD

        M = sparse.coo_matrix((np.ones(len(cid), np.float32), (np.asarray(cid), np.asarray(asset))), shape=(n_cust, n_assets)).tocsr()
        M.data[:] = 1.0
        self.n_assets = n_assets
        self.seen = np.asarray(M.sum(axis=0)).ravel() > 0
        self.empty = M.nnz == 0 or int(self.seen.sum()) < 2
        if self.empty:
            return
        kk = int(max(1, min(k, n_assets - 1, n_cust - 1)))
        svd = TruncatedSVD(n_components=kk, algorithm="randomized", n_iter=5, random_state=int(seed)).fit(M)
        self.V = svd.components_.T.astype(np.float32)
        nrm = np.linalg.norm(self.V, axis=1, keepdims=True)
        Vn = self.V / np.maximum(nrm, 1e-12)
        self.cos = (Vn @ Vn.T).astype(np.float32)
        self.cosnd = self.cos.copy()
        np.fill_diagonal(self.cosnd, -np.inf)  # 取最大值時自己（b = a）不參與

    def pair_feats(self, Xb: Any, uu: np.ndarray, aa: np.ndarray) -> np.ndarray:
        """Xb：(單位 × 資產) 的買過 0／1 稀疏矩陣（只含 seen 的資產）；(uu, aa)：每一對的單位編號與候選資產。回傳 (n, 3)。"""
        out = np.full((len(uu), 3), np.nan, np.float32)
        if self.empty or len(uu) == 0:
            return out
        nb = np.diff(Xb.indptr).astype(np.int64)
        Xd = Xb.toarray()
        selfflag = Xd[uu, aa]
        ok = (nb[uu] > 0) & self.seen[aa]
        if not ok.any():
            return out
        U = np.asarray(Xb @ self.V, np.float32)
        S = np.asarray(Xb @ self.cos, np.float32)
        MX = np.full(Xd.shape, -np.inf, np.float32)
        ne = np.flatnonzero(nb > 0)
        if len(ne):
            rows = self.cosnd[Xb.indices]
            MX[ne] = np.maximum.reduceat(rows, Xb.indptr[:-1][ne], axis=0)
        u_, a_ = uu[ok], aa[ok]
        out[ok, 0] = np.einsum("ij,ij->i", U[u_], self.V[a_])
        cnt = nb[u_] - selfflag[ok]
        has = cnt > 0
        mean = (S[u_, a_] - selfflag[ok] * self.cos[a_, a_]) / np.where(has, cnt, 1)
        mx = MX[u_, a_]
        idx = np.flatnonzero(ok)[has]
        out[idx, 1], out[idx, 2] = mx[has], mean[has]
        return out


class CFExtra(Extras):
    """N3 的三個排名特徵（折入的客戶向量，R2-M1）。資產因子 V 由 SVD 得到，**只用非 DH、該時間塊以前的買進**：訓練列依原點週時間切成 4 塊，各塊的 V 用「該塊起點以前」的買進
    （最早一塊沒有 V → 三個特徵 NaN）；校準與評估列的 V 用整個訓練遮罩的買進；retrain 時評估列的 V 改用 訓練 ∪ 校準 重新分解（校準列仍用只含訓練的 V）。
    客戶向量與「買過的資產」一律是該列自己的客戶到第 t 週（含）為止的買進歷史（任何客戶，含 DH 與新客戶；DH 的買進不進 V 的擬合，只用來算他自己的向量）。"""

    names = CF_NAMES

    def __init__(self, jd: Any, p1: Any, train: np.ndarray, cal: np.ndarray, retrain: bool, events: tuple | None = None, k: int = CF_K, seed: int = CF_SEED, n_blocks: int = CF_BLOCKS):
        self.jd = jd
        assert_fit_mask(train, jd, "N3.train")
        assert_fit_mask(cal, jd, "N3.cal")
        ev = events if events is not None else buy_events(p1)
        n_cust, n_assets = len(jd.ctx.customers), jd.A
        self.hist = HistIndex(ev, jd.W, n_assets)
        e_tr = events_in_mask(ev, row_grid(jd, train))
        assert_event_clean(e_tr[0], e_tr[2], jd, "N3.train")
        self.events_train, self.events_union = e_tr, None
        t_lo, t_hi = int(jd.week[train].min()), int(jd.week[train].max())
        self.edges = np.floor(np.linspace(t_lo, t_hi + 1, n_blocks + 1)).astype(np.int64)
        self.blocks: list[FoldInModel | None] = [None]
        for b in range(1, n_blocks):
            m = e_tr[2] <= self.edges[b]  # 事件週 ≤ 該塊起點的原點週：該塊每一列在原點週都已經知道
            self.blocks.append(FoldInModel(e_tr[0][m], e_tr[1][m], n_cust, n_assets, k, seed))
        self.full = FoldInModel(e_tr[0], e_tr[1], n_cust, n_assets, k, seed)
        self.union = None
        if retrain:
            e_un = events_in_mask(ev, row_grid(jd, train | cal))
            assert_event_clean(e_un[0], e_un[2], jd, "N3.union")
            self.events_union = e_un
            self.union = FoldInModel(e_un[0], e_un[1], n_cust, n_assets, k, seed)
        self.cov: dict[str, list[int]] = {}

    def block_of(self, t: np.ndarray) -> np.ndarray:
        return np.clip(np.searchsorted(self.edges, np.asarray(t, np.int64), side="right") - 1, 0, len(self.blocks) - 1)

    def _model_feats(self, model: FoldInModel, units: np.ndarray, cidU: np.ndarray, tU: np.ndarray, u: np.ndarray, a: np.ndarray, out: np.ndarray) -> None:
        """units（sub 內的單位位置，遞增）在 model 下的特徵，寫進 out 的對應列；依買過的資產總數分批，限制記憶體。"""
        if model is None or model.empty or len(units) == 0:
            return
        elo, ehi = self.hist.ranges(cidU[units], tU[units])
        cum = np.cumsum(ehi - elo)
        start = 0
        while start < len(units):
            base = cum[start - 1] if start else 0
            end = max(int(np.searchsorted(cum, base + CF_NNZ_BUDGET, "right")), start + 1)
            ub = units[start:end]
            Xb = self.hist.bought(cidU[ub], tU[ub], model.seen)
            plo, phi = np.searchsorted(u, ub, "left"), np.searchsorted(u, ub, "right")
            pos, grp = expand_ranges(plo, phi)
            if len(pos):
                out[pos] = model.pair_feats(Xb, grp, a[pos])
            start = end

    def feats(self, sub, u, a, role):
        sub, u, a = np.asarray(sub), np.asarray(u), np.asarray(a)
        cidU, tU = self.jd.cid[sub], self.jd.week[sub]
        out = np.full((len(u), 3), np.nan, np.float32)
        if role == ROLE_TRAIN:
            bl = self.block_of(tU)
            for b in range(1, len(self.blocks)):
                self._model_feats(self.blocks[b], np.flatnonzero(bl == b), cidU, tU, u, a, out)
        elif role == ROLE_EV_UNION:
            if self.union is None:
                raise AssertionError("N3：沒有重訓卻要聯集的資產因子")
            self._model_feats(self.union, np.arange(len(sub)), cidU, tU, u, a, out)
        else:
            self._model_feats(self.full, np.arange(len(sub)), cidU, tU, u, a, out)
        c = self.cov.setdefault(role, [0, 0])
        c[0] += len(out)
        c[1] += int(np.isfinite(out[:, 0]).sum())
        return out

    def coverage(self):
        return {f"cf_coverage_{r}": (round(v[1] / v[0], 4) if v[0] else None) for r, v in self.cov.items()}


# ---- N4：序列推薦模型的分數 ----


def default_scorer_loader(fold: str, retrain: bool, quick: bool) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """另一支程式 far_s3seq.py 的 load_scorer；模組或存檔不存在 → FileNotFoundError。"""
    try:
        mod = importlib.import_module("far_s3seq")
    except ModuleNotFoundError as e:
        raise FileNotFoundError(f"找不到 far_s3seq 模組：{e}") from e
    return mod.load_scorer(fold, retrain, quick)


def default_fingerprint(fold: str, quick: bool) -> str:
    """分數檔的指紋（兩個版本的 scorer.npz 的大小與修改時間）。同事重訓之後指紋會變，N4 的快取（階段結果與 N4f 的成員）因此失效、重算；沒有檔案 = 'none'。"""
    import hashlib

    try:
        mod = importlib.import_module("far_s3seq")
    except ModuleNotFoundError:
        return "none"
    parts = []
    for rt in (False, True):
        try:
            st = (Path(mod.fold_dir(fold, rt, quick)) / "scorer.npz").stat()
            parts.append(f"{st.st_size}-{st.st_mtime_ns}")
        except Exception:
            parts.append("na")
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:10]


SCORER_LOADER: Callable[[str, bool, bool], Callable] = default_scorer_loader
SCORER_FINGERPRINT: Callable[[str, bool], str] = default_fingerprint


@contextlib.contextmanager
def injected_scorer(loader: Callable[[str, bool, bool], Callable], tag: str, fingerprint: str | None = None) -> Iterator[None]:
    """測試與冒煙注入假的 scorer；tag 非空，快取標籤因此與真的 scorer 永不相撞。離開一定還原。"""
    global SCORER_LOADER, SCORER_TAG, SCORER_FINGERPRINT
    old = (SCORER_LOADER, SCORER_TAG, SCORER_FINGERPRINT)
    SCORER_LOADER, SCORER_TAG = loader, tag
    SCORER_FINGERPRINT = lambda fold, quick: fingerprint or tag or "injected"  # noqa: E731
    try:
        yield
    finally:
        SCORER_LOADER, SCORER_TAG, SCORER_FINGERPRINT = old


def fake_scorer_loader(fold: str, retrain: bool, quick: bool) -> Callable:
    """冒煙用的假 scorer：與（列, 資產）有關的確定性偽隨機分數，沒有任何資訊量。"""
    salt = (sum(map(ord, fold)) % 97) * 0.01 + (0.5 if retrain else 0.0)

    def score(rows: np.ndarray, asset_idx: np.ndarray) -> np.ndarray:
        r, a = np.asarray(rows, np.float64), np.asarray(asset_idx, np.float64)
        return np.sin(r * 0.37 + a * 1.31 + salt).astype(np.float32) + 0.001 * a.astype(np.float32)

    return score


def fill_missing_scores(s: np.ndarray, u: np.ndarray) -> np.ndarray:
    """N4s：序列模型對沒訓練過的資產沒有分數（NaN）。softmax 不能有 NaN：每個單位內，缺分數的候選補成該單位有分數的候選裡的最低分（= 最不可能，但不是機率 0）；
    整個單位都沒有分數 = 全部補 0（均勻）。N4f 不用這個（NaN 當作 GBM 的缺值特徵）。"""
    s = np.asarray(s, np.float64).copy()
    bad = ~np.isfinite(s)
    if not bad.any():
        return s
    u = np.asarray(u, np.int64)
    mn = np.full(int(u.max()) + 1, np.inf)
    np.minimum.at(mn, u[~bad], s[~bad])
    s[bad] = np.where(np.isfinite(mn), mn, 0.0)[u[bad]]
    return s


def scorer_available(fold: str, quick: bool, retrain: bool = True) -> bool:
    try:
        SCORER_LOADER(fold, False, quick)
        if retrain:
            SCORER_LOADER(fold, True, quick)
        return True
    except FileNotFoundError:
        return False


class SeqExtra(Extras):
    """N4f：序列模型的分數當排名特徵。訓練、校準、未重訓的評估列用 retrain = False 的 scorer；重訓的評估列用 retrain = True 的 scorer。沒有分數 = NaN。"""

    names = ["seq_score"]

    def __init__(self, fold: str, retrain: bool, quick: bool):
        self.base = SCORER_LOADER(fold, False, quick)
        self.rt = SCORER_LOADER(fold, True, quick) if retrain else None
        self.cov: dict[str, list[int]] = {}

    def feats(self, sub, u, a, role):
        fn_ = self.rt if (role == ROLE_EV_UNION and self.rt is not None) else self.base
        s = np.asarray(fn_(sub[u], a), np.float32)[:, None]
        c = self.cov.setdefault(role, [0, 0])
        c[0] += len(s)
        c[1] += int(np.isfinite(s[:, 0]).sum())
        return s

    def coverage(self):
        return {f"seq_coverage_{r}": (round(v[1] / v[0], 4) if v[0] else None) for r, v in self.cov.items()}


# ---------------------------------------------------------------------------------------------
# S3 的臂：一份程式、旗標全關 = BASE2（與 tr.s3_arm 逐位相等，測試與冒煙核對）
# ---------------------------------------------------------------------------------------------


@dataclass
class Env2(tr.Env):
    cal: CalStore | None = None
    quick: bool = False
    _ts: TypeStore | None = None
    _cf: dict = field(default_factory=dict)

    def type_store(self) -> TypeStore:
        if self._ts is None:
            path = self.paths.root / "typestore.npz"
            if path.exists():
                ts = TypeStore.load(path)
                if len(ts.ttype) == self.jd.n:
                    self._ts = ts
            if self._ts is None:
                t0 = time.time()
                self._ts = TypeStore.build(self.jd, self.p1)
                self._ts.save(path)
                log(f"類型表建好（{time.time() - t0:.0f} 秒）")
        return self._ts

    def cf_extra(self, fc: tr.FoldCtx, retrain: bool) -> CFExtra:
        key = (fc.q, retrain, fc.per.train.sum(), fc.per.cal.sum())
        if key not in self._cf:
            self._cf = {key: CFExtra(self.jd, self.p1, fc.per.train, fc.per.cal, retrain)}  # 同時只留一個（記憶體）
        return self._cf[key]


def make_extras(env: Env2, fc: tr.FoldCtx, spec: Spec2) -> Extras | None:
    parts: list[Extras] = []
    if spec.n3:
        parts.append(env.cf_extra(fc, spec.retrain))
    if spec.n4f:
        parts.append(SeqExtra(fc.q, spec.retrain, env.quick))
    return ComboExtras(parts) if len(parts) > 1 else (parts[0] if parts else None)


def s3_arm2(env: Env2, fc: tr.FoldCtx, spec: Spec2, diag: bool = False) -> tr.StageRes:
    t0 = time.time()
    jd, p1, paths = env.jd, env.p1, env.paths
    per = fc.per_for(jd, spec)
    o = jd.out
    tr_rows = np.flatnonzero(o.has_buy & per.train)
    va_rows = np.flatnonzero(o.has_buy & fc.per.cal)
    sc_rows = fc.ev_rows[o.has_buy[fc.ev_rows]]
    n_cl = int(len(np.unique(jd.cluster[tr_rows]))) if len(tr_rows) else 0
    if len(tr_rows) < fj.DROP_MIN_EVENTS or n_cl < fj.DROP_MIN_CLUSTERS or len(va_rows) == 0:
        raise tr.StageDropped(f"{fc.q} S3：訓練列太少")
    if spec.n2 and per.crossfit:
        raise AssertionError("N2 不支援交叉擬合的期間")
    ex = make_extras(env, fc, spec)
    fp_ = SCORER_FINGERPRINT(fc.q, env.quick) if (spec.n4f or spec.n4s) else None
    names = list(fn.P1_FEATURES) + (list(ex.names) if ex is not None else [])
    mems: list[dict[str, Any]] = []
    if spec.n4s:
        loader_o, loader_n = SCORER_LOADER(fc.q, False, env.quick), SCORER_LOADER(fc.q, True, env.quick) if spec.retrain else None
        orig_fn = lambda X, sub, u, a: fill_missing_scores(loader_o(sub[u], a), u)  # noqa: E731
        new_fn = (lambda X, sub, u, a: fill_missing_scores(loader_n(sub[u], a), u)) if loader_n is not None else orig_fn
    else:
        neg = FULL_NEG if spec.n1 else fn.NEG_PER_UNIT
        for k in spec.seeds:
            spec1 = dataclasses.replace(spec, seeds=(k,))

            def build(k=k):
                Xtr, ytr, gtr, _u = train_set2(p1, tr_rows, fj.N_BACK, fj.SEED + k, neg, ex, ROLE_TRAIN)
                Xva, yva, gva, _ = train_set2(p1, va_rows, fj.N_BACK, fj.SEED + 1 + k, neg, ex, ROLE_CAL)
                d = tr.Data(Xtr, ytr, Xva, yva, names, None, gtr, gva)
                return train_rank_full(d, fn.SEED + k, spec.retrain) if spec.n1 else tr.train_one("lambdarank", d, fn.SEED + k, spec.retrain)
            mems.append(get_member2(paths, fc.q, "S3", spec1, build, fp_))
        sc_orig, sc_new = tr.Scorer([m["orig"] for m in mems]), tr.Scorer([m["new"] for m in mems])
        orig_fn = lambda X, sub, u, a: sc_orig.predict(X)  # noqa: E731
        new_fn = lambda X, sub, u, a: sc_new.predict(X)  # noqa: E731
    cat_prim = np.where(o.has_buy, jd.cat_of[np.maximum(o.buy_prim, 0)], -1).astype(np.int64)
    cm = env.fs.cm
    ev_role = ROLE_EV_UNION if spec.retrain else ROLE_EV
    need_feat = not spec.n4s
    st_cal = scan2(p1, va_rows, orig_fn, ex, ROLE_CAL, spec.n2, need_feat)
    st_ev = scan2(p1, sc_rows, new_fn, ex, ev_role, spec.n2, need_feat)
    inc_cal = cm[o.buy_prim[va_rows], jd.week[va_rows]]
    if not np.array_equal(st_cal["in_set"], inc_cal) or not np.array_equal(st_ev["n_cand"], cm.sum(0)[jd.week[sc_rows]]):
        raise AssertionError("S3：掃描得到的候選集與候選矩陣不一致")
    st = tr.concat_st([st_cal, st_ev])
    week_s = np.concatenate([jd.week[va_rows], jd.week[sc_rows]])
    cat_s = np.concatenate([cat_prim[va_rows], cat_prim[sc_rows]])
    cal_pos, ev_pos = np.arange(len(va_rows)), len(va_rows) + np.arange(len(sc_rows))
    res = fj.choice_calibrate(st, week_s, cat_s, None, 3, fj.RANK_K["S3"], 1, [], cal_pos, ev_pos, per.crossfit)
    lp_model = res["lp_model"]
    info: dict[str, Any] = {"rounds": [m["orig"][1] for m in mems], "rounds_new": [m["new"][1] for m in mems], "n_train_units": int(len(tr_rows)), "n_train_rows": [m["n_tr"] for m in mems],
                            "member_seconds": [m["seconds"] for m in mems], "members_cached": [bool(m.get("cached")) for m in mems], "temperature_idx": int(res["j"][0]) if len(res["j"]) else None}
    if fp_ is not None:
        info["scorer_fingerprint"] = fp_
    if ex is not None:
        info.update(ex.coverage())
    if spec.n2:
        lp_model, extra_info = n2_apply(env, fc, spec, st, st_cal, st_ev, va_rows, sc_rows, cal_pos, ev_pos, res)
        info.update(extra_info)
    check_lp_s3(lp_model)
    info["seconds"] = round(time.time() - t0, 1)
    return tr.StageRes(fc.align(sc_rows, lp_model), {"gate": fc.align(sc_rows, res["gate"]), "in_cand": fc.align(sc_rows, st_ev["in_set"].astype(float))}, info)


def check_lp_s3(lp: np.ndarray) -> None:
    tr.check_lp(lp)


def fit_gate(ts: TypeStore, jd: Any, fc: tr.FoldCtx, spec: Spec2) -> tuple[tr.Scorer, tr.Scorer, dict[str, Any]]:
    """N2 的類型閘：多類 GBM（fm.GBM_PARAMS、校準期早停；R 時用 訓練 ∪ 校準 重訓）。特徵 = fm.BEH + 到第 t 週三種類型的累計買進次數 + 候選集內各類型的檔數。
    訓練與早停只用實際結果在候選集內的列；遮罩一律過 assert_fit_mask（不含 DH、測試期、2021-12-31 之後）。回傳（校準期用的閘, 評估期用的閘, 診斷）。"""
    o = jd.out
    mtr = o.has_buy & fc.per.train & (ts.ttype >= 0)
    mva = o.has_buy & fc.per.cal & (ts.ttype >= 0)
    assert_fit_mask(mtr, jd, "N2.gate.train")
    assert_fit_mask(mva, jd, "N2.gate.cal")
    tr_r, va_r = np.flatnonzero(mtr), np.flatnonzero(mva)
    names = [*fm.BEH, *GATE_EXTRA]
    fj.feature_names_ok(names)
    Xtr, Xva = ts.gate_x(jd, tr_r), ts.gate_x(jd, va_r)
    ytr, yva = ts.ttype[tr_r].astype(np.int64), ts.ttype[va_r].astype(np.int64)
    origs, news, its = [], [], []
    for k in spec.seeds:
        r = tr.train_one("multi", tr.Data(Xtr, ytr, Xva, yva, names, None, None, None, 3), fm.SEED + k, spec.retrain)
        origs.append(r["orig"])
        news.append(r["new"])
        its.append(r["orig"][1])
    g_orig, g_new = tr.Scorer(origs), tr.Scorer(news)
    Pva = fj.floor_mix(g_orig.predict(Xva).reshape(len(Xva), 3))
    prior = (np.bincount(ytr, minlength=3) + 0.5) / (len(ytr) + 1.5)
    diag = {"gate_rounds": its, "gate_train_units": int(len(tr_r)), "gate_cal_nll": float(fj.nll_rows(Pva, yva).mean()) if len(yva) else None,
            "gate_cal_nll_prior": float(-np.log(prior[yva]).mean()) if len(yva) else None, "gate_train_type_share": [round(float(x), 4) for x in np.bincount(ytr, minlength=3) / max(len(ytr), 1)]}
    return g_orig, g_new, diag


def n2_apply(env: Env2, fc: tr.FoldCtx, spec: Spec2, st: dict, st_cal: dict, st_ev: dict, va_rows: np.ndarray, sc_rows: np.ndarray, cal_pos: np.ndarray, ev_pos: np.ndarray, res: dict) -> tuple[np.ndarray, dict[str, Any]]:
    """N2：候選集內的機率 = P(類型 | 特徵) × P(資產 | 類型)（每個類型各自的溫度，延伸格點）；OTHER 閘不動（常數閘照舊，q 來自 choice_calibrate）。回傳（評估單位的 lp, 診斷）。"""
    jd = env.jd
    ts = env.type_store()
    if not (np.array_equal(st_cal["n_c"], ts.n_c[va_rows]) and np.array_equal(st_ev["n_c"], ts.n_c[sc_rows]) and np.array_equal(st_ev["ttype"], ts.ttype[sc_rows])):
        raise AssertionError("N2：掃描的類型統計與類型表不一致")
    g_orig, g_new, diag = fit_gate(ts, jd, fc, spec)
    Pg = fj.floor_mix(g_new.predict(ts.gate_x(jd, sc_rows)).reshape(len(sc_rows), 3))
    p_type = type_probs(Pg, st_ev["n_c"])
    temps = np.asarray(fj.TEMPS)
    jT = pick_type_temps(st, cal_pos, temps)
    lp_in = typed_within(st, ev_pos, jT, temps, p_type)
    ins = st["in_set"][ev_pos]
    q = res["q"]
    kk = st["n_cand"][ev_pos] + 3
    lp = np.where(ins, fj.floor_lp(np.log1p(-q) + lp_in, kk), res["lp_model"])
    diag.update({"type_temperature_idx": [int(x) for x in jT], "type_temperature": [round(float(temps[j]), 4) for j in jT], "type_share_ev": [round(float(x), 4) for x in np.bincount(st_ev["ttype"][st_ev["ttype"] >= 0], minlength=3) / max(int((st_ev["ttype"] >= 0).sum()), 1)]})
    return lp, diag


# ---------------------------------------------------------------------------------------------
# 階段的取得（快取）、種子臂、多種子配對
# ---------------------------------------------------------------------------------------------


def censor_flags2(stage: str, info: dict[str, Any]) -> list[str]:
    """第一輪的 censor_flags（溫度貼邊、GBM 棵數撞上限）加上 MLP 撞到 epoch 上限（60）。只揭露、不修正。"""
    out = tr.censor_flags(stage, info)
    if any(e >= MLP_MAX_EPOCHS for e in (info.get("mlp_epochs") or [])):
        out.append("mlp_at_epoch_cap")
    return out


def stage_path2(paths: tr.Paths, q: str, stage: str, spec: Spec2) -> Path:
    return paths.cache / q / f"{stage}__{stage_tag2(stage, spec)}.npz"


def get_stage2(env: Env2, fc: tr.FoldCtx, stage: str, spec: Spec2, force: bool = False) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    path = stage_path2(env.paths, fc.q, stage, spec)
    if path.exists() and not force:
        cached = tr.load_npz(path)
        if stage == "S3" and (spec.n4f or spec.n4s) and cached[1].get("scorer_fingerprint") != SCORER_FINGERPRINT(fc.q, env.quick):
            log(f"{fc.q} S3 的 N4 快取與目前的分數檔指紋不符，重算")
        else:
            return cached
    if stage in ("S2", "S4", "S6"):
        res = tab_arm2(stage, env.jd, env.p1, fc, spec, env.fs, env.cal)
    elif stage == "S3":
        with tr.ext_grid():
            res = s3_arm2(env, fc, spec)
    elif stage == "S5":
        with first_round_reuse(), tr.ext_grid():
            res = tr.s5_arm(env.jd, env.p1, fc, as_spec(spec), env.fs, env.paths)
    else:
        raise KeyError(stage)
    arrays = {"lp": res.lp, **res.extra}
    tr.save_npz(path, arrays, res.info)
    return arrays, res.info


def get_fold2(env: Env2, q: str) -> tuple[tr.FoldCtx, dict[str, np.ndarray], dict[str, Any]]:
    import_base(env.paths, q)
    base, binfo = tr.run_base(env.jd, env.p1, q, env.paths)
    fc = make_fold2(env.jd, q, tr.selected_models(binfo["selected"]))
    if not np.array_equal(fc.rows, base["rows"]):
        raise AssertionError("BASE 快取的評估列與目前的折不一致")
    return fc, base, binfo


def seed_lps2(env: Env2, fc: tr.FoldCtx, rest: Spec2, k: int, ref: Spec2, tag: str = "") -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """種子 k 的臂：rest 相對 ref 有變的階段用「rest@種子 k」，其餘用「ref@種子 k」（同一份）。回傳（各階段逐列對數機率, S3 的快取陣列）。"""
    aff = affected2(rest, ref)
    sk, bk = dataclasses.replace(rest, seeds=(k,)), dataclasses.replace(ref, seeds=(k,))
    lps: dict[str, np.ndarray] = {}
    s3: dict[str, np.ndarray] = {}
    for st in STAGES:
        arr, _ = get_stage2(env, fc, st, sk if st in aff else bk)
        lps[st] = arr["lp"]
        if st == "S3":
            s3 = arr
    log(f"{tag}{fc.q} 種子 {k}（影響 {','.join(aff) or '無'}）")
    return lps, s3


def multi_arm2(env: Env2, fc: tr.FoldCtx, codes: list[str], ref: Spec2 | None = None, tag: str = "") -> dict[str, Any]:
    """一個臂（槓桿或配方）× 5 個種子，對 5 個「ref@種子 k」（預設 BASE2）。codes 裡有 E = 集成（種子 0 到 4 平均）：arm 只有一個。"""
    ref = ref or base2()
    ens = "E" in codes
    rest = spec2_of([c for c in codes if c != "E"])
    base = [seed_lps2(env, fc, ref, k, ref, tag + "基準 ") for k in SEED_OFFSETS]
    if ens:
        spec = dataclasses.replace(rest, seeds=SEED_OFFSETS)
        lps, s3 = {}, {}
        for st in STAGES:
            arr, _ = get_stage2(env, fc, st, spec)
            lps[st] = arr["lp"]
            if st == "S3":
                s3 = arr
        arm = [(lps, s3)]
    else:
        arm = [seed_lps2(env, fc, rest, k, ref, tag + "槓桿 ") for k in SEED_OFFSETS]
    return {"base": base, "arm": arm, "ens": ens, "rest": rest}


def run_pairs2(env: Env2, codes: list[str], folds: tuple[str, ...], ref: Spec2 | None = None, tag: str = "") -> list[dict[str, np.ndarray]]:
    pairs = []
    for q in folds:
        fc, stock, _ = get_fold2(env, q)
        m = multi_arm2(env, fc, codes, ref, tag)
        pairs.append(tr.make_pair(stock, [x[0] for x in m["base"]], [x[0] for x in m["arm"]]))
    return pairs


def lever_row2(rep: dict[str, Any], paths: tr.Paths, codes: list[str], folds: tuple[str, ...], ref: Spec2 | None = None) -> dict[str, Any]:
    """每個階段的秒數、L2／L3 選擇翻轉的折、被設定截斷的折與階段、涵蓋率。"""
    ref = ref or base2()
    ens = "E" in codes
    rest = spec2_of([c for c in codes if c != "E"])
    specs = [dataclasses.replace(rest, seeds=SEED_OFFSETS)] if ens else [dataclasses.replace(rest, seeds=(k,)) for k in SEED_OFFSETS]
    stages = STAGES if ens else affected2(rest, ref)
    sec: dict[str, float] = {}
    flips: list[str] = []
    censored: dict[str, list[str]] = {}
    cover: dict[str, Any] = {}
    for q in folds:
        for sp in specs:
            for s in stages:
                info = tr.load_npz(stage_path2(paths, q, s, sp))[1]
                sec[s] = round(sec.get(s, 0.0) + float(info.get("seconds") or 0.0), 1)
                if s in ("S2", "S4", "S6") and not sp.retrain and info.get("would_select") not in (None, info.get("locked_model")):
                    flips.append(f"{q}:{s}")
                for f in censor_flags2(s, info):
                    censored.setdefault(f, []).append(f"{q}:{s}:seed{sp.seeds[0] if len(sp.seeds) == 1 else 'ens'}")
                for kk, vv in info.items():
                    if kk.startswith(("cf_coverage", "seq_coverage")) and vv is not None:
                        cover.setdefault(kk, []).append(vv)
    return {**rep, "seconds_by_stage": sec, "l2_l3_would_flip": flips, "censored_by_fixed_settings": censored, "coverage": {k: round(float(np.mean(v)), 4) for k, v in cover.items()}}


# ---------------------------------------------------------------------------------------------
# 事先登錄的規則（篩選、確認沿用第一輪；同族、N4s 互斥、最後的驗收）
# ---------------------------------------------------------------------------------------------


def family_pick2(passed: dict[str, dict[str, Any]]) -> list[str]:
    """通過篩選的槓桿；M1／M2 同族只留合併點估計最好的一個。回傳進確認的代號（照 LEVER_ORDER2）。N4s 與 N1／N2／N3／N4f 的互斥留到配方階段（recipe_candidates）。"""
    keep = [c for c, d in passed.items() if d["pass"]]
    for fam in FAMILIES2.values():
        in_fam = [c for c in keep if c in fam]
        if len(in_fam) > 1:
            best = max(in_fam, key=lambda c: passed[c]["pooled_value"])
            keep = [c for c in keep if c not in fam or c == best]
    return [c for c in LEVER_ORDER2 if c in keep]


S3_COMPAT = ("N1", "N2", "N3", "N4f")


def recipe_candidates(adopted: list[str]) -> list[list[str]]:
    """配方 2 的候選（事先登錄）。N4s 與 N1／N2／N3／N4f 互斥，所以兩者都被採用時有兩個候選：
    (a) 採用的全部槓桿去掉 N4s；(b) 只留 N4s 與不在 S3 族的槓桿（M／K）。兩個候選都在確認折跑一次，點估計較大者為配方 2。只有一邊時，配方 = 採用的全部。每個候選都再加 E。"""
    ad = [c for c in LEVER_ORDER2 if c in adopted]
    if "N4s" in ad and any(c in ad for c in S3_COMPAT):
        a = [c for c in ad if c != "N4s"]
        b = [c for c in ad if c not in S3_COMPAT]
        return [[*a, "E"], [*b, "E"]]
    return [[*ad, "E"]]


def anchor_check(value: float, lo: float, hi: float, ref: dict[str, float], tol: float = ANCHOR_TOL) -> dict[str, Any]:
    """錨點：重算的相對改善（值、下界、上界）與第一輪登錄值的差都在容差內。"""
    diffs = {"value": value - ref["value"], "lo": lo - ref["lo"], "hi": hi - ref["hi"]}
    return {"diffs": {k: round(v, 6) for k, v in diffs.items()}, "tolerance": tol, "ok": bool(all(abs(v) <= tol for v in diffs.values()))}


def dh_verdict(rel: dict[str, Any]) -> str:
    """最後的驗收（DH 客戶、八折合併）：配方 2 vs 配方 1。下界 > 0 = 成功（可重現），上界 < 0 = 較差，其餘無法判定；門檻 0（只要求方向與區間）。"""
    return ft.verdict_word(rel, 0.0)


# ---------------------------------------------------------------------------------------------
# 結果檔（只寫 docs/experiments/far_train2_dev.json；先寫 outputs/far_train2/ 的暫存檔）
# ---------------------------------------------------------------------------------------------


def dev_path2(paths: tr.Paths) -> Path:
    return paths.root / "far_train2_dev.json" if paths.quick else OUT_DEV2


def write_key2(path: Path, key: str, value: Any) -> None:
    cur = tr.read_json(path)
    cur[key] = value
    tmp = OUT_DIR2 / (path.name + ".tmp")
    fj.write(tmp, cur)
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(tmp), str(path))


# ---------------------------------------------------------------------------------------------
# 階段 A：錨點與 BASE2 快取
# ---------------------------------------------------------------------------------------------


def max_abs_diff(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    same_nan = bool(np.array_equal(np.isnan(a), np.isnan(b)))
    d = np.abs(a - b)
    return {"nan_pattern_equal": same_nan, "max_abs_diff": float(np.nanmax(d)) if np.isfinite(d).any() else 0.0, "n_rows": int(len(a))}


def part_anchor(env: Env2, reps: int, folds: tuple[str, ...] = FOLDS, dev: Path | None = None) -> dict[str, Any]:
    """(1) 用本輪的管線重算第一輪的配方（E、R、O3、C1、F）對第一輪基準（五個單一種子）在確認四折的相對改善，必須重現第一輪登錄值（容差 0.02 個百分點）。
    (2) BASE2 的五個種子、各階段、八折的逐列對數機率存快取。(3) 與第一輪已存的陣列逐位核對。"""
    dev = dev or dev_path2(env.paths)
    t0 = time.time()
    ref_all = tr.read_json(FIRST_ROUND_DEV)["recipe"]["arm"]["pooled"]["joint"]["rel"]
    out: dict[str, Any] = {"definition": "錨點：本輪管線重算 R+O3+C1+F+E 對第一輪基準（五個單一種子平均）在 2021 四折的相對改善，須重現 far_train_dev.json 的 recipe（容差 0.02 個百分點）", "first_round_reference": ref_all, "folds": {}}
    # (1) 配方 1 vs 第一輪基準（Spec2() 全預設）
    cq = tuple(q for q in folds if q in CONFIRM_FOLDS)
    pairs = []
    for q in cq:
        fc, stock, _ = get_fold2(env, q)
        m = multi_arm2(env, fc, list(RECIPE1_CODES), ref=Spec2(), tag="配方1 ")
        pairs.append(tr.make_pair(stock, [x[0] for x in m["base"]], [x[0] for x in m["arm"]]))
    rep, cp = tr.arm_report(pairs, reps, cq)
    rel = rep["pooled"]["joint"]["rel"]
    out["recipe1_vs_first_round_baseline"] = {"pooled": rep["pooled"]["joint"], "per_seed": rep["pooled"]["per_seed"], "per_fold": rep["per_fold"]}
    out["reproduction"] = anchor_check(rel["value"], rel["lo"], rel["hi"], ref_all)
    log(f"錨點：{rel}（第一輪 {ref_all}）→ {out['reproduction']}")
    # (2) BASE2 五個種子 × 八折
    b2: dict[str, Any] = {}
    for q in folds:
        fc, stock, binfo = get_fold2(env, q)
        lps = [seed_lps2(env, fc, base2(), k, base2(), "BASE2 ")[0] for k in SEED_OFFSETS]
        secs = {}
        for st in STAGES:
            secs[st] = round(sum(float(tr.load_npz(stage_path2(env.paths, q, st, base2((k,))))[1].get("seconds") or 0.0) for k in SEED_OFFSETS) / len(SEED_OFFSETS), 1)
        b2[q] = {"mean_stage_seconds_per_seed": secs, "rows": int(len(fc.rows))}
    out["base2_cache"] = b2
    # (3) 與第一輪已存陣列逐位核對（第一輪的 stage 陣列只讀）
    old = old_paths(env.paths)
    bit: dict[str, Any] = {}
    for q in cq:
        fc, stock, _ = get_fold2(env, q)
        for stage in STAGES:
            for tag, sp in (("default@0", Spec2()), ("default@3", Spec2(seeds=(3,))), ("recipe1_ens", spec2_of(list(RECIPE1_CODES), on_base2=False)), ("base2@0", base2()), ("base2@2", base2((2,)))):
                po = tr.stage_path(old, q, stage, as_spec(sp))
                if po.exists() and stage_path2(env.paths, q, stage, sp).exists():
                    bit[f"{q}:{stage}:{tag}"] = max_abs_diff(tr.load_npz(stage_path2(env.paths, q, stage, sp))[0]["lp"], tr.load_npz(po)[0]["lp"])
    out["bitwise_vs_first_round_arrays"] = {"n_compared": len(bit), "n_not_equal": int(sum((not v["nan_pattern_equal"]) or v["max_abs_diff"] > 1e-9 for v in bit.values())),
                                            "max_abs_diff": max([v["max_abs_diff"] for v in bit.values()] or [0.0]), "detail": bit if len(bit) <= 60 else "（太多，略；n_not_equal 為 0 即全部相等）"}
    # 描述：BASE2 vs 第一輪基準（八折）
    pairs8 = []
    for q in folds:
        fc, stock, _ = get_fold2(env, q)
        base = [seed_lps2(env, fc, Spec2(), k, Spec2())[0] for k in SEED_OFFSETS]
        arm = [seed_lps2(env, fc, base2(), k, base2())[0] for k in SEED_OFFSETS]
        pairs8.append(tr.make_pair(stock, base, arm))
    rep8, _ = tr.arm_report(pairs8, reps, folds)
    out["base2_vs_first_round_baseline_descriptive"] = {"note": "描述：BASE2（R+O3+C1+F，單一種子）對第一輪基準（單一種子），八折；不是新槓桿的結果", "pooled": rep8["pooled"]["joint"], "per_fold": rep8["per_fold"]}
    out["s3_by_outcome_type"] = s3_type_table(env, folds, reps)
    out["seconds"] = round(time.time() - t0)
    write_key2(dev, "anchor", out)
    return out


def s3_type_table(env: Env2, folds: tuple[str, ...], reps: int) -> dict[str, Any]:
    """把 S3（買哪一檔）的 nats 依「實際買進那一檔的類型」拆開，和指揮者的探索表核對類型定義（OTHER／現在持有／以前買過／從沒買過）。
    兩個版本：`stage6_base`（階段 6 的基準 = BASE.npz 的模型層，指揮者的表用的）與 `base2_seed0`（BASE2@種子 0）。列占比與模型無關，是檢驗類型定義的；NLL 與 nats 占比兩個版本都報。描述，不是槓桿結果。"""
    ts = env.type_store()
    lps: dict[str, list[np.ndarray]] = {"stage6_base": [], "base2_seed0": []}
    tts: list[np.ndarray] = []
    for q in folds:
        fc, stock, _ = get_fold2(env, q)
        lp2 = get_stage2(env, fc, "S3", base2())[0]["lp"]
        lp0 = stock["lp_S3_model"]
        r = fc.rows
        m = env.jd.out.has_buy[r] & ~np.isnan(lp2) & ~np.isnan(lp0)
        lps["stage6_base"].append(lp0[m])
        lps["base2_seed0"].append(lp2[m])
        tts.append(np.where(ts.ttype[r[m]] >= 0, ts.ttype[r[m]], 3))
    tt = np.concatenate(tts)
    names = list(TYPE_NAMES) + ["OTHER"]
    out: dict[str, Any] = {"rows": int(len(tt)), "rows_share": {names[c]: round(float((tt == c).mean()), 4) for c in range(4)},
                           "reference_by_conductor": "OTHER 7.4%（NLL 3.56）、現在持有 53.3%（1.93）、以前買過現在沒持有 14.1%（2.44）、從沒買過 25.2%（4.89）；占 S3 nats 9.1%、36.0%、12.0%、42.9%（45,642 列，基準）"}
    for name, parts in lps.items():
        lp = np.concatenate(parts)
        tot = float(-lp.sum())
        out[name] = {names[c]: {"mean_nll": round(float(-lp[tt == c].mean()), 4) if (tt == c).any() else None, "share_of_S3_nats": round(float(-lp[tt == c].sum() / tot), 4)} for c in range(4)}
    return out


def part_typetable(env: Env2, folds: tuple[str, ...], reps: int, dev: Path) -> dict[str, Any]:
    """只重算 anchor 的 s3_by_outcome_type（兩個基準版本）。"""
    cur = tr.read_json(dev).get("anchor", {})
    cur["s3_by_outcome_type"] = s3_type_table(env, folds, reps)
    write_key2(dev, "anchor", cur)
    return cur["s3_by_outcome_type"]


# ---------------------------------------------------------------------------------------------
# 大小估計（不訓練）：N1 的列數與記憶體
# ---------------------------------------------------------------------------------------------


def part_sizes(env: Env2, folds: tuple[str, ...] = FOLDS) -> dict[str, Any]:
    jd, p1 = env.jd, env.p1
    cm = env.fs.cm
    cand = cm.sum(0).astype(np.int64)
    o = jd.out
    n_feat = len(fn.P1_FEATURES) + len(CF_NAMES) + 1
    out: dict[str, Any] = {"n_features_p1": len(fn.P1_FEATURES), "n_features_with_n3_n4f": n_feat, "folds": {}}
    for q in folds:
        per = ft.period_fold_tune(jd, q)
        tr_rows = np.flatnonzero(o.has_buy & per.train)
        va_rows = np.flatnonzero(o.has_buy & per.cal)
        in_tr = cm[o.buy_prim[tr_rows], jd.week[tr_rows]]
        in_va = cm[o.buy_prim[va_rows], jd.week[va_rows]]
        full_tr = int(cand[jd.week[tr_rows]][in_tr].sum())
        full_va = int(cand[jd.week[va_rows]][in_va].sum())
        samp_tr = int(np.minimum(cand[jd.week[tr_rows]][in_tr], fn.NEG_PER_UNIT + 1).sum())
        out["folds"][q] = {"train_units_in_set": int(in_tr.sum()), "cal_units_in_set": int(in_va.sum()), "mean_cand_per_train_unit": round(float(cand[jd.week[tr_rows]][in_tr].mean()), 1),
                           "rows_full": full_tr, "rows_sampled": samp_tr, "ratio": round(full_tr / max(samp_tr, 1), 3), "cal_rows_full": full_va,
                           "gb_full_float32": round(full_tr * n_feat * 4 / 1e9, 2), "gb_full_float32_retrain_concat": round((full_tr + full_va) * n_feat * 4 * 2 / 1e9, 2)}
    return out


# ---------------------------------------------------------------------------------------------
# 冒煙（--quick；不是證據）：每個臂 × 5 個種子走過；沒有空轉的槓桿、沒影響的階段逐位相同、機率合法、旗標全關 = 第一輪
# ---------------------------------------------------------------------------------------------


def part_smoke(env: Env2, folds: tuple[str, ...], reps: int) -> dict[str, Any]:
    out: dict[str, Any] = {"note": "10% 面板的冒煙，不是證據；沒有印出任何槓桿相對 BASE2 的改善數字", "folds": {}}
    sm_dir = env.paths.root
    shutil.rmtree(sm_dir.parent / "eqcheck", ignore_errors=True)  # 這個冒煙自己的暫存目錄（本輪與第一輪的管線各從頭算一遍）；每次重建
    for q in folds:
        t_fold = time.time()
        fc, stock, binfo = get_fold2(env, q)
        row: dict[str, Any] = {"selected": binfo["selected"]}
        # 旗標全關（BASE2@0）與第一輪的管線逐位相等：兩邊各自從頭訓練（不沿用任何快取與成員），並暫時把 LightGBM 設成確定性（見 deterministic_lgb）
        eq: dict[str, Any] = {}
        with no_reuse(), deterministic_lgb():
            env_m = dataclasses.replace(env, paths=tr.Paths(True, root=sm_dir.parent / "eqcheck" / "mine"))
            paths_t = tr.Paths(True, root=sm_dir.parent / "eqcheck" / "theirs")
            for stage in STAGES:
                mine = get_stage2(env_m, fc, stage, base2())[0]["lp"]
                theirs = tr.get_stage(env.jd, env.p1, fc, env.fs, paths_t, stage, as_spec(base2()))[0]["lp"]
                eq[stage] = max_abs_diff(mine, theirs)
                if not eq[stage]["nan_pattern_equal"] or eq[stage]["max_abs_diff"] != 0.0:
                    raise AssertionError(f"{q} {stage}：旗標全關的本輪管線和第一輪不逐位相等 {eq[stage]}")
        row["flags_off_equals_first_round"] = eq
        # 類型表與 N2 的一致性、類型定義
        ts = env.type_store()
        r = fc.rows[env.jd.out.has_buy[fc.rows]]
        row["type_share_ev_buy_rows"] = {"in_set_share": round(float((ts.ttype[r] >= 0).mean()), 4), "by_type": [round(float((ts.ttype[r] == c).mean()), 4) for c in range(3)]}
        arms: dict[str, Any] = {}
        specs_fake = ("N4f", "N4s")
        for code in LEVER_ORDER2:
            t0 = time.time()
            ctx = injected_scorer(fake_scorer_loader, "fakeseq") if code in specs_fake else contextlib.nullcontext()
            with ctx:
                m = multi_arm2(env, fc, [code])
                aff = lever_stage_set2(m["rest"])
                if set(aff) != set(LEVER_STAGES2[code]):
                    raise AssertionError(f"{code} 影響的階段與登錄不符：{aff}")
                for k, ((bl, _b3), (al, _a3)) in enumerate(zip(m["base"], m["arm"])):
                    for s in STAGES:
                        d = float(np.nanmax(np.abs(al[s] - bl[s])))
                        if s in aff and not d > 1e-9:
                            raise AssertionError(f"{code}@種子{k} 在 {s} 空轉（逐列對數機率與 BASE2 完全相同）")
                        if s not in aff and d != 0.0:
                            raise AssertionError(f"{code}@種子{k} 沒有影響 {s}，卻和 BASE2 不同")
                    for s in aff:
                        if not np.isfinite(al[s][~np.isnan(al[s])]).all():
                            raise AssertionError(f"{code}@種子{k} {s} 有非有限值")
                specs = [dataclasses.replace(m["rest"], seeds=(k,)) for k in SEED_OFFSETS]
                infos = {(s, i): tr.load_npz(stage_path2(env.paths, q, s, sp))[1] for i, sp in enumerate(specs) for s in aff}
            arms[code] = {"affected": list(aff), "n_arms": len(m["arm"]), "seconds": round(time.time() - t0, 1), "scorer": "fake" if code in specs_fake else None,
                          "stage_seconds": {s: round(sum((infos[(s, i)].get("seconds") or 0.0) for i in range(len(specs))), 1) for s in aff},
                          "stage_seconds_total": {s: round(sum(stage_total_seconds(infos[(s, i)]) for i in range(len(specs))), 1) for s in aff},
                          "censored": sorted({f for (s, i), inf in infos.items() for f in censor_flags2(s, inf)}),
                          "extra": {k_: v for (s, i), inf in infos.items() if i == 0 for k_, v in inf.items() if k_.startswith(("cf_cov", "seq_cov", "gate_", "type_"))}}
        row["arms"] = arms
        # 真的 scorer（far_s3seq 在 outputs/far_s3seq/quick/ 有這一折的分數檔時）：每個 N4 臂走一次，檢查沒有空轉、涵蓋率（列編號對不上時涵蓋率會是 0）；不印任何改善數字
        real: dict[str, Any] = {}
        for code in ("N4f", "N4s"):
            if not scorer_available(q, True):
                continue
            m = multi_arm2(env, fc, [code])
            for k, ((bl, _b3), (al, _a3)) in enumerate(zip(m["base"], m["arm"])):
                if not np.nanmax(np.abs(al["S3"] - bl["S3"])) > 1e-9:
                    raise AssertionError(f"{code}（真的 scorer）@種子{k} 在 S3 空轉")
            infos = [tr.load_npz(stage_path2(env.paths, q, "S3", dataclasses.replace(m["rest"], seeds=(k,))))[1] for k in SEED_OFFSETS]
            real[code] = {"seconds_per_seed": [i.get("seconds") for i in infos], "coverage": {k_: v for k_, v in infos[0].items() if k_.startswith("seq_coverage")}, "fingerprint": infos[0].get("scorer_fingerprint")}
        row["arms_real_scorer"] = real or "這一折沒有真的分數檔（quick），略過"
        # BASE2 的五個種子的階段秒數（基準，供估計耗時）
        row["base2_stage_seconds"] = {s: round(sum(float(tr.load_npz(stage_path2(env.paths, q, s, base2((k,))))[1].get("seconds") or 0.0) for k in SEED_OFFSETS) / 5, 1) for s in STAGES}
        row["base2_stage_seconds_total"] = {s: round(sum(stage_total_seconds(tr.load_npz(stage_path2(env.paths, q, s, base2((k,))))[1]) for k in SEED_OFFSETS) / 5, 1) for s in STAGES}
        # 疊在一起的配方（兩種互斥的走法 × 有 E）
        for name, codes, fake in (("stacked_with_E_s3hybrid", ["E", "N1", "N2", "N3", "N4f", "M1", "K"], True), ("stacked_with_E_n4s", ["E", "N4s", "M2", "K"], True)):
            t0 = time.time()
            with (injected_scorer(fake_scorer_loader, "fakeseq") if fake else contextlib.nullcontext()):
                m = multi_arm2(env, fc, codes, tag=f"{name} ")
                if not all(np.isfinite(x[0][s][~np.isnan(x[0][s])]).all() for x in m["arm"] for s in STAGES):
                    raise AssertionError(f"{name}：有非有限值")
            row[name] = {"levers": codes, "seconds": round(time.time() - t0, 1), "scorer": "fake" if fake else None}
        row["seconds"] = round(time.time() - t_fold, 1)
        out["folds"][q] = row
    # final-dh 的演練路徑：假的 DH 遮罩（從非 DH 客戶抽出來，不碰真的 DH 列），只走通程式，不是證據
    out["rehearse_dh"] = part_final_dh(env, ["E", "N2", "K"], folds, reps, fake=True, write=False, summary_only=True)
    write_key2(sm_dir / "smoke.json", "smoke", out)
    return out


def lever_stage_set2(rest: Spec2) -> tuple[str, ...]:
    return affected2(rest, base2())


# ---------------------------------------------------------------------------------------------
# 階段 B：篩選、確認、配方
# ---------------------------------------------------------------------------------------------


def arms_available(codes: list[str], folds: tuple[str, ...], quick: bool) -> tuple[list[str], dict[str, str]]:
    skipped: dict[str, str] = {}
    ok = []
    for c in codes:
        if c in ("N4f", "N4s") and not all(scorer_available(q, quick, True) for q in folds):
            skipped[c] = "序列模型的分數檔不存在（far_s3seq.load_scorer 丟 FileNotFoundError）"
        else:
            ok.append(c)
    return ok, skipped


def screen_decision2(code: str, pooled: dict[str, Any], fold_rels: list[dict[str, Any]], seed_rels: list[dict[str, Any]], band: float | None = None) -> dict[str, Any]:
    """篩選。N4s（R2-M2）沒有種子，「至少 4／5 個種子為正」不適用：只看合併下界 > 0 與較差的折 ≤ 1。其餘照第一輪。"""
    d = tr.screen_decision(pooled, fold_rels, seed_rels, band)
    if code == "N4s":
        d["seeds_ok"] = None
        d["seed_rule"] = "不適用（N4s 沒有種子）"
        d["pass"] = bool(d["lo_gt0"] and d["worse_folds_ok"])
    return d


def confirm_decision2(code: str, est: Any, fold_rels: list[dict[str, Any]], seed_rels: list[dict[str, Any]], m: int, band: float | None = None) -> dict[str, Any]:
    """確認。N4s：Bonferroni 校正後下界 > 0 且較差的折 ≤ 1（不看種子）。其餘照第一輪。"""
    d = tr.confirm_decision(est, fold_rels, seed_rels, m, band)
    if code == "N4s":
        d["seeds_ok"] = None
        d["seed_rule"] = "不適用（N4s 沒有種子）"
        d["adopt"] = bool(d["lo_gt0"] and d["worse_folds_ok"])
    return d


def part_screen(env: Env2, codes: list[str], folds: tuple[str, ...], dev: Path) -> dict[str, Any]:
    codes, skipped = arms_available(codes, folds, env.quick)
    res: dict[str, Any] = {"arms": {}, "skipped": skipped, "folds": list(folds), "comparison": "槓桿（5 種子平均 NLL）vs BASE2（5 種子平均 NLL）；逐種子 = 槓桿@k vs BASE2@k"}
    passed: dict[str, dict[str, Any]] = {}
    for c in codes:
        pairs = run_pairs2(env, [c], folds, tag=f"{c} ")
        rep, cp = tr.arm_report(pairs, env.reps, folds)
        rep = lever_row2(rep, env.paths, [c], folds)
        dec = screen_decision2(c, rep["pooled"]["joint"]["rel"], list(rep["per_fold"].values()), rep["pooled"]["per_seed"], None)
        dec["pooled_value"] = rep["pooled"]["joint"]["rel"]["value"]
        rep["decision"] = dec
        res["arms"][c] = rep
        passed[c] = dec
        log(f"[篩選] {c}：{rep['pooled']['joint']['rel']}；種子 {dec['seeds_positive']}/{dec['seeds_of']} 為正 → {dec['pass']}")
    res["carry_to_confirm"] = family_pick2(passed)
    # R2-M2：N4s 無論通不通過篩選都要在確認折報告（它回答「純換架構有沒有比較好」）；沒通過的只報告、不採用
    res["report_only_in_confirm"] = [c for c in ("N4s",) if c in res["arms"] and c not in res["carry_to_confirm"]]
    write_key2(dev, "screen", res)
    return res


def part_confirm(env: Env2, dev: Path, carry: list[str] | None, folds: tuple[str, ...]) -> dict[str, Any]:
    screen = tr.read_json(dev).get("screen", {})
    carry = carry if carry is not None else screen.get("carry_to_confirm", [])
    res: dict[str, Any] = {"m": len(carry), "arms": {}, "folds": list(folds)}
    for c in carry:
        pairs = run_pairs2(env, [c], folds, tag=f"{c} ")
        rep, cp = tr.arm_report(pairs, env.reps, folds)
        rep = lever_row2(rep, env.paths, [c], folds)
        rep["decision"] = confirm_decision2(c, cp["_est"].rel, list(rep["per_fold"].values()), rep["pooled"]["per_seed"], len(carry), None)
        res["arms"][c] = rep
        log(f"[確認] {c}：{rep['pooled']['joint']['rel']}；採用 {rep['decision']['adopt']}")
    res["report_only"] = []
    for c in screen.get("report_only_in_confirm", []):
        if c in carry:
            continue
        pairs = run_pairs2(env, [c], folds, tag=f"{c}（只報告） ")
        rep, cp = tr.arm_report(pairs, env.reps, folds)
        rep = lever_row2(rep, env.paths, [c], folds)
        rep["decision"] = {**confirm_decision2(c, cp["_est"].rel, list(rep["per_fold"].values()), rep["pooled"]["per_seed"], len(carry) + 1, None), "adopt": False, "report_only": True}
        res["arms"][c] = rep
        res["report_only"].append(c)
    res["adopted"] = [c for c in LEVER_ORDER2 if c in res["arms"] and res["arms"][c]["decision"]["adopt"]]
    write_key2(dev, "confirm", res)
    return res


def part_recipe(env: Env2, dev: Path, adopted: list[str] | None, folds: tuple[str, ...]) -> dict[str, Any]:
    """配方 2 = BASE2 + 採用的槓桿 + E（確認四折；有選擇後的樂觀）。N4s 與 S3 族都被採用時，兩個候選都跑，點估計較大者為配方 2。另列對配方 1 的比較。"""
    adopted = adopted if adopted is not None else tr.read_json(dev).get("confirm", {}).get("adopted", [])
    res: dict[str, Any] = {"adopted": adopted, "folds": list(folds), "note": "槓桿是在這些折上被採用的，所以配方的估計有選擇後的樂觀", "candidates": {}}
    if not adopted:
        res["result"] = "沒有槓桿通過，沒有配方 2（最後的驗收只比配方 1 與 LOCKED，或不執行）"
        write_key2(dev, "recipe", res)
        return res
    best, best_v = None, -math.inf
    for codes in recipe_candidates(adopted):
        pairs = run_pairs2(env, codes, folds, tag="配方2 ")
        rep, cp = tr.arm_report(pairs, env.reps, folds)
        rep = lever_row2(rep, env.paths, codes, folds)
        res["candidates"]["+".join(codes)] = rep
        if rep["pooled"]["joint"]["rel"]["value"] > best_v:
            best, best_v = codes, rep["pooled"]["joint"]["rel"]["value"]
    res["recipe2"] = best
    # 對配方 1（第一輪的配方）的比較：同樣的 5 個種子集成 vs 集成
    pairs = []
    for q in folds:
        fc, stock, _ = get_fold2(env, q)
        r1 = spec2_of(list(RECIPE1_CODES), on_base2=False)
        r2 = dataclasses.replace(spec2_of([c for c in best if c != "E"]), seeds=SEED_OFFSETS)
        a1 = {s: get_stage2(env, fc, s, r1)[0]["lp"] for s in STAGES}
        a2 = {s: get_stage2(env, fc, s, r2)[0]["lp"] for s in STAGES}
        pairs.append(tr.make_pair(stock, [a1], [a2]))
    rep, _ = tr.arm_report(pairs, env.reps, folds)
    res["vs_recipe1"] = {"pooled": rep["pooled"]["joint"], "per_fold": rep["per_fold"]}
    write_key2(dev, "recipe", res)
    return res


# ---------------------------------------------------------------------------------------------
# 最後的驗收（一次性）：DH 客戶在 2020Q1–2021Q4 八折的列；配方 2 vs 配方 1 vs LOCKED。客戶換了、時期沒換
# ---------------------------------------------------------------------------------------------


def dh_paths(paths: tr.Paths, name: str = "dh", share_models: bool = True) -> tr.Paths:
    """final-dh 的路徑。真的 DH：成員模型和主要折共用（訓練與校準遮罩和主要折完全相同，與評估列無關）。
    演練（假 DH）：**不共用**——假 DH 客戶被從訓練與校準拿掉，成員的訓練遮罩與主要折不同，共用會讓演練在樣本內評估、也會把縮小遮罩訓練的成員存到主要折的標籤底下。"""
    p = tr.Paths(paths.quick)
    p.root = paths.root / name
    p.cache, p.models = p.root / "cache", (paths.models if share_models else p.root / "models")
    return p


def fake_dh_mask(jd: Any, frac_mod: int = 5) -> np.ndarray:
    """演練用的假 DH：從非 DH 客戶抽出約 1/frac_mod 的群（依 cluster 編號）。"""
    return (~jd.is_dh) & (jd.cluster % frac_mod == 0)


def per_fold_rel(by_fold: dict[str, dict[str, np.ndarray]], reps: int) -> dict[str, Any]:
    """逐折：配方 2 vs 配方 1 的相對改善（配對群 bootstrap，以客戶群為單位）。"""
    out = {}
    for q, d in by_fold.items():
        b = fm.Boot(d["cluster"], reps)
        out[q] = fj.J(fl.rel_est(b.mean(d["r1"]), b.mean(d["r2"])))
    return out


def part_final_dh(env: Env2, recipe: list[str], folds: tuple[str, ...], reps: int, fake: bool = False, write: bool = True, summary_only: bool = False) -> dict[str, Any]:
    """配方 2（recipe，含 E）vs 配方 1（E、R、O3、C1、F）vs 階段 6 的 LOCKED，評估列 = DH 客戶（fake = 演練：假遮罩，不碰真的 DH 列）。
    模型全部由非 DH 的列訓練與校準；所有擬合遮罩過 assert_fit_mask。性質：客戶換了、時期沒換。"""
    jd, p1 = env.jd, env.p1
    dh_all = fake_dh_mask(jd) if fake else None
    if fake:  # 演練：清掉上一次的暫存，且不沿用第一輪的成員（它們是用含假 DH 客戶的訓練遮罩訓練的，沿用會變成樣本內評估）
        shutil.rmtree(env.paths.root / "dh_rehearse", ignore_errors=True)
    sel = {s: fj.LOCKED[s]["model"] for s in ("S2", "S4", "S6")}
    pools: dict[str, list[np.ndarray]] = {k: [] for k in ("locked", "r1", "r2", "rule", "cluster")}
    per_fold: dict[str, Any] = {}
    cover: dict[str, Any] = {}
    by_fold: dict[str, dict[str, np.ndarray]] = {}
    t0 = time.time()
    env_dh = dataclasses.replace(env, paths=dh_paths(env.paths, "dh_rehearse" if fake else "dh", share_models=not fake))
    r1 = spec2_of(list(RECIPE1_CODES), on_base2=False)
    r2 = dataclasses.replace(spec2_of([c for c in recipe if c != "E"]), seeds=SEED_OFFSETS if "E" in recipe else (0,))
    for q in folds:
        per, dh = period_final_dh(jd, q, dh_all)
        cond = fj.run_conditional(jd, p1, per, False, fj.LOCKED)
        rows = np.flatnonzero(per.ev & (jd.y_trade == 1))
        stock = tr.base_arrays_from_cond(jd, rows, cond)
        fc = tr.make_ctx(jd, per, q, sel, lambda p, dh=dh: guard2(p, jd, dh))
        ctx = injected_scorer(fake_scorer_loader, "fakeseq") if (fake and any(c in ("N4f", "N4s") for c in recipe)) else contextlib.nullcontext()
        with ctx, (no_reuse() if fake else contextlib.nullcontext()):
            a1 = {s: get_stage2(env_dh, fc, s, r1)[0]["lp"] for s in STAGES}
            g2 = {s: get_stage2(env_dh, fc, s, r2) for s in STAGES}
            a2 = {s: g2[s][0]["lp"] for s in STAGES}
        cover[q] = {k: v for k, v in g2["S3"][1].items() if k.startswith(("cf_coverage", "seq_coverage"))}
        locked, n1, n2 = tr.joint_nll({s: stock[f"lp_{s}_model"] for s in STAGES}), tr.joint_nll(a1), tr.joint_nll(a2)
        for k, v in (("locked", locked), ("r1", n1), ("r2", n2), ("rule", tr.joint_nll({s: stock[f"lp_{s}_L1"] for s in STAGES})), ("cluster", stock["cluster"])):
            pools[k].append(v)
        by_fold[q] = {"cluster": stock["cluster"], "r1": n1, "r2": n2}
        per_fold[q] = {"rows": int(len(rows)), "locked": round(float(locked.mean()), 5), "recipe1": round(float(n1.mean()), 5), "recipe2": round(float(n2.mean()), 5)}
        log(f"[final-dh{'（演練）' if fake else ''}] {q}：{per_fold[q] if not fake else {'rows': per_fold[q]['rows']}}")  # 演練不印任何 NLL（假遮罩的樣本內數字沒有意義，也不該被當成結果看）
    cat = {k: np.concatenate(v) for k, v in pools.items()}
    boot = fm.Boot(cat["cluster"], reps)
    est = {k: boot.mean(cat[k]) for k in ("locked", "r1", "r2", "rule")}
    rel = lambda b, a: fj.J(fl.rel_est(est[b], est[a]))  # noqa: E731
    res: dict[str, Any] = {"fake_dh_rehearsal": fake, "recipe2": recipe, "recipe1": list(RECIPE1_CODES), "folds": list(folds), "rows": int(len(cat["cluster"])), "per_fold_mean_nll": per_fold,
                           "s3_feature_coverage_by_fold": cover, "nature": "客戶換了、時期沒換：DH 客戶和 main 客戶在同一季遇到同樣的行情與商品，所以這是「換一批客戶能不能重現」，不是「往後的時期能不能重現」；時期相關的發現上限 [只看方向]",
                           "recipe2_vs_recipe1": rel("r1", "r2"), "recipe2_vs_locked": rel("locked", "r2"), "recipe1_vs_locked": rel("locked", "r1"), "locked_vs_rule": rel("rule", "locked"),
                           "seconds": round(time.time() - t0)}
    res["verdict_recipe2_vs_recipe1"] = dh_verdict(res["recipe2_vs_recipe1"])
    if not summary_only:
        res["per_fold_rel_recipe2_vs_recipe1"] = per_fold_rel(by_fold, reps)
    if fake:  # 演練的記錄不含任何 NLL、相對改善與判定（假遮罩的樣本內數字沒有意義，也不該被當成結果看）
        res = {k: res[k] for k in ("fake_dh_rehearsal", "recipe2", "folds", "rows", "seconds", "s3_feature_coverage_by_fold")}
    if write:
        write_key2(dev_path2(env.paths), "final_dh", res)
    return res


# ---------------------------------------------------------------------------------------------
# 耗時估計（只讀快取與冒煙記錄；不載入資料、不訓練）
# ---------------------------------------------------------------------------------------------


def stage_total_seconds(info: dict[str, Any]) -> float:
    """一個階段結果的總秒數：S3、S5 的成員若是從快取載入（沒在這次訓練），要把當初的訓練秒數加回來；成員是這次訓練的，info.seconds 已含訓練。
    第一輪匯入的成員與 BASE2 的 S5 都沒有 members_cached 欄位，一律視為已快取。"""
    sec = float(info.get("seconds") or 0.0)
    ms = info.get("member_seconds") or []
    cached = info.get("members_cached")
    if not ms:
        return sec
    if cached is None:
        cached = [True] * len(ms)
    return sec + float(sum((x or 0.0) for x, c in zip(ms, cached) if c))


def timing_estimates(paths_full: tr.Paths, smoke_path: Path, folds: tuple[str, ...] = FOLDS, sizes: dict[str, Any] | None = None) -> dict[str, Any]:
    """每個臂（× 5 個種子）的耗時估計：完整面板 BASE2 各階段的實測秒數 × 冒煙（10% 面板）裡「該臂的階段秒數 ÷ BASE2 的階段秒數」。粗估：10% 面板的比值偏向固定成本，
    隨列數放大的成分（MLP 的 epoch、N1 的列數與 feval、N3 的 SVD 與稠密矩陣）實際可能高到 2 倍以上。"""
    sm = tr.read_json(smoke_path).get("smoke", {}).get("folds", {})
    if not sm:
        return {"status": "沒有冒煙記錄，未估計"}
    q_last = max(sm)
    arms, base_q = sm[q_last]["arms"], sm[q_last]["base2_stage_seconds_total"]
    full: dict[str, dict[str, float]] = {}
    for q in folds:
        full[q] = {}
        for st in STAGES:
            tot = [stage_total_seconds(tr.load_npz(stage_path2(paths_full, q, st, base2((k,))))[1]) for k in SEED_OFFSETS if stage_path2(paths_full, q, st, base2((k,))).exists()]
            if tot:
                full[q][st] = float(np.mean(tot))
    out: dict[str, Any] = {"method": f"完整面板 BASE2 各階段每個種子的平均秒數（含成員訓練） × 冒煙（{q_last}，10% 面板）該臂與 BASE2 的階段秒數比 × 5 個種子", "base2_full_seconds_per_seed": full, "arms": {}}
    for code, a in arms.items():
        row: dict[str, Any] = {"affected": a["affected"]}
        for name, qs in (("screen", [q for q in folds if q in SCREEN_FOLDS]), ("confirm", [q for q in folds if q in CONFIRM_FOLDS])):
            sec = 0.0
            for q in qs:
                for st in a["affected"]:
                    if st in full.get(q, {}):
                        ratio = (a["stage_seconds_total"][st] / 5.0) / max(base_q[st], 1e-9)
                        sec += full[q][st] * ratio * 5.0
            row[f"{name}_seconds"] = round(sec)
        row["per_fold_seed_ratio_vs_base2"] = {st: round((a["stage_seconds_total"][st] / 5.0) / max(base_q[st], 1e-9), 2) for st in a["affected"]}
        if code == "N1":
            row["caveat"] = "10% 面板的候選數不到 100，抽樣與完整候選集幾乎沒有差別，所以上面的比值沒有包含完整資料上約 1.9 倍的列數；列數放大另列（需要 --part sizes 的結果）"
            if sizes and sizes.get("folds"):
                for name, qs in (("screen", [q for q in folds if q in SCREEN_FOLDS]), ("confirm", [q for q in folds if q in CONFIRM_FOLDS])):
                    sec = 0.0
                    for q in qs:
                        if q in full and "S3" in full[q] and q in sizes["folds"]:
                            ratio = (a["stage_seconds_total"]["S3"] / 5.0) / max(base_q["S3"], 1e-9)
                            sec += full[q]["S3"] * ratio * sizes["folds"][q]["ratio"] * 5.0
                    row[f"{name}_seconds_with_row_growth"] = round(sec)
        elif code == "N4s":
            row["caveat"] = "冒煙用假 scorer（沒有訓練），所以估計為 0 沒有意義。真的 scorer 沒有種子（五個種子與 E 共用同一份快取，每折只掃描一次）；成本 = 每折一次 S3 掃描（不算 GBM 特徵）與校準，約 BASE2 的 S3 掃描秒數"
        elif code in ("M1", "M2"):
            row["caveat"] = "MLP 的 epoch 時間隨列數線性放大，10% 面板的比值偏向固定成本；完整資料單次 epoch 約 0.8 秒（30 萬列 × 60 欄的合成基準，機器忙時偏慢）；表格階段的訓練列 1.5 萬到 7.6 萬（S2），依列數線性放大冒煙秒數的上限約為上表的 1.8 倍"
        elif code == "N3":
            row["caveat"] = "折入的 N3（R2-M1）：完整資料實測特徵計算每個 (折, 種子) 約 1 到 6 秒、每折 5 個 SVD 約 0.5–1.6 秒；成本 ≈ BASE2 的 S3 成員訓練多 4 欄，約 1.1 倍"
        out["arms"][code] = row
    out["total_screen_seconds_all_arms"] = int(sum(r["screen_seconds"] for r in out["arms"].values()))
    out["total_confirm_seconds_if_all_carry"] = int(sum(r["confirm_seconds"] for r in out["arms"].values()))
    return out


# ---------------------------------------------------------------------------------------------
# 主程式
# ---------------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="FAR-Trans 聯合模型：訓練做法研究第二輪（docs/far-train2.md）")
    ap.add_argument("--part", required=True, choices=("smoke", "anchor", "sizes", "typetable", "timing", "screen", "confirm", "recipe", "final-dh", "rehearse-dh"))
    ap.add_argument("--quick", action="store_true", help="10%% 面板、bootstrap 200 次；輸出在 outputs/far_train2/quick/，不是證據")
    ap.add_argument("--folds", default=None, help="逗號分隔的測試季（必須在 2020Q1–2021Q4）")
    ap.add_argument("--arms", default=None, help="逗號分隔的槓桿代號（screen／confirm 用；預設全部第二輪槓桿）")
    ap.add_argument("--recipe", default=None, help="逗號分隔的槓桿代號（recipe／final-dh 用，含 E）")
    ap.add_argument("--registered", action="store_true", help="階段 B：登錄文件已經 commit，才能在完整資料上跑槓桿")
    ap.add_argument("--confirm-final", action="store_true", help="最後的驗收（DH 客戶）：指揮者許可後才加")
    ap.add_argument("--reps", type=int, default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows 管線預設不是 UTF-8
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.part in ("screen", "confirm", "recipe") and not args.registered and not args.quick:
        ap.error(f"--part {args.part} 在完整資料上是階段 B：登錄文件 commit 之後加 --registered")
    if args.part == "final-dh":
        if not args.confirm_final or args.quick or not args.registered:
            ap.error("--part final-dh 需要 --confirm-final 與 --registered，且不能搭配 --quick（演練請用 --part rehearse-dh --quick）")
        if not args.recipe:
            ap.error("--part final-dh 需要 --recipe（配方 2，含 E）")
    if args.part == "rehearse-dh" and not args.quick:
        ap.error("--part rehearse-dh 只能搭配 --quick（假的 DH 遮罩）")
    folds = tuple(f for f in args.folds.split(",") if f) if args.folds else FOLDS
    for q in folds:
        if q not in FOLDS:
            raise AssertionError(f"{ft.STEP2_FORBIDDEN_MSG}：{q} 不在 {FOLDS[0]}–{FOLDS[-1]}（2022 年已用 11 次，本研究不再動用）")
    reps = args.reps or (QUICK_REPS if args.quick else REPS)
    paths = tr.Paths(args.quick, root=OUT_DIR2)
    t_start = time.time()
    if args.part == "timing":  # 只讀完整面板的 BASE2 快取與冒煙記錄，不載入資料
        write_key2(OUT_DEV2, "timing", timing_estimates(tr.Paths(False, root=OUT_DIR2), tr.Paths(True, root=OUT_DIR2).root / "smoke.json", sizes=tr.read_json(OUT_DEV2).get("sizes")))
        return 0
    jd, p1 = ft.load_data(args.quick)
    log(f"資料就緒（{time.time() - t_start:.0f} 秒）")
    env = Env2(jd, p1, tr.FeatureStore(jd, p1), paths, reps, cal=CalStore(jd.W, jd.cfg.start), quick=args.quick)
    codes = [c for c in args.arms.split(",") if c] if args.arms else list(LEVER_ORDER2)
    dev = dev_path2(paths)
    sf = tuple(q for q in folds if q in SCREEN_FOLDS)
    cf = tuple(q for q in folds if q in CONFIRM_FOLDS)
    if args.part == "smoke":
        part_smoke(env, folds if args.folds else (("2020Q4", "2021Q4") if args.quick else folds), reps)
    elif args.part == "anchor":
        part_anchor(env, reps, folds, dev)
    elif args.part == "typetable":
        part_typetable(env, folds, reps, dev)
    elif args.part == "sizes":
        write_key2(dev, "sizes", part_sizes(env, folds))
    elif args.part == "screen":
        part_screen(env, codes, sf, dev)
    elif args.part == "confirm":
        part_confirm(env, dev, [c for c in args.arms.split(",") if c] if args.arms else None, cf)
    elif args.part == "recipe":
        part_recipe(env, dev, [c for c in args.recipe.split(",") if c] if args.recipe else None, cf)
    elif args.part == "final-dh":
        part_final_dh(env, [c for c in args.recipe.split(",") if c], FOLDS, reps)
    elif args.part == "rehearse-dh":
        rs = part_final_dh(env, [c for c in args.recipe.split(",") if c] if args.recipe else ["E", "N2", "K"], folds, reps, fake=True, write=False)
        log(f"演練摘要：{json.dumps(fj.J(rs), ensure_ascii=False)}")
    log(f"全部完成（{time.time() - t_start:.0f} 秒）")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""系統準確度的「承諾」（docs/accuracy-promise.md）：用已驗證題目的實際誤差，給新題目一個有覆蓋率保證的誤差區間。

做法（split conformal，以題組為單位留一）：
- 每個題組（依路由施測、前 300 人、主要題目、全體）每個選項的誤差 = |模擬 − 真實|，單位百分點。
- 留下一個題組家族（CCI 三個月算同一家族）當「新題目」，用同一大類其他家族的選項誤差算 90% 分位數 q；
  檢查新題目的選項誤差落在 ±q 之內的比例（實際覆蓋率）。
- 也檢查「相關指標的偏差」有沒有資訊量：新題目的平均誤差，和同一大類其他題組平均誤差的關係。
只讀已完成的 run，不呼叫 API。

uv run python scripts/experiments/accuracy_promise.py
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_real_sim import library_indicators  # noqa: E402
from personas.store import active_set_id, load_persona_set  # noqa: E402
from survey.evaluate import evaluate  # noqa: E402
from survey.indicators import TOTAL, load_indicator  # noqa: E402
from survey.routing import config_for  # noqa: E402
from survey.runner import OUTPUTS  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
GROUPS = {  # 領域 → 大類
    "economy": "金融", "savings": "金融", "insurance": "金融", "investing": "金融", "other": "金融",
    "life": "生活與社會", "work": "生活與社會", "health": "生活與社會", "transport": "生活與社會", "digital": "生活與社會",
    "politics": "政治",
}
LEVELS = (0.5, 0.8, 0.9)


def family(ind_id: str) -> str:
    return "cci" if ind_id.startswith("cci_") else ind_id


def option_errors(set_id: str, people, n: int) -> list[dict]:
    rows = []
    for i in library_indicators():
        ind = load_indicator(i)
        cfg = config_for(ind, set_id, n)
        if not (OUTPUTS / cfg.run_id / "responses.jsonl").exists():
            continue
        table, _ = evaluate(OUTPUTS / cfg.run_id, people, ind)
        for q in ind.questions:
            if not q.primary:
                continue
            t = table[(table["question"] == q.key) & (table["group_type"] == TOTAL[0])]
            if t.empty:
                continue
            opts = list(q.ask_options)
            if len(opts) == 2:  # 二選一的兩個選項誤差相同，只算一次
                opts = opts[:1]
            for o in opts:
                real, sim = float(t[f"real:{o}"].iloc[0]), float(t[f"sim:{o}"].iloc[0])
                rows.append({"indicator": i, "family": family(i), "group": GROUPS.get(ind.domain, "其他"), "domain": ind.domain,
                             "question": q.key, "option": o, "real": real, "sim": sim, "err": abs(sim - real), "signed": sim - real})
    return rows


def conformal(rows: list[dict], by_group: bool, level: float) -> dict:
    """以家族留一：用其他家族（同大類或全部）的選項誤差算 level 分位數，看留下的家族的覆蓋率與區間寬度。"""
    fams = sorted({r["family"] for r in rows})
    covered, total, widths, per = 0, 0, [], {}
    for f in fams:
        held = [r for r in rows if r["family"] == f]
        g = held[0]["group"]
        cal = [r["err"] for r in rows if r["family"] != f and (not by_group or r["group"] == g)]
        if len(cal) < 10:
            continue
        k = int(np.ceil((len(cal) + 1) * level)) - 1  # split conformal 的有限樣本分位數
        q = float(np.sort(cal)[min(k, len(cal) - 1)])
        c = sum(r["err"] <= q for r in held)
        covered, total = covered + c, total + len(held)
        widths.append(q)
        per[f] = {"group": g, "q": q, "coverage": c / len(held), "options": len(held)}
    return {"level": level, "coverage": covered / total if total else None, "options": total,
            "median_width": float(np.median(widths)) if widths else None, "per_family": per}


def related_bias(rows: list[dict]) -> dict:
    """新題目的平均誤差 vs 同大類其他家族的平均誤差（看「相關指標的偏差」能不能預告新題目的誤差）。"""
    fams = sorted({r["family"] for r in rows})
    mae = {f: float(np.mean([r["err"] for r in rows if r["family"] == f])) for f in fams}
    grp = {f: next(r["group"] for r in rows if r["family"] == f) for f in fams}
    pairs = []
    for f in fams:
        others = [mae[o] for o in fams if o != f and grp[o] == grp[f]]
        if others:
            pairs.append((float(np.mean(others)), mae[f], f))
    x, y = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    return {"pairs": [{"family": f, "related_mae": a, "own_mae": b} for a, b, f in pairs],
            "corr": float(np.corrcoef(x, y)[0, 1]) if len(pairs) > 2 else None,
            "mean_abs_gap": float(np.mean(np.abs(y - x))) if pairs else None}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    set_id = active_set_id()
    people = {p["persona_id"]: p for p in load_persona_set(set_id)}
    rows = option_errors(set_id, people, 300)
    out = {"options": len(rows), "families": len({r["family"] for r in rows}), "quantiles": {}, "conformal": {}, "related": related_bias(rows)}
    for g in sorted({r["group"] for r in rows}) + ["全部"]:
        errs = np.array([r["err"] for r in rows if g == "全部" or r["group"] == g])
        out["quantiles"][g] = {"options": int(len(errs)), **{f"q{int(100 * lv)}": float(np.quantile(errs, lv)) for lv in LEVELS},
                               "mean": float(errs.mean())}
        print(f"{g:<6} 選項 {len(errs):>3}  誤差中位數 {np.quantile(errs, .5):4.1f}  80% {np.quantile(errs, .8):4.1f}  90% {np.quantile(errs, .9):4.1f} 個百分點")
    for by_group in (True, False):
        for lv in LEVELS:
            c = conformal(rows, by_group, lv)
            out["conformal"][f"{'by_group' if by_group else 'pooled'}_{int(100 * lv)}"] = c
            print(f"{'分大類' if by_group else '不分類'} 目標 {int(100 * lv)}%：實際覆蓋 {100 * c['coverage']:.0f}%（{c['options']} 個選項），區間寬度中位數 ±{c['median_width']:.1f}")
    rb = out["related"]
    print(f"相關指標的平均誤差 vs 新題目的平均誤差：相關 {rb['corr']:+.2f}，平均相差 {rb['mean_abs_gap']:.1f} 個百分點")
    (ROOT / "docs" / "experiments" / "accuracy_promise.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n",
                                                                         encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

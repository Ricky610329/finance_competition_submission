"""錨定式分析的檢驗：模擬的「月變化」有沒有資訊量（事件反應的預檢）。

做法：CCI 各分項指數，用上個月的真實值當錨，加上模擬的月變化，預測下個月：
    錨定預測 = 真實(t) + [模擬(t+1) − 模擬(t)]
和「維持上個月不變」（真實(t)）比較誤差，並看模擬與真實的變化方向是否一致。
只讀已完成的 run（依 configs/routing.yaml），不呼叫 API。

uv run python scripts/experiments/anchored_cci.py [--n 300]
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from dataclasses import fields, replace
from pathlib import Path

import numpy as np

from ablate import _overrides
from personas.store import active_set_id, load_persona_set
from survey.evaluate import evaluate
from survey.indicators import TOTAL, load_indicator
from survey.routing import config_for
from survey.runner import OUTPUTS, build_items

ROOT = Path(__file__).resolve().parents[2]
MONTHS = ["cci_2026_08", "cci_2026_09", "cci_2026_10"]


def _run_dir(cfg, routed, people) -> Path:
    """變體的 run 不存在時（ablate 判定提示和對照組相同而沒跑），改用少改一個欄位、提示完全相同的 run。"""
    if (OUTPUTS / cfg.run_id / "responses.jsonl").exists():
        return OUTPUTS / cfg.run_id
    personas = list(people.values())
    digest = build_items(personas, cfg)[1]["prompt_digest"]
    for key in (f.name for f in fields(cfg)):
        alt = replace(cfg, **{key: getattr(routed, key)})
        if alt != cfg and (OUTPUTS / alt.run_id / "responses.jsonl").exists() and build_items(personas, alt)[1]["prompt_digest"] == digest:
            return OUTPUTS / alt.run_id
    raise SystemExit(f"找不到 run：{cfg.run_id}")


def indices(ind_id: str, set_id: str, n: int, people, variant: dict | None = None) -> dict[str, tuple[float, float]]:
    ind = load_indicator(ind_id)
    routed = config_for(ind, set_id, n)
    table, _ = evaluate(_run_dir(replace(routed, **(variant or {})), routed, people), people, ind)
    total = table[table["group_type"] == TOTAL[0]]
    return {r["question"]: (float(r["index_real"]), float(r["index_sim"])) for _, r in total.iterrows()
            if not np.isnan(r["index_real"])}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--out", default="docs/experiments/anchored_cci.json")
    parser.add_argument("--variant", nargs="*", default=[], help="在現行路由上改的設定，例如 events=recent_events_2026")
    parser.add_argument("--months", nargs="+", default=MONTHS, help="依時間排序的 CCI 指標 id")
    args = parser.parse_args()
    set_id = active_set_id()
    people = {p["persona_id"]: p for p in load_persona_set(set_id)}
    variant = _overrides(args.variant)
    by_month = {m: indices(m, set_id, args.n, people, variant) for m in args.months}
    rows = []
    for a, b in zip(args.months, args.months[1:]):
        for q in by_month[a]:
            if q not in by_month[b]:
                continue
            (ra, sa), (rb, sb) = by_month[a][q], by_month[b][q]
            rows.append({"from": a[-7:].replace("_", "-"), "to": b[-7:].replace("_", "-"), "question": q,
                         "real_from": ra, "real_to": rb, "sim_from": sa, "sim_to": sb,
                         "real_change": rb - ra, "sim_change": sb - sa, "anchored": ra + (sb - sa)})
    err_anchor = [abs(r["anchored"] - r["real_to"]) for r in rows]
    err_persist = [abs(r["real_from"] - r["real_to"]) for r in rows]
    moved = [r for r in rows if abs(r["real_change"]) >= 1.0]
    same_sign = [np.sign(r["real_change"]) == np.sign(r["sim_change"]) for r in moved]
    corr = float(np.corrcoef([r["real_change"] for r in rows], [r["sim_change"] for r in rows])[0, 1])
    summary = {"pairs": len(rows), "mae_anchored": float(np.mean(err_anchor)), "mae_persistence": float(np.mean(err_persist)),
               "moved": len(moved), "same_direction": int(sum(same_sign)), "change_corr": corr,
               "real_change_sd": float(np.std([r["real_change"] for r in rows])), "sim_change_sd": float(np.std([r["sim_change"] for r in rows]))}
    for r in rows:
        print(f"{r['from']}→{r['to']} {r['question']:<13} 真實 {r['real_from']:6.1f}→{r['real_to']:6.1f}（{r['real_change']:+5.1f}）"
              f"  模擬變化 {r['sim_change']:+5.1f}  錨定預測 {r['anchored']:6.1f}")
    print(summary)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"variant": variant, "months": args.months, "summary": summary, "rows": rows}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"寫入 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

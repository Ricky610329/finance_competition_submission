"""驗證 data/indicators/phenomena.yaml：條件指標存在且通過 validate_indicator、效果題／選項存在，
並由條件指標的 targets.csv 重算 Twin-2K-500 效果值，與 human.twin2k500.value 比對（±0.01）。

uv run python scripts/validate_phenomena.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

from survey.indicators import INDICATORS_DIR, load_indicator, validate_indicator

TOL = 0.01
TYPES = ("share_diff", "mean_diff", "share")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    entries = yaml.safe_load((INDICATORS_DIR / "phenomena.yaml").read_text(encoding="utf-8"))
    problems: list[str] = []
    cache: dict[str, object] = {}

    def get(iid: str):
        if iid not in cache:
            if not (INDICATORS_DIR / iid / "spec.yaml").exists():
                problems.append(f"指標不存在：{iid}")
                cache[iid] = None
            else:
                ind = load_indicator(iid)
                for p in validate_indicator(ind):
                    problems.append(f"{iid}: {p}")
                cache[iid] = ind
        return cache[iid]

    def dist(ind, q: str) -> dict[str, float] | None:
        if all(x.key != q for x in ind.questions):
            problems.append(f"{ind.id}: 沒有題目 {q}")
            return None
        return ind.targets.get((q, "total", "總計"))

    def share(ind, q: str, option) -> float | None:
        d = dist(ind, q)
        if d is None:
            return None
        if option not in d:
            problems.append(f"{ind.id}/{q}: 選項不存在 {option!r}")
            return None
        question = next(x for x in ind.questions if x.key == q)
        if option not in question.ask_options:
            problems.append(f"{ind.id}/{q}: 選項 {option!r} 不在 ask_options")
        return d[option] / 100.0

    def mean_idx(ind, q: str) -> float | None:
        d = dist(ind, q)
        if d is None:
            return None
        question = next(x for x in ind.questions if x.key == q)
        if not question.ordinal:
            problems.append(f"{ind.id}/{q}: mean_diff 需 ordinal: true")
        return sum((i + 1) * d[o] for i, o in enumerate(question.options)) / 100.0

    seen_ids: set[str] = set()
    for p in entries:
        pid = p["id"]
        if pid in seen_ids:
            problems.append(f"{pid}: id 重複")
        seen_ids.add(pid)
        inds = {c: get(c) for c in p["conditions"]}
        eff = p["effect"]
        if eff["type"] not in TYPES:
            problems.append(f"{pid}: 未知效果類型 {eff['type']}")
            continue
        refs = [eff["a"]] + ([eff["b"]] if eff["type"] != "share" else [])
        for r in refs:
            if r not in inds:
                problems.append(f"{pid}: 效果引用的 {r} 不在 conditions 內")
        if any(inds.get(r) is None for r in refs):
            continue
        q = eff["question"]
        if eff["type"] != "mean_diff" and not isinstance(eff.get("option"), str):
            problems.append(f"{pid}: {eff['type']} 的 option 必須是單一字串（src/survey/phenomena.py 只支援單一選項）")
            continue
        if eff["type"] == "share_diff":
            sa, sb = share(inds[eff["a"]], q, eff["option"]), share(inds[eff["b"]], q, eff["option"])
            val = None if sa is None or sb is None else sb - sa
        elif eff["type"] == "mean_diff":
            ma, mb = mean_idx(inds[eff["a"]], q), mean_idx(inds[eff["b"]], q)
            val = None if ma is None or mb is None else mb - ma
        else:
            val = share(inds[eff["a"]], q, eff["option"])
        tw = p["human"]["twin2k500"]
        # n 必須與各條件 spec.survey.n 一致
        ns = [inds[c].survey.get("n") for c in p["conditions"]]
        if tw.get("n") != ns:
            problems.append(f"{pid}: human.twin2k500.n {tw.get('n')} 與 spec.survey.n {ns} 不符")
        if val is None:
            continue
        ok = abs(val - tw["value"]) <= TOL
        sign = p.get("expected_sign")
        ref = eff.get("reference", 0.0)
        dir_ok = sign is None or (val - ref) * sign > 0
        print(
            f"{'OK ' if ok else 'BAD'} {pid:38s} 重算 {val:+.4f}  登錄 {tw['value']:+.4f}  "
            f"{'方向符合預期' if dir_ok else '方向與預期相反'}  n={ns}"
        )
        if not ok:
            problems.append(f"{pid}: 重算 {val:.4f} 與登錄值 {tw['value']:.4f} 差距超過 {TOL}")
        for lit in p["human"].get("literature") or []:
            if not lit.get("source") or lit.get("value") is None:
                problems.append(f"{pid}: 文獻項缺 source/value")

    print(f"\n{len(entries)} 個現象、{len([c for c in cache.values() if c])} 個條件指標已檢查")
    if problems:
        print("\n未通過：")
        for x in problems:
            print(" -", x)
        return 1
    print("全部通過")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

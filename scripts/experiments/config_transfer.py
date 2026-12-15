"""設定的遷移實驗（docs/config-transfer.md）：預測某個目標題目時，該拿哪些指標來挑設定？

做法：
- 設定網格：7 個設定（相對「無資料層、roleplay、effort high」的乾淨基底），26 個題組 × 7 個設定。
- 以題組家族留一（CCI 三個月算同一家族）：對每個目標，用規則 R 選出的其他題組（同領域、同一份調查、同母體……）
  上平均 TVD 最低的設定，套到目標上，和現行路由、事後最佳（oracle）比。
- 配對 bootstrap 以家族重抽。
- 採用標準在 docs/config-transfer.md，補跑之前就寫好。

uv run python scripts/experiments/config_transfer.py --dry-run     # 列出缺的 run 與估計花費（不呼叫 API）
uv run python scripts/experiments/config_transfer.py --run         # 補跑缺的，再分析（會呼叫 API）
uv run python scripts/experiments/config_transfer.py               # 只分析已存在的 run（不呼叫 API）
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from accuracy_promise import GROUPS, family  # noqa: E402
from compare_real_sim import library_indicators  # noqa: E402
from memory.bank import load_bank  # noqa: E402
from personas.store import active_set_id, load_persona_set  # noqa: E402
from survey.evaluate import evaluate  # noqa: E402
from survey.indicators import load_indicator  # noqa: E402
from survey.routing import ROUTING, config_for  # noqa: E402
from survey.runner import BANK_MONTHS, OUTPUTS, RunConfig, _months_before, build_items, run  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = ROOT / "docs" / "experiments" / "config_transfer.json"

# 乾淨基底：roleplay、effort high、沒有任何資料層、沒有示範蒸餾。指標自己的 tag（routing.yaml 的 indicators 區）另外套用。
BASE = {"frame": "roleplay", "effort": "high"}
# 設定網格（名稱 → 在基底上改的欄位）。順序就是平手時的優先順序（簡單的在前）。
# 記憶池 bank-v2 只涵蓋 2026-02 到 2026-10，所以只有 CCI 三個月適用；其他指標的記憶池設定會拿掉記憶池，等同對應的無記憶池設定。
SETTINGS: dict[str, dict] = {
    "base": {},
    "life": {"life_layer": "life-v2"},
    "holdings": {"holdings_layer": "holdings-v1"},
    "memory": {"memory_layer": "bank-v2"},
    "life_memory": {"life_layer": "life-v2", "memory_layer": "bank-v2"},
    "medium": {"effort": "medium"},
    "scope": {"scope": "edu-v1"},
}
LABELS = {
    "base": "基底", "life": "＋生活知識", "holdings": "＋持有狀態", "memory": "＋記憶池", "life_memory": "生活知識＋記憶池",
    "medium": "effort medium", "scope": "＋知識範圍",
}
ROUTE = "route"  # 現行路由（參照，不在可選的設定裡）

# 價格（美元／百萬 tokens），見 CLAUDE.md：Haiku 輸入 0.10、輸出 0.50，快取讀取約一成，快取寫入 1.25 倍輸入
PRICE = {"input": 0.10, "output": 0.50, "cache_read": 0.01, "cache_write": 0.125}
SURVEY_PREFIX = (("cci_", "cci"), ("mohw_elderly_", "mohw_elderly"), ("labor_", "labor"), ("tfls_", "tfls"),
                 ("twnic_", "twnic"), ("sports_", "sports"), ("party_id_", "nccu_esc"), ("tongdu_", "nccu_esc"))

# 採用標準（施測前寫好，見 docs/config-transfer.md）
ADOPT_MIN_WIN_SHARE = 0.5  # 勝過現行路由的家族要「過半」


# ---------------------------------------------------------------- 指標的特徵（規則用）

def survey_key(ind_id: str) -> str:
    """同一份調查：看 id 前綴（mohw_elderly_*、twnic_*、labor_*、tfls_*、sports_*、政大選研中心的政黨與統獨、cci_*）；其餘各自一份。"""
    for prefix, name in SURVEY_PREFIX:
        if ind_id.startswith(prefix):
            return name
    return ind_id


def population_key(ind) -> str:
    """母體：年齡下限＋篩選條件（例如 55 歲以上、20 歲以上就業者、20 歲以上全體）。"""
    flt = (ind.survey.get("population_filter") or {})
    return f"{ind.survey.get('age_min', 18)}+" + "".join(f"|{k}={'/'.join(map(str, v))}" for k, v in sorted(flt.items()))


def question_type(ind) -> str:
    """題型：主要題目中最常見的類型。二選一／有順序的多選項／無順序的多選項。"""
    kinds = Counter("binary" if len(q.ask_options) == 2 else "ordinal" if q.ordinal else "nominal"
                    for q in ind.questions if q.primary)
    return sorted(kinds.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def meta_of(ind) -> dict:
    return {"id": ind.id, "family": family(ind.id), "domain": ind.domain, "group": GROUPS.get(ind.domain, "其他"),
            "survey": survey_key(ind.id), "population": population_key(ind), "qtype": question_type(ind), "mode": ind.mode}


# 規則 → 用 meta 的哪個欄位判斷「同類」；"all" 是全部其他家族，None 是不挑
RULE_FIELDS: dict[str, str | None] = {
    "domain": "domain", "group": "group", "survey": "survey", "population": "population",
    "qtype": "qtype", "mode": "mode", "all": "",
}
RULE_LABELS = {"domain": "同領域", "group": "同大類", "survey": "同一份調查", "population": "同母體", "qtype": "同題型",
               "mode": "同調查方式", "all": "全部其他題組"}


def peers_for(target: str, rule: str, meta: Mapping[str, Mapping]) -> list[str]:
    """規則 R 的同類題組：不同家族（留一）、而且在規則欄位上和目標相同。"""
    col = RULE_FIELDS[rule]
    t = meta[target]
    return [i for i, m in meta.items() if m["family"] != t["family"] and (not col or m[col] == t[col])]


# ---------------------------------------------------------------- 選設定與留一

def select_setting(peers: Sequence[str], tvd: Mapping[str, Mapping[str, float]], meta: Mapping[str, Mapping],
                   settings: Sequence[str]) -> str | None:
    """用同類題組選設定：先在每個家族內平均（CCI 三個月只算一票），再跨家族平均，取平均 TVD 最低者；平手取網格順序在前者。
    沒有同類題組就回傳 None（呼叫端沿用現行路由）。"""
    by_family: dict[str, list[str]] = defaultdict(list)
    for p in peers:
        by_family[meta[p]["family"]].append(p)
    if not by_family:
        return None
    scores = [(float(np.mean([np.mean([tvd[p][s] for p in members]) for members in by_family.values()])), k, s)
              for k, s in enumerate(settings)]
    return min(scores)[2]


def oracle_setting(target: str, tvd: Mapping[str, Mapping[str, float]], settings: Sequence[str]) -> str:
    """事後最佳：看目標自己的答案，取 TVD 最低者（上限，過於樂觀）。"""
    return min(settings, key=lambda s: (tvd[target][s], list(settings).index(s)))


def family_deltas(chosen: Mapping[str, float], route_tvd: Mapping[str, float], meta: Mapping[str, Mapping]) -> dict[str, float]:
    """每個家族的 Δ = 選出設定的 TVD − 現行路由的 TVD（家族內各題組先平均）。負值＝比現行路由好。"""
    by_family: dict[str, list[float]] = defaultdict(list)
    for i, v in chosen.items():
        by_family[meta[i]["family"]].append(v - route_tvd[i])
    return {f: float(np.mean(v)) for f, v in by_family.items()}


def boot_indices(n: int, reps: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(reps, n))


def boot_ci(values: Sequence[float], idx: np.ndarray) -> tuple[float, float, float]:
    """家族重抽的平均與 95% 區間（idx 由 boot_indices 給，同一組重抽可讓不同規則配對比較）。"""
    v = np.asarray(values, dtype=float)
    means = v[idx].mean(axis=1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def adoption(mean: float, hi: float, wins: int, n_families: int) -> bool:
    """採用標準：平均 TVD 比現行路由低、區間上界 < 0、勝過現行路由的家族過半。"""
    return bool(mean < 0 and hi < 0 and wins > ADOPT_MIN_WIN_SHARE * n_families)


def analyze(tvd: Mapping[str, Mapping[str, float]], route_tvd: Mapping[str, float], meta: Mapping[str, Mapping],
            settings: Sequence[str] = tuple(SETTINGS), reps: int = 10000, seed: int = 0) -> dict:
    """tvd[指標][設定]、route_tvd[指標]、meta[指標]。回傳各規則的結果。只含 tvd 有的指標。"""
    inds = sorted(tvd)
    meta = {i: meta[i] for i in inds}
    fams = sorted({m["family"] for m in meta.values()})
    idx = boot_indices(len(fams), reps, seed)
    chosen_by_rule: dict[str, dict[str, str]] = {}
    peer_counts: dict[str, dict[str, int]] = {}
    for rule in RULE_FIELDS:
        chosen_by_rule[rule], peer_counts[rule] = {}, {}
        for t in inds:
            peers = peers_for(t, rule, meta)
            peer_counts[rule][t] = len({meta[p]["family"] for p in peers})
            chosen_by_rule[rule][t] = select_setting(peers, tvd, meta, settings) or ROUTE
    chosen_by_rule["oracle"] = {t: oracle_setting(t, tvd, settings) for t in inds}

    def tvd_of(t: str, s: str) -> float:
        return route_tvd[t] if s == ROUTE else tvd[t][s]

    deltas: dict[str, dict[str, float]] = {}
    out: dict = {"families": fams, "n_indicators": len(inds), "rules": {}, "settings_fixed": {}}
    for name, chosen in chosen_by_rule.items():
        deltas[name] = family_deltas({t: tvd_of(t, s) for t, s in chosen.items()}, route_tvd, meta)
    for s in settings:  # 不選：每個題組都用同一個設定
        d = family_deltas({t: tvd[t][s] for t in inds}, route_tvd, meta)
        m, lo, hi = boot_ci([d[f] for f in fams], idx)
        out["settings_fixed"][s] = {"mean_delta": m, "lo": lo, "hi": hi, "wins": sum(d[f] < -1e-9 for f in fams),
                                    "losses": sum(d[f] > 1e-9 for f in fams)}
    oracle_mean = float(np.mean([deltas["oracle"][f] for f in fams]))
    all_d = np.array([deltas["all"][f] for f in fams])
    for name in [*RULE_FIELDS, "oracle"]:
        d = np.array([deltas[name][f] for f in fams])
        m, lo, hi = boot_ci(d, idx)
        wins, losses = int((d < -1e-9).sum()), int((d > 1e-9).sum())
        with_peers = [f for f in fams if name == "oracle" or any(
            peer_counts[name][t] > 0 for t in inds if meta[t]["family"] == f)]
        res = {"mean_delta": m, "lo": lo, "hi": hi, "wins": wins, "ties": len(fams) - wins - losses, "losses": losses,
               "n_families": len(fams), "n_families_with_peers": len(with_peers),
               "mean_delta_with_peers": float(np.mean([deltas[name][f] for f in with_peers])) if with_peers else None,
               "gap_to_oracle": m - oracle_mean, "adopt": adoption(m, hi, wins, len(fams)),
               "chosen": chosen_by_rule[name], "peer_families": peer_counts.get(name),
               "per_family": {f: float(deltas[name][f]) for f in fams}}
        if name not in ("oracle",):
            dm, dlo, dhi = boot_ci(d - all_d, idx)
            res["vs_all"] = {"mean_delta": dm, "lo": dlo, "hi": dhi}
        out["rules"][name] = res
    out["rules"]["route"] = {"mean_delta": 0.0, "n_families": len(fams)}
    out["oracle_mean_delta"] = oracle_mean
    return out


# ---------------------------------------------------------------- 設定網格

@dataclass
class Cell:
    setting: str
    cfg: RunConfig  # 套用「不適用就拿掉」之後實際施測的設定
    applicable: bool  # False：記憶池不適用這個指標，已拿掉，等同其他設定
    canonical: str = ""  # 實際使用的 run_id（提示完全相同的設定共用一個）
    exists: bool = False
    stale: bool = False  # run 已存在，但提示已改版（run() 會拒絕沿用）


def memory_applicable(period: str, layer: str = "bank-v2") -> bool:
    """與 survey.routing.route 的判斷一致：期間是月份，而且記憶池涵蓋前 6 個月。"""
    return len(period) == 7 and all(m in load_bank(layer) for m in _months_before(period, BANK_MONTHS))


def cell_config(ind, persona_set: str, n: int, setting: str, route_fields: Mapping | None = None) -> tuple[RunConfig, bool]:
    fields = dict(BASE) | dict(SETTINGS[setting])
    tag = (route_fields or {}).get("tag")
    if tag:
        fields["tag"] = tag  # 題幹改版的指標（labor_retirement_plan_2025）所有設定都要用新版
    applicable = True
    if fields.get("memory_layer") and not memory_applicable(ind.period, fields["memory_layer"]):
        fields.pop("memory_layer")
        applicable = False
    return RunConfig(indicator=ind.id, persona_set=persona_set, n=n, **fields), applicable


def _exists(run_id: str) -> bool:
    return (OUTPUTS / run_id / "responses.jsonl").exists()


def _saved_digest(run_id: str) -> str | None:
    p = OUTPUTS / run_id / "run.json"
    return json.loads(p.read_text(encoding="utf-8")).get("prompt_digest") if p.exists() else None


def build_grid(indicators: Sequence[str], persona_set: str, n: int, personas: list | None = None,
               check_stale: bool = False) -> dict[str, dict[str, Cell]]:
    """每個指標 × 每個設定的 Cell。給了 personas 時，把提示完全相同的缺漏 run 併到已有的 run（省花費）；
    check_stale=True 時，另外檢查已存在的 run 的提示是否已改版（run() 會拒絕沿用過期的 run）。"""
    routing = (yaml.safe_load(ROUTING.read_text(encoding="utf-8")) or {}).get("indicators") or {}
    order = list(SETTINGS)
    grid: dict[str, dict[str, Cell]] = {}
    for i in indicators:
        ind = load_indicator(i)
        cells = {}
        for s in SETTINGS:
            cfg, ok = cell_config(ind, persona_set, n, s, routing.get(i))
            cells[s] = Cell(s, cfg, ok, canonical=cfg.run_id, exists=_exists(cfg.run_id))
        grid[i] = cells
        if personas is None or not (check_stale or not all(c.exists for c in cells.values())):
            continue
        digests: dict[str, str] = {}

        def digest(c: Cell) -> str:
            rid = c.cfg.run_id
            if rid not in digests:
                saved = _saved_digest(rid) if c.exists else None
                digests[rid] = saved if (saved and not check_stale) else build_items(personas, c.cfg)[1]["prompt_digest"]
            return digests[rid]

        seen: dict[tuple, str] = {}  # (提示摘要, effort) → 先出現的 run_id（已存在的優先）
        for c in sorted(cells.values(), key=lambda c: (not c.exists, order.index(c.setting))):
            d = digest(c)
            if c.exists and check_stale:
                c.stale = _saved_digest(c.cfg.run_id) != d
            key = (d, c.cfg.effort)
            if not c.exists and key in seen:
                c.canonical = seen[key]
                c.exists = _exists(c.canonical)
            elif not c.stale:
                seen.setdefault(key, c.cfg.run_id)
    return grid


def route_run(ind, persona_set: str, n: int) -> str:
    return config_for(ind, persona_set, n).run_id


# ---------------------------------------------------------------- 花費估計

def _reference_usage(ind_id: str, cfg: RunConfig, runs: list[dict]) -> tuple[dict, str]:
    """找設定最像的已存在 run（同指標、300 人、Haiku、沒有事件／狀態等額外設定），回傳每人的平均 usage。"""
    keys = ("effort", "life_layer", "holdings_layer", "scope", "memory_layer")
    same = [r for r in runs if r["indicator"] == ind_id] or runs
    best = max(same, key=lambda r: sum(r["config"].get(k) == getattr(cfg, k) for k in keys))
    return best["per_persona"], best["run_id"]


def reference_runs() -> list[dict]:
    out = []
    for d in OUTPUTS.iterdir():
        p = d / "run.json"
        if not (d / "responses.jsonl").exists() or not p.exists():
            continue
        meta = json.loads(p.read_text(encoding="utf-8"))
        c = meta["config"]
        if (c.get("n") != 300 or c.get("frame") != "roleplay" or c.get("teacher") or c.get("events") or c.get("state") or c.get("lived")
                or c.get("traits_layer") or c.get("recent_layer") or c.get("guidance") or c.get("self_aware")
                or c.get("model") not in ("", "claude-haiku-5-5") or c.get("answer_format") != "distribution"
                or c.get("memory_layer", "") not in ("", "bank-v2") or c.get("memory_rate", 1.5) != 1.5 or c.get("life_select")):
            continue
        n_resp = max(1, sum(1 for _ in (d / "responses.jsonl").open(encoding="utf-8")))
        out.append({"run_id": d.name, "indicator": c["indicator"], "config": c,
                    "per_persona": {k: v / n_resp for k, v in meta["usage"].items()}})
    return out


def cost_of(usage: Mapping[str, float]) -> float:
    return sum(usage.get(k, 0) * PRICE[k] for k in PRICE) / 1e6


# ---------------------------------------------------------------- 分析（只讀 run）

def collect_tvd(grid: Mapping[str, Mapping[str, Cell]], people: Mapping, persona_set: str, n: int) -> tuple[dict, dict, list[str], dict]:
    tvd, route_tvd, missing, run_ids = {}, {}, [], {}
    for i, cells in grid.items():
        ind = load_indicator(i)
        rid = route_run(ind, persona_set, n)
        need = {s: c.canonical for s, c in cells.items()}
        absent = [s for s, r in need.items() if not _exists(r)] + ([ROUTE] if not _exists(rid) else [])
        if absent:
            missing.append(i)
            continue
        cache: dict[str, float] = {}

        def score(r: str) -> float:
            if r not in cache:
                cache[r] = float(evaluate(OUTPUTS / r, people, ind)[1]["total_tvd"])
            return cache[r]

        tvd[i] = {s: score(r) for s, r in need.items()}
        route_tvd[i] = score(rid)
        run_ids[i] = {**need, ROUTE: rid}
    return tvd, route_tvd, missing, run_ids


def report(result: dict, tvd: Mapping, route_tvd: Mapping) -> str:
    lines = [f"家族 {len(result['families'])} 個、題組 {result['n_indicators']} 個", "",
             "| 規則 | 平均 Δ TVD | 95% 區間 | 勝/平/負 | 有同類的家族 | 與 oracle 差 | 對「全部」 | 採用 |", "|---|---|---|---|---|---|---|---|"]
    for name in [*RULE_FIELDS, "oracle"]:
        r = result["rules"][name]
        va = r.get("vs_all")
        lines.append(f"| {RULE_LABELS.get(name, '事後最佳（oracle）')} | {r['mean_delta']:+.4f} | [{r['lo']:+.4f}, {r['hi']:+.4f}] | "
                     f"{r['wins']}/{r['ties']}/{r['losses']} | {r['n_families_with_peers']}/{r['n_families']} | {r['gap_to_oracle']:+.4f} | "
                     + (f"{va['mean_delta']:+.4f} [{va['lo']:+.4f}, {va['hi']:+.4f}]" if va and name != "all" else "—")
                     + f" | {'是' if r['adopt'] else '否'} |")
    lines += ["", "不選、每個題組都用同一個設定（相對現行路由）：", "", "| 設定 | 平均 Δ TVD | 95% 區間 | 勝/負 |", "|---|---|---|---|"]
    for s, r in result["settings_fixed"].items():
        lines.append(f"| {LABELS[s]} | {r['mean_delta']:+.4f} | [{r['lo']:+.4f}, {r['hi']:+.4f}] | {r['wins']}/{r['losses']} |")
    lines += ["", "各設定在各題組的 TVD：", "", "| 題組 | 現行路由 | " + " | ".join(LABELS[s] for s in SETTINGS) + " |",
              "|---|---|" + "---|" * len(SETTINGS)]
    for i in sorted(tvd):
        best = min(tvd[i], key=tvd[i].get)
        lines.append(f"| {i} | {route_tvd[i]:.3f} | " + " | ".join(f"**{tvd[i][s]:.3f}**" if s == best else f"{tvd[i][s]:.3f}" for s in SETTINGS) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------- 主程式

def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--indicators", nargs="+", default=None, help="預設 library_indicators() 的 26 個題組")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--reps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(OUT_JSON))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="列出缺的 run 與估計花費，不呼叫 API")
    mode.add_argument("--run", action="store_true", help="補跑缺的 run（呼叫 API），再分析")
    args = parser.parse_args()

    set_id = active_set_id()
    personas = load_persona_set(set_id)
    people = {p["persona_id"]: p for p in personas}
    indicators = args.indicators or library_indicators()
    check = args.dry_run or args.run
    grid = build_grid(indicators, set_id, args.n, personas, check_stale=check)

    todo: dict[str, Cell] = {}  # 要跑的 run_id → 它的 Cell（併入別格的缺漏格不單獨跑）
    for cells in grid.values():
        for c in cells.values():
            if (not c.exists or c.stale) and c.canonical == c.cfg.run_id:
                todo.setdefault(c.canonical, c)
    stale = [c for c in todo.values() if c.stale]
    if args.dry_run or args.run:
        total_cells = sum(len(c) for c in grid.values())
        runs = reference_runs()
        est, by_setting = 0.0, defaultdict(lambda: [0, 0.0])
        print(f"{len(grid)} 個題組 × {len(SETTINGS)} 個設定 = {total_cells} 格；實際不同的 run：{len({c.canonical for cs in grid.values() for c in cs.values()})} 個")
        for rid, c in sorted(todo.items()):
            ref, ref_id = _reference_usage(c.cfg.indicator, c.cfg, runs)
            cost = cost_of({k: v * args.n for k, v in ref.items()})
            est += cost
            by_setting[c.setting][0] += 1
            by_setting[c.setting][1] += cost
            print(f"  缺 {'(提示已改版) ' if c.stale else ''}{rid}   約 ${cost:.3f}（參照 {ref_id[:60]}）")
        na = [(i, s) for i, cs in grid.items() for s, c in cs.items() if not c.applicable]
        print(f"\n記憶池不適用（期間不是月份或記憶池沒涵蓋）而拿掉、併入對應設定的格：{len(na)} 格")
        print(f"缺的 run：{len(todo)} 個（其中提示已改版 {len(stale)} 個）；估計花費約 ${est:.2f}（Haiku；用最像的既有 run 的 usage 推算，誤差約 ±30%）")
        for s, (k, cost) in by_setting.items():
            print(f"  {s:<16} {k:>3} 個 約 ${cost:.2f}")
        if stale:
            print("提示已改版的 run 無法沿用（run() 會拒絕）；要補跑需要在 config 加 tag，先和 conductor 確認。")
    if args.run:
        if stale:
            print("有過期的 run，中止；不呼叫 API。")
            return 1
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(lambda c: run(personas, c.cfg), todo.values()))
        grid = build_grid(indicators, set_id, args.n, personas)
    if args.dry_run:
        return 0

    tvd, route_tvd, missing, run_ids = collect_tvd(grid, people, set_id, args.n)
    print(f"可分析的題組 {len(tvd)}/{len(grid)}；缺 run 的題組 {len(missing)}：{missing}")
    if len(tvd) < 4:
        print("可分析的題組太少，不做分析。")
        return 0
    meta = {i: meta_of(load_indicator(i)) for i in tvd}
    result = analyze(tvd, route_tvd, meta, reps=args.reps, seed=args.seed)
    print(report(result, tvd, route_tvd))
    payload = {"complete": not missing, "missing_indicators": missing, "n": args.n, "reps": args.reps, "seed": args.seed,
               "settings": {s: {"fields": f, "label": LABELS[s]} for s, f in SETTINGS.items()}, "base": BASE,
               "meta": meta, "tvd": tvd, "route_tvd": route_tvd, "run_ids": run_ids,
               "not_applicable": sorted(f"{i}:{s}" for i, cs in grid.items() for s, c in cs.items() if not c.applicable and i in tvd),
               **result}
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"寫入 {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

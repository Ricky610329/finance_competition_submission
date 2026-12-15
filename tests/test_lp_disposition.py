"""scripts/experiments/lp_disposition.py：CSV 解析、PGR / PLR、prompt、輸出解析、dry-run 計數（不呼叫 API，不使用真實資料）。"""

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_DIR = _ROOT / "scripts" / "experiments"
sys.path.insert(0, str(_DIR))
_spec = importlib.util.spec_from_file_location("lp_disposition_script", _DIR / "lp_disposition.py")
lp = importlib.util.module_from_spec(_spec)
sys.modules["lp_disposition_script"] = lp
_spec.loader.exec_module(lp)

# ---- 合成資料：3 位受試者；價格只有 A 檔有變化，其餘固定 50 ----

PRICE_A = [100, 100, 100] + [100, 110, 90, 120, 130] + [130] * 9  # 第 1 到 3 輪（練習）+ 第 1 到 14 期
HL = ["A: safe"] * 6 + ["B: risky"] * 4


def make_df(specs: list[dict]) -> pd.DataFrame:
    """每位受試者給 trades：{期: {股票索引: 數量}}，正數買、負數賣。依規則重建持股，result_final 用下一輪價格。"""
    rows = []
    prices = np.array([[a, 50, 50, 50, 50, 50] for a in PRICE_A], dtype=float)
    for spec in specs:
        h = np.zeros(6)
        cash = 10_000.0
        for r in range(1, 18):
            period = r - 3
            pre = h.copy()
            buy, sell = np.zeros(6), np.zeros(6)
            for s, q in (spec.get("trades", {}).get(period, {}) or {}).items():
                if q > 0:
                    buy[s] = q
                else:
                    sell[s] = -q
            h = pre + buy - sell
            cash += float((sell * prices[r - 1]).sum() - (buy * prices[r - 1]).sum())
            nxt = prices[r] if r < 17 else prices[r - 1]
            row = {
                "participant.code": spec["code"], "participant._current_app_name": spec.get("app", "spt2"),
                "session.code": "s1", "group.id_in_subsession": 1, "subsession.round_number": r,
                "player.result_final": int(round(cash + float((h * nxt).sum()))),
            }
            for j, s in enumerate("abcdef"):
                row[f"player.quantity_pre_{s}"] = int(pre[j])
                row[f"player.quantity_buy_{s}"] = int(buy[j])
                row[f"player.quantity_sell_{s}"] = int(sell[j])
                row[f"player.quantity_{s}"] = int(h[j])
                row[f"player.price_{s}"] = int(prices[r - 1, j])
            if r == 1:
                row |= {"player.age": spec.get("age", 22), "player.gender": spec.get("gender", "Male"), "player.finance": "Yes",
                        "player.business": "No", "player.economics": "No",
                        "player.selfassessment": spec.get("exp", "1 - no experience in trading"), "player.recognize_participants": "No"}
            if r == 17:
                for k, v in enumerate(spec.get("hl", HL), 1):
                    row[f"player.holt_laury{k}"] = v
                row["player.lottery"] = spec.get("lottery", "6: x (50% chance) & y (50% chance)")
                for k in range(1, 11):
                    row[f"player.coin_{k}"] = "Accept" if k <= spec.get("coin", 7) else "Reject"
            rows.append(row)
    return pd.DataFrame(rows)


SPECS = [
    # 買 A 10 股（100）→ 第 2 期帳面獲利 → 第 3 期（90，虧損）賣 5 → 第 4 期（120）帳面獲利 → 第 5 期（130）賣 5（獲利）
    {"code": "p1", "app": "spt2", "trades": {1: {0: 10}, 3: {0: -5}, 5: {0: -5}}, "exp": "3", "age": 25, "gender": "Female", "coin": 5},
    # 先後買兩批：100 與 120 → 平均成本 110
    {"code": "p2", "app": "spt1", "trades": {1: {0: 10}, 2: {0: 10}}, "exp": "9", "coin": 9, "lottery": "2: x"},
    {"code": "p3", "app": "spt1", "trades": {2: {1: 20}}, "exp": "5", "coin": 2, "hl": ["A"] * 4 + ["B"] * 6},
]


@pytest.fixture(scope="module")
def panel():
    return lp.parse_panel(make_df(SPECS))


@pytest.fixture(scope="module")
def pos(panel):
    return lp.build_positions(panel)


# ---- CSV 解析 ----


def test_parse_panel_shapes_and_questionnaire(panel):
    assert panel.n == 3 and panel.codes == ["p1", "p2", "p3"]
    assert panel.pre.shape == (3, 17, 6) and panel.prices.shape == (17, 6)
    assert panel.treat.tolist() == [0, 1, 1]
    q = panel.q
    assert q.loc[0, "age"] == 25 and q.loc[0, "male"] == 0 and q.loc[1, "male"] == 1
    assert q["experience"].tolist() == [3, 9, 5]
    assert q["hl_safe"].tolist() == [6, 6, 4]  # 選到 A 的次數
    assert q["eg_lottery"].tolist() == [6, 2, 6]
    assert q["coin_accept"].tolist() == [5, 9, 2]
    assert q.loc[0, "finance"] == 1 and q.loc[0, "business"] == 0


def test_experience_label_parses_leading_digit():
    assert lp._lead_int("1 - no experience in trading") == 1
    assert math.isnan(lp._lead_int("none"))


def test_validate_rejects_bad_structure():
    df = make_df(SPECS)
    bad = df.copy()
    bad.loc[(bad["participant.code"] == "p1") & (bad["subsession.round_number"] == 8), "player.quantity_pre_a"] = 99
    with pytest.raises(ValueError):
        lp.parse_panel(bad)
    leak = df.copy()  # result_final 必須是（現金 + 持股 × 下一輪價格）
    leak.loc[(leak["participant.code"] == "p2") & (leak["subsession.round_number"] == 6), "player.result_final"] += 7
    with pytest.raises(ValueError):
        lp.parse_panel(leak)
    short = df[df["subsession.round_number"] <= 16]
    with pytest.raises(ValueError):
        lp.parse_panel(short)


# ---- 部位與 PGR / PLR ----


def test_average_cost_and_other_references(pos):
    p2 = pos[(pos.pi == 1) & (pos.s == 0)].set_index("t")
    assert math.isnan(p2.loc[1, "cost_avg"])  # 第 1 期期初沒有持股
    assert p2.loc[3, "cost_avg"] == pytest.approx(105.0)  # 第 1 期 @100、第 2 期 @110 → (10×100 + 10×110) / 20
    assert p2.loc[3, "cost_last"] == 110.0
    assert p2.loc[3, "cost_first"] == 100.0


def test_cash_and_event_flags(pos):
    p1 = pos[(pos.pi == 0)].set_index(["t", "s"])
    assert p1.loc[(1, 0), "cash"] == 10_000
    assert p1.loc[(2, 0), "cash"] == 10_000 - 10 * 100  # 買 10 股 @100
    assert bool(p1.loc[(2, 0), "sell_elig"]) and not bool(p1.loc[(1, 0), "sell_elig"])
    assert bool(p1.loc[(3, 0), "sold"]) and not bool(p1.loc[(2, 0), "sold"])
    assert bool(p1.loc[(1, 0), "bought"])


def test_pgr_plr_hand_example(pos, panel):
    d = lp.de_per_participant(pos, panel.n, "primary")
    r = d.loc[0]
    # 第 2 期 110 > 100 未賣（PG）；第 3 期 90 < 100 賣出（RL）；第 4 期 120 > 100 未賣（PG）；第 5 期 130 > 100 賣出（RG）
    assert (r.RG, r.PG, r.RL, r.PL) == (1, 2, 1, 0)
    assert r.PGR == pytest.approx(1 / 3) and r.PLR == pytest.approx(1.0)
    assert r.DE == pytest.approx(1 / 3 - 1.0)


def test_de_undefined_when_denominator_zero(pos, panel):
    d = lp.de_per_participant(pos, panel.n, "primary")
    assert math.isnan(d.loc[2, "DE"])  # p3 買的 B 價格不變 → 沒有獲利或虧損部位
    pooled = lp.pooled_de(d)
    assert not math.isnan(pooled["PGR"]) and not math.isnan(pooled["PLR"])


def test_share_weighted_variant(pos, panel):
    d = lp.de_per_participant(pos, panel.n, "shares")
    r = d.loc[0]
    # 股數：第 2 期 PG 10、第 3 期 RL 5（賣 5）與 PL 5（留 5）、第 4 期 PG 5、第 5 期 RG 5
    assert (r.RG, r.PG, r.RL, r.PL) == (5, 15, 5, 5)


def test_sale_days_variant_counts_only_sale_periods(pos, panel):
    d = lp.de_per_participant(pos, panel.n, "sale_days")
    r = d.loc[0]
    assert (r.RG, r.PG, r.RL, r.PL) == (1, 0, 1, 0)  # 只剩第 3、5 期


def test_spearman_and_mid_percentile():
    assert lp.spearman(np.array([1.0, 2, 3, 4]), np.array([2.0, 4, 6, 8])) == pytest.approx(1.0)
    assert math.isnan(lp.spearman(np.array([1.0, 1, 1]), np.array([1.0, 2, 3])))
    vals = np.array([1.0, 2, 2, 3, 5])
    assert lp.mid_percentile(vals, 0) == 0
    assert lp.mid_percentile(vals, 1) == round(100 * (1 + 0.5 * 1) / 4)  # 其他 4 人：1 個較低、1 個同值
    assert lp.mid_percentile(vals, 4) == 100


# ---- ML 與評分的小元件 ----


def test_fit_logit_recovers_direction():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2000, 1))
    y = (rng.random(2000) < 1 / (1 + np.exp(-(1.5 * x[:, 0] - 0.5)))).astype(float)
    w = lp.fit_logit(x, y, lam=1.0)
    assert 1.2 < w[1] < 1.8 and -0.8 < w[0] < -0.2
    assert lp.predict_logit(w, x).mean() == pytest.approx(y.mean(), abs=0.03)


def test_auc_and_log_loss():
    y = np.array([0, 0, 1, 1.0])
    assert lp.auc_weighted(y, np.array([0.1, 0.2, 0.3, 0.4]), np.ones(4)) == 1.0
    assert lp.auc_weighted(y, np.array([0.5, 0.5, 0.5, 0.5]), np.ones(4)) == 0.5
    assert lp.auc_weighted(y, np.array([0.4, 0.3, 0.2, 0.1]), np.ones(4)) == 0.0
    ll = lp.log_loss_terms(np.array([1.0, 0.0]), np.array([0.0, 1.0]))
    assert np.allclose(ll, -math.log(lp.EPS))  # 截尾後的最大損失
    assert lp.brier_terms(np.array([1.0]), np.array([0.5]))[0] == 0.25


def test_state_features_use_only_current_information(pos):
    st = lp.state_features(pos, hist=True)
    assert not st.isna().any().any()
    assert not {"result_final", "next_price"} & set(st.columns)
    # 第 1 期沒有過去：自己的賣出率、買進率 = Laplace 平滑的 0.5
    first = st[pos.t == 1]
    assert np.allclose(first["own_sell_rate"], 0.5) and np.allclose(first["own_buy_rate"], 0.5)


# ---- Prompt ----


@pytest.mark.parametrize("cond", ["C0", "C1", "C2"])
def test_prompt_has_no_forbidden_words(panel, cond):
    for i in range(panel.n):
        for t in (1, 5, 6, 14):
            rp = lp.build_prompt(panel, i, t, cond)
            text = "\n".join([*rp.system, rp.user]).lower()
            for word in lp.FORBIDDEN_WORDS:
                assert word.lower() not in text, (cond, i, t, word)


def test_prompt_template_files_have_no_forbidden_words():
    files = list((_ROOT / "prompts" / "lp").glob("*.j2"))
    assert files
    for path in files:
        text = path.read_text(encoding="utf-8").lower()
        for word in lp.FORBIDDEN_WORDS:
            assert word.lower() not in text, (path.name, word)


def test_prompt_conditions_differ_only_in_persona(panel):
    c0, c1, c2 = (lp.build_prompt(panel, 0, 4, c) for c in ("C0", "C1", "C2"))
    assert c0.system == c1.system == c2.system  # 共用 system → 快取
    assert "About this participant" not in c0.user and "About this participant" in c1.user
    assert "Age: 25" in c1.user and "female" in c1.user and "Self-rated experience" in c1.user
    assert "safer lottery" not in c1.user and "safer lottery" in c2.user
    assert "of the other participants" in c2.user and "%" in c2.user  # 相對位置
    assert "times out of 10" in c2.user  # 事實
    # 去掉人格段落後，C1 與 C0 的 user 相同
    assert c1.user.split("# Ranking screens")[1] == c0.user.split("# Ranking screens")[1]
    assert len({c0.prompt_hash, c1.prompt_hash, c2.prompt_hash}) == 3


def test_prompt_shows_only_information_up_to_the_period(panel):
    rp = lp.build_prompt(panel, 0, 3, "C0")
    labels = []
    for line in rp.user.splitlines():
        if line.startswith("| "):
            cell = line.split("|")[1].strip()
            if cell.lstrip("-").isdigit():
                labels.append(cell)
    assert labels == ["-2", "-1", "0", "1", "2", "3"]  # 沒有第 4 期以後的價格
    assert "| 110 |" in rp.user and "| 120 |" not in rp.user  # 第 2 期的 A 檔價格 110；第 4 期的 120 還沒出現
    trades = rp.user.split("# Your own trades so far")[1].split("# Start of period")[0]
    assert "Period 1: bought A 10." in trades and "Period 2: no trades." in trades
    assert "Period 3" not in trades
    assert "Cash: 9,000 Talers" in rp.user and "A 10" in rp.user


def test_ranking_rule_follows_treatment(panel):
    assert "percentage of successful" in lp.build_prompt(panel, 1, 2, "C0").user  # p2 = spt1
    assert "total assets" in lp.build_prompt(panel, 0, 2, "C0").user  # p1 = spt2
    assert "already been shown" not in lp.build_prompt(panel, 1, 5, "C0").user
    assert "after period 5 has already been shown" in lp.build_prompt(panel, 1, 6, "C0").user
    assert "periods 5 and 10 have already been shown" in lp.build_prompt(panel, 1, 11, "C0").user


def test_prompt_does_not_reveal_stock_types_or_names(panel):
    rp = lp.build_prompt(panel, 0, 8, "C2")
    text = "\n".join([*rp.system, rp.user])
    assert "B=++" not in text and "Stock B is" not in text
    assert "2019" not in text and "Paderborn" not in text


# ---- 輸出解析 ----


def _answer():
    rows = [{"stock": s, "p_sell": 0.1, "p_buy": 0.2} for s in "ABCDEF"]
    return json.dumps({"predictions": rows})


def test_parse_predictions_valid():
    got = lp.parse_predictions(_answer())
    assert set(got) == set("ABCDEF") and got["A"] == (0.1, 0.2)


def test_parse_predictions_rejects_bad_entries():
    rows = [
        {"stock": "A", "p_sell": 1.2, "p_buy": 0.3},      # 超出 0 到 1
        {"stock": "A", "p_sell": 0.5, "p_buy": 0.5},      # 重複：取第一個
        {"stock": "Z", "p_sell": 0.5, "p_buy": 0.5},      # 不認得的股票
        {"stock": "B", "p_sell": "0.4", "p_buy": 0.5},    # 字串不是數字
        {"stock": "C", "p_sell": True, "p_buy": 0.5},     # 布林不算
        {"stock": "D", "p_sell": float("nan"), "p_buy": 0.5},
        {"stock": "E", "p_sell": 0.0, "p_buy": 1.0},
    ]
    got = lp.parse_predictions(json.dumps({"predictions": rows}))
    assert math.isnan(got["A"][0]) and got["A"][1] == 0.3  # 第一個 A：p_sell 無效、p_buy 有效
    assert "Z" not in got
    assert math.isnan(got["B"][0]) and got["B"][1] == 0.5
    assert math.isnan(got["C"][0]) and math.isnan(got["D"][0])
    assert got["E"] == (0.0, 1.0)


@pytest.mark.parametrize("text", ["", "not json", "[]", '{"predictions": 3}', '{"other": []}', "null"])
def test_parse_predictions_garbage(text):
    assert lp.parse_predictions(text) == {}


def test_missing_outputs_scored_at_base_rate(panel, pos):
    events = lp.make_events(pos)
    base = {k: np.full(len(ev.y), 0.3) for k, ev in events.items()}
    rec = {("p1", 2): {"text": _answer()}}  # 只有一筆有效；其餘缺漏
    preds, quality = lp.llm_event_predictions(rec, panel, events, base, np.array([0]))
    fr = events["sell"].frame
    m = ((fr.pi == 0) & (fr.t == 2)).to_numpy()
    assert m.any() and np.allclose(preds["sell"][m], 0.1)
    other = ((fr.pi == 0) & (fr.t != 2)).to_numpy()
    assert other.any() and np.allclose(preds["sell"][other], 0.3)
    assert quality["events"] > 0 and 0 < quality["invalid_rate"] <= 1


# ---- dry-run 計數 ----


def test_select_subjects_covers_both_treatments(panel):
    chosen = lp.select_subjects(panel, 2)
    assert len(chosen) == 2 and set(panel.treat[chosen]) == {0, 1}
    assert lp.select_subjects(panel, None).tolist() == [0, 1, 2]
    assert lp.select_subjects(panel, 99).tolist() == [0, 1, 2]


def test_dry_run_counts_and_cost(panel):
    plan = lp.dry_run_plan(panel, np.array([0, 1]), ["C0", "C1", "C2"])
    for c in ("C0", "C1", "C2"):
        assert plan[c]["calls"] == 2 * lp.N_PERIODS
        assert plan[c]["system_tokens"] >= lp.MIN_CACHE_TOKENS  # system 夠長 → 會被快取
        assert 0 < plan[c]["cost_low"] < plan[c]["cost_usd"] < plan[c]["cost_high"]
    assert plan["total"]["calls"] == 3 * 2 * lp.N_PERIODS
    assert plan["C2"]["user_tokens_mean"] > plan["C1"]["user_tokens_mean"] > plan["C0"]["user_tokens_mean"]
    assert plan["total"]["cost_usd"] == pytest.approx(sum(plan[c]["cost_usd"] for c in ("C0", "C1", "C2")), abs=0.002)


def test_estimate_cost_caching_rule():
    short = lp.estimate_cost(100, [100, 100], 1000)
    assert short["input"] == pytest.approx((2 * 100 + 200) * lp.PRICE_IN / 1e6)  # 太短不快取
    long = lp.estimate_cost(1000, [100, 100], 1000)
    write, read = 1000 * lp.PRICE_IN * lp.CACHE_WRITE_RATIO, 1000 * lp.PRICE_IN * lp.CACHE_READ_RATIO
    assert long["input"] == pytest.approx((write + read + 200 * lp.PRICE_IN) / 1e6)


def test_response_cache_roundtrip(tmp_path):
    path = tmp_path / "C0.jsonl"
    lines = [json.dumps({"code": "x", "t": 3, "h": "abc", "text": "{}"}), json.dumps({"code": "x", "t": 3, "h": "def", "text": "{}"})]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert lp.load_records(path)[("x", 3)]["h"] == "def"  # 同一鍵取最後一筆
    assert lp.load_records(tmp_path / "none.jsonl") == {}


@pytest.mark.skipif(not lp.CSV.exists(), reason="需要本機的 data/raw/liu_pelster_2020/（不進 git）")
def test_real_data_structure():
    real = lp.load_panel()
    assert real.n == 81 and int(real.treat.sum()) == 42
    assert not real.q.isna().any().any()


def test_run_condition_live_path_uses_cache_and_sends_one_call_per_period(panel, tmp_path, monkeypatch):
    """用假的 complete_many 驗證：缺的才呼叫、結果寫檔、第二次不再呼叫（不碰網路）。"""
    import argparse

    import llm

    calls = []

    def fake_complete_many(items, **kwargs):
        calls.append((dict(items), kwargs))
        assert kwargs["output_schema"] is lp.OUTPUT_SCHEMA and kwargs["model"] == "fake-model"
        return {key: llm.LLMResult(_answer(), "fake-model", "end_turn", 10, 5, 0, 0) for key in items}

    monkeypatch.setattr(llm, "complete_many", fake_complete_many)
    monkeypatch.setattr(lp, "OUTPUTS", tmp_path)
    args = argparse.Namespace(model="fake-model", effort="low", max_tokens=100, chunk=20)
    subjects = np.array([0, 1])
    records = lp.run_condition("C1", panel, subjects, args, live=True)
    assert len(records) == 2 * lp.N_PERIODS
    assert sum(len(c[0]) for c in calls) == 2 * lp.N_PERIODS and len(calls) == 2  # chunk = 20 → 28 次分兩批
    assert all(len(key) <= 64 and key.replace("_", "").isalnum() for c in calls for key in c[0])  # batch 的 custom_id 規則
    again = lp.run_condition("C1", panel, subjects, args, live=True)
    assert len(again) == 2 * lp.N_PERIODS and sum(len(c[0]) for c in calls) == 2 * lp.N_PERIODS  # 沒有新呼叫
    # --score / --dry-run 路徑（live=False）絕不呼叫
    n_before = len(calls)
    lp.run_condition("C2", panel, subjects, args, live=False)
    assert len(calls) == n_before


def test_ci_handles_too_few_people():
    # 2 人的試跑：重抽的相關全是 NaN，不可以當掉
    out = lp.ci(np.array([math.nan, math.nan]), math.nan)
    assert out == {"value": None, "lo": None, "hi": None}
    assert "人數太少" in lp.fmt_ci(out)
    out2 = lp.ci(np.array([]), 0.5)
    assert out2["value"] == 0.5 and out2["lo"] is None
    assert "沒有區間" in lp.fmt_ci(out2)

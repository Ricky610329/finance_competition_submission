"""行情：合成與真實轉接、遮蔽、配息、資訊管道。"""

import json

import pytest

from invest import ROOT
from invest.market import build_market, filter_news, load_market, market_config, volume_level


def test_synthetic_reproducible_and_seeded():
    a, b = load_market("synthetic_cycle"), load_market("synthetic_cycle")
    assert a.digest == b.digest
    assert load_market("synthetic_cycle", seed=99).digest != a.digest
    assert a.prices_on(0) == {"A": 100.0, "B": 100.0, "C": 100.0}
    assert a.days == 120 and len(a.phases) == 120


def test_truncate_days():
    m = load_market("synthetic_cycle", days=30)
    assert m.days == 30 and all(d <= 30 for d in m.news) and all(d <= 30 for d in m.dividends)
    assert m.prices_on(30) == load_market("synthetic_cycle").prices_on(30)
    with pytest.raises(ValueError):
        load_market("synthetic_cycle", days=500)


def test_dividend_drops_price_and_pays():
    m = load_market("synthetic_cycle")
    cash = m.dividends[90]["C"]
    assert cash == pytest.approx(m.price(89, "C") * 0.045, rel=1e-3)
    info = m.day_info(90)
    assert any("除息" in n["text"] for n in info["news"])


def test_mask_hides_names_dates_and_news():
    m = load_market("synthetic_cycle")
    masked = json.dumps(m.day_info(28, mask=True), ensure_ascii=False)
    for name in ("中華電信", "元大", "0050", "AI 伺服器"):
        assert name not in masked
    assert "標的 C" in masked and "第 28 天" in masked
    unmasked = json.dumps(m.day_info(28, mask=False), ensure_ascii=False)
    assert "中華電信" in unmasked


@pytest.mark.skipif(not (ROOT / "data/lived/taiex_daily.csv").exists(), reason="需先以 scripts/build_lived_data.py 抓取加權指數日收盤資料")
def test_csv_adapter_rebases_and_masks_dates():
    m = load_market("taiex_replay")
    assert m.price(0, "A") == pytest.approx(100.0)
    # A 的日報酬和 CSV 一致
    rows = [line.split(",") for line in (ROOT / m.config["path"]).read_text(encoding="utf-8").splitlines()[1:]]
    close = {d: float(c) for d, c in rows}
    d0, d5 = m.dates[m.warmup], m.dates[m.warmup + 5]
    assert m.price(5, "A") / m.price(0, "A") == pytest.approx(close[d5] / close[d0], rel=1e-9)
    masked = json.dumps(m.day_info(10, mask=True), ensure_ascii=False)
    assert "2020" not in masked and "加權" not in masked
    assert m.day_info(10, mask=False)["label"].startswith("2020-")


def test_channels_and_volume_level():
    news = [{"channel": "news", "text": "n"}, {"channel": "social", "text": "s"}, {"channel": "macro", "text": "m"}]
    assert filter_news(news, ["news"]) == ["n"]
    assert filter_news(news, ["social", "macro"]) == ["s", "m"]
    assert volume_level(1.5) == "明顯放大" and volume_level(0.5) == "明顯萎縮" and volume_level(1.0) == "和平常差不多"


def test_social_line_every_day_when_configured():
    m = load_market("synthetic_cycle")
    assert all(any(n["channel"] == "social" for n in m.day_info(d)["news"]) for d in range(1, 11))
    cfg = market_config("synthetic_cycle")
    cfg.pop("social")
    m2 = build_market(cfg)
    assert not any(n["channel"] == "social" for d in range(1, 11) for n in m2.day_info(d)["news"])

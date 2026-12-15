"""多日投資模擬：客群代理人逐日看遮蔽的行情、下單，帳本由程式精確計算，跨日累積記憶。

模組：
- segments：投資客群與代理人挑選（人格集＋生活知識層）
- market：合成行情與真實行情轉接、每日資訊、遮蔽
- ledger：帳本（現金、持股、成本、損益、交易成本）
- decision：決策格式（JSON schema）與不合格規則
- memory：跨日記憶（帳本狀態、事件紀錄、反思摘要、檢索、稽核）
- agents：MockAgent（規則式）與 LLMAgent
- sim：逐日模擬、輸出、續跑、花費估計
- metrics：處分效果、交易頻率、信心與報酬、損益後的行為改變、可重複性

設計與理由見 docs/invest-sim.md。
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs" / "invest"
OUTPUTS = ROOT / "outputs" / "invest"

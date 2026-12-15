# GenAI 客群模擬與行為財務驗證 —— 分析結果重現資料包

永豐銀行「金融雙豐，誰與徵鋒」前瞻金融研究競賽之**分析結果重現資料包（Replication Package）**。

> 書面研究報告依競賽規範由主辦上傳系統繳交；本公開儲存庫僅收錄重現分析所需之程式碼、版本化提示詞模板、凍結虛擬人格與資料層、公開調查指標規格、結構化實驗結果檔、結論登錄表、圖表重繪腳本與離線自動化測試，不包含書面報告全文、參賽封面或任何真人個人資料。

## 目錄結構

| 目錄 | 內容說明 |
|---|---|
| `src/` | 核心模組：`llm/`（模型呼叫與快取）、`personas/`（人格抽樣與驗證）、`memory/`（資料層與記憶）、`survey/`（問卷施測與配對 bootstrap）、`invest/`（多日投資模擬器與帳本）、`ingest/`（公開資料下載與前處理）、`analysis/`（評估指標） |
| `scripts/` | 圖表與查核腳本（`paper_figures.py`、`check_claims.py`、`check_docs.py`、`validate_indicators.py`）及全部實驗腳本（`scripts/experiments/`、`scripts/invest/`） |
| `prompts/` | 版本化 Jinja2 提示詞模板（含 `prompts/README.md` 規範） |
| `configs/` | 問卷路由（`routing.yaml`）、投資客群與行情設定（`invest/`）、公開資料來源與 sha256 鎖檔（`sources.yaml`、`sources.lock.json`、`far_trans.lock.json`） |
| `data/` | 凍結之 1,000 位台灣虛擬人格（`personas/tw-adult-v2/`，附 sha256）、資料層（`layers/`）、記憶池（`memory_bank/bank-v2/`）、81 組公開調查與行為經濟指標規格（`indicators/`，含 26 組主調查、歷史 CCI 與 32 組行為經濟題）、事件與情境定義 |
| `docs/` | 結論總表（[docs/claims.md](docs/claims.md)）、結構化實驗結果檔（`docs/experiments/*.json`）、結論登錄表（`docs/experiments/claims/*.yaml`）與 FAR-Trans 準備說明（[docs/far-trans-data.md](docs/far-trans-data.md)） |
| `figures/` | 10 張研究圖表向量檔（`*.svg`）與對應圖表數據檔（[figures/data.json](figures/data.json)），可由 `scripts/paper_figures.py` 離線重產 |
| `tests/` | 離線自動化測試（不呼叫外部 API） |

## 快速開始與離線驗證（不需 API key）

本專案使用 Python 3.12+ 與 [uv](https://docs.astral.sh/uv/) 管理環境：

```bash
uv sync

# 1. 離線單元測試（依賴外部未重散布資料之測試會自動略過）
uv run pytest -q

# 2. 查核結論登錄表與實驗結果 JSON 一致性（378 筆結論）
uv run python scripts/check_claims.py --check

# 3. 查核文件連結、路徑與 81 組公開調查指標規格
uv run python scripts/check_docs.py
uv run python scripts/validate_indicators.py

# 4. 離線重繪全部 10 張研究圖表並核對數字
uv run python scripts/paper_figures.py
```

## 外部資料取得、授權與線上重測說明

- **本專案程式碼與自建檔案授權**：詳見 [LICENSE](LICENSE)（MIT License）。
- **隱私與再散布原則**：本儲存庫不含任何真人參與者資料，亦不重新散布第三方原始資料集、臺灣證券交易所原始行情序列與龐大之逐筆 LLM 原始回應（`outputs/`）。
- **台灣公開調查與官方統計（政府資料開放授權條款第 1 版）**：透過 `uv run python scripts/fetch_data.py` 依 `configs/sources.yaml` 下載（首批 21 筆原始檔雜湊鎖定於 `configs/sources.lock.json`）。若需重建臺灣證券交易所加權指數日收盤序列，可執行 `uv run python scripts/build_lived_data.py` 現場抓取。
- **希臘銀行 FAR-Trans 交易明細（CC BY 4.0）**：請依 [docs/far-trans-data.md](docs/far-trans-data.md) 自 Glasgow 大學研究資料庫下載並以 `configs/far_trans.lock.json` 核對 sha256。
- **美國 Twin-2K-500（CC BY 4.0）與實驗室交易資料（Data in Brief）**：原始資料不重散布，請依論文第 5 章 DOI／arXiv 出處取得。
- **重新呼叫語言模型施測**：複製 `.env.example` 為 `.env` 並填入 `ANTHROPIC_API_KEY` 後，可執行 `scripts/compare_real_sim.py`、`scripts/invest/run.py` 或 `scripts/experiments/*.py`。

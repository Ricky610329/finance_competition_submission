# FAR-Trans 資料準備：下載、核對、建面板

> **重點**
> - FAR-Trans 是希臘一家大型銀行的真實客戶交易資料（29,090 位客戶，2018 到 2022 年），授權 CC BY 4.0。原始檔不進 git，要自己下載。
> - 原始檔的 sha256 鎖在 `configs/far_trans.lock.json`。`far_panel.py` 讀預設位置時會核對，版本不同就停下來。
> - 所有 FAR-Trans 實驗腳本（`scripts/experiments/far_*.py`）都先要跑 `far_panel.py` 建面板。
> - 統計模型套件（lightgbm、scikit-learn、scipy、optuna、psutil）鎖在 `pyproject.toml` 的 dev 群組，版本和實驗當時相同；torch 依顯示卡另外裝。

## 1. 來源

| 項目 | 內容 |
|---|---|
| 資料集 | FAR-Trans: An Investment Dataset for Financial Asset Recommendation |
| 論文 | Sanz-Cruzado、Droukas 與 McCreadie（2024），IJCAI-2024 Workshop on Recommender Systems in Finance（Fin-RecSys） |
| 下載 | DOI [10.5525/gla.researchdata.1658](https://doi.org/10.5525/gla.researchdata.1658)（Glasgow 大學研究資料庫），檔名 `FAR-Trans.zip` |
| 授權 | CC BY 4.0；引用上面的論文 |
| 本專案下載日 | 2026-11-17 |

## 2. 放在哪裡

```
data/raw/glasgow_far_trans/
  FAR-Trans.zip                 # 下載的原檔
  README.txt                    # 壓縮檔裡的欄位說明（複製一份出來方便看）
  x/FAR-Trans/                  # 解壓縮到 x/ 底下（壓縮檔本身有一層 FAR-Trans/）
    transactions.csv  customer_information.csv  asset_information.csv  close_prices.csv
    limit_prices.csv  markets.csv  questionnaires.csv  README.txt
```

`x/` 只是解壓縮用的資料夾，程式固定讀 `data/raw/glasgow_far_trans/x/FAR-Trans/`（`scripts/experiments/far_panel.py` 的 `RAW_DIR`）。

## 3. 核對

| 檔案 | 用途 |
|---|---|
| `configs/far_trans.lock.json` | 壓縮檔與 7 個 CSV 的 sha256 |
| `far_panel.load_raw()` | 讀預設位置時核對 4 個會讀到的 CSV；不符就丟 `ValueError` |
| `FAR_TRANS_SKIP_SHA=1` | 確定要用別的版本時跳過核對；結果要另外記錄資料版本 |

手動核對：`sha256sum data/raw/glasgow_far_trans/x/FAR-Trans/*.csv`，和鎖定檔比。

保留客戶也鎖住：`configs/far_trans.lock.json` 的 `holdouts` 記錄階段 1 holdout 與 DH 的群指紋（排序後的群編號取 sha256）。`far_horizon.phase1_holdout`／`double_holdout` 在完整面板上會核對；面板重建或 numpy 的抽樣方式改了，最後驗收的客戶就會換掉，程式會停下來。

## 4. 建面板（所有 FAR-Trans 研究的前置步驟）

```bash
uv sync                                                   # 預設環境含 pyarrow 與 dev 群組（lightgbm 等）
uv run python scripts/experiments/far_panel.py            # → data/curated/far_trans/{panel,customers,positions}.parquet，約 20 秒、約 5 GB 記憶體
uv run python scripts/experiments/far_panel.py --quick    # 10% 的群，開發與冒煙測試用 → data/curated/far_trans/quick/
```

- 面板的統計（列數、客戶數、群數、切分）寫在 `docs/experiments/far_panel_meta.json`，重建後可以比對。
- `rhythm.parquet` 由 `scripts/experiments/far_horizon.py` 產生。

## 5. 需要顯示卡的研究

序列模型（`far_seq.py`、`far_s3seq.py`）與部位壓力（`far_pressure.py`）用 torch。實驗當時是 CUDA 13 版：

```bash
uv run --with "torch==2.14.1+cu130" --index-url https://download.pytorch.org/whl/cu130 \
  --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match python scripts/experiments/far_pressure.py ...
```

- 沒有 CUDA 13 時改用一般的 `--with torch`，程式會改用 CPU（較慢）。
- GPU 的部分運算不保證逐位元重現；數字會有很小的差異。

## 6. 2022 年測試期

2022 年是測試期，每拿來評估一次就記一次（於開發期間累計使用至少 11 次，揭露於論文 4.4 節）。

- 碰到 2022 年的步驟都要加 `--confirm-final`，沒加會在讀資料之前就停下來（`far_models.py`、`far_seq.py`、`far_horizon.py`、`far_events.py`、`far_next.py`、`far_ladder.py`、`far_joint.py`、`far_agent.py`、`far_newasset.py`、`far_joint_tune.py`、`far_train.py`）。
- 2026-11-21 之後的研究（`far_train2.py`、`far_gate2.py`、`far_calendar.py`、`far_derived2.py`、`far_pressure.py`、`far_s3seq.py`）不碰 2022 年。程式有斷言，日期晚於 2021-12-31 的資料一進來就停下。

## 7. 重現的限制

| 項目 | 狀況 |
|---|---|
| 套件版本 | lightgbm、scikit-learn、scipy、optuna、psutil 鎖在 `uv.lock`；2026-11-22 以前的結果 JSON 沒有記錄這些版本（只有 torch） |
| 執行緒數 | 幾支程式在 import 時改執行緒數與 LightGBM 參數（例如 `far_joint_tune.py`、`far_train.py`、`far_ladder.py`），所以 LightGBM 的執行緒數取決於 import 順序；對數字的影響沒有量過 |
| 顯示卡 | torch 在 CUDA 上的部分運算不保證逐位元相同；重現測試只在 CPU 上做 |
| 共用函式 | bootstrap、AUC、對數損失的截斷值在各研究各自實作，數值細節不完全相同（例如截斷 1e-6 或 1e-12）；跨研究比較時看相對改善，不要直接比 nats |

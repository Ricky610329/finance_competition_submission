# data/lived：生活經驗層的台灣官方月資料

這裡只放「真實的月資料」，當作生活經驗層輸入；轉成等級與文字的規則見 `configs/lived_rules.yaml` 與 `src/memory/lived.py`。

## 內容

| 檔案 | 說明 |
|---|---|
| `monthly.csv` | 長表：`series,month,value,unit,released`。6,196 列、77 個 series |
| `taiex_daily.csv` | 加權股價指數每日收盤：`date,close`。2019-12-02 至 2026-10-30，1,679 個交易日 |
| `sources.yaml` | 每個 series 的來源網址、表名與定義、單位、發布規則、擷取日期、核對紀錄；行業英文名對照 |
| `phrases-lived-v1.json` | 不是本次資料收集的產物（說法生成用） |

`month` 是資料所屬月份。`released` 是首次公布日；查得到新聞稿或公告日期的是確切日期，其餘是推算（見下表與 `sources.yaml` 的 `release.basis`）。**使用時請只取 `released` 早於調查開始日的列**。

## series 一覽

| series | 內容 | 單位 | 期間（筆數） | 發布規則（released） |
|---|---|---|---|---|
| `cpi_all_yoy` `cpi_food_yoy` `cpi_vegetable_yoy` `cpi_dining_out_yoy` `cpi_fuel_yoy` `cpi_rent_yoy` | CPI 總指數、食物類、蔬菜、外食費、油料費、房租的年增率 | % | 2019-12 至 2026-10（各 83） | 確切：新聞稿日，約次月 5 至 11 日 |
| `unemployment_rate` | 失業率（未經季節調整） | % | 2019-12 至 2026-09（82） | 確切：新聞稿日，多在次月 18 至 29 日（2021-05 延到 07-06） |
| `overtime_hours_<行業>` | 受僱員工每人每月加班工時，22 個行業類別 | 小時 | 2019-12 至 2026-08（各 81） | 確切：新聞稿日，約資料月後第 2 個月的 10 至 17 日。12 月資料用全年新聞稿日（推定） |
| `regular_wage_yoy_<行業>` | 每人每月經常性薪資年增率，22 個行業類別 | % | 2019-12 至 2026-08（各 81；5 個類別從 2020-01 起，各 80） | 同上 |
| `furlough_persons` `furlough_firms` | 實施減班休息（勞雇雙方協商減少工時）人數、事業單位家數合計 | 人、家 | 2020-04 至 2026-10（各 79） | 確切：公告 PDF 的公布日。每月取當月最後一次公布 |
| `furlough_persons_<行業>` | 同上，分行業（23 項，含製造業四個細項） | 人 | 2020-04 至 2026-10（各 79） | 同上 |
| `mortgage_rate_new` | 五大銀行新承做購屋貸款利率 | % | 2019-12 至 2026-09（82） | 推算：次月 25 日（實際約 18 至 23 日，偏保守） |

行業類別（22 個）：`all_industries`（工業及服務業）、`industry_sector`、`services_sector`、`mining`、`manufacturing`、`electronic_parts`、`computer_electronics_optical`、`electricity_gas`、`water_waste`、`construction`、`wholesale_retail`、`transport_storage`、`accommodation_food`、`information_communication`、`finance_insurance`、`real_estate`、`professional_scientific_tech`、`support_services`、`education`、`health_social_work`、`arts_recreation`、`other_services`。中文名與薪情平臺代碼在 `sources.yaml` 的 `industry_map.earnings`。減班休息的行業名在 `industry_map.furlough`（另有 `agriculture`、`public_admin`、`manufacturing_metal_machinery`、`manufacturing_it_electronics`、`manufacturing_chemical`、`manufacturing_consumer`）。

## 來源

| 資料 | 來源 |
|---|---|
| CPI 年增率 | 主計總處物價指數新聞稿的表 1（`ws.dgbas.gov.tw`，逐月 83 份 ODS），官方年增率。總體統計資料庫 A030101015 的指數只拿來核對 |
| 失業率 | 總體統計資料庫 A040107010「人力資源主要指標」（SDMX API）；新聞稿標題核對 |
| 加班工時、經常性薪資年增率 | 主計總處薪情平臺 `earnings.dgbas.gov.tw/query_payroll_C.aspx` 的查詢結果（ODS） |
| 減班休息 | 勞動部「因應景氣影響勞雇雙方協商減少工時統計」公告頁，逐期 PDF（79 份） |
| 房貸利率 | 中央銀行「五大銀行新承做放款金額與利率」頁的 `5newloan.ods`（`5newloan.pdf` 核對） |
| 加權指數 | 證交所「每日市場成交資訊」`FMTQIK`（83 個月）；`MI_5MINS_HIST` 核對 |

## 怎麼重建

原始檔放 `data/raw/lived/`（不進 git）。

```bash
uv run python scripts/build_lived_data.py fetch   # 下載原始檔；已存在就略過
uv run python scripts/build_lived_data.py build   # 解析 → monthly.csv、taiex_daily.csv、sources.yaml
```

`fetch` 不會下載薪情平臺的兩個 ODS（要在瀏覽器送出表單）。步驟：

1. 開 `https://earnings.dgbas.gov.tw/query_payroll_C.aspx`。
2. 統計期 108 年 12 月至最新；週期選「月資料」「所有月份」；性別選「總計」；行業勾 22 個（代碼見 `sources.yaml`）。
3. 檔一：統計項「加班工時」（B06），資料屬性「統計值」。存成 `data/raw/lived/earnings/overtime_B06_V.ods`。
4. 檔二：統計項「每人每月經常性薪資」（A02），資料屬性「統計值」加「較上年同期增減率」。存成 `data/raw/lived/earnings/wage_A02_V_RRV.ods`。
5. 瀏覽器同一個分頁連續自動下載會被擋，每個檔用新分頁。

腳本只用標準函式庫（zipfile、xml、json）與 pdfplumber 解析下載檔，不執行其中任何內容；沒有呼叫 LLM。請求用 curl 預設的 User-Agent，不偽裝成瀏覽器。

## 核對

每個 series 至少有一種獨立核對，細節在 `sources.yaml` 的 `verification`。

| series | 核對方式 | 結果 |
|---|---|---|
| CPI 六項 | 新聞稿表 1 原檔重新解析 8 個月；2026-09 新聞稿 PDF 內文；總指數另和新聞稿標題逐月比（83 個月） | 全部一致 |
| 失業率 | 新聞稿標題逐月比（82 個月）；總體統計資料庫首頁 2026-09 | 全部一致 |
| 加班工時 | 薪情平臺查詢結果頁逐欄比 2019-12、2020-01、2020-02（22 個行業）；製造業另和新聞稿表 8 比 2026-01 至 07 | 22 欄 × 3 個月一致；製造業 6 個月一致，2026-07 新聞稿初步值 18.0，後修正為 17.9（本檔是最新版） |
| 經常性薪資年增率 | 總體統計資料庫 A046301010 的薪資水準自算年增率，1,777 筆逐筆比 | 最大差 0 |
| 減班休息 | 各行業加總＝總計、製造業細項加總＝製造業（79 期）；首頁文字同行比對（16 個行業 79 期，另 5 個行業 39 至 56 期；公共行政、醫療保健折行，改由人工讀 PDF 三期）；合計另和總體統計資料庫轉載的「月中」人數比 35 期 | 全部一致 |
| 房貸利率 | 總體統計資料庫 A093004020（82 個月）；央行 PDF 4 個月 | 全部一致 |
| 加權指數 | 證交所另一個端點 `MI_5MINS_HIST` 7 個月、141 個交易日 | 全部一致 |

## 已知缺漏與限制

| 項目 | 說明 |
|---|---|
| 尚未公布的月份 | 擷取日是 2026-11-08。失業率 2026-10（11-23 發布）、房貸利率 2026-10（約 11-18 至 23 日）、加班工時與薪資 2026-09 以後（11-11 起）都還沒有，不收 |
| 減班休息 2019-12 至 2020-03 | 勞動部網站最早的公告是 2020-04-01，之前沒有，留空，不補 0 |
| 減班休息的月份定義 | 取當月最後一次公布。2024 年起是 16 日左右，反映月中；月底狀況在下個月初公布，歸到下個月 |
| 經常性薪資年增率 2019-12 | `all_industries`、`services_sector`、`education`、`health_social_work`、`professional_scientific_tech` 在 2019-12 沒有值。官方因 108 年行業擴增，不拿 108 年和 107 年比 |
| 版本 | 薪情平臺的數字是 2026-11-08 的最新版本，官方會修正前幾個月的初步值（例：2026-07 製造業加班工時 18.0 → 17.9）。首次公布時的數字沒有收。CPI 年增率與失業率很少修正 |
| `released` 推算 | 房貸利率一律次月 25 日。薪資與加班的 12 月資料（2019-12、2020-12 至 2025-12）用全年統計新聞稿日，推定 12 月資料與全年同日發布 |
| CPI 基期 | 新聞稿 2022-12 以前是民國 105 年=100，2023-01 起是 110 年=100。年增率是官方值，不受影響；若要用指數水準要注意 |
| CPI 官方值與自算值 | 用兩位小數的指數自算年增率，蔬菜最大差 0.54 點、房租 0.28 點，所以採官方值 |
| 失業率 | 未經季節調整（新聞稿另有季調失業率，沒收） |
| 行業 | 加班與薪資用薪情平臺現行的行業分類，108 至 109 年的數字也是以現行分類呈現 |
| 沒收的項目 | 加班工時、薪資只收「總計」性別與「總計」僱用型態；其他性別、僱用型態、細行業沒收 |

## 不確定之處

- 央行每月實際公布日沒有逐月確認（只查到 3 個日期），所以用保守的 25 日。
- 12 月資料的實際發布日若早於全年新聞稿，`released` 會晚幾天，不會早。
- 減班休息 PDF 的「實施人數」是「實際實施人數」。PDF 沒有標資料截止日，這裡只用公布日。

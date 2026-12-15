# 行為經濟學現象複製組合（`phenomena.yaml` + `be_*` 指標）

贊助銀行想知道模擬系統能否重現行為經濟學現象（框架、錨定、沉沒成本、心理帳戶、WTA/WTP、Allais、基率、合取謬誤、損失規避……）。
本組合以 **Twin-2K-500**（Toubia, Gui, Peng, Merlau, Li & Chen, 2025；arXiv:2505.17479；HuggingFace `LLM-Digital-Twin/Twin-2K-500`；
CC BY 4.0，引用須註明出處）為人類對照：約 2,058 位美國成年人，2025-01-29 至 2025-03-06 分四波以 Qualtrics 線上作答，
其中含隨機分派條件的 heuristics-and-biases 實驗。

- 條件指標：`data/indicators/be_<現象>_<條件>/`（`spec.yaml` + `targets.csv`，只有總計，格式與其他指標相同，`domain: behavioral_econ`，`wording: translated`）。
- 現象清單：`data/indicators/phenomena.yaml`（18 個現象、30 個條件指標）。
- 重建：`uv run python data/indicators/phenomena_build.py`（讀 `data/raw/twin2k500/question_catalog_and_human_response_csv/wave1_3_response.csv`，重寫全部 `be_*` 與 `phenomena.yaml`）。
- 檢查：`uv run python scripts/validate_phenomena.py`（條件指標存在且通過 `validate_indicator`；效果題與選項存在；從 `targets.csv` 重算效果值，與 `human.twin2k500.value` 差距須 ≤ 0.01；`n` 與 `spec.survey.n` 相符；效果引用的 `a`/`b` 在 `conditions` 內）。

## `phenomena.yaml` 欄位

```yaml
- id / name / bias
  conditions: [<indicator id>, ...]
  effect:
    type: share_diff | mean_diff | share
    question: <題目 key>
    option: <單一選項字串>      # share_diff / share 需要（與 src/survey/phenomena.py 相容：只支援單一選項）
    a: <指標 id>   b: <指標 id>   # share / mean_diff / share_diff；share 只有 a
    reference: 0.5                # 只有 share 類，供判讀方向（模擬器未使用）
  expected_sign: +1 | -1          # 古典偏誤預測的方向（share 類相對於 reference）；模擬器未使用
  human:
    twin2k500: {value, n: [各條件 n], wave4_retest_value, note}
    literature: [{source, value, note}]      # 只收錄實際打開原文／原始資料核對過的
    literature_unverified: <字串>             # 找不到可核對來源者說明原因
  notes: ...
```

**效果定義（與 `src/survey/phenomena.py` 一致）**

| type | 定義 | 單位 |
|---|---|---|
| `share_diff` | 條件 b 中選項 `option` 的占比 − 條件 a 中同一選項的占比 | 比例（0.10＝10 個百分點） |
| `mean_diff` | 條件 b 的有序選項平均序號 − 條件 a 的平均序號（序號 1 起算，依 `options` 順序；模擬器 0 起算，差相同） | 序號 |
| `share` | 單一條件中選項 `option` 的占比 | 比例 |

**方向慣例**：`a` 與 `b` 的順序都排成「古典偏誤出現時效果為正」（`share` 類看相對 `reference` 的方向，見 `expected_sign`），
所以框架效應的 `a` 是損失框架、`b` 是獲救框架，與常見寫法（gain→loss）相反。

## 現象一覽（人類值＝波 1–3；波 4 為同一批人同一條件的重測）

| 現象 id | 條件（n） | 效果 | Twin-2K-500 人類值（波 4 重測） | 文獻值（已核對） |
|---|---|---|---|---|
| `framing_asian_disease` | `be_framing_gain`(1003)／`be_framing_loss`(1055) | share_diff：方案A（確定方案）占比，獲救 − 死亡框架 | **+0.356**（+0.354）；A 占比 71.9% vs 36.3% | T&K 1981：72%−22%＝0.50；Ruggeri HK（類比題）0.425 |
| `outcome_bias` | `be_outcome_failure`(1006)／`be_outcome_success`(1052) | mean_diff：7 點評價，成功 − 失敗 | **+0.781**（+0.599） | 未核對，不列 |
| `anchoring_africa` | `be_anchor_africa_low`(1002)／`_high`(1056) | mean_diff：估計（5 組），高錨 65 − 低錨 12 | **+1.020**（+1.007） | 未核對，不列 |
| `anchoring_redwood` | `be_anchor_redwood_low`(1049)／`_high`(1009) | mean_diff：估計（5 組），高錨 1000 ft − 低錨 85 ft | **+1.812**（+1.840） | 未核對，不列 |
| `sunk_cost_coffee` | `be_sunk_cost_prepaid`(1023)／`be_sunk_cost_no_prepay`(1035) | mean_diff：向 Java Coffee 買的杯數（5 組），未預付 − 已預付 | **+0.933**（+0.761） | 未核對，不列 |
| `absolute_vs_relative_saving` | `be_abs_rel_jacket`(1027)／`be_abs_rel_calculator`(1031) | share_diff：「會」開車去另一家店，計算機 − 外套 | **+0.393**（+0.435）；73.7% vs 34.4% | T&K 1981 Problem 10（類比）：68%−29%＝0.39 |
| `endowment_wta_wtp` | `be_endowment_wtp`(712)／`be_endowment_wta`(673) | mean_diff：10 個金額選項，WTA − WTP | **+3.560**（+4.007） | 未核對，不列 |
| `certainty_effect_wtp` | `be_certainty_wtp_partial`(673)／`be_endowment_wtp`(712) | mean_diff：10 個金額選項，消除風險 − 部分降低風險 | **+1.061**（+1.033） | 未核對，不列 |
| `allais_common_consequence` | `be_allais_form2`(1007)／`be_allais_form1`(1051) | share_diff：選項A（較安全）占比，第1式 − 第2式 | **+0.264**（+0.258） | K&T 1979：0.65；Ruggeri HK 0.50、美國 0.342、19 國合併 0.374 |
| `base_rate_neglect` | `be_baserate_30_engineers`(1043)／`_70_engineers`(1015) | mean_diff：機率估計（5 組），基率 70% − 30% | **+0.822**（+0.949） | 未核對，不列 |
| `conjunction_fallacy_linda` | `be_linda_single`(1029)／`be_linda_conjunction`(1029) | mean_diff：「銀行行員」評分，合取版 − 單一版 | **+0.952**（+0.830） | 未核對，不列 |
| `mental_accounting_segregate_gains` | `be_mental_acct_segregate_gains`(2058) | share：選甲（分開獲利）較開心 | **0.589** | 未核對，不列 |
| `mental_accounting_integrate_losses` | `be_mental_acct_integrate_losses`(2058) | share：選甲（分開損失）較沮喪 | **0.722** | 同上 |
| `mental_accounting_mixed_gain` | `be_mental_acct_mixed_gain`(2058) | share：選甲（獲利+小損失）較開心 | **0.141**（預期 <0.5） | 同上 |
| `mental_accounting_silver_lining` | `be_mental_acct_silver_lining`(2058) | share：選甲（損失+小獲利）較沮喪 | **0.286**（預期 <0.5） | 同上 |
| `present_bias` | `be_present_bias_now`(2058)／`_future`(2058) | mean_diff：要求的較早金額（5 組），6週vs5週 − 現在vs一週後 | **+0.445** | 未找到可核對來源 |
| `loss_aversion_mixed_gamble` | `be_loss_aversion_mixed`(2058) | share：願意玩 50%損失240／50%贏240 的公平賭局 | **0.406**（預期 <0.5）；贏360／480／600 時 63.9%／81.7%／87.2% | Brown et al. 2024：λ 平均 1.955（模型參數，不可直接比較） |
| `reflection_effect` | `be_risk_gain`(2058)／`be_risk_loss`(2058) | mean_diff：風險尋求序號（5 組），損失域 − 獲利域 | **+0.413** | Ruggeri HK 0.525（類比題，度量不同） |

## 人類值怎麼算（欄位對照）

資料：`question_catalog_and_human_response_csv/wave1_3_response.csv`（數值編碼；未作答的條件欄位為空，每人只在被分派的條件有值）。
百分比＝該條件中有作答者的次數占比（取小數 2 位，進位誤差補到最大格使總和 100.00）。未加權。波 4（`wave4_response.csv`，同批人、同條件、兩週後重測）只用於 `wave4_retest_value`；
重測的相關性不是 1（例如框架題同一人兩波完全相同的比例只有 36–40%），但總體效果量穩定。

| 現象 | 使用欄位（QID） | 離散化／處理 |
|---|---|---|
| 框架 | `QID157`（Disease-gain，n=1003）、`QID158`（Disease-loss，n=1055） | 6 點量表合併為二選一：1–3→方案A、4–6→方案B（原始 6 點人數記在 notes） |
| 結果偏誤 | `QID161`（成功，1052）、`QID162`（失敗，1006） | 7 點量表原樣保留 |
| 錨定（非洲） | 比較：`QID165`（高錨65，1056）、`QID163`（低錨12，1002）；估計：`QID166_TEXT`、`QID164_TEXT` | 估計依兩條件合併的 20／40／60／80 百分位（14／27／43／52）取自然邊界 15／30／45／55 分 5 組，兩條件相同 |
| 錨定（紅杉） | 比較：`QID169`（1000ft，1009）、`QID167`（85ft，1049）；估計：`QID170_TEXT`、`QID168_TEXT` | 合併百分位 120／250／370／750 → 邊界 120／250／400／750 分 5 組 |
| 沉沒成本 | `QID182_TEXT`（已預付，1023）、`QID181_TEXT`（對照，1035） | 杯數 0–20 → 0–5／6–10／11–15／16–19／20（合併百分位 3／5／10／15／20；20 杯是單點大量堆積） |
| 絕對 vs 相對 | `QID183`（計算機，1031）、`QID184`（外套，1027） | Yes/No → 會/不會 |
| WTA/WTP、確定性效果 | `QID189`（WTP 確定，712）、`QID190`（WTA 確定，673）、`QID191`（WTP 非確定，673）；2,058 人被隨機分成三組、每人一題 | 原題即 10 個離散金額，保留 10 個有序選項（不重新分組） |
| Allais | `QID192`（第1式，1051）、`QID193`（第2式，1007）；組間設計 | 選項改標「選項A／選項B」，A 在兩式都是較安全選項（第1式確定給付；第2式 11%×獎金） |
| 基率 | `QID154`（30 工程師，1043）、`QID156`（70 工程師，1015） | 機率估計依合併百分位（30／60／70／80）→ 5 組 |
| Linda | `QID159_1..3`（單一版，1029）、`QID160_1..3`（合取版，1029）；效果題為第 3 列 | 6 點量表原樣保留；前兩列為填充題（primary: false） |
| 心理帳戶 | `QID149`、`QID150`、`QID151`、`QID152`（全體 2,058 人皆答） | Person A/B → 甲/乙 |
| 現時偏誤 | `QID246_4..12`（現在 vs 1 週後，9 列）、`QID84_4..12`（5 週 vs 6 週，9 列）；欄位值 1＝左（固定較晚選項）、2＝右（較早選項金額遞增） | 第一個選較早選項的列＝9 −（選 2 的列數）（假設單調；非單調者 3%／6%，以選擇次數處理）；5 組：≤135／150／158–173／180／>180 元 |
| 損失規避 | `QID279_1..14`（Lottery with x=$7…$20 vs $0；1＝選賭局） | 同上推第一個接受列；改成 4 個二選一題（X=240／360／480／600 元，人類值＝該列選賭局比例）；非單調者 8% |
| 反射效應 | `QID250_1..14`（獲利域 50% 贏 $6）、`QID276_1..14`（損失域 50% 輸 $6）；2＝選確定金額 | 轉換列以選確定金額的列數推；兩域各 5 組（以 EV＝90 元為中心，序號越大越風險尋求）；非單調者 4.6%／6.1% |

## 翻譯、換算與離散化

- **翻譯**：台灣用語的繁體中文；英文原文逐字放在各指標 `notes`（含原文拼字錯誤，如 Allais 的 `miillion`）。在地化處理：「the U.S.」→「台灣」、IRS／州稅局→國稅局／地方稅務機關、New York State lottery→台灣彩券、World Series→職棒總冠軍賽、office football pool→公司同事間足球賽小賭局、bank teller→銀行行員、Jack→傑克、Person A/B→甲/乙。紅杉樹高度保留英呎並加註公尺。
- **幣別**：1 美元＝新台幣 30 元（名目換算、未做購買力調整），結構與比例不變。因此如 Allais 的 100 萬美元＝3,000 萬元、疾病 WTA/WTP 的選項上界 500 萬美元＝1.5 億元；由於台灣與美國的所得水準不同，這些金額對台灣人的心理量級未必等同美國人面對原題時的量級；這是刻意保持結構、不調整的取捨。
- **離散化**：連續作答（錨定估計、杯數、基率機率、多重價格表轉換點）一律分成 5 組，邊界依兩個條件**合併**後的百分位選自然整數／選擇表格點，兩條件使用相同分組，才能比較有序序號的平均差。注意：以 bin 序號差作為 `mean_diff` 是粗略的效果量（對分組邊界敏感），不等於原始單位的平均差；原始平均（供參考）如下：非洲估計低錨 26.4、高錨 48.2（中位數 20 vs 45）；紅杉低錨 212、高錨 805 英呎（中位數 150 vs 500）；咖啡未預付 14.9 杯、已預付 10.6 杯；基率估計 52.2%（30 位工程師）vs 68.0%（70 位）。
- **`mean_diff` 的順序**：選項順序即序號。反射效應的損失域選項是由「強風險趨避」排到「強風險尋求」（金額由大到小），使兩個域序號同向。

## 文獻來源核對

| 來源 | 打開了什麼 | 結果 |
|---|---|---|
| Tversky & Kahneman (1981) *Science* 211:453–458 | 原文 PDF 全文 | Problem 1（獲救，N=152）72% 選確定 A；Problem 2（死亡，N=155）22% 選確定 C；Problem 10：省 $5 於 $15 計算機 68%、於 $125 僅 29%（N=93／88 兩組） |
| Ruggeri et al. (2020) *Nature Human Behaviour* 4:622–633 | ORA 牛津接受稿 PDF（https://ora.ox.ac.uk/objects/uuid:9da308a9-010d-4e44-9943-9cbd989e5e01）；OSF `esxc4` 經 `api.osf.io` 列檔、下載 `proportions_by_country.csv`、`contrasts_by_country.csv`、`Meta_proportions.csv`、`original_proportions.csv`、`Sample_Size.csv` | **資料可存取**。19 國含 Hong Kong（繁體中文，n=160，另有 Mainland China n=259、USA n=243）。題目是 Kahneman & Tversky (1979) 的 17 個二選一賭局題，**不含**亞洲疾病、錨定、WTA/WTP 等；可對應者：item 1/2（Allais：2400/2500 版）、item 3/7（反射：80%×4000 vs 確定 3000 的獲利／損失鏡像）、item 12/13（獲利／損失框架的賭局） |
| Brown, Imai, Vieider & Camerer (2024) *J. Economic Literature* 62(2):485–516 | AEA 官網摘要 | 607 筆估計後設分析，平均 λ＝1.955（95% 區間 1.820–2.102）。只讀到摘要 |
| Thaler (1985)、Baron & Hershey (1988)、Jacowitz & Kahneman (1995)、Horowitz & McConnell (2002) 等 | 只看到搜尋結果摘要，未打開原文 | **未收錄**（`literature_unverified` 說明） |

Ruggeri 每題的「Proportion」是選第一個選項（選項A，多為風險選項）的比例。對應計算：
Allais 安全選項占比差＝(1 − p₁) − (1 − p₂) = p₂ − p₁（HK：0.725 − 0.225＝0.50；原始 K&T：0.83 − 0.18＝0.65；美國：0.593 − 0.251＝0.342；19 國合併：0.615 − 0.241＝0.374）；
反射（風險趨避占比差）＝p₇ − p₃（HK：0.712 − 0.188＝0.525；原始 0.92 − 0.20＝0.72；19 國合併 0.796 − 0.124＝0.672）；
框架（item 12/13）確定選項占比差＝p₁₃ − p₁₂（HK：0.694 − 0.269＝0.425；原始 0.69 − 0.16＝0.53；19 國合併 0.616 − 0.249＝0.367）。
Hong Kong 是最接近台灣的東亞參考，但僅有上述三組可比的賭局題；其餘現象沒有東亞公開對照，**這是本組合的缺口**。

## 注意事項與限制

1. **美國樣本 vs 台灣人格**：人類對照是 2025 年的美國成年人線上樣本（具體招募平台資料集卡片未載明；資料集稱為「代表性樣本」），台灣人格的文化、貨幣量級、對題材的熟悉度（美式彩券、IRS、紅杉樹、非洲國家數、英呎）不同。因此人類值應解讀為「這類偏誤在人類身上是否存在、約多大」，而非台灣人的真值；模擬效果方向與數量級相近即可。
2. **翻譯與在地化**會輕微改變題意（例如亞洲疾病題改為台灣、人名、金額）；人類答的是英文原題。
3. **匯率換算**未做購買力調整；小額題（咖啡、計算機、彩券）的 NT$ 金額換算後約略自然，大額題（Allais、WTA/WTP）心理量級與美國原題有落差。
4. **離散化**使 `mean_diff` 對分組邊界敏感，且 bin 序號差不是原始單位差；錨定、基率題人類答案堆積在 30／50／70 等單點。
5. **選擇表題（現時偏誤、損失規避、反射效應）**：每列二選一、假設單調並以選擇次數推轉換點；3–8% 受訪者非單調。損失域有 27% 的人連 −$1 的確定損失也不接受（始終點「賭局」），損失規避題有 36% 在 X=$7（期望值為負）就接受賭局，可能含「一律點左邊」的作答傾向，不排除；這使損失域的風險尋求與賭局接受率高於文獻常見水準（贏 2 倍損失時接受率 82%，若 λ≈2 預期約 50%），也使反射效應以序號衡量（+0.41）遠大於以「風險趨避占比差」衡量（獲利域 CE<EV 者 39.6% vs 損失域趨避者 35.3%，差僅 +0.04）。
6. **框架題的二選一合併**：人類原題為 6 點量表，這裡只比較方向；T&K 原題為二選一。人類框架效應（0.36）小於 T&K 原文（0.50）但與 Hong Kong 類比題量級相近。
7. **結果偏誤題**兩版的醫療參數不同（成功版風險 8%、增壽 5 年；失敗版風險 2%、增壽 10 年），方向性檢驗偏保守。
8. **WTA/WTP** 的兩題在情境（自願受試 vs 被動暴露）與用語上也不同，落差混合了保有效果與情境差異；三組選項金額極大，反映假設性作答。
9. **受試者內項目**（心理帳戶、現時偏誤、損失規避、反射效應）：同一人答兩題或四題，不是隨機分派的條件；`n` 欄為全體 2,058；模擬時每題獨立呼叫，仍可用配對 bootstrap。
10. **重測穩定性**：波 4 與波 1–3 同一批人答案一致的比例僅約 24%（連續估計）至 81%（二選一），個人層級雜訊不小；效果量在總體層級大致穩定（見上表括號）。結果偏誤（0.78→0.60）、沉沒成本（0.93→0.76）、基率（0.82→0.95）、Linda（0.95→0.83）、WTA/WTP（3.56→4.01）的重測差距較大，可作為「人類自身的抽樣／重測誤差」參考。
11. 人類只有總計列，沒有分組（性別、年齡等）目標。

## 考慮過但未納入的 Twin-2K-500 項目

- **Less-is-more 賭局**（`QID171–173`，三版）、**比例優勢**（`QID174–179`，6 版）、**我方偏誤**（`QID194/195`）、**機率配對**（`QID198`、`QID203`）、**錯誤共識**（`QID287`、`QID290`）：為控制範圍（8–12 個任務）略過；皆有隨機分派條件，可日後以同一個生成腳本擴充。
- **非實驗性題**：`QID196` 分母忽略（大托盤／小托盤，單題，無條件操弄）、`QID291` 疫苗風險、`QID288/289` 風險—效益啟發式：沒有條件操弄也沒有可核對的對照值。
- **經濟遊戲**（最後通牒、獨裁者、信任遊戲，`QID224–231`、`QID117–122`）：偏社會偏好，與贊助方關心的偏誤不同。
- **其他選擇表**：`QID244/245/247/248`（其他延遲組合）、`QID251/252`、`QID277/278`（其他賭注大小）與現時偏誤、反射效應重複，擇其代表。
- **Twin-2K-500 沒有的題材**（贊助方清單中）：心理帳戶的「遺失票券 vs 遺失現金」、預設選項／現狀偏誤、處分效應、過度自信、價格框架／折扣框架等，資料集中沒有對應的隨機分派項目，需另找資料來源（Ruggeri 資料也沒有）。

# 03 結果總覽（第 1–9 版）

> 文件建立日期：2026-10-26（截至提交 S17）；2026-11-03 更新至第 6 版（S19）；2026-11-04 更新至第 7 版第一階段（S21）；2026-11-10 加入第 7 版第二階段的單一模型結果與第 8 版；2026-11-11 加入第二階段的 ensemble（S22、S23）；2026-11-15 加入第 8 版的 Small 60 五折與 ensemble（S24、S25）；同日加入第 9 版 DINOv3 encoder 的 fold 0 結果（S26、S27）；2026-11-16 加入 E50 五折（S28、S29）；2026-11-17 加入 E52b 五折、E54 fold 0 與 fold 1（S31）；2026-11-18 加入 E54 五折與含 E54 的 ensemble（S32、S33）與 E50 加 CNN 成員的 ensemble（S30）；2026-11-17 加入 E52b 五折、E54 fold 0（S31），並補上第 6 – 9 版與本文件的圖；2026-12-01 加入 §5.1 擬合診斷（E55 fold 0、S38 之後）
> 目的：彙整各版本的實驗、提交與結論，作為閱讀各版本文件的入口。各實驗的細節以各版本的 `eNN_report.md` 與 [02_experiment_log.md](02_experiment_log.md) 為準。
> 分數說明：「本地」為 fold 0（800 張驗證影像）的官方 per-image metric；「public」為 Kaggle public leaderboard（約 80% 的 test）。除非註明，本地分數為原始分數（未套用存在性過濾）。

---

## 1. 任務與評估方式

- 16 類 UAV 合成影像的語意分割，影像 800×600；訓練 4000 張（Normal / Rain / Snow / Fallen 各 1000 張），test 1000 張，其中 200 張（4800–4999）為訓練集沒有的 Fog / Dust（[01_dataset.md](01_dataset.md)）。
- 官方 metric：每張影像 16 類 IoU 的平均，GT 與預測都沒有某類時該類 IoU 為 1。因此預測一個不存在的類別（即使只有 1 pixel）會讓該類 IoU 從 1 變成 0，約扣該張分數的 1/16。
- 本地驗證：以連續 50 張為一組做 GroupKFold（5 folds），fold 0 為主要比較依據。
- **雜訊**：同一設定換訓練 seed，fold 0 的原始分數差約 0.005（e02，E06 vs E06-s7）。小於約 0.005 的差距不作為結論。

---

## 2. 版本總覽

| 版本 | 主題 | 主要實驗 | 結果 | 文件 |
| --- | --- | --- | --- | --- |
| 第 1 版 | Baseline | E01：UNet + ResNet34、CE、40 epochs | 本地 0.5542；public 0.51930（S1） | [e01_implementation](e01_implementation.md) / [e01_report](e01_report.md) |
| 第 2 版 | 類別存在性過濾、loss 與 encoder | E41 過濾；E-L6 Lovász；E07a EfficientNet-B4；E08a = B4 + Lovász；E08 五折 | 過濾 +0.057；E08a 0.6321；五折平均 S4 public 0.63026 | [e02_implementation](e02_implementation.md) / [e02_report](e02_report.md) |
| 第 3 版 | 合成 Fog / Dust | E20a / E20b / E20c 合成天氣訓練；E25 一致性；Adverse-Val | 合成驗證集 +0.056，public −0.0032（S5）；不採用 | [e03_implementation](e03_implementation.md) / [e03_report](e03_report.md) |
| 第 4 版 | 真實劣化影像的課程式微調；訓練量；TTA | F0（多訓練 10 epochs）；E21 / E27 / E42；五折 F0；hflip TTA；E08-40ep | 劣化影像方法未超過 F0；多訓練與 TTA 有效；S11 public 0.64159 | [e04_implementation](e04_implementation.md) / [e04_report](e04_report.md) |
| 第 5 版 | 不同架構與跨架構 ensemble | E10 SegFormer-B2；E12a UNet + ConvNeXt-Tiny；跨架構 ensemble；成員微調 | S15 public 0.64927；S17 public 0.65336 | [e05_implementation](e05_implementation.md) / [e05_report](e05_report.md) |
| 第 6 版 | 跨架構五折 ensemble；OOF 重調權重與門檻 | 三個架構 fold 1–4（40 epochs）；15 個模型的 ensemble；OOF 權重與門檻（留一折評估） | S18 public 0.66249；S19 public 0.66673 | [e06_implementation](e06_implementation.md) / [e06_report](e06_report.md) |
| 第 7 版（第一階段） | 更大的 encoder、更長的訓練；fold 0 統一 | E12b ConvNeXt-Small；E12a-60ep；fold 0 改為 40 epochs 並重調 ensemble；fold 0 的 ensemble 比較 | E12b +0.0104、60 epochs +0.0150；S20 public **0.66723**；放大的 TTA 無效 | [e07_implementation](e07_implementation.md) / [e07_report](e07_report.md) |
| 第 7 版（第二階段） | 兩個改動擴展到五折；四架構 ensemble | E12a-60ep fold 1–4；E12b fold 1–4；四架構 OOF 重調（c25） | 60 epochs 五折平均 +0.0126；E12b 五折平均 +0.0094；五折 0.7174（+0.0111）；S22 public **0.67780** | 同上（e07_report §8） |
| 第 8 版 | 蒸餾；更大 + 更長 | E31 teacher ensemble → ConvNeXt-Tiny student；ConvNeXt-Small 60 epochs；Small 60 五折與 ensemble（swap / add） | E31 −0.0091；減弱 KD 的 E31b / E31c −0.0015 / −0.0021（雜訊內）；Small 60 五折平均 0.7091（單一模型最高）；ensemble 五折 0.7227（+0.0053）；S24 public **0.68404** | [e08_implementation](e08_implementation.md) / [e08_report](e08_report.md) |
| 第 9 版 | DINOv3 encoder（lab A5000） | E50 DPT + ViT-L/16；E51 UNet + ConvNeXt-L；E52 UNet + ConvNeXt-S；E50 五折與 OOF 門檻；E52b（encoder 學習率 × 0.1）五折；E50 加 CNN 成員的 ensemble；E54（E50 以 1.5 倍輸入微調）五折；E54 加 E52b 的 ensemble | E50 五折平均 0.7367（+0.0276）；無洩漏 0.7393，S28 public 0.70720；E52b fold 0 0.7127（E52 0.6748，原因是學習率），五折平均 0.7269（Small 60 +0.0178）；E50 + Tiny 60 + Small 60 無洩漏 0.7476，S30 public 0.71245；E54 fold 0 0.7471（E50 +0.0248），S31 public 0.72145；E54 五折平均 0.7600（E50 +0.0233），無洩漏 0.7626，S33 public 0.72985；E54 + E52b 無洩漏 **0.7651**，S32 public **0.73153** | [e09_implementation](e09_implementation.md) / [e09_report](e09_report.md) / [e09_lab_a5000](e09_lab_a5000.md) |

---

## 3. 提交紀錄

完整紀錄見 `submissions/log.csv`。「本地」欄中，單模型為 fold 0 分數（S2 起為過濾後；S12 起含 TTA）；S10、S11、S16 的五折平均沒有無洩漏的本地估計；S18–S25 為五折 OOF（每折 3 – 5 個模型的 ensemble），S19、S20 的參數以留一折選出。

| 提交 | 內容 | 本地 | Public | 使用 test 影像 |
| --- | --- | --- | --- | --- |
| S1 | E01 | 0.5542 | 0.51930 | 否 |
| S2 | E01 + 存在性過濾 | 0.6108 | 0.58017 | 否 |
| S3-interim | E08a fold 0 + E01 門檻 | 約 0.640 | 0.61481 | 否 |
| S3 | E08a fold 0 + 自己的門檻 | 0.6442 | 0.61593 | 否 |
| S4 | E08a 五折平均 | — | 0.63026 | 否 |
| S5 | E20c（合成天氣）fold 0 | 0.6382 | 0.61272 | 否（只用 test 的整體色彩統計校準） |
| S6 | F0：E08a fold 0 + 微調 10 epochs | 0.6515 | 0.62132 | 否 |
| S7 | E21：F0 + 課程式合成天氣 | 0.6508 | 0.62091 | 否 |
| S8 | E27：F0 + FDA（劣化 test 影像為外觀來源） | 0.6517 | 0.61986 | **是** |
| S9 | E42：F0 + 劣化 test 影像的 pseudo-label | 0.6503 | 0.62084 | **是** |
| S10 | F0 五折平均 | — | 0.63795 | 否 |
| S11 | F0 五折平均 + hflip TTA | — | 0.64159 | 否 |
| S12 | F0 fold 0 + TTA | 0.6548 | 0.62620 | 否 |
| S13 | E08-40ep（B4 從頭 40 epochs）fold 0 + TTA | 0.6643 | 0.63324 | 否 |
| S14 | E12a（ConvNeXt-Tiny）fold 0 + TTA | 0.6680 | 0.63326 | 否 |
| S15 | E08-40ep + E10 + E12a（皆 fold 0）+ TTA | 0.6810 | 0.64927 | 否 |
| S16 | S11 的五個模型 + S15 的三個模型 + TTA | — | 0.64820 | 否 |
| S17 | E08-40ep + E10-ft10 + E12a-ft10（皆 fold 0）+ TTA | 0.6850 | 0.65336 | 否 |
| S18 | 三個架構 × 五折（15 個模型）、等權重、舊門檻 + TTA | 五折 0.7034 | 0.66249 | 否 |
| S19 | S18 的模型、OOF 權重（B4 0.3 / SegFormer 0.3 / ConvNeXt 0.4）與門檻 | 五折 0.7050 | 0.66673 | 否 |
| S20 | fold 0 的 SegFormer、ConvNeXt 改為 40 epochs（15 個模型）、重調的權重與門檻 | 五折 0.7063 | 0.66723 | 否 |
| S21 | S20 的模型、S19 的權重與門檻 | — | 0.66712 | 否 |
| S22 | 四個架構（B4、SegFormer、Tiny 60、Small 40）× 五折（20 個模型）、OOF 權重（0.2 / 0.1 / 0.4 / 0.3）與門檻 | 五折 0.7174 | 0.67780 | 否 |
| S23 | S22 的模型、等權重、舊門檻 | 五折 0.7142 | 0.67223 | 否 |
| S24 | swap：B4、SegFormer、Tiny 60、Small 60 × 五折（20 個模型）、OOF 權重（0.2 / 0.1 / 0.3 / 0.4）與門檻 | 五折 0.7227 | 0.68404 | 否 |
| S25 | add：S22 的四個架構 + Small 60（25 個模型）、OOF 權重（0.2 / 0 / 0.2 / 0.2 / 0.4，格點 0.2）與門檻 | 五折 0.7227 | 0.68377 | 否 |
| S26 | E50（DPT + DINOv3 ViT-L）fold 0 單一模型 + TTA + v7s2_ens 門檻（lab A5000） | 0.7252（門檻有洩漏） | 0.69988 | 否 |
| S27 | E51（UNet + DINOv3 ConvNeXt-L）fold 0 單一模型 + TTA + v7s2_ens 門檻（lab A5000） | 0.6811（原始） | 0.65528 | 否 |
| S28 | E50 × 五折 + TTA + E50 自己的 OOF 門檻（v9e50_ens） | 五折 0.7393 | 0.70720 | 否 |
| S29 | E50 × 五折 + TTA + 舊門檻（v4_f0_tta） | 五折 0.7379 | 0.70490 | 否 |
| S30 | E50 + Tiny 60 + Small 60 × 五折（載入 25 個模型，B4 與 SegFormer 權重 0）、OOF 權重（0.6 / 0.2 / 0.2）與門檻（v9e50add_ens） | **五折 0.7476** | 0.71245 | 否 |
| S31 | E54（E50 以 1.5 倍輸入微調）fold 0 單一模型、hflip TTA、v7s2_ens 門檻 | fold 0 0.7497（門檻有洩漏） | 0.72145 | 否 |
| **S32** | E54 + E52b × 五折（載入 25 個模型，E50、Tiny 60、Small 60 權重 0）、OOF 權重（0.8 / 0.2）與門檻（v9e54add_ens） | **五折 0.7651** | **0.73153** | 否 |
| S33 | E54 × 五折 + TTA + E54 自己的 OOF 門檻（v9e54_ens） | 五折 0.7626 | 0.72985 | 否 |

![Submissions](figures/summary/submissions.png)

> 上圖：S1 – S33 每次提交的本地分數與 public 分數（藍）。本地分數依來源分色：灰是 fold 0，橘是五折無洩漏估計，淺灰是 fold 0 但門檻有洩漏（S26、S31）；n/a 表示沒有無洩漏的本地估計。S3* 是 S3-interim。S26、S27 在 Kaggle 上的描述誤寫為 S24、S25，以 `submissions/log.csv` 為準。

![Public score progress](figures/summary/progress.png)

> 上圖：各階段代表性提交的 public 分數（S1、S2、S3、S4、S11、S15、S17、S19、S20、S22、S24、S28、S30、S31、S33、S32），虛線是主辦單位的 U-Net baseline（0.516）。

![Local vs public](figures/summary/local_vs_public.png)

> 上圖：有五折無洩漏估計的十二個提交（S18 – S33，不含沒有本地估計的 S21 與單一 fold 的 S26、S27、S31）的本地分數與 public 分數。兩者接近線性（public = 1.13 × 本地 − 0.135），本地平均比 public 高約 0.037；本地的排序與 public 一致（S24 與 S25 的本地分數相同）。

---

## 4. 改動的效果

![Single models per fold](figures/summary/single_models_folds.png)

> 上圖：八個單一模型設定在五個 fold 上的原始分數（每條線是一個 fold，黑色橫線與數字是五折平均）。

![Ensembles per fold](figures/summary/ensemble_folds.png)

> 上圖：各版本 ensemble 的五折無洩漏估計（留一折精確評估），由第 6 版的 S18 到第 9 版的 S32。

### 4.1 在本地與 public 上都有增加的改動

| 改動 | 比較 | 本地 | Public | 版本 |
| --- | --- | --- | --- | --- |
| 類別存在性過濾（門檻由其他 fold 的 OOF 調整） | S1 → S2 | +0.0566 | +0.0609 | 第 2 版 |
| EfficientNet-B4 + per-image Lovász（`classes="all"`） | E01 → E08a（S2 → S3） | +0.078（原始，30 vs 40 epochs） | +0.0358 | 第 2 版 |
| 五折平均 | S3 → S4 | 無法估計 | +0.0143 | 第 2 版 |
| 多訓練 10 epochs（微調） | S3 → S6；S4 → S10 | +0.0073；五折平均 +0.0071 | +0.0054；+0.0077 | 第 4 版 |
| 從頭訓練 40 epochs（vs 30 + 微調 10） | S12 → S13 | +0.0095（過濾 + TTA） | +0.0070 | 第 4 版 |
| hflip TTA（門檻以 TTA 後的 OOF 重調） | S6 → S12；S10 → S11 | 五個 fold +0.0045 ~ +0.0065 | +0.0049；+0.0036 | 第 4 版 |
| 跨架構 ensemble（B4 + SegFormer + ConvNeXt） | S13 → S15 | +0.0167（過濾 + TTA） | +0.0160 | 第 5 版 |
| ensemble 成員再微調 10 epochs | S15 → S17 | +0.0040 | +0.0041 | 第 5 版 |
| 跨架構 ensemble 擴展到五個 fold | S17 → S18 | 無法估計（fold 0 的成員相同） | +0.0091 | 第 6 版 |
| OOF 重調權重與門檻 | S18 → S19 | +0.0017（五折，留一折精確評估；五個 fold 都增加） | +0.0042 | 第 6 版 |
| B4 從頭訓練 40 epochs（vs F0 的 30 + 10），fold 1–4 | 原始分數 | 平均 +0.0076（每個 fold +0.0046 ~ +0.0110） | — | 第 6 版 |
| fold 0 的 SegFormer、ConvNeXt 改為 40 epochs（五個 fold 一致） | S19 → S20 | +0.0012（五折，留一折精確評估） | +0.0005 | 第 7 版 |
| encoder ConvNeXt-Tiny → ConvNeXt-Small（E12b） | 原始分數，fold 0 | +0.0104；fold 0 的 ensemble +0.0054 | — | 第 7 版 |
| ConvNeXt-Tiny 40 → 60 epochs | 原始分數，fold 0 | +0.0150；fold 0 的 ensemble +0.0067 | — | 第 7 版 |
| ConvNeXt-Tiny 40 → 60 epochs，五個 fold | 原始分數 | 平均 +0.0126（每個 fold +0.0095 ~ +0.0163） | — | 第 7 版第二階段 |
| ConvNeXt-Tiny → Small，五個 fold | 原始分數 | 平均 +0.0094（每個 fold +0.0081 ~ +0.0105） | — | 第 7 版第二階段 |
| 四架構 ensemble（加入 Tiny 60、Small 40） | S20 → S22 | +0.0111（五折，留一折精確評估；每個 fold +0.010 ~ +0.012） | +0.0106 | 第 7 版第二階段 |
| ConvNeXt-Small 40 → 60 epochs | 原始分數，fold 0 | +0.0122（vs Tiny 60 +0.0075） | — | 第 8 版 |
| ConvNeXt-Small 40 → 60 epochs，五個 fold | 原始分數 | 平均 +0.0127（每個 fold +0.0114 ~ +0.0150） | — | 第 8 版 |
| ensemble 中 Small 40 換成 Small 60（swap） | S22 → S24 | +0.0053（五折，留一折精確評估；每個 fold +0.0039 ~ +0.0067） | +0.0062 | 第 8 版 |
| Small 60 加為第五個架構（add） | S22 → S25 | +0.0053（同上；與 swap 無法區分） | +0.0060 | 第 8 版 |
| DPT + DINOv3 ViT-L/16 五折取代 CNN / SegFormer ensemble | S24 → S28 | +0.0166（五折，留一折精確評估） | +0.0232 | 第 9 版 |
| E50 的 OOF 門檻（vs 舊門檻） | S29 → S28 | +0.0014（五個 fold +0.0010 ~ +0.0018） | +0.0023 | 第 9 版 |
| E50 加入 Tiny 60 與 Small 60（OOF 權重 0.6 / 0.2 / 0.2） | S28 → S30 | +0.0083（五折，留一折精確評估；每個 fold +0.0079 ~ +0.0088） | +0.0053 | 第 9 版 |
| ConvNeXt-S 的 encoder 學習率 × 0.1（DINOv3 權重，E52 → E52b） | 原始分數，fold 0 | +0.0379（監督式權重同樣的改動 +0.0093） | — | 第 9 版 |
| DINOv3 權重 + encoder 學習率 × 0.1（Small 60 → E52b） | 原始分數，五折平均 | +0.0178（每個 fold +0.0140 ~ +0.0224） | — | 第 9 版 |
| E50 以放大 1.5 倍的輸入微調 10 epochs（E50 → E54） | S26 → S31（fold 0 單一模型） | +0.0248（原始；加 TTA 與過濾 +0.0245；只在推論時放大 1.5 倍是 +0.0109） | +0.0216 | 第 9 版 |
| 同上，五個 fold | S28 → S33 | 原始分數平均 +0.0233（每個 fold +0.0211 ~ +0.0248）；五折無洩漏 +0.0233 | +0.0227 | 第 9 版 |
| E54 五折平均 + OOF 門檻（vs fold 0 單一模型） | S31 → S33 | 無法估計（fold 0 的成員相同） | +0.0084 | 第 9 版 |
| E54 加入 E52b（OOF 權重 0.8 / 0.2） | S33 → S32 | +0.0025（五折，留一折精確評估；每個 fold +0.0022 ~ +0.0027；小於 seed 雜訊，但五個 fold 一致） | +0.0017 | 第 9 版 |

### 4.2 沒有確認效果的改動

| 改動 | 結果 | 版本 |
| --- | --- | --- |
| Presence head（16 類 BCE） | +0.0079，與 seed 雜訊同量級；過濾後 +0.003 | 第 2 版 |
| 合成 Fog / Dust 從頭訓練（E20c） | 合成驗證集 +0.056；clean −0.006；public −0.0032（S5 vs S3） | 第 3 版 |
| Albumentations `RandomFog`（E20a） | 合成驗證集 +0.012；clean −0.018 | 第 3 版 |
| Clean→adverse 一致性（E25，KL 權重 1.0） | 所有條件都低於 E20c | 第 3 版 |
| 課程式微調加入合成天氣 / FDA / pseudo-label（E21 / E27 / E42） | clean 與 F0 相差 ±0.001；public 比 F0 低 0.0004 / 0.0015 / 0.0005 | 第 4 版 |
| UNet + ConvNeXt-Tiny 單一模型（vs B4 40 epochs） | 本地 +0.0037，public 相同（S14 vs S13） | 第 5 版 |
| S11 與 S15 的模型合併（8 個模型） | public 比 S15 低 0.0011（S16） | 第 5 版 |
| 放大的多尺度 TTA（1.25、1.5 倍） | fold 0 的 ensemble −0.010 ~ −0.025（過濾後）；原始分數同樣下降 | 第 7 版 |
| Teacher ensemble 蒸餾（E31，α = 1、T = 2，無 warmup） | fold 0 −0.0091（vs 同設定不加 KD）；漏報增加 | 第 8 版 |
| 減弱的蒸餾（E31b α = 0.5、T = 1；E31c α = 0.25、T = 2；兩者 warmup 5 epochs） | fold 0 −0.0015 / −0.0021，在雜訊內；沒有超過對照組 | 第 8 版 |
| DINOv3 ConvNeXt 權重、encoder 學習率與 decoder 相同（E51 Large、E52 Small） | fold 0 比 Small 60 低 −0.0092 / −0.0155；學習率降到 0.1 倍後反而較高（E52b，§4.1） | 第 9 版 |
| 五個架構等權重的 ensemble（E50 + S24 的四個架構） | 五折 0.7278，比 E50 單獨（0.7379）低；未提交 | 第 9 版 |
| E54 的 ensemble 中保留 E50、Tiny 60、Small 60 | OOF 選出的權重都是 0（五次留一折相同）；五個架構等權重 0.7487，比 E54 單獨（0.7604）低 | 第 9 版 |

### 4.3 Fog / Dust

- 以 public 分數粗略分解，Fog / Dust 的分數約為 0.50，比 seen weather 低約 0.14（e03_implementation.md §2.1）。
- 第 3、4 版的四種方法（合成天氣、課程式合成天氣、FDA、pseudo-label）都沒有在 public 上確認改善。可以排除「Fog / Dust 上增加 0.03 以上」的情況；0.01 以下的變化無法由 public 分辨。
- 可能的原因（未驗證）：標註來自模擬器，不受天氣影響；沙塵完全遮住的遠景在標註上仍是房屋或樹木，影像中已沒有對應資訊。

---

## 5. 評估方法上的發現

1. **合成驗證集不能代表真實 Fog / Dust。** E20c（+0.056）與 E27（+0.023）在合成驗證集上的增加都沒有反映在 public。
2. **輸入依標註產生時要檢查洩漏。** 第 3 版第一個合成程式從 mask 推得深度與天空，霧的分佈與標註邊界對齊；由「加霧後分數比 clean 高」發現並修正（e03_report.md §4）。
3. **小於約 0.005 的改動需要多個 fold 確認。** hflip TTA 在單一 fold 上的 +0.003 無法判斷，五個 fold 一致的 +0.005 則可以。
4. **單一模型的本地小差距不一定出現在 public。** E12a 比 E08-40ep 高 0.004（本地），public 相同；ensemble 的增加（約 0.016）在兩邊一致。
5. **Fold 0 上的 ensemble 評估**：只要所有成員都沒有用 fold 0 訓練，fold 0 的 ensemble 分數就沒有洩漏（e05）。同架構的五折平均則沒有無洩漏的本地估計。
6. **跨架構的五折 OOF**：每個 fold 都有三個沒看過該 fold 的模型，它們的 ensemble 在五個 fold 上合起來就是 4000 張的 OOF，可用來選權重與門檻；以留一折選參，再在留下的 fold 上精確評估，即可得到無洩漏的估計（e06）。15 個模型的 test ensemble 本身仍沒有無洩漏的估計。

### 5.1 擬合診斷（2026-12-01，E55 fold 0 之後）

依據：`outputs/lab/` 中 E50、E51、E52、E52b、E54 各 fold 的 `metrics.csv` 與 `val_summary.json`，gpu-5090 上 E55 fold 0 的 `metrics.csv`、`val_summary.json` 與 fold 1 第 1 個 epoch，以及 `submissions/log.csv` 中所有有本地分數的提交。

**結論**：目前的模型沒有明顯的 overfitting；有輕微的 underfitting，主因是解析度（E55 正在處理）；損失最大的是本地到 public 固定約 0.03 的落差，看起來是測試集分布不同，不是過擬合。

#### 5.1.1 目前狀況

| 項目 | 本地 | Public |
| --- | --- | --- |
| S32（E54 + E52b ensemble，目前選定的最終提交之一） | 0.7651（五折無洩漏） | 0.73153 |
| S38（E55 fold 0 單一模型，hflip TTA + `v7s2_ens.json`） | 0.7686（TTA）／0.7663（原始） | **0.73940** |
| E55 fold 1（訓練中） | 第 1 個 epoch 0.7760（E54 fold 1 最終 0.7600） | — |

E55 一個單一模型已經高於 S32 整個 ensemble。

注意：`queue_v12.log` 的「E55 fold 0: 0.7686 (E54 0.7471)」中，0.7686 取自 `val_summary.json`（含 hflip TTA），0.7471 是 E54 `metrics.csv` 的原始分數，兩者條件不同。同條件比較：TTA 0.7686 對 0.7491，+0.0195；原始 0.7663 對 0.7471，+0.0192。兩者都超過 §2.2（e11_implementation.md）的 +0.010 門檻，所以跑五折的決策不受影響。

#### 5.1.2 Overfitting：沒有明顯跡象

- **best epoch 幾乎都是最後一個**：E50、E52b、E54、E55 共 16 個 fold，best epoch 都在最後 0 – 3 個 epoch 內。val 分數沒有先升後降。
- **train loss 不比 val loss 低**：E50 fold 1 – 4 的 train loss 約 0.26，val loss 約 0.19 – 0.22。train 的 loss 是在增強過的 crop 上算的，偏高是正常的；模型沒有把訓練集背下來。
- **fold 0 的 val loss 輕微上升**：E50 fold 0 第 16 到第 60 個 epoch，val loss 0.302 → 0.329，但 val 分數同時 0.694 → 0.722。這是對少數難的像素過度自信（校準變差），不影響 metric；存在性門檻本來就是在 OOF 上擬合的。影響約 0。
- **真正的過擬合出現過一次，已修正**：E51、E52（DINOv3 ConvNeXt，encoder 用完整學習率）的 val loss 從約 0.39 升到 0.41 – 0.42。encoder 學習率改為 0.1 倍（E52b）後，ConvNeXt-S fold 0 從 0.6748 升到 0.7127，**+0.038**。這是唯一一次因破壞預訓練特徵而明顯損失分數的例子。
- **權重與門檻沒有過擬合 OOF**：在 OOF 上調整的版本在 public 上也比較高（S28 對 S29 +0.0023，S19 對 S18 +0.0042），調整的效果有轉移到 public。

#### 5.1.3 Underfitting：有，可量化

| 來源 | 證據 | 還能拿回多少（估計） |
| --- | --- | --- |
| 解析度（16 px patch 太粗） | x1.5（E54）：五折 +0.021 – +0.025；x2（E55）：fold 0 再 +0.019，public 0.72145 → 0.73940（+0.018） | E55 五折做完後，public 估計約 0.745 – 0.75（以往單一 fold 到五折 ensemble 約 +0.008，S31 → S33） |
| 訓練長度 | val 在最後一個 epoch 仍在上升，但很慢：E55 最後幾個 epoch 每個約 +0.0003；以往多訓練 10 epochs 約 +0.005 | 約 +0.003 – +0.005，已包含在 E55 的增益中 |
| 模型容量 | ViT-H+（E53）尚未測試 | 未知；三天內只能跑 fold 0，不會進 ensemble |

E55 的 +0.019 中，約 +0.005 可歸給多訓練 10 epochs（第 4 版的經驗），約 +0.014 歸給解析度。E55c 對照沒有跑，這個拆分是估計。

#### 5.1.4 本地到 public 的落差

| 時期 | 本地 − public |
| --- | --- |
| CNN 單一模型與 ensemble（10 月，S1 – S25） | +0.025 – +0.042 |
| v10 增強消融（E06、E60、E61，原始分數） | +0.038 – +0.045 |
| DINOv3 ViT-L（E50、E54；S26 – S33） | +0.032 – +0.034 |
| E55 fold 0（S38） | **+0.029** |

- 從 0.55 的 baseline 到 0.77 的模型，落差都差不多，連沒有調參的原始模型也一樣。所以這不是對驗證集過擬合，而是測試集分布不同。最可能的原因是 test 有 20% 是訓練集沒有的 Fog / Dust（§1），本地驗證完全不含這兩種天候（§6）。public 子集的組成不知道，所以無法直接驗證。
- 更強的預訓練 backbone 讓落差從約 0.04 縮到約 0.03，這是目前唯一確定有效的方法。專門處理天候的方法（合成天候增強、FDA、pseudo-label；§4.2、§4.3）在 public 上都沒有可量測的增益。
- 理論上限約 +0.03，實際能拿回的應該很少。

#### 5.1.5 Public 與 private

Public 只包含約 80% 的 test。public 差距在 0.002 以內的候選，用 public 來選與隨機差不多；private 與 public 的差異估計約 ±0.005。最終兩個提交以五折無洩漏分數為主（e12_plan.md §5），不追 public 的小差距。

> 結果（2026-12-14 private 公布）：最終提交 S41 的 public 0.75173、private **0.71915**，private 低 0.0326，遠大於上面估計的 ±0.005。private 只有約 200 張影像，Fog / Dust 的比例與 public 不同就會造成這種落差；其他提交的 private 分數沒有記錄，所以無法判斷換一個提交是否會更好。

#### 5.1.6 各因素的影響

| 因素 | 對分數的影響 |
| --- | --- |
| Overfitting（目前的模型） | 約 0 |
| Overfitting（E51 / E52 的 encoder 學習率，已修正） | 曾經 −0.038 |
| Underfitting：解析度 | E55 修正中，+0.014 – +0.019 |
| Underfitting：訓練長度 | 剩約 +0.003 – +0.005 |
| 本地到 public 的分布落差 | 約 −0.03（大部分難以拿回） |
| Public 與 private 的選擇雜訊 | 約 ±0.005 |

下一步照 e12_plan.md：E55 五折、E55 的兩尺度推論（x1.5 + x2，權重在 OOF 上選）與 ensemble。

---

## 6. 限制

- 第 6 版 fold 0 的 SegFormer、ConvNeXt 為 30 + 10 epochs，與 fold 1–4 不一致；第 7 版（S20）已改為五個 fold 都是 40 epochs。
- 門檻與權重在每折 3 個模型的 ensemble 上調整，用於 15 個模型時沒有無洩漏的驗證（S19、S20 都是如此）。
- 第 7 版的 E12b、E12a-60ep 與四架構 ensemble 只在 fold 0 上比較，需要第二階段的五折確認。
- 只有一個訓練 seed；ensemble 的 seed 雜訊沒有量測。
- Public 只包含約 80% 的 test；private 分數在截止後才公布（S41：0.71915，比 public 低 0.0326）。依 public 做的選擇會稍微偏向 public 的影像。
- 本地驗證不含 Fog / Dust；這 20% 的 test 只能由 public 分數間接觀察。

---

## 7. 目前建議的最終提交

| 選擇 | 提交 | Public | 理由 |
| --- | --- | --- | --- |
| 1 | **S32** | 0.73153 | public 與五折無洩漏估計（0.7651）都是最高；E54 + E52b 各五折；未使用 test 影像 |
| 2 | **S33** | 0.72985 | E54 × 五折，無洩漏 0.7626；不依賴 ensemble 權重的選擇；未使用 test 影像 |

11/18 起的建議。S32 與 S33 的主要成員相同（E54 五折），所以兩者的風險高度相關；S33 只是不依賴權重的選擇。如果想要一個成員不同的保險，可以把第二個選擇換成 S30（0.71245，E50 + Tiny 60 + Small 60），代價是 public 低 0.017；完全不含 ViT 的是 S24（0.68404）。（11/17 的建議為 S31、S30。）以下是 11/17 當時的說明：E52b 五折已完成（平均 0.7269），E54 五折預計 11/17 22:40 左右完成（fold 1 已完成，0.7600）；之後用 E54 與 E52b 重跑 ensemble 並重新評估。（11/16 晚間的建議為 S30、S28；11/16 下午為 S28、S24；11/15 為 S26、S24；11/15 以前為 S24、S25；11/11 以前為 S22、S23。）

使用 test 影像的提交（S8、S9）不列入。最終提交需要在 Kaggle 網頁上手動選定。

---

## 8. 下一步

第 6 版列出的「fold 0 以 40 epochs 重訓並重調」已在第 7 版第一階段完成（S20）。第一階段共用 9.55 小時額度（e07_implementation.md §3）。

**2026-11-18 的狀態（第 9 版，實驗結束）**：E54 fold 2 – 4 於 11/17 22:37 完成，五折 0.7471 / 0.7600 / 0.7366 / 0.7903 / 0.7657，平均 **0.7600**，比 E50 高 +0.0233（e09_report.md §3.3）。兩個 ensemble 於 11/18 03:43 完成：E54 × 五折加 OOF 門檻，五折無洩漏 0.7626，S33 public 0.72985；五個架構選權重（E54 0.8、E52b 0.2，其餘 0），五折無洩漏 0.7651，S32 public **0.73153（目前最佳）**（e09_report.md §4.3）。public 排行榜第 2 名，第 1 名 0.74671。lab 與 Kaggle 都沒有工作在跑。依 11/17 的決定，實驗到此暫停。剩下的工作：在 Kaggle 網頁上選定最終提交（S32、S33）；12 月初再看一次排行榜；private 分數公布後（12/14）補進報告。

**2026-11-17 下午的狀態（第 9 版）**：E54 fold 1 於 14:58 完成，**0.7600**，比 E50 的 fold 1（0.7373）高 +0.0227，與 fold 0 的 +0.0248 接近（e09_report.md §3.3）。fold 2 訓練中，fold 3、4 排隊中，預計 22:40 左右全部完成；兩個 ensemble 預計 11/18 清晨完成。Kaggle 沒有 kernel 在跑，本週額度剩 7.99 小時（11/21 重置）。**決定：第 9 版結束後暫停實驗。** 11/17 的 public 排行榜上 S31 是第 2 名（第 1 名 0.74671，第 10 名 0.64489），排行榜的 20 分已達到最高一級。剩下的工作是：提交兩個 ensemble、選定最終提交、把 E54 五折與 ensemble 的結果補進文件與 LaTeX 報告、提交紀錄圖補到最後一次提交。未做的項目（E53、第二個 seed、2 倍輸入、E54 的多尺度 TTA）列為 future work（e09_report.md §6）。12 月初再看一次排行榜。

**2026-11-17 中午的狀態（第 9 版）**：E52b 五折完成，平均 0.7269，比 Small 60 高 +0.0178，比 E50 低 0.0098（e09_report.md §2.2）；fold 0 的 checkpoint 已傳到 lab。E54（E50 以放大 1.5 倍的輸入微調 10 epochs）fold 0 **0.7471**，比 E50 高 +0.0248（e09_report.md §3.2）；fold 1 – 4 於 12:13 在 lab 上開始，預計 22:30 左右完成。提交 S31（E54 fold 0 單一模型，hflip TTA + `v7s2_ens.json`）public **0.72145（目前最佳）**，比同樣設定的 S26 高 +0.0216，比 S30 高 +0.0090。今天還剩 9 次提交。E54 訓練結束後，lab 會自動接著跑兩個 ensemble（E54 × 五折；E54、E50、E52b、Tiny 60、Small 60），預計 11/18 清晨完成（e09_lab_a5000.md §4.11）。LaTeX 報告已加入 E52b 五折、E54 fold 0 與 S31；精簡版報告已移除。

**2026-11-16 晚間的狀態（第 9 版）**：E50 加 CNN 成員的 25 個模型 ensemble 完成，五折無洩漏 0.7476，S30 public **0.71245（目前最佳）**。Kaggle v9-c32 完成：E52b（DINOv3 ConvNeXt-S，encoder 學習率 × 0.1）fold 0 0.7127，對照組 0.6996（e09_report.md §2.1）。E52b 的 fold 1 – 4 在 lab 上訓練中（預計 11/17 03:00 左右完成），之後重跑 ensemble；fold 1 已完成，0.7278，比 Small 60 高 +0.0164（e09_report.md §2.2）。Kaggle 本週額度剩約 8 小時（11/21 重置）。README 與 LaTeX 報告已改為 S30。

**2026-11-16 下午的狀態（第 9 版）**：E50 五折完成（平均 0.7367）；OOF 門檻的五折無洩漏估計 0.7393；S28 public 0.70720（當時最佳）、S29 0.70490。E50 加入 S24 四個架構的 25 個模型 ensemble 正在 lab 上跑（預計 17:30 完成）。待辦：LaTeX 報告與 README 的最佳提交改為 S28，附錄加上 DINOv3 License。

**2026-11-15 的狀態（第 9 版）**：lab A5000 上完成 E50、E51、E52 的 fold 0 與 E50 的 fold 1（e09_report.md）；S26 public 0.69988。E50 fold 2 – 4 進行中，預計 11/16 清晨完成；之後做 E50 的五折平均與 OOF 門檻，並試著把 E50 加入 S24 的 ensemble。lab 的訓練不占 Kaggle 額度。

**2026-11-15 的狀態（第 8 版）**：v8-c28 – c31 完成（Small 60 fold 1 – 4、swap / add 兩種 ensemble，共 17.0 小時，e08_report.md §5）；S24 public 0.68404、S25 0.68377。本週額度約剩 13 小時（11/21 重置）。LaTeX 報告與 README 仍寫 S22，待第 9 版 E50 五折完成、最終提交確定後一併更新。

**2026-11-11 的狀態**：第 7 版第二階段（c21–c25）與 v8-c26 完成；S22 public 0.67780。v8-c27（E31b、E31c）完成，蒸餾沒有讓單一模型變好。本週額度剩約 0.6 小時（11/14 08:00 重置）。下週額度：Small 60 fold 1–4（約 21 小時）。

第 7 版第二階段（11/7 額度重置後，e07_report.md §7）：

| 項目 | 預估額度 |
| --- | --- |
| E12a-60ep（ConvNeXt-Tiny 60 epochs）fold 1–4（v7-c21、c22） | 約 8 小時 |
| E12b（ConvNeXt-Small 40 epochs）fold 1–4（v7-c23、c24） | 約 7.2 小時 |
| 四個架構的 OOF 重調與 test 預測（v7-c25） | 約 2–3 小時 |
| LaTeX 報告與 README 更新（最佳提交改為 S22，加入第 7 版） | — |
| 之後若有額度：ConvNeXt-Small 60 epochs、第二個訓練 seed、蒸餾（E31） | — |

---

## 9. 文件地圖

| 文件 | 內容 | 狀態 |
| --- | --- | --- |
| [00_implementation_plan.md](00_implementation_plan.md) | 整體規劃、related work、實驗清單（含 §0.x 依結果的修正） | 規劃文件；部分方向已依結果修正 |
| [01_dataset.md](01_dataset.md) | 資料集分析與統計 | 完成 |
| [02_experiment_log.md](02_experiment_log.md) | 每個實驗的改動、原因與結果 | 持續更新 |
| 03_results_summary.md（本文件） | 各版本結果總覽 | 截至 S33；§5.1 擬合診斷含 S38 |
| e01–e09 `_implementation.md` | 各版本的設計與實作 | 第 1–9 版（第 7 版含第二階段）；第 9 版另有 [e09_lab_a5000.md](e09_lab_a5000.md)（lab 的腳本與流程） |
| e01–e09 `_report.md` | 各版本的結果與分析 | 第 1–9 版（第 9 版含 E50 五折、E52b 五折、E50 + CNN 的 ensemble、E54 五折、含 E54 的 ensemble） |
| `figures/dataset`、`figures/e01`–`figures/e09`、`figures/summary` | 各文件的圖（英文標示） | 第 1 – 9 版與本文件都有圖；第 6 – 9 版與 `summary` 由 `src/analysis/dev_figures.py` 產生 |

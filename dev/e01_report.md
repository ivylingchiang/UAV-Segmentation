# e01 實驗報告（第 1 版）：U-Net ResNet34 baseline

> 文件建立日期：2026-10-24
> 對應文件：[e01_implementation.md](e01_implementation.md)（實作架構）、[00_implementation_plan.md](00_implementation_plan.md)（整體計畫）、[01_dataset.md](01_dataset.md)（資料分析）
> 圖表位置：`dev/figures/e01/`（訓練圖由 Kaggle 執行時產生；分析圖由 [src/analysis/run_analysis.py](../src/analysis/run_analysis.py) 產生，數字存於 [analysis.json](figures/e01/analysis.json)）
> 時間性的用語：文中的「目前」「尚未」「待…」都是指撰寫時的狀態；之後的結果見 [03_results_summary.md](03_results_summary.md)。

---

## 目錄

1. [摘要](#1-摘要)
2. [實驗設定](#2-實驗設定)
3. [執行環境與執行紀錄](#3-執行環境與執行紀錄)
4. [輸出格式](#4-輸出格式)
5. [訓練過程](#5-訓練過程)
6. [驗證集結果](#6-驗證集結果)
7. [Kaggle 結果](#7-kaggle-結果)
8. [發現的問題](#8-發現的問題)
9. [下一版本的改善](#9-下一版本的改善)
10. [重現方式](#10-重現方式)

---

## 1. 摘要

| 項目 | 結果 |
| --- | --- |
| 模型 | U-Net + ResNet34（ImageNet pretrained），24.4M 參數，全解析度輸出 |
| 訓練資料 | fold 0：3200 張訓練、800 張驗證（GroupKFold，50 張連續檔名一組，每種天氣 200 張） |
| 訓練 | 40 epochs、16,000 iterations，Kaggle Tesla T4，85.6 分鐘 |
| **本地驗證（官方 metric）** | **0.5542**（第 38 個 epoch） |
| **Kaggle Public LB** | **0.51930**（public baseline 為 0.51583） |
| 最大的扣分來源 | **類別存在性錯誤**：只要不預測不存在的類別，驗證分數可到 0.6349（+0.081） |
| 第二大問題 | **Fog / Dust 的遠景被判成 sky/bg**；Public LB 比本地驗證低 0.035 |
| 下一版優先改善 | 類別層級存在性過濾（驗證集上 +0.052）、合成霧／沙塵、細類別辨識 |

E01 完成了第 1 週的目標：建立完整流程，並取得第一次有效提交（M0）。分數只勉強超過 public baseline（+0.0035），但分析指出了明確、可量化的改善方向。

---

## 2. 實驗設定

設定檔：[configs/e01_unet_r34.yaml](../configs/e01_unet_r34.yaml)（繼承 [base.yaml](../configs/base.yaml)），實際使用的完整設定存於 `outputs/kaggle/e01_fold0/outputs/e01_unet_r34/fold0/config.yaml`。

| 類別 | 設定 | 說明 |
| --- | --- | --- |
| 資料切分 | GroupKFold 5 folds，fold 0；50 張連續檔名一組，每個 fold 每種天氣 200 張 | 避免相鄰 frame 同時出現在 train / val（01_dataset.md §7） |
| 模型 | `smp.Unet(encoder="resnet34", weights="imagenet", classes=16)` | Decoder channels (256, 128, 64, 32, 16)，輸出全解析度 logits |
| 訓練輸入 | 原解析度 512×512 random crop，不縮放 | 保留 1–4 px 的細節（01_dataset.md §9.2） |
| 驗證／測試輸入 | 整張 800×600，下方 reflect pad 到 608，輸出裁回 600 | 600 不是 32 的倍數；不做任何 resize |
| Augmentation | HorizontalFlip (p=0.5)；BrightnessContrast ±0.2 (p=0.5)；HueSaturationValue hue ±5、sat ±20、val ±10 (p=0.3) | 只用不會破壞細節的 augmentation；不用 vertical flip、ToGray |
| 正規化 | ImageNet mean / std | 對齊 pretrained encoder |
| Loss | CrossEntropy（ignore_index=255，實際上沒有 255） | 乾淨的對照組 |
| Optimizer | AdamW，lr 3e-4（encoder 與 decoder 相同），weight decay 1e-4 | |
| LR schedule | 1 epoch 線性 warmup → cosine 衰減到 1%（每個 iteration 更新） | |
| Batch size | 8（每個 epoch 400 iterations，drop_last） | |
| Epochs | 40（16,000 iterations） | |
| 其他 | AMP fp16（CUDA）、gradient clipping 1.0、EMA decay 0.999（含 warmup ramp）、seed 42 | 驗證與存檔都使用 EMA 權重 |
| 選模 | 每個 epoch 用官方 per-image metric 評估，存最高分的 `best.pt` | |
| 後處理 | 無（直接 argmax） | 存在性過濾留到下一版 |

---

## 3. 執行環境與執行紀錄

### 3.1 執行環境

| 項目 | 本機（開發、除錯、分析） | Kaggle（正式訓練） |
| --- | --- | --- |
| 硬體 | Apple M5 Pro，48 GB，MPS | Tesla T4 × 2（只用 1 張），15 GB VRAM，4 CPU |
| Python | 3.11.15（uv 建立的 `.venv`） | 3.13（Kaggle 映像檔） |
| PyTorch | 2.14.1 | 2.11.0+cu128 |
| segmentation-models-pytorch | 0.5.0 | 執行時 `pip install` 最新版（版本未記錄，見 §8） |
| albumentations / timm | 2.0.8 / 1.0.30 | Kaggle 映像檔內建版本（未記錄，見 §8） |
| 其他 | opencv 5.0.0、numpy 2.4.6、pandas、matplotlib、pyyaml | 同 Kaggle 映像檔 |
| 資料讀取 | `num_workers=0`（debug） | `num_workers=4` |

### 3.2 執行紀錄

| # | 時間（本地） | 環境 | 內容 | 結果 |
| --- | --- | --- | --- | --- |
| 1 | 10/24 02:50 | 本機 | `pytest`（RLE、metric、split） | 13 / 14 → 修正測試後 14 個全部通過 |
| 2 | 02:52 | 本機 | E00 selfcheck：800 張 GT 經過編碼 → 驗證 → 解碼 → 計分 | **1.000000**（中途修正 csv 欄位長度上限） |
| 3 | 02:54 | 本機 MPS | `--debug` 訓練 2 epochs（64 張 / 32 張） | 流程通過，但驗證分數只有 0.0046 → 發現 EMA 問題 |
| 4 | 02:55 | 本機 MPS | 修正 EMA warmup 後重跑 `--debug` | 同樣步數分數 0.0769；所有輸出檔正常 |
| 5 | 02:56 | 本機 MPS | debug 模型預測 1000 張 test + 產生提交檔 | 預測 45 秒；提交檔 403 MB（雜點多）通過驗證 |
| 6 | 03:12 | Kaggle | 推送 E01 Notebook（第 1 次） | 失敗：找不到 `nvidia-smi`，沒有分配 GPU |
| 7 | 03:25–03:45 | Kaggle | 加上 GPU 檢查後重推 3 次 | 都是 CPU 映像檔（`torch +cpu`），GPU 檢查主動中止 |
| 8 | 03:29 | 本機 MPS | 改在本機正式訓練 | 每個 epoch 167 秒；跑完 2 epochs（0.4205）後因 Kaggle GPU 可用而停止 |
| 9 | 03:34 | Kaggle | 完成手機驗證後，用只檢查 GPU 的小 Notebook 測試 | **成功：2 × Tesla T4** |
| 10 | 03:45–05:15 | Kaggle T4 | **E01 正式訓練 + 預測 + 產生提交檔** | **完成，val 0.5542**，總計 5,407 秒 |
| 11 | 11:11 | Kaggle | 提交 `e01.csv.gz` | 失敗：Kaggle 在壓縮檔中找不到 `.csv` |
| 12 | 11:13 | Kaggle | 改用 zip（內含 `submission.csv`）重新提交 | **Public LB 0.51930** |
| 13 | 11:50 | 本機 MPS | 驗證集事後分析（`run_analysis.py`） | 第一次在 MPS 上卡住（CPU 0.1%），改為 CPU 後處理後完成 |

### 3.3 Kaggle 執行時間分解

| 階段 | 時間 |
| --- | --- |
| 環境準備（GPU 檢查、掛載資料、pip install） | 約 27 秒 |
| 訓練 40 epochs（含每個 epoch 的驗證 800 張） | 85.6 分鐘（每個 epoch 122–129 秒，平均 128 秒） |
| 重新評估 best.pt 並產生分析圖 | 約 30 秒 |
| 預測 1000 張 test | 約 33 秒 |
| 產生並檢查提交檔 | 約 92 秒 |
| **總計** | **約 90 分鐘** |

---

## 4. 輸出格式

### 4.1 輸出資料夾

```
outputs/kaggle/e01_fold0/                      # kaggle kernels output 下載的內容
├── uav-seg-e01-fold0.log                      # Notebook 完整執行 log
├── submission_e01.csv.gz                      # Notebook 產生的提交檔（Kaggle 不接受，見 §8）
└── outputs/e01_unet_r34/fold0/
    ├── config.yaml                            # 合併後的完整設定
    ├── train.log                              # 訓練 log
    ├── metrics.csv                            # 每個 epoch 一列，共 40 列
    ├── val_summary.json                       # best epoch 的所有指標
    ├── val_confusion.npy                      # 驗證集 confusion matrix（pixel 數）
    ├── best.pt / last.pt                      # 各 391 MB（含 optimizer 狀態）；本機目前只保留 best.pt
    ├── test_masks.zip                         # 1000 張預測 mask（PNG，20 MB）；本機目前未保留
    └── figures/                               # loss / score / lr 曲線、confusion、per-class、預測範例
submissions/
├── e01.zip                                    # 實際提交的檔案（60 MB，內含 submission.csv）
└── log.csv                                    # 提交紀錄
```

### 4.2 `metrics.csv` 欄位

`epoch, lr, train_loss, val_loss, val_official, val_dataset_miou, val_official_{Normal,Rain,Snow,Fallen}, val_iou_c0 … val_iou_c15, time_sec`

### 4.3 提交檔

| 項目 | 內容 |
| --- | --- |
| 格式 | `img, class_0 … class_15`；每格是 RLE（column-major、1-based）或 `none` |
| 列數 | 1000 + header，`4000.png` … `4999.png` |
| 壓縮 | **zip，內含 `submission.csv`**（未壓縮約 158 MB，zip 後 60 MB） |
| 本地驗證 | 欄位、檔名順序、RLE 合法性，以及 16 類解碼後剛好不重疊地覆蓋整張影像 |

---

## 5. 訓練過程

### 5.1 Loss 曲線

![Loss curves](figures/e01/loss_curve.png)

> 上圖：train loss（藍）與 val loss（橘）。
> - 前 6 個 epoch 兩者一起快速下降；train loss 在第 1 個 epoch 比 val loss 高，是因為 train loss 是整個 epoch 的平均（包含剛開始的高 loss），val loss 則是 epoch 結束時的 EMA 權重。
> - **val loss 在第 27 個 epoch 達到最低（0.4124）**，之後微幅回升到 0.417；train loss 則持續降到 0.214。兩者差距拉開，代表後半段開始**輕微 overfitting**。
> - 但官方分數在第 27 個 epoch 之後仍上升到第 38 個 epoch（見 5.2）：cross-entropy 與 per-image IoU 衡量的東西不同，所以選模以官方分數為準。

### 5.2 驗證分數曲線

![Validation score](figures/e01/score_curve.png)

> 上圖：黑線是全部驗證影像的官方分數，虛線是四種天氣各自的分數，紅點是最佳 epoch。
> - 前 3 個 epoch 上升最快（0.395 → 0.462），第 15–30 個 epoch 每 5 個 epoch 只增加 0.004–0.009，第 30 個 epoch 之後不到 0.003。
> - 第 30 個 epoch 之後幾乎持平（0.551 → 0.554），**這個設定已經接近上限**，再多訓練幫助不大。
> - 第 15 個 epoch 之後四種天氣的排序固定：**Fallen 最高、Snow 最低**，最後差距約 0.04；前 14 個 epoch 最低的是 Normal，Rain 與 Fallen 互有高低。

| Epoch | LR | Train loss | Val loss | Val（官方） | Dataset mIoU |
| --- | --- | --- | --- | --- | --- |
| 1 | 3.0e-4 | 1.510 | 0.902 | 0.3950 | 0.232 |
| 5 | 2.9e-4 | 0.577 | 0.559 | 0.4765 | 0.440 |
| 10 | 2.6e-4 | 0.446 | 0.475 | 0.5135 | 0.543 |
| 15 | 2.2e-4 | 0.362 | 0.436 | 0.5321 | 0.573 |
| 20 | 1.6e-4 | 0.304 | 0.422 | 0.5378 | 0.596 |
| 25 | 1.0e-4 | 0.263 | 0.413 | 0.5464 | 0.612 |
| 30 | 4.9e-5 | 0.233 | 0.414 | 0.5506 | 0.627 |
| 35 | 1.5e-5 | 0.219 | 0.415 | 0.5533 | 0.634 |
| **38** | 4.9e-6 | 0.214 | 0.416 | **0.5542** | 0.635 |
| 40 | 3.0e-6 | 0.214 | 0.417 | 0.5537 | 0.635 |

（LR 為該 epoch 結束時的值，依 cosine schedule 推算；確切數值見 `metrics.csv`。）

### 5.3 Learning rate

![LR schedule](figures/e01/lr_curve.png)

> 上圖：每個 epoch 結束時的 learning rate。第 1 個 epoch warmup 到 3e-4，之後依 cosine 衰減到約 3e-6。官方分數在 LR 降到 1e-4 以下（第 25 個 epoch 之後）仍持續小幅上升，代表低 LR 的微調階段有效。

---

## 6. 驗證集結果

### 6.1 各類別 IoU

![Per-class IoU](figures/e01/per_class_iou.png)

> 上圖：每類 IoU（per-image 定義，與官方 metric 一致；16 類平均等於 0.5542）。
> - **大類別表現好**：sky/bg 0.86、tree-A 0.76、road 0.76、hedge 0.68。
> - **最弱的是細長或細類別**：fence 0.37、conifer 0.40、house-C 0.41、driveway 0.44、tree-B / tree-C 0.45。
> - 注意：tree-D（0.49）、roof-D（0.54）的 IoU 看起來不差，主要是因為它們只出現在 40–45% 的影像，**沒出現的影像只要不誤報就拿 1.0**。實際上它們的 pixel 大多被判錯（見 6.2）。

### 6.2 Confusion matrix

![Confusion matrix](figures/e01/confusion_matrix.png)

> 上圖：row-normalized confusion matrix（每列是 GT 類別，數字是被預測成各類的比例）。
> - **tree-D 有 65% 被判成 tree-A**，只有 26% 判對；tree-B（21%）、conifer（18%）也常被判成 tree-A。模型傾向把樹的細類歸到最常見的 tree-A。
> - **roof-D 有 69% 被判成 sky/bg，house-B 有 26%**。這呼應 01_dataset.md §4：class 0 不只是天空，還包含一部分沒有獨立標籤的屋頂和牆面，模型很難分辨哪些屋頂屬於 class 0。
> - fence 有 10% 被判成 ground-misc，driveway 被判成 road / ground-misc 各約 7–8%，都是相鄰地面類別之間的混淆。

### 6.3 大類別層級的混淆

![Grouped confusion](figures/e01/grouped_confusion.png)

> 上圖左：把 16 類合併成 5 個大類（Sky/bg、Trees、Ground、Houses、Objects）後的 confusion matrix。右：錯誤 pixel 中，同大類內與跨大類的比例。
> - 大類層級的準確率都在 0.82 以上；最弱的是 **Houses，有 12.3% 被判成 Sky/bg**（即 6.2 的屋頂問題）。
> - **42.8% 的錯誤發生在同一大類之內**（例如 tree-D → tree-A），**57.2% 是跨大類**。原本預期細類混淆會是主要錯誤，實際上跨大類的錯誤更多，以錯誤 pixel 數計，最大宗是 Houses → Sky/bg（8.5%）、Ground → Trees（7.2%）與 Sky/bg → Houses（7.0%）；以比例計，Objects 有 5.9% 被判成 Ground。
> - 所以改善方向不能只針對細類，也要處理房屋與背景、地面與樹之間的邊界。

### 6.4 每張影像的分數分佈

![Score distribution](figures/e01/score_distribution.png)

> 上圖左：800 張驗證影像的 per-image 分數分佈；右：依天氣分組的 box plot。
> - 分數分佈很寬：**最低 0.11、第 10 百分位 0.37、中位數 0.55、最高 0.97**。
> - 四種天氣的中位數差不多（0.53–0.57），但 **Snow 的下四分位明顯較低**，有較多低分影像；box plot 上的低分離群值是 Normal 2 張、Rain 1 張；低於 0.2 的影像其實以 Snow 最多（4 張），但落在 whisker 範圍內。

![Score vs boundary density](figures/e01/score_vs_boundary.png)

> 上圖：每張影像的分數 vs. GT 的邊界 pixel 比例。Pearson r = **−0.17**，只有弱相關：邊界越密的影像分數略低，但影響不大。所以**分數低的主因不是邊界多**，而是存在性錯誤與類別判斷錯誤（見 6.5）。這也表示 Hard-Val 的定義不能只靠邊界密度。

### 6.5 類別存在性分析（最重要的發現）

![Presence analysis](figures/e01/presence_analysis.png)

> 上圖左：每張驗證影像的存在性錯誤數（紅：預測了但 GT 不存在的類別；藍：GT 存在但完全沒預測到的類別）。中：各類別的誤報率（在該類不存在的影像中，有多少比例被預測出來；n 是該類不存在的影像數，n < 20 的類別樣本太少，不畫長條，只標示 n）。右：類別層級面積過濾的效果。

| 指標 | 數值 |
| --- | --- |
| 每張影像 GT 的類別數 | 12.30 |
| 每張影像預測的類別數 | 12.73 |
| **每張影像誤報的類別數（false positive）** | **1.28** |
| 每張影像漏掉的類別數（false negative） | 0.855 |
| 不做任何過濾 | 0.5542 |
| **只允許預測 GT 存在的類別（oracle 上限）** | **0.6349（+0.081）** |
| 類別層級面積過濾，最佳門檻 400 px | 0.6066（+0.052） |

**類別層級面積過濾的門檻掃描**（預測面積小於門檻的類別整個刪除，pixel 改給次高機率的類別）：

| 門檻（px） | 0 | 25 | 50 | 100 | 200 | **400** | 800 | 1600 | 3200 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 分數 | 0.5542 | 0.5860 | 0.5936 | 0.6003 | 0.6058 | **0.6066** | 0.6015 | 0.5889 | 0.5644 |

> - 每張影像平均誤報 1.28 個類別，每個誤報讓該類 IoU 從 1 變 0。**這是目前最大的單一扣分來源**：oracle 上限比現在高 0.081。
> - 最簡單的做法（刪除預測面積 < 400 px 的類別）就能拿回其中的 0.052，約 65%。門檻太大（≥ 1600 px）會開始刪掉真的存在的小類別，分數又下降。
> - 注意：這個門檻是在同一份驗證集上調出來的，數字偏樂觀。下一版要用其他 fold 的 out-of-fold 預測來調門檻，再到 fold 0 上驗證。

#### 各類別誤報率

依「誤報的影像數」排序（誤報影像數 = 誤報率 × 該類不存在的影像數）。每張影像的每個誤報都會讓該類 IoU 從 1 變 0，所以**誤報影像數越多，扣分越多**。

| 類別 | 不存在的影像數 | 誤報率 | 誤報的影像數 |
| --- | --- | --- | --- |
| 11 tree-C | 406 | 45.1% | 183 |
| 7 conifer | 321 | 54.5% | 175 |
| 10 house-C | 314 | 45.5% | 143 |
| 14 tree-D | 478 | 25.5% | 122 |
| 12 fence | 185 | 56.8% | 105 |
| 9 house-B | 276 | 23.9% | 66 |
| 5 tree-B | 108 | 60.2% | 65 |
| 15 roof-D | 443 | 9.9% | 44 |
| 8 driveway | 113 | 31.0% | 35 |
| 2 road | 95 | 33.7% | 32 |
| 4 house-A | 51 | 51.0% | 26 |
| 13 car | 139 | 12.9% | 18 |
| 6 hedge | 30 | 30.0% | 9 |
| 0 sky/bg、1 tree-A、3 ground-misc | 0 / 1 / 3 | — | 樣本太少，不計 |

> - 誤報主要集中在**樹與房屋的細類**：tree-C、conifer、house-C、tree-D 四類就佔了全部誤報的約 61%（623 / 1027）。模型在不確定是哪種樹或哪種房屋時，會在影像中零星地預測出好幾個細類。
> - car（12.9%）和 roof-D（9.9%）的誤報率低，因為外觀比較獨特。
> - 這表示存在性過濾的門檻應該**依類別各自設定**：樹與房屋細類需要比較嚴格的門檻，car 這類可以寬鬆。

### 6.6 驗證集預測範例

![Validation predictions](figures/e01/val_predictions.png)

> 上圖：每種天氣 2 張驗證影像（原圖 / GT / 預測 / 錯誤以紅色標示）。大區塊（天空、道路、主要樹冠）大致正確；錯誤集中在樹葉縫隙、遠處的房屋、細長的柵欄與電線，以及樹的細類之間。

---

## 7. Kaggle 結果

### 7.1 提交紀錄

| Submission ref | 檔案 | 說明 | 狀態 | Public LB |
| --- | --- | --- | --- | --- |
| 57580541 | `e01.csv.gz` | E01 fold 0 | **ERROR**：No .csv or .parquet found after extracting the submission archive | — |
| 57580577 | `e01.zip` | E01 fold 0（同一份預測，改用 zip） | COMPLETE | **0.51930** |

### 7.2 與 Leaderboard 比較（2026-10-24 查詢時）

| 參考點 | Public LB |
| --- | --- |
| 當時第 1 名 | 0.69570 |
| 你自己先前提交的 `Test-submission-1024`（方法未記錄） | 0.66304 |
| **E01** | **0.51930** |
| `baseline.csv`（public UNet baseline） | 0.51583 |

E01 只比 public baseline 高 0.0035，差距小於 seed 雜訊的量級；下一版的目標是拉開與 baseline 的差距。

### 7.3 本地驗證與 Public LB 的差距

本地驗證 0.5542，Public LB 0.5193，差 **−0.035**。

本地驗證只包含訓練時看過的四種天氣，但 test 有 20% 是 Fog / Dust（01_dataset.md §3）。粗略估算：假設 Public 分到的影像有 20% 是 Fog / Dust，而其餘 80% 的表現跟本地驗證一樣（0.5542），那 Fog / Dust 的分數約為：

$$
\frac{0.5193 - 0.8 \times 0.5542}{0.2} \approx 0.38
$$

也就是說，**模型在 Fog / Dust 上可能只有約 0.38**，比看過的天氣低約 0.17。這只是估算，前提是 Public 的天氣比例剛好是 20%，且 seen weather 的表現與本地驗證一致。

![Test predictions](figures/e01/test_predictions.png)

> 上圖：E01 在 test 影像上的預測（每組左邊是原圖，右邊是預測）。前兩列是看過的天氣，後兩列是沒看過的 Fog / Dust。
> - 看過的天氣：結構大致合理，但樹的細類常互相混淆（例如 4050 中 tree-C 佔了大片區域）。
> - **Fog / Dust：被霧遮住的遠景常被判成 sky/bg**，例如 4960 右側的房子、4910 上方的遠處樹木；4910 的房屋被判成 house-B 但輪廓破碎。這是低對比造成「看起來像天空」的典型錯誤，也支持 7.3 的估算。
> - 4700（Fallen，逆光、鏡頭眩光）只預測出 4 類，大部分被判成 tree-A 與 sky/bg，代表極端光照也是弱點。

---

## 8. 發現的問題

### 8.1 模型表現

| # | 問題 | 證據 | 影響 |
| --- | --- | --- | --- |
| P1 | **誤報不存在的類別** | 每張平均 1.28 個；oracle 上限 +0.081 | 目前最大的扣分來源 |
| P2 | **Fog / Dust 的遠景被判成 sky/bg** | test 預測圖；Public LB 比本地低 0.035，估算 Fog / Dust 只有約 0.38 | 影響 20% 的 test |
| P3 | **屋頂、牆面被判成 sky/bg** | roof-D 69%、house-B 26% 被判成 sky/bg；Houses 大類有 12.3% 判成 Sky/bg | class 0 本身包含部分房屋，需要更多 context |
| P4 | **樹的細類被歸到 tree-A** | tree-D 65%、tree-B 21%、conifer 18% 被判成 tree-A | 細類辨識不足 |
| P5 | **細長類別表現差** | fence 0.37、driveway 0.44；fence 10% 判成 ground-misc | 細節與邊界不足 |
| P6 | **後半段輕微 overfitting** | val loss 第 27 個 epoch 最低後回升；train loss 持續下降 | 官方分數仍在上升，影響不大，但 40 epochs 已到上限 |

### 8.2 工程與流程

| # | 問題 | 狀態 |
| --- | --- | --- |
| Q1 | `.csv.gz` 提交被 Kaggle 拒絕 | **已修正**：`submit.py` 改輸出 zip（內含 `submission.csv`），誤用 `.gz` 會直接報錯 |
| Q2 | EMA 在訓練初期讓驗證分數失真（0.0046） | **已修正**：EMA decay 加上 warmup ramp |
| Q3 | RLE 字串超過 Python csv 128 KB 的欄位上限 | **已修正**：放寬 `csv.field_size_limit` |
| Q4 | Kaggle 上的套件版本沒有記錄 | **已修正**：`train.log` 開頭會寫入 python / torch / smp / albumentations / timm / numpy 版本與 GPU 型號 |
| Q5 | 分析程式在 MPS 上卡住（bincount 等運算） | **已修正**：推論在 MPS，後處理全部在 CPU（numpy） |
| Q6 | Kaggle 非串流 log 在執行中拿不到內容 | **已修正**：改用 `kaggle kernels logs -f` 串流監看 |
| Q7 | **T4 每個 epoch 的時間只比 M5 Pro 少約 23%**（128 vs 167 秒 / epoch），GPU 可能在等資料讀取（4 顆 CPU 解碼 PNG） | 撰寫時待改善；之後 `configs/base.yaml` 加入 `data.cache_dir`（解碼後影像的快取） |
| Q8 | **checkpoint 每個 391 MB**（含 optimizer 狀態），下載與保存成本高 | 撰寫時待改善；之後的 `best.pt` 為 82–98 MB |
| Q9 | 第 2 張 T4 閒置 | 待改善 |
| Q10 | 存在性門檻只在同一份驗證集上調，結果偏樂觀 | 已於第 2 版處理：以其他 fold 的 OOF 調整門檻（e02_report.md §3） |

---

## 9. 下一版本的改善

依「預期效益 / 成本」排序。E 編號對應 00_implementation_plan.md §13。

| 優先 | 改善 | 對應問題 | 預期效果 | 對應實驗 |
| --- | --- | --- | --- | --- |
| **1** | **類別層級存在性過濾**：每類各自調面積／機率門檻，用 out-of-fold 預測調整；搭配 presence head（16 類 BCE） | P1、Q10 | 驗證集 +0.03 ~ +0.05（oracle 上限 +0.081） | E41、E44 |
| **2** | **合成霧／沙塵 augmentation**，依 01_dataset.md §8 的對比與色偏校準；加入 Adverse-Val 與 LOWO 評估 | P2 | 主要改善 Fog / Dust（估計目前約 0.38） | E20、E21 |
| 3 | **更強的 encoder 與 context**：EfficientNet / ResNeSt 等有 1/2 特徵的 encoder；SegFormer、UPerNet 當 teacher | P3、P4 | 改善屋頂 vs 背景、樹的細類 | E04、E10–E12 |
| 4 | **Loss**：per-image Lovász（`classes="all"`）、class-balanced CE / OHEM | P1、P4、P5 | 與 per-image metric 一致、加強小類別 | E-L1 ~ E-L6 |
| 5 | **縮短 schedule**：第 30 個 epoch 後幾乎沒有進步，可改為 30 epochs 或加強正則化 | P6 | 省下約 25% 訓練時間 | — |
| 6 | **資料讀取加速**：預先把 PNG 解碼成 uint8 numpy 快取、增加 prefetch | Q7 | 縮短每個 epoch 的時間 | — |
| 7 | **只存權重的 checkpoint**（best 只存 EMA 權重，約 100 MB） | Q8 | 減少 75% 儲存與下載 | — |
| 8 | **兩張 T4 同時跑兩個實驗或兩個 fold** | Q9 | 實驗吞吐量加倍 | — |

**下一版（e02，即第 2 版）的具體計畫**

1. 用 Kaggle 雙 GPU 同時訓練 fold 1–4（各自用目前的 E01 設定），取得 4000 張的 out-of-fold 預測。
2. 用 out-of-fold 預測調整每類的存在性門檻（E41），在 fold 0 上驗證，再套到 test 上提交。這一步不需要重新訓練模型，成本最低、預期效益最大。
3. 同時開始實作合成霧／沙塵（E20），並建立 Adverse-Val 評估。

---

## 10. 重現方式

```bash
# 本機：測試與自我檢查
.venv/bin/python -m pytest -q
.venv/bin/python main.py selfcheck --config configs/e01_unet_r34.yaml

# 打包並在 Kaggle T4 上執行（訓練 → 預測 → 產生 zip 提交檔）
.venv/bin/python scripts/package_kaggle.py --config configs/e01_unet_r34.yaml --fold 0 --tag e01
.venv/bin/kaggle datasets version -p build/kaggle/code -r zip -m "update code"   # 程式有改時
.venv/bin/kaggle kernels push -p build/kaggle/kernel --accelerator NvidiaTeslaT4
.venv/bin/kaggle kernels logs -f peilinchiang/uav-seg-e01-fold0                    # 串流監看
.venv/bin/kaggle kernels output peilinchiang/uav-seg-e01-fold0 -p outputs/kaggle/e01_fold0

# 驗證集事後分析與本文件的圖
.venv/bin/python src/analysis/run_analysis.py --config configs/e01_unet_r34.yaml \
    --ckpt outputs/kaggle/e01_fold0/outputs/e01_unet_r34/fold0/best.pt \
    --test-masks outputs/kaggle/e01_fold0/outputs/e01_unet_r34/fold0/test_masks.zip \
    --out dev/figures/e01

# 提交
.venv/bin/kaggle competitions submit -c 2026-ncku-ee-ml-uav-segmentation -f submissions/e01.zip \
    -m "E01 | U-Net R34 | fold0 CV 0.5542"
```

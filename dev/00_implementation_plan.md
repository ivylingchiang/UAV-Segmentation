# 00 整體實作規劃（Implementation Plan）

> 課程：NCKU EE Machine Learning（SMILE Lab）— Homework 2
> 競賽：[2026 NCKU EE ML UAV Segmentation (Kaggle)](https://www.kaggle.com/competitions/2026-ncku-ee-ml-uav-segmentation/overview)
> 文件建立日期：2026-10-23　｜　最後更新：2026-10-26（加入 e02–e04 結果，§0.3）　｜　截止：**2026-12-13**（Kaggle 23:59:00 / Moodle 23:59:59，不接受遲交）
> 資料來源：`assignment_requirement/HW2.pdf`、`assignment_requirement/submit.py`、`assignment_requirement/sample_submission.csv`

> [!NOTE]
> Kaggle 競賽頁為 **Private competition**。Overview / Data / Evaluation / Rules 的內容已在 2026-10-23 用 Kaggle CLI（`kaggle competitions pages list --content`）取得並整合進本文件。Kaggle 頁面**沒有提供 16 類別的名稱**，要由 EDA 判讀（§4.3）。

---

## 目錄

1. [TL;DR](#0-tldr)
   - [0.1 資料分析後的方向檢討](#01-資料分析後的方向檢討2026-10-24)
   - [0.2 E01 結果後的方向修正](#02-e01-結果後的方向修正2026-10-24)
   - [0.3 E02–E04 結果後的方向修正](#03-e02e04-結果後的方向修正2026-10-26)
2. [作業 Overview](#1-作業-overview)
3. [作業要求與評分](#2-作業要求與評分)
4. [繳交格式](#3-繳交格式)
5. [提供資料狀態](#4-提供資料狀態)
6. [問題分析：難點在哪裡](#5-問題分析難點在哪裡)
7. [Related Work](#6-related-work)
8. [實作目標](#7-實作目標)
9. [系統架構與 Repo 結構](#8-系統架構與-repo-結構)
10. [資料分析與前處理](#9-資料分析與前處理)
11. [模型設計](#10-模型設計)
12. [Loss 與最佳化](#11-loss-與最佳化)
13. [Hard Image 策略與模型蒸餾（重點）](#12-hard-image-策略與模型蒸餾重點)
14. [實驗設計與優化實驗清單](#13-實驗設計與優化實驗清單)
15. [評估與 Error Analysis](#14-評估與-error-analysis)
16. [Leaderboard 與提交策略](#15-leaderboard-與提交策略)
17. [運算環境](#16-運算環境)
18. [時程規劃](#17-時程規劃)
19. [報告對照表](#18-報告對照表report-mapping)
20. [風險與檢查清單](#19-風險與檢查清單)
21. [References](#20-references)

---

## 0. TL;DR


| 項目     | 內容                                                                                                                                                                                                                                                    |
| ---------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 任務     | 16 類 semantic segmentation（mask pixel 值 0–15），影像為 Unreal Engine 合成的 UAV 影像                                                                                                                                                                |
| 資料     | Train 4000 張 image + mask（Normal/Rain/Snow/Fallen）；Test 1000 張（4000.png–4999.png，**另含 Dust/Fog**）                                                                                                                                            |
|          |                                                                                                                                                                                                                                                         |
| 指標     | **Per-image mIoU**（每張圖 16 類都算，GT 與 Pred 皆空的類別 IoU = 1.0），再對所有圖平均；Final = 0.8 × Public + 0.2 × Private（HW2.pdf）                                                                                                              |
| 繳交     | Kaggle CSV（每類一欄 RLE）＋ Moodle `學號_姓名_HW2.zip`（report.pdf / code / fig）                                                                                                                                                                      |
| 核心挑戰 | **Train/Test domain shift**：test 有 20% 是訓練集沒有的 Dust/Fog；mask 有大量 1–4 px 的細節，分數對解析度與邊界非常敏感；樹與房屋被拆成多個細類；類別不平衡                                                                                            |
| 主要策略 | **原解析度 + 高解析度輸出的架構** ＋ **類別層級存在性過濾（OOF 調門檻）** ＋ **per-image Lovász** ＋ **五折平均** ＋ 更長的訓練 ＋ 異質模型 ensemble（0.3 修正：合成霧/沙塵、一致性蒸餾、使用 test 影像的方法都已測試，public 上沒有改善，不列入主線） |
| 目前狀態 | 最佳 public：**S4 0.63026**（EfficientNet-B4 U-Net + Lovász，五折平均 + 存在性過濾）；五折 F0（每個 fold 再微調 10 epochs，平均 +0.007）待提交（§0.3）                                                                                                |
| 里程碑   | M0 有效提交 → M1 超過 public UNet baseline → M2 前 20 → M3 前 10（M0、M1 已達成）                                                                                                                                                                    |

---

## 0.1 資料分析後的方向檢討（2026-10-24）

依 [01_dataset.md](01_dataset.md) 的資料分析，逐項檢查本文件原本的計畫。分成四類：**更確定的方向**、**需要修改的方向**、**新增的機會**、**仍需實驗決定的問題**。下方各章節已依此修改，修改處標註「（0.1 修正）」。

### 0.1.1 更確定的方向（資料支持原計畫）


| 方向                                | 資料證據                                                                                                               | 結論                                                   |
| ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------- |
| 合成霧／沙塵 augmentation           | Test 有 200 張（20%）是 Fog / Dust；兩者對比只剩 0.19 / 0.14，訓練集沒有任何對比低於約 0.2 的影像（01_dataset.md §8） | **必做**，而且有了具體的校準目標（對比、色偏、飽和度） |
| 類別存在性處理                      | 每張平均 4.2 個類別不存在；不存在的類別上只要 1 個 pixel 就扣約 5.4%，跟 50 px 色塊一樣（01_dataset.md §9.1）         | **必做**，優先度比原本估計更高                         |
| LOWO 與分組切分                     | Train 天氣依檔名每 1000 張分段；相鄰 frame 的相關性要間距約 50 才消失（01_dataset.md §3、§7）                        | LOWO 直接用檔名區段；GroupKFold 以 50 張為一組         |
| 不用 vertical flip                  | sky/bg 集中在上方、road 集中在下方（01_dataset.md §5.4）                                                              | 確定                                                   |
| 稀有類別加權                        | car 只佔 0.53% pixel 卻出現在 77% 影像；per-image metric 下每類權重相同（01_dataset.md §5.1）                         | class-balanced loss、rare class sampling 都保留        |
| Clean→Adverse 一致性只能用合成資料 | 不同天氣區段的同一 index 不是同一視角（01_dataset.md §7）                                                             | 確定；E25 的設計不變                                   |
| 不需要 ignore_index；RLE 函式正確   | Mask 值恰好 0–15；RLE round-trip 通過（01_dataset.md §2）                                                            | 確定                                                   |
| Pseudo-label 處理 Fog/Dust 的價值   | 20% 的 test 是沒看過的天氣，合成霧只能近似                                                                             | 價值更高；目前**預定使用**，待助教最終確認（§12.6）   |

### 0.1.2 需要修改的方向


| #  | 原本的計畫                                               | 修改後                                                                                                                                                                        | 資料證據                                                                                                                                                                      | 影響章節                         |
| ---- | ---------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------- |
| 1  | **移除面積 < A_min 的小 connected components**           | **改成只做類別層級的存在性過濾**：整個類別保留或整個刪掉，**不刪除已判定存在類別的小區塊**                                                                                    | GT 本身有 87–98% 的 component 小於 50 px，中位數只有 2 px；刪小區塊會刪掉大量正確的 pixel（01_dataset.md §5.1、§6.1）                                                      | §3.2、§12.5、E41               |
| 2  | 訓練時 random scale [0.5, 2.0] + 512 crop                | **以原解析度 800×600 為主**；縮小只用整數比例，或乾脆不縮小                                                                                                                  | GT 縮到 400×300 再放大只剩 0.832，非整數比例 600×450 更差（0.791）；縮小 mask 會直接丟掉 1–4 px 的碎片，等於製造 label noise（01_dataset.md §9.2）                        | §7.1、§9.3、§9.4、§11.2、E09 |
| 3  | SegFormer-B2 當 **Student / 主力**                       | **主力改為輸出解析度高的架構**（U-Net 類 decoder，有 1/2 甚至全解析度的特徵）；SegFormer / UPerNet（輸出 1/4）改當提供全域 context 的 teacher，或加上高解析度 refinement head | 1/4 輸出等於在 200×150 上決定 label；GT 縮到 200×150 的上限只有 0.738（悲觀估計，見 0.1.4）                                                                                 | §6.1、§6.4、§10.1、E04        |
| 4  | TTA scales {0.75, 1.0, 1.25, 1.5}                        | **改成 {1.0, 1.25, 1.5}（可試 2.0）+ hflip**，不使用縮小                                                                                                                      | 縮小會丟細節；非整數縮小還會讓邊界偏移（01_dataset.md §9.2）                                                                                                                 | §12.5、E40                      |
| 5  | Photometric aug 含 HueSaturationValue、ToGray (p=0.05)   | **色相擾動縮小到約 ±5（OpenCV 0–180 單位）；ToGray 拿掉**，改成「飽和度降到 0.5–0.9 倍」                                                                                   | 樹的 5 個細類平均色相差 2–13，類內標準差約 10（本節下方實驗）；完全去色會移除這個線索。霧／沙塵本來就會降低飽和度（0.36 → 0.23–0.27），所以降飽和度是有意義的 augmentation | §9.3、§9.4、E16                |
| 6  | Rotate ±10°                                            | **降低強度（±5°、p=0.2）或拿掉，用實驗決定**                                                                                                                                | 訓練影像本身已經常有明顯的 roll（縮圖中很多傾斜的地平線）；非 90° 旋轉用 nearest 重取樣 mask 會把 1 px 的電線打斷                                                            | §9.4、E17                       |
| 7  | Hardness score 含「小 component 比例」                   | **改用邊界密度、類別數、細類數量**                                                                                                                                            | 所有影像的小 component 比例都在 87–98%，幾乎沒有鑑別力；邊界密度的範圍大（平均 8.5%，最高 27.5%）（01_dataset.md §6.2）                                                     | §5、§12.2                      |
| 8  | Teacher soft label 以 1/4 解析度快取                     | **用全解析度，改成線上推論 teacher**，或只存 top-2 類別（uint8）                                                                                                              | 1/4 解析度的 soft label 會把碎片抹掉。全解析度 fp16 每張 15.4 MB、4000 張約 61 GB，太大；top-2 uint8 每張約 1.9 MB、共約 7.7 GB                                               | §12.4、§16                     |
| 9  | 「Student 學到更平滑的 soft label」被當成蒸餾的好處      | **平滑不是好處**：KD 溫度用較低的 T（1–2），GT 的 CE / Lovász 權重維持主導                                                                                                  | 3×3 平滑就從 1.0 掉到 0.871（01_dataset.md §9.2）                                                                                                                           | §12.4                           |
| 10 | Boundary label smoothing 列為 optional                   | **不建議**                                                                                                                                                                    | 同上，軟化邊界與 metric 的方向相反                                                                                                                                            | §11.1                           |
| 11 | 預期混淆：tree vs grass、road vs sidewalk、house vs wall | **主要混淆會在同一大類內**：樹 5 類（1/5/7/11/14）、房屋 4 類（4/9/10/15，加上部分屬於 class 0 的房屋），以及 ground-misc 與 road/driveway                                    | 類別依 3D 模型分配，同一大類被拆成多個細類（01_dataset.md §4）                                                                                                               | §14.3                           |
| 12 | M0 用 256–512 解析度                                    | **M0 也用原解析度**                                                                                                                                                           | 同第 2 項；800×600 對 U-Net ResNet34 來說記憶體沒有問題                                                                                                                      | §7.1                            |

### 0.1.3 新增的機會


| 機會                           | 說明                                                                                                                                      | 資料依據                                                                | 實驗           |
| -------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------- | ---------------- |
| **全解析度 refinement head**   | 在任何 1/4 輸出的模型後面接一個淺層 CNN 分支：輸入原圖 + 上採樣後的 logits，在 800×600 上修正邊界與碎片（類似 BiSeNet 的 detail branch） | 碎片與影像 pixel 對齊，原圖有足夠資訊（01_dataset.md §6.1 的 zoom 圖） | E05            |
| **Per-image Lovász loss**     | Lovász-Softmax 用 `per_image=True`、`classes="all"`，讓 loss 的形式跟 per-image metric 一致，同時懲罰不存在類別上的預測                  | Metric 是每張影像各自計算（§3.2）                                      | E-L6           |
| **Presence head 搭配共現關係** | E44 的 16-way presence head 之外，存在性門檻可以參考共現（例如有 tree-D 的影像 83% 也有 roof-D）                                          | 01_dataset.md §5.5                                                     | E44            |
| **Sparse-Val 子集**            | 類別數 ≤ 5 的影像（約 300 張只有 3 類），專門檢查不存在類別的誤報                                                                        | 類別數分佈是雙峰的（01_dataset.md §5.2）                               | 評估用         |
| **大類別層級的混淆分析**       | 把 16 類合併成天空/樹/地面/房屋/其他 5 個大類，分開看「大類錯誤」與「細類錯誤」                                                           | 同 0.1.2 第 11 項                                                       | Error analysis |
| **合理的分數預期**             | GT 只做輕微平滑上限就只剩 0.83–0.87，所以模型的絕對分數不會接近 1；重點是相對排名                                                        | 01_dataset.md §9.2                                                     | —             |

**補充實驗：細類的顏色差異**（Normal 區段每 4 張取 1 張，只計該類 > 500 px 的影像）


| 類別    | 平均色相（OpenCV 0–180） | 平均飽和度 | 平均亮度 |
| --------- | --------------------------- | ------------ | ---------- |
| tree-A  | 28.8 ± 10.1              | 107.7      | 50.8     |
| tree-B  | 39.9 ± 10.1              | 111.9      | 67.4     |
| conifer | 31.2 ± 10.0              | 96.3       | 41.9     |
| tree-C  | 36.9 ± 12.3              | 104.8      | 38.6     |
| tree-D  | 27.0 ± 13.2              | 108.9      | 54.9     |
| hedge   | 53.4 ± 12.0              | 151.9      | 67.2     |

樹的細類之間色相與亮度有差異，但類內變異跟類間差距同一個量級，所以顏色只能部分區分，紋理與形狀才是主要依據。結論是不要用大幅度的色相擾動或去色，但也不需要完全禁止顏色 augmentation。

### 0.1.4 仍需實驗決定的問題


| 問題                              | 為什麼還不確定                                                                                                  | 怎麼決定                                                                       |
| ----------------------------------- | ----------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| 1/4 輸出的架構實際會損失多少      | 01_dataset.md §9.2 是用 nearest 放大 **label** 的悲觀估計；模型實際上是 bilinear 放大 **logits**，損失會小一些 | E04：同一個 encoder 比較 1/4 輸出、1/2 輸出、全解析度 refinement               |
| 要不要做縮小的 scale augmentation | 縮小會丟碎片，但可能幫助遠景與不同飛行高度                                                                      | E09：scale 範圍 [1.0, 2.0] vs [0.5, 2.0] vs 只用原尺寸 crop                    |
| Rotation augmentation 的利弊      | 訓練資料本身就有 roll；旋轉會打斷細線                                                                           | E17：無旋轉 / ±5° / ±10°                                                   |
| 合成霧與真實 Fog / Dust 有多接近  | 只能比對整體色彩統計，看不到 test 的 GT                                                                         | 比對合成後的色彩統計是否落在 01_dataset.md §8 的範圍，再以 Public LB 驗證方向 |

### 0.1.5 調整後的優先順序

1. **原解析度訓練 + 高解析度輸出的架構**（影響所有後續實驗，最先確定）
2. **類別層級的存在性過濾 + presence head**（成本低、效益明確）
3. **校準過的合成霧／沙塵 + LOWO / Adverse-Val 評估**（處理 20% 的 test）
4. 損失函數（per-image Lovász、OHEM、class-balanced）
5. 強 encoder / teacher ensemble 與蒸餾
6. TTA（只用放大與翻轉）
7. Pseudo-label / TENT（預定使用，待助教最終確認；保留不使用 test 影像的版本作為備案）

---

## 0.2 E01 結果後的方向修正（2026-10-24）

依 [e01_report.md](e01_report.md) 的結果（fold 0 驗證 0.5542、Public LB 0.51930），修正本文件的規劃。下方各章節修改處標註「（0.2 修正）」。

### 0.2.1 實際進度


| 規劃                                               | 實際                                                                       |
| ---------------------------------------------------- | ---------------------------------------------------------------------------- |
| 第 1 週（10/25–10/31）完成 E00 / E01 與第一次提交 | **10/24 一天完成**，進度提前約一週                                         |
| 第 2 週（11/1–11/7）決定解析度與架構、存在性過濾  | 提前到 **10/25–10/31**，見 [e02_implementation.md](e02_implementation.md) |

### 0.2.2 修正項目


| #  | 原本的規劃                              | 修正後                                                                                               | E01 證據                                                                                                          |
| ---- | ----------------------------------------- | ------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------- |
| 1  | 存在性過濾排在第 2 優先，與架構決定並列 | **升為第 1 優先**，而且第一步不需要重新訓練模型：用 E01 在 fold 1–4 的 out-of-fold 預測調整每類門檻 | 每張影像平均誤報 1.28 個類別；oracle 上限 +0.081，簡單面積過濾 +0.052                                             |
| 2  | 存在性門檻在驗證集上搜尋                | **必須用 out-of-fold 預測調整**，再到 fold 0 驗證，避免高估                                          | 在同一份驗證集上調的 +0.052 偏樂觀                                                                                |
| 3  | 存在性門檻可以全部類別共用              | **每類各自設定**                                                                                     | 誤報率差異很大：fence 57%、conifer 55% vs car 13%、roof-D 10%；tree-C、conifer、house-C、tree-D 四類佔 61% 的誤報 |
| 4  | Hardness score 以邊界密度為主           | **降低邊界密度的權重**，改以 baseline 的 per-image 分數與存在性錯誤數為主                            | 分數與邊界密度只有弱相關（r = −0.17）                                                                            |
| 5  | 預期主要錯誤是同大類內的細類混淆        | **跨大類錯誤更多（57%）**，最大宗是 Houses → Sky/bg（12.3%）與 Objects → Ground                    | 大類別 confusion matrix                                                                                           |
| 6  | 預設訓練 40 epochs                      | **改為 30 epochs**                                                                                   | val loss 第 27 個 epoch 最低；官方分數第 30 個 epoch 之後只再增加 0.0036                                          |
| 7  | smp 的 `LovaszLoss` 可以直接用          | **要自己包一層，改用 `classes="all"`**                                                               | smp 固定 `classes="present"`，不會懲罰不存在類別的預測                                                            |
| 8  | 單 GPU、直接讀 PNG                      | **預先把資料解碼成 numpy memmap 快取；兩張 T4 各跑一個實驗**                                         | T4 只比 M5 Pro 快約 25%，GPU 在等資料；第 2 張 T4 閒置                                                            |
| 9  | checkpoint 存完整訓練狀態               | **best 只存 EMA 權重**（約 100 MB），last 保留完整狀態以便續訓                                       | 每個 checkpoint 391 MB                                                                                            |
| 10 | 提交 `.csv`                             | **提交 zip（內含 `submission.csv`）**                                                                | CSV 約 260 MB；`.csv.gz` 被 Kaggle 拒絕                                                                           |
| 11 | Fog / Dust 影響未量化                   | **合成霧／沙塵仍排第 3 週，但優先度提高**；第 2 週先建立 Adverse-Val 評估                            | Public LB 比本地低 0.035；粗估 Fog / Dust 只有約 0.38；test 圖中遠景常被判成 sky/bg                               |

### 0.2.3 修正後的近期順序

1. **E41**：E01 在 fold 1–4 訓練 → out-of-fold 預測 → 每類存在性門檻 → 提交「E01 + 後處理」（不需要新模型）
2. **v2 模型**：presence head（E44）、per-image Lovász（E-L6）、encoder 升級（E07），全部以 30 epochs 的 E06 為對照
3. **合成霧／沙塵與 Adverse-Val、LOWO**（第 3 週）
4. 之後依 0.1.5 的順序繼續

---

## 0.3 E02–E04 結果後的方向修正（2026-10-26）

依 [e02_report.md](e02_report.md)、[e03_report.md](e03_report.md)、[e04_report.md](e04_report.md) 與 [02_experiment_log.md](02_experiment_log.md) 的結果，修正本文件的規劃。下方各章節修改處標註「（0.3 修正）」。

### 0.3.1 實際進度


| 規劃                                                     | 實際                                                                                                                          |
| ---------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| v2：存在性過濾 + 模型改進（10/25–10/31）                | **10/24 完成**。E41（E01 + 過濾）+0.0566；E08 = EfficientNet-B4 U-Net + per-image Lovász（30 epochs）五折，S4 public 0.63026 |
| 合成霧／沙塵 + LOWO（原排 11/10 起）                     | **10/25 完成**（第 3 版，E20a–c、E25、E40）；LOWO 未做                                                                       |
| Pseudo-label / FDA（原 Phase E，待助教確認）             | **10/25 確認可以使用 test 影像**（不含人工標註）；10/26 完成第 4 版 fold 0（F0、E21、E27、E42，S6–S9）                       |
| 五折 F0（第 4 版第二輪）                                 | 10/26 訓練完成，門檻重調與提交未完成                                                                                          |
| 強 teacher（SegFormer-B5、UPerNet）、蒸餾（原 11/01 起） | **尚未開始**                                                                                                                  |
| LaTeX 報告                                               | `report/` 已建立，內容待補                                                                                                    |

### 0.3.2 目前的分數


| 提交   | 內容                          | 本地 fold 0（過濾後） | Public           |
| -------- | ------------------------------- | ----------------------- | ------------------ |
| S1     | E01（U-Net R34、CE、40 ep）   | 0.5542（未過濾）      | 0.51930          |
| S2     | E01 + 存在性過濾              | 0.6108                | 0.58017          |
| S3     | E08a fold 0 + E08a 門檻       | 0.6442                | 0.61593          |
| **S4** | **E08a 五折平均 + E08a 門檻** | —                    | **0.63026**      |
| S5     | E20c（合成霧／沙塵）fold 0    | 0.6382                | 0.61272          |
| S6     | F0（E08a + 10 epochs）fold 0  | 0.6515                | 0.62132          |
| S7–S9 | E21 / E27 / E42 fold 0        | 0.6503–0.6517        | 0.61986–0.62091 |

完整紀錄見 02_experiment_log.md §2（提交總覽）與 `submissions/log.csv`。

### 0.3.3 已驗證的結論


| 改動                                                         | 結果                                                  | 結論                                       |
| -------------------------------------------------------------- | ------------------------------------------------------- | -------------------------------------------- |
| 類別層級存在性過濾（每類門檻，fold 1–4 OOF 調整）           | E01 +0.0566；E08a +0.012（模型誤報越少，效益越小）    | **保留**；每個新模型都要用自己的 OOF 重調  |
| Per-image Lovász（`classes="all"`）                         | 原始 +0.058；與過濾的效益大部分重疊                   | **保留**                                   |
| EfficientNet-B4 encoder                                      | 原始 +0.020、過濾後 +0.025（與過濾可疊加）            | **保留**；與 Lovász 組合為 E08a（+0.088） |
| 五折平均                                                     | S4 比 S3（單一 fold）public +0.0143                   | **保留**                                   |
| 延長訓練（30 → 30 + 10 epochs 微調，F0）                    | 五個 fold 都 +0.0068 ~ +0.0075；public +0.0054        | **保留**；30 epochs 尚未收斂               |
| Presence head（E44）                                         | +0.008，與 seed 雜訊（約 0.005）同量級；過濾後 +0.003 | 不採用                                     |
| 合成霧／沙塵從頭訓練（E20a–c）                              | 合成驗證集 +0.056，clean −0.006，**public −0.0032** | 不採用                                     |
| Clean→Adverse 一致性（E25，KL 權重 1.0）                    | 所有條件都低於 E20c                                   | 不採用（只測過一個權重）                   |
| hflip TTA（E40，沿用門檻）                                   | +0.003，小於 seed 雜訊                                | 待以 TTA 後的 OOF 重調門檻再評估           |
| 課程式劣化微調：合成（E21）、FDA（E27）、pseudo-label（E42） | Clean 與 F0 相同；public 比 F0 低 0.0004–0.0015      | 不採用；fold 0 的結果不支持擴展到五折      |

### 0.3.4 修正項目


| # | 原本的規劃                                                    | 修正後                                                                                                     | 證據                                                                                                                 |
| --- | --------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------- |
| 1 | 選模以本地 CV（Full + Adverse + LOWO）為主（§15）            | **選模以 fold 0 clean（過濾後）為主**；Fog / Dust 的效果只能以「與既有提交只差一個變因」的 public 比較判斷 | 合成驗證集兩次與 public 方向不一致：E20c +0.056 但 public −0.0032；E27 +0.023 但 public 四者最低                    |
| 2 | 合成霧／沙塵為「必做」（§0.1.1、§12.1）                     | **不放入最終模型**；程式與結果保留，作為報告中的 negative result                                           | 同上；從頭混合訓練使 clean 下降 0.006–0.018，而 seen weather 佔 test 的 80%                                         |
| 3 | Clean→Adverse 一致性蒸餾為 Hard Image 策略的重點（§12.3）   | **降為低優先**                                                                                             | E25 所有條件都下降                                                                                                   |
| 4 | Pseudo-label / TENT「預定使用，待助教確認」（§12.5、§12.6） | 已確認可以使用；**E42 在 fold 0 無效**，第二輪自我訓練與 TENT（E43）列為低優先                             | S9 public 比 F0 低 0.0005                                                                                            |
| 5 | 預設 30 epochs（0.2 修正第 6 項）                             | **新模型以 40 epochs（或 30 + 10 微調）規劃**                                                              | F0 在五個 fold 上都 +0.007；E08a 第 25 → 30 epoch 仍在增加                                                          |
| 6 | 單次實驗的差距即可判斷                                        | **差距 < 0.01 視為無法判斷**，需要多個 fold 或 public 的單一變因比較                                       | 同設定換 seed 差 0.005（E06-s7）；fold 之間差到 0.08                                                                 |
| 7 | Fog / Dust 是主要改善方向（§5、§12）                        | **剩餘時間優先投入 seen weather 也會受益的改動**（更強或異質的模型、ensemble、訓練長度、門檻）             | Fog / Dust 只佔 public 的約 20%，0.01 以下的改善無法由 public 分辨；三版 Fog / Dust 方法都沒有在 public 上超過對照組 |
| 8 | 每個新模型直接沿用既有門檻                                    | **用自己的 OOF 重調**；teacher 或 TTA 改變機率分佈時也要重調                                               | E08a 的門檻比 E01 寬鬆很多（多數類別 25 px vs 100–400 px）                                                          |

### 0.3.5 剩餘時間的順序（10/27–12/13）

1. **五折 F0 提交**：以 F0 fold 1–4 的 OOF 重調存在性門檻，五折平均後與 S4（0.63026）比較。不使用 test 影像，可作為最終提交的備案。
2. **hflip TTA + 重調門檻**：成本低，需要 fold 1–4 的 TTA OOF。
3. **第二種模型，用於 ensemble**：高解析度輸出的 U-Net 類模型換另一種 encoder，或 SegFormer / UPerNet（E10–E12）加上高解析度輸出；40 epochs、Lovász、自己的門檻。先在 fold 0 與 E08a 比較，再決定是否訓練五折並與 E08 / F0 做 ensemble（E30）。
4. **蒸餾（E31–E35）**：視第 3 項結果；作業沒有限制推論時間，若 ensemble 已可直接用於推論，蒸餾主要作為報告中的比較。
5. **LaTeX 報告**：寫入 v2–v4 的結果（含 negative results），並揭露 test 影像的使用方式（E27、E42 用到；最終提交若不用則註明）。
6. 最終提交在 12/11 前決定，12/12 前完成。

---

## 1. 作業 Overview

**Semantic Segmentation**：和 image classification 不同，模型要對**每個 pixel** 預測一個類別標籤，才能理解整個場景。

**競賽內容**（HW2.pdf p.2–5）：

- 資料集是用 **Unreal Engine** 產生的**合成 UAV（無人機）影像**，模擬城市與自然環境。
- 每張影像配一張 **grayscale segmentation mask**，pixel 值 **0–15 → 16 個 semantic classes**，內容包含 trees、roads、houses、vehicles、sky 等常見戶外物件。
- 目標：訓練一個模型，為**沒看過的影像**產生準確的 mask。
- Kaggle 標籤：`Custom Metric`，Community Prediction Competition（Private）。

```mermaid
flowchart LR
    A["Test folder<br/>4000.png ... 4999.png"] --> B["Python program<br/>(Segmentation model)"]
    B --> C["Predicted masks<br/>H x W, values 0-15"]
    C --> D["RLE encode per class<br/>(submit.py)"]
    D --> E["submission.csv<br/>1000 rows + header"]
    E --> F["Kaggle<br/>mIoU score"]
```

> **觀察（推測）**：範例圖（街道、四旋翼、電線桿）加上天氣種類 Rain / Snow / *Fallen* / Dust / Fog，剛好對應 [Microsoft AirSim](https://github.com/microsoft/AirSim)（基於 Unreal Engine）的 `WeatherParameter`：`Rain, Snow, MapleLeaf, Dust, Fog`（另有 Roadwetness / RoadSnow / RoadLeaf）。所以 **"Fallen" 很可能是落葉（MapleLeaf）**，場景很可能是 AirSim Neighborhood 環境，mask 則來自 AirSim segmentation camera 重新編碼成 0–15。這個推論的意義：
>
> 1. Dust/Fog 是 **Unreal 渲染出的全域大氣效果**（對比降低、偏色、遠景被遮蔽），可以用 atmospheric scattering model 近似合成（見 §9.4）。
> 2. 合成資料的 label **沒有人工標註雜訊**，但會有極細的物件（電線、樹葉縫隙），對 boundary 精度很敏感。

---

## 2. 作業要求與評分

### 2.1 總分組成


| 項目                | 比重    |
| --------------------- | --------- |
| Report              | **50%** |
| Code Implementation | **30%** |
| Leaderboard Ranking | **20%** |

### 2.2 Report（50%）細項


| 大項                                | 子項                                | 比重 | 需要寫什麼                                                                               |
| ------------------------------------- | ------------------------------------- | ------ | ------------------------------------------------------------------------------------------ |
| Data Analysis & Preprocessing (15%) | Dataset Exploration                 | 5%   | 資料結構（train/test split、各類別影像數）、**資料視覺化**（class distribution、範例圖） |
|                                     | Image Preprocessing & Augmentation  | 10%  | 前處理方式（resize、normalization、grayscale conversion…）、data augmentation 方法      |
| Model Selection & Training (20%)    | Model Architecture                  | 10%  | 選了哪個模型、為什麼選；架構細節（層數、activation、optimizer）                          |
|                                     | Loss Function & Optimization        | 5%   | 為什麼選這個 loss（例如 cross-entropy）；optimizer 與 learning rate schedule             |
|                                     | Training Process & Hyperparameters  | 5%   | batch size、epoch 數、validation split；防止 overfitting 的方法（dropout、BN…）         |
| Experiment & Results (15%)          | Comparison of Different Approaches  | 10%  | 多個模型的效能比較；所選模型的優缺點                                                     |
|                                     | Error Analysis & Model Improvements | 5%   | 常見誤判類別與改善方式；可能的改進（pretrained model、調參…）                           |

### 2.3 Code Implementation（30%）


| 子項                         | 比重 | 要求                                                                                                                                           |
| ------------------------------ | ------ | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| Code Quality & Documentation | 15%  | **Well-structured & modular**（前處理 / 訓練 / 評估分開）、每個主要步驟要有 comment、要有清楚的 **main script 或 Jupyter Notebook**            |
| Code Execution Process       | 15%  | 必須附上**訓練與評估輸出的 log 或截圖**；執行時要**產生圖表**（loss curve、accuracy/mIoU curve）；最終模型要**輸出預測並產生 Kaggle 格式 CSV** |

### 2.4 Leaderboard Ranking（20 分，累加制）


| 條件                             | 分數 |
| ---------------------------------- | ------ |
| 沒有有效提交                     | 0    |
| 有效提交                         | +5   |
| 超過 **public baseline（UNet）** | +5   |
| 學生前 20 名                     | +5   |
| 學生前 10 名                     | +5   |

- 評分依據：**segmentation mIoU**。
- Final Score = **0.8 × public + 0.2 × private**（HW2.pdf）。注意：Kaggle Rules §8 寫的是 "Final grades will be based on the **private** leaderboard score"，兩邊說法不一致，以課堂公告為準；不論哪個版本，都**不能只針對 Public LB 調參**。
- Public LB 用約 80% test（800 rows），Private LB 用 20%（200 rows），Private 結果於 **2026/12/14 00:00** 公布。
- **Team name 要設成學號**。

---

## 3. 繳交格式

### 3.1 Kaggle Submission CSV

- 檔案：CSV（或 Parquet），**1000 rows ＋ header**，可上傳 zip/gz/7z/tar 壓縮檔。
- 每日上限：**5 次**（截圖顯示 "You have 5 submissions remaining today"）。
- 也可以用 CLI：`kaggle competitions submit -c 2026-ncku-ee-ml-uav-segmentation -f submission.csv -m "msg"`。

欄位：

```
img,class_0,class_1,...,class_15
4000.png,<RLE or none>,<RLE or none>,...
```

**RLE 編碼規則**（以官方 `submit.py` 為準，**務必直接沿用**）：

```python
def rle_encode(mask):
    pixels = mask.flatten(order='F')                    # column-major（Fortran order）！
    pixels = np.concatenate([[0], pixels, [0]])         # padding
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1   # 1-indexed 起點
    runs[1::2] -= runs[:-1:2]                           # 轉成 (start, length) 配對
    return ' '.join(str(x) for x in runs)
```


| 細節         | 說明                                                                                                                    |
| -------------- | ------------------------------------------------------------------------------------------------------------------------- |
| Flatten 順序 | **`order='F'`（column-major）**，先往下再往右。用 row-major 會讓整份提交分數接近 0                                      |
| Index        | 1-based start，格式 `start length start length ...`                                                                     |
| 缺席類別     | Kaggle Evaluation 頁明確規定：**寫 `"none"`**（`sample_submission.csv` 裡的空字串只是占位，不要照抄）                   |
| Mask 解析度  | 必須是**原始 test 影像尺寸**；inference 若有 resize，**一定要 resize 回原尺寸**（logits 用 bilinear 插值後再取 argmax） |
| 檔名         | `img` 欄是 `4000.png` 這種完整檔名，依檔名排序                                                                          |

> [!IMPORTANT]
> 實作時要寫 **`rle_decode` 並做 round-trip 單元測試**（encode → decode → 跟原 mask 比對），也要用 train mask 自己編碼後跑本地 mIoU，確認格式完全正確後才提交。

### 3.2 mIoU 定義

$$
\text{IoU}_c = \frac{|P_c \cap G_c|}{|P_c \cup G_c|},\qquad
\text{mIoU} = \frac{1}{|\mathcal{C}|}\sum_{c\in\mathcal{C}} \text{IoU}_c

$$

**官方定義**（Kaggle Evaluation + Rules §4）：

- $\text{IoU} = \frac{TP}{TP+FP+FN}$，"The final score is the mean IoU **across all classes and images**."
- 比對時用 RLE decode 還原 GT 和 Pred。
- **「GT 和 Pred 都沒有該類別的 pixel 時，IoU 記為 1.0」**。

所以分數是 **image-level**：每張圖的 16 個類別都要算 IoU，再對類別和影像平均（等價於 $\frac{1}{N\cdot 16}\sum_{n}\sum_{c}\text{IoU}_{n,c}$）：

$$
\text{Score} = \frac{1}{N}\sum_{n=1}^{N}\frac{1}{16}\sum_{c=0}^{15}
\begin{cases}
1.0 & \text{if } |G_{n,c}| = |P_{n,c}| = 0\\[2pt]
\dfrac{|P_{n,c}\cap G_{n,c}|}{|P_{n,c}\cup G_{n,c}|} & \text{otherwise}
\end{cases}

$$

**這個定義對策略的影響（很重要）**：


| 情況                               | 該類別的 IoU            | 對該張圖的影響                 |
| ------------------------------------ | ------------------------- | -------------------------------- |
| GT 沒有、Pred 也沒有               | **1.0**                 | 免費拿分                       |
| GT 沒有、Pred 有**任何一個 pixel** | **0.0**                 | 直接扣 1/16 ≈ **6.25%**       |
| GT 有、Pred 完全沒預測到           | 0.0                     | 扣 1/16                        |
| GT 很小（例如 50 px 的遠處車輛）   | 少幾個 pixel 就大幅下降 | 小物件的權重和大類別**一樣重** |

→ 推論出來的策略：

1. **類別存在性判斷（presence）是第一優先**：在 GT 不存在的類別上預測出零星雜點，代價跟整類全錯一樣。做法是 **image-level 存在性過濾**：該類的總面積 < A_c、最大機率 < τ_c 或 presence head 機率 < p_c 時，整類清掉（pixel 改給第二高的類別）。門檻在 OOF validation 上用**官方 metric** 逐類搜尋。**不要刪除已判定存在類別的小 connected component**：GT 本身有 87–98% 的 component 小於 50 px（0.1 修正）。
2. **小物件的分數比 dataset-level mIoU 重要很多**，高解析度推論和邊界品質直接影響分數。
3. 可以加一個 **auxiliary multi-label classification head**（預測 16 類是否存在，BCE loss）輔助存在性判斷，列入實驗 E44。
4. 本地評估器要**完全照官方定義實作**（`official_score()`），同時保留 dataset-level mIoU 當作參考診斷指標。

### 3.3 Moodle 繳交

```
學號_姓名_HW2.zip
├── report.pdf
├── code/          # Python scripts / Jupyter Notebook / .py
└── fig/           # Execution logs / screenshots
```

- **格式不符扣 10 分**。
- Moodle：2026/12/13 23:59:59；Kaggle：2026/12/13 **23:59:00**（比 Moodle 早一分鐘）。**不接受遲交**。

---

## 4. 提供資料狀態

### 4.1 官方資料集（Kaggle `UAV_dataset`，3.78 GB，9000 files）

```
UAV_dataset/
├── train/
│   ├── imgs/      # 4,000 RGB training images
│   └── masks/     # 4,000 grayscale masks, pixel value 0–15
└── test/
    └── imgs/      # 1,000 RGB images, 4000.png – 4999.png (no masks)
```

（Kaggle Data 頁原文；本機下載到 `datasets/UAV_dataset/`）


| Split      | 數量                     | 天氣                                           | 有 label |
| ------------ | -------------------------- | ------------------------------------------------ | ---------- |
| Train      | 4000 images + 4000 masks | Normal / Rain / Snow / Fallen                  | 有       |
| Test       | 1000 images              | Normal / Rain / Snow / Fallen / **Dust / Fog** | 無       |
| Public LB  | ~800 of test             | —                                             | —       |
| Private LB | ~200 of test             | —                                             | —       |

所有影像（train image、train mask、test image）都是 **800×600**；image 為 RGB PNG，mask 為單通道（`L` mode）PNG。詳細驗證結果見 §4.3。

### 4.2 Repo 狀態（2026-10-23 建立時）

> 0.3 修正（2026-10-26）：下表是專案開始時的狀態。目前 repo 已有完整的程式：`main.py`（train / eval / predict / submit / oof / adverse-val / select-degraded / pseudo-label 等子命令）、`src/`（data、models、losses、engine、postprocess、analysis、eda、utils）、`configs/`（各實驗與 `presence/`、`weather/`、`v4/`）、`tests/`、`scripts/package_kaggle.py`、`kaggle/run_experiment.py`、`submissions/`（S1–S9 與 `log.csv`）、`report/`（LaTeX）。各版本的程式變更見 `eNN_implementation.md` 與 02_experiment_log.md §4。


| 路徑                                           | 狀態                                                                                                                                               |
| ------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| `assignment_requirement/HW2.pdf`               | 已有：作業說明（16 頁）                                                                                                                            |
| `assignment_requirement/submit.py`             | 已有：官方 mask→CSV 轉換範例                                                                                                                      |
| `assignment_requirement/sample_submission.csv` | 已有：1000 rows，所有類別欄位都是空字串（僅占位，提交時缺席類別要寫 `"none"`）                                                                     |
| `datasets/UAV_dataset/`                        | 已下載並解壓（zip 3,777,824,953 bytes，`unzip -t` 無錯誤；zip 保留在 `datasets/`）                                                                 |
| `dev/`                                         | 本文件                                                                                                                                             |
| Python env                                     | `.venv/`（uv 建立，Python 3.11），已安裝 Kaggle CLI 2.2.5，token 在 `~/.kaggle/access_token`；PyTorch 尚未安裝；機器為 Apple M5 Pro / 48 GB（MPS） |

### 4.3 資料驗證結果（2026-10-24）

**基本檢查**


| 項目             | 結果                                                                                     |
| ------------------ | ------------------------------------------------------------------------------------------ |
| 張數             | train/imgs 4000、train/masks 4000、test/imgs 1000，沒有其他檔案                          |
| 檔名             | train `0.png`–`3999.png`；test `4000.png`–`4999.png`；train image 與 mask 檔名完全一致 |
| 解析度           | 全部 800×600（寬×高），image 與 mask 尺寸逐張比對無不一致                              |
| 格式             | image 為 RGB；mask 為 8-bit 單通道                                                       |
| Mask 值          | 恰好是 0–15，**沒有 ignore / void label**                                               |
| 每張影像的類別數 | 最少 2、平均 11.78、最多 16                                                              |

**類別統計（train）**：類別 ID 正好依 pixel 佔比由大到小排列。


| ID | Pixel % | 出現在幾 % 影像 | ID | Pixel % | 出現在幾 % 影像 |
| ---- | --------- | ----------------- | ---- | --------- | ----------------- |
| 0  | 32.98   | 100.0           | 8  | 1.60    | 80.3            |
| 1  | 23.88   | 100.0           | 9  | 1.06    | 63.8            |
| 2  | 13.21   | 84.2            | 10 | 1.03    | 51.0            |
| 3  | 8.78    | 99.5            | 11 | 0.82    | 49.2            |
| 4  | 4.77    | 86.9            | 12 | 0.59    | 72.0            |
| 5  | 4.61    | 82.6            | 13 | 0.53    | 77.1            |
| 6  | 3.22    | 89.7            | 14 | 0.48    | 35.8            |
| 7  | 2.00    | 60.3            | 15 | 0.45    | 45.2            |

對策略的影響：

- 類別 10–15 的 pixel 都不到 1.1%，卻有 35–77% 的影像含有它們；在 §3.2 的 per-image metric 下，這些小類別的權重跟 class 0 一樣。
- 每張影像平均有 16 − 11.78 ≈ **4.2 個類別不存在**，約佔所有 (影像, 類別) 組合的 26%。只要這些類別不預測出任何 pixel，就能拿到 IoU = 1.0，所以存在性後處理（E41、E44）很重要。

**Train 的天氣依檔名區段排列**（由縮圖目視確認，亮度與飽和度統計也吻合）：


| 檔名區段   | 天氣   | 外觀特徵                                     |
| ------------ | -------- | ---------------------------------------------- |
| 0–999     | Normal | 晴天，暖色天空                               |
| 1000–1999 | Rain   | 路面濕、有積水與反光                         |
| 2000–2999 | Snow   | 地面與樹木積雪，整體較亮、飽和度較低         |
| 3000–3999 | Fallen | 空中有飄落的葉片（對應 AirSim 的 MapleLeaf） |

**Test 的天氣也是依區段排列**：


| 檔名區段       | 天氣                                                        | 依據                                     |
| ---------------- | ------------------------------------------------------------- | ------------------------------------------ |
| 4000–4799     | Normal / Rain / Snow / Fallen（推測各約 200 張，依序排列）  | 縮圖目視                                 |
| **4800–4899** | **Fog**：偏藍紫色的霧，常有體積光（god rays），**不是白霧** | 對比 0.17–0.20，blue−red +0.04 ~ +0.06 |
| **4900–4999** | **Dust**：很濃的紅褐色沙塵，遠景幾乎完全被遮住              | 對比約 0.145，blue−red 約 −0.10        |

（其他區段的對比約 0.28–0.35。對比 = 縮小到 80×60 後 RGB 值的標準差。）

所以 **test 有 200 張（20%）是沒看過的天氣**。Public / Private 若是隨機切分，兩邊應該各有約 20% 是 Fog / Dust。

**連續 frame**：相鄰檔名（i 與 i+1）的 mask 逐 pixel 一致率中位數為 0.47，隨機配對只有 0.27，代表影像是沿飛行軌跡連續取樣的，切驗證集時必須以連續區段分組（§9.2）。另外，不同天氣區段中同一個 index（i 與 i+1000）的 mask 一致率是 0.26–0.30，跟隨機配對差不多，所以**各天氣不是同一組視角的成對資料**（只有每段開頭幾張起始畫面相同），無法直接拿來做 clean/adverse 成對訓練。

**類別名稱與完整的資料分析**（含 16 類判讀、mask 碎片特性、metric 實驗）見 [01_dataset.md](01_dataset.md)。

---

## 5. 問題分析：難點在哪裡

```mermaid
mindmap
  root(("UAV Seg<br/>Challenges"))
    Domain shift
      Unseen weather in test: Dust, Fog
      Contrast loss and color cast
      Distant objects occluded
    Fine structures
      Power lines, poles
      Tree foliage gaps
      Thin boundaries
    Class imbalance
      Road, sky, tree dominate
      Small vehicles, signs rare
    Hard masks
      Many classes per image
      High boundary density
      Small connected components
    Weather artifacts
      Rain streaks, snow particles
      Snow-covered ground looks like other classes
      Fallen leaves on road
```

**對「較難 test 圖片（mask 複雜度高）」的具體定義**：


| 類型               | 來源                     | 為何難                                      | 如何在 val 上模擬                                              |
| -------------------- | -------------------------- | --------------------------------------------- | ---------------------------------------------------------------- |
| H1. Unseen weather | Test 的 Dust / Fog       | Train 完全沒看過 → **out-of-distribution** | 在 val 上合成 Fog/Dust（severity 1–5）；Leave-One-Weather-Out |
| H2. 重度劣化       | 大雨、大雪、濃霧         | 對比度/紋理被破壞                           | 依 severity 分層評估                                           |
| H3. 高複雜度 mask  | 類別多、邊界密、細物件多 | 邊界誤差在 IoU 裡被放大                     | 依 hardness score 挑出 Hard-Val 子集                           |
| H4. 稀有類別       | 小物件、少見物件         | 訓練樣本少，容易被大類吃掉                  | Per-class IoU、rare-class 子集                                 |

**Hardness score**（每張 val/train 影像，只用 GT mask 計算）：

$$
h(x) = w_1\cdot\frac{N_{\text{classes}}}{16} + w_2\cdot\frac{|\partial M|}{HW} + w_3\cdot\frac{N_{\text{fine}}}{9} + w_4\cdot(1-\text{mIoU}_{\text{baseline}}(x))

$$

- $|\partial M|$：boundary pixel 數（相鄰 pixel label 不同）；train 平均 8.5%、第 80 百分位 11.3%
- $N_{\text{fine}}$：影像中出現的樹與房屋細類數量（樹 1/5/7/11/14、房屋 4/9/10/15，共 9 類）
- 最後一項是 model-based：用第一版 baseline 的 per-image mIoU
- 原本的「小 component 比例」已移除：所有影像都在 87–98%，沒有鑑別力（0.1 修正）

另外建立 **Sparse-Val**：類別數 ≤ 5 的影像，用來檢查不存在類別的誤報（0.1 修正）。

> 0.2 修正：E01 的 per-image 分數與邊界密度只有弱相關（r = −0.17），所以 $w_2$ 要調低；$w_4$（baseline per-image 分數）改為主要項，並新增「baseline 在該影像的存在性錯誤數（誤報 + 漏報）」一項。E01 per-image 分數的第 10 百分位是 0.37，可作為 Hard-Val 的參考門檻。

取 $h$ 前 20% 作為 **Hard-Val**，所有實驗都同時回報 `Full-Val / Hard-Val / Adverse-Val` 三個數字。

---

## 6. Related Work

### 6.1 總覽表


| 類別                    | 方法                      | 年份/會議         | Paper                                                                                                      | Code                                                                                                                                                  | 在本作業的角色                                                                      |
| ------------------------- | --------------------------- | ------------------- | ------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| CNN Encoder-Decoder     | **U-Net**                 | MICCAI 2015       | [arXiv:1505.04597](https://arxiv.org/abs/1505.04597)                                                       | [segmentation_models.pytorch](https://github.com/qubvel-org/segmentation_models.pytorch)                                                              | **Public baseline** 重現                                                            |
| CNN + ASPP              | **DeepLabV3+**            | ECCV 2018         | [arXiv:1802.02611](https://arxiv.org/abs/1802.02611)                                                       | [VainF/DeepLabV3Plus-Pytorch](https://github.com/VainF/DeepLabV3Plus-Pytorch)、smp                                                                    | 強 CNN 對照組                                                                       |
| High-res CNN            | **HRNet / HRNet-OCR**     | TPAMI 2020        | [arXiv:1908.07919](https://arxiv.org/abs/1908.07919)                                                       | [HRNet-Semantic-Segmentation](https://github.com/HRNet/HRNet-Semantic-Segmentation)                                                                   | 細物件（電線）選項                                                                  |
| Transformer             | **SegFormer**             | NeurIPS 2021      | [arXiv:2105.15203](https://arxiv.org/abs/2105.15203)                                                       | [NVlabs/SegFormer](https://github.com/NVlabs/SegFormer)、[HF](https://huggingface.co/docs/transformers/model_doc/segformer)                           | Context teacher / encoder（對 corruption 很 robust，但輸出只有 1/4 解析度，見 0.1） |
| Unified decoder         | **UPerNet**               | ECCV 2018         | [arXiv:1807.10221](https://arxiv.org/abs/1807.10221)                                                       | [mmsegmentation](https://github.com/open-mmlab/mmsegmentation)、[HF UperNet](https://huggingface.co/docs/transformers/model_doc/upernet)              | 搭配 ConvNeXt / Swin                                                                |
| Modern CNN              | **ConvNeXt**              | CVPR 2022         | [arXiv:2201.03545](https://arxiv.org/abs/2201.03545)                                                       | [facebookresearch/ConvNeXt](https://github.com/facebookresearch/ConvNeXt)                                                                             | UPerNet backbone / Teacher                                                          |
| Mask classification     | **Mask2Former**           | CVPR 2022         | [arXiv:2112.01527](https://arxiv.org/abs/2112.01527)                                                       | [facebookresearch/Mask2Former](https://github.com/facebookresearch/Mask2Former)、[HF](https://huggingface.co/docs/transformers/model_doc/mask2former) | **Teacher** 候選（最強但最重）                                                      |
| Foundation model        | **DINOv2**                | TMLR 2024         | [arXiv:2304.07193](https://arxiv.org/abs/2304.07193)                                                       | [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2)                                                                                 | Robust feature 的 Teacher backbone                                                  |
| UAV segmentation        | **UAVid / UNetFormer**    | ISPRS 2020 / 2022 | [arXiv:1810.10438](https://arxiv.org/abs/1810.10438)、[arXiv:2109.08937](https://arxiv.org/abs/2109.08937) | [WangLibo1995/GeoSeg](https://github.com/WangLibo1995/GeoSeg)                                                                                         | UAV 斜視角分割的設計參考                                                            |
| Synthetic UAV           | **SynDrone**              | ICCVW 2023        | [arXiv:2308.10491](https://arxiv.org/abs/2308.10491)                                                       | [LTTM/Syndrone](https://github.com/LTTM/Syndrone)                                                                                                     | 合成 UAV 資料的 benchmark 經驗                                                      |
| Synthetic UAV + weather | **FlyAwareV2**            | 2025              | [arXiv:2510.13243](https://arxiv.org/abs/2510.13243)                                                       | —                                                                                                                                                    | 合成 UAV 跨天氣 domain shift 的分析                                                 |
| Simulator               | **AirSim**                | FSR 2017          | [arXiv:1705.05065](https://arxiv.org/abs/1705.05065)                                                       | [microsoft/AirSim](https://github.com/microsoft/AirSim)                                                                                               | 推測的資料來源，用來理解天氣參數                                                    |
| Adverse weather         | **ACDC** dataset          | ICCV 2021         | [arXiv:2104.13395](https://arxiv.org/abs/2104.13395)                                                       | [acdc.vision.ee.ethz.ch](https://acdc.vision.ee.ethz.ch/)                                                                                             | Fog/Rain/Snow 下 segmentation 的評估方式                                            |
| Corruption robustness   | **ImageNet-C**            | ICLR 2019         | [arXiv:1903.12261](https://arxiv.org/abs/1903.12261)                                                       | [hendrycks/robustness](https://github.com/hendrycks/robustness)                                                                                       | Fog/Snow/Brightness 的 severity 合成                                                |
| Augmentation            | **AugMix**                | ICLR 2020         | [arXiv:1912.02781](https://arxiv.org/abs/1912.02781)                                                       | [google-research/augmix](https://github.com/google-research/augmix)                                                                                   | Robust augmentation + JSD consistency                                               |
| Augmentation lib        | **Albumentations**        | Information 2020  | [arXiv:1809.06839](https://arxiv.org/abs/1809.06839)                                                       | [albumentations-team/albumentations](https://github.com/albumentations-team/albumentations)                                                           | `RandomFog/Rain/Snow/SunFlare` 等                                                   |
| Domain generalization   | **RobustNet (ISW)**       | CVPR 2021         | [arXiv:2103.15597](https://arxiv.org/abs/2103.15597)                                                       | [shachoi/RobustNet](https://github.com/shachoi/RobustNet)                                                                                             | 去除 style（天氣）資訊的 feature whitening                                          |
| UDA / self-training     | **DAFormer**              | CVPR 2022         | [arXiv:2111.14887](https://arxiv.org/abs/2111.14887)                                                       | [lhoyer/DAFormer](https://github.com/lhoyer/DAFormer)                                                                                                 | Mean-teacher pseudo-label 用在無標註 test                                           |
| UDA high-res            | **HRDA**                  | ECCV 2022         | [arXiv:2204.13132](https://arxiv.org/abs/2204.13132)                                                       | [lhoyer/HRDA](https://github.com/lhoyer/HRDA)                                                                                                         | 細物件 + context 的 multi-resolution                                                |
| UDA masked consistency  | **MIC**                   | CVPR 2023         | [arXiv:2212.01322](https://arxiv.org/abs/2212.01322)                                                       | [lhoyer/MIC](https://github.com/lhoyer/MIC)                                                                                                           | Masked image consistency，處理遮蔽                                                  |
| Test-time adaptation    | **TENT**                  | ICLR 2021         | [arXiv:2006.10726](https://arxiv.org/abs/2006.10726)                                                       | [DequanWang/tent](https://github.com/DequanWang/tent)                                                                                                 | Test 時更新 BN/LN 統計量以適應霧/沙塵                                               |
| Knowledge distillation  | **KD (Hinton)**           | NeurIPSW 2014     | [arXiv:1503.02531](https://arxiv.org/abs/1503.02531)                                                       | —                                                                                                                                                    | Pixel-wise soft label KD                                                            |
| Seg KD                  | **Structured KD (SKD)**   | CVPR 2019         | [arXiv:1903.04197](https://arxiv.org/abs/1903.04197)                                                       | [irfanICMLL/structure_knowledge_distillation](https://github.com/irfanICMLL/structure_knowledge_distillation)                                         | Pair-wise / holistic distillation                                                   |
| Seg KD                  | **Channel-wise KD (CWD)** | ICCV 2021         | [arXiv:2011.13256](https://arxiv.org/abs/2011.13256)                                                       | [irfanICMLL/TorchDistiller](https://github.com/irfanICMLL/TorchDistiller)                                                                             | Dense prediction 的 SOTA 簡潔 KD                                                    |
| Self-training           | **Noisy Student**         | CVPR 2020         | [arXiv:1911.04252](https://arxiv.org/abs/1911.04252)                                                       | [google-research/noisystudent](https://github.com/google-research/noisystudent)                                                                       | Teacher→Student 迭代 pseudo-label                                                  |
| Loss                    | **Lovász-Softmax**       | CVPR 2018         | [arXiv:1705.08790](https://arxiv.org/abs/1705.08790)                                                       | [bermanmaxim/LovaszSoftmax](https://github.com/bermanmaxim/LovaszSoftmax)                                                                             | 直接最佳化 IoU                                                                      |
| Loss                    | **Focal Loss**            | ICCV 2017         | [arXiv:1708.02002](https://arxiv.org/abs/1708.02002)                                                       | smp `FocalLoss`                                                                                                                                       | Hard pixel / 不平衡                                                                 |
| Depth (optional)        | **Depth Anything V2**     | NeurIPS 2024      | [arXiv:2406.09414](https://arxiv.org/abs/2406.09414)                                                       | [DepthAnything/Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2)                                                                 | 估深度 → 物理正確的合成霧                                                          |

### 6.2 Baseline：U-Net

**概述**：對稱的 encoder–decoder，encoder 逐層 downsample 擷取語意，decoder 逐層 upsample，並透過 **skip connection** 把同尺度的高解析度 feature 串接回來，恢復空間細節。作業的 **public baseline 就是 UNet**，所以要先重現它當作下限。

```mermaid
flowchart LR
    subgraph Encoder
        E1["Conv x2<br/>H x W"] --> E2["Down + Conv x2<br/>H/2"] --> E3["Down + Conv x2<br/>H/4"] --> E4["Down + Conv x2<br/>H/8"]
    end
    E4 --> B["Bottleneck<br/>H/16"]
    subgraph Decoder
        D4["Up + Concat + Conv<br/>H/8"] --> D3["Up + Concat + Conv<br/>H/4"] --> D2["Up + Concat + Conv<br/>H/2"] --> D1["Up + Concat + Conv<br/>H x W"]
    end
    B --> D4
    E4 -. skip .-> D4
    E3 -. skip .-> D3
    E2 -. skip .-> D2
    E1 -. skip .-> D1
    D1 --> O["1x1 Conv<br/>16-class logits"]
```

- 實作：`smp.Unet(encoder_name="resnet34", encoder_weights="imagenet", classes=16)`
- 優點：簡單、訓練快、細節保留好；缺點：receptive field 有限，**全域 context 不足**，遇到霧（需要用全域推論被遮蔽的區域）會比較弱。

### 6.3 DeepLabV3+

**概述**：encoder 用 **atrous (dilated) convolution** 維持高解析度 feature，**ASPP**（Atrous Spatial Pyramid Pooling）用不同 dilation rate 平行擷取多尺度 context，decoder 再融合 low-level feature 修邊界。

```mermaid
flowchart LR
    I["Image"] --> BB["Backbone<br/>(ResNet / Xception)<br/>output stride 16"]
    BB --> ASPP["ASPP<br/>1x1, 3x3 d6, d12, d18<br/>+ Image Pooling"]
    ASPP --> C1["1x1 Conv"] --> UP1["Upsample x4"]
    BB -- "low-level feat (H/4)" --> C2["1x1 Conv"]
    UP1 --> CAT["Concat"]
    C2 --> CAT
    CAT --> C3["3x3 Conv x2"] --> UP2["Upsample x4"] --> O["Logits"]
```

### 6.4 SegFormer（context teacher / encoder 候選）

> 0.1 修正：SegFormer 的 decoder 只輸出 1/4 解析度（200×150），本資料集的 1–4 px 細節會被犧牲。保留它對 corruption robust 的優點，改當 teacher、ensemble 成員，或把 MiT encoder 接到高解析度 decoder / refinement head 上使用。

**概述**：階層式 Transformer encoder **MiT (Mix Transformer)**，用 **Overlapped Patch Merging** 產生 4 個尺度（1/4、1/8、1/16、1/32）的 feature；用 **Efficient Self-Attention**（sequence reduction）降低計算量；**不用 positional encoding**（改用 Mix-FFN 裡的 3×3 depthwise conv），所以**換解析度推論也很穩**。Decoder 是極輕量的 **All-MLP**。

**為什麼適合本作業**：論文在 **Cityscapes-C**（含 fog、snow、noise 等 corruption）上顯示 SegFormer 比 CNN（DeepLabV3+ 等）**robust 很多**，剛好對應 test 裡沒看過的 Dust/Fog。HF 上有 Cityscapes 預訓練權重（`nvidia/segformer-b{0..5}-finetuned-cityscapes-1024-1024`），街景語意跟本資料很接近。

```mermaid
flowchart LR
    I["Image H x W x 3"] --> S1["Stage 1<br/>OPM + Transformer blocks<br/>H/4 x C1"]
    S1 --> S2["Stage 2<br/>H/8 x C2"] --> S3["Stage 3<br/>H/16 x C3"] --> S4["Stage 4<br/>H/32 x C4"]
    S1 --> M1["MLP to C"]
    S2 --> M2["MLP to C + Up"]
    S3 --> M3["MLP to C + Up"]
    S4 --> M4["MLP to C + Up"]
    M1 & M2 & M3 & M4 --> F["Concat (H/4 x 4C)"] --> FU["MLP fuse"] --> O["MLP to 16 classes<br/>H/4 then upsample"]
```


| 變體   | Params | 用途                                                |
| -------- | -------- | ----------------------------------------------------- |
| MiT-B0 | 3.8M   | 快速實驗                                            |
| MiT-B2 | 27.5M  | 對照；加 refinement head 後可當主力候選（0.1 修正） |
| MiT-B5 | 84.7M  | **Teacher**                                         |

### 6.5 UPerNet + ConvNeXt / Swin

**概述**：UPerNet = **FPN**（top-down 多尺度融合）+ **PPM**（Pyramid Pooling Module，全域 context）。搭配 ConvNeXt（現代化 CNN，7×7 depthwise conv、LayerNorm、GELU）或 Swin，是 mmsegmentation 上的強 baseline。CNN 的 inductive bias 對細物件邊界有幫助，跟 SegFormer 的錯誤型態不太一樣，**適合放進 ensemble**。

```mermaid
flowchart LR
    BB["Backbone<br/>ConvNeXt / Swin"] --> C2["C2 H/4"] & C3["C3 H/8"] & C4["C4 H/16"] & C5["C5 H/32"]
    C5 --> PPM["PPM<br/>pool 1,2,3,6"]
    PPM --> P5["P5"]
    P5 -- "up + add" --> P4["P4"]
    C4 --> P4
    P4 -- "up + add" --> P3["P3"]
    C3 --> P3
    P3 -- "up + add" --> P2["P2"]
    C2 --> P2
    P2 & P3 & P4 & P5 --> FUSE["Upsample to H/4 + Concat + Conv"] --> O["Logits"]
```

### 6.6 Mask2Former（Teacher 候選）

**概述**：把 segmentation 視為 **mask classification**：Transformer decoder 的 N 個 **object query** 各自預測一個 binary mask + 類別。關鍵設計是 **masked attention**（cross-attention 只看前一層預測的前景區域）與 **multi-scale** high-res feature。在 ADE20K / Cityscapes 是 SOTA 等級，但訓練重、收斂慢，**適合當 Teacher，不一定適合在有限時間內當主力**。

```mermaid
flowchart LR
    I["Image"] --> BB["Backbone<br/>Swin / ResNet"] --> PD["Pixel Decoder<br/>MSDeformAttn<br/>1/32, 1/16, 1/8 + 1/4"]
    Q["N learnable queries"] --> TD["Transformer Decoder<br/>masked cross-attn<br/>self-attn, FFN<br/>round-robin over scales"]
    PD -- "multi-scale feats" --> TD
    TD --> CLS["Class head<br/>N x (K+1)"]
    TD --> MK["Mask embed"]
    PD -- "1/4 per-pixel embed" --> DOT["Dot product"]
    MK --> DOT --> MASKS["N binary masks"]
    CLS & MASKS --> SEM["Semantic inference<br/>sum over queries"]
```

### 6.7 UAV 專門方法：UNetFormer（UAVid）

**概述**：針對 UAV 斜視角都市影像（UAVid，8 類）設計，**CNN encoder（ResNet18）+ Transformer decoder**，decoder 用 **Global-Local Attention**（一個 window attention 分支看全域，一個 conv 分支看局部），再加 Feature Refinement Head。概念上跟本作業非常接近（UAV、斜視角、街道場景），GeoSeg repo 有完整的 UAVid pipeline 可參考（loss、augmentation、TTA 都有）。

### 6.8 Adverse Weather 與 Domain Generalization


| 方法                  | 核心想法                                                                                                                  | 本作業怎麼用                                                                             |
| ----------------------- | --------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| ACDC                  | Fog/Night/Rain/Snow 的真實駕駛分割 benchmark                                                                              | 參考「依天氣分組回報 mIoU」的評估方式                                                    |
| ImageNet-C            | 15 種 corruption × 5 severity                                                                                            | 用其中 fog/snow/brightness/contrast 實作，畫 **mIoU vs severity** 曲線                   |
| AugMix                | 隨機 augmentation chain 混合 + **JSD consistency loss**                                                                   | 讓模型對 clean / 擾動版本預測一致                                                        |
| RobustNet (ISW)       | 在 instance whitening 中**選擇性地**移除對 style 敏感的 covariance                                                        | 天氣本質上是 style shift → 可插入 CNN backbone 早期層                                   |
| DAFormer / HRDA / MIC | **Mean-teacher self-training**（EMA teacher 給 target pseudo-label）+ rare class sampling + 多解析度 + masked consistency | 用**無標註 test 影像**做 self-training，是處理 Dust/Fog 最直接的方法（預定使用，§12.6） |
| TENT                  | Test-time 只更新 normalization 的 affine 參數、最小化 entropy                                                             | 低成本 test-time adaptation 選項                                                         |

```mermaid
flowchart LR
    subgraph Source["Source: Train (labeled)"]
        XS["Clean / Rain / Snow / Fallen"] --> ST1["Student"] --> LS["CE loss with GT"]
    end
    subgraph Target["Target: Test (unlabeled)"]
        XT["Test image (incl. Dust/Fog)"] --> T["EMA Teacher"] --> PL["Pseudo-label<br/>+ confidence weight"]
        XT --> AUG["Strong aug<br/>ClassMix / Masking"] --> ST2["Student"] --> LT["Weighted CE"]
        PL --> LT
    end
    ST1 -. "shared weights" .- ST2
    ST2 -- "EMA update" --> T
```

### 6.9 Knowledge Distillation for Segmentation


| 方法                    | Distill 什麼                                                   | Loss                                                                    |
| ------------------------- | ---------------------------------------------------------------- | ------------------------------------------------------------------------- |
| Pixel-wise KD（Hinton） | 每個 pixel 的 soft class distribution                          | $T^2 \cdot \mathrm{KL}(p_t^{T}\,\|\,p_s^{T})$ 對每個 pixel 平均         |
| SKD                     | Pair-wise pixel 相似度 + 對抗式 holistic                       | pair-wise affinity MSE + GAN                                            |
| CWD                     | 每個 **channel** 的空間分佈（每個 channel 在 HW 上做 softmax） | $\frac{T^2}{C}\sum_c \mathrm{KL}(\sigma(y_t^c/T)\,\|\,\sigma(y_s^c/T))$ |

CWD 的直覺：每個 channel 的 activation map 代表「這一類/這一特徵在哪裡」，distill 它等於讓 student 學 teacher 的**空間注意力**，在 Cityscapes/ADE20K 上比 pixel-wise KD 更有效，實作也只有十幾行。

```mermaid
flowchart LR
    X["Input image"] --> T["Teacher (frozen)<br/>e.g. SegFormer-B5 / Mask2Former<br/>or ensemble"]
    X --> S["Student<br/>e.g. SegFormer-B2"]
    T --> ZT["Teacher logits"]
    S --> ZS["Student logits"]
    ZT --> KD["Pixel KD<br/>KL with temperature T"]
    ZS --> KD
    ZT --> CWD["Channel-wise KD"]
    ZS --> CWD
    ZS --> CE["CE + Lovasz with GT"]
    GT["Ground truth"] --> CE
    KD & CWD & CE --> L["Total loss"]
```

---

## 7. 實作目標

### 7.1 Leaderboard 里程碑


| 里程碑 | 目標                      | 對應分數 | 預計方法                                                                                              |
| -------- | --------------------------- | ---------- | ------------------------------------------------------------------------------------------------------- |
| **M0** | 有效提交（格式正確）      | +5       | U-Net ResNet34，原解析度 800×600（0.1 修正）                                                         |
| **M1** | 超過 public UNet baseline | +5       | 強 encoder 的 U-Net 類模型 + 存在性過濾 + augmentation（0.1 修正）                                    |
| **M2** | 學生前 20                 | +5       | 高解析度輸出模型 + context teacher（SegFormer / UPerNet）+ 合成天氣 + TTA（0.1 修正）                 |
| **M3** | 學生前 10                 | +5       | Ensemble teacher → 高解析度 distilled student + adverse consistency + pseudo-label（待助教最終確認） |

> 0.3 修正：M0（S1，0.51930）、M1（S1 已高於 public UNet baseline 0.51583）已達成；撰寫時最佳為 S4 0.63026（之後的結果見 03_results_summary.md）。M2、M3 的方法改為：五折平均 + 更長的訓練 + 異質模型 ensemble + 每個模型自己的存在性門檻；adverse consistency 與 pseudo-label 已測試無效，不列入（§0.3.3）。

### 7.2 技術目標（本地驗證，非 LB）


| 指標                         | 定義                                | 目標                                   |
| ------------------------------ | ------------------------------------- | ---------------------------------------- |
| Full-Val mIoU                | 正常 val split                      | 盡量高，作為主要選模依據               |
| **Adverse-Val mIoU**         | val 影像合成 Fog/Dust（severity 3） | 跟 Full-Val 的差距 **< 5 mIoU points** |
| **LOWO mIoU**                | Leave-One-Weather-Out 平均          | 監控對**沒看過天氣**的泛化             |
| Hard-Val mIoU                | hardness 前 20%                     | 跟 Full-Val 的差距持續縮小             |
| Rare-class IoU               | pixel 佔比最低的 4 類               | 每類 > 0.5                             |
| mCE（mean Corruption Error） | 參考 ImageNet-C，對 baseline 正規化 | < 100（比 baseline robust）            |

### 7.3 程式品質目標（對應 Code 30%）

- 模組化：`data / models / losses / train / evaluate / predict / submit` 分開。
- 單一進入點：`main.py`（或 `main.ipynb`）＋ YAML config 管理實驗。
- 每次訓練自動輸出：log 檔、loss / mIoU curve PNG、confusion matrix、per-class IoU 圖。
- Seed 固定、config 跟 checkpoint 一起存，確保可重現。

---

## 8. 系統架構與 Repo 結構

### 8.1 整體 Pipeline

```mermaid
flowchart TB
    subgraph Data
        RAW["Kaggle UAV_dataset"] --> EDA["EDA<br/>class stats, weather, hardness"]
        EDA --> SPLIT["Split<br/>5-fold stratified by weather<br/>+ LOWO folds"]
        SPLIT --> AUG["Augmentation<br/>geometric, photometric,<br/>synthetic Fog/Dust/Rain/Snow"]
    end
    subgraph Training
        AUG --> BASE["Baselines<br/>UNet, DeepLabV3+"]
        AUG --> STRONG["Strong models<br/>SegFormer-B5, UPerNet-ConvNeXt,<br/>Mask2Former"]
        STRONG --> ENS["Teacher ensemble"]
        ENS --> KD["Distillation<br/>KD + CWD + clean-to-adverse"]
        KD --> STU["Student model(s)"]
        ENS -. "optional" .-> PL["Pseudo-label test<br/>(if rules allow)"]
        PL -.-> STU
    end
    subgraph Inference
        STU --> TTA["TTA<br/>hflip + multi-scale"]
        TTA --> POST["Post-process<br/>min-area filter"]
        POST --> RLE["RLE encode"] --> CSV["submission.csv"]
    end
    subgraph Eval
        BASE & STRONG & STU --> EV["Full-Val / Hard-Val /<br/>Adverse-Val / LOWO"]
        EV --> REP["Figures + logs<br/>for report"]
    end
```

### 8.2 建議 Repo 結構

```
UAV_Segmentation/
├── assignment_requirement/      # 官方作業檔（不修改）
├── datasets/                    # Kaggle 資料（.gitignore）
│   └── UAV_dataset/{train,test}/
├── dev/
│   └── 00_implementation_plan.md   # 本文件
├── configs/                     # YAML，一個實驗一個檔
│   ├── base.yaml
│   ├── e01_unet_r34.yaml
│   ├── e10_segformer_b5.yaml
│   └── e30_kd_b2_from_ens.yaml
├── src/
│   ├── data/
│   │   ├── dataset.py           # UAVDataset, test dataset
│   │   ├── transforms.py        # albumentations pipelines
│   │   ├── weather.py           # synthetic fog / dust / haze
│   │   └── split.py             # stratified k-fold, LOWO
│   ├── models/
│   │   ├── factory.py           # build_model(cfg)
│   │   └── heads.py
│   ├── losses/
│   │   ├── seg_losses.py        # CE, Dice, Focal, Lovasz, OHEM
│   │   └── distill.py           # KD, CWD, consistency
│   ├── engine/
│   │   ├── train.py             # train loop, AMP, EMA
│   │   ├── evaluate.py          # mIoU (dataset/image-level), confusion
│   │   └── tta.py
│   ├── utils/
│   │   ├── rle.py               # encode/decode (copied from submit.py) + tests
│   │   ├── plots.py             # curves, confusion matrix, galleries
│   │   └── logger.py
│   └── eda/eda.py               # 產生資料分析圖表
├── scripts/
│   ├── download_data.sh
│   ├── train.sh
│   └── make_submission.sh
├── tests/test_rle.py
├── outputs/                     # checkpoints, logs, figs（.gitignore）
├── main.py                      # 單一進入點：train / eval / predict / submit
└── report/                      # report.pdf 原稿與圖
```

`main.py` 介面：

```bash
python main.py train   --config configs/e10_segformer_b5.yaml --fold 0
python main.py eval    --config ... --ckpt outputs/e10/fold0/best.pt --suite full,hard,adverse
python main.py predict --config ... --ckpt ... --tta hflip,ms --out outputs/e10/test_masks/
python main.py submit  --masks outputs/e10/test_masks/ --out submissions/e10.csv
```

---

## 9. 資料分析與前處理

### 9.1 EDA 要產生的圖表（英文標題，放報告 §Dataset Exploration）


| Figure                              | 內容                                         | 目的                                  |
| ------------------------------------- | ---------------------------------------------- | --------------------------------------- |
| `fig_class_pixel_distribution.png`  | Bar chart：每類 pixel 佔比（log scale）      | 類別不平衡程度                        |
| `fig_class_image_frequency.png`     | Bar chart：每類出現在幾張影像                | 稀有類別                              |
| `fig_weather_distribution.png`      | Train/Test 各天氣張數                        | Domain shift 說明                     |
| `fig_class_by_weather_heatmap.png`  | Heatmap：weather × class pixel ratio        | 例如雪天 road 會不會變少              |
| `fig_sample_grid.png`               | 每種天氣 3 張：Image / Mask(color) / Overlay | 範例視覺化                            |
| `fig_test_samples_dust_fog.png`     | Test 的 Dust/Fog 範例                        | 說明 unseen weather                   |
| `fig_hardness_hist.png`             | Hardness score 分佈 + Hard-Val 門檻          | Hard-Val 定義                         |
| `fig_color_stats_train_vs_test.png` | Train vs Test 的亮度/對比/飽和度分佈（KDE）  | 量化 domain gap                       |
| `fig_mean_mask_per_class.png`       | 每類出現位置的平均空間分佈                   | 例如 sky 永遠在上方 → 可解釋模型行為 |

### 9.2 Validation Split


| Split                             | 做法                                                                                                                                                   | 用途                                      |
| ----------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------- |
| **K-Fold（K=5）**                 | **GroupKFold**：每 50 張連續檔名為一個 group（共 80 組，每種天氣 20 組），每個 fold 從四種天氣各取 4 組，確保天氣比例相同、相鄰 frame 不會跨 train/val | 主要選模、ensemble OOF                    |
| **LOWO**（Leave-One-Weather-Out） | 4 folds，直接用檔名區段：0–999 / 1000–1999 / 2000–2999 / 3000–3999 各拿出來當 val                                                                  | 估計對**沒看過天氣**的泛化，模擬 Dust/Fog |
| **Adverse-Val**                   | Val fold 影像套上合成 Fog / Dust（severity 1–5，固定 seed）                                                                                           | 量化 robustness                           |
| **Hard-Val**                      | §5 hardness 前 20%                                                                                                                                    | 難圖表現                                  |

> 序列 leakage 已確認存在（§4.3：相鄰 mask 一致率 0.47 vs 隨機 0.27），所以不能用隨機 KFold。group 大小 50 是初始值，EDA 時可以畫「mask 一致率 vs index 間距」，找出一致率降到隨機水準的距離，再調整 group 大小。

### 9.3 前處理


| 步驟          | 設定                                                                                                                                              | 理由                                                             |
| --------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| 讀取          | `cv2.imread` → BGR→RGB；mask 用 `IMREAD_GRAYSCALE`（**不能**用會插值的讀法）                                                                    | mask 值必須維持 0–15                                            |
| 尺寸          | 訓練：原解析度為主，random crop 512×512 或整張 800×600；scale 只往上放大 [1.0, 2.0]（是否加入縮小由 E09 決定）；推論：整張 800×600（0.1 修正） | GT 縮到一半解析度上限只剩 0.832；縮小 mask 會丟掉 1–4 px 的碎片 |
| Resize 插值   | image 用 bilinear；**mask 用 nearest**                                                                                                            | 避免產生不存在的 label                                           |
| Normalization | ImageNet mean/std（使用 ImageNet / Cityscapes pretrained）                                                                                        | 跟 pretrained weights 對齊                                       |
| Grayscale     | **不轉灰階，也不用 ToGray augmentation**（0.1 修正）                                                                                              | 顏色是區分樹種等細類的部分線索；改用「降低飽和度」模擬霧／沙塵   |
| Label 檢查    | 確認 mask unique 值 ⊆ {0..15}；若有其他值 → 設為 ignore_index=255                                                                               | 避免訓練崩潰                                                     |

### 9.4 Data Augmentation

**(A) 幾何**


| Aug                            | 參數                                    | 備註                                                       |
| -------------------------------- | ----------------------------------------- | ------------------------------------------------------------ |
| HorizontalFlip                 | p=0.5                                   | 安全                                                       |
| RandomResizedCrop / Scale+Crop | scale [1.0, 2.0]（0.1 修正）            | 只放大；縮小會丟掉碎片，是否加入由 E09 決定                |
| ShiftScaleRotate               | rotate ±5°、p=0.2，或不用（0.1 修正） | 訓練影像本身已有 roll；旋轉會打斷 1 px 的電線，由 E17 決定 |
| VerticalFlip                   | **不用**                                | 天空在上方是強先驗，垂直翻轉會破壞                         |

**(B) Photometric**：RandomBrightnessContrast、RandomGamma、HueSaturationValue（**hue 只 ±5**，OpenCV 0–180 單位；飽和度可降到 0.5–0.9 倍）、GaussNoise、輕微 blur（σ ≤ 1、低機率）、ImageCompression、CLAHE。**拿掉 ToGray**，強 blur 也不用：會抹掉 mask 仍然保留的細節（0.1 修正）。

**(C) 天氣合成（對應 unseen Dust/Fog，最重要）**

Atmospheric scattering model（Koschmieder）：

$$
I(x) = J(x)\,t(x) + A\,\bigl(1 - t(x)\bigr),\qquad t(x) = e^{-\beta\, d(x)}

$$

- $J$：原圖，$A$：大氣光。依 §4.3 對 test 的觀察：
  - **霧不是白色，而是偏藍紫**（blue−red 約 +0.05），且常有體積光；$A$ 應取偏藍紫灰，並可加一個放射狀光束（god rays）的 augmentation。
  - **沙塵是很濃的紅褐色**（blue−red 約 −0.10），$A$ 取 `[0.75, 0.6, 0.4]` 附近再加隨機擾動。
- $\beta$：濃度。severity 1–5 的 β 先用 {0.5, 1, 1.5, 2.5, 3.5}，再**校準成合成後的對比落在 test 的實際範圍**：Fog 約 0.17–0.20、Dust 約 0.145（原始影像約 0.28–0.35）。最高 severity 要涵蓋 Dust 那種遠景幾乎全遮住的程度。
- $d(x)$：深度。沒有深度的時候：
  1. **Pseudo-depth from mask**（推薦，零成本）：利用 sky 類別 = 無限遠、影像下方 = 近，用 row index 和 sky mask 組成近似深度
  2. **Depth Anything V2** 預先對所有 train 影像估一次 depth 存成 `.npy`，霧會更真實（遠處建築先消失）
- 沙塵再加上：低頻 Perlin / Gaussian noise 讓濃度不均、對比度下降、輕微 blur

```python
def synth_haze(img, depth, beta, airlight, rng):
    """img: float32 [0,1] HxWx3, depth: HxW normalized to [0,1] (1 = far)."""
    t = np.exp(-beta * depth)[..., None]                       # transmission map
    # 低頻擾動，讓霧/沙塵濃度空間不均勻
    noise = cv2.GaussianBlur(rng.normal(0, 1, depth.shape).astype(np.float32), (0, 0), 25)
    t = np.clip(t * (1 + 0.15 * noise[..., None]), 0, 1)
    return img * t + np.asarray(airlight, np.float32) * (1 - t)

def synth_dust(img, depth, severity, rng):
    beta = [0.5, 1.0, 1.5, 2.5, 3.5][severity - 1]
    airlight = np.array([0.78, 0.62, 0.42]) + rng.uniform(-0.05, 0.05, 3)  # yellow-brown cast
    out = synth_haze(img, depth, beta, airlight, rng)
    return cv2.GaussianBlur(out, (0, 0), 0.5 + 0.3 * severity)
```

另外使用 Albumentations 內建：`RandomFog`、`RandomRain`、`RandomSnow`、`RandomSunFlare`、`RandomShadow`，以及 ImageNet-C 的 `fog` / `snow` / `frost` / `contrast`。

**(D) 混合式 augmentation**


| 方法                                   | 說明                                                                                                                                                                                                               |
| ---------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **AugMix** + JSD consistency           | 同一張圖產生 2 個擾動版本，三者 prediction 的 Jensen–Shannon divergence 當成 consistency loss                                                                                                                     |
| **ClassMix / CutMix**                  | 從另一張圖剪下某些類別貼上，增加稀有類別出現次數與 context 多樣性                                                                                                                                                  |
| **Rare Class Sampling**（DAFormer）    | 依類別頻率給每張影像抽樣權重，稀有類別多的影像抽比較多次                                                                                                                                                           |
| **Weather-style transfer**（optional） | 用 test 影像的低頻 Fourier amplitude 替換 train 影像的（**FDA**, [arXiv:2004.05498](https://arxiv.org/abs/2004.05498)），可以直接把 Dust/Fog 的「色調風格」搬到 train 上；需要用到 test 影像本身，**要先確認規則** |

**Augmentation 強度 curriculum**：前 30% epochs 只用 (A)+(B)，之後逐漸加入 (C)/(D)，severity 上限線性增加到 5，避免一開始太難學不起來。

---

## 10. 模型設計

### 10.1 候選模型


| ID        | Model                          | Backbone (pretrained)                                       | Params      | 定位                                               |
| ----------- | -------------------------------- | ------------------------------------------------------------- | ------------- | ---------------------------------------------------- |
| M-UNet    | U-Net                          | ResNet34 (ImageNet)                                         | 24M         | **Baseline**（重現 public UNet）                   |
| M-UNet-S  | U-Net / UNet++（全解析度輸出） | EfficientNet-B4/B5、ResNeSt、RegNet 等有 1/2 特徵的 encoder | 20–60M     | **主力 / Student**（0.1 修正）                     |
| M-DLV3P   | DeepLabV3+                     | ResNet101 / EfficientNet-B4                                 | 45M / 20M   | CNN 對照（輸出 1/4）                               |
| M-SF-B2   | SegFormer (+ refinement head)  | MiT-B2 (Cityscapes)                                         | 27M         | 對照 / 加 refinement head 後的主力候選（0.1 修正） |
| M-SF-B5   | SegFormer                      | MiT-B5 (Cityscapes)                                         | 85M         | **Teacher 1**（context）                           |
| M-UPN-CNX | UPerNet                        | ConvNeXt-B (ImageNet-22k)                                   | 122M        | **Teacher 2**（CNN 系，跟 SF 互補）                |
| M-M2F     | Mask2Former                    | Swin-B / Swin-L (Cityscapes)                                | 107M / 216M | Teacher 3（時間允許）                              |
| M-DINO    | DINOv2-B + UPerNet/linear head | ViT-B/14                                                    | 90M         | Robust feature 實驗（optional）                    |

**實作來源**：

- `segmentation_models_pytorch`：UNet / DeepLabV3+ / UPerNet（支援 timm encoder，含 ConvNeXt、MiT）
- `transformers`：`SegformerForSemanticSegmentation`、`Mask2FormerForUniversalSegmentation`、`UperNetForSemanticSegmentation`
- 進階：`mmsegmentation`（設定多但模型最齊全）

**輸出解析度注意事項（0.1 修正）**：

- ConvNeXt 與 MiT 的 stem 一開始就是 4×4 patchify，沒有 1/2 解析度的特徵；接 U-Net decoder 時，最後兩層 upsample 沒有 skip connection 可用。要保留細節，可以選有 1/2 特徵的 encoder（ResNet、EfficientNet、RegNet），或加上下面的 refinement head。
- **全解析度 refinement head**：輸入「原圖 + 上採樣到 800×600 的 logits」，經過 3–4 層 3×3 conv（例如 32–64 channels）輸出修正後的 logits。成本低，可以接在任何 1/4 輸出的模型後面（E05）。

### 10.2 報告要寫的架構細節（以 SegFormer-B5 為例）


| 項目                     | 值                                                            |
| -------------------------- | --------------------------------------------------------------- |
| Encoder stages           | 4 stages，depth = [3, 6, 40, 3]                               |
| Hidden dims              | [64, 128, 320, 512]                                           |
| Attention heads          | [1, 2, 5, 8]                                                  |
| Sequence reduction ratio | [8, 4, 2, 1]                                                  |
| Activation               | GELU（Mix-FFN 內）                                            |
| Normalization            | LayerNorm                                                     |
| Decoder                  | All-MLP，embed dim 768                                        |
| Output                   | 1/4 解析度 logits → bilinear upsample                        |
| Regularization           | Stochastic depth（drop path 0.1）、dropout 0.1（decode head） |

---

## 11. Loss 與最佳化

### 11.1 Loss

$$
\mathcal{L}_{\text{seg}} = \lambda_{ce}\,\mathcal{L}_{\text{CE}}^{(w,\,\text{OHEM})} + \lambda_{lov}\,\mathcal{L}_{\text{Lovász}} \;(+\;\lambda_{dice}\,\mathcal{L}_{\text{Dice}})

$$


| Loss                                                       | 理由                                                               | 實驗                                      |
| ------------------------------------------------------------ | -------------------------------------------------------------------- | ------------------------------------------- |
| Cross-Entropy                                              | 標準、穩定                                                         | baseline                                  |
| Weighted CE（$w_c \propto 1/\sqrt{f_c}$）                  | 類別不平衡                                                         | E-L1                                      |
| **OHEM CE**（只取 loss 前 k% 或 prob < 0.7 的 pixel）      | 把力氣集中在 **hard pixel**（邊界、細物件、霧中區域）              | E-L2                                      |
| Focal                                                      | 另一種 hard pixel 加權                                             | E-L3                                      |
| Dice                                                       | 對小物件友善，跟 IoU 相關                                          | E-L4                                      |
| **Lovász-Softmax**                                        | **直接最佳化 mIoU 的凸替代**                                       | E-L5（通常在 fine-tune 後期加入效果最好） |
| **Per-image Lovász**（`per_image=True`、`classes="all"`） | 跟 per-image metric 形式一致，也懲罰不存在類別上的預測（0.1 新增） | E-L6                                      |
| Boundary loss                                              | 邊界品質                                                           | optional                                  |
| ~~Label smoothing at edges~~                               | **不建議**：軟化邊界與 metric 方向相反（0.1 修正）                 | —                                        |

### 11.2 Optimizer 與 Schedule


| 項目                        | 設定                                                                                                       |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------ |
| Optimizer                   | **AdamW**，lr = 6e-5（Transformer）/ 1e-4（CNN encoder），weight decay 0.01                                |
| Layer-wise LR               | Decoder head lr × 10                                                                                      |
| Schedule                    | Linear warmup 1500 iters → **Poly (power 1.0)** 或 Cosine decay                                           |
| Batch size                  | 8–16（原解析度的 512×512 crop 或整張 800×600；視 GPU 記憶體，必要時 gradient accumulation）（0.1 修正） |
| Epochs                      | **30**（0.2 修正：E01 在第 30 個 epoch 之後幾乎不再進步）；強模型再依曲線調整                              |
| Mixed precision             | AMP（fp16/bf16）                                                                                           |
| **EMA** of weights          | decay 0.999，evaluate 用 EMA 權重（穩定且通常 +0.3–1 mIoU）                                               |
| Early stopping / Checkpoint | 以 Full-Val mIoU 存 best，同時記錄 Adverse-Val                                                             |
| Seed                        | 固定 seed，記錄於 config                                                                                   |

### 11.3 防止 Overfitting

- 強 augmentation（§9.4）、weight decay、drop path、dropout（head）
- Pretrained weights（ImageNet / Cityscapes）
- EMA、early stopping
- K-fold + LOWO 監控泛化（特別是**沒看過的天氣**）
- 不對 public LB 過度調參（§15）

---

## 12. Hard Image 策略與模型蒸餾（重點）

> 目標：test 中較難的影像（**Dust/Fog 未見天氣、重度劣化、mask 複雜度高**）不要大幅掉分。

整體思路分成五層，每層都有對應實驗：

```mermaid
flowchart TB
    A["Layer 1: See hard data<br/>Synthetic Fog/Dust + curriculum"] --> B["Layer 2: Focus on hard pixels and images<br/>OHEM, hardness-weighted sampling"]
    B --> C["Layer 3: Enforce invariance<br/>Clean-to-Adverse consistency distillation"]
    C --> D["Layer 4: Transfer knowledge<br/>Teacher ensemble to Student KD + CWD"]
    D --> E["Layer 5: Adapt at test time<br/>Pseudo-label self-training (if allowed), TENT, TTA"]
```

### 12.1 Layer 1 — 合成困難資料（§9.4）

- Fog / Dust / Haze 合成，severity curriculum。
- 實驗：比較 (i) 無天氣合成、(ii) Albumentations `RandomFog`、(iii) 物理模型 + pseudo-depth、(iv) 物理模型 + Depth Anything depth。
- 評估：**LOWO**（拿掉一種天氣時，合成 augmentation 能否彌補）與 **Adverse-Val**。
- **0.3 修正（結果）**：E20a（`RandomFog`）、E20c（校準過的物理模型，深度只由影像估計）都已完成；E20c 在 Adverse-Val 上 +0.056，但 clean −0.006、public −0.0032（S5）。課程式版本（E21，從 E08a 微調、比例 0 → 0.3）保住了 clean，但 public 仍未超過對照組 F0。第 1 版合成曾從 mask 推得深度，造成標註洩漏，已修正（e03_report.md §4）。Depth Anything 版本未做。**不放入最終模型。**

### 12.2 Layer 2 — Hard Example Mining


| 層級  | 方法                                                                                                                          |
| ------- | ------------------------------------------------------------------------------------------------------------------------------- |
| Pixel | **OHEM**：每個 batch 只取 loss 最高的 top-k pixel（k = 25%–50%，最少 100k pixels）                                           |
| Image | **Hardness-weighted sampler**：sampling weight ∝ $1 + \alpha\, h(x)$（§5），每個 epoch 根據上一輪的 per-image loss 動態更新 |
| Class | **Rare Class Sampling**（DAFormer）：$P(c) \propto e^{(1-f_c)/T}$ 先抽類別，再抽含有該類的影像                                |

### 12.3 Layer 3 — Clean→Adverse Consistency Distillation（自我蒸餾）

**想法**：同一張影像的 clean 版本和合成霧/沙塵版本**應該有完全相同的 mask**。用（EMA）teacher 看 **clean** 影像產生 soft label，student 看 **adverse** 版本，強迫 student 在惡劣天氣下也輸出跟 clean 一樣的預測。這等於利用「乾淨影像」作為 **privileged information**，比只用 hard GT 多提供了「哪些 pixel 本來就模糊」的 dark knowledge。

```mermaid
flowchart LR
    X["Clean image x"] --> W["Weather synth<br/>Fog/Dust, severity s"] --> XA["Adverse image x'"]
    X --> T["Teacher<br/>(EMA of student,<br/>or frozen strong model)"]
    T --> PT["Soft prob p_t(x)"]
    XA --> S["Student"]
    S --> PS["p_s(x')"]
    PT --> KL["KL(p_t || p_s)<br/>+ feature consistency"]
    PS --> KL
    PS --> CE["CE with GT y"]
    Y["GT y"] --> CE
    KL & CE --> L["L = CE + lambda * KL"]
```

$$
\mathcal{L} = \mathcal{L}_{\text{seg}}\bigl(f_s(x'), y\bigr) + \lambda_{c}\, T^2\, \frac{1}{HW}\sum_{i}\mathrm{KL}\!\left(\sigma\!\left(\frac{f_t(x)_i}{T}\right)\Big\|\ \sigma\!\left(\frac{f_s(x')_i}{T}\right)\right) + \lambda_{f}\,\bigl\|\phi_t(x) - \phi_s(x')\bigr\|_2^2

$$

- $\phi$：encoder 中間層 feature（feature-level 天氣不變性）
- 變體：teacher 用 EMA student（mean-teacher，免費）vs. frozen 大模型（效果更好但較貴）
- 跟 AugMix JSD 比較：JSD 是對稱的；這裡 teacher 永遠看 clean 影像 → 方向性更明確
- **0.3 修正（結果）**：E25（E20c + EMA teacher 看 clean，KL 權重 1.0、T = 1）在 clean 與 Adverse-Val 上都低於 E20c（−0.021 / −0.017）。只測過一個權重，但因合成天氣本身在 public 上沒有效益，**降為低優先**。

### 12.4 Layer 4 — Teacher Ensemble → Student 蒸餾

**為什麼要蒸餾**（作業沒有限制推論時間，所以要誠實說明動機）：

1. **把多個異質 teacher（Transformer + CNN）的知識壓進單一模型**：ensemble 在 hard image 上錯誤互補，student 學到更有 context 的 soft label。注意：**平滑本身不是好處**（3×3 平滑就從 1.0 掉到 0.871），所以 KD 溫度用較低的 T（1–2），GT 的 CE / Lovász 權重維持主導（0.1 修正）。
2. **Soft label 包含類別相似性**（例如 snow-covered road 對 road/terrain 的不確定），對 hard pixel 是比 one-hot 更好的監督訊號。
3. 蒸餾出來的 student 可以**再加入 ensemble**，或用省下的算力做更多 TTA / 更高解析度推論。
4. 實驗上要誠實比較：`Teacher ensemble` vs `Distilled student` vs `Student + Teacher ensemble`。如果 student 單獨無法超過 ensemble，就在報告中說明 trade-off，最終提交選最好的組合。

**流程**：

```mermaid
flowchart LR
    subgraph Teachers["Teacher pool (trained on all folds)"]
        T1["SegFormer-B5"]
        T2["UPerNet-ConvNeXt-B"]
        T3["Mask2Former Swin-B<br/>(optional)"]
    end
    T1 & T2 & T3 --> AVG["Average softmax<br/>(+ hflip / multi-scale TTA)"]
    AVG --> SOFT["Soft targets at 800x600<br/>online, or cached top-2 (uint8)"]
    X["Train images<br/>+ adverse augmented"] --> STU["Student<br/>high-res U-Net / SF + refinement"]
    SOFT --> LKD["Pixel KD (T=2~4)"]
    SOFT --> LCWD["CWD (T=4)"]
    STU --> LKD & LCWD
    STU --> LGT["CE + Lovasz with GT"]
    LKD & LCWD & LGT --> TOT["L_total"]
```

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{seg}}(f_s, y) + \alpha\,\mathcal{L}_{\text{KD}}(f_s, \bar f_t; T) + \beta\,\mathcal{L}_{\text{CWD}}(f_s, \bar f_t; T)

$$

```python
def pixel_kd_loss(s_logits, t_logits, T=2.0, ignore_mask=None):
    """Hinton KD averaged over pixels. logits: B x C x H x W."""
    log_ps = F.log_softmax(s_logits / T, dim=1)
    pt = F.softmax(t_logits / T, dim=1)
    kl = (pt * (pt.clamp_min(1e-8).log() - log_ps)).sum(1)        # B x H x W
    if ignore_mask is not None:
        kl = kl[~ignore_mask]
    return kl.mean() * T * T

def cwd_loss(s_logits, t_logits, T=4.0):
    """Channel-wise distillation (Shu et al., ICCV 2021)."""
    B, C, H, W = s_logits.shape
    s = s_logits.reshape(B * C, H * W) / T
    t = t_logits.reshape(B * C, H * W) / T
    pt = F.softmax(t, dim=1)
    kl = (pt * (F.log_softmax(t, dim=1) - F.log_softmax(s, dim=1))).sum(1)
    return kl.mean() * T * T
```

**Hard-image 專用的蒸餾技巧**：


| 技巧                          | 說明                                                                                                 |
| ------------------------------- | ------------------------------------------------------------------------------------------------------ |
| **Hardness-aware KD weight**  | 在 Hard-Val 類型（hardness 高、adverse）的影像上加大 α（teacher 在這些地方的 soft label 價值最大）  |
| **Confidence-gated KD**       | 只有 teacher 預測正確（argmax = GT）或 entropy 低的 pixel 才做 KD，避免 teacher 錯誤被傳下去         |
| **Adverse-input KD**          | Student 輸入 adverse 影像，teacher soft label 來自 **clean 影像 + ensemble**（結合 §12.3 + §12.4） |
| **Feature-level KD**          | 用 1×1 conv adapter 對齊 student / teacher 的 stage-3/4 feature，MSE 或 CWD                         |
| **Multi-round（Born-Again）** | Student 變成下一輪 teacher，視時間做 1–2 輪                                                         |

### 12.5 Layer 5 — Test-time 策略


| 方法                           | 說明                                                                                                                                   | 注意                                                                                                        |
| -------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| **TTA**                        | hflip + 放大的 multi-scale（1.0, 1.25, 1.5，可試 2.0）平均 softmax；**不用縮小**（0.1 修正）                                           | 低風險，必做                                                                                                |
| **Sliding window**             | 輸入放大到 1.5–2 倍時才需要                                                                                                           | 800×600 整張推論即可                                                                                       |
| **Pseudo-label self-training** | Teacher ensemble 對 test 產生 pseudo-label（只保留 confidence > τ 的 pixel），再加入訓練（DAFormer mean-teacher 或 Noisy-Student 式） | 預定使用（§12.6）；這是處理 Dust/Fog 最有效的方法之一                                                      |
| **TENT**                       | Test 時只更新 norm 層 affine 參數，最小化 prediction entropy                                                                           | 預定使用（§12.6）；BN 模型效果較明顯                                                                       |
| **後處理**                     | **類別層級存在性過濾**：整類保留或整類刪除（pixel 改給第二高的類別）；**不刪除存在類別的小區塊**（0.1 修正）                           | **必做**（§3.2：空類別上的雜點會讓該類 IoU 從 1.0 掉到 0）；在 OOF 上用官方 metric 逐類搜尋 A_c、τ_c、p_c |

**0.3 修正（結果）**：


| 方法                            | 實驗                                                          | 結果                                                                  |
| --------------------------------- | --------------------------------------------------------------- | ----------------------------------------------------------------------- |
| 存在性過濾                      | E41（E01）、E08a 門檻                                         | E01 +0.0566（public +0.0609）；E08a +0.012。已用於所有提交            |
| hflip TTA                       | E40                                                           | +0.003（沿用門檻），小於 seed 雜訊；放大的 multi-scale 未測試         |
| Pseudo-label                    | E42（fold 0，teacher = E08a fold 0 + hflip，CBST 式類別門檻） | Public 0.62084，比 F0 低 0.0005；劣化影像上的預測改變最多，但沒有改善 |
| FDA（使用 test 影像為外觀來源） | E27                                                           | Public 0.61986，比 F0 低 0.0015                                       |
| TENT                            | E43                                                           | 未執行；低優先                                                        |

### 12.6 使用 test 影像的規則判讀


| 規則                           | 內容                                                                                                                                            | 判讀                                                                             |
| -------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| Kaggle Foundational Rules §4b | "Submissions may not use or incorporate information from **hand labeling or human prediction** of the validation dataset or test data records." | 禁止的是**人工標註/人工判讀** test；用模型產生的 pseudo-label 不是 hand labeling |
| Competition Rules §6b         | "Any form of plagiarism, unauthorized collaboration, or **unfair advantage** will result in disqualification."                                  | 沒有明確定義 unfair advantage                                                    |
| Competition Rules §1c         | 不得在參賽者之間共享程式                                                                                                                        | 不能用同學的 code                                                                |

**結論**：只用模型、不經人工的 transductive 方法（pseudo-label、TENT、FDA 風格轉換）**沒有被明文禁止**，Kaggle 上也很常見。

**2026-10-24 決定**：**先當作可以使用**，排入計畫執行；同時寄信向助教做最終確認。實作上的保護措施：

- 這些方法都做成**可以開關的設定**（例如 config 中的 `use_test_images: true/false`），不影響其他實驗。
- **一律保留一個不使用 test 影像的最佳模型與提交檔**，助教若回覆不行，直接換成這個版本。
- 報告附錄清楚揭露哪些步驟用到了 test 影像（只用影像本身，沒有任何人工標註）。

**2026-10-25 更新（0.3 修正）**：已確認可以使用 test 影像（不含任何人工標註）。第 4 版的做法與揭露事項（e04_implementation.md §12、§16）：

- 劣化影像以影像對比自動選出（低於**訓練集**對比的第 2 百分位，201 張），不依檔名；門檻只由訓練集決定，避免用 test 的區段資訊調參數。
- E27（FDA 外觀來源）、E42（pseudo-label）使用了這些影像；S8、S9 為對應提交。
- S1–S7 與五折 F0 **沒有使用 test 影像**；S4 也沒有使用。

**注意**：§4.3 已經看過 test 縮圖、計算整體影像統計量（對比、色偏），用來判斷天氣區段，§9.4 也會用這些統計量校準合成霧的參數。這些都只是調**整體 augmentation 參數**，沒有標註任何 pixel 或影像，一般不算 hand labeling，但要在報告中說明。**不要**把「4800–4999 是 Fog/Dust」這個資訊直接用在推論上（例如對這些檔名套用不同模型或後處理），這比較接近利用 test 的人工判讀，容易被認定為 unfair advantage。

### 12.7 開源授權（Foundational Rules §6c）

規則要求使用的開源 code 必須是 **OSI-approved、不限制商業使用** 的授權。目前看到的風險：


| 項目                                                    | 授權                                             | 狀態                                                        |
| --------------------------------------------------------- | -------------------------------------------------- | ------------------------------------------------------------- |
| smp、timm、transformers、mmsegmentation、albumentations | MIT / Apache-2.0                                 | 可用                                                        |
| Mask2Former（facebookresearch）                         | MIT                                              | 可用                                                        |
| DINOv2                                                  | Apache-2.0                                       | 可用                                                        |
| **SegFormer 官方 repo / `nvidia/segformer-*` 權重**     | NVIDIA Source Code License（**non-commercial**） | **可以使用**（2026-10-24 已確認）；報告中註明權重來源與授權 |
| **Depth Anything V2** Base/Large                        | CC-BY-NC-4.0                                     | 注意：Small 是 Apache-2.0，選 Small 或改用 pseudo-depth     |

**2026-10-24 更新**：已確認 SegFormer 的預訓練權重（`nvidia/segformer-*`）可以使用，不需要另外準備授權替代方案。報告附錄（Use of Third-party Resources）仍要列出權重來源與授權。Depth Anything V2 若使用，仍以 Small（Apache-2.0）為主。

---

## 13. 實驗設計與優化實驗清單

所有實驗都回報：**Full-Val mIoU / Hard-Val mIoU / Adverse-Val (Fog s3, Dust s3) / LOWO avg / per-class IoU / 訓練時間 / Params**。

**執行狀態（0.3 新增，2026-10-26）**：數字為 fold 0 官方分數（原始，未過濾），詳見 [02_experiment_log.md](02_experiment_log.md)。


| ID                                                             | 版本 | 狀態                  | 結果                                                                                   |
| ---------------------------------------------------------------- | ------ | ----------------------- | ---------------------------------------------------------------------------------------- |
| E00、E01                                                       | e01  | 完成                  | E01 0.5542，public 0.51930（S1）                                                       |
| E06、E06-s7                                                    | e02  | 完成                  | 30 epochs 對照組 0.5437；seed 雜訊約 0.005                                             |
| E07a / E07b                                                    | e02  | E07a 完成 / E07b 取消 | EfficientNet-B4 0.5634（+0.020）                                                       |
| E-L6                                                           | e02  | 完成                  | per-image Lovász 0.6020（+0.058）                                                     |
| E44                                                            | e02  | 完成                  | presence head +0.008（雜訊範圍），未採用                                               |
| E41                                                            | e02  | 完成                  | 存在性過濾 +0.0566（public +0.0609，S2）                                               |
| E08a / E08                                                     | e02  | 完成                  | B4 + Lovász 0.6321；五折平均 0.6542，public S3 0.61593 / S4 0.63026                   |
| E20a、E20b、E20c                                               | e03  | 完成                  | 合成天氣：Adverse-Val 最多 +0.056，public −0.0032（S5）；不採用                       |
| E25                                                            | e03  | 完成                  | 一致性 KL：全部下降；不採用                                                            |
| E40                                                            | e03  | 部分完成              | hflip +0.003；門檻重調與 multi-scale 未做                                              |
| F0                                                             | e04  | 完成                  | E08a + 10 epochs 微調 0.6394（+0.0073），public 0.62132（S6）；五折平均 0.6613，待提交 |
| E21、E27、E42                                                  | e04  | 完成（fold 0）        | Clean 與 F0 相同；public 都低於 F0（S7–S9）；不採用                                   |
| E09、E03–E05、E10–E17、E-L1~L5、E22–E24、E26、E30–E36、E43 | —   | 未執行                | 剩餘時間的優先順序見 §0.3.5                                                           |

### 13.1 Phase A — Baseline 與 Pipeline 驗證

> E00 / E01 的完整實作架構見 [e01_implementation.md](e01_implementation.md)。


| ID  | 實驗                                                                                                                | 變因       | 預期                                     |
| ----- | --------------------------------------------------------------------------------------------------------------------- | ------------ | ------------------------------------------ |
| E00 | RLE round-trip + 用 GT mask 產生 CSV 的本地 scoring                                                                 | —         | 本地 mIoU = 1.0，格式正確                |
| E01 | U-Net ResNet34, 原解析度, CE, 基本 aug                                                                              | baseline   | 重現 public UNet baseline → **M0 提交** |
| E09 | scale aug：只用原尺寸 crop vs [1.0, 2.0] vs [0.5, 2.0]（0.1 修正；原編號 E02，為避免與文件版本前綴 e02 混淆而改名） | 解析度     | 縮小是否值得用碎片的損失來換             |
| E03 | DeepLabV3+ R101                                                                                                     | 架構       | CNN 對照（1/4 輸出）                     |
| E04 | 同一 encoder：1/4 輸出 vs 1/2 輸出 vs 全解析度 U-Net decoder（0.1 新增）                                            | 輸出解析度 | 量化 1/4 輸出的實際損失                  |
| E05 | 1/4 輸出模型 + 全解析度 refinement head（0.1 新增）                                                                 | 架構       | 用低成本補回細節                         |

**E01 結果（0.2 新增）**：fold 0 驗證 0.5542、Public LB 0.51930，詳見 [e01_report.md](e01_report.md)。

**v2 新增的實驗（0.2 新增，詳見 [e02_implementation.md](e02_implementation.md)）**：


| ID          | 實驗                                              | 變因                       |
| ------------- | --------------------------------------------------- | ---------------------------- |
| E01-F1~F4   | E01 設定在 fold 1–4 訓練，取得 out-of-fold 預測  | 為 E41 提供門檻調整資料    |
| E06         | E01 設定 + 30 epochs + 資料快取（v2 的對照組）    | 訓練長度與工程改動         |
| E07a / E07b | E06 的 encoder 換成 EfficientNet-B4 / RegNetY-040 | Encoder                    |
| E08         | v2 最終組合                                       | 依 E44、E-L6、E07 結果決定 |

**v3、v4 新增的實驗（0.3 新增，詳見 [e03_implementation.md](e03_implementation.md)、[e04_implementation.md](e04_implementation.md)）**：


| ID                 | 實驗                                                                     | 變因                      |
| -------------------- | -------------------------------------------------------------------------- | --------------------------- |
| E20a / E20b / E20c | E08a + `RandomFog` / 校準合成（mask 深度，有洩漏）/ 校準合成（影像深度） | 合成天氣方法              |
| F0                 | E08a 再微調 10 epochs，不加劣化                                          | 第 4 版對照組（訓練步數） |
| E27                | F0 + 課程式 FDA（劣化 test 影像為外觀來源）                              | 真實外觀轉移              |

### 13.2 Phase B — 模型與 Loss


| ID      | 實驗                                                                   | 變因                          |
| --------- | ------------------------------------------------------------------------ | ------------------------------- |
| E10     | SegFormer-B2（ImageNet vs **Cityscapes** pretrained）                  | Pretrain 來源                 |
| E11     | SegFormer-B5 Cityscapes                                                | 模型大小                      |
| E12     | UPerNet ConvNeXt-B                                                     | CNN vs Transformer            |
| E13     | Mask2Former Swin-B（時間允許）                                         | Mask classification           |
| E14     | DINOv2-B frozen / fine-tune + UPerNet                                  | Foundation feature robustness |
| E-L1~L5 | 在最佳模型上比較 CE / weighted CE / OHEM / Focal / Dice / Lovász 組合 | Loss                          |
| E-L6    | Per-image Lovász（`classes="all"`）vs batch-level Lovász（0.1 新增） | Loss 與 metric 的一致性       |
| E15     | EMA on/off；Poly vs Cosine                                             | 最佳化細節                    |
| E16     | Hue 範圍 {0, ±5, ±15}、ToGray on/off、降飽和度 on/off（0.1 新增）    | 顏色 augmentation             |
| E17     | Rotation：無 / ±5° / ±10°（0.1 新增）                              | 幾何 augmentation             |

### 13.3 Phase C — Robustness / Hard Image


| ID  | 實驗                                                                                                                 | 變因            | 主要觀察指標        |
| ----- | ---------------------------------------------------------------------------------------------------------------------- | ----------------- | --------------------- |
| E20 | 不同天氣合成方法（none / Albu / physics+pseudo-depth / physics+DA-depth）                                            | 合成品質        | Adverse-Val、LOWO   |
| E21 | Severity curriculum vs 固定 severity（0.3 修正：實作為從 E08a 微調，比例 0 → 0.3、severity 上限 2 → 5，對照組 F0） | 課程學習        | Adverse-Val、Public |
| E22 | AugMix + JSD                                                                                                         | consistency     | Adverse-Val         |
| E23 | OHEM ratio {0.25, 0.5}、hardness-weighted sampler α ∈ {0, 1, 2}                                                    | Hard mining     | Hard-Val            |
| E24 | Rare Class Sampling + ClassMix                                                                                       | 不平衡          | Rare-class IoU      |
| E25 | **Clean→Adverse consistency KD**（EMA teacher vs frozen B5 teacher；λ_c ∈ {0.5, 1, 2}）                           | 自我蒸餾        | Adverse-Val、LOWO   |
| E26 | RobustNet ISW（CNN backbone）                                                                                        | Style whitening | LOWO                |

### 13.4 Phase D — 蒸餾與 Ensemble


| ID  | 實驗                                                                    | 變因          |
| ----- | ------------------------------------------------------------------------- | --------------- |
| E30 | Teacher ensemble（E11 + E12 [+ E13]）+ TTA                              | Ensemble 上限 |
| E31 | Student B2 ← ensemble，Pixel KD only（T ∈ {1, 2, 4}，α ∈ {0.5, 1}） | KD            |
| E32 | E31 + CWD                                                               | CWD           |
| E33 | E32 + adverse-input KD（teacher 看 clean，student 看 adverse）          | Hard-image KD |
| E34 | E33 + hardness-aware / confidence-gated KD weight                       | KD 加權       |
| E35 | Student B5 ← ensemble（同尺寸 self-distillation / Born-Again）         | Student 容量  |
| E36 | 最終 ensemble：teachers + distilled students                            | 最終提交候選  |

### 13.5 Phase E — Test-time 與 test 影像自我訓練


| ID  | 實驗                                                                                                  | 條件                                                                                                              |
| ----- | ------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| E40 | TTA 組合（hflip / 放大 scales 1.0–2.0）                                                              | 必做                                                                                                              |
| E41 | 類別層級存在性門檻 A_c / τ_c / p_c sweep（逐類）；對照組：刪除小 component（預期會變差）（0.1 修正） | 必做（§3.2）                                                                                                     |
| E42 | Pseudo-label self-training（τ ∈ {0.9, 0.95}，1–2 輪）                                              | 0.3 修正：已執行一輪（CBST 式類別門檻、全域至少 0.6，課程式比例 0 → 0.25）；public 比 F0 低 0.0005，第二輪低優先 |
| E43 | TENT / norm-stat adaptation                                                                           | 0.3 修正：低優先                                                                                                  |
| E44 | Auxiliary class-presence head（16-way BCE）＋ 存在性過濾                                              | 必做（§3.2）                                                                                                     |

### 13.6 結果表格模板（報告用）


| Exp | Model        | Params | Full-Val | Hard-Val | Fog-s3 | Dust-s3 | LOWO | Public LB | Notes    |
| ----- | -------------- | -------- | ---------- | ---------- | -------- | --------- | ------ | ----------- | ---------- |
| E01 | UNet-R34     | 24M    |          |          |        |         |      |           | baseline |
| E11 | SegFormer-B5 | 85M    |          |          |        |         |      |           |          |
| E30 | Ensemble     | —     |          |          |        |         |      |           | teacher  |
| E33 | SF-B2 (KD)   | 27M    |          |          |        |         |      |           | student  |

### 13.7 Ablation 範例（最終模型）


| 設定              | Full-Val | Adverse-Val | Δ |
| ------------------- | ---------- | ------------- | ---- |
| Final             |          |             | — |
| − Weather synth  |          |             |    |
| − Consistency KD |          |             |    |
| − Ensemble KD    |          |             |    |
| − Lovász        |          |             |    |
| − TTA            |          |             |    |

---

## 14. 評估與 Error Analysis

### 14.1 評估器

```python
class SegMetric:
    """Official per-image score (empty-vs-empty = 1.0, see §3.2) plus a
    dataset-level confusion matrix for diagnostics."""
    def __init__(self, num_classes=16, ignore_index=255): ...
    def update(self, pred, gt): ...            # pred, gt: H x W int arrays
    def official_score(self): ...              # Kaggle metric, used for model selection
    def dataset_miou(self): ...                # diagnostic only
    def per_class_iou(self): ...
    def confusion_matrix(self, normalize="true"): ...
```

### 14.2 要產生的圖表（英文）


| Figure                      | 內容                                                                    |
| ----------------------------- | ------------------------------------------------------------------------- |
| `fig_loss_curve.png`        | Train / Val loss vs epoch                                               |
| `fig_miou_curve.png`        | Val mIoU（Full / Hard / Adverse）vs epoch                               |
| `fig_lr_schedule.png`       | Learning rate vs iteration                                              |
| `fig_per_class_iou_bar.png` | 各模型 per-class IoU 並排比較                                           |
| `fig_confusion_matrix.png`  | Row-normalized confusion matrix（16×16）                               |
| `fig_miou_vs_severity.png`  | mIoU vs corruption severity（Fog / Dust / Rain / Snow），每個模型一條線 |
| `fig_miou_by_weather.png`   | 各天氣分組 mIoU（含 LOWO）                                              |
| `fig_miou_vs_hardness.png`  | Per-image mIoU vs hardness score scatter + 趨勢線                       |
| `fig_failure_gallery.png`   | 最差 12 張：Image / GT / Pred / Error map                               |
| `fig_kd_comparison.png`     | Teacher / Student / Student+KD 的 mIoU 與 Params 比較                   |
| `fig_test_predictions.png`  | Test Dust/Fog 影像的預測視覺化（定性）                                  |

### 14.3 Error Analysis 方向

- **混淆對**：從 confusion matrix 找出前 5 個最常混淆的類別對。預期主要在**同一大類內**：樹 5 類（1/5/7/11/14）、房屋 4 類（4/9/10/15，加上部分屬於 class 0 的背景房屋），以及 ground-misc（3）與 road（2）/ driveway（8）（0.1 修正）。
  - 0.2 修正（E01 實測）：同大類內的錯誤只佔 42.8%，**跨大類佔 57.2%**。最主要的是 roof-D → sky/bg（69%）、house-B → sky/bg（26%）、tree-D → tree-A（65%）。房屋與背景的混淆需要更多 context，不能只靠細部紋理。
- **大類層級分析**：把 16 類合併成天空/樹/地面/房屋/其他 5 個大類，分開計算「大類錯誤」與「細類錯誤」的比例，判斷要加強的是 context 還是細部紋理。
- **錯誤位置**：error map 集中在邊界 → 考慮 boundary loss / 更高解析度；集中在遠景 → 霧天合成要加強遠景遮蔽。
- **細物件**：電線 / 桿子的 recall → 高解析度推論、HRNet、sliding window。
- 每個發現都要對應一個改進實驗（報告 Error Analysis & Model Improvements 5%）。

---

## 15. Leaderboard 與提交策略

- **每天 5 次**，Public 只佔 80% test、Private 20%（Final = 0.8 Public + 0.2 Private，Public 權重很高，但還是要避免 overfit Public）。
- 選模**以本地 CV（Full + Adverse + LOWO）為主**，Public LB 只當確認用。
- 每次提交的 description 寫實驗 ID + 本地 CV 數字，例如 `E33 | SF-B2 KD | CV 0.xxx | adv 0.xxx | TTA hflip+ms`。
- 建立 `submissions/log.csv` 記錄：日期、實驗 ID、本地 CV、Public LB。用來估計 CV↔LB 的相關性，也可以藉此**推斷 test 中 Dust/Fog 的影響**（Adverse-Val 提升的模型如果 LB 也提升，代表方向正確）。
- 若 Kaggle 允許選擇 final submission，選 2 個：**最高 CV 的 robust ensemble** ＋ **最高 Public LB**。
- **最後期限前 2 天停止新實驗**，只做提交與報告。

**0.3 修正（實際做法）**：

- 本地 CV 中，**Adverse-Val（合成）不能用來選模**：兩次與 public 方向不一致（§0.3.4 第 1 項）；LOWO 未建立。選模以 fold 0 clean（過濾後）為主。
- Fog / Dust 相關的判斷只用「與既有提交只差一個變因」的 public 比較（S5 vs S3、S6–S9 vs S3 / F0），並以 $\Delta_{\text{Fog/Dust}} \approx (\Delta_{\text{public}} - 0.8\,\Delta_{\text{local}}) / 0.2$ 粗估方向（e03_report.md §2）；0.003 以內的差距視為雜訊。
- `submissions/log.csv` 已記錄 S1–S9（日期、實驗、本地分數、public、Kaggle ref）。每次提交前先詢問使用者。
- Final submission 候選：public 最高的五折版本（目前為 S4，五折 F0 待比較），以及一個不使用 test 影像的版本（兩者目前相同）。

---

## 16. 運算環境


| 環境                                    | 規格                                                                | 建議用途                                                |
| ----------------------------------------- | --------------------------------------------------------------------- | --------------------------------------------------------- |
| 本機 MacBook（Apple M5 Pro, 48GB, MPS） | PyTorch MPS backend；部分 op（例如某些 deformable attention）不支援 | EDA、資料前處理、debug、小模型（B0/UNet）快速實驗、推論 |
| **Kaggle Notebook GPU**                 | T4×2 或 P100（每週有 GPU 時數上限，以帳號頁面為準）                | 主要訓練；資料就在 Kaggle，免下載                       |
| Google Colab / 實驗室 GPU               | 視可用資源                                                          | Teacher 大模型（B5 / ConvNeXt-B / Mask2Former）         |

- 環境：Python 3.11、PyTorch ≥ 2.3、`segmentation-models-pytorch`、`timm`、`transformers`、`albumentations`、`opencv-python`、`pandas`、`matplotlib`、`seaborn`。
- 用 `requirements.txt` 固定版本；MPS 上 AMP 用 `torch.autocast("mps", dtype=torch.float16)`，不支援的 op 設 `PYTORCH_ENABLE_MPS_FALLBACK=1`。
- Teacher soft label：需要全解析度（0.1 修正）。16×800×600 fp16 每張 15.4 MB、4000 張約 61 GB，太大；改成**訓練時線上推論 teacher**，或只快取 top-2 類別 ID + 機率（uint8，每張約 1.9 MB、共約 7.7 GB）。

---

## 17. 時程規劃

> 0.2 修正：Setup、EDA、E01 與第一次提交已在 10/24 完成，v2（存在性過濾 + 模型改進）提前到 10/25–10/31。
>
> 0.3 修正：v2（10/24）、v3 合成天氣（10/25）、v4 劣化影像微調（10/26）都已完成，比原計畫提前約三週。原本 11/10 起的 Robustness 區段已執行完畢且不採用；剩餘時間改為五折 F0、TTA、第二種模型與 ensemble（§0.3.5）。Kaggle GPU 每週有時數上限（10/31 重置），第二種模型的五折訓練需要跨週規劃。

```mermaid
gantt
    title HW2 UAV Segmentation Timeline (2026, updated 10/26)
    dateFormat YYYY-MM-DD
    axisFormat %m/%d
    section Done
    Env, data, EDA, E01, first submission       :done, a1, 2026-10-23, 2d
    v2: presence filter, E06-E08, S2-S4         :done, b1, 2026-10-24, 1d
    v3: synthetic Fog/Dust, E20-E25, E40, S5    :done, d1, 2026-10-25, 1d
    v4: F0, E21, E27, E42, S6-S9                :done, d2, 2026-10-26, 1d
    section Next
    5-fold F0 thresholds + submission           :g1, 2026-10-27, 2d
    hflip TTA + re-tuned thresholds             :g2, 2026-10-28, 3d
    section Second model and ensemble
    Second model on fold 0 (40 ep)              :c1, 2026-10-31, 7d
    Second model 5 folds + ensemble (E30)       :c2, after c1, 10d
    Distillation (optional, E31-E35)            :e2, after c2, 7d
    section Final
    Final thresholds, TTA, final submission     :f1, 2026-12-01, 10d
    Report writing + zip packaging              :f2, 2026-11-20, 22d
    Kaggle deadline (23:59:00)                  :milestone, 2026-12-13, 0d
```

---

## 18. 報告對照表（Report Mapping）


| 報告章節（比重）                        | 對應本文件          | 對應實驗 / 圖表                                                                            |
| ----------------------------------------- | --------------------- | -------------------------------------------------------------------------------------------- |
| Dataset Exploration (5%)                | §4, §9.1          | EDA 圖表全部                                                                               |
| Preprocessing & Augmentation (10%)      | §9.3, §9.4        | E09, E20–E22；augmentation 範例圖                                                         |
| Model Architecture (10%)                | §6, §10           | 架構圖（英文）、§10.2 細節表                                                              |
| Loss & Optimization (5%)                | §11                | E-L1~L5、`fig_lr_schedule.png`                                                             |
| Training Process & Hyperparameters (5%) | §9.2, §11.2–11.3 | Hyperparameter 表、loss/mIoU curves                                                        |
| Comparison of Approaches (10%)          | §13                | 結果總表、`fig_per_class_iou_bar.png`、`fig_miou_vs_severity.png`、`fig_kd_comparison.png` |
| Error Analysis & Improvements (5%)      | §14.3              | confusion matrix、failure gallery、改善實驗                                                |
| Code（30%）                             | §7.3, §8          | `main.py`、logs、`fig/`                                                                    |

---

## 19. 風險與檢查清單

### 19.1 風險


| 風險                                                             | 影響                             | 對策                                                                                                                                                                                     |
| ------------------------------------------------------------------ | ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| RLE 方向錯（row vs column-major）                                | 分數接近 0                       | 直接複製官方 `rle_encode` + round-trip test + E00                                                                                                                                        |
| 空類別沒寫 `"none"`，或在空類別上預測出雜點                      | 提交失敗；該類 IoU 從 1.0 掉到 0 | 照官方規定寫 `"none"`；後處理 + 存在性過濾（§3.2）                                                                                                                                      |
| 授權（Foundational Rules §6c）                                  | 理論上可能被判違規               | SegFormer 權重已確認可用（§12.7）；報告附錄列出所有權重與程式的授權                                                                                                                     |
| 預測 mask 沒 resize 回原尺寸                                     | 提交錯誤                         | `predict` 統一 resize logits 回 test 原尺寸                                                                                                                                              |
| 合成霧和真實 Dust/Fog 差太多                                     | Robustness 提升不明顯            | 多種合成方法 + 用 test 影像目視比對（只看、不標註）調參數；以 Public LB 驗證方向。**0.3：已發生**（E20c、E21 public 未改善），合成天氣不放入最終模型                                     |
| 使用 test 影像（pseudo-label / FDA / TENT）被判 unfair advantage | 成績作廢                         | 規則沒有明文禁止（§12.6）；先當作可用並寄信確認；做成可開關並保留不使用 test 影像的備案提交。**0.3：已確認可用**（2026-10-25）；撰寫時最佳的 S4 不使用 test 影像（最新的 S17 也不使用） |
| 依標註產生輸入的 augmentation 造成標註洩漏（0.3 新增）           | 本地分數偏高、誤判方法效益       | 第 3 版合成曾從 mask 推得深度；改為只依影像並加測試。新的 augmentation 都檢查「輸出與 mask 無關」                                                                                        |
| 合成驗證集與 public 不一致（0.3 新增）                           | 選錯模型                         | Adverse-Val 只作參考；Fog / Dust 的判斷以單一變因的 public 比較為準（§15）                                                                                                              |
| 差距小於雜訊的比較（0.3 新增）                                   | 採用無效的改動                   | seed 雜訊約 0.005；差距 < 0.01 需要多個 fold 或 public 確認                                                                                                                              |
| 運算資源不足                                                     | 大 teacher 練不完                | 優先 SegFormer-B5；Mask2Former 視時間；soft label 快取                                                                                                                                   |
| 只看 Public LB 選模                                              | Private 掉分                     | 以 CV 為主，見 §15                                                                                                                                                                      |
| 截止時間（Kaggle 23:59:00 早一分鐘）                             | 漏交                             | 12/12 前完成最終提交                                                                                                                                                                     |

### 19.2 繳交前檢查清單

- [ ]  Kaggle team name = 學號
- [ ]  最終 CSV：1000 rows + header、17 欄、檔名 `4000.png`–`4999.png`
- [ ]  已在 Kaggle 選定 final submission
- [ ]  `學號_姓名_HW2.zip` 內含 `report.pdf`、`code/`、`fig/`（**格式錯扣 10 分**）
- [ ]  `code/` 有 main script / notebook、comment 完整、可從頭重現
- [ ]  `fig/` 有 training / evaluation log 或截圖、loss curve、mIoU curve
- [ ]  報告涵蓋 §18 所有章節，圖表文字使用英文
- [ ]  報告中有說明是否使用 test 影像（及其合規性）

---

## 20. References

1. O. Ronneberger et al., *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI 2015. [arXiv:1505.04597](https://arxiv.org/abs/1505.04597)
2. L.-C. Chen et al., *Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation (DeepLabV3+)*, ECCV 2018. [arXiv:1802.02611](https://arxiv.org/abs/1802.02611)
3. J. Wang et al., *Deep High-Resolution Representation Learning for Visual Recognition (HRNet)*, TPAMI 2020. [arXiv:1908.07919](https://arxiv.org/abs/1908.07919)
4. E. Xie et al., *SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers*, NeurIPS 2021. [arXiv:2105.15203](https://arxiv.org/abs/2105.15203)
5. T. Xiao et al., *Unified Perceptual Parsing for Scene Understanding (UPerNet)*, ECCV 2018. [arXiv:1807.10221](https://arxiv.org/abs/1807.10221)
6. Z. Liu et al., *A ConvNet for the 2020s (ConvNeXt)*, CVPR 2022. [arXiv:2201.03545](https://arxiv.org/abs/2201.03545)
7. B. Cheng et al., *Masked-attention Mask Transformer for Universal Image Segmentation (Mask2Former)*, CVPR 2022. [arXiv:2112.01527](https://arxiv.org/abs/2112.01527)
8. M. Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*, TMLR 2024. [arXiv:2304.07193](https://arxiv.org/abs/2304.07193)
9. Y. Lyu et al., *UAVid: A Semantic Segmentation Dataset for UAV Imagery*, ISPRS J. 2020. [arXiv:1810.10438](https://arxiv.org/abs/1810.10438)
10. L. Wang et al., *UNetFormer: A UNet-like Transformer for Efficient Semantic Segmentation of Remote Sensing Urban Scene Imagery*, ISPRS J. 2022. [arXiv:2109.08937](https://arxiv.org/abs/2109.08937)
11. G. Rizzoli et al., *SynDrone – Multi-modal UAV Dataset for Urban Scenarios*, ICCVW 2023. [arXiv:2308.10491](https://arxiv.org/abs/2308.10491)
12. *FlyAwareV2: A Multimodal Cross-Domain UAV Dataset for Urban Scene Understanding*, 2025. [arXiv:2510.13243](https://arxiv.org/abs/2510.13243)
13. S. Shah et al., *AirSim: High-Fidelity Visual and Physical Simulation for Autonomous Vehicles*, FSR 2017. [arXiv:1705.05065](https://arxiv.org/abs/1705.05065)
14. C. Sakaridis et al., *ACDC: The Adverse Conditions Dataset with Correspondences for Semantic Driving Scene Understanding*, ICCV 2021. [arXiv:2104.13395](https://arxiv.org/abs/2104.13395)
15. D. Hendrycks, T. Dietterich, *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations*, ICLR 2019. [arXiv:1903.12261](https://arxiv.org/abs/1903.12261)
16. D. Hendrycks et al., *AugMix*, ICLR 2020. [arXiv:1912.02781](https://arxiv.org/abs/1912.02781)
17. A. Buslaev et al., *Albumentations: Fast and Flexible Image Augmentations*, Information 2020. [arXiv:1809.06839](https://arxiv.org/abs/1809.06839)
18. S. Choi et al., *RobustNet: Improving Domain Generalization in Urban-Scene Segmentation via Instance Selective Whitening*, CVPR 2021. [arXiv:2103.15597](https://arxiv.org/abs/2103.15597)
19. L. Hoyer et al., *DAFormer*, CVPR 2022. [arXiv:2111.14887](https://arxiv.org/abs/2111.14887)
20. L. Hoyer et al., *HRDA*, ECCV 2022. [arXiv:2204.13132](https://arxiv.org/abs/2204.13132)
21. L. Hoyer et al., *MIC: Masked Image Consistency for Context-Enhanced Domain Adaptation*, CVPR 2023. [arXiv:2212.01322](https://arxiv.org/abs/2212.01322)
22. Y. Yang, S. Soatto, *FDA: Fourier Domain Adaptation for Semantic Segmentation*, CVPR 2020. [arXiv:2004.05498](https://arxiv.org/abs/2004.05498)
23. D. Wang et al., *Tent: Fully Test-time Adaptation by Entropy Minimization*, ICLR 2021. [arXiv:2006.10726](https://arxiv.org/abs/2006.10726)
24. G. Hinton et al., *Distilling the Knowledge in a Neural Network*, 2015. [arXiv:1503.02531](https://arxiv.org/abs/1503.02531)
25. Y. Liu et al., *Structured Knowledge Distillation for Semantic Segmentation*, CVPR 2019. [arXiv:1903.04197](https://arxiv.org/abs/1903.04197)
26. C. Shu et al., *Channel-wise Knowledge Distillation for Dense Prediction*, ICCV 2021. [arXiv:2011.13256](https://arxiv.org/abs/2011.13256)
27. Q. Xie et al., *Self-training with Noisy Student Improves ImageNet Classification*, CVPR 2020. [arXiv:1911.04252](https://arxiv.org/abs/1911.04252)
28. M. Berman et al., *The Lovász-Softmax Loss*, CVPR 2018. [arXiv:1705.08790](https://arxiv.org/abs/1705.08790)
29. T.-Y. Lin et al., *Focal Loss for Dense Object Detection*, ICCV 2017. [arXiv:1708.02002](https://arxiv.org/abs/1708.02002)
30. L. Yang et al., *Depth Anything V2*, NeurIPS 2024. [arXiv:2406.09414](https://arxiv.org/abs/2406.09414)

**Libraries**：[segmentation_models.pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) ・ [timm](https://github.com/huggingface/pytorch-image-models) ・ [transformers](https://github.com/huggingface/transformers) ・ [mmsegmentation](https://github.com/open-mmlab/mmsegmentation) ・ [albumentations](https://github.com/albumentations-team/albumentations) ・ [AirSim](https://github.com/microsoft/AirSim)

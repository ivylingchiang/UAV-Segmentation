# 01 資料集說明（UAV_dataset）

> 競賽：[2026 NCKU EE ML UAV Segmentation (Kaggle)](https://www.kaggle.com/competitions/2026-ncku-ee-ml-uav-segmentation/overview)
> 文件建立日期：2026-10-24
> 資料位置：`datasets/UAV_dataset/`（由 `kaggle competitions download` 取得）
> 統計與圖表產生程式：[src/eda/dataset_eda.py](../src/eda/dataset_eda.py)，所有數字存於 [figures/dataset/stats.json](figures/dataset/stats.json)

本文件只描述資料集本身：結構、標籤類別、統計特性、train 與 test 的差異，以及針對資料與評分指標做的分析實驗。模型與訓練策略請見 [00_implementation_plan.md](00_implementation_plan.md)。

---

## 目錄

1. [Overview](#1-overview)
2. [檔案結構與格式](#2-檔案結構與格式)
3. [天氣分段](#3-天氣分段)
4. [標籤類別](#4-標籤類別)
5. [類別統計](#5-類別統計)
6. [Mask 的細節特性](#6-mask-的細節特性)
7. [連續 frame 與資料切分](#7-連續-frame-與資料切分)
8. [Train 與 Test 的分佈差異](#8-train-與-test-的分佈差異)
9. [評分指標相關實驗](#9-評分指標相關實驗)
10. [重點整理與對實作的影響](#10-重點整理與對實作的影響)
11. [重現方式](#11-重現方式)

---

## 1. Overview

| 項目 | 內容 |
| --- | --- |
| 來源 | Unreal Engine 合成的 UAV（無人機）空拍影像，郊區住宅場景；外觀與天氣種類符合 Microsoft AirSim 的 Neighborhood 環境（推測） |
| 任務 | 16 類 semantic segmentation，mask 的 pixel 值 0–15 |
| 訓練集 | 4000 張 RGB 影像 + 4000 張灰階 mask |
| 測試集 | 1000 張 RGB 影像（沒有 mask） |
| 解析度 | 全部 800×600（寬×高） |
| 天氣 | Train：Normal / Rain / Snow / Fallen；Test：另外多了 **Fog / Dust**（共 200 張，佔 test 20%） |
| 大小 | zip 3.78 GB，解壓後 9000 個 PNG |
| 評分 | 每張影像 16 類各算 IoU（GT 與預測都沒有該類時記 1.0），再對類別與影像平均 |

```mermaid
flowchart LR
    subgraph Train["train/ (4000, labeled)"]
        direction TB
        T1["0-999<br/>Normal"]
        T2["1000-1999<br/>Rain"]
        T3["2000-2999<br/>Snow"]
        T4["3000-3999<br/>Fallen leaves"]
    end
    subgraph Test["test/ (1000, unlabeled)"]
        direction TB
        S1["4000-4799<br/>Seen weather<br/>(Normal/Rain/Snow/Fallen)"]
        S2["4800-4899<br/>Fog (unseen)"]
        S3["4900-4999<br/>Dust (unseen)"]
    end
    Train -- "train model" --> M["Segmentation model"]
    M -- "predict 800x600 masks" --> Test
    Test -- "RLE per class" --> CSV["submission.csv<br/>Public ~80% / Private ~20%"]
```

> 上圖：資料集的整體結構。Train 依檔名每 1000 張一種天氣；Test 前 800 張是訓練時看過的四種天氣，最後 200 張是沒看過的 Fog 和 Dust。分段方式是由本文件的分析得出（§3），Kaggle 頁面沒有提供。

---

## 2. 檔案結構與格式

```
datasets/UAV_dataset/
├── train/
│   ├── imgs/      0.png ... 3999.png     RGB, 800x600
│   └── masks/     0.png ... 3999.png     8-bit grayscale (L), 800x600, values 0-15
└── test/
    └── imgs/      4000.png ... 4999.png  RGB, 800x600
```

**完整性檢查（全部通過）**

| 檢查項目 | 結果 |
| --- | --- |
| Zip 完整性 | 3,777,824,953 bytes，與伺服器回報一致；`unzip -t` 無錯誤 |
| 張數 | train/imgs 4000、train/masks 4000、test/imgs 1000，沒有其他檔案 |
| 檔名對應 | train image 與 mask 檔名完全一致 |
| 尺寸 | 9000 張全部 800×600，image 與 mask 逐張比對無不一致 |
| 通道 | image 為 RGB；mask 為單通道 8-bit |
| Mask 值 | 恰好是 {0, 1, …, 15}，**沒有 ignore / void label（例如 255）** |
| RLE round-trip | 用官方 `rle_encode`（column-major）編碼 50 張 mask 的全部類別，再 decode 回來，與原 mask 完全相同 |

---

## 3. 天氣分段

檔名本身不含天氣資訊，但依縮圖目視與色彩統計可以確定：**train 與 test 都是依檔名區段排列天氣**。

| 檔名區段 | 天氣 | 外觀特徵 |
| --- | --- | --- |
| 0–999 | Normal | 晴天，暖色天空 |
| 1000–1999 | Rain | 路面濕、有積水與倒影 |
| 2000–2999 | Snow | 地面、屋頂、樹木積雪，整體較亮、飽和度較低 |
| 3000–3999 | Fallen | 空中有飄落的葉片（對應 AirSim 的 MapleLeaf 天氣） |
| 4000–4799 | Normal / Rain / Snow / Fallen | 推測各約 200 張，依序排列 |
| **4800–4899** | **Fog** | 偏藍紫色的霧，常有體積光（god rays），**不是白霧** |
| **4900–4999** | **Dust** | 很濃的紅褐色沙塵，遠景幾乎完全被遮住 |

![Training samples for each weather condition](figures/dataset/sample_grid.png)

> 上圖：四種訓練天氣各一張範例，依序是原圖、彩色化的 mask（顏色對照見 §4）、疊圖。Rain 可以看到路面的倒影；Snow 整體偏白；Fallen 的天空中有葉片。

![Test samples](figures/dataset/test_samples.png)

> 上圖：test 範例。上排是訓練時看過的天氣；下排是沒看過的 Fog（4810、4850）和 Dust（4910、4960）。Fog 偏藍紫、對比低；Dust 是整片紅褐色，遠方的房子幾乎看不見，比 Fog 更難。

**區段邊界的統計佐證**（每 20 張取平均，對比 = 縮到 80×60 後 RGB 值的標準差）：

| 區段 | 對比 | Blue − Red |
| --- | --- | --- |
| 4700–4799 | 0.28–0.35 | −0.07 ~ −0.01 |
| 4800–4899 | 0.17–0.20 | +0.04 ~ +0.06 |
| 4900–4999 | 0.14–0.16 | −0.11 ~ −0.09 |

在 4800 和 4900 兩個位置數值都有明顯跳變，所以區段邊界很明確。

> 注意：這個分段只用來分析資料與設計 augmentation。推論時**不應該**根據檔名對 4800–4999 套用不同的模型或後處理，這比較接近人工判讀 test，可能被認定為 unfair advantage（見 00_implementation_plan.md §12.6）。

---

## 4. 標籤類別

Kaggle 只提供類別 ID，沒有名稱。下表名稱是對照 mask 與原圖**自行判讀**的結果，報告中要註明是自訂名稱。

這份資料集的類別不是「一種物體一類」：mask 的 ID 看起來是依 3D 模型（mesh）分配的，所以**同樣是樹，依樹種被拆成 5 類；房屋被拆成 4 類**。class 3 則是多種地面物件混在一起。這是本資料集最需要注意的特性。

| ID | 名稱 | 內容描述 | 大類 |
| --- | --- | --- | --- |
| 0 | sky/bg | 天空，以及部分沒有獨立標籤的背景物件（例如某些石牆、部分屋頂） | 天空/背景 |
| 1 | tree-A | 最常見的大型闊葉樹樹冠 | 樹 |
| 2 | road | 柏油道路 | 地面 |
| 3 | ground-misc | 草地、人行道，以及電線桿與電線 | 地面（混合） |
| 4 | house-A | 房屋（含屋頂與牆面）樣式 A | 房屋 |
| 5 | tree-B | 闊葉樹樣式 B，常為單獨的一棵樹 | 樹 |
| 6 | hedge | 樹籬、灌木叢 | 植被 |
| 7 | conifer | 針葉樹（松樹類） | 樹 |
| 8 | driveway | 房屋旁的車道、鋪面區塊 | 地面 |
| 9 | house-B | 房屋樣式 B（多為牆面） | 房屋 |
| 10 | house-C | 房屋樣式 C | 房屋 |
| 11 | tree-C | 行道樹、較小的樹 | 樹 |
| 12 | fence | 木柵欄 | 結構物 |
| 13 | car | 停放的汽車 | 車輛 |
| 14 | tree-D | 樹葉較茂密的樹樣式 D | 樹 |
| 15 | roof-D | 房屋樣式 D 的屋頂 | 房屋 |

![Class palette](figures/dataset/class_legend.png)

> 上圖：本文件所有彩色 mask 使用的調色盤。

![Per-class examples](figures/dataset/class_gallery.png)

> 上圖：每一類各取一張範例，左邊是原圖，右邊把該類 pixel 標成紅色、其他部分調暗。可以看到 tree-A、tree-B、tree-C、tree-D、conifer 都是樹，只是樹種不同；house-A、house-B、house-C、roof-D 都是房屋的一部分。模型必須學會依外觀（葉形、顏色、房屋材質）區分這些細類，而不只是辨認「樹」或「房屋」。

---

## 5. 類別統計

### 5.1 Pixel 佔比與出現頻率

類別 ID 恰好依 pixel 佔比由大到小排列。

| ID | 名稱 | Pixel % | 出現在幾 % 影像 | Connected components 數 | 其中 < 50 px 的比例 |
| --- | --- | --- | --- | --- | --- |
| 0 | sky/bg | 32.98 | 100.0 | 3,435,267 | 97.5% |
| 1 | tree-A | 23.88 | 100.0 | 3,516,621 | 97.7% |
| 2 | road | 13.21 | 84.2 | 269,448 | 94.9% |
| 3 | ground-misc | 8.78 | 99.5 | 3,258,044 | 97.7% |
| 4 | house-A | 4.77 | 86.9 | 305,912 | 93.1% |
| 5 | tree-B | 4.61 | 82.6 | 527,943 | 92.9% |
| 6 | hedge | 3.22 | 89.7 | 258,497 | 88.9% |
| 7 | conifer | 2.00 | 60.3 | 156,189 | 92.6% |
| 8 | driveway | 1.60 | 80.3 | 174,341 | 92.4% |
| 9 | house-B | 1.06 | 63.8 | 122,479 | 88.7% |
| 10 | house-C | 1.03 | 51.0 | 58,951 | 92.4% |
| 11 | tree-C | 0.82 | 49.2 | 51,685 | 87.8% |
| 12 | fence | 0.59 | 72.0 | 73,406 | 87.0% |
| 13 | car | 0.53 | 77.1 | 38,078 | 76.9% |
| 14 | tree-D | 0.48 | 35.8 | 35,269 | 93.5% |
| 15 | roof-D | 0.45 | 45.2 | 32,875 | 87.1% |

（connected components 以 8-connectivity 計算，統計範圍是全部 4000 張 train mask。）

![Class distribution](figures/dataset/class_distribution.png)

> 上圖左：各類 pixel 佔比（log 軸）。前三類（sky/bg、tree-A、road）就佔了 70%；最後 8 類都不到 2%。右：各類出現在多少比例的影像中。pixel 佔比小不代表少見，例如 car 只佔 0.53% 的 pixel，卻出現在 77% 的影像裡；fence 佔 0.59%，出現率 72%。

**重點**：在官方的 per-image metric 下，每個類別的權重相同。car、fence 這類「pixel 少但常出現」的類別，對分數的影響跟 sky 一樣大。

### 5.2 每張影像的類別數

| 統計 | 值 |
| --- | --- |
| 最少 | 2 |
| 平均 | 11.78 |
| 中位數 | 13 |
| 最多 | 16 |
| 平均不存在的類別數 | 4.22（約佔 26% 的 (影像, 類別) 組合） |

![Classes per image](figures/dataset/classes_per_image.png)

> 上圖：每張訓練影像包含的類別數分佈。分佈是雙峰的：主峰在 12–16 類（15 類最多），另外有約 300 張只有 3 類，多半是鏡頭朝向天空或樹冠的畫面（例如 class gallery 中 class 0 的範例，只看得到天空、樹與少量地面）。這類影像有 13 個類別不存在，分數幾乎完全取決於「不要預測出不存在的類別」。整體平均每張有 4.2 個類別不存在：只要這些類別一個 pixel 都不預測，就能拿到 IoU = 1.0；反之預測出任何雜點就是 0。

### 5.3 各天氣的類別分佈

![Class statistics by weather](figures/dataset/class_by_weather.png)

> 上圖：上方是各天氣的 pixel 佔比，下方是各天氣的類別出現頻率。sky/bg 在四種天氣都約 33%，代表取景方式相同。Snow 的 tree-A 較少（19.9% vs 約 25%）、road 較多（16.3%），可能是積雪讓部分樹冠看起來不同，或是取景路線差異。Snow 影像中大部分類別的出現頻率都比較高（例如 house-B 77% vs 約 60%）。整體來說四種天氣的類別組成差異不大，所以天氣主要影響外觀而不是內容。

### 5.4 空間分佈

![Spatial prior](figures/dataset/spatial_prior.png)

> 上圖：每一類在影像各位置出現的機率（4000 張平均，越亮代表越常出現）。sky/bg 集中在上方，road、driveway、ground-misc 集中在下方，房屋與 hedge 在中間的水平帶。這是很強的位置先驗，所以 augmentation **不應使用 vertical flip**；也說明 UAV 視角雖然會傾斜（有 roll），但大多數時候仍接近水平。

### 5.5 類別共現

![Co-occurrence](figures/dataset/cooccurrence.png)

> 上圖：P(B 出現 | A 出現)。sky/bg、tree-A、ground-misc 幾乎在所有影像都出現（整欄接近 1.0）。少見的類別之間有正相關，例如有 tree-D 的影像有 83% 也有 roof-D，有 roof-D 的影像有 91% 也有 conifer，可能是同一區域的場景配置。這種共現關係可以作為「類別存在性」判斷的線索。

---

## 6. Mask 的細節特性

### 6.1 大量 1–4 px 的碎片

每一類的 connected component 面積中位數都只有約 2 px，87–98% 的 component 小於 50 px（§5.1 表格）。

| 天氣 | 每張影像的 component 數（中位數） | 其中 ≤ 4 px（中位數） |
| --- | --- | --- |
| Normal | 2,771 | 2,172 |
| Rain | 2,794 | 2,184 |
| Snow | 3,081 | 2,382 |
| Fallen | 3,125 | 2,414 |

![Component size](figures/dataset/component_size.png)

> 上圖：每類 connected component 面積的分佈（log10 軸，box 為四分位數，鬚為 1.5 IQR）。紅色虛線是 50 px。幾乎所有類別的中位數都落在 1–4 px，只有 car 稍大。

![Mask zoom](figures/dataset/mask_zoom.png)

> 上圖：從每張影像中挑出邊界最密集的 160×120 區域放大。可以看到：
> - 影像本身**沒有抗鋸齒**，樹葉是逐 pixel 的鋸齒狀渲染，mask 與影像 pixel 完全對齊。所以這些碎片不是標註雜訊，而是確實可以從影像看出來的細節。
> - 電線（ground-misc，淺綠色）是 1 px 寬的虛線。
> - 樹葉縫隙中的天空（sky/bg，淺藍色）形成大量小碎片。
> - Snow、Fallen 每張多出約 10–13% 的碎片，可能來自飄落的雪花與葉片，但大部分碎片在 Normal 就已經存在。

### 6.2 邊界密度

| 統計 | 值 |
| --- | --- |
| 邊界 pixel 佔影像的平均比例 | 8.53% |
| 第 80 百分位 | 11.28% |
| 最大 | 27.47% |

（邊界 pixel：與右方或下方相鄰 pixel 的 label 不同。）

![Boundary density](figures/dataset/boundary_density.png)

> 上圖：每張訓練影像的邊界 pixel 比例分佈。平均每 12 個 pixel 就有 1 個是邊界。紅線是第 80 百分位，可以作為 Hard-Val 子集的門檻之一。

---

## 7. 連續 frame 與資料切分

影像是沿飛行軌跡連續取樣的，相鄰檔名的內容高度相關。

| Index 間距 | 1 | 2 | 3 | 5 | 10 | 20 | 30 | 50 | 75 | 100 | 150 | 200 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mask 一致率 | 0.468 | 0.411 | 0.387 | 0.368 | 0.337 | 0.303 | 0.300 | 0.286 | 0.272 | 0.277 | 0.282 | 0.293 |

隨機配對的一致率：0.286。

![Adjacency agreement](figures/dataset/adjacency_agreement.png)

> 上圖：mask(i) 與 mask(i+gap) 的逐 pixel 一致率（同一天氣區段內，300 個隨機起點平均）。間距 1 時一致率 0.47，之後逐漸下降，**間距約 50 時降到隨機水準**（紅色虛線）。

另外檢查了不同天氣區段的同一個 index（i 與 i+1000、i+2000、i+3000），mask 一致率只有 0.26–0.30，跟隨機配對差不多。所以**各天氣不是同一組視角的成對資料**，只有每段開頭幾張的起始畫面相同。

**對資料切分的影響**：
- 不能隨機切 train/val，否則相鄰 frame 會同時出現在兩邊，CV 分數會偏高。
- 建議每 50 張連續檔名為一個 group（共 80 組、每種天氣 20 組），用 GroupKFold 切分，並讓每個 fold 的天氣比例相同。
- Leave-One-Weather-Out 驗證可以直接用 1000 張的天氣區段。

---

## 8. Train 與 Test 的分佈差異

各區段的影像色彩統計（160×120 縮圖，中位數）：

| 區段 | Brightness | Contrast (RGB std) | Saturation | Blue − Red |
| --- | --- | --- | --- | --- |
| Train Normal | 0.452 | 0.316 | 0.355 | −0.083 |
| Train Rain | 0.423 | 0.322 | 0.386 | −0.099 |
| Train Snow | 0.556 | 0.301 | 0.284 | −0.120 |
| Train Fallen | 0.421 | 0.319 | 0.350 | −0.043 |
| Test seen weather (4000–4799) | 0.440 | 0.322 | 0.359 | −0.094 |
| **Test Fog (4800–4899)** | 0.425 | **0.186** | 0.266 | **+0.061** |
| **Test Dust (4900–4999)** | 0.458 | **0.141** | 0.232 | −0.099 |

![Color statistics](figures/dataset/color_stats.png)

> 上圖：train 四種天氣與 test 三個區段的色彩統計分佈（box plot）。
> - Test 的 seen weather 區段與 train 的分佈幾乎一樣，這部分沒有 domain shift。
> - **Fog 與 Dust 的亮度跟其他區段差不多，但對比只剩約 0.19 與 0.14**（其他約 0.32）。也就是霧和沙塵主要是把影像「洗淡」，而不是變暗或變亮。
> - Fog 是唯一 Blue − Red 為正的區段，表示整體偏藍紫。Dust 的色偏跟一般影像差不多，但飽和度最低。
> - 訓練資料完全沒有對比低於約 0.2 的影像，所以模型如果只用原始訓練資料，對 Fog/Dust 屬於 out-of-distribution。

**合成霧／沙塵 augmentation 的校準目標**（供 00_implementation_plan.md §9.4 使用）：

| 目標 | Contrast | Blue − Red | Saturation |
| --- | --- | --- | --- |
| Fog | 約 0.16–0.21 | 約 +0.04 ~ +0.08 | 約 0.24–0.30 |
| Dust | 約 0.13–0.16 | 約 −0.12 ~ −0.09 | 約 0.20–0.26 |

---

## 9. 評分指標相關實驗

用 train 資料模擬各種預測，以官方 metric 計分，了解這個指標在這份資料上的行為。

**設定**：每種天氣取 index 0–799 作為「訓練部分」（共 3200 張，用來估計先驗），800–999 作為 held-out（共 800 張，用來計分）。計分函式與 Kaggle 定義相同：每張影像 16 類各算 IoU，GT 與預測都沒有該類時記 1.0。

### 9.1 簡單 baseline 與存在性錯誤

| 預測方式 | 分數 | 說明 |
| --- | --- | --- |
| 全部預測 sky/bg | 0.269 | 下限。分數幾乎都來自「不存在的類別記 1.0」 |
| Spatial prior | 0.292 | 每個位置預測訓練部分中最常出現的類別，完全不看影像 |
| Spatial prior + 存在性 oracle | 0.302 | 同上，但只允許預測 GT 中真的存在的類別 |
| GT，但最小的類別整個漏掉 | 0.937 | 每張影像少一個類別，約扣 1/16 |
| GT + 一個 50 px 的不存在類別色塊 | 0.946 | 每張影像多一個不存在的類別 |
| GT + **只有 1 個** pixel 屬於不存在類別 | 0.946 | 跟 50 px 色塊的扣分**完全一樣** |

![Metric experiments](figures/dataset/metric_experiments.png)

> 上圖：灰色是不看影像的簡單 baseline；藍色是在完美預測上加入一種存在性錯誤。重點是最右邊兩根：不存在的類別上只要有 1 個 pixel，扣分就跟 50 px 的色塊一樣，約 5.4%。因此後處理需要處理「類別是否存在」，而不只是移除小區塊（e02 的存在性過濾即依此設計）。

### 9.2 解析度與平滑的上限

把 GT 本身做縮放、平滑或侵蝕後再跟原 GT 比，等於估計「輸出有這種程度的失真時，最多能拿幾分」。

| 對 GT 的處理 | 分數 | 對應的實際情況 |
| --- | --- | --- |
| 縮到 600×450 再放大（nearest） | 0.791 | 非整數比例縮放 |
| 縮到 400×300 再放大（nearest） | 0.832 | 以一半解析度訓練與推論 |
| 縮到 200×150 再放大（nearest） | 0.738 | 以 1/4 解析度推論 |
| 3×3 眾數濾波 | 0.871 | 模型輸出比 GT 稍微平滑 |
| 5×5 眾數濾波 | 0.832 | 模型輸出明顯平滑 |
| 每個區域往內侵蝕 2 px | 0.571 | 邊界整體偏移 2 px |

![Resolution ceiling](figures/dataset/resolution_ceiling.png)

> 上圖：即使預測內容完全正確，解析度不足或輸出過度平滑也會降低分數上限（例如 3×3 平滑後為 0.871）。
> - **只做 3×3 平滑就掉到 0.871**：§6 的 1–4 px 碎片在分數中佔很大比重。
> - **邊界偏移 2 px 就只剩 0.571**：細長、破碎的類別（電線、樹葉縫隙）會整個消失。
> - **600×450 比 400×300 更差**：0.75 倍不是整數比例，nearest 取樣會讓邊界整體偏移約 1 px。所以如果要縮小解析度，應使用整數比例（例如 1/2），而且要放大 logits（bilinear）而不是放大 label。
>
> 這些數字是用 nearest 放大 label 得到的，屬於比較悲觀的估計；實際模型會輸出 logits 再 bilinear 放大，邊界損失會比較小。但趨勢很清楚：**應該盡量用原始 800×600 解析度訓練與推論**，並選擇保留高解析度細節的架構。

---

## 10. 重點整理與對實作的影響

| 發現 | 證據 | 對實作的影響 |
| --- | --- | --- |
| 資料完整、格式一致，無 void label | §2 | 不需要 ignore_index；直接用官方 `rle_encode` |
| Train 天氣依檔名每 1000 張分段 | §3 | LOWO 驗證直接用檔名區段 |
| Test 有 20% 是沒看過的 Fog / Dust | §3、§8 | 需要合成霧／沙塵 augmentation，並依 §8 的數值校準 |
| 霧偏藍紫、沙塵偏紅褐，主要特徵是對比降到約一半 | §8 | 合成時重點是降低對比、加入色偏，而不是改變亮度 |
| 樹分 5 類、房屋分 4 類 | §4 | 主要混淆會發生在同一大類內；error analysis 要特別看這些類別對 |
| 小類別 pixel 少但常出現 | §5.1 | per-image metric 下每類權重相同，需要 class-balanced loss、rare class sampling |
| 每張平均 4.2 個類別不存在，1 個雜點就扣 1/16 | §5.2、§9.1 | 小區塊移除與存在性過濾是必做的後處理 |
| Mask 有大量 1–4 px 的碎片，且與影像 pixel 對齊 | §6 | 不要對輸出做平滑；loss 要能處理細節（OHEM、Lovász） |
| 3×3 平滑掉到 0.871，邊界偏 2 px 掉到 0.571 | §9.2 | 用原解析度訓練與推論；縮放只用整數比例；放大 logits 而非 label |
| 有很強的位置先驗 | §5.4 | 不用 vertical flip；可以加入位置資訊 |
| 相鄰檔名高度相關，間距約 50 才降到隨機水準 | §7 | 用 50 張為一組的 GroupKFold，避免 CV 偏高 |
| 各天氣不是成對資料 | §7 | clean/adverse 一致性訓練只能用合成的天氣版本 |

---

## 11. 重現方式

```bash
# 1. 下載資料（需要 ~/.kaggle/access_token）
.venv/bin/kaggle competitions download -c 2026-ncku-ee-ml-uav-segmentation -p datasets/
cd datasets && unzip -q 2026-ncku-ee-ml-uav-segmentation.zip && cd ..

# 2. 產生本文件的所有圖表與統計（約 2 分鐘）
.venv/bin/python src/eda/dataset_eda.py --data datasets/UAV_dataset --out dev/figures/dataset
```

輸出：

| 檔案 | 內容 |
| --- | --- |
| `dev/figures/dataset/*.png` | 本文件引用的所有圖 |
| `dev/figures/dataset/stats.json` | 所有統計數字（類別佔比、各天氣統計、component 統計、色彩統計、metric 實驗結果） |

需要的套件：`numpy`、`opencv-python-headless`、`matplotlib`（已安裝在 `.venv/`）。

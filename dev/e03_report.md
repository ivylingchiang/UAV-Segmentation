# e03 實驗報告（第 3 版）：Fog / Dust 合成天氣

> 文件建立日期：2026-10-25（C1、C2 與 S5 完成）
> 對應文件：[e03_implementation.md](e03_implementation.md)（實作與 §16 進度紀錄）、[02_experiment_log.md](02_experiment_log.md)（逐項紀錄）、[e02_report.md](e02_report.md)（第 2 版）
> 圖表：`dev/figures/e03/`，由 [src/analysis/weather_calib.py](../src/analysis/weather_calib.py)、[src/analysis/plot_adverse.py](../src/analysis/plot_adverse.py) 與 [src/analysis/plot_submissions.py](../src/analysis/plot_submissions.py) 產生
> 原始數字：`outputs/adverse/*.csv`（每個模型在每種條件下的分數與各類 IoU）
> 時間性的用語：文中的「目前」「尚未」「待…」都是指撰寫時的狀態；之後的結果見 [03_results_summary.md](03_results_summary.md)。

---

## 目錄

1. [摘要](#1-摘要)
2. [評估方式與限制](#2-評估方式與限制)
3. [合成天氣與校準](#3-合成天氣與校準)
4. [第 1 版合成的標註洩漏](#4-第-1-版合成的標註洩漏)
5. [模型比較](#5-模型比較)
6. [hflip TTA（E40）](#6-hflip-ttae40)
7. [Kaggle 提交（S5）](#7-kaggle-提交s5)
8. [觀察與討論](#8-觀察與討論)
9. [未確認事項與下一步](#9-未確認事項與下一步)

---

## 1. 摘要

第 3 版針對 test 中訓練集沒有的兩種天氣（Fog 4800–4899、Dust 4900–4999，佔 test 的 20%）：以 test 影像的整體色彩統計校準合成霧／沙塵，建立合成天氣驗證集（Adverse-Val），並在 E08a 的設定上加入合成天氣訓練。

| 項目 | 結果（fold 0，套用 E08a 存在性門檻後的官方分數） |
| --- | --- |
| E08a 在合成 Fog / Dust（severity 3）上的分數 | 0.5627 / 0.5749，比 clean（0.6442）低約 0.075 |
| E20c：E08a + 校準過的合成天氣訓練（p = 0.3） | Adverse-Val 0.5688 → **0.6246（+0.056）**；clean 0.6442 → 0.6382（−0.006） |
| E20a：E08a + Albumentations `RandomFog`（未校準） | Adverse-Val +0.012；clean −0.018 |
| E25：E20c + clean→adverse 一致性約束 | 所有條件都低於 E20c（clean −0.021、Adverse-Val −0.017） |
| E40：hflip TTA（E08a） | clean +0.0034、合成 Fog / Dust +0.003 / +0.004（小於 seed 雜訊約 0.005） |
| **S5（E20c fold 0）vs S3（E08a fold 0），門檻相同** | **Public 0.61272 vs 0.61593（−0.0032）** |

合成天氣訓練使合成驗證集（Adverse-Val）的分數增加 0.056，但 public 分數下降。依 public 的組成粗略分解，真實 Fog / Dust 上的變化約 +0.008，遠小於合成驗證集上的 +0.056（§7）。第 3 版的方法因此**不採用為最終設定**；撰寫時 public 分數最高的仍是第 2 版的 S4（E08a 五折平均，0.63026）。

過程中發現第 1 版合成程式從標註 mask 推得深度與天空區域，造成標註洩漏，已改為只由影像估計並重新評估（§4）。

---

## 2. 評估方式與限制

| 評估 | 內容 | 限制 |
| --- | --- | --- |
| Clean | fold 0 的 800 張驗證影像 | 不含 Fog / Dust |
| **Adverse-Val** | 同樣 800 張，以固定 seed 合成 Fog / Dust（severity 1–5）；主要指標為 Fog s3 與 Dust s3 的平均 | 合成影像與真實 Fog / Dust 的外觀有差距；用同一個合成器訓練的模型會被高估 |
| Alt 合成方式 | 不依深度、均勻降低對比並加上色偏；訓練中沒有使用 | 只讓 E08a 下降約 0.015–0.02，太容易，無法區分模型 |
| Public 分數分解 | 假設 public 中 seen weather 佔 80% 且變化與本地相同，$\Delta_{\text{Fog/Dust}} \approx (\Delta_{\text{public}} - 0.8\,\Delta_{\text{local}}) / 0.2$ | Fog / Dust 約 160 張，除以 0.2 會放大雜訊；只能看方向 |

所有分數都是單一 fold、單一 seed。e02 量測的 seed 雜訊約 0.005（原始分數）。

---

## 3. 合成天氣與校準

合成以大氣散射模型 $I = J\,t + A\,(1 - t)$、$t = e^{-\beta d}$ 為基礎（[weather.py](../src/data/weather.py)）：

- **Dust**：米褐色大氣光（以 dark channel prior 從 test Dust 估計），低頻雜訊讓濃度不均，輕微模糊。
- **Fog**：除了霧之外，加上色調轉換（天空改為橘粉色漸層、地面偏藍綠）、飽和度增益與機率 0.5 的體積光。
- **深度 $d$ 與天空區域**：只由影像估計（亮、平滑、位於畫面上方的區域視為天空；其餘越往上越遠）。第 1 版從 mask 推得，造成洩漏（§4）。
- 參數以格點搜尋校準，使 severity 3 的色彩統計中位數接近 test（只使用 test 影像的整體統計量，與 01_dataset.md §8 是同樣的統計量；飽和度因取樣不同差 0.002）。

| severity 3 | Contrast | Saturation | Blue − Red |
| --- | --- | --- | --- |
| 合成 Fog | 0.203 | 0.255 | +0.055 |
| Test Fog | 0.186 | 0.268 | +0.061 |
| 合成 Dust | 0.156 | 0.209 | −0.124 |
| Test Dust | 0.141 | 0.234 | −0.099 |

![Weather calibration](figures/e03/weather_calibration.png)

> 上圖：訓練影像、合成 Fog / Dust（severity 3）與 test Fog / Dust 的色彩統計分佈。中位數大致對齊；Blue − Red 上合成影像的分佈比 test 寬（原始訓練影像包含四種天氣與各種場景）；Contrast（Fog）與 Saturation（Dust）則是 test 較寬。

![Weather samples](figures/e03/weather_samples.png)

> 上圖：同一張訓練影像在 severity 1、3、5 下的合成結果，最右欄為 test 的真實影像（只用於目視比較）。合成 Dust 的色調與隨距離增加的遮蔽和真實影像接近。合成 Fog 的色調方向一致，但整體比真實影像亮（真實 Fog 接近黃昏光線，遠景是暗色剪影）；天空的重新上色在樹梢周圍留下輕微的光暈。

色彩統計對齊不代表外觀相近。校準過程中，只追統計量的參數曾讓 Dust 變成粉紅色、Fog 的地面變成不自然的青色，都是看圖後才修正的（e03_implementation.md §16.2）。

---

## 4. 第 1 版合成的標註洩漏

第 1 版以 GT mask 決定深度（sky/bg 為最遠）並重新上色天空區域，因此霧的分佈與天空的標註邊界完全對齊。用這個版本訓練的 E20b，在同一版本的 Adverse-Val 上出現加霧後分數反而上升的結果：

| E20b，第 1 版 Adverse-Val | Clean | Fog s3 | Dust s3 |
| --- | --- | --- | --- |
| 官方分數（過濾後） | 0.6356 | **0.6443** | 0.6293 |
| sky/bg IoU | 0.863 | **0.911** | 0.867 |
| house-B IoU | 0.545 | **0.637** | 0.591 |

sky/bg 與緊鄰天空的類別（house-B、roof-D）都上升，表示模型可以從霧的分佈讀出標註。真實 test 影像沒有這種線索。

處理方式：第 2 版合成完全不使用 mask（`synthesize` 不再接受 mask，並以測試確認輸出與 mask 無關），所有模型的 Adverse-Val 以第 2 版重新計算，E20b 以第 2 版合成重新訓練為 E20c。第 1 版的結果保留在 `outputs/adverse/*_v1.csv`，不用於比較。

---

## 5. 模型比較

### 5.1 總表（第 2 版 Adverse-Val，套用 E08a 門檻後）

| 模型 | 改動（相對 E08a） | Clean | Fog s3 | Dust s3 | **Adverse-Val** | Alt（平均） | Public |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E08a | — | **0.6442** | 0.5627 | 0.5749 | 0.5688 | 0.6269 | 0.61593（S3） |
| E20a | `RandomFog` + 隨機色偏，p = 0.3 | 0.6261 | 0.5850 | 0.5764 | 0.5807 | 0.6138 | — |
| E20b | 第 1 版合成（有洩漏），p = 0.3 | 0.6356 | 0.6136 | 0.6163 | 0.6149 | 0.6254 | — |
| **E20c** | 第 2 版合成，p = 0.3 | 0.6382 | **0.6271** | 0.6220 | **0.6246** | **0.6280** | 0.61272（S5） |
| E25 | E20c + 一致性（KL，權重 1.0） | 0.6171 | 0.6101 | 0.6049 | 0.6075 | 0.6074 | — |

未過濾的 clean 分數（Kaggle 訓練結束時的評估）：E08a 0.6321、E20a 0.6116、E20b 0.6218、E20c 0.6232、E25 0.5988。

![v3 summary](figures/e03/v3_summary.png)

> 上圖：各模型在 clean、Adverse-Val 與 Alt 合成方式上的過濾後分數。加入合成天氣訓練後，Adverse-Val 與 clean 的差距由 0.075（E08a）縮小到 0.014（E20c），但 clean 分數都低於 E08a；Alt 合成方式上各模型差異不大。

### 5.2 Severity 曲線

![Adverse curve](figures/e03/adverse_curve.png)

> 上圖：各模型的過濾後分數隨合成天氣 severity 的變化（虛線為各模型的 clean 分數，x 為 Alt 合成方式）。E08a 在 Dust s5 降到 0.487，E20c 為 0.597。合成 Fog 在 severity 3 之後幾乎不再變化，因為校準出的霧濃度較低（β = 0.5），色調轉換在 severity 3 達到上限。

### 5.3 E08a 在合成天氣上的各類別下降

![Adverse per class](figures/e03/adverse_per_class.png)

> 上圖：E08a 在 clean、Fog s3、Dust s3 上的各類別 IoU。Fog s3 下降最多的是 driveway（−0.20）、ground-misc（−0.15）與 sky/bg（−0.11）。

E20c 對這些類別的改善（Fog s3）：

| 類別 | E08a clean | E08a Fog s3 | E20c Fog s3 |
| --- | --- | --- | --- |
| driveway | 0.474 | 0.276 | 0.450 |
| ground-misc | 0.579 | 0.427 | 0.551 |
| sky/bg | 0.874 | 0.766 | 0.860 |

各模型的各類 IoU 見 `outputs/adverse/<model>.csv`。

### 5.4 各實驗的成本

| 實驗 | 每個 epoch（兩個實驗同時跑） | Session |
| --- | --- | --- |
| E20a | 419–475 秒（另一個實驗結束後約 336–361 秒） | C1，約 3.5 小時額度 |
| E20b | 303–327 秒 | C1 |
| E20c | 278–299 秒 | C2，約 2.6 小時額度 |
| E25 | 278–358 秒 | C2 |

E20a 較慢是因為 Albumentations `RandomFog` 在 CPU 上逐一繪製霧的區塊。物理模型的合成每張約 10–20 ms，沒有明顯拖慢訓練。

---

## 6. hflip TTA（E40）

E08a fold 0，沿用 E08a 的門檻（Fog / Dust 為第 1 版 Adverse-Val；clean 不受影響）：

| 條件 | 不用 TTA | hflip TTA | 差異 |
| --- | --- | --- | --- |
| Clean | 0.6442 | 0.6476 | +0.0034 |
| Fog s3 | 0.5566 | 0.5597 | +0.0031 |
| Dust s3 | 0.5508 | 0.5550 | +0.0042 |

三個條件的方向一致，但幅度小於 seed 雜訊。門檻是在沒有 TTA 的機率上調整的，使用 TTA 時應以 TTA 後的 OOF 重新調整門檻。

---

## 7. Kaggle 提交（S5）

| 提交 | 模型 | 門檻 | 本地 fold 0（過濾後） | Public |
| --- | --- | --- | --- | --- |
| S3 | E08a fold 0 | E08a | 0.6442 | 0.61593 |
| S4 | E08a 五折平均 | E08a | 無法無洩漏估計 | **0.63026** |
| **S5** | E20c fold 0 | E08a | 0.6382 | **0.61272** |

S5 與 S3 只差模型。分解 public 的變化：

$$
\Delta_{\text{Fog/Dust}} \approx \frac{-0.0032 - 0.8 \times (-0.0060)}{0.2} \approx +0.008
$$

![Submissions](figures/e03/submissions.png)

> 上圖：每次提交的本地 fold 0 分數（灰）與 public 分數（藍）。S5 的本地分數比 S3 低 0.006，public 低 0.003。S4 為五折平均，沒有無洩漏的本地分數。

不需要標註的 test 診斷（S3 vs S5 的預測，依檔名區段分組，只用於分析）：

| 區段 | 兩者 pixel 一致率 | 每張預測類別數（S3 / S5） | 下半部判為 sky/bg 的比例（S3 / S5） |
| --- | --- | --- | --- |
| Seen（4000–4799） | 0.943 | 9.67 / 9.62 | 0.124 / 0.125 |
| Fog（4800–4899） | 0.904 | 9.67 / 9.61 | 0.121 / 0.114 |
| Dust（4900–4999） | 0.874 | 8.65 / 9.11 | 0.140 / 0.120 |

兩個模型的差異集中在 Fog / Dust 區段。在 Dust 區段，S5 預測的類別數與下半部 sky/bg 比例都往 seen 區段的數值靠近，但沒有標註，無法判斷預測是否較正確；public 的分解顯示整體增加有限。

---

## 8. 觀察與討論

1. **合成驗證集上的增加沒有反映在 public 分數上。** E20c 在 Adverse-Val 上增加 0.056，public 分解只顯示約 +0.008（雜訊很大）。可能的原因：
   - 合成 Fog 與真實 Fog 的光線不同（真實 Fog 為黃昏光線、遠景是暗色剪影；合成的較亮），色彩統計的中位數對齊不足以代表外觀。
   - 深度由列位置與影像亮度估計，與真實場景的深度不一致，霧的分佈位置可能與真實影像不同。
   - Adverse-Val 與 E20c 使用同一個合成器，增加的部分可能有一部分只適用於這個合成器。Alt 合成方式本身太容易，沒有提供有效的檢查。
2. **加入合成天氣後 clean 分數都下降。** E20c −0.006、E20b −0.009、E20a −0.018。seen weather 佔 test 的 80%，小幅下降就足以抵消 Fog / Dust 上有限的改善。
3. **校準過的合成優於未校準的 `RandomFog`。** E20a 的 Adverse-Val 增加較少（+0.012），clean 代價較大（−0.018）。
4. **一致性約束（E25）在這個設定下沒有幫助。** 所有條件都低於 E20c，訓練 loss 也較高（0.47 vs 0.38）。可能是權重 1.0 過大，或訓練初期 EMA teacher 的預測品質不足；沒有測試其他權重。
5. **第 1 版合成的標註洩漏說明，依標註產生輸入的 augmentation 需要額外檢查。** 這次是由「加霧後分數比 clean 高」這個不合理的結果發現的。
6. **本地評估無法代表 test 的 Fog / Dust。** 目前唯一能反映真實 Fog / Dust 的量測是 public 分數，而它的雜訊對 20% 的子集很大。

---

## 9. 未確認事項與下一步

| 項目 | 狀態 |
| --- | --- |
| E20c 在其他 fold 的表現 | 未測試；S5 的結果不支持繼續投入 |
| 更接近真實 Fog 的合成（較暗的黃昏光線）、較低的合成比例（p = 0.2） | 未測試 |
| E25 的其他權重（例如 0.1–0.3） | 未測試 |
| hflip TTA 搭配重新調整的門檻 | 未測試；需要 fold 1–4 的 TTA OOF |
| 使用 test 影像的方法（pseudo-label、FDA 外觀轉移） | 第 4 版（[e04_implementation.md](e04_implementation.md)）；已確認可以使用 test 影像（不含人工標註） |
| 最終提交 | 撰寫時 public 最高的是 S4（0.63026）；之後的提交見 03_results_summary.md |

第 3 版的程式（合成、Adverse-Val、TTA、一致性 loss）保留在程式碼中，`augment.weather: null`、`train.consistency: null` 時與第 2 版的行為相同。

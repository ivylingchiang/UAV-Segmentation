# e07 實驗報告（第 7 版，第一階段）：更大的 encoder、訓練長度與 fold 0 的 ensemble 比較

> 文件建立日期：2026-11-04（v7-c17 – c20 與提交 S20、S21 完成）
> 對應文件：[e07_implementation.md](e07_implementation.md)（實作與規劃）、[02_experiment_log.md](02_experiment_log.md)（逐項紀錄）、[e06_report.md](e06_report.md)（第 6 版）
> 原始數字：`outputs/kaggle/v7_c17`、`v7_c18`（各 run 的 `val_summary.json`、`train.log`）、`outputs/kaggle/v7_c19/outputs/ensemble/`（`exact.json`、`oof/select.json`）、`outputs/kaggle/v7_c20/outputs/arms/`（`members.json`、`tta.json`）、`submissions/log.csv`
> 本版沒有產生圖；所有數字都是表格。

---

## 1. 摘要

| 項目 | 結果 |
| --- | --- |
| ConvNeXt-Small（E12b，40 epochs）vs ConvNeXt-Tiny（40 epochs），fold 0 | 0.6781 vs 0.6677，**+0.0104** |
| ConvNeXt-Tiny 60 epochs vs 40 epochs，fold 0 | 0.6827 vs 0.6677，**+0.0150**；第 50 個 epoch 後持平 |
| fold 0 的 SegFormer、ConvNeXt 改為 40 epochs（與 fold 1–4 一致） | 單一模型 +0.0062 / +0.0036；五折無洩漏估計 0.7050 → **0.7063** |
| **S20**：15 個模型（fold 0 改為 40 epochs）、重調的權重與門檻 | public **0.66723**（S19 +0.0005），目前最高 |
| S21：同 S20 的模型、S19 的權重與門檻 | public 0.66712 |
| 放大的多尺度 TTA（1.25、1.5 倍），fold 0 | **−0.010 ~ −0.025**，不採用 |
| fold 0 的 ensemble：ConvNeXt-Tiny 60 epochs + ConvNeXt-Small 為四個架構 | 0.6905 → **0.7015（+0.0111）** |

**結論**：單一模型的兩個改動（更大的 encoder、更長的訓練）在 fold 0 上都超過雜訊（約 0.005），而且在 ensemble 中大致可以疊加。fold 0 的訓練做法統一後，public 只增加 0.0005，與「只換 15 個成員中的 2 個」的預期一致。放大的 TTA 在三個成員上都降分，與第 1 版規劃的預期相反。

---

## 2. 單一模型（fold 0）

原始分數（未過濾、無 TTA，最佳 epoch）。所有 run 的資料切分與訓練 seed 相同。

| Run | 設定檔 | 分數 | 最佳 epoch | 誤報 / 漏報 | 每個 epoch | 比較 |
| --- | --- | --- | --- | --- | --- | --- |
| ConvNeXt-Tiny 40 epochs | `configs/v6/e12a_40ep.yaml` | 0.6677 | 40 | 0.29 / 1.15 | 243 秒 | 第 5 版 30 + 10：0.6641（+0.0036） |
| **E12b：ConvNeXt-Small 40 epochs** | `configs/v7/e12b_convnext_small.yaml` | **0.6781** | 39 | 0.26 / 1.15 | 311 秒 | vs Tiny 40 epochs **+0.0104** |
| **ConvNeXt-Tiny 60 epochs** | `configs/v7/e12a_60ep.yaml` | **0.6827** | 50 | 0.23 / 1.11 | 233 秒 | vs Tiny 40 epochs **+0.0150** |
| SegFormer-B2 40 epochs | `configs/v6/e10_40ep.yaml` | 0.6524 | 40 | 0.19 / 1.25 | 249 秒 | 第 5 版 30 + 10：0.6462（+0.0062） |

### 2.1 訓練長度

| Epoch | 30 | 35 | 40 | 45 | 50 | 55 | 60 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Tiny 40 epochs | 0.6633 | 0.6664 | 0.6677 | — | — | — | — |
| Tiny 60 epochs | 0.6657 | 0.6726 | 0.6781 | 0.6816 | 0.6827 | 0.6824 | 0.6826 |

- 40 epochs 的 run 從第 32 個 epoch 起每個 epoch 增加不到 0.001：cosine 學習率已接近 0，模型停在還沒收斂的位置。60 epochs 的 run 在第 40 個 epoch（學習率仍約為最大值的 25%）已經是 0.6781。
- 60 epochs 在第 48–50 個 epoch 後持平（0.6821–0.6827），所以再加長的空間不大。
- 這延續第 4、6 版的觀察：30 → 40 epochs 在 B4 上每個 fold +0.005 ~ +0.011，40 → 60 epochs 在 ConvNeXt-Tiny 上 +0.015。

### 2.2 更大的 encoder

- ConvNeXt-Small 只加深 stage 3（9 → 27 個 block），參數 31.9 M → 53.6 M，每個 epoch 慢約 28%（243 → 311 秒），比規劃時的估計（400 秒）快。
- 增加分布在大多數類別：16 類中 14 類的 IoU 提高（class 1、5 持平），class 8 最多（+0.039），class 10、11 各約 +0.02。漏報沒有減少（每張 1.15 個）。

---

## 3. Ensemble 重調（v7-c19）與提交

fold 0 的 SegFormer、ConvNeXt 換成 §2 的 40 epochs 模型，其他 12 個成員不變，以第 6 版的流程重新收集 OOF、選權重與門檻（`configs/v7/ensemble_members.json`）。

### 3.1 無洩漏的精確評估

每個 fold 的權重與門檻只用其餘四個 fold 選出（e06_implementation.md §2.3）。

| Fold | 第 6 版（S19 的做法） | 第 7 版 | 差 | 說明 |
| --- | --- | --- | --- | --- |
| 0 | 0.6860 | **0.6905** | +0.0045 | 成員改為 40 epochs；同樣的 baseline 設定 0.6850 → 0.6884 |
| 1 | 0.7073 | 0.7071 | −0.0002 | 成員相同 |
| 2 | 0.6773 | 0.6789 | +0.0016 | 留一折選出的權重由 0.4 / 0.2 / 0.4 變為 0.3 / 0.3 / 0.4 |
| 3 | 0.7442 | 0.7442 | 0 | 成員相同 |
| 4 | 0.7105 | 0.7107 | +0.0002 | 成員相同 |
| **平均** | **0.7050** | **0.7063** | **+0.0013** | |

- 五個留一折都選出 0.3 / 0.3 / 0.4（第 6 版是五個中有四個），最終權重也相同。
- 新門檻（`configs/presence/v7_ens.json`）與 `v6_ens.json` 只有 3 類不同：class 2 面積 100 → 50 px；class 8 面積 25 → 50 px；class 14 由面積 50 px 改為機率 0.4。

### 3.2 提交

| 提交 | 內容 | 本地 | Public | vs S19 |
| --- | --- | --- | --- | --- |
| S19 | 第 6 版 | 五折 0.7050 | 0.66673 | — |
| S21 | fold 0 改為 40 epochs，S19 的權重與門檻 | — | 0.66712 | +0.0004 |
| **S20** | 同上，重調的權重與門檻 | 五折 **0.7063** | **0.66723** | **+0.0005** |

- 方向與本地一致。fold 0 的兩個成員只占 test ensemble 的 14%（SegFormer 0.3 ÷ 5 + ConvNeXt 0.4 ÷ 5），所以增加小是預期的。
- S20 與 S21 只差 3 類的門檻，public 差 0.0001，可以視為相同。
- 兩次提交都沒有使用 test 影像。

---

## 4. fold 0 上的 ensemble 變化（v7-c20）

只做推論，用來決定第 7 版第二階段的訓練。所有組合都在 fold 0 上評估；組成員都沒有看過 fold 0。過濾使用 c19 中只由 fold 1–4 擬合的門檻（`configs/presence/v7_ens_f0.json`），所以沒有洩漏。基準組合 S20 在這次重算得到 0.6905，與 c19 相同。

這組門檻是為 S20 的三模型組合擬合的，用在其他組合時會稍微不利於它們；「原始」欄不受門檻影響。

### 4.1 成員

| 組合（權重） | 原始 | 過濾後 | vs S20 |
| --- | --- | --- | --- |
| S20：B4 / SegFormer / Tiny 40（0.3 / 0.3 / 0.4） | 0.6864 | 0.6905 | — |
| Tiny 40 → Tiny 60 | 0.6952 | 0.6972 | +0.0067 |
| Tiny 40 → Small 40 | 0.6933 | 0.6958 | +0.0054 |
| 加入 Small 40（0.25 × 4） | 0.6943 | 0.6962 | +0.0058 |
| 加入 Small 40（0.2 / 0.2 / 0.3 / 0.3） | 0.6939 | 0.6968 | +0.0063 |
| **Tiny 60 + Small 40（0.2 / 0.2 / 0.3 / 0.3）** | **0.6998** | **0.7015** | **+0.0111** |

- **兩個改動在 ensemble 中大致可以疊加**：+0.0067 與 +0.0054，合起來 +0.0111（相加為 +0.0121）。
- **單一模型的增加在 ensemble 中約剩一半**：Tiny 60 單獨 +0.0150 → ensemble +0.0067；Small 單獨 +0.0104 → +0.0054。這與第 5、6 版的觀察一致：成員越強，ensemble 能再增加的越少。
- **Small 的增加主要來自模型本身**：「加入 Small 為第四個成員」（+0.0063）與「以 Small 取代 Tiny」（+0.0054）相近，兩個 ConvNeXt 之間的差異性帶來的增加不大。
- 這是第 6 版以來最大的本地增加（第 6 版 OOF 重調為 +0.0017）。

### 4.2 放大的多尺度 TTA

S20 的三個 fold 0 成員；每個尺度都含 hflip，機率縮回原尺寸後平均。

| TTA | 原始 | 過濾後 | vs 只用 hflip |
| --- | --- | --- | --- |
| hflip | 0.6864 | **0.6905** | — |
| hflip + 1.25 倍 | 0.6798 | 0.6802 | −0.0103 |
| hflip + 1.5 倍 | 0.6713 | 0.6708 | −0.0197 |
| hflip + 1.25 + 1.5 倍 | 0.6662 | 0.6658 | −0.0247 |

- 放大越多降得越多，原始分數也一樣下降，所以不是門檻的問題。
- 第 1 版規劃（00_implementation_plan.md §12.5）預期放大能補回細節，並把它列為必做。可能的原因是模型只用原始尺度訓練（`augment.scale` 為 null），放大後的物體尺寸是訓練時沒看過的。若要使用多尺度 TTA，需要先在訓練中加入 scale augmentation（規劃中的 E09），本版不做。
- 這是 negative result，報告中應列出。

---

## 5. 觀察與討論

1. **訓練長度仍然是最便宜的改進。** 40 → 60 epochs 不增加每個 epoch 的時間，fold 0 +0.015，ensemble +0.0067。40 epochs 的 cosine schedule 讓模型在收斂前就停下來。
2. **更大的 encoder 有效，但比訓練長度貴。** ConvNeXt-Small 每個 epoch 慢 28%，單一模型 +0.010，ensemble +0.0054。
3. **統一 fold 0 的做法只帶來小幅增加。** S19 → S20 public +0.0005；本地 +0.0013 幾乎全部來自 fold 0。這一步的主要價值是讓之後的比較乾淨。
4. **放大的 TTA 不適用於只用原尺度訓練的模型。**
5. **fold 0 上的 ensemble 比較成本很低。** c20 只用 0.45 小時，就為第二階段約 16 小時的訓練決定了方向。

---

## 6. 限制

- §2、§4 的比較只在 fold 0 上，且只有一個訓練 seed。單一模型的差距（+0.010、+0.015）是 seed 雜訊的 2–3 倍；ensemble 的差距（+0.005 ~ +0.011）需要第二階段的五折 OOF 確認。
- §4 的門檻是為 S20 組合擬合的，其他組合的過濾後分數略為低估。
- ConvNeXt-Small 60 epochs 沒有測試；兩個改動的組合只以「Tiny 60 + Small 40」兩個成員的 ensemble 測試。
- S20、S21 的 public 差距（0.0001 ~ 0.0005）遠小於 public 能分辨的範圍。
- public 只包含約 80% 的 test，private 分數未知；本地驗證不含 Fog / Dust。

---

## 7. 下一步（第 7 版第二階段，11/7 額度重置後）

| Session | GPU 0 | GPU 1 | 預估時間 |
| --- | --- | --- | --- |
| v7-c21 | Tiny 60 epochs fold 1 | Tiny 60 epochs fold 2 | 約 4.0 小時 |
| v7-c22 | Tiny 60 epochs fold 3 | Tiny 60 epochs fold 4 | 約 4.0 小時 |
| v7-c23 | Small 40 epochs fold 1 | Small 40 epochs fold 2 | 約 3.6 小時 |
| v7-c24 | Small 40 epochs fold 3 | Small 40 epochs fold 4 | 約 3.6 小時 |
| v7-c25 | 四個架構（B4、SegFormer、Tiny 60、Small 40）的 OOF 收集、選參、精確評估與 test 預測 | | 約 2–3 小時 |

- 合計約 18 小時，在一週 30 小時的額度內。c21–c24 互不依賴，可以兩個一組同時執行。
- fold 0 的 Tiny 60 與 Small 40 已在 c17、c18 完成，不需要重訓。
- 四個架構的權重格點（0.1 為單位）有 286 點，是第 6 版的 4.3 倍；`collect` 的時間若太長，改用 0.2 為單位（56 點）或先固定 B4 與 SegFormer 的比例。
- 如果之後還有額度：ConvNeXt-Small 60 epochs（fold 0 約 5.2 小時）、第二個訓練 seed、蒸餾（E31，e07_implementation.md §1.1）。

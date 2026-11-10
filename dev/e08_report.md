# e08 實驗報告（第 8 版）：teacher ensemble 蒸餾（E31）與 ConvNeXt-Small 60 epochs

> 文件建立日期：2026-11-10（v8-c26 完成）
> 對應文件：[e08_implementation.md](e08_implementation.md)（設計與實作）、[e07_report.md](e07_report.md)（第 7 版，含第二階段 §8）、[02_experiment_log.md](02_experiment_log.md)
> 原始數字：`outputs/kaggle/v8_c26/outputs/`（`e31_kd_convnext_tiny/fold0`、`e12b_60ep/fold0` 的 `val_summary.json`、`metrics.csv`、`train.log`）；對照組：`outputs/kaggle/v7_c17/outputs/e12a_40ep/fold0`、`e12b_convnext_small/fold0`，`outputs/kaggle/v7_c18/outputs/e12a_60ep/fold0`
> 本版沒有產生圖；所有數字都是表格。沒有提交。

---

## 1. 摘要

| 項目 | 結果 |
| --- | --- |
| E31：ConvNeXt-Tiny student ← 三架構 teacher（α = 1、T = 2），fold 0 | 0.6586 vs 對照組 0.6677，**−0.0091** |
| ConvNeXt-Small 60 epochs，fold 0 | **0.6903**：vs Small 40 **+0.0122**、vs Tiny 60 **+0.0076**；目前最高的單一模型 |

**結論**：以目前的設定，蒸餾讓 student 變差，而且在整個訓練過程中都落後對照組；KD 項在訓練初期占 loss 的大部分。更大的 encoder 與更長的訓練可以在同一個模型中疊加。

---

## 2. E31：蒸餾

原始分數（未過濾、無 TTA，最佳 epoch），fold 0，同一切分與 seed。

| Run | 分數 | 最佳 epoch | 誤報 / 漏報 | 每個 epoch |
| --- | --- | --- | --- | --- |
| Teacher：B4 40 | 0.6491 | 40 | — | — |
| Teacher：SegFormer 40 | 0.6524 | 40 | — | — |
| Teacher：ConvNeXt-Tiny 40（即對照組） | 0.6677 | 40 | 0.29 / 1.15 | 243 秒 |
| Teacher ensemble（S20 的 fold 0 成員，hflip TTA） | 0.6864（過濾後 0.6905） | — | — | — |
| **E31：ConvNeXt-Tiny 40 + KD** | **0.6586** | 40 | 0.27 / **1.28** | 387 秒 |

- E31 比對照組低 0.0091，接近 seed 雜訊（約 0.005）的 2 倍。它高於 B4、SegFormer 兩個 teacher，但低於最強的 teacher。
- 漏報增加（每張 1.15 → 1.28），誤報略減。teacher 的機率經過 ensemble 平均與 T = 2 後較平，小類別的機率被攤平，可能讓 student 更容易漏掉小類別（未驗證）。
- 每個 epoch 慢約 60%（243 → 387 秒），比預估的 500 秒快。

### 2.1 訓練過程

| Epoch | E31 分數 | 對照組分數 | 差 | E31 總 loss | 其中 KD | E31 的 GT loss（總 loss − KD） | 對照組 loss |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.4100 | 0.4228 | −0.013 | 7.334 | 5.401 | 1.933 | 1.925 |
| 5 | 0.5205 | 0.5379 | −0.017 | 1.747 | 0.960 | 0.787 | 0.712 |
| 10 | 0.5716 | 0.5921 | −0.021 | 1.125 | 0.536 | 0.589 | 0.544 |
| 20 | 0.6251 | 0.6430 | −0.018 | 0.568 | 0.179 | 0.389 | 0.370 |
| 30 | 0.6520 | 0.6633 | −0.011 | 0.427 | 0.102 | 0.325 | 0.306 |
| 40 | 0.6586 | 0.6677 | −0.009 | 0.398 | 0.088 | 0.310 | 0.292 |

- 第 1 個 epoch 的 KD 項（5.40）約占總 loss 的 74%，第 10 個 epoch 仍約占一半。KD 項在前期主導梯度，與規劃的「GT 的 loss 維持主導」（00_implementation_plan.md §0.1.2 第 9 點）不符。
- 差距在第 10 個 epoch 最大（−0.021），之後縮小，但到第 40 個 epoch 仍有 −0.009。cosine schedule 在後期學習率已低，差距來不及追回。
- E31 的 GT loss 從第 5 個 epoch 起都比對照組高 0.02 – 0.08（第 1 個 epoch 幾乎相同）：student 被拉向 teacher 的分布，與 GT 的擬合變差。

### 2.2 可能的原因（未驗證）

1. **KD 權重過高、沒有 warmup**：α = 1 且乘上 T² = 4，初期隨機的 student 與 teacher 的 KL 很大。
2. **teacher 不比 student 強多少**：最強的 teacher 與 student 是同一個架構、同一個分數（0.6677）；三個 teacher 平均後只高約 0.019（0.6864，含 TTA）。較弱的 B4、SegFormer 合計占 60% 權重。
3. **T = 2 的平滑與 metric 方向相反**：per-image mIoU 對小類別的存在與否敏感，平滑的 soft label 不利於小類別。

### 2.3 後續（e08_implementation.md §6）

E31b（α = 0.5、T = 1）與 E31c（α = 0.25、T = 2），兩者都在前 5 個 epoch 把 KD 權重由 0 線性增加。如果兩者都追不上對照組，E31 以 negative result 寫入報告；若追上，再把 student 加回 fold 0 的 ensemble 比較。

---

## 3. ConvNeXt-Small 60 epochs

| Epoch | 30 | 40 | 45 | 50 | 55 | 60 |
| --- | --- | --- | --- | --- | --- | --- |
| Tiny 40 | 0.6633 | 0.6677 | — | — | — | — |
| Small 40 | 0.6739 | 0.6779 | — | — | — | — |
| Tiny 60 | 0.6657 | 0.6781 | 0.6816 | 0.6827 | 0.6824 | 0.6826 |
| **Small 60** | 0.6762 | 0.6859 | 0.6888 | 0.6895 | 0.6901 | 0.6901 |

| Run | 最佳分數 | 最佳 epoch | 誤報 / 漏報 | 每個 epoch |
| --- | --- | --- | --- | --- |
| Small 40 | 0.6781 | 39 | 0.26 / 1.15 | 311 秒 |
| Tiny 60 | 0.6827 | 50 | 0.23 / 1.11 | 233 秒 |
| **Small 60** | **0.6903** | 53 | 0.23 / 1.08 | 305 秒 |

- 兩個改動在單一模型中可以疊加：Small 60 − Tiny 40 = +0.0226，Small（+0.0104）與 60 epochs（+0.0150）相加為 +0.0254，實際約為相加的 90%。
- 與 Tiny 60 相同，第 50 個 epoch 後持平。
- 60 epochs 約 5.1 小時，五折中剩下的 fold 1 – 4 需要約 21 小時額度（兩個 session）。
- 只有 fold 0；ensemble 中的增加未測試。

---

## 4. 限制

- 兩個實驗都只在 fold 0，且只有一個訓練 seed。
- E31 只測試一組超參數（α = 1、T = 2、無 warmup），不足以判斷蒸餾本身是否無效。
- Teacher ensemble 的分數（0.6864）含 hflip TTA，student 的分數不含，兩者不完全可比；student 與對照組的比較不受影響。

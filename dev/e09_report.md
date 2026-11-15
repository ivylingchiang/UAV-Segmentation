# e09 實驗報告（第 9 版）：DINOv3 encoder（lab A5000）

> 文件建立日期：2026-11-15（fold 0 的 E50、E51、E52 完成；E50 fold 1 完成，fold 2 – 4 進行中；提交 S26、S27）
> 對應文件：[e09_implementation.md](e09_implementation.md)（設計與時間估計）、[e09_lab_a5000.md](e09_lab_a5000.md)（lab 上的腳本與流程）、[e08_report.md](e08_report.md)（第 8 版）、[02_experiment_log.md](02_experiment_log.md)
> 原始數字：`outputs/lab/<exp>/fold<k>/`（`val_summary.json`、`metrics.csv`、`train.log`，由 lab rsync 回本機，不含 checkpoint）；lab 上的 stdout 在 `~/uav-seg/logs/`；提交見 `submissions/log.csv`
> 本版沒有產生圖。

---

## 1. 摘要

| 項目 | 結果 |
| --- | --- |
| E50（DPT + DINOv3 ViT-L/16） | fold 0 **0.7223**，比 Small 60（0.6903）高 **+0.0320**，也比 fold 0 的 S24 ensemble（0.7057）高 +0.0166；fold 1 0.7373（Small 60 為 0.7114，+0.0259） |
| E51（UNet + DINOv3 ConvNeXt-L） | fold 0 0.6811，比 Small 60 低 −0.0092 |
| E52（UNet + DINOv3 ConvNeXt-S） | fold 0 0.6748，比 Small 60（同架構、同大小，`in12k_ft_in1k` 權重）低 −0.0155 |
| 提交 | S26（E50 fold 0 單一模型）public **0.69988**，比 S24（20 個模型的 ensemble，0.68404）高 +0.0158，是目前最佳；S27（E51 fold 0）0.65528 |
| 結論 | 有效的是 DINOv3 的 ViT-L 搭配 DPT。DINOv3 的 ConvNeXt 權重接 UNet 反而比監督式 fine-tune 過的 ConvNeXt 差，模型加大也補不回來。E50 繼續做五折；E51、E52 不再擴展 |

---

## 2. fold 0 的單一模型

全部都是 60 epochs、bf16，loss、資料增強、EMA、cosine schedule 都與 Small 60 相同（e09_implementation.md §2）。表中是原始分數：不加 TTA，也不套用存在性過濾。

| 模型 | encoder 權重 | val_official | dataset mIoU | 誤報 / 張 | 漏報 / 張 | 最佳 epoch | 訓練時間 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Small 60（第 8 版，對照） | ConvNeXt-S `in12k_ft_in1k` | 0.6903 | — | — | — | 60 | Kaggle T4 |
| **E50** | DINOv3 ViT-L/16 | **0.7223** | **0.7793** | **0.08** | **0.92** | 60 | 6.45 小時 |
| E51 | DINOv3 ConvNeXt-L | 0.6811 | 0.7065 | 0.27 | 1.10 | 60 | 3.3 小時 |
| E52 | DINOv3 ConvNeXt-S | 0.6748 | 0.6997 | 0.23 | 1.14 | 59 | 1.8 小時 |

驗證曲線（val_official）：

| epoch | E50 | E51 | E52 |
| --- | --- | --- | --- |
| 20 | 0.7006 | 0.6245 | 0.6089 |
| 40 | 0.7188 | 0.6733 | 0.6651 |
| 60 | 0.7223 | 0.6811 | 0.6748 |

觀察：

- E50 在第 20 個 epoch 就已經超過 Small 60 的最終分數。ConvNeXt 系列到第 60 個 epoch 都還在上升，但幅度小，最佳都在最後一個 epoch。
- E50 的誤報（0.08）與漏報（0.92）都比 E51、E52 少很多。per-image metric 對「影像中有沒有某個類別」很敏感，E50 的增加有一大部分來自這裡；這也表示存在性過濾對 E50 能補的空間很小（§3）。
- 原本擔心 ViT 的 patch 大小 16 會失去 1 – 4 px 的碎片。從 sparse（稀疏像素的指標）看，E50 是 0.9342，E51 是 0.8961，結果正好相反，ViT 反而更好。
- 各類別 IoU：E50 每個類別都比 E51 高，差距最大的是 driveway（+0.082）、house-B（+0.097）、roof-D（+0.088）。

### 2.1 為什麼 DINOv3 的 ConvNeXt 比較差

E52 與 Small 60 只差在 encoder 權重，結果低了 0.0155，超過 seed 雜訊（約 0.005）三倍。DINOv3 的 ConvNeXt 是由 ViT-7B 蒸餾而來，用的是自監督的 `lvd1689m`，沒有在 ImageNet 上做監督式 fine-tune。可能的原因有兩個，這次沒有進一步分開確認：

1. encoder 的學習率與 decoder 相同（沿用 E12b 的設定），蒸餾出來的特徵可能在訓練初期被破壞。E50 的 encoder 用的是 0.1 倍學習率。
2. 蒸餾的目標是 ViT 的 patch 特徵，ConvNeXt 高解析度層的特徵可能不如監督式權重適合 UNet 的 skip connection。

E51（Large）比 E52（Small）高 0.0063，所以模型加大仍然有效，但補不回權重造成的差距。

---

## 3. E50 的 TTA 與過濾（fold 0）

| 設定 | val_official |
| --- | --- |
| 原始 | 0.7223 |
| + hflip TTA | 0.7238 |
| + hflip TTA + `v4_f0_tta.json` | 0.7241 |
| + hflip TTA + `v7s2_ens.json` | 0.7252 |

TTA 與過濾的增加都在雜訊範圍內。兩個門檻檔都是用其他模型的 OOF 擬合的。`v7s2_ens.json` 的擬合資料包含 fold 0，所以 0.7252 不是無洩漏的估計。E50 的誤報本來就少，過濾能補的空間很小。

---

## 4. E50 五折（進行中）

| fold | E50 | Small 60 | 差 | S24 ensemble（fold） |
| --- | --- | --- | --- | --- |
| 0 | 0.7223 | 0.6903 | +0.0320 | 0.7057 |
| 1 | 0.7373 | 0.7114 | +0.0259 | 0.7243 |
| 2 | 進行中（第 34 epoch 為 0.7052） | 0.6805 | | 0.6952 |
| 3 | 排隊中 | 0.7470 | | 0.7597 |
| 4 | 排隊中 | 0.7166 | | 0.7284 |

E50 是原始分數；S24 ensemble 是過濾後、加 hflip TTA 的分數。

E50 在 fold 0、fold 1 都比 S24 ensemble 的同一個 fold 高。一個 fold 約 6.5 小時，預計 11/16 清晨完成五折（e09_lab_a5000.md §4.2）。

---

## 5. 提交

| 提交 | 內容 | 本地 | Public |
| --- | --- | --- | --- |
| **S26** | E50 fold 0 單一模型 + hflip TTA + `v7s2_ens.json` | fold 0 0.7252（門檻有洩漏，§3） | **0.69988** |
| S27 | E51 fold 0 單一模型 + hflip TTA + `v7s2_ens.json` | fold 0 0.6811（原始） | 0.65528 |

- S26 只用了一個 fold 的模型，就比 S24（20 個模型、五折 ensemble）高 0.0158。第 4 版的經驗是五折平均比單一 fold 高約 0.01 – 0.016（S6 → S10 +0.0166、S12 → S11 +0.0154），所以 E50 的五折還有增加的空間。
- S27 比 S14（ConvNeXt-Tiny fold 0，0.63326）高，但比 S24 低很多。這和 fold 0 的結果一致。
- 兩份在 Kaggle 上的描述誤寫為 S24、S25（與第 8 版的 S24、S25 重複），以 `submissions/log.csv` 的 S26、S27 為準。
- 兩份都在 lab 上以 `make_sub.sh` 產生（e09_lab_a5000.md §4.4），都沒有使用 test 影像。

---

## 6. 下一步

| 項目 | 條件與做法 |
| --- | --- |
| E50 五折平均 | fold 4 完成後（約 11/16 清晨）在 lab 上做五個 fold 的平均，加 hflip TTA 後提交 |
| E50 的 OOF 門檻 | 五個 fold 的 OOF 擬合 E50 自己的門檻，並以留一折估計無洩漏的分數（`main.py oof` + `tune-presence`，或 `ensemble_tune`） |
| E50 加入現有 ensemble | 把 S24 的 20 個 checkpoint 傳到 lab，以 OOF 重新選權重。E50 比其他成員強很多，預期權重會集中在 E50；本地五折是否比 E50 單獨更高，要實際算過才知道 |
| E53（ViT-H+/16） | 條件已成立（E50 比所有 ConvNeXt 都好）。886M 參數，一個 fold 估計 15 小時以上；先在 fold 0 做冒煙測試，確認放得進 24 GB 再決定 |
| E51、E52 | 不擴展到五折 |
| 報告 | DINOv3 License 列入附錄；第 9 版的結果寫入 LaTeX 報告 |

# e05 實作文件（第 5 版）：不同架構的模型

> 文件建立日期：2026-10-26
> 對應計畫：[00_implementation_plan.md](00_implementation_plan.md) §13.2（E10 SegFormer-B2、E12 ConvNeXt）
> 前一版：[e04_report.md](e04_report.md)（第 4 版最佳 S11：E08a 五折 + 微調 10 epochs + hflip TTA，public 0.64159）
> 時程：2026-10-26 先以本週剩餘的 3.7 小時 GPU 額度跑 fold 0；五折版本視結果於 10/31 額度重置後執行
> 結果：[e05_report.md](e05_report.md)（E12a 0.6572、E10 0.6422；跨架構 ensemble S15 public 0.64927；成員微調 10 epochs 後 S17 public 0.65336）

到第 4 版為止，所有模型都是 **UNet + EfficientNet-B4**（E08a 系列）。第 4 版確認增加訓練量在五個 fold 與 public 上都有一致的增加，但架構本身從 v2 的 encoder 比較（E07a）之後就沒有再變動。第 5 版在相同的 loss、augmentation 與訓練長度下，比較兩個不同家族的架構：

1. 單一模型是否能超過 E08a。
2. 即使單一模型沒有更好，不同架構的模型放進 ensemble 時，錯誤較不相關，可能比同架構的五折平均增加更多。

---

## 1. 實驗

| ID | 架構 | Encoder（預訓練） | 輸出解析度 | 參數 | 與 E08a 的差異 |
| --- | --- | --- | --- | --- | --- |
| E08a（對照） | UNet | EfficientNet-B4（ImageNet） | 原解析度 | 20.2M | — |
| **E10** | **SegFormer** | MiT-B2（ImageNet） | **1/4，雙線性放大** | 24.7M | 架構與 encoder；encoder 學習率 ×0.2 |
| **E12a** | UNet | **ConvNeXt-Tiny**（timm，ImageNet） | 原解析度 | 31.9M | 只換 encoder |

- **E10（SegFormer-B2）**：Transformer encoder 與輕量的 All-MLP decoder（00_implementation_plan.md §6.3）。論文在 Cityscapes-C（含霧等 corruption）上顯示比 CNN 穩健，與本作業的 Fog / Dust 有關。輸出為 1/4 解析度，1–4 px 的碎片可能因此遺失（01_dataset.md §6.1），這是已知的風險。
  - 學習率：SegFormer 論文使用 AdamW 6e-5，因此 encoder 使用 3e-4 × 0.2 = 6e-5，decoder 維持 3e-4。這是除了架構之外唯一改動的超參數，原因是 Transformer encoder 在 3e-4 下容易不穩定。
- **E12a（UNet + ConvNeXt-Tiny）**：現代 CNN encoder，保留原解析度的 UNet decoder。計畫中的 E12 是 UPerNet（1/4 輸出），這裡改用 UNet，讓「只換 encoder」的比較更乾淨。ConvNeXt 沒有 1/2 解析度的特徵，UNet 的最上層 skip connection 由 smp 處理。
- 其餘設定與 E08a 相同：CE + 0.5 Lovász、batch 8、512 crop、AdamW 3e-4、cosine、EMA、AMP、30 epochs、fold 0。

**本機速度測試**（MPS，batch 8，512×512，一個訓練步）：

| 模型 | 秒 / 步 | 相對 E08a |
| --- | --- | --- |
| UNet + EfficientNet-B4（E08a） | 0.74 | 1.00 |
| UNet + RegNetY-040 | 0.52 | 0.70 |
| UNet + ConvNeXt-Tiny（E12a） | 0.61 | 0.82 |
| SegFormer-B2（E10） | 0.60 | 0.81 |
| UPerNet + ConvNeXt-Tiny | — | MPS 上的 adaptive pooling 不支援非整除尺寸，未測 |

---

## 2. 程式變更

| 檔案 | 變更 |
| --- | --- |
| `src/models/factory.py` | `ARCHS` 加入 `segformer`（smp.Segformer） |
| `src/engine/train.py` | `train.time_budget_hours`：第一個 epoch 結束後，依實測的每個 epoch 時間縮短總 epoch 數，並重建 cosine 排程、推進到目前的步數。目的：Kaggle 額度用完時 session 會被中止，輸出可能遺失；本週只剩 3.7 小時，設定 2.6 小時的訓練預算保留餘裕 |
| `configs/v5/` | `e10_segformer_b2.yaml`、`e12a_unet_convnext_tiny.yaml` |
| `src/engine/predict.py` | `ensemble --ckpts config.yaml:best.pt ...`：不同架構的模型可以一起平均 |
| `src/analysis/ensemble_eval.py` | fold 0 上單一模型與 ensemble 的評估（所有成員都沒看過該 fold） |
| `tests/test_v5.py` | 時間預算縮短後的學習率與「新長度的全新排程」在同一步相同；兩個新設定可以建立並輸出原解析度 |

在 Kaggle 上的實測：SegFormer 每個 epoch 約 247–252 秒，ConvNeXt 約 239–244 秒（第一個 epoch 為 253、257 秒），30 epochs 都在 2.6 小時內，沒有縮短。

---

## 3. 判斷方式

| 比較 | 用途 |
| --- | --- |
| 與 E08a fold 0（30 epochs）比較原始與過濾後的分數 | 單一模型是否更好；差距 < 0.005 視為相同 |
| 各類 IoU、誤報／漏報 | SegFormer 的 1/4 輸出是否在小類別（fence、car、tree-D）上較差 |
| Adverse-Val（第 2 版合成） | 是否對霧／沙塵較穩健（僅作參考，e03、e04 的經驗顯示合成驗證集不能代表真實 Fog / Dust） |
| 與 E08a 的 fold 0 預測做 softmax 平均 | 不同架構的 ensemble 是否比單一模型好（本地 fold 0 可以無洩漏地評估，因為兩者都只用 fold 1–4 訓練） |

若單一模型或 ensemble 的增加超過 seed 雜訊（約 0.005），10/31 額度重置後再訓練五折，並與 S11 比較。

---

## 4. 追加：成員微調 10 epochs（session C9）

以本週剩下的約 1.5 小時額度，對 E10 與 E12a 套用第 4 版 F0 的做法（從 fold 0 的 checkpoint 再訓練 10 epochs、學習率 1e-4、warmup 0.5 epoch、cosine、只用正常影像）。

| 設定檔 | 初始權重 | 其他 |
| --- | --- | --- |
| `configs/v5/e10_ft10.yaml` | `assets/e10_fold{fold}_best.pt` | 保留 encoder 學習率 ×0.2；時間預算 0.85 小時 |
| `configs/v5/e12a_ft10.yaml` | `assets/e12a_fold{fold}_best.pt` | 時間預算 0.85 小時 |

- 兩個 checkpoint 加入私人 dataset `uav-seg-v4-assets`；`init_from` 檢查 fold 與 `split_seed` 一致。
- 實測每個 epoch 約 254–258 秒，10 epochs 都在預算內；session 約 0.8 小時。
- 結果見 e05_report.md §3.1 與 §4（S17）。

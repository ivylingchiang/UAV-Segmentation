# v10：基本資料增強的 ablation（排程：2026-11-23 那週的 Kaggle 實驗）

## 1. 目的

報告的 Preprocessing & Augmentation（佔 10%）要求說明資料增強對模型表現的幫助。最終模型使用的三種基本增強（512 × 512 隨機裁切、水平翻轉、色彩抖動）從 baseline 起一直開著，從未做過「有／沒有」的對照，報告目前只能以理由和翻轉 TTA 的增益作為間接證據。本實驗補上直接的對照。

## 2. 設計

以最簡單、最快的 baseline 為對照：E06（U-Net + ResNet-34、CE、30 epochs、fold 0、seed 42），其餘設定完全不變，只改增強。

| 實驗 | Config | 隨機裁切 | 水平翻轉 | 色彩抖動 | 對照 |
| --- | --- | --- | --- | --- | --- |
| E06（已有） | [configs/e06_unet_r34_30ep.yaml](../configs/e06_unet_r34_30ep.yaml) | 有 | 有 | 有 | 0.5437（seed 42）、0.5486（seed 7） |
| E60 | [configs/e60_r34_30ep_noaug.yaml](../configs/e60_r34_30ep_noaug.yaml) | 有 | 無 | 無 | — |
| E61 | [configs/e61_r34_30ep_fliponly.yaml](../configs/e61_r34_30ep_fliponly.yaml) | 有 | 有 | 無 | — |

- 隨機裁切必須保留：整張 800 × 600 的訓練影像以 batch 8 放不進 T4 的記憶體，且裁切同時是記憶體需求，不只是增強。
- E06 → E61 → E60 可分開看色彩抖動與翻轉各自的效果。
- 雜訊：E06 兩個 seed 相差 0.0049，差異小於約 0.01 視為無法判定（與報告第 7.1 節相同的準則）。
- 兩個實驗放在同一個 Kaggle session 的兩張 T4 上平行跑；E06 每 epoch 約 122 s，預計整個 session 約 1.2 小時。
- 不使用測試影像。

## 3. 執行（送出前先確認）

```bash
python scripts/package_kaggle.py --name v10-a \
    --exp configs/e60_r34_30ep_noaug.yaml:0:e60 \
    --exp configs/e61_r34_30ep_fliponly.yaml:0:e61
kaggle datasets version -p build/kaggle/code -r zip -m "v10: augmentation ablation configs"
kaggle kernels push -p build/kaggle/kernel --accelerator NvidiaTeslaT4
```

輸出下載到 `outputs/kaggle/v10_a/`，記錄 raw score、mIoU、FP / FN 與每 epoch 曲線。

## 4. 結果寫入報告

- 報告第 3.4 節的增強比較表（`tab:aug-ablation`）或第 3.2 節新增一小表：E06 / E61 / E60 三列。
- 第 3.2 節「沒有直接 ablation」的敘述改為實際結果；若差異小於雜訊，照實寫「在此設定下無法判定」。
- 同步更新中文對照版 `report/report_zh.md`，重新編譯並以 `python scripts/package_moodle.py --record` 重新打包。

## 5. 結果（2026-11-24）

Kernel `uav-seg-v10-a-p100`（T4 排隊卡住兩次後改名重推；P100 未被接受，實際仍為兩張 T4，與 E06 同一種卡）。輸出：`outputs/kaggle/v10_a/`。

| 實驗 | 增強 | Score | Δ vs E06 | mIoU | FP / FN | best epoch |
| --- | --- | --- | --- | --- | --- | --- |
| E06 | 裁切、翻轉、抖動 | 0.5437 | — | 0.6141 | 1.27 / 0.92 | 29 |
| E06-s7 | 同上，seed 7 | 0.5486 | +0.0049 | 0.6200 | 1.20 / 1.00 | 27 |
| E61 | 裁切、翻轉 | 0.5440 | +0.0003 | 0.6277 | 1.36 / 0.88 | 30 |
| E60 | 只有裁切 | 0.5498 | +0.0061 | 0.6291 | 1.29 / 0.86 | 28 |

- 三組差距最多 0.0061，小於 0.01 的雜訊門檻：在 30 epoch R34 的設定下，翻轉與色彩抖動對第 0 折驗證集沒有可量測的增益。
- 最後一個 epoch 的 train loss：E06 0.241、E61 0.219、E60 0.201；增強越少，訓練集擬合得越好，但驗證分數不變。
- 已寫入報告 §3.2（表 7）、§3.4 末段、§6.3，以及 `report/report_zh.md`。

## 6. Adverse-Val（v10-b，2026-11-23）

Kernel `uav-seg-v10-b`（`kaggle/run_adverse.py`，兩張 T4，約 13 分鐘）；checkpoint 由 v2-b1、v2-b3、v10-a-p100 的輸出掛載。原始分數，無過濾、無 TTA。輸出：`outputs/kaggle/v10_b/`。

| 實驗 | Clean | Fog s3 | Dust s3 | Adverse（Δ） | Alt |
| --- | --- | --- | --- | --- | --- |
| E06 | 0.5437 | 0.4298 | 0.4174 | 0.4236 | 0.5240 |
| E06-s7 | 0.5488 | 0.4458 | 0.4323 | 0.4390（+0.015） | 0.5280 |
| E61（無抖動） | 0.5440 | 0.3251 | 0.3362 | 0.3306（−0.093） | 0.4834 |
| E60（只有裁切） | 0.5498 | 0.3073 | 0.3274 | 0.3174（−0.106） | 0.4840 |

- 色彩抖動：乾淨影像上看不出效果，但在合成霧／塵上 +0.09（約 6 倍於 seed 差異 0.015），alt 變體 +0.04。
- 翻轉：E61 → E60 只差 −0.013，在 seed 差異內，兩種設定都沒有可量測效果。
- 這裡沒有模型用合成天候訓練，所以不會有第 3.4 節「同一個合成器」的高估問題；但合成霧比真實霧亮，真實 Fog / Dust 上的增益大小仍未知（可用 E60 / E61 的 test_masks.zip 送 public LB 驗證，需先確認）。
- 已寫入報告表 7（新增 Fog、Dust、Adverse、Alt 欄，移除 mIoU 與 FP / FN）、§3.2、§3.4、§6.3 與中文版。

## 7. Public leaderboard（2026-11-24）

原始預測（無 TTA、無過濾），由 kernel 輸出的 test_masks 以 `main.py submit` 轉成提交檔（`submissions/v10_*_raw.zip`）。

| 實驗 | Clean | Adverse | Public |
| --- | --- | --- | --- |
| E06 | 0.5437 | 0.4236 | 0.50335 |
| E61（無抖動） | 0.5440 | 0.3306 | 0.50606 |
| E60（只有裁切） | 0.5498 | 0.3174 | 0.50490 |

- Adverse-Val 上抖動 +0.093，若轉移到真實 Fog / Dust（測試集 20%），public 應 +0.019；實際三者差距 < 0.003，E06 反而最低。合成天候上的增益沒有轉移到真實天候，與 §3.4 天候增強的結論相同。
- 結論：在 R34 30 epoch 的設定下，翻轉與抖動沒有可量測的增益，也沒有可量測的損失。
- 報告寫法：表 7 改為 Clean / Adverse / Alt / Public 四欄；保留增強的理由引用 Steiner et al. 2022（TMLR，AugReg 的效益隨模型容量與訓練長度變化，對太小或訓練太短的模型可能有害），並註明最終模型上未驗證。引用內容已對照原文（§4.4、§7）；「大模型受益更多」原文只對正則化明說，報告未這樣寫。


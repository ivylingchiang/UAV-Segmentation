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

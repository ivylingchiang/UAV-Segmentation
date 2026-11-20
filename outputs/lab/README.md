# 實驗室 A5000 訓練結果（v9）

本資料夾保存在實驗室 A5000（UCLab-A5000-ivy2）上訓練的 v9 實驗結果，對應 commit `7eb82c8`。

| 資料夾 | 內容 |
|---|---|
| `e50_dpt_vitl_dinov3/` | E50，fold0 到 fold4 |
| `e51_unet_convnext_large_dinov3/` | E51，fold0 |
| `e52_unet_convnext_small_dinov3/` | E52，fold0 |
| `e52b_dinov3_small_enclr01/` | E52b，fold1 到 fold4（fold0 在 Kaggle `v9_c32`） |
| `e54_e50_hr15_ft10/` | E54，fold0 到 fold4 |
| `e50_scale_arms/` | E50 測試時縮放比較 |
| `ensemble_v9*/` | ensemble 權重搜尋結果 |
| `logs/` | A5000 上的 stdout log |
| `scripts/` | A5000 上的排程腳本 |

每個 fold 資料夾含 `config.yaml`、`metrics.csv`、`train.log`、`val_summary.json`、`oof_stats.npz`、`val_confusion.npy` 和 `figures/`。

## 不在 git 裡的檔案

以下檔案太大，放在 Hugging Face 私人 repo `Ivyling000/uav-seg-checkpoints`：

- 各 fold 的 `best.pt`，路徑與本資料夾相同，例如 `e54_e50_hr15_ft10/fold0/best.pt`。
- `ensemble_v9*/oof/fold*.npz`。

下載範例：

```python
from huggingface_hub import hf_hub_download
path = hf_hub_download("Ivyling000/uav-seg-checkpoints", "e54_e50_hr15_ft10/fold0/best.pt")
```

`last.pt`（含 optimizer 狀態）沒有保留。

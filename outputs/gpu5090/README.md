# RTX 5090 訓練結果（v11–v12）

本資料夾保存在 RTX 5090（32 GB）上訓練的 v11–v12 實驗結果。主機環境與同步方式見 [dev/e11_implementation.md](../../dev/e11_implementation.md)，排程腳本是 `scripts/lab/run_v12.sh`。

| 資料夾 | 內容 |
|---|---|
| `e55_e54_hr20_ft10/` | E55：E54 以 2 倍輸入再微調 10 epochs，fold0 到 fold4（S38、S39、S40 的模型） |
| `e56_e52b_hr15_ft10/` | E56：E52b 以 1.5 倍輸入微調 10 epochs，只跑 fold0 |
| `e56l_e52b_hr15_ft60/` | E56L：同 E56，但微調 60 epochs，fold0 到 fold4 |
| `e57_dinov3_large_enclr01/` | E57：UNet + DINOv3 ConvNeXt-L，encoder 學習率 ×0.1，fold0 到 fold4 |
| `e53_dpt_vithp_dinov3/` | E53：DPT + DINOv3 ViT-H+/16（885.6M 參數），原始解析度 60 epochs，只跑 fold0：0.7291（E50 ViT-L fold0 0.7223），每折約 4.4 小時 |
| `ensemble_v12e55/` | E55 ×5 的門檻擬合與留一折評估（S39 用擬合的門檻，S40 用 `v4_f0_tta`） |
| `ensemble_v12all/` | E55、E55（x1.5 推論）、E52b、E56L、E57 各 5 fold 的權重（0.2 格點）與門檻擬合、留一折評估（S41：E55 0.6 + E56L 0.4）；`pair_analysis.json` 是 `src/analysis/ensemble_pairs.py` 的輸出（兩兩混合的分數、各類別與各天氣的增益） |
| `final_oof/` | `src/analysis/final_oof.py` 的輸出：S41（E55 0.6 + E56L 0.4）與 S39（E55 單獨）在全部 4000 張 OOF 驗證影像上的分數、各類別 IoU、天氣、FP/FN 與 confusion counts（`summary.json`），以及每張影像的分數（`image_scores.csv`）；報告 §8 的圖由 `src/analysis/final_oof_figures.py` 在本機產生。預測遮罩 `masks/` 沒有保留 |
| `e55c_e54_hr15_ft10more/` | E55c：E54 以 1.5 倍輸入再訓練 10 epochs（E55 的 lr 與 batch），只跑 fold0，是 E55（2 倍輸入）的對照組：0.7483（第 8 epoch；E54 0.7471、E55 0.7663），所以 E55 的增益來自 2 倍輸入，不是多訓練的 10 epochs |
| `logs/` | 5090 上的 stdout log 與排程 log；`failed_20261201/` 是中斷或被取代的排程 |

每個 fold 資料夾含 `config.yaml`、`metrics.csv`、`train.log`、`val_summary.json`、`oof_stats.npz`、`val_confusion.npy` 和 `figures/`。

## 注意事項

- **E55 fold0 的 `val_summary.json`** 後來被 `run_e55_sub.sh` 的 `main.py eval --tta hflip --presence configs/presence/v7s2_ens.json` 覆蓋了。檔案裡的 `val_official` 0.7686 是有 hflip TTA 的分數，`val_official_pp` 0.7681 是再加上過濾的分數。原始分數（無 TTA、無過濾）是 0.7663，見 `metrics.csv` 與 `train.log` 的 epoch 10。其他 fold 的 `val_summary.json` 都是原始分數。
- 在 `ensemble_v12all/` 的 members 檔案（`configs/v12/ensemble_members_v12all_sel.json`）中，名稱 `E56` 指的是 E56L（`e56l_e52b_hr15_ft60`，微調 60 epochs）。
- E53 的 `logs/e53_smoke_b8*.log` 是開跑前的 batch 8 記憶體測試。
- 排程 log 開頭記錄的 commit `300e283`，在目前的 git 歷史中是 `0bb89c1`（檔案內容相同）。
- log 裡出現的家目錄路徑與帳號名稱已經改成 `~/` 與 `user`。

## 不在 git 裡的檔案

最終模型 S41 的檔案放在 Hugging Face 私人 repo `Ivyling000/uav-seg-checkpoints`，路徑與本資料夾相同（例如 `e55_e54_hr20_ft10/fold0/best.pt`），2026-12-05 上傳，sha256 與 5090 上的原檔一致：

- E55 的 `e55_e54_hr20_ft10/fold*/best.pt`（每個約 1.37 GB）與 E56L 的 `e56l_e52b_hr15_ft60/fold*/best.pt`（每個約 214 MB）。
- `ensemble_v12e55/oof/fold*.npz` 與 `ensemble_v12all/oof/fold*.npz`（後者每個約 16 MB）。

兩者的訓練起點 E54 與 E52b 的 checkpoint 見 [outputs/lab/README.md](../lab/README.md)。

5090 上的工作目錄 `~/uav-seg` 在 2026-12-05 收尾時刪除，以下檔案沒有保留：

- 所有 `last.pt`（含 optimizer 狀態）。
- E57、E53、E55c、E56 的 `best.pt`。這些實驗都沒有進入最終模型，設定、分數與 log 留在各自的資料夾。
- `final_oof/masks/`（4000 張 OOF 預測遮罩）。報告 §8 的圖與 `image_scores.csv` 已經在 git 裡。

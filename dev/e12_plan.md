# v12 規劃：三天內完成剩下的實驗並重新繳交（2026-12-01 – 12-04）

> 狀態（2026-12-01 18:00）：使用者確認這三天 5090 只跑本專案。`run_v12.sh` 已排在 `run_e55_sub.sh`（E55 fold 0 提交）之後，取代 `run_v11_next.sh`；log 在 `logs/queue_v12.log`。新增 `configs/v12/`（E56、E57、E55 的 x1.5 推論、三個 ensemble 成員檔）。E52b 五個 `best.pt` 已同步到 `outputs/e52b_dinov3_small_enclr01/fold0–4`。

> 更新（2026-12-01 19:04）：使用者要求 E56 先試 60 epochs。fold 0 同時跑 E56（10 epochs）與 E56L（60 epochs，`configs/v12/e56l_e52b_hr15_ft60.yaml`）；E56L ≥ E56 + 0.005 時 fold 1–4 改用 E56L，否則維持 E56。ensemble 成員檔依結果由模板產生（`ensemble_members_*_sel.json`）。`run_v12.sh` 已換成新版，等 E55 fold 1 的訓練程序結束後接手（fold 1 已完成就跳過）。從頭訓練的 E57、E53 原本就是 60 epochs；E55 維持 10 epochs（fold 0 的曲線在第 9–10 個 epoch 已收斂，60 epochs 四折需約 40 小時）。

## 1. 目標與限制

- 目標：12/03 晚上前得到新的最終模型與兩個最終提交，12/04 前把更新後的報告與 zip 重新上傳 Moodle（截止 12/13，留緩衝）。
- 算力：主要用 gpu-5090（32 GB）。它也跑使用者另一個專案的佇列，兩者不能同時跑；本規劃假設這三天 5090 只跑本專案。Kaggle T4 只當備援（2 倍輸入的 ViT-L 在 T4 上太慢）。
- 不使用測試影像；所有權重與門檻都在 OOF 上選，沿用 v9 的無洩漏評估（`scripts/lab/run_ens.sh`）。

## 2. 候選實驗與優先順序

依「三天內能完成五折、能進最終 ensemble」排序。只有 fold 0 的實驗只能寫進報告，不能進 ensemble。

| 優先 | 實驗 | 內容 | 單折時間（5090，估計） | 五折 | 進 ensemble 的條件 |
| --- | --- | --- | --- | --- | --- |
| 1 | E55（已在跑） | E54 以 2 倍輸入再微調 10 epochs（ViT-L） | 1 h 37 m（實測） | 約 8 h | fold 0 已 +0.0188，直接五折 |
| 2 | E55-ms | E55 推論時平均 x1.5 與 x2（多尺度 TTA） | 只需推論 | — | OOF 上比單一尺度高才用 |
| 3 | E56 | E52b（DINOv3 ConvNeXt-S，encoder LR 0.1x）以 1.5 倍輸入微調 10 epochs | 約 20 min | 約 1.5 h | 報告第 8.6 節列為未測試；成本最低的第二成員改進 |
| 4 | E57 | DINOv3 ConvNeXt-L，encoder LR 0.1x，60 epochs（換 encoder） | 約 1.3 h | 約 6.5 h | fold 0 ≥ E52b fold 0（0.7127）才跑 fold 1–4。E51（同 encoder、完整 LR）是 0.6811；LR 0.1x 讓 ConvNeXt-S 從 0.6748 升到 0.7127 |
| 5 | E53 | DINOv3 ViT-H+/16（0.84B），原生尺寸 60 epochs（換 encoder） | 6 – 7 h | 約 33 h，三天內做不完 | 只跑 fold 0，與 E50 fold 0（0.7223）比，寫進報告；不進 ensemble |

不列入：EoMT（需要新模型與 Hungarian loss，三天內風險太高）、第二個 seed（只量雜訊，不改善分數）、天候相關方法（v3 / v4 已證明在 public 上沒有可量測的增益）。

## 3. 時程（5090，依序執行）

| 時間（估計） | 工作 | 產出 |
| --- | --- | --- |
| 12/01 18:10 – 18:25 | E55 fold 0 單模型提交（`run_e55_sub.sh`，與 S31 同設定） | S38 public，對照 S31 0.72145 |
| 12/01 18:25 – 12/02 01:00 | E55 fold 1–4（`run_v11_next.sh`） | E55 五折 |
| 12/02 01:00 – 02:30 | E56 五折 | E56 五折 |
| 12/02 02:30 – 03:50 | E57 fold 0 | 是否跑 E57 fold 1–4 |
| 12/02 03:50 – 09:00 | E57 fold 1–4（通過才跑；否則直接進下一步） | E57 五折 |
| 12/02 09:00 – 14:00 | Ensemble：收集 E55、E55-ms、E56、E57 的 OOF，與既有的 E54、E52b 一起選權重與門檻，逐折無洩漏驗證；最佳兩個組合做測試預測 | 兩個候選提交 |
| 12/02 下午 | 兩個 ensemble 送 Kaggle（先確認） | S39、S40 |
| 12/02 14:00 – 21:00 | E53 fold 0（只為報告；時間不夠就取消） | ViT-H+ 與 ViT-L 的比較 |
| 12/03 | 更新報告（摘要、第 4、6、7、8、9 章、附錄 A 指令）與中文對照版；選定 Kaggle 最終兩個提交 | 新的 report.pdf |
| 12/03 晚上 | `make -C report`、`python scripts/package_moodle.py --record`、PR；使用者重新上傳 Moodle | 新的 zip 與 manifest |
| 12/04 | 緩衝 | |

E55 fold 1–4 完成後，目前的 `run_v11_next.sh` 會接著跑 E53 fold 0。照本規劃要改成先跑 E56、E57，最後才跑 E53，已換成 `run_v12.sh`（§4），ensemble 排在 E53 之前；E55 在 x1.5 推論（`configs/v12/e55_eval_x15.yaml`）當成另一個 ensemble 家族，權重在 OOF 上選，等於有權重的兩尺度 TTA。

## 4. 要新增的檔案

| 檔案 | 內容 |
| --- | --- |
| `configs/v12/e56_e52b_hr15_ft10.yaml` | 以 E52b 為 base；`input.scale: 1.5`、`train_crop: [768, 768]`、`init_from: ../outputs/e52b_dinov3_small_enclr01/fold{fold}/best.pt`、10 epochs、LR 1e-4、warmup 0.5 |
| `configs/v12/e57_dinov3_large_enclr01.yaml` | 以 E51 為 base；`encoder_lr_mult: 0.1`，其餘同 E52b |
| `configs/v12/ensemble_members_*.json` | 候選家族與各自的 checkpoint |
| `scripts/lab/run_v12.sh` | 佇列：E56 五折 → E57 fold 0（門檻）→ E57 fold 1–4 → E53 fold 0；每步寫 log，失敗即停 |

E52b 的五個 `best.pt` 要先同步到 5090：fold 1–4 在本機 `outputs/lab/`，fold 0 是 Kaggle 訓練的，在 `outputs/kaggle/v9_c32/` 或 HF repo。

## 5. 判定規則

- 雜訊：單一模型 seed 差異約 0.005；ensemble 的比較用五折無洩漏分數，逐折同方向才算。
- E57：fold 0 < 0.7127 就停，不跑 fold 1–4。
- 最終提交：五折無洩漏分數最高的組合，加上一個較保守的組合（例如 E55 × 5 單一家族），與目前的 S32 / S33 比較 public 後，選兩個作為 Kaggle 最終提交。
- 報告只在最終模型改變時大幅改寫；若新組合沒有比 S32（0.7651 / 0.73153）好，報告只補一節「v11–v12 追加實驗」。

## 6. 風險

| 風險 | 處理 |
| --- | --- |
| 5090 被另一個專案占用 | 先確認；若被占用，E56 / E57 fold 0 改到 Kaggle T4（各約 3 – 6 h），E53 取消 |
| Ensemble 收集 OOF 時間超出（2 倍輸入推論較慢） | 先做 E55 + E52b 與 E55 + E56 兩組，其餘家族視時間加入 |
| 報告改寫時間不足 | 12/04 緩衝；最壞情況只交「追加實驗」一節，最終模型維持 S32 |

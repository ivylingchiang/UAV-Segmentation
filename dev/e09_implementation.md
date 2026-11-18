# e09 實作文件（第 9 版）：DINOv3 encoder（lab A5000）

> 文件建立日期：2026-11-14（規劃）；2026-11-15 加入實際時間與 fold 0 的結果（§4、§5）；2026-11-16 加入五折的時間；2026-11-18 補上 E52b、E54 五折與 ensemble 的實際設定、時間與最終狀態（§2.3 – §2.5、§4、§5、§6）
> 前一版：[e08_implementation.md](e08_implementation.md)、[e08_report.md](e08_report.md)；規劃時（11/14）的最佳提交為 S22（public 0.67780，五折無洩漏 0.7174，e07_report.md §8），11/15 由第 8 版的 S24（public 0.68404，五折 0.7227，e08_report.md §5）取代
> 結果：[e09_report.md](e09_report.md)；lab 機器上的目錄、腳本與操作流程：[e09_lab_a5000.md](e09_lab_a5000.md)

---

## 1. 動機

| 項目 | 依據 |
| --- | --- |
| 目前的 SOTA | 通用語意分割的最佳結果來自 foundation model encoder 加 mask decoder：DINOv3 ViT-7B + Mask2Former 在 ADE20K 為 63.0 mIoU（arXiv 2508.10104）。第 7 版也顯示 encoder 越大越好（Tiny → Small 五個 fold 平均 +0.0094） |
| 完整的 SOTA 不能直接用 | ViT-7B 只有權重就約 14 GB（fp16），24 GB 無法 fine-tune；Mask2Former 輸出 1/4 解析度，而 GT 縮到 1/4 再放大的上限只有約 0.738（00_implementation_plan.md §0.1.2 第 3 點）；類別定義不同，必須重新 fine-tune |
| 可以用的部分 | DINOv3 的 ViT-L / ViT-H+ 與由 ViT-7B 蒸餾出的 ConvNeXt（Tiny – Large）權重，timm 1.0.30 都有（`*.dinov3_lvd1689m`），接上全解析度輸出的 decoder 即可 |
| 為什麼用 lab 機器 | Kaggle 的 T4 只有 16 GB、session 最多 12 小時，ViT-L 與 ConvNeXt-Large 都很吃緊；lab 的 RTX A5000 有 24 GB、支援 bf16、沒有每週額度。Kaggle 的額度繼續用於 Small 60 的五折（e08_implementation.md §6） |

---

## 2. 實驗

所有實驗都在 fold 0、同一切分與 seed，loss（CE + 0.5 per-image Lovász）、資料增強、EMA、cosine schedule 都與 E12a / E12b 相同，60 epochs。比較對象：Tiny 60（0.6827）、Small 60（0.6903，規劃時最強的單一模型）、fold 0 的四架構 ensemble（過濾後 0.7018；11/15 起改以 S24 的 fold 0 ensemble 0.7057 比較，e08_report.md §5.2）。

| ID | 模型 | encoder 權重 | 參數 | 改動 | 用途 | 順序 |
| --- | --- | --- | --- | --- | --- | --- |
| **E50** | DPT | DINOv3 ViT-L/16 | 343M | encoder LR × 0.1、bf16、gradient checkpointing | 最接近 SOTA、能放進 24 GB 的模型 | 1 |
| **E51** | UNet | DINOv3 ConvNeXt-Large | 203M | bf16 | 全解析度 decoder 的最大 encoder | 2 |
| **E52** | UNet | DINOv3 ConvNeXt-Small | 約 54M | bf16 | 與 Small 60（in12k 權重）只差預訓練權重，分離「權重」與「模型大小」的效果 | 3 |
| E53（選做） | DPT | DINOv3 ViT-H+/16 | 886M | 同 E50 | 只有 E50 超過 ConvNeXt 且放得進 24 GB 時才做 | 4 |

設定檔：`configs/v9/e50_dpt_vitl_dinov3.yaml`、`e51_unet_convnext_large_dinov3.yaml`、`e52_unet_convnext_small_dinov3.yaml`、`e53_dpt_vithp_dinov3.yaml`。

### 2.1 E50：DPT + DINOv3 ViT-L

- DPT（smp 0.5 的 `smp.DPT`）把 ViT 第 5、12、18、24 層的 token 重組為 stride 4、8、16、32 的特徵，再由粗到細融合，最後上採樣到原尺寸。ViT 的 patch 是 16，最細的資訊來自 stride 16 的 token 加上反卷積，能否保住 1 – 4 px 的碎片是這個實驗的主要問題。
- DINOv3 使用 RoPE 位置編碼，不需要固定輸入尺寸：訓練時 512 × 512 的 crop（1024 個 token），驗證時整張 608 × 800（1900 個 token）。本機已確認輸出為全解析度（`tests/test_v9.py`）。
- encoder 的學習率為 decoder 的 0.1 倍（3 × 10⁻⁵），是 ViT fine-tune 的常見設定；layer-wise LR decay 不做。
- bf16 autocast（A5000 是 Ampere，不需要 loss scaling）；encoder 使用 gradient checkpointing。若 batch 8 仍放不下，改為 batch 4（學習率不變），並在報告中註明。

### 2.2 E51、E52：UNet + DINOv3 ConvNeXt

- 與 E12a / E12b 相同的 UNet decoder，只換 encoder 名稱。ConvNeXt 沒有 stride 2 的特徵，與 E12a 相同。
- DINOv3 的 ConvNeXt 權重沒有在 ImageNet 上做監督式 fine-tune（`lvd1689m` 為自監督預訓練加蒸餾），與目前的 `in12k_ft_in1k` 不同；E52 用來確認這個差別本身的效果。

### 2.3 E54：E50 以放大 1.5 倍的輸入微調（11/16 規劃）

依據：E50 五折 OOF 的失分 0.263 中，78%（0.205）來自「類別有抓到但 IoU 不夠」，預測面積 500 px 以下的平均 IoU 只有 0.06 – 0.31；漏報占 20%（0.053），誤報只占 2%（0.004）。後處理已經沒有空間，剩下的要靠模型看得更細。ViT 的 patch 是 16，600 × 800 的影像只有 38 × 50 個 token。

| 項目 | 內容 |
| --- | --- |
| 設定檔 | `configs/v9/e54_e50_hr15_ft10.yaml`（繼承 E50） |
| 輸入 | `input.scale: 1.5`：訓練時影像先放大到 900 × 1200（影像 bilinear、mask nearest）再取 768 × 768 的 crop；推論時 `forward_padded` 以同樣倍率放大，logits 再縮回原尺寸。等效 patch 約 11 px |
| 初始權重 | 同一個 fold 的 E50 `best.pt`（`train.init_from`，路徑以 lab 的 `code/` 為起點） |
| 訓練 | 10 epochs、batch 4（每張影像的 token 數是 2.25 倍）、學習率 5 × 10⁻⁵（F0 微調的 1 × 10⁻⁴ 依 batch 減半）、encoder × 0.1、warmup 0.5 epoch |
| 時間估計 | 每個 fold 約 2.5 – 3 小時（未實測）；記憶體估計約 11 GB |
| 判斷 | fold 0 比 E50（0.7223）高 0.005 以上才擴展到五折 |

**實際結果（11/17 – 11/18）**：fold 0 0.7471，比 E50 高 +0.0248，超過門檻，所以擴展到五折。五折平均 0.7600（E50 0.7367，+0.0233），每個 fold 都增加（e09_report.md §3.2、§3.3）。實際時間每個 fold 2.55 小時（每個 epoch 約 15 分鐘），GPU 記憶體約 13 GB，都接近估計。五個 fold 各自從同一個 fold 的 E50 `best.pt` 開始（設定檔中的 `fold{fold}`）。

先做的探針（不用訓練）：E50 fold 0 只在推論時放大（`configs/v9/e50_scale_arms.json`，`ensemble_tune arms`），比較原尺寸、只用 1.25 倍、只用 1.5 倍，以及與原尺寸平均的組合。第 7 版「放大的 TTA 無效」是在 CNN ensemble 上得到的，ViT 沒有測過。

---

## 3. 執行環境（lab A5000）

| 項目 | 內容 |
| --- | --- |
| 機器 | `ssh UCLab-A5000-ivy2`（帳號 ivy2），1 張 RTX A5000 24 GB、16 核心、31 GB RAM；與其他實驗室成員共用 |
| 規則 | 只使用 `/home/ivy2/uav-seg` 底下的檔案；不使用 sudo、不更動系統環境 |
| Python 環境 | `~/uav-seg/.venv`（系統 Python 3.10 建立的 venv）：torch 2.11（cu128）、smp 0.5.0、timm 1.0.30、albumentations 2.0.8 |
| 資料 | 由本機 rsync 到 `~/uav-seg/datasets/UAV_dataset`（3.6 GB）；第一次執行時建立 memmap 快取 |
| 程式 | 由本機 rsync（不含 `outputs/`、`datasets/`、`.venv/`）；commit 後同步，log 中記錄 commit |
| 執行 | `nohup .venv/bin/python main.py train --config <cfg> --fold 0 --set data.cache_dir=<cache>`，一次一個 run；開始前以 `nvidia-smi` 確認沒有其他人使用 GPU |
| 結果 | `~/uav-seg/outputs/<exp>/fold0/`，完成後 rsync 回本機 `outputs/lab/` |

### 3.1 CUDA 初始化失敗（2026-11-14，已恢復）

GPU 的 CUDA 初始化失敗：`nvidia-smi` 正常，但 driver API 的 `cuInit` 回傳 999（`CUDA_ERROR_UNKNOWN`），PyTorch 因此看不到 GPU。這是系統層級的問題，與 ivy2 的 venv 無關（直接以 `libcuda.so.1` 測試也是同樣結果）。機器已開機 41 天；常見的原因是 `nvidia_uvm` 模組的狀態異常，需要管理員重新載入模組或重新開機，無法在不使用 sudo 的情況下處理。

同日 16:40 再測試時 `cuInit` 回傳 0，PyTorch 可以使用 GPU（原因不明，沒有做任何系統操作）。之後每次開始 run 前仍先以 `cuInit` 與 `nvidia-smi` 確認。

### 2.4 E52b 與對照組：encoder 學習率 × 0.1（11/16）

E52 比 Small 60 低 0.0155，為了分開「權重」與「學習率」兩個原因，加了兩個只改 encoder 學習率的實驗（`train.encoder_lr_mult: 0.1`，與 E50 相同）。

| ID | 設定檔 | 繼承 | 改動 | 環境 |
| --- | --- | --- | --- | --- |
| E52b | `configs/v9/e52b_dinov3_small_enclr01.yaml` | E52 | encoder 學習率 × 0.1；fp16（`train.amp: true`）；`time_budget_hours: 6.5` | fold 0 在 Kaggle v9-c32（T4），fold 1 – 4 在 lab |
| 對照組 | `configs/v9/e12b_60ep_enclr01.yaml` | Small 60（`configs/v7/e12b_60ep.yaml`） | encoder 學習率 × 0.1 | Kaggle v9-c32，只有 fold 0 |

結果：E52b fold 0 0.7127、對照組 0.6996；E52b 五折平均 0.7269，比 Small 60 高 +0.0178（e09_report.md §2.1、§2.2）。

### 2.5 OOF 選參與 ensemble

做法與第 6 – 8 版相同（`src.engine.ensemble_tune` 的 collect、select、exact，再以 `main.py ensemble` 產生 test 預測），在 lab 上由 `scripts/lab/run_ens.sh <成員檔> <名稱> <權重格點數>` 執行。

| 名稱 | 成員檔 | 成員 | 門檻檔（`configs/presence/`） | 提交 |
| --- | --- | --- | --- | --- |
| `v9e50` | `configs/v9/ensemble_members_e50.json` | E50 × 五折（只擬合門檻） | `v9e50_ens.json` | S28、S29 |
| `v9e50add` | `configs/v9/ensemble_members_e50add.json` | E50 + S24 的四個架構，權重格點 0.2 | `v9e50add_ens.json` | S30 |
| `v9e54` | `configs/v9/ensemble_members_e54.json` | E54 × 五折（只擬合門檻） | `v9e54_ens.json` | S33 |
| `v9e54add` | `configs/v9/ensemble_members_e54add.json` | E54、E50、E52b、Tiny 60、Small 60，權重格點 0.2 | `v9e54add_ens.json` | S32（最終） |

成員檔中的 checkpoint 路徑以 lab 的 `~/uav-seg/code/` 為起點（`../outputs/...`），在本機不能直接執行。含 E54 的成員檔要把 E54 放在第一個，因為驗證的 batch size 取自第一個成員的設定。結果見 e09_report.md §4。

---

## 4. 時間估計

冒煙測試（batch 8、512 × 512、bf16，隨機輸入，2026-11-14）：

| 實驗 | 每步 | 記憶體峰值 | 訓練一個 epoch（400 步） | 60 epochs（含驗證，估計） |
| --- | --- | --- | --- | --- |
| E50（ViT-L，gradient checkpointing） | 0.72 秒（實際訓練約 0.83 秒） | 9.5 GB | 約 5.5 分鐘 | 約 6.5 小時 |
| E51（ConvNeXt-Large） | 0.31 秒 | 12.3 GB | 約 2 分鐘 | 約 3 小時 |
| E52（ConvNeXt-Small） | — | — | — | 約 1.5 小時 |

三個實驗以 `~/uav-seg/run_queue.sh` 依序執行（11/14 16:42 開始，log 在 `~/uav-seg/logs/`）。實際時間如下：

| 實驗 | 開始 | 結束 | 時間 |
| --- | --- | --- | --- |
| E50 fold 0 | 11/14 16:42 | 11/14 23:09 | 6.45 小時（每個 epoch 約 380 秒） |
| E51 fold 0 | 11/14 23:09 | 11/15 02:25 | 3.3 小時（每個 epoch 約 185 秒） |
| E52 fold 0 | 11/15 02:25 | 11/15 04:15 | 1.8 小時 |
| E50 fold 1 | 11/15 04:16 | 11/15 10:44 | 6.45 小時 |
| E50 fold 2 | 11/15 10:44 | 11/15 17:14 | 6.5 小時 |
| E50 fold 3 | 11/15 17:14 | 11/15 23:42 | 6.45 小時 |
| E50 fold 4 | 11/15 23:42 | 11/16 06:09 | 6.45 小時 |
| E50 OOF 選參與 test 預測（`run_ens.sh`） | 11/16 13:08 | 11/16 13:55 | 0.8 小時 |
| E50 + S24 四個架構的 ensemble（`v9e50add`） | 11/16 13:56 | 11/16 16:20 | 2.4 小時 |
| E52b fold 1 – 4 | 11/16 19:29 | 11/17 02:54 | 每個 fold 1.8 – 2.0 小時 |
| E54 fold 0 | 11/17 02:54 | 11/17 05:27 | 2.55 小時（每個 epoch 約 15 分鐘） |
| E54 fold 1 – 4 | 11/17 12:13 | 11/17 22:37 | 每個 fold 2.55 小時（fold 1 與評估共用 GPU，2.75 小時） |
| E54 × 五折的 OOF 選參與 test 預測（`v9e54`） | 11/17 22:37 | 11/18 00:11 | 1.55 小時 |
| E54 + 四個架構的 ensemble（`v9e54add`） | 11/18 00:11 | 11/18 03:43 | 3.55 小時 |

---

## 5. 判斷與後續

| 結果 | 下一步 |
| --- | --- |
| E50 或 E51 比 Small 60（0.6903）高超過 0.005 | 在 fold 0 上加入四架構 ensemble 比較（`arms`）；若 ensemble 也增加，再決定五折的訓練方式（lab 一次一個 fold，或在 Kaggle 上以較小的 batch） |
| E52 比 Small 60 高超過 0.005 | DINOv3 權重本身有效：Kaggle 上的 Small 60 五折改用 DINOv3 權重 |
| 都沒有超過 | 以 negative result 寫入報告；最終提交維持 S24 的架構（規劃時為 S22） |

五折訓練需要 4 個 fold 的額外時間（E50 約 1 – 2 天），12/4 前要決定是否放入最終 ensemble（03_results_summary.md 的每週規劃）。

**fold 0 的結果（2026-11-15，e09_report.md）**：E50 0.7223（+0.0320），符合第一列，所以 E50 的 fold 1 – 4 排在 lab 上依序訓練。E51 是 0.6811，E52 是 0.6748，都比 Small 60 低，符合第三列；E51、E52 不做五折，Kaggle 上的 Small 60 也維持原本的權重。E53 的條件已經成立，等 E50 五折完成後，先做冒煙測試。

**最終狀態（2026-11-18）**：第 9 版的實驗結束。最終提交是 S32：E54（權重 0.8）+ E52b（0.2），各五折，五折無洩漏 0.7651，public 0.73153（e09_report.md §4.3、§5）。E53（ViT-H+）沒有執行，設定檔 `configs/v9/e53_dpt_vithp_dinov3.yaml` 保留但沒有在 GPU 上跑過；第二個 seed、2 倍輸入、E54 的多尺度 TTA 也沒有做（e09_report.md §6）。

---

## 6. 程式變更

| 檔案 | 變更 |
| --- | --- |
| `src/models/factory.py` | `ARCHS` 加入 `dpt`（`smp.DPT`）；`model.grad_checkpointing: true` 時對 timm encoder 開啟 gradient checkpointing |
| `src/engine/common.py` | `autocast`：`train.amp: bf16` 時使用 bfloat16 |
| `src/engine/train.py` | 只有 fp16（`train.amp: true`）時使用 GradScaler |
| `configs/base.yaml` | `model.grad_checkpointing: false`；`train.amp` 的說明 |
| `configs/v9/*.yaml`（新增） | §2 的四個實驗 |
| `src/models/factory.py`（E54） | `SegModel.input_scale`（來自 `input.scale`）；`forward_padded` 依此放大輸入並把 logits 縮回原尺寸，所以 eval、predict、ensemble 都不用改 |
| `src/data/transforms.py`（E54） | 訓練時先依 `input.scale` 放大再 crop；與 `augment.scale` 的範圍相乘 |
| `configs/base.yaml`（E54） | `input.scale: 1.0` |
| `configs/v9/e54_e50_hr15_ft10.yaml`、`configs/v9/e50_scale_arms.json`（新增） | §2.3 |
| `configs/v9/e52b_dinov3_small_enclr01.yaml`、`configs/v9/e12b_60ep_enclr01.yaml`（新增） | §2.4；只設定既有的 `train.encoder_lr_mult`，沒有程式變更 |
| `configs/v9/ensemble_members_*.json`、`configs/presence/v9*.json`（新增） | §2.5 的成員檔與擬合出的權重、門檻 |
| `scripts/lab/run_ens.sh`、`run_e54_sub.sh`、`run_queue5.sh`、`run_queue6.sh`（新增） | lab 上的 ensemble、E54 fold 0 的提交檔、E54 fold 1 – 4 與含 E54 的 ensemble 佇列。較早的佇列腳本（`run_queue.sh` – `run_queue4.sh`、`run_e50_sub.sh`、`make_sub.sh`）只存在 lab 上，內容記錄在 e09_lab_a5000.md §4 |
| `tests/test_v9.py`（新增） | 設定檔只改 encoder；DPT（ViT）與 UNet（ConvNeXt）在 600 × 800 上輸出全解析度；bf16 不使用 GradScaler；`input.scale` 的訓練轉換與推論 |

---

## 7. 授權

DINOv3 的權重使用 Meta 的 DINOv3 License，不是 OSI 認可的授權（00_implementation_plan.md §12.7 記錄的規則要求 OSI 授權）。依使用者決定先使用；報告的附錄（Third-party resources）要列出權重來源與授權。若最後不能使用，替代方案是 Apache-2.0 的 ImageNet-22k ConvNeXt 權重（`convnext_*.fb_in22k_ft_in1k`）。

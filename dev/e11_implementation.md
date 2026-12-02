# v11 實作規劃：E55（x2 解析度微調）與 RTX 5090 環境

> 文件建立日期：2026-11-30
> 狀態（2026-11-30 21:17）：環境已安裝（§4），程式、資料與 E54 checkpoint 已同步（§5）。`run_e55.sh 0` 已排入，等另一個專案的佇列結束後自動開始（§6.3）；`run_v11_next.sh` 接在後面，依 E55 的結果自動決定下一個實驗（§6.4）。§3 是安裝前唯讀檢查的結果。
> 對應：[e09_implementation.md](e09_implementation.md) §2.3（E54 設計）、[e09_lab_a5000.md](e09_lab_a5000.md)（A5000 上的目錄與腳本，本文件沿用同樣的做法）

---

## 1. 目的

v9 的 E54 把 E50（DPT + DINOv3 ViT-L/16）以 1.5 倍放大的輸入微調 10 epochs，五個 fold 都進步 +0.021 到 +0.025，增益最大的是小區域類別（car、ground-misc、fence、driveway）。這表示 16 px patch 對這份資料仍然太粗，解析度可能還是瓶頸。

E55 測試下一步：從 E54 出發，再以 2 倍放大的輸入微調 10 epochs，讓一個 patch 對應原圖約 8 px。v9 時 A5000 的 24 GB 放不下 2 倍輸入的訓練，5090 有 32 GB，可以試。

v11 之後的候選（E53 ViT-H+/16、EoMT）放在 §8，等 E55 有結果再決定。

---

## 2. E55 設計

### 2.1 設定

Config：[configs/v11/e55_e54_hr20_ft10.yaml](../configs/v11/e55_e54_hr20_ft10.yaml)（繼承 E54，只改下表的項目）

| 項目 | E54（對照） | E55 | 理由 |
| --- | --- | --- | --- |
| 起點 | E50 `best.pt`（同一個 fold） | E54 `best.pt`（同一個 fold） | 逐步放大解析度；`check_init_compat` 會確認 fold 與分割一致 |
| `input.scale` | 1.5（900 × 1200） | 2.0（1200 × 1600） | patch 對應原圖 11 px → 8 px |
| `input.train_crop` | 768 × 768 | 1024 × 1024 | 裁切涵蓋的原圖範圍相同（512 × 512） |
| 每個 crop 的 token 數 | 48 × 48 = 2,304 | 64 × 64 = 4,096 | 1.78 倍 |
| `train.batch_size` | 4 | 4 | 不變 |
| `train.lr` | 5.0e-5 | 2.5e-5 | 起點已是收斂的 x1.5 模型，再減半；encoder 仍是 × 0.1 |
| `train.epochs` / warmup | 10 / 0.5 | 10 / 0.5 | 不變 |
| `eval.batch_size` | 2 | 2 | 冒煙測試記憶體不夠時改 1 |
| 其他 | | 與 E54 相同 | bf16、grad checkpointing、CE + 0.5 Lovász、EMA 0.999、hflip + 色彩抖動 |

推論時影像放大 2 倍，logits 再縮回原尺寸（`input.scale` 在 `forward_padded` 中處理，與 E54 相同）。1600 × 1200 會 padding 到 1600 × 1216（`pad_multiple: 32`）。

### 2.2 比較與判定

- 對照：E54 fold 0 的原始分數 0.7471（無 TTA、無過濾；`train.log` 與 `metrics.csv`）。
- 雜訊：換訓練 seed 約 0.005（README Validation 一節）。
- E55 比 E54 多訓練 10 個 epoch。v4 時多 10 個 epoch 本身就有 +0.005（單一模型），所以增益小的時候要分開「解析度」與「多訓練」兩個因素。

| E55 fold 0 − E54 fold 0 | 處理 |
| --- | --- |
| ≥ +0.010 | 跑 fold 1 – 4，再做 E55 × 5 與 E55 + E52b 的 ensemble（§6.3） |
| +0.003 到 +0.010 | 先跑對照 E55c：E54 以 x1.5 再訓練 10 epochs，LR 與 E55 相同。E55 要比 E55c 高出 0.005 以上才跑五折 |
| < +0.003 | 不跑五折；記錄結果，改做 §8 的候選 |

E55c 的 config 等需要時才建立（`_base_` 指向 E55，只把 `input.scale` 改回 1.5、`train_crop` 改回 768）。

---

## 3. 5090 主機現況（2026-11-30 唯讀檢查）

連線用 `ssh gpu-5090`。這只是文件裡的代稱；實際的主機別名、帳號、位址與金鑰只放在本機 `~/.ssh/config`，不寫入 repo。

| 項目 | 內容 |
| --- | --- |
| OS | Debian forky/sid，kernel 7.2 |
| GPU | 1 張 RTX 5090，32 GB，compute capability 12.0（Blackwell，sm_120），driver 615.71.10 |
| CUDA | 系統有 `/usr/local/cuda-13.2`，但 `nvcc` 不在 PATH。本專案不需要 nvcc，PyTorch wheel 會自帶 CUDA runtime |
| CPU / RAM | 20 核心、62 GB RAM、19 GB swap |
| 磁碟 | 系統碟 1.9 TB，剩 540 GB（使用 70%） |
| Python | 系統 Python 3.14.8，沒有 `ensurepip`，所以 `python3 -m venv` 無法建立含 pip 的 venv。`~/.local/bin/uv`（0.13.10）可用，並已有 uv 管理的 CPython 3.11 |
| 已驗證的 torch | 本機帳號下另一個專案的 venv 使用 torch 2.11.0+cu128，正在這張 GPU 上訓練，可見這個版本支援 sm_120。A5000 上的本專案也是用同一版 |
| 其他工具 | git、tmux、screen |
| 權限 | 帳號在 sudo 群組，但本專案照 A5000 的規則**不使用 sudo**，不動系統套件 |
| GPU 占用 | 檢查時有另一個專案的訓練（同一個帳號）占用 27 GB、使用率 100%。E55 需要約 20 GB 以上（§7），**不能和它同時跑**，要等它結束 |
| 本專案的檔案 | 尚無（`~/uav-seg` 不存在） |

---

## 4. 環境安裝步驟（尚未執行）

規則與 A5000 相同：只使用 `~/uav-seg` 底下的檔案；不使用 sudo；所有套件裝在專案自己的 venv。套件版本與 A5000 的 venv 對齊，讓兩台機器的結果可以直接比較。

```bash
ssh gpu-5090
mkdir -p ~/uav-seg/{datasets,logs,outputs} && cd ~/uav-seg

# 1. venv（uv 管理的 Python 3.11；系統 Python 3.14 沒有 ensurepip）
~/.local/bin/uv venv --python 3.11 .venv

# 2. PyTorch（cu128 wheel 支援 sm_120）
~/.local/bin/uv pip install --python .venv/bin/python \
    --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0 torchvision

# 3. 其他套件（版本同 A5000）
~/.local/bin/uv pip install --python .venv/bin/python \
    segmentation-models-pytorch==0.5.0 timm==1.0.30 albumentations==2.0.8 numpy==2.2.6 \
    opencv-python-headless pandas matplotlib pyyaml tqdm pytest
```

torchvision 不指定版本，讓 uv 從 cu128 index 選與 torch 2.11.0 對應的版本。

實際安裝（11/30）：torch 2.11.0+cu128（CUDA 12.8）、torchvision 0.26.0+cu128、timm 1.0.30、smp 0.5.0、albumentations 2.0.8、numpy 2.2.6；venv 7.1 GB。§4.1 的檢查通過：capability (12, 0)，bf16 matmul 與 SDPA 正常。

### 4.1 安裝檢查

```bash
.venv/bin/python - <<'EOF'
import torch, timm, segmentation_models_pytorch as smp
print(torch.__version__, torch.version.cuda, timm.__version__, smp.__version__)
print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))   # 預期 (12, 0)
x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
print("bf16 matmul ok", (x @ x).float().abs().mean().item())
q = torch.randn(2, 16, 4096, 64, device="cuda", dtype=torch.bfloat16)
print("sdpa ok", torch.nn.functional.scaled_dot_product_attention(q, q, q).shape)
EOF
```

這個檢查只占用不到 1 GB，可以在另一個訓練還在跑的時候執行。

---

## 5. 同步

所有指令都在本機的 repo 根目錄執行，做法同 [e09_lab_a5000.md](e09_lab_a5000.md) §3。

```bash
# 程式（commit 之後才同步，並寫入 COMMIT）
rsync -a --delete --exclude outputs --exclude datasets --exclude .venv --exclude .git \
      --exclude submissions --exclude moodle_submission --exclude build ./ gpu-5090:uav-seg/code/
ssh gpu-5090 "echo $(git rev-parse HEAD) > ~/uav-seg/code/COMMIT"

# 資料（3.5 GB，只需一次）
rsync -a datasets/UAV_dataset gpu-5090:uav-seg/datasets/

# E54 的五個 best.pt（每個 1.37 GB，共 6.9 GB；本機 outputs/lab/ 有，HF repo 也有一份）
rsync -a --include '*/' --include 'best.pt' --include 'config.yaml' --exclude '*' \
      outputs/lab/e54_e50_hr15_ft10/ gpu-5090:uav-seg/outputs/e54_e50_hr15_ft10/

# 結果取回（不含 checkpoint）
rsync -a --exclude '*.pt' gpu-5090:uav-seg/outputs/e55_e54_hr20_ft10/ outputs/gpu5090/e55_e54_hr20_ft10/
```

第一次建立模型時，timm 會下載 DINOv3 ViT-L 的預訓練權重（約 1.2 GB，存到 `~/.cache/huggingface`）。之後會被 E54 的 checkpoint 覆蓋，但 `build_model` 仍會先下載一次。若下載失敗（例如需要 HF token），就從本機的 HF 快取 rsync 這個模型的資料夾過去。

---

## 6. 執行流程

每個 run 都以 `--set` 指到 `~/uav-seg` 底下的路徑，repo 內的設定檔不需要改：

```
S="data.root=../datasets/UAV_dataset data.cache_dir=../cache output_dir=../outputs data.num_workers=8"
```

### 6.1 重現檢查（E54 fold 0）

先確認新環境的分數和 A5000 一致，再開始訓練。這一步只做推論。

```bash
cd ~/uav-seg/code
../.venv/bin/python main.py eval --config configs/v9/e54_e50_hr15_ft10.yaml \
    --ckpt ../outputs/e54_e50_hr15_ft10/fold0/best.pt --fold 0 --set $S
```

預期 0.7471（A5000 上的原始分數）。bf16 與不同 kernel 可能造成小於 0.001 的差異；超過 0.002 就要先查原因，不開始訓練。第一次執行也會建立 memmap 快取（約 8.5 GB）。

### 6.2 冒煙測試（E55 `--debug`）

```bash
../.venv/bin/python main.py train --config configs/v11/e55_e54_hr20_ft10.yaml --fold 0 --debug \
    --set $S output_dir=../outputs_smoke
```

另開一個視窗以 `nvidia-smi --query-gpu=memory.used --format=csv -l 2` 記錄記憶體峰值。確認 checkpoint 載入、兩個 epoch 跑完、評估（batch 2，1600 × 1216）不會 OOM。之後刪除 `../outputs_smoke`。若峰值超過 30 GB，先把 `eval.batch_size` 改成 1；若訓練本身超過，再改成 batch 2 並把 LR 減半。

### 6.3 正式執行

§6.1、§6.2 與訓練合併成一個腳本：[scripts/lab/run_e55.sh](../scripts/lab/run_e55.sh)（複製到 `~/uav-seg/run_e55.sh`）。依序做：等待 → 重現檢查（與 0.7471 差超過 0.002 就停止）→ 冒煙測試（記錄 GPU 記憶體峰值到 `logs/e55_smoke_mem.log`，失敗就停止）→ 訓練參數列出的 fold。

```bash
ssh gpu-5090
cd ~/uav-seg
WAIT_PID=<其他佇列的 PID> setsid nohup ./run_e55.sh 0 > logs/queue_e55.log 2>&1 < /dev/null &
```

- `WAIT_PID`：先等這個程序結束，再等 GPU 空出來。另一個專案的佇列會在前一個 run 結束後一秒內啟動下一個，只檢查 GPU 是否空著，可能剛好在兩個 run 的空檔開始，造成兩個訓練同時跑。
- `cd` 要和 `setsid nohup ... &` 分成兩行。寫在同一行（`cd ... && setsid ... &`）時 ssh 不會返回（e09_lab_a5000.md §4.7 的同一個問題，11/30 又遇到一次）。

紀錄（11/30 21:04）：以 `WAIT_PID` 指向另一個專案的佇列腳本啟動 `run_e55.sh 0`。那個佇列共 8 個 run，每個約 53 分鐘，啟動時剩 7 個，預計 12/01 03:20 左右結束。E55 fold 0 預計 12/01 06:00 前後完成（重現檢查約 10 分鐘、冒煙測試約 5 分鐘、訓練約 2 小時，都是估計）。

| log（`~/uav-seg/logs/`） | 內容 |
| --- | --- |
| `queue_e55.log` | 每一步的時間、重現分數、冒煙測試的記憶體峰值、訓練的 exit code |
| `e54_f0_repro.log` | 重現檢查的輸出 |
| `e55_smoke.log`、`e55_smoke_mem.log` | 冒煙測試的輸出與每 2 秒的 GPU 記憶體 |
| `e55_e54_hr20_ft10_f0.log` | 訓練輸出；`grep val_official` 看每個 epoch 的分數 |

### 6.4 後續佇列：`run_v11_next.sh`

[scripts/lab/run_v11_next.sh](../scripts/lab/run_v11_next.sh) 等 `run_e55.sh` 結束後，讀 E55 fold 0 的 `val_summary.json`，依 §2.2 的規則自動決定下一步：

| E55 fold 0 − 0.7471 | 接著跑 |
| --- | --- |
| ≥ +0.010 | E55 fold 1 – 4，再跑 E53 fold 0 |
| +0.003 到 +0.010 | E55c fold 0（[configs/v11/e55c_e54_hr15_ft10more.yaml](../configs/v11/e55c_e54_hr15_ft10more.yaml)）。E55 − E55c ≥ 0.005 時跑 E55 fold 1 – 4 再跑 E53，否則直接跑 E53 |
| < +0.003 | E53 fold 0 |
| 沒有 E55 的結果（重現檢查或冒煙測試沒過、訓練失敗） | 停止 |

E53（DPT + DINOv3 ViT-H+/16，0.84B，原生尺寸 60 epochs）先跑冒煙測試，batch 8 放不下就改 batch 4、LR 1.5e-4，再放不下就停止。ViT-H+ 的權重（3.4 GB）與 ViT-L 一樣不需要申請權限（11/30 以 HF API 確認）。E53 每個 fold 估計 6 – 7 小時（E50 在 A5000 上 6.5 小時，計算量約 2.8 倍，5090 約快 2.5 – 3 倍）。比較對象是 E50 fold 0 的 0.7223。

紀錄（11/30 21:17）：以 `WAIT_PID` 指向 `run_e55.sh` 啟動，log 在 `logs/queue_v11_next.log`，每個決策與分數都會寫進去。

紀錄（12/01）：另一個專案的佇列在 03:15 結束後，`run_e55.sh` 的重現檢查 7 秒就失敗：5090 上沒有 memmap 快取（`../cache/manifest.json`），而 `eval` / `train` 只讀取快取、不會自動建立（只有 `main.py build-cache` 會建）。`run_v11_next.sh` 因沒有 E55 結果而停止，GPU 閒置到 16:26。修正：`run_e55.sh` 加上第 0 步，快取不存在時先執行 `build-cache`（8.5 GB，約 7 秒）。16:26:59 重新啟動 `run_e55.sh 0`，`run_v11_next.sh` 以 `WAIT_PID` 指向 `run_e55.sh` 本身的 PID（第一次誤指到 ssh 的 `bash -c` 外殼，已改正；外殼在 ssh 結束時就會退出，會讓後續佇列提早開始）。失敗的 log 移到 `logs/failed_20261201/`。最長的情況（E55 fold 1 – 4 加上 E53）約 15 小時，12/01 晚上前後結束。佇列只訓練，不做 ensemble 與提交；那兩步照 §6.3 最後一段手動做。

### 6.5 Ensemble

五折都完成後，用 `scripts/lab/run_ens.sh` 做兩個 ensemble（成員檔屆時再建立）：E55 × 5，以及 E55 + E52b（E52b 的五個 `best.pt` 也要先 rsync 過去）。

---

## 7. 時間、記憶體與空間估計

下表是推估，冒煙測試後以實測值取代。

| 項目 | 估計 | 依據 |
| --- | --- | --- |
| 訓練記憶體 | 約 20 – 24 GB | E54 在 A5000 上約 13 GB（冒煙測試），token 1.78 倍；SDPA 的記憶體約與 token 數成正比 |
| 每個 epoch | 約 10 – 12 分鐘 | E54 在 A5000 上 892 秒；E55 的計算量約 1.9 倍；5090 的 bf16 吞吐約為 A5000 的 2.5 – 3 倍 |
| 每個 fold | 約 2 小時 | 10 epochs，含每個 epoch 的評估 |
| 五折 | 約 10 小時 | |
| 磁碟 | 約 60 GB | venv 7 GB、資料 3.5 GB、快取 8.5 GB、E54 checkpoint 6.9 GB、每個 fold 的輸出約 7 GB（`last.pt` 5.5 GB） |

---

## 8. E55 之後的候選

| 候選 | 內容 | 前提 |
| --- | --- | --- |
| E55 的多尺度 TTA | x1.5 與 x2 的機率平均（`ensemble_tune arms`）；E50 上三個尺度平均比單一尺度高 +0.002 | 只需推論 |
| E53：ViT-H+/16（0.84B） | config 已有（[configs/v9/e53_dpt_vithp_dinov3.yaml](../configs/v9/e53_dpt_vithp_dinov3.yaml)），原生尺寸先跑 fold 0，與 E50 的 0.7223 比 | 32 GB 的記憶體需要冒煙測試確認 |
| EoMT + DINOv3 ViT-L | mask classification，每個 query 預測類別（含 no-object），直接學 class presence | 需要新的模型與 Hungarian matching loss；風險是 1/4 解析度的 mask 對 1 – 4 px 碎片不利 |

---

## 9. 風險

| 風險 | 處理 |
| --- | --- |
| GPU 被其他工作占用 | `run_e55.sh` 等 GPU 空出才開始；不和其他訓練同時跑 |
| 重現檢查的分數與 A5000 不同 | 先比對套件版本與 `COMMIT`，再看是否是 bf16 kernel 差異；查清楚之前不開始訓練 |
| 2 倍輸入 OOM | §6.2 的退路：評估 batch 1，再不行訓練 batch 2 + LR 減半 |
| 增益來自多訓練 10 epochs，而不是解析度 | §2.2 的 E55c 對照 |
| 洩漏主機資訊 | 文件與腳本只用 `gpu-5090` 代稱；`package_moodle.py` 的 blocklist 會擋住實際的主機名稱與帳號 |

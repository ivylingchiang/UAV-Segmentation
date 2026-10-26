# e02 實作文件（第 2 版）：類別存在性過濾 + 第二個模型

> 文件建立日期：2026-10-24
> 對應計畫：[00_implementation_plan.md](00_implementation_plan.md) §0.2（E01 結果後的方向修正）
> 前一版：[e01_implementation.md](e01_implementation.md)（架構）、[e01_report.md](e01_report.md)（E01 結果）
> 資料依據：[01_dataset.md](01_dataset.md)
> 時程：2026-10-25 ~ 2026-10-31（Kaggle GPU 本週額度 30 小時，10/31 重置）

v2 分成兩條線，都直接來自 E01 的分析結果：

1. **E41：類別存在性過濾**。不需要新模型，只要 E01 在其他 fold 的預測。這是目前效益最明確、成本最低的改善（E01 驗證集上的 oracle 上限是 +0.081）。
2. **第二個模型**。在 E01 的架構上，加入 presence head、改用與 metric 一致的 loss、升級 encoder，並修正 E01 發現的工程問題。

---

## 目錄

1. [目標與範圍](#1-目標與範圍)
2. [整體流程](#2-整體流程)
3. [程式變更](#3-程式變更)
4. [模組設計](#4-模組設計)
5. [設定檔](#5-設定檔)
6. [命令列介面](#6-命令列介面)
7. [實驗設計](#7-實驗設計)
8. [Kaggle 執行方式與 GPU 預算](#8-kaggle-執行方式與-gpu-預算)
9. [評估與輸出物](#9-評估與輸出物)
10. [測試](#10-測試)
11. [提交策略](#11-提交策略)
12. [每日工作排程](#12-每日工作排程)
13. [完成標準](#13-完成標準)
14. [風險與對策](#14-風險與對策)
15. [實際進度與差異](#15-實際進度與差異2026-10-24-更新)

---

## 1. 目標與範圍

### 1.1 目標

| 目標 | 說明 | 依據（E01） |
| --- | --- | --- |
| **G1. 存在性過濾（E41）** | 用 out-of-fold 預測調整每類門檻，套用到 E01 並提交 | 每張影像平均誤報 1.28 個類別；oracle 上限 +0.081；同一份驗證集上調的面積過濾 +0.052 |
| **G2. 第二個模型（E08）** | 在 30 epochs 的對照組 E06 上，逐項加入 presence head、per-image Lovász、更強的 encoder，再組合成 E08 | 細類誤報集中在樹與房屋；跨大類錯誤佔 57%（房屋 → sky/bg） |
| **G3. 工程改善** | 資料快取、兩張 T4 同時跑、只存權重的 checkpoint、每個 epoch 記錄存在性錯誤 | T4 只比 M5 Pro 快 25%；第 2 張 T4 閒置；checkpoint 391 MB |
| **G4. 為第 3 週鋪路** | 實作合成霧／沙塵函式與 Adverse-Val 評估（只評估，不訓練） | Public LB 比本地低 0.035；粗估 Fog / Dust 約 0.38 |

### 1.2 實驗清單

| ID | 內容 | 目的 | 需要訓練 |
| --- | --- | --- | --- |
| **E01-F1~F4** | E01 設定（40 epochs）在 fold 1–4 訓練 | 取得 3200 張的 out-of-fold 預測，給 E41 調門檻 | 是（4 次） |
| **E41** | 每類存在性門檻：在 fold 1–4 的 OOF 上調，在 fold 0 上驗證 | 拿回存在性錯誤的扣分 | 否 |
| **E06** | E01 設定 + 30 epochs + 資料快取 | v2 所有實驗的對照組 | 是 |
| **E44** | E06 + presence head（16 類 BCE） | 讓模型直接學「這張圖有沒有這類」 | 是 |
| **E-L6** | E06 + per-image Lovász（`classes="all"`） | loss 形式與官方 metric 一致，並懲罰誤報 | 是 |
| **E07a / E07b** | E06 的 encoder 換成 EfficientNet-B4 / RegNetY-040 | 更強的特徵，改善細類與房屋 vs 背景 | 是 |
| **E08** | 依上面結果組合的第二個模型（含 fold 1–4，供 E41 調門檻） | v2 最終模型 | 是（5 次） |

### 1.3 不在 v2 範圍

- 合成霧／沙塵的**訓練**（第 3 週）；v2 只做函式與 Adverse-Val 評估。
- SegFormer、UPerNet 等 1/4 輸出的模型、蒸餾、pseudo-label、TTA。

### 1.4 實驗設計原則

- **一次只改一個變因**：E44、E-L6、E07 都以 E06 為對照，E08 才組合。
- **所有比較都在 fold 0、30 epochs、相同 seed 下進行**，報告官方分數（不含後處理）與套用存在性過濾後的分數兩個數字。
- **門檻永遠在 OOF 上調、在 fold 0 上驗證**，避免高估。

---

## 2. 整體流程

```mermaid
flowchart TB
    subgraph A["Line A: presence filtering for E01 (no new model)"]
        A1["Train E01 config on folds 1-4<br/>(2 sessions x 2 GPUs)"] --> A2["OOF stats per image and class<br/>pred area, mean prob, GT presence, IoU"]
        A0["E01 fold 0 best.pt (done)"] --> A4
        A2 --> A3["Tune per-class thresholds<br/>on 3200 OOF images"]
        A3 --> A4["Exact check on fold 0<br/>(with pixel reassignment)"]
        A4 --> A5["Predict test with E01 + thresholds<br/>submission S2"]
    end
    subgraph B["Line B: second model"]
        B0["E06 control<br/>R34, 30 ep, cache"] --> B5
        B1["E44 + presence head"] --> B5
        B2["E-L6 + per-image Lovasz"] --> B5
        B3["E07a EfficientNet-B4<br/>E07b RegNetY-040"] --> B5
        B5{"Compare on fold 0<br/>raw and filtered score"} --> B6["E08 = best combination<br/>fold 0 + folds 1-4"]
        B6 --> B7["Tune thresholds on E08 OOF"] --> B8["Predict test<br/>submission S3"]
    end
    A3 -. "same tuning code" .-> B7
```

> 上圖：v2 的兩條線。A 線只用 E01 的設定在其他 fold 訓練，不需要新模型，就能產生第二次提交（S2）。B 線先在 fold 0 上做單一變因的比較，再組合成 E08，並在 fold 1–4 訓練以取得 E08 自己的門檻，產生第三次提交（S3）。兩條線共用同一套門檻調整程式。

### 2.1 第二個模型的架構（E08 候選）

```mermaid
flowchart LR
    I["Image 800x608<br/>(reflect pad)"] --> E["Encoder<br/>ResNet34 / EfficientNet-B4 / RegNetY-040<br/>features at stride 2, 4, 8, 16, 32"]
    E --> D["U-Net decoder<br/>skip connections<br/>256-128-64-32-16 ch"]
    D --> H["Seg head 3x3 conv<br/>16-class logits at 800x608"]
    E -- "deepest feature (stride 32)" --> P["Presence head<br/>global avg pool, dropout 0.2<br/>linear 16"]
    H --> L1["CE + per-image Lovasz (all classes)"]
    P --> L2["BCE vs. classes present in the crop"]
    H --> PP["Class-level presence filter<br/>area / prob / presence-head thresholds<br/>tuned on OOF"]
    P --> PP
    PP --> O["Final mask 800x600"]
```

> 上圖：v2 模型。和 E01 相同的是 U-Net decoder 與全解析度輸出；新增的是從 encoder 最深層接出的 **presence head**（預測 16 類各自是否存在），以及在推論時依「預測面積、平均機率、presence head 機率」決定每類要保留還是整類刪除的**存在性過濾**。

---

## 3. 程式變更

```
UAV_Segmentation/
├── configs/
│   ├── e06_unet_r34_30ep.yaml            # 新：v2 對照組
│   ├── e44_presence_head.yaml            # 新
│   ├── el6_lovasz_all.yaml               # 新
│   ├── e07a_effb4.yaml                   # 新
│   ├── e07b_regnety040.yaml              # 新
│   ├── e08_v2.yaml                       # 新：依結果填入
│   └── presence/                         # 新：調好的門檻（JSON）
│       ├── e01.json
│       └── e08.json
├── src/
│   ├── data/
│   │   ├── cache.py                      # 新：PNG → numpy memmap 快取
│   │   ├── dataset.py                    # 改：可從快取讀取
│   │   └── weather.py                    # 新：合成霧／沙塵（v2 只用於 Adverse-Val）
│   ├── models/factory.py                 # 改：presence head；統一輸出 dict
│   ├── losses/seg_losses.py              # 改：lovasz_all（per-image、classes="all"）、presence_bce
│   ├── postprocess/                      # 新
│   │   ├── __init__.py
│   │   └── presence.py                   # OOF 統計、門檻調整、套用過濾
│   ├── engine/
│   │   ├── train.py                      # 改：presence 目標、輕量 checkpoint、更多驗證指標
│   │   ├── evaluate.py                   # 改：誤報／漏報、Sparse-Val、可選的過濾後分數
│   │   ├── oof.py                        # 新：輸出驗證 fold 的 OOF 統計
│   │   └── predict.py                    # 改：可套用門檻
│   └── utils/metric.py                   # 改：記錄每張影像的存在性錯誤
├── kaggle/run_experiment.py              # 改：一個 session 同時跑兩個實驗（GPU 0 / 1）
├── scripts/package_kaggle.py             # 改：接受多個實驗
├── main.py                               # 改：新增 oof、tune-presence 子命令；eval / predict 加 --presence
└── tests/
    ├── test_presence.py                  # 新
    ├── test_losses.py                    # 新
    └── test_cache.py                     # 新
```

---

## 4. 模組設計

### 4.1 `src/data/cache.py`：資料快取

E01 的 GPU 大部分時間在等 4 顆 CPU 解碼 PNG。v2 在每個 Kaggle session 開始時，把資料一次解碼成 numpy memmap，之後的 DataLoader 只做裁切與 augmentation。

```python
def build_cache(root: str, cache_dir: str, workers: int = 4) -> Path:
    """Decode all PNGs once into uint8 memmaps:
         train_images.npy (4000, 600, 800, 3)  5.8 GB
         train_masks.npy  (4000, 600, 800)     1.9 GB
         test_images.npy  (1000, 600, 800, 3)  1.4 GB
    Writes a small manifest with shapes and a checksum of a few samples.
    Skips work if a valid cache already exists."""
```

- 快取放在 `/tmp/uav_cache`（不放 `/kaggle/working`，避免算進輸出）。
- `UAVDataset` 在 `cfg.data.cache_dir` 有設定時，改用 `np.load(..., mmap_mode="r")` 讀取；random crop 只會讀取需要的那幾列，不會整張載入。
- 本機也能用（約 9 GB 磁碟），除錯時可以關閉。

### 4.2 `src/models/factory.py`：presence head 與統一輸出

```python
class SegModel(nn.Module):
    """Wraps an smp model so that forward() always returns
    {"logits": B x 16 x H x W, "presence": B x 16 or None}."""

def build_model(cfg) -> SegModel:
    # cfg.model.presence_head: true -> smp aux_params =
    #   {"classes": 16, "pooling": "avg", "dropout": 0.2, "activation": None}
```

- `forward_padded` 改為處理 dict 輸出：logits 裁回原尺寸，presence 不變。
- Presence head 接在 encoder 最深層（stride 32），參數量很小（512 × 16 + bias，ResNet34 的情況）。

### 4.3 `src/losses/seg_losses.py`：新的 loss 項

| 名稱 | 公式／實作 | 說明 |
| --- | --- | --- |
| `ce` | 同 E01 | |
| `lovasz_all` | `smp.losses.lovasz._lovasz_softmax(softmax(logits), y, classes="all", per_image=True)` | **不用 smp 的 `LovaszLoss` 類別**，因為它固定 `classes="present"`，不會懲罰誤報 |
| `presence_bce` | `BCEWithLogits(presence, target)`，`target[c] = 1` 若類別 c 出現在**這個訓練 crop** 中 | 目標依 crop 計算，而不是整張影像 |

Loss 組合由設定檔決定，例如 `loss: {ce: 1.0, lovasz_all: 0.5, presence_bce: 0.2}`。

### 4.4 `src/postprocess/presence.py`：存在性過濾

**(1) OOF 統計**：對驗證 fold 的每張影像、每個類別記錄：

| 欄位 | 說明 |
| --- | --- |
| `pred_area[n, c]` | argmax 預測中類別 c 的 pixel 數 |
| `mean_prob[n, c]` | 預測為 c 的 pixel 上，c 的平均 softmax 機率（沒有預測時為 0） |
| `presence_prob[n, c]` | presence head 的機率（沒有 head 時為 NaN） |
| `gt_present[n, c]` | GT 中是否存在 |
| `iou_raw[n, c]` | 不做過濾時的 per-image IoU（官方定義） |

**(2) 門檻調整**：每類各自決定「整類刪除」的規則。

$$
\text{drop}_{n,c} = \big[\text{pred\_area}_{n,c} < A_c\big] \;\lor\; \big[\text{mean\_prob}_{n,c} < P_c\big] \;\lor\; \big[\text{presence\_prob}_{n,c} < Q_c\big]
$$

對每個類別 c，在格點上搜尋 $(A_c, P_c, Q_c)$，最大化該類在 OOF 上的平均 IoU：

- 刪除且 GT 不存在 → IoU 變成 1
- 刪除且 GT 存在 → IoU 變成 0
- 不刪除 → 維持 `iou_raw`

格點：$A_c \in \{0, 25, 50, 100, 200, 400, 800, 1600\}$、$P_c \in \{0, 0.4, 0.5, 0.6, 0.7\}$、$Q_c \in \{0, 0.1, 0.2, 0.3, 0.5\}$（沒有 presence head 時只搜 $A_c, P_c$）。

這個近似忽略了「被刪除的 pixel 改給其他類別」對其他類別 IoU 的影響。被刪除的區域本來就很小，影響有限，**最後一定用 fold 0 做精確驗證**（4）。

**(3) 套用**：被刪除類別的 logits 設為 −∞ 後重新 argmax，pixel 自動改給次高機率的類別。**不刪除存在類別的小區塊**（GT 本身有 87–98% 的 component 小於 50 px）。

**(4) 精確驗證**：在 fold 0 上實際套用過濾、重新 argmax，用官方 metric 計分。

```python
def image_stats(logits: np.ndarray, gt: np.ndarray | None, presence: np.ndarray | None) -> dict: ...
def fit_thresholds(stats: dict, grid: dict) -> dict[int, dict]: ...      # per-class {"area", "prob", "presence"}
def apply_filter(logits: np.ndarray, presence: np.ndarray | None, thresholds: dict) -> np.ndarray: ...
```

### 4.5 `src/engine/oof.py`

```python
def dump_oof(cfg, ckpt: str, fold: int, out_path: str) -> Path:
    """Run the model on the validation images of `fold` and save image_stats for all
    images (npz, a few MB). Called automatically at the end of every Kaggle run."""
```

### 4.6 `src/engine/train.py` 的修改

| 項目 | E01 | v2 |
| --- | --- | --- |
| Presence 目標 | 無 | 由 crop mask 計算 16 維 0/1 向量 |
| `best.pt` | 完整狀態，391 MB | **只存 EMA 權重 + cfg + epoch + 分數**（ResNet34 約 100 MB） |
| `last.pt` | 完整狀態 | 完整狀態（續訓用），訓練結束後在 Kaggle 上刪除 |
| 每個 epoch 的指標 | 官方分數、各天氣、每類 IoU | 另加**每張平均誤報類別數、漏報類別數、Sparse-Val 分數** |
| 版本紀錄 | 事後補上 | 每次訓練寫入 `train.log` |

### 4.7 `src/data/weather.py`：只用於評估

依 00_implementation_plan.md §9.4 與 01_dataset.md §8 實作 `synth_fog(img, severity, rng)` 與 `synth_dust(img, severity, rng)`。v2 只用它產生 **Adverse-Val**（fold 0 影像，severity 3，固定 seed），評估 E06 / E08 對霧和沙塵的敏感度，不放進訓練。校準目標：

| | Contrast | Blue − Red | Saturation |
| --- | --- | --- | --- |
| Fog | 0.16–0.21 | +0.04 ~ +0.08 | 0.24–0.30 |
| Dust | 0.13–0.16 | −0.12 ~ −0.09 | 0.20–0.26 |

---

## 5. 設定檔

`configs/base.yaml` 的修改（v2 起的預設值）：

```yaml
data:
  cache_dir: null              # Kaggle: /tmp/uav_cache
model:
  presence_head: false
train:
  epochs: 30                   # was 40 (E01 plateaued after epoch 30)
  save_full_last: true         # best.pt stores EMA weights only
eval:
  sparse_max_classes: 5        # Sparse-Val: images with <= 5 GT classes
postprocess:
  presence_thresholds: null    # path to configs/presence/*.json
```

`configs/e01_unet_r34.yaml` 改為明確指定 `train.epochs: 40`，讓 E01 與 fold 1–4 的重跑和原本完全一致。

實驗設定（只寫與 base 不同的部分）：

```yaml
# e06_unet_r34_30ep.yaml  (control)
_base_: base.yaml
exp_name: e06_unet_r34_30ep

# e44_presence_head.yaml
_base_: e06_unet_r34_30ep.yaml
exp_name: e44_presence_head
model: {presence_head: true}
loss: {ce: 1.0, presence_bce: 0.2}

# el6_lovasz_all.yaml
_base_: e06_unet_r34_30ep.yaml
exp_name: el6_lovasz_all
loss: {ce: 1.0, lovasz_all: 0.5}

# e07a_effb4.yaml
_base_: e06_unet_r34_30ep.yaml
exp_name: e07a_effb4
model: {encoder: efficientnet-b4}

# e07b_regnety040.yaml
_base_: e06_unet_r34_30ep.yaml
exp_name: e07b_regnety040
model: {encoder: tu-regnety_040}
```

---

## 6. 命令列介面

```bash
# 新：輸出某個 fold 的 OOF 統計
python main.py oof --config configs/e01_unet_r34.yaml --ckpt <best.pt> --fold 1 --out oof/e01_fold1.npz

# 新：用 OOF 調門檻，並在 fold 0 上精確驗證
python main.py tune-presence --oof oof/e01_fold{1,2,3,4}.npz --out configs/presence/e01.json \
    --check-config configs/e01_unet_r34.yaml --check-ckpt <fold0 best.pt>

# 改：評估與預測可以套用門檻
python main.py eval    --config ... --ckpt ... --presence configs/presence/e01.json
python main.py predict --config ... --ckpt ... --presence configs/presence/e01.json --out <dir>

# 改：提交檔一律 zip
python main.py submit --masks <dir> --out submissions/e01_pp.zip

# 改：一次打包多個實驗（一個 session、兩張 GPU）
python scripts/package_kaggle.py --name v2-b1 \
    --exp configs/e06_unet_r34_30ep.yaml:0 --exp configs/e44_presence_head.yaml:0
```

---

## 7. 實驗設計

### 7.1 A 線：E01 + 存在性過濾（E41）

| 步驟 | 內容 | 在哪裡跑 |
| --- | --- | --- |
| A1 | E01 設定（40 epochs）在 fold 1、2 訓練，結束後輸出 OOF 統計 | Kaggle session 1（GPU 0 / 1） |
| A2 | 同上，fold 3、4 | Kaggle session 2 |
| A3 | 用 E01 fold 0 的 best.pt 輸出 fold 0 的統計（精確驗證用） | 本機 MPS |
| A4 | 在 fold 1–4（3200 張）上調門檻 → `configs/presence/e01.json` | 本機 |
| A5 | 在 fold 0 上精確驗證：比較「無過濾 0.5542」、「全類共用面積門檻」、「每類門檻」 | 本機 |
| A6 | E01 fold 0 模型 + 門檻預測 test，產生 `submissions/e01_pp.zip` | 本機 |

**預期**：fold 0 精確分數在 0.58–0.60 之間（同一份驗證集上調的上限是 0.6066，OOF 調整會比較保守）。

### 7.2 B 線：第二個模型

所有實驗：fold 0、30 epochs、seed 42、資料快取。

| ID | Encoder | Presence head | Loss | 參數量 | 比較對象 |
| --- | --- | --- | --- | --- | --- |
| E06 | ResNet34 | 無 | CE | 24.4M | E01（40 epochs）：確認縮短到 30 epochs 沒有明顯損失 |
| E44 | ResNet34 | 有 | CE + 0.2 BCE | 24.4M | E06 |
| E-L6 | ResNet34 | 無 | CE + 0.5 Lovász（all） | 24.4M | E06 |
| E07a | EfficientNet-B4 | 無 | CE | 20.2M | E06 |
| E07b | RegNetY-040 | 無 | CE | 24.7M | E06 |
| **E08** | E07 較好者（相差 < 0.005 則選較快者） | E44 有效則加入 | E-L6 有效則加入 | — | E06 |

「有效」的判斷：**套用 OOF 門檻後的 fold 0 分數**比 E06 高至少 0.005。只看未過濾的分數可能會誤判，例如 presence head 本身不影響 argmax，它的效益只會在過濾之後出現。

不過 E44、E-L6、E07 沒有自己的 fold 1–4，所以這一階段的「過濾後分數」是用 E01 的門檻（E44 另外加 presence head 的固定門檻 0.3）粗估，只用來比較方向。E08 定案後才用它自己的 OOF 調門檻。

### 7.3 C 線：Adverse-Val（只評估）

用 `weather.py` 產生 fold 0 的 Fog / Dust 版本（severity 3），先檢查合成影像的色彩統計是否落在 §4.7 的範圍內，再評估 E01、E06、E08 在 Adverse-Val 上的分數，作為第 3 週天氣訓練的起點。

### 7.4 訓練設定（v2 對照組 E06）

| 項目 | E01 | E06（v2 對照） |
| --- | --- | --- |
| Epochs / iterations | 40 / 16,000 | **30 / 12,000** |
| 資料讀取 | 每次解碼 PNG，4 workers | **memmap 快取**，每個實驗 2 workers |
| GPU | 1 × T4 | 2 × T4，各跑一個實驗 |
| best.pt | 391 MB | **約 100 MB**（只存 EMA 權重） |
| 其他 | 與 E01 相同（AdamW 3e-4、cosine、EMA、AMP、batch 8、512 crop） | 相同 |

EfficientNet-B4 若在 batch 8 時 T4 記憶體不足，改為 batch 6，學習率等比例調整為 2.25e-4，並在結果中註明。

---

## 8. Kaggle 執行方式與 GPU 預算

### 8.1 一個 session 跑兩個實驗

```mermaid
sequenceDiagram
    participant K as Kaggle session (2 x T4, 4 CPU)
    participant C as Cache builder
    participant G0 as Process on GPU 0
    participant G1 as Process on GPU 1
    K->>C: build /tmp/uav_cache (once, about 2-3 min)
    K->>G0: CUDA_VISIBLE_DEVICES=0 train exp A (2 workers)
    K->>G1: CUDA_VISIBLE_DEVICES=1 train exp B (2 workers)
    G0-->>K: best.pt, metrics, OOF stats, figures
    G1-->>K: best.pt, metrics, OOF stats, figures
    K->>K: delete last.pt, zip outputs
```

> 上圖：每個 Kaggle session 先建立資料快取，再用 `CUDA_VISIBLE_DEVICES` 讓兩個訓練程序各用一張 T4，兩個程序共用同一份快取。訓練完自動輸出 OOF 統計，並刪除 `last.pt` 以縮小輸出。

### 8.2 GPU 預算

Kaggle 的額度以 session 時間計算（以 `kaggle quota` 實際顯示為準）。下表時間是依 E01 的 128 秒／epoch 粗估，有了資料快取後應該會比較快。

| Session | GPU 0 | GPU 1 | 估計時間 |
| --- | --- | --- | --- |
| A1 | E01-F1（40 ep） | E01-F2（40 ep） | 約 1.6 小時 |
| A2 | E01-F3 | E01-F4 | 約 1.6 小時 |
| B1 | E06 | E44 | 約 1.2 小時 |
| B2 | E-L6 | E07a（EfficientNet-B4） | 約 1.8 小時 |
| B3 | E07b（RegNetY-040） | （保留，重跑或補實驗） | 約 1.6 小時 |
| B4 | E08 fold 0 | E08 fold 1 | 約 1.8 小時 |
| B5 | E08 fold 2 | E08 fold 3 | 約 1.8 小時 |
| B6 | E08 fold 4 | （保留） | 約 1.8 小時 |
| **合計** | | | **約 13 小時（本週額度 30 小時）** |

---

## 9. 評估與輸出物

### 9.1 新增的驗證指標（`metrics.csv`）

| 欄位 | 說明 |
| --- | --- |
| `val_fp_per_img` | 每張影像平均誤報的類別數（E01：1.28） |
| `val_fn_per_img` | 每張影像平均漏報的類別數（E01：0.855） |
| `val_official_sparse` | Sparse-Val（GT 類別數 ≤ 5 的影像）的官方分數 |
| `val_presence_auc`（E44） | presence head 對 16 類存在與否的平均 AUC |

### 9.2 要產生的圖

| 圖 | 內容 |
| --- | --- |
| `presence_threshold_fit.png` | 每類調整前後的 OOF IoU，以及選到的門檻 |
| `presence_fold0_check.png` | fold 0：無過濾 / 共用門檻 / 每類門檻 / oracle 四者比較 |
| `v2_ablation.png` | E06、E44、E-L6、E07a、E07b、E08 的未過濾與過濾後分數 |
| `v2_per_class_delta.png` | E08 相對 E01 的每類 IoU 變化 |
| `v2_confusion_grouped.png` | E08 的大類別混淆（比較 Houses → Sky/bg 是否改善） |
| `adverse_val.png` | Clean / Fog / Dust 版本的 fold 0 分數（E01、E06、E08） |
| `weather_synthesis.png` | 合成霧與沙塵的範例與色彩統計（對照 test 的實際範圍） |

所有圖文字為英文；結果整理到 `dev/e02_report.md`。

### 9.3 這一版要回答的問題

1. OOF 調出的門檻在 fold 0 上實際能拿回多少分？和 oracle 上限（0.6349）還差多少？
2. 縮短到 30 epochs 的 E06 和 E01 相比損失多少？
3. presence head、per-image Lovász、更強的 encoder，各自在過濾前後帶來多少改善？
4. 房屋被判成 sky/bg、tree-D 被判成 tree-A 這兩個主要錯誤有沒有改善？
5. 模型在合成 Fog / Dust 上掉多少分？和 Public LB 的差距是否一致？
6. 資料快取與雙 GPU 讓每個 epoch 快了多少？

---

## 10. 測試

| 測試檔 | 內容 |
| --- | --- |
| `test_presence.py` | (1) 門檻為 0 時輸出不變；(2) 面積小於門檻的類別被整類刪除，pixel 改給次高機率的類別；(3) 存在類別的小區塊不被刪除；(4) 在人工 OOF 統計上，`fit_thresholds` 會選到預期的門檻 |
| `test_losses.py` | (1) `lovasz_all` 在預測不存在的類別時 loss 較高（smp 預設的 `classes="present"` 不會）；(2) `presence_bce` 的目標向量與 crop 中的類別一致 |
| `test_cache.py` | 快取中的影像與 mask 與直接讀 PNG 完全相同（抽 10 張） |
| 既有測試 | RLE、metric、split 全部保留 |

另外重跑 E00 selfcheck，確認改用 zip 後流程仍正確。

---

## 11. 提交策略

| 提交 | 內容 | 前提 |
| --- | --- | --- |
| **S2** | E01 fold 0 模型 + OOF 調出的每類門檻 | A 線完成，fold 0 精確驗證比 0.5542 高 |
| **S3** | E08 fold 0 模型 + E08 自己的 OOF 門檻 | B 線完成 |
| （選用）S4 | E08 五個 fold 的模型平均（softmax 平均）+ 門檻 | 時間與額度允許 |

每次提交都記錄到 `submissions/log.csv`（本地分數、過濾前後、Public LB），用來追蹤本地與 LB 的差距是否穩定。

---

## 12. 每日工作排程

| 日期 | 工作 | 完成條件 |
| --- | --- | --- |
| 10/25（六） | `cache.py`、`postprocess/presence.py`、`oof.py`、新 loss；多實驗的 Kaggle runner；測試 | `pytest` 全部通過；本機 `--debug` 跑通 presence head 與 Lovász |
| 10/25（六）晚 | 推送 **A1**（E01-F1 / F2） | 兩個程序都正常開始訓練 |
| 10/26（日） | A1 完成後推送 **A2**；本機產生 fold 0 統計；推送 **B1**（E06 / E44） | — |
| 10/27（一） | A2 完成 → 調門檻、fold 0 精確驗證 → **提交 S2**；推送 **B2** | S2 的 Public LB |
| 10/28（二） | B1、B2 結果比較；推送 **B3**；實作 `weather.py` 與 Adverse-Val | 決定 E08 的組合 |
| 10/29（三） | 推送 **B4**（E08 fold 0 / 1）；Adverse-Val 評估 E01、E06 | — |
| 10/30（四） | 推送 **B5**、**B6**（E08 fold 2–4） | — |
| 10/31（五） | E08 門檻調整 → **提交 S3**；撰寫 `dev/e02_report.md` | S3 的 Public LB；§9.3 六個問題的答案 |

---

## 13. 完成標準

- [ ] `pytest -q` 全部通過（含新的 presence、loss、cache 測試）
- [ ] E01-F1~F4 完成，`configs/presence/e01.json` 產生，fold 0 精確驗證分數有紀錄
- [ ] **S2 提交成功**，Public LB 記錄到 `submissions/log.csv`
- [ ] E06、E44、E-L6、E07a、E07b 在 fold 0 完成，結果整理成比較表
- [x] E08（E08a 設定）在 5 個 fold 完成，`configs/presence/e08a.json` 產生（fold 0 精確 0.6442）
- [ ] **S3 提交成功**
- [ ] Adverse-Val 評估完成，合成影像的色彩統計落在目標範圍
- [ ] `dev/e02_report.md` 完成，包含 §9.2 的圖與 §9.3 的答案

---

## 14. 風險與對策

| 風險 | 影響 | 對策 |
| --- | --- | --- |
| 門檻在 OOF 上過度擬合 | S2 分數不如預期 | 格點保持粗略；一律在 fold 0 精確驗證；fold 0 沒有改善就不提交 |
| 忽略 pixel 重新分配的近似誤差 | 調出的門檻不是最佳 | fold 0 用精確計分驗證；必要時改成在 fold 0 上微調少數類別 |
| 兩個程序同時跑時 CPU 不夠（只有 4 顆） | 速度沒有變快 | 資料快取後 CPU 負擔小；若仍不足，改為一個程序用 2 張 GPU 跑 2 個 fold（依序） |
| EfficientNet-B4 記憶體不足 | 訓練中斷 | 改 batch 6 並等比例調整學習率；或使用 gradient checkpointing |
| Lovász 讓訓練變慢 | GPU 額度不夠 | 只在 batch 內計算；若每個 epoch 慢超過 30%，改為最後 10 個 epoch 才加入 |
| E44 / E-L6 單獨效果小於雜訊 | 無法判斷是否有效 | 以 0.005 為門檻；差距太小時優先保留較簡單的設定 |
| 快取佔用 `/tmp` 空間 | session 失敗 | 啟動時檢查可用空間（需要約 10 GB），不足則改回直接讀 PNG |
| GPU 額度用完 | 實驗排不完 | §8.2 估計約 13 小時，保留一半以上的餘裕；B3、B6 的保留位置可以省略 |

---

## 15. 實際進度與差異（2026-10-24 更新）

各實驗的完整結果與分析見 [02_experiment_log.md](02_experiment_log.md)。本節記錄**執行狀況與本文件規劃的差異**。

### 15.1 進度

原排程 10/25 ~ 10/31，實際在 **10/24 當天**就完成 A 線、B1、B2、B3。本週 GPU 已用 8.69 / 30 小時。E08 採用 E08a 的設定。

| Session | 規劃 | 實際執行 | 結果 | 狀態 |
| --- | --- | --- | --- | --- |
| A1 | E01 fold 1、2 | 同規劃 | fold 1 0.5720、fold 2 0.5446 | 完成 |
| A2 | E01 fold 3、4 | 同規劃 | fold 3 0.6256、fold 4 0.5773（E01 五折平均 0.5747） | 完成 |
| — | E41：OOF 調門檻 → S2 | 同規劃（另外先用 fold 1–2 做了預覽） | fold 0 精確 0.5542 → **0.6108**；**S2 Public LB 0.58017**（S1 0.51930） | 完成、已提交 |
| B1 | E06、E44 | 同規劃 | E06 0.5437、E44 0.5516 | 完成 |
| B2 | E-L6、E07a | 同規劃 | E-L6 **0.6020**、E07a 0.5634 | 完成 |
| B3 | E07b + 保留 | **改為 E08a（EfficientNet-B4 + Lovász）與 E06-s7（換 seed）** | E06-s7 0.5486（seed 雜訊約 0.005）；**E08a 0.6321**，過濾後約 0.640 | 完成 |
| B4–B6 | E08 五折 | 方案 A：E08a 設定補訓練 fold 1–4（session e08-f12、e08-f34）；方案 B（40 epochs）推送後隨即取消 | 五折平均 0.6542；S3 0.61593、S4 0.63026 | 完成 |
| C 線 | 合成霧／沙塵、Adverse-Val | 尚未實作 | — | 延後 |

### 15.2 與規劃不同的地方

| 項目 | 規劃 | 實際 | 原因 |
| --- | --- | --- | --- |
| B3 內容 | E07b（RegNetY-040）+ 保留位置 | E08a（B4 + Lovász）+ E06-s7（換 seed） | B2 已證明換 encoder 有效；更需要知道「有效的改動能否疊加」以及「雜訊有多大」 |
| E08 的組合判斷 | 未過濾分數比較 E44、E-L6、E07 | **以「加上存在性過濾後」的分數比較**（experiment_log §3.7） | Lovász 與過濾的效益大幅重疊（未過濾 +0.058 → 過濾後 +0.015）；encoder 的效益可疊加（+0.020 → +0.025） |
| presence head（E44） | 有效則加入 E08 | **不加入** | 換 seed 的雜訊約 0.005，E44 以平均基準只有 +0.005，加上過濾後只剩 +0.003 |
| Fold 切分 | 由 `seed` 決定 | 新增 `data.split_seed`（固定 42），與訓練 seed 分開 | 換訓練 seed 時要保持同一組驗證影像 |
| Kaggle 同時執行 | 依序推送 session | **Kaggle 同時最多 2 個 GPU session**，第三個會被拒絕 | B2 需要等 A1 結束才能推送 |
| 每個 epoch 時間 | 依 E01 粗估 128 秒 | ResNet34 約 120–130 秒（兩個實驗同時跑）；+Lovász 192 秒；EfficientNet-B4 218 秒；**B4 + Lovász 300–319 秒** | Lovász 要排序每張影像各類的誤差；B4 計算量較大 |
| 監看 Kaggle log | 串流 | 改為每 2–3 分鐘截取一段 log 的輪詢 | 長時間串流不穩定，會漏掉部分訊息 |
| 30 vs 40 epochs | 預估差 0.004 | E06（30）vs E01（40）差 0.0105；以兩個 seed 平均約 0.008 | 少了最後 10 個低學習率 epoch 的微調 |

### 15.3 §9.3 問題的答案（目前）

| 問題 | 答案 |
| --- | --- |
| 1. OOF 門檻在 fold 0 拿回多少？離 oracle 多遠？ | 0.5542 → 0.6108（+0.0566），oracle 0.6344，拿回約 70%；Public LB +0.0609 |
| 2. 30 epochs 損失多少？ | 約 0.008–0.0105 |
| 3. 各改動的效益？ | presence head +0.005（雜訊內）；per-image Lovász +0.056；EfficientNet-B4 +0.017；加上過濾後分別為 +0.003 / +0.015 / +0.025 |
| 4. 房屋 → sky/bg、tree-D → tree-A 有改善嗎？ | E44：house-B +0.033、roof-D +0.023；E-L6：house-C +0.144、tree-D +0.096；E07a：house-B +0.052、tree-D +0.035 |
| 5. 合成 Fog / Dust 上掉多少？ | 尚未執行（C 線延後） |
| 6. 快取與雙 GPU 快多少？ | ResNet34 兩個實驗同時跑，每個 epoch 120–130 秒（E01 單獨 128 秒）→ 吞吐量約 2 倍 |

### 15.4 完成標準（§13）

- [x] `pytest -q` 全部通過（26 個）
- [x] E01-F1~F4 完成，`configs/presence/e01.json` 產生，fold 0 精確驗證 0.6108
- [x] **S2 提交成功**，Public LB 0.58017
- [x] E06、E44、E-L6、E07a 完成並整理成比較表（E07b 取消，改為 E08a 與 E06-s7）
- [x] E08（E08a 設定）在 5 個 fold 完成，`configs/presence/e08a.json` 產生（fold 0 精確 0.6442）
- [x] **S3 提交**：public 0.61593；另提交 S4（五折平均）public 0.63026
- [ ] Adverse-Val 評估
- [x] `dev/e02_report.md`：已更新至 S4

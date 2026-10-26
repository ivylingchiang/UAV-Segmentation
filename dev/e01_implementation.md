# e01 實作文件（第 1 版）：U-Net ResNet34 baseline

> 文件建立日期：2026-10-24
> 對應計畫：[00_implementation_plan.md](00_implementation_plan.md) §0.1.5 優先順序第 1 項、§13.1 E00 / E01、§7.1 M0
> 資料依據：[01_dataset.md](01_dataset.md)
> 時程：2026-10-25 ~ 2026-10-31

本文件定義第一個 baseline 的完整實作架構：程式模組、介面、設定檔、訓練與評估流程、輸出物、測試方式與完成標準。目標不是高分，而是建立一條**可以重複使用到最後一週的完整流程**，之後的實驗都只需要改設定檔或替換單一模組。

---

## 目錄

1. [目標與範圍](#1-目標與範圍)
2. [整體流程](#2-整體流程)
3. [Repo 結構](#3-repo-結構)
4. [模組設計](#4-模組設計)
5. [設定檔](#5-設定檔)
6. [命令列介面](#6-命令列介面)
7. [Baseline 訓練設定](#7-baseline-訓練設定)
8. [評估與輸出物](#8-評估與輸出物)
9. [測試](#9-測試)
10. [執行環境](#10-執行環境)
11. [為後續週次預留的擴充點](#11-為後續週次預留的擴充點)
12. [每日工作排程](#12-每日工作排程)
13. [完成標準](#13-完成標準)
14. [風險與對策](#14-風險與對策)

---

## 1. 目標與範圍

### 1.1 目標

| 目標 | 說明 |
| --- | --- |
| **G1. 有效提交（M0）** | 產生格式正確的 `submission.csv` 並成功提交到 Kaggle，拿到「有效提交」的 5 分 |
| **G2. 可重複使用的流程** | data → train → eval → predict → submit 全部串起來，之後換模型、換 loss、加 augmentation 都只改設定檔 |
| **G3. 可信的本地評估** | 本地計分與 Kaggle 官方 metric 定義一致；驗證集切分沒有相鄰 frame 洩漏 |
| **G4. 報告需要的紀錄** | 每次訓練自動產生 log、loss 曲線、分數曲線、confusion matrix、預測範例圖（Code Execution Process 15%） |

### 1.2 這一週要做的實驗

| ID | 內容 | 目的 |
| --- | --- | --- |
| **E00** | RLE round-trip；用 GT mask 產生 CSV 並以本地 metric 計分 | 確認格式與計分器正確，分數必須是 1.0 |
| **E01** | U-Net ResNet34，原解析度，CE loss，基本 augmentation，fold 0 | 第一個 baseline 與第一次提交 |

### 1.3 不在這一週範圍

以下項目在後續週次處理，但這週的程式架構要預留擴充點（§11）：

- 合成霧／沙塵、LOWO 評估（第 3 週）
- 類別存在性過濾與 presence head（第 2 週）
- 其他模型（SegFormer、UPerNet 等）、蒸餾、TTA、pseudo-label

### 1.4 為什麼選 U-Net ResNet34

- 作業的 public baseline 就是 UNet，先重現它當作下限。
- ResNet34 有 1/2 解析度的特徵，U-Net decoder 可以輸出**全解析度**的結果，符合 00_implementation_plan.md §0.1.2 第 3 項「輸出解析度要高」的方向。
- 模型小（約 24M 參數），本機 MPS 也能跑小規模除錯。

---

## 2. 整體流程

```mermaid
flowchart LR
    subgraph Data
        A["datasets/UAV_dataset<br/>train/imgs, train/masks"] --> B["split.py<br/>GroupKFold, 50-image groups"]
        B --> C["dataset.py + transforms.py<br/>UAVDataset"]
    end
    subgraph Train["engine/train.py"]
        C --> D["model: smp.Unet(resnet34)"]
        D --> E["loss: CrossEntropy"]
        E --> F["AdamW + warmup + cosine<br/>AMP, EMA"]
    end
    subgraph Eval["engine/evaluate.py"]
        F --> G["official_score per image<br/>+ per-class IoU, confusion"]
        G --> H["outputs/e01/fold0/<br/>best.pt, metrics.csv, figures"]
    end
    subgraph Submit
        H --> I["engine/predict.py<br/>test 4000-4999 at 800x600"]
        I --> J["utils/rle.py<br/>RLE per class, 'none' if absent"]
        J --> K["submissions/e01.csv<br/>validated: 1000 rows x 17 cols"]
    end
```

> 上圖：baseline 的完整流程。資料先依 50 張連續檔名分組切出 fold；訓練時每個 epoch 用官方 metric 評估 validation；最佳的 checkpoint 拿去預測 test，轉成 RLE 後檢查格式再提交。

```mermaid
sequenceDiagram
    participant U as User
    participant M as main.py
    participant T as engine/train.py
    participant V as engine/evaluate.py
    participant P as engine/predict.py
    participant S as engine/submit.py
    U->>M: python main.py train --config configs/e01_unet_r34.yaml --fold 0
    M->>T: train(cfg, fold=0)
    loop every epoch
        T->>V: evaluate(model, val_loader)
        V-->>T: official score, per-class IoU
        T->>T: save best.pt / last.pt, append metrics.csv
    end
    T-->>M: outputs/e01/fold0/
    U->>M: python main.py predict --ckpt outputs/e01/fold0/best.pt
    M->>P: predict(cfg, ckpt) -> test masks (PNG)
    U->>M: python main.py submit --masks ... --out submissions/e01.csv
    M->>S: encode + validate CSV
```

> 上圖：使用者操作 `main.py` 的順序。train、predict、submit 三個步驟分開，任何一步都可以單獨重跑。

---

## 3. Repo 結構

只列出這一週要建立的檔案；後續週次會在相同的資料夾裡新增模組。

```
UAV_Segmentation/
├── main.py                       # 單一進入點：train / eval / predict / submit
├── requirements.txt
├── configs/
│   ├── base.yaml                 # 所有實驗共用的預設值
│   └── e01_unet_r34.yaml         # E01：只寫跟 base 不同的部分
├── src/
│   ├── __init__.py
│   ├── config.py                 # 讀 YAML、合併 base、CLI 覆寫
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py            # UAVDataset, UAVTestDataset
│   │   ├── transforms.py         # albumentations pipelines
│   │   └── split.py              # GroupKFold（50 張一組）、weather_of(index)
│   ├── models/
│   │   ├── __init__.py
│   │   └── factory.py            # build_model(cfg)
│   ├── losses/
│   │   ├── __init__.py
│   │   └── seg_losses.py         # build_loss(cfg)：CE（先做），之後加 Dice/Lovász/OHEM
│   ├── engine/
│   │   ├── __init__.py
│   │   ├── train.py              # 訓練迴圈、AMP、EMA、checkpoint
│   │   ├── evaluate.py           # SegMetric、驗證流程
│   │   ├── predict.py            # test 推論、輸出 mask PNG
│   │   └── submit.py             # mask → CSV、格式檢查
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── rle.py                # rle_encode / rle_decode（與官方 submit.py 相同）
│   │   ├── metric.py             # official_score、per-class IoU、confusion
│   │   ├── plots.py              # loss / score 曲線、confusion matrix、預測範例
│   │   ├── logger.py             # console + 檔案 log
│   │   └── seed.py               # 固定隨機種子
│   └── eda/
│       └── dataset_eda.py        # 已存在；改為 import utils/rle.py、utils/metric.py
├── tests/
│   ├── test_rle.py
│   ├── test_metric.py
│   └── test_split.py
├── outputs/                      # .gitignore；每個實驗一個資料夾
└── submissions/                  # 提交檔與 log.csv
```

**設計原則**

- **每個模組只做一件事**，透過 `cfg` 取得參數，不在模組內寫死數值。對應 Code Quality 15% 的「well-structured and modular」。
- **`build_xxx(cfg)` 工廠函式**：`build_model`、`build_loss`、`build_transforms`、`build_optimizer`。之後新增模型或 loss 只要在工廠裡加一個分支。
- **評分邏輯只有一份**：`utils/metric.py` 與 `utils/rle.py` 同時給訓練、EDA、提交使用，避免各自實作造成不一致。

---

## 4. 模組設計

### 4.1 `src/data/split.py`

依 [01_dataset.md](01_dataset.md) §7：相鄰檔名高度相關，間距約 50 才降到隨機水準，所以以 50 張連續檔名為一組。

```python
NUM_TRAIN = 4000
GROUP_SIZE = 50                       # 80 groups, 20 per weather
WEATHER_BLOCKS = {"Normal": (0, 1000), "Rain": (1000, 2000),
                  "Snow": (2000, 3000), "Fallen": (3000, 4000)}

def weather_of(index: int) -> str: ...

def make_folds(n_folds: int = 5, seed: int = 42) -> list[tuple[list[int], list[int]]]:
    """GroupKFold over 50-image groups, balanced by weather.

    Each weather block has 20 groups; they are shuffled with `seed` and
    dealt round-robin into folds, so every fold gets 4 groups (200 images)
    from each weather. Returns [(train_ids, val_ids), ...].
    """

def make_lowo_folds() -> list[tuple[list[int], list[int]]]:
    """Leave-one-weather-out: the validation set is one 1000-image block.
    Implemented now, used from week 3."""
```

| 切分 | Train | Val | 用途 |
| --- | --- | --- | --- |
| 5-fold（fold 0） | 3200 張 | 800 張（每種天氣 200） | E01 |
| LOWO | 3000 張 | 1000 張（單一天氣） | 第 3 週起 |

```mermaid
flowchart LR
    subgraph W["Each weather block: 1000 images = 20 groups of 50"]
        G1["g0"] --- G2["g1"] --- G3["..."] --- G4["g19"]
    end
    W -- "shuffle groups (seed)" --> R["round-robin deal"]
    R --> F0["fold 0: 4 groups"]
    R --> F1["fold 1: 4 groups"]
    R --> F2["..."]
    R --> F4["fold 4: 4 groups"]
```

> 上圖：每種天氣的 20 個 group 打亂後輪流分配到 5 個 fold，每個 fold 從每種天氣各拿 4 組（200 張）。同一組的 50 張連續 frame 一定在同一邊，避免 CV 分數虛高。

### 4.2 `src/data/dataset.py`

```python
class UAVDataset(torch.utils.data.Dataset):
    """Training / validation dataset.

    Returns dict(image=FloatTensor[3,H,W] (normalized), mask=LongTensor[H,W], index=int).
    Images are read with cv2 (BGR -> RGB); masks with IMREAD_GRAYSCALE so values stay 0-15.
    """
    def __init__(self, root: str, ids: list[int], transform=None): ...

class UAVTestDataset(torch.utils.data.Dataset):
    """Test images 4000-4999. Returns dict(image, name="4000.png", orig_size=(600, 800))."""
    def __init__(self, root: str, transform=None): ...
```

- 讀 mask 一律用 `cv2.IMREAD_GRAYSCALE`，避免任何插值。
- 資料集不含 void label，所以不需要 `ignore_index`（01_dataset.md §2）。仍保留 `ignore_index=255` 參數給之後的 augmentation（例如旋轉後補邊的區域）使用。

### 4.3 `src/data/transforms.py`

依 00_implementation_plan.md §0.1.2 的修正，baseline 只用不會破壞細節的 augmentation：

| 階段 | Transform | 說明 |
| --- | --- | --- |
| Train | `PadIfNeeded(608, 800)` → `RandomCrop(512, 512)` | 原解析度裁切，不縮放（保留 1–4 px 碎片） |
| Train | `HorizontalFlip(p=0.5)` | 不用 vertical flip（天空在上方的位置先驗） |
| Train | `RandomBrightnessContrast(0.2, 0.2, p=0.5)` | 輕微光照變化 |
| Train | `HueSaturationValue(hue=5, sat=20, val=10, p=0.3)` | 色相只 ±5，不用 ToGray |
| Train / Val / Test | `Normalize(ImageNet mean/std)` → `ToTensorV2` | 對齊 pretrained encoder |
| Val / Test | `PadIfNeeded(608, 800, border_mode=REFLECT)` | 整張推論；輸出再裁回 600×800 |

**為什麼要 pad 到 608**：U-Net 的 encoder 會降採樣 32 倍，輸入邊長必須是 32 的倍數。800 = 25 × 32 沒問題，但 600 不是，所以在下方 reflect pad 8 px 變成 608，推論後裁掉。**不用 resize**，因為縮放會讓邊界偏移（01_dataset.md §9.2：非整數比例縮放上限只有 0.791）。

```python
def build_transforms(cfg, split: str) -> A.Compose: ...   # split in {"train", "val", "test"}
```

### 4.4 `src/models/factory.py`

```python
def build_model(cfg) -> torch.nn.Module:
    """cfg.model.name == "unet" -> smp.Unet(encoder_name=cfg.model.encoder,
    encoder_weights=cfg.model.pretrained, classes=16).
    Later weeks add: "unetplusplus", "segformer", "upernet", refinement head."""
```

| 設定 | 值 |
| --- | --- |
| 架構 | `segmentation_models_pytorch.Unet` |
| Encoder | `resnet34`，ImageNet pretrained |
| Decoder channels | (256, 128, 64, 32, 16)（smp 預設） |
| 輸出 | 16 channels，**全解析度** logits |
| 參數量 | 約 24.4M |

### 4.5 `src/losses/seg_losses.py`

```python
def build_loss(cfg) -> Callable[[Tensor, Tensor], Tensor]:
    """Baseline: nn.CrossEntropyLoss(ignore_index=255).
    The registry is designed so that week 2+ can add "dice", "lovasz",
    "lovasz_per_image", "ohem_ce" and weighted sums such as
    {"ce": 1.0, "lovasz_per_image": 0.5}."""
```

Baseline 只用 CE，目的是先有一個乾淨的對照組；loss 的比較在第 3 週（E-L1 ~ E-L6）。

### 4.6 `src/utils/rle.py` 與 `src/utils/metric.py`

從 `src/eda/dataset_eda.py` 搬出來，EDA 改成 import 這兩個模組，確保**只有一份實作**。

```python
# rle.py  (identical to assignment_requirement/submit.py)
def rle_encode(binary_mask: np.ndarray) -> str: ...        # column-major, 1-based
def rle_decode(rle: str, shape=(600, 800)) -> np.ndarray: ...  # "none" -> all zeros

# metric.py
def official_score(pred: np.ndarray, gt: np.ndarray, num_classes=16) -> float:
    """Kaggle metric for one image: mean over 16 classes; empty-vs-empty counts as 1."""

class SegMetric:
    """Accumulates per-image official scores plus a dataset-level confusion matrix."""
    def update(self, pred: np.ndarray, gt: np.ndarray, index: int) -> None: ...
    def official(self) -> float: ...                 # mean of per-image scores (model selection)
    def per_class_iou(self) -> np.ndarray: ...       # per-image IoU averaged per class
    def by_weather(self) -> dict[str, float]: ...    # uses split.weather_of(index)
    def dataset_miou(self) -> float: ...             # diagnostic only
    def confusion(self, normalize=True) -> np.ndarray: ...
```

`per_class_iou` 用跟官方一樣的 per-image 定義（空對空記 1），所以 16 類平均起來就等於 `official()`，報告中的每類數字可以直接對應總分。

### 4.7 `src/engine/train.py`

```python
def train(cfg, fold: int) -> Path:
    """Train one fold. Returns the output directory.

    Per epoch:
      1. train loop with AMP (CUDA: fp16 GradScaler; MPS: autocast fp16; CPU: fp32)
      2. update EMA weights
      3. evaluate EMA model on val with SegMetric
      4. append a row to metrics.csv; save last.pt; save best.pt if official score improved
      5. redraw loss / score / lr curves
    """
```

| 功能 | 說明 |
| --- | --- |
| Device | 自動選擇 CUDA → MPS → CPU |
| AMP | CUDA 用 `torch.autocast("cuda", fp16)` + `GradScaler`；MPS 用 `torch.autocast("mps", fp16)`；不支援的 op 設 `PYTORCH_ENABLE_MPS_FALLBACK=1` |
| EMA | decay 0.999，評估與存檔都用 EMA 權重 |
| Checkpoint | `best.pt`（依 official score）、`last.pt`；內含 model、EMA、optimizer、epoch、cfg |
| 中斷續跑 | `--resume outputs/.../last.pt` |
| 除錯模式 | `--debug`：只取 64 張 train、32 張 val、2 個 epoch，用來在本機確認流程 |

### 4.8 `src/engine/predict.py` 與 `src/engine/submit.py`

```python
def predict(cfg, ckpt: str, out_dir: str) -> None:
    """Run the model on test images 4000-4999 at 800x600 (pad to 608, crop back).
    Saves uint8 masks as <out_dir>/<name>.png and, optionally, softmax maps (fp16)
    for later ensembling."""

def make_submission(mask_dir: str, out_csv: str) -> None:
    """Encode each mask per class with rle_encode; absent class -> "none".
    Then validate_submission(out_csv)."""

def validate_submission(csv_path: str) -> None:
    """Fail loudly unless:
      - 1000 rows + header; columns == ["img", "class_0", ..., "class_15"]
      - img values are exactly 4000.png ... 4999.png
      - every cell is "none" or a valid RLE (even-length, increasing starts, within 480000 pixels)
      - every image is fully covered: decoded class masks are disjoint and sum to 600x800
    """
```

最後一項檢查（16 類解碼後剛好不重疊地覆蓋整張影像）可以抓出 RLE 方向錯誤、尺寸錯誤、漏類別等問題。

### 4.9 `src/utils/plots.py`

| 函式 | 輸出檔 | 用途 |
| --- | --- | --- |
| `plot_curves(metrics_csv)` | `loss_curve.png`、`score_curve.png`、`lr_curve.png` | 報告 Training Curves |
| `plot_confusion(conf)` | `confusion_matrix.png` | Error analysis |
| `plot_per_class(iou)` | `per_class_iou.png` | Error analysis |
| `plot_predictions(samples)` | `val_predictions.png` | 每種天氣 2 張：image / GT / pred / error map |

圖中文字一律英文。

---

## 5. 設定檔

`configs/base.yaml`（所有實驗共用）：

```yaml
exp_name: base
seed: 42
data:
  root: datasets/UAV_dataset          # Kaggle: /kaggle/input/2026-ncku-ee-ml-uav-segmentation/UAV_dataset
  n_folds: 5
  group_size: 50
  num_workers: 4
  use_test_images: false              # pseudo-label / TENT switch (week 5)
input:
  pad_to: [608, 800]                  # H, W; multiple of 32
  train_crop: [512, 512]
  mean: [0.485, 0.456, 0.406]
  std: [0.229, 0.224, 0.225]
augment:
  hflip: 0.5
  brightness_contrast: {limit: 0.2, p: 0.5}
  hue_sat_val: {hue: 5, sat: 20, val: 10, p: 0.3}
  scale: null                         # E09 later: [1.0, 2.0]
  rotate: null                        # E17 later
  weather: null                       # week 3
model:
  name: unet
  encoder: resnet34
  pretrained: imagenet
  num_classes: 16
loss:
  ce: 1.0
train:
  epochs: 40
  batch_size: 8
  optimizer: adamw
  lr: 3.0e-4
  encoder_lr_mult: 1.0
  weight_decay: 1.0e-4
  warmup_epochs: 1
  scheduler: cosine
  amp: true
  ema_decay: 0.999
  grad_clip: 1.0
eval:
  every: 1
  save_val_predictions: true
postprocess:
  presence_filter: false              # week 2 (E41)
output_dir: outputs
```

`configs/e01_unet_r34.yaml`（只覆寫不同的部分）：

```yaml
_base_: base.yaml
exp_name: e01_unet_r34
```

**設定的處理規則**（`src/config.py`）：

1. 讀取實驗 YAML，遞迴合併 `_base_`。
2. 命令列 `--set key=value` 可以臨時覆寫，例如 `--set train.epochs=2 data.root=/kaggle/input/...`。
3. 最終的完整設定存成 `outputs/<exp>/fold<k>/config.yaml`，確保可以重現。

---

## 6. 命令列介面

```bash
# 本機快速確認流程（約數分鐘）
python main.py train --config configs/e01_unet_r34.yaml --fold 0 --debug

# 正式訓練（Kaggle GPU）
python main.py train --config configs/e01_unet_r34.yaml --fold 0

# 只做評估（例如換了後處理）
python main.py eval --config configs/e01_unet_r34.yaml --ckpt outputs/e01_unet_r34/fold0/best.pt

# 預測 test
python main.py predict --config configs/e01_unet_r34.yaml \
    --ckpt outputs/e01_unet_r34/fold0/best.pt --out outputs/e01_unet_r34/fold0/test_masks

# 產生並檢查提交檔
python main.py submit --masks outputs/e01_unet_r34/fold0/test_masks --out submissions/e01.csv

# E00：用 GT 產生 CSV 並本地計分（必須是 1.0）
python main.py selfcheck
```

`main.py` 只負責解析參數與呼叫 `src/engine/*`，本身不含邏輯。

---

## 7. Baseline 訓練設定

| 項目 | 設定 | 理由 |
| --- | --- | --- |
| 模型 | U-Net ResNet34（ImageNet） | 重現 public baseline；有 1/2 特徵、全解析度輸出 |
| 輸入 | Train：原解析度 512×512 random crop；Val / Test：整張 800×600 pad 到 608 | 不縮放，保留細節 |
| Augmentation | hflip、輕微亮度對比、hue ±5 | 只用不破壞細節的 augmentation |
| Loss | CrossEntropy | 乾淨的對照組 |
| Optimizer | AdamW，lr 3e-4，weight decay 1e-4 | U-Net ResNet34 的常用設定 |
| Schedule | 1 epoch linear warmup → cosine | 穩定 |
| Batch size | 8 | T4 16 GB + AMP 足夠 |
| Epochs | 40（fold 0：3200 張，每 epoch 400 iterations，共 16,000 iterations） | 先求收斂，之後再調 |
| EMA | 0.999 | 穩定驗證分數 |
| Seed | 42 | 可重現 |
| 驗證 | fold 0（800 張，每種天氣 200） | GroupKFold，50 張一組 |
| 選模 | 依官方 per-image score 存 `best.pt` | 與 Kaggle 一致 |

**提交策略**：第一次提交用 fold 0 的 `best.pt` 直接預測，不加任何後處理。目的是確認格式並取得第一個 Public LB 分數，作為之後所有實驗的參考點。

---

## 8. 評估與輸出物

### 8.1 每個 epoch 記錄的指標（`metrics.csv`）

| 欄位 | 說明 |
| --- | --- |
| `epoch`、`lr`、`train_loss`、`val_loss` | 基本訓練狀態 |
| `val_official` | 官方 per-image score（**選模依據**） |
| `val_official_<weather>` | Normal / Rain / Snow / Fallen 各自的分數 |
| `val_dataset_miou` | Dataset-level mIoU（診斷用） |
| `val_iou_c0` ~ `val_iou_c15` | 每類 IoU（per-image 定義） |
| `time_sec` | 該 epoch 耗時 |

### 8.2 輸出資料夾

```
outputs/e01_unet_r34/fold0/
├── config.yaml              # 合併後的完整設定
├── train.log                # console 輸出的完整紀錄
├── metrics.csv              # 每個 epoch 一列
├── best.pt / last.pt
├── figures/
│   ├── loss_curve.png
│   ├── score_curve.png
│   ├── lr_curve.png
│   ├── confusion_matrix.png
│   ├── per_class_iou.png
│   └── val_predictions.png
├── val_summary.json         # best epoch 的所有指標
└── test_masks/              # 4000.png ... 4999.png
submissions/
├── e01.csv
└── log.csv                  # date, exp, fold, val_official, public_lb, note
```

這些檔案直接對應作業要求的「logs or screenshots of training and evaluation outputs」與「charts and figures generated during execution」，繳交時複製到 zip 的 `fig/`。

### 8.3 這一週要回答的問題

- 本地 `val_official` 與 Public LB 的差距有多大？（之後判斷 CV 是否可信）
- 四種天氣的分數差異多大？哪種天氣最難？
- 哪些類別 IoU 最低？是否集中在樹與房屋的細類？（驗證 01_dataset.md §4 的預期）
- 每個 epoch 的訓練時間，用來估算之後實驗的 GPU 預算。

---

## 9. 測試

用 `pytest` 撰寫，放在 `tests/`，每次修改核心模組後執行 `pytest -q`。

| 測試檔 | 測試內容 |
| --- | --- |
| `test_rle.py` | (1) 隨機 binary mask encode → decode 完全相同；(2) 與官方 `submit.py` 的輸出逐字相同；(3) 空 mask 回傳 `"none"` 的處理；(4) 用 column-major 驗證：只在第一欄有值的 mask，RLE 起點應為 1 |
| `test_metric.py` | (1) pred == gt → 1.0；(2) 把 1 個 pixel 改成不存在的類別 → 分數略低於 15/16（該類 IoU 由 1 變 0，原本類別的 IoU 也少 1 個 pixel）；(3) 全錯的影像分數；(4) `SegMetric.per_class_iou().mean() == official()` |
| `test_split.py` | (1) 5 個 fold 的 val 互不重疊且聯集為 0–3999；(2) 每個 fold 每種天氣恰好 200 張；(3) 同一個 50 張 group 不會同時出現在 train 與 val；(4) 相同 seed 結果相同 |

**E00 自我檢查（`python main.py selfcheck`）**：把 fold 0 的 val GT mask 當成預測，經過完整的 `make_submission` → `validate_submission` → decode → `official_score` 流程，分數必須正好是 1.0。

---

## 10. 執行環境

### 10.1 套件

`requirements.txt`：

```
torch>=2.3
torchvision
segmentation-models-pytorch>=0.3.4
timm
albumentations>=1.4
opencv-python-headless
numpy
pandas
matplotlib
pyyaml
tqdm
pytest
```

本機用既有的 `.venv/`（uv，Python 3.11）安裝。

### 10.2 本機與雲端分工

| 環境 | 用途 |
| --- | --- |
| 本機 MacBook（M5 Pro，MPS） | 寫程式、`pytest`、`--debug` 跑通流程、檢查輸出圖、產生提交檔 |
| Kaggle Notebook（GPU） | E01 正式訓練（40 epochs）；資料直接掛在 `/kaggle/input/...`，不用上傳 |

**在 Kaggle 上執行的方式**：

1. 把 `src/`、`configs/`、`main.py`、`requirements.txt` 打包成 Kaggle 私人 Dataset（或從私人 GitHub repo clone）。
2. Notebook 中執行：
   ```bash
   pip install -q segmentation-models-pytorch albumentations
   python main.py train --config configs/e01_unet_r34.yaml --fold 0 \
       --set data.root=/kaggle/input/2026-ncku-ee-ml-uav-segmentation/UAV_dataset \
             output_dir=/kaggle/working/outputs
   ```
3. 下載 `outputs/`（checkpoint、log、圖），在本機執行 predict 與 submit，或直接在 Notebook 內完成。

> 注意：Kaggle 規則禁止私下分享程式碼（Rules §1c、Foundational Rules §6a），程式碼的 Dataset 或 GitHub repo 必須設為**私人**。

---

## 11. 為後續週次預留的擴充點

| 週次 | 要加入的功能 | 這週預留的位置 |
| --- | --- | --- |
| 第 2 週 | E09 scale aug、E04 / E05 輸出解析度與 refinement head | `augment.scale`；`build_model` 的分支 |
| 第 2 週 | E41 類別存在性過濾、E44 presence head | `postprocess.presence_filter`；`predict.py` 可輸出 softmax |
| 第 3 週 | 合成霧／沙塵、Adverse-Val、LOWO | `augment.weather`；`split.make_lowo_folds()`；`SegMetric.by_weather()` |
| 第 3 週 | Dice / Lovász / per-image Lovász / OHEM | `build_loss` 的 registry 與加權組合 |
| 第 4 週 | SegFormer、UPerNet、UNet++ | `build_model` 的分支 |
| 第 5 週 | 蒸餾、pseudo-label、TENT | `losses/distill.py`；`data.use_test_images` 開關 |
| 第 6 週 | TTA、ensemble | `predict.py` 存 softmax 機率圖 |

---

## 12. 每日工作排程

| 日期 | 工作 | 完成條件 |
| --- | --- | --- |
| 10/25（六） | 安裝套件；建立資料夾結構；`config.py`；`utils/rle.py`、`utils/metric.py`（從 EDA 搬移）；`test_rle.py`、`test_metric.py` | `pytest` 全部通過 |
| 10/26（日） | `split.py` + `test_split.py`；`dataset.py`、`transforms.py`；用 notebook 檢查 dataloader 輸出的影像與 mask 對齊 | 隨機抽 8 筆疊圖確認正確 |
| 10/27（一） | `factory.py`、`seg_losses.py`、`train.py`、`evaluate.py`、`logger.py`、`seed.py` | `--debug` 在本機 MPS 跑完 2 個 epoch，產生 `metrics.csv` |
| 10/28（二） | `plots.py`、`predict.py`、`submit.py`、`main.py selfcheck`（E00） | E00 分數 = 1.0；`validate_submission` 通過 |
| 10/29（三） | 打包到 Kaggle，開始 E01 正式訓練 | 訓練正常進行，確認每個 epoch 的耗時 |
| 10/30（四） | E01 完成；預測 test、產生 `submissions/e01.csv`；**第一次提交** | 拿到 Public LB 分數，記錄到 `submissions/log.csv` |
| 10/31（五） | 檢視結果（各天氣分數、每類 IoU、confusion matrix）；整理成第 2 週的實驗起點；寫報告的 Dataset 章節 | 寫下 §8.3 四個問題的答案 |

---

## 13. 完成標準

第 1 週結束時，以下全部成立才算完成：

- [ ] `pytest -q` 全部通過（RLE、metric、split）
- [ ] `python main.py selfcheck` 輸出 1.0（E00）
- [ ] `python main.py train ... --debug` 可以在本機 MPS 跑完
- [ ] E01 在 fold 0 完成 40 epochs，`outputs/e01_unet_r34/fold0/` 內有 §8.2 列出的所有檔案
- [ ] `submissions/e01.csv` 通過 `validate_submission`，並成功提交到 Kaggle（Team name = 學號）
- [ ] `submissions/log.csv` 記錄了本地 `val_official` 與 Public LB
- [ ] `src/eda/dataset_eda.py` 改為使用 `utils/rle.py`、`utils/metric.py`，重跑結果與 01_dataset.md 一致
- [ ] 每個模組都有 docstring 與主要步驟的註解

---

## 14. 風險與對策

| 風險 | 影響 | 對策 |
| --- | --- | --- |
| RLE 方向或格式錯誤 | 提交分數接近 0 | 直接沿用官方函式；`test_rle.py` 與官方輸出逐字比對；`validate_submission` 檢查完整覆蓋 |
| 600 不是 32 的倍數 | 模型 forward 出錯或輸出尺寸不對 | 統一 pad 到 608 再裁回；`predict.py` 斷言輸出為 600×800 |
| Mask 被插值 | 出現不存在的 label 值 | 讀檔用 `IMREAD_GRAYSCALE`；`dataset.py` 斷言 mask 值 ⊆ {0..15} |
| MPS 不支援某些 op 或 AMP 不穩 | 本機除錯失敗 | `PYTORCH_ENABLE_MPS_FALLBACK=1`；本機只跑 `--debug`，正式訓練放 Kaggle |
| Kaggle GPU 時數不夠 | 實驗排不下 | 第 1 週先量測每個 epoch 的耗時，再規劃之後的實驗預算 |
| 本地分數與 Public LB 差很多 | 無法用 CV 選模 | 檢查 split 是否洩漏、metric 是否與官方一致；記錄在 `submissions/log.csv` 持續追蹤 |
| 程式碼外流 | 違反 Kaggle 規則 | Kaggle Dataset 與 GitHub repo 一律設為私人 |

---

## 15. 實作結果與差異（2026-10-24 更新）

完整結果見 [e01_report.md](e01_report.md)。本節只記錄**實作與本文件規劃的差異**，以及差異的原因。

### 15.1 完成狀況

原排程 10/25 ~ 10/31，實際在 **10/24 一天內完成**。§13 的 8 項完成標準全部達成：

| 完成標準 | 結果 |
| --- | --- |
| `pytest -q` | 14 個測試全部通過（比規劃多 2 個：與官方 `submit.py` 逐字比對、超出範圍的預測值） |
| E00 selfcheck | 800 張 GT round-trip 分數 1.000000 |
| 本機 `--debug` | MPS 上 2 epochs 約 40 秒 |
| E01 40 epochs | Kaggle T4，85.6 分鐘，fold 0 驗證分數 **0.5542** |
| 提交 | **Public LB 0.51930**（第二次提交才成功，見 15.3） |
| `submissions/log.csv` | 已建立 |
| EDA 改用共用模組 | 完成，統計結果與原本一致 |
| Docstring 與註解 | 完成 |

### 15.2 架構與程式的差異

| 項目 | 規劃（本文件） | 實際 | 原因 |
| --- | --- | --- | --- |
| 驗證／測試補到 608 | albumentations `PadIfNeeded`（§4.3） | 模型前向時 `F.pad` reflect，輸出裁回（`models/factory.py: forward_padded`） | 推論時處理較單純，確保不動到 mask |
| 訓練裁切 | 先 `PadIfNeeded(608, 800)` 再 `RandomCrop` | 直接 `RandomCrop(512, 512)` | 512 小於 600，不需要補邊 |
| MPS 混合精度 | MPS 用 fp16 autocast（§4.7） | MPS / CPU 用 fp32，只有 CUDA 用 fp16 | 數值穩定優先，MPS 只用來除錯 |
| EMA | 固定 decay 0.999 | decay = min(0.999, (1+n)/(10+n)) | 原設計讓前期驗證分數失真（16 步後只有 0.0046） |
| 計分函式 | 預測值只會是 0–15 | confusion matrix 多一欄「不屬於任何類別」 | EDA 的模擬實驗會產生 255 |
| 新增模組 | — | `src/constants.py`、`src/engine/common.py`（device、EMA、checkpoint）、`src/analysis/run_analysis.py`、`kaggle/run_experiment.py`、`scripts/package_kaggle.py`、`pytest.ini` | 共用常數、Kaggle 打包與執行、事後分析 |
| 版本紀錄 | 未規劃 | `train.log` 開頭記錄 python / torch / smp / albumentations / timm / numpy 版本與 GPU 型號 | Kaggle 上第一次執行沒有記錄到套件版本 |

### 15.3 提交格式的差異

| 規劃 | 實際 |
| --- | --- |
| `submissions/e01.csv`（§6、§8.2） | mask 碎片多，CSV 約 260 MB。先用 `.csv.gz` → **Kaggle 回報「No .csv or .parquet found after extracting the submission archive」** → 改為 **zip（內含 `submission.csv`）**，60 MB |
| — | RLE 字串超過 Python `csv` 每格 128 KB 的上限，需要 `csv.field_size_limit(sys.maxsize)` |

`submit.py` 現在只接受 `.csv` 或 `.zip`，誤用 `.gz` 會直接報錯。

### 15.4 執行環境的差異

| 規劃（§10） | 實際 |
| --- | --- |
| 直接在 Kaggle GPU 訓練 | 前 4 次推送拿到的是 CPU 映像檔（帳號未完成手機驗證），中途改在本機 MPS 訓練（每個 epoch 167 秒），完成驗證後改回 Kaggle T4 |
| 資料路徑 `/kaggle/input/<競賽>/UAV_dataset` | 實際是 `/kaggle/input/competitions/<競賽>/UAV_dataset`；腳本會自動搜尋，不受影響 |
| 預期 T4 明顯較快 | T4 每個 epoch 128 秒，只比 M5 Pro 快約 25%，推測瓶頸在 4 顆 CPU 解碼 PNG |
| 監看 Kaggle log | 非串流的 `kaggle kernels logs` 在執行中拿不到內容，要用 `-f` 串流 |
| checkpoint | 每個 391 MB（含 optimizer 狀態），下載與保存成本高 |

### 15.5 §8.3 四個問題的答案

| 問題 | 答案 |
| --- | --- |
| 本地 `val_official` 與 Public LB 的差距 | 0.5542 vs 0.5193，差 −0.035；推測主因是 test 中 20% 的 Fog / Dust（粗估該部分只有約 0.38） |
| 哪種天氣最難 | Snow 最低（0.536）、Fallen 最高（0.576），差距約 0.04 |
| 最低的類別是否集中在細類 | 是（fence 0.37、conifer 0.40、house-C 0.41、tree-B / tree-C 0.45），**但跨大類的錯誤佔 57%**，最大宗是房屋被判成 sky/bg |
| 每個 epoch 耗時 | T4 約 128 秒；40 epochs 約 86 分鐘 |

### 15.6 規劃外的重要發現

- **存在性錯誤是最大的扣分來源**：每張影像平均誤報 1.28 個類別；只允許預測 GT 存在的類別（oracle）可達 0.6349（+0.081）；最簡單的類別層級面積過濾即有 +0.052（門檻在同一份驗證集上調，偏樂觀）。
- 分數與 GT 邊界密度只有弱相關（r = −0.17），原本以邊界密度為主的「難圖」定義需要修正。
- val loss 在第 27 個 epoch 最低，官方分數在第 30 個 epoch 之後幾乎持平，40 epochs 偏長。

這些發現已更新到 [00_implementation_plan.md](00_implementation_plan.md) §0.2，並作為第二版（[e02_implementation.md](e02_implementation.md)）的設計依據。

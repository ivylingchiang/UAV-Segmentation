# e06 實作文件（第 6 版）：跨架構五折 ensemble 與 OOF 重調

> 文件建立日期：2026-11-03
> 前一版：[e05_report.md](e05_report.md)（第 5 版最佳 S17：三個 fold 0 模型的跨架構 ensemble，public 0.65336）
> 時程：2026-11-02 至 11-03，10/31 額度重置後的 GPU 額度；所有訓練與推論都在 Kaggle 上執行
> 結果：[e06_report.md](e06_report.md)（S18 public 0.66249；S19 public **0.66673**）

第 5 版確認「不同架構的模型組成 ensemble」比同架構的五折平均有效，但三個架構都只訓練了 fold 0，ensemble 的權重固定為平均，存在性門檻也沿用 B4 單一模型的 `v4_f0_tta.json`（e05_report.md §5、§6）。第 6 版做兩件事：

1. 把三個架構擴展到 fold 1–4，組成 15 個模型的 ensemble。
2. 以五折 OOF 決定各架構的權重，並針對 ensemble 重新調整存在性門檻。

---

## 1. 訓練：fold 1–4

| 架構 | 設定檔 | fold 0（沿用第 5 版） | fold 1–4（第 6 版） |
| --- | --- | --- | --- |
| UNet + EfficientNet-B4 | `configs/e08_effb4_lovasz_40ep.yaml` | E08-40ep（40 epochs） | 同設定，40 epochs |
| SegFormer-B2 | `configs/v6/e10_40ep.yaml` | E10-ft10（30 + 微調 10） | 從頭 40 epochs |
| UNet + ConvNeXt-Tiny | `configs/v6/e12a_40ep.yaml` | E12a-ft10（30 + 微調 10） | 從頭 40 epochs |

- **40 epochs 從頭訓練，而不是 30 + 微調 10。** 在 B4 上，前者在 fold 0 高 0.0095（過濾 + TTA），public 高 0.0070（S12 → S13，e04_report.md §7.2）；而且不需要先上傳 30 epochs 的 checkpoint。
- 新設定檔只把 `train.epochs` 改為 40，並把 `train.time_budget_hours` 由 2.6 調為 3.4（第 5 版實測每個 epoch 約 255 秒，40 epochs 約 2.8 小時）。其餘設定與第 5 版相同。
- **fold 0 的訓練做法不一致。** fold 0 的 SegFormer 與 ConvNeXt 是第 5 版 30 + 10 的模型，fold 1–4 是 40 epochs。這次沒有重訓 fold 0，因為這樣 S17 可以作為直接的對照組，也能節省約 3 小時額度。
- 每個 session 用兩張 T4，各跑同一架構的一個 fold：

| Session | 內容 | 時間 | 每個 epoch |
| --- | --- | --- | --- |
| v6-c10 | ConvNeXt fold 1、2 | 2.71 h | 244–250 秒 |
| v6-c11 | ConvNeXt fold 3、4 | 2.70 h | 241–246 秒 |
| v6-c12 | SegFormer fold 1、2 | 2.90 h | 251–255 秒 |
| v6-c13 | SegFormer fold 3、4 | 2.91 h | 249–252 秒 |
| v6-c14 | B4 fold 1、2 | 3.38 h | — |
| v6-c15 | B4 fold 3、4 | 3.23 h | — |
| v6-c16-check | 新程式在 fold 0 上的回歸檢查 | 0.35 h | — |
| v6-c16 | OOF 收集、選參、精確評估、test 預測 | 1.53 h | — |
| **合計** | | **19.7 h** | |

所有 SegFormer 與 ConvNeXt 的 run 都在時間預算內完成 40 epochs，沒有被縮短。Kaggle 帳號同時最多只能執行 2 個 GPU session，所以分成四輪。

---

## 2. Ensemble 的權重與門檻

### 2.1 OOF 的定義

每個 fold k 都有三個架構各一個「沒有看過 fold k」的模型。三者在 fold k 上的加權平均即為 fold k 的 OOF 預測，五個 fold 合起來就是全部 4000 張訓練影像的 OOF。

test 上使用的是 15 個模型的平均，每個架構的權重平分給它的 5 個 fold 模型。OOF 上調出的權重與門檻，是在「每折 3 個模型」的 ensemble 上得到的，用於 15 個模型時沒有無洩漏的驗證（見 §2.4）。

### 2.2 不存機率圖，只存統計

4000 張全解析度、16 類的機率圖，以 8 bit 存每個架構約 76 GB。因此 `collect` 在推論時直接對每個權重候選計算存在性過濾需要的統計，只存統計結果：

1. 三個模型各做 hflip TTA，得到 softmax 機率。
2. 對權重格點的每一點（每個權重為 0.1 的倍數、總和為 1，共 66 點，包含三個單一模型與所有兩兩組合）計算加權平均。
3. 對每張影像記錄每類的預測面積、平均最大機率、GT 是否存在與原始 IoU，也就是 `image_stats` 的內容。

在 GPU 上計算這些統計（`probs_stats`）比原本的 numpy 版本快，結果相同（測試 `test_probs_stats_matches_image_stats`）。每個 fold 的統計存成 `oof/fold{k}.npz`，`select` 之後都在這些檔案上離線計算。

### 2.3 選參與無洩漏評估

`select` 對每個權重候選各自以 `fit_thresholds` 擬合門檻，選出過濾後（近似）分數最高的一組。

- **留一折：** 對每個 fold k，只用其餘四個 fold 選權重與門檻，再在 fold k 上評估。這與第 2 版起「門檻用 fold 1–4，fold 0 精確驗證」的做法相同，只是五個 fold 輪流當驗證。
- **最終參數：** 用全部五個 fold 選出，寫入 `configs/presence/v6_ens.json`，權重存在 `meta.weights`。
- **精確評估：** `exact` 對每個 fold 以真正的過濾（`apply_filter`）計算三組：

| 組別 | 權重 | 門檻 |
| --- | --- | --- |
| baseline | 真正的等權重（1/3） | `v4_f0_tta.json`（S17 與 S18 的設定） |
| thresholds_only | 真正的等權重（1/3） | 其餘四個 fold 上、以格點中最接近等權重的點擬合的門檻 |
| weights_and_thresholds | 其餘四個 fold 選出的權重 | 對應的門檻 |

**實作上的限制：** 格點以 0.1 為單位，不包含 1/3。程式中的「等權重」候選（`equal_index`）實際是最接近的 (0.3, 0.3, 0.4)，而它剛好也是最後選出的權重。因此 thresholds_only 的門檻是在 (0.3, 0.3, 0.4) 上擬合、再用於 1/3 權重。baseline → weights_and_thresholds 的總增加量不受影響；但「門檻」與「權重」各自的貢獻只是近似的拆分。

### 2.4 test 預測

`v6-c16` 在同一個 session 內以兩張 T4 各產生一個提交檔：

| 檔案 | 權重 | 門檻 | 提交 |
| --- | --- | --- | --- |
| `v6_ens15_equal.zip` | 15 個模型等權重 | `v4_f0_tta.json` | S18 |
| `v6_ens15_tuned.zip` | 架構權重 0.3 / 0.3 / 0.4，各除以 5 | `v6_ens.json` | S19 |

S18 只把 S17 的 3 個模型換成 15 個，其餘不變，用來分開「多折」與「重調」兩個改動的效果。

---

## 3. 遠端執行

應要求，第 6 版的推論與調參都不在本機執行。`kaggle/run_experiment.py` 新增 `ENSEMBLE` 模式：

- 不訓練，而是把先前的 kernel（v4-c7、v5-c9、v6-c10–c15）設為 `kernel_sources`，checkpoint 直接從它們的輸出讀取，不需要上傳。
- `configs/v6/ensemble_members.json` 記錄每個架構、每個 fold 的設定檔與 checkpoint（以本機下載的路徑表示）；runner 以 `<exp>/fold<k>/best.pt` 在 `/kaggle/input` 中尋找實際的掛載位置。
- `check` 模式只跑 fold 0 的 baseline，用來確認新程式重現 S17 的本地分數；`full` 模式執行 §2 的全部步驟與 §2.4 的兩次 test 預測。
- 兩張 GPU 以佇列分配各 fold 的 `collect` 與 `exact`，`select` 在 CPU 上執行。

本機只執行單元測試與 Kaggle CLI（上傳程式、推 kernel、下載輸出）。

---

## 4. 程式變更

| 檔案 | 變更 |
| --- | --- |
| `configs/v6/e10_40ep.yaml`、`e12a_40ep.yaml` | 40 epochs、時間預算 3.4 小時 |
| `configs/v6/ensemble_members.json` | 15 個成員的設定檔與 checkpoint |
| `src/engine/ensemble_tune.py` | `collect`（OOF 統計）、`select`（權重與門檻，含留一折）、`exact`（精確評估） |
| `src/engine/predict.py`、`main.py` | `ensemble --weights`：每個 checkpoint 一個權重，內部正規化；預設等權重，與第 5 版相同 |
| `kaggle/run_experiment.py` | `ENSEMBLE` 模式；GPU 佇列抽成 `run_queue`，訓練與 ensemble 共用 |
| `scripts/package_kaggle.py` | `--ensemble check\|full`、`--kernel-source` |
| `configs/presence/v6_ens.json` | 最終的門檻與權重（v6-c16 的輸出） |
| `tests/test_v6.py` | 設定檔、權重格點、`probs_stats` 與 `image_stats` 一致、`fit` 只用指定的 fold 且平手時選第一個候選、加權平均 |

`ensemble_tune.py` 放在 `src/engine/`，而不是 `src/analysis/`，因為打包到 Kaggle 的程式不包含 `analysis/`。

**回歸檢查（v6-c16-check）：** 在 fold 0 上，以新程式計算 S17 的設定（三個 fold 0 模型、等權重、`v4_f0_tta.json`），得到 0.68494，與第 5 版的 0.6850 相同。

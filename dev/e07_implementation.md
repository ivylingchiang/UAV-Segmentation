# e07 實作文件（第 7 版）：更大的 ConvNeXt encoder 與訓練長度

> 文件建立日期：2026-11-03（規劃）；2026-11-04 更新：第一階段（v7-c17 – c20）完成，加入 §3.1、§3.2 與第二階段的 session；2026-11-10 更新：第二階段 c21 – c23 完成、c24 執行中、c25 已準備（§4）；2026-11-11 更新：c24、c25 完成
> 前一版：[e06_report.md](e06_report.md)（S19：三個架構 × 五折、OOF 權重與門檻，public 0.66673）
> 結果：[e07_report.md](e07_report.md)（第一階段：S20 public **0.66723**；fold 0 上 Tiny 60 + Small 的 ensemble +0.0111；第二階段：S22 五折 0.7174、public **0.67780**，見 §8）
> 下一版：[e08_implementation.md](e08_implementation.md)（蒸餾 E31、ConvNeXt-Small 60 epochs）

---

## 1. 目前的結果（截至 S19）

| 項目 | 數字 | 出處 |
| --- | --- | --- |
| 最佳提交 | S19 public **0.66673**；本地五折無洩漏估計 0.7050 | e06_report.md §3.3、§4 |
| 備案 | S18 public 0.66249（同模型，等權重、舊門檻） | e06_report.md §7 |
| 最強單一架構 | UNet + ConvNeXt-Tiny，fold 1–4 平均 0.6919，比 B4（0.6744）與 SegFormer（0.6757）高約 0.017 | e06_report.md §2 |
| 訓練長度 | 12 個 40 epochs 的 run，最佳 epoch 都在第 38–40 個，仍在上升 | e06_report.md §2 |
| 漏報 | 每張 0.93–1.28 個 GT 存在但沒預測到的類別（ConvNeXt 最少） | e06_report.md §2 |
| 權重 vs 門檻 | 權重前幾名差距 0.0002 以內；門檻重調約占增加量的 70% | e06_report.md §3 |

各版本中有效的改動依序為：存在性過濾（+0.06）、B4 + Lovász（+0.036 public）、五折平均、延長訓練、hflip TTA、跨架構 ensemble（+0.016）、ensemble 五折（+0.009）、OOF 重調（+0.004）。Fog / Dust 的四種方法（合成天氣、課程式、FDA、pseudo-label）都沒有在 public 上確認改善（03_results_summary.md §4）。

由此得到第 7 版的方向：

1. **單一模型仍是瓶頸。** ensemble 的增加隨成員變強而變小（S17 → S18 只有 +0.009），提高成員本身的分數是剩下最直接的方式。ConvNeXt 系列在每個 fold 都最高，下一步是同系列更大的 encoder。
2. **模型還沒收斂。** 最佳 epoch 都是最後幾個，代表 40 epochs 仍不夠；30 → 40 epochs 在 B4 上每個 fold 都有 +0.005 ~ +0.011。
3. **fold 0 的做法不一致。** fold 0 的 SegFormer、ConvNeXt 是 30 + 10，其餘 fold 是 40 epochs（e06_report.md §6）。

### 1.1 與原始規劃（00_implementation_plan.md）的對照

**主線策略（§0 TL;DR）都已實作，而且都有效果：**

| 規劃的主線 | 實作 | 效果 |
| --- | --- | --- |
| 原解析度 + 高解析度輸出（§10.1 M-UNet-S） | UNet decoder，全解析度輸出；訓練用 512 crop，推論整張 800 × 600 | 所有主力模型都採用 |
| 類別層級存在性過濾（§12.5、E41） | 每類面積 / 機率門檻，OOF 調整 | public +0.0609（S1 → S2） |
| Per-image Lovász（E-L6） | `classes="all"`，權重 0.5 | 原始 +0.058 |
| 更強的 encoder（E07） | EfficientNet-B4 | 原始 +0.020；與 Lovász 合計 public +0.036 |
| 五折平均 | B4、F0、三個架構 | public +0.0143（S3 → S4）、+0.0091（S17 → S18） |
| 更長的訓練 | 30 → 40 epochs | 每個 fold +0.005 ~ +0.011 |
| 異質模型 ensemble（§12.4、E30） | B4 + SegFormer-B2 + ConvNeXt-Tiny，OOF 權重與門檻 | public +0.016（S13 → S15）、+0.0042（S18 → S19） |
| TTA（§12.5、E40） | hflip | 五個 fold +0.0045 ~ +0.0065 |

**和規劃不同的地方：**

| 規劃 | 實際 | 原因 |
| --- | --- | --- |
| 大型 teacher：SegFormer-B5（E11）、UPerNet ConvNeXt-B（E12）、Mask2Former（E13） | 改用中型模型：SegFormer-B2（E10）、UNet + ConvNeXt-Tiny（E12a），第 7 版加 ConvNeXt-Small（E12b） | 每週 30 小時 T4 額度；中型模型五折一輪約 3 小時 / 模型。E12a 保留 E12 的 ConvNeXt encoder，但改用全解析度的 UNet decoder（§10.1 的輸出解析度考量） |
| §10.1 指出 ConvNeXt 沒有 1/2 解析度特徵，建議 1/2 特徵的 encoder 或 refinement head（E04、E05） | E04、E05 沒有做；UNet + ConvNeXt-Tiny 實測仍是最強的單一模型 | 結果優先；refinement head 仍可用於 SegFormer（1/4 輸出），列為候選 |
| 多尺度 TTA（放大 1.25 / 1.5） | 只做 hflip | 第 7 版在 fold 0 上測試（§3.2）：−0.010 ~ −0.025，不採用 |
| Loss 比較（E-L1~L5）、hard mining（E23）、RCS（E24）、augmentation（E09、E16、E17） | 都沒有做 | 單一模型的改動在 ensemble 中的增加會被稀釋；額度優先給 ensemble 成員 |

**蒸餾（§12.3、§12.4）：**

| 層級 | 實驗 | 結果 |
| --- | --- | --- |
| Layer 3：clean → adverse 一致性自我蒸餾 | E25（EMA teacher，KL 權重 1.0） | **沒有效果**：clean −0.021、Adverse-Val −0.017（vs E20c）；合成天氣本身在 public 上也沒有效益 |
| Layer 4：teacher ensemble → student（E31–E35） | **沒有執行** | 見下 |

Layer 4 的效果目前沒有數字。規劃中蒸餾的動機（§12.4）是把 ensemble 壓成一個模型，但作業沒有限制推論時間，最終提交可以直接用 ensemble；只有在 student 加回 ensemble 後能提高分數時，蒸餾對 leaderboard 才有幫助。另外有兩個實作上的問題：

1. **評估的洩漏：** 若 soft label 來自五折 ensemble，teacher 看過 student 的驗證 fold，fold 0 的分數會偏高。無洩漏的做法是只用沒有看過 fold 0 的 teacher（fold 0 的三個成員）對 fold 1–4 產生 soft label，因此只能在 fold 0 上做一個實驗。
2. **成本：** 4000 張、16 類、800 × 600 的 soft label 以 uint8 存約 30 GB；改成訓練時線上推論三個 teacher，每個 epoch 約慢 1.5–2 倍。

因此蒸餾不放進第 7 版的訓練；若第 7 版之後額度有剩，以 E31（student = UNet + ConvNeXt-Tiny、teacher = fold 0 的三個成員、pixel KD T = 2）在 fold 0 上做一次，主要作為報告中 `teacher ensemble vs distilled student vs student + ensemble` 的比較（§12.4 第 4 點）。

---

## 2. 架構與訓練的更新

| 實驗 | 設定檔 | 改動 | 對照 | 要回答的問題 |
| --- | --- | --- | --- | --- |
| **E12b** | `configs/v7/e12b_convnext_small.yaml` | encoder 由 ConvNeXt-Tiny 換為 ConvNeXt-Small（`tu-convnext_small`），其餘與 e12a_40ep 相同 | E12a-40ep fold 0 | 更大的 encoder 是否提高單一模型？ |
| **E12a-40ep fold 0** | `configs/v6/e12a_40ep.yaml` | 第 6 版 fold 1–4 的設定，補 fold 0 | 第 5 版 E12a-ft10（30 + 10） | E12b 與 E12a-60ep 的對照組；同時讓 ensemble 的五個 fold 一致 |
| **E10-40ep fold 0** | `configs/v6/e10_40ep.yaml` | 同上，SegFormer | 第 5 版 E10-ft10 | 讓 ensemble 的五個 fold 一致 |
| **E12a-60ep** | `configs/v7/e12a_60ep.yaml` | ConvNeXt-Tiny 訓練 60 epochs | E12a-40ep fold 0 | 40 epochs 之後是否仍增加？ |

### 2.1 E12b：UNet + ConvNeXt-Small

| | ConvNeXt-Tiny（E12a） | ConvNeXt-Small（E12b） | EfficientNet-B4（E08） |
| --- | --- | --- | --- |
| 參數（含 UNet decoder） | 31.9 M | 53.6 M | 20.2 M |
| encoder 各 stage 的 block 數 | 3 / 3 / 9 / 3 | 3 / 3 / 27 / 3 | — |
| 每個 epoch（T4） | 241–250 秒（實測） | 約 400 秒（估計） | 約 300 秒 |

- 只換 encoder：decoder 仍是全解析度的 UNet，loss（CE + 0.5 Lovász）、augmentation、學習率、40 epochs 都與 e12a_40ep 相同，所以和 E12a-40ep fold 0 只差一個變因。
- ConvNeXt-Small 只加深 stage 3（9 → 27 個 block），stride 與各 stage 的通道數與 Tiny 相同，smp 的 UNet decoder 不需要修改（`tests/test_v7.py` 確認輸出為全解析度）。
- `time_budget_hours` 設為 5.0：每個 epoch 的時間是估計值，若實際超過約 450 秒，訓練會被縮短（log 會記錄），比較時要註明。
- 沒有選 ConvNeXt-Base（88 M encoder）：在 T4、batch 8、512 × 512 下每個 epoch 預估超過 600 秒，40 epochs 約 7 小時，五折需要約 35 小時額度。先看 Small 的增加量再決定。

### 2.2 E12a-60ep：訓練長度

- 只把 `train.epochs` 改為 60，cosine schedule 隨之拉長。預估 60 × 250 秒 ≈ 4.2 小時。
- 如果有效，之後新訓練的成員（包括 E12b 的 fold 1–4）都改為 60 epochs；已訓練的 15 個模型不重訓。

### 2.3 判斷標準

seed 雜訊約 0.005（02_experiment_log.md §3.8），所以 fold 0 原始分數：

| 結果（vs E12a-40ep fold 0） | 下一步 |
| --- | --- |
| E12b ≥ +0.005 | 訓練 E12b fold 1–4（兩個 session，約 9 小時），以 OOF 決定是取代 ConvNeXt-Tiny 還是作為第四個架構 |
| E12b 在 ±0.005 內 | 不擴展到五折；ConvNeXt-Small 的參數與時間都比 Tiny 多 |
| E12a-60ep ≥ +0.005 | 第 7 版之後的新訓練採用 60 epochs |

單一模型的本地小差距不一定出現在 public（03_results_summary.md §5 第 4 點），所以 E12b 不單獨提交，只以 ensemble 的 OOF 與提交評估。

**結果（e07_report.md §2）**：E12b +0.0104、E12a-60ep +0.0150，都超過 +0.005。兩者在 fold 0 的 ensemble 中大致可疊加（§3.2），所以第二階段兩者都訓練 fold 1–4，而不是規劃時的「只訓練 E12b fold 1–4」。

---

## 3. Kaggle session

每個 session 用兩張 T4，各跑一個 run；session 的時間由較長的 run 決定。

第一階段（實際）：

| Session | GPU 0 | GPU 1 | 預估 | 實際 |
| --- | --- | --- | --- | --- |
| v7-c17 | E12b fold 0 | E12a-40ep fold 0 | 約 4.5 小時 | 3.57 小時 |
| v7-c18 | E10-40ep fold 0 | E12a-60ep fold 0 | 約 4.2 小時 | 3.99 小時 |
| v7-c19 | ensemble 重調（§3.1） | | 約 1.5–2 小時 | 1.54 小時 |
| v7-c20 | fold 0 的 ensemble 比較（§3.2） | | 約 0.6 小時 | 0.45 小時 |
| **合計** | | | | **9.55 小時** |

- c17 與 c18 同時執行（帳號同時最多 2 個 GPU session）。ConvNeXt-Small 每個 epoch 311 秒，比估計的 400 秒快，時間預算沒有縮短任何 run。
- c19 原本排在 11/7 額度重置後，因為 c17、c18 比預估快，提前在同一週執行；c20 用掉本週剩下的額度。

打包指令（c17 為例）：

```bash
python scripts/package_kaggle.py --name v7-c17 \
    --exp configs/v7/e12b_convnext_small.yaml:0:e12b --exp configs/v6/e12a_40ep.yaml:0:e12a40
kaggle datasets version -p build/kaggle/code -r zip -m "v7: ConvNeXt-Small, 60-epoch configs"
kaggle kernels push -p build/kaggle/kernel --accelerator NvidiaTeslaT4
```

### 3.1 v7-c19：fold 0 改用 40 epochs 成員的 ensemble 重調

- `configs/v7/ensemble_members.json`：與 `configs/v6/ensemble_members.json` 相同，只有 SegFormer、ConvNeXt 的 fold 0 換成 c18、c17 的 40 epochs 模型（kernel source 不再需要 v5-c9，改為 v7-c17、v7-c18）。
- runner 的成員清單與第二個提交改為可設定：`package_kaggle.py --members <json> --previous <thresholds json>`。有 `--previous` 時，第二個提交使用該檔的 `meta.weights` 與門檻（S21 = S19 的設定），而不是第 6 版的「等權重 + 舊門檻」。輸出檔名以成員清單所在的資料夾為前綴（`v7_ens.json`、`v7_ens15_tuned.zip`、`v7_ens15_prev.zip`）。
- 精確評估的 baseline 仍為「等權重 + `v4_f0_tta.json`」，數字可與第 6 版直接比較。

```bash
python scripts/package_kaggle.py --name v7-c19 --ensemble full --members configs/v7/ensemble_members.json \
    --previous configs/presence/v6_ens.json --kernel-source uav-seg-v4-c7 --kernel-source uav-seg-v6-c10 ... \
    --kernel-source uav-seg-v7-c17 --kernel-source uav-seg-v7-c18
```

### 3.2 v7-c20：fold 0 上的 ensemble 比較（`arms`）

決定第二階段要訓練哪些成員之前，先在 fold 0 上比較固定的組合。fold 0 的每個候選成員都沒有看過 fold 0，所以這些比較沒有洩漏。

- `ensemble_tune.py arms`：輸入成員（每個架構一個 fold 的 checkpoint）與一組「arm」（成員子集、權重、TTA 尺度），對每個 arm 計算原始與過濾後的官方分數。每個 batch 中，每個（成員、尺度）只推論一次，由使用它的 arm 共用。
- 過濾門檻：c19 `select.json` 中 fold 0 的留一折門檻（只用 fold 1–4 擬合），存為 `configs/presence/v7_ens_f0.json`。基準組合（S20）用這組門檻得到 0.6905，與 c19 的精確評估相同。
- 放大的 TTA：`forward_tta` 支援 `x<scale>`（例如 `x1.25`）。影像以 bilinear 放大，含 hflip 推論後，機率再縮回原尺寸平均。`arms` 以「每個尺度的 hflip 平均」再對尺度平均，與 `forward_tta(["hflip", "x1.25", ...])` 相同（`tests/test_v7.py`）。
- `configs/v7/fold0_arms.json` 定義兩個 job，兩張 GPU 各跑一個：`members`（5 個 fold 0 模型、6 個組合，約 18 分鐘）與 `tta`（S20 的 3 個成員 × 尺度 1.0 / 1.25 / 1.5，約 26 分鐘）。

```bash
python scripts/package_kaggle.py --name v7-c20 --ensemble arms \
    --kernel-source uav-seg-v4-c7 --kernel-source uav-seg-v7-c17 --kernel-source uav-seg-v7-c18
```

結果見 e07_report.md §4：放大的 TTA −0.010 ~ −0.025（不採用）；Tiny 60 + Small 40 的四架構組合 +0.0111。

---

## 4. 第二階段（11/7 額度重置後）

| Session | GPU 0 | GPU 1 | 預估時間 | 實際 |
| --- | --- | --- | --- | --- |
| v7-c21 | E12a-60ep fold 1 | E12a-60ep fold 2 | 約 4.0 小時 | 4.28 小時（11/9） |
| v7-c22 | E12a-60ep fold 3 | E12a-60ep fold 4 | 約 4.0 小時 | 4.15 小時（11/9） |
| v7-c23 | E12b fold 1 | E12b fold 2 | 約 3.6 小時 | 3.62 小時（11/9） |
| v7-c24 | E12b fold 3 | E12b fold 4 | 約 3.6 小時 | 3.54 小時（11/10 – 11/11） |
| v7-c25 | 四個架構（B4、SegFormer、E12a-60ep、E12b）的 OOF 收集、選參、精確評估與 test 預測 | | 約 3.5 小時（修正，見 §4.1） | 3.79 小時（11/11） |

- c21、c22 同時執行；c23 與 v8-c26（e08_implementation.md）同時執行。每個 run 都在時間預算內完成，沒有被縮短（Tiny 60 每個 epoch 250 – 254 秒）。
- c24 第一次推送（11/9 23:10）後在 Kaggle 上停在 QUEUED 約 16 小時，沒有 log、沒有使用額度；11/10 推送第二個版本後立即開始執行。之後若 kernel 長時間停在 QUEUED，以重新推送處理。
- Kaggle 額度可用 `kaggle quota` 查詢（CLI 2.2.5）。

### 4.1 v7-c25：四架構 ensemble

- 成員清單 `configs/v7/ensemble_members_s2.json`：B4、SegFormer（同第 7 版第一階段）、`ConvNeXtT60`（E12a-60ep）、`ConvNeXtS40`（E12b）。fold 0 的 Tiny 60、Small 40 來自 c18、c17。
- 權重格點維持 0.1 為單位（286 點）：fold 0 上最好的組合 0.2 / 0.2 / 0.3 / 0.3 在格點上；格點中最接近等權重的點也是 0.2 / 0.2 / 0.3 / 0.3（`equal_index`，平手時取第一個）。
- 時間估計（以 c19 的 log 推算）：c19 每個 fold 的 `collect` 約 15 分鐘，其中模型推論約 7 分鐘、66 個權重點的統計約 8 分鐘。四架構為 4 個模型、286 點，每個 fold 約 40 分鐘；五個 fold 在兩張 GPU 上分三輪，約 2.2 小時。加上 `exact`（約 35 分鐘）與兩個 20 模型的 test 預測（約 40 分鐘），合計約 3.5 小時。
- 兩個提交：`v7s2_ens20_tuned`（OOF 選出的權重與門檻）與 `v7s2_ens20_equal`（等權重 + `v4_f0_tta.json`，退路，同 S18 的做法）。不使用 `--previous`：第 7 版第一階段的 `v7_ens.json` 只有三個架構的權重。
- 精確評估的 baseline 仍為「等權重 + `v4_f0_tta.json`」。

```bash
python scripts/package_kaggle.py --name v7-c25 --ensemble full --members configs/v7/ensemble_members_s2.json \
    --kernel-source uav-seg-v4-c7 --kernel-source uav-seg-v6-c12 --kernel-source uav-seg-v6-c13 \
    --kernel-source uav-seg-v6-c14 --kernel-source uav-seg-v6-c15 --kernel-source uav-seg-v7-c17 \
    --kernel-source uav-seg-v7-c18 --kernel-source uav-seg-v7-c21 --kernel-source uav-seg-v7-c22 \
    --kernel-source uav-seg-v7-c23 --kernel-source uav-seg-v7-c24
```

### 4.2 原始規劃（11/4）

- 設定檔都已存在（`configs/v7/e12a_60ep.yaml`、`configs/v7/e12b_convnext_small.yaml`），fold 0 的模型已在 c17、c18 完成。
- c21–c24 的打包指令：

```bash
python scripts/package_kaggle.py --name v7-c21 --exp configs/v7/e12a_60ep.yaml:1:e12a60 --exp configs/v7/e12a_60ep.yaml:2:e12a60
python scripts/package_kaggle.py --name v7-c22 --exp configs/v7/e12a_60ep.yaml:3:e12a60 --exp configs/v7/e12a_60ep.yaml:4:e12a60
python scripts/package_kaggle.py --name v7-c23 --exp configs/v7/e12b_convnext_small.yaml:1:e12b --exp configs/v7/e12b_convnext_small.yaml:2:e12b
python scripts/package_kaggle.py --name v7-c24 --exp configs/v7/e12b_convnext_small.yaml:3:e12b --exp configs/v7/e12b_convnext_small.yaml:4:e12b
```

- c25 需要新的成員清單（四個架構）。權重格點以 0.1 為單位有 286 點，`collect` 的時間約為第 6 版的 4 倍；若超過額度，改用 `--steps 5`（56 點）。
- 若之後還有額度：ConvNeXt-Small 60 epochs、第二個訓練 seed、蒸餾（E31，§1.1）。

不在第 7 版做的：Fog / Dust 專用方法（四次都沒有在 public 上確認）、presence head（與 seed 雜訊同量級）。

---

## 5. 程式變更

| 檔案 | 變更 |
| --- | --- |
| `configs/v7/e12b_convnext_small.yaml` | 以 `configs/v6/e12a_40ep.yaml` 為基礎，encoder 改為 `tu-convnext_small`，時間預算 5.0 小時 |
| `configs/v7/e12a_60ep.yaml` | 以 `configs/v6/e12a_40ep.yaml` 為基礎，60 epochs，時間預算 4.8 小時 |
| `tests/test_v7.py` | 設定檔內容、時間預算足夠、ConvNeXt-Small 的 UNet 輸出為全解析度；`x<scale>` 的解析；`arms` 的尺度平均與 `forward_tta` 相同 |
| `configs/v7/ensemble_members.json` | c19 的 15 個成員（fold 0 的 SegFormer、ConvNeXt 為 40 epochs） |
| `configs/presence/v7_ens.json` | c19 以五折 OOF 擬合的權重與門檻（S20） |
| `configs/presence/v7_ens_f0.json` | c19 中只用 fold 1–4 擬合的 fold 0 門檻（c20 用） |
| `configs/v7/fold0_arms.json` | c20 的成員與組合 |
| `src/models/factory.py` | `forward_tta` 支援放大的 `x<scale>`；`tta_scales` 檢查 TTA 名稱 |
| `src/engine/ensemble_tune.py` | `arms` 子指令與 `scale_probs` |
| `kaggle/run_experiment.py` | `MEMBERS`、`PREVIOUS` 可由打包程式設定；`ENSEMBLE = "arms"` 模式 |
| `scripts/package_kaggle.py` | `--members`、`--previous`、`--ensemble arms` |
| `configs/v7/ensemble_members_s2.json` | 第二階段（c25）的 20 個成員：四個架構 × 五折 |
| `kaggle/run_experiment.py`（第二階段） | 輸出前綴由成員清單的資料夾與檔名後綴組成（`run_version`：`ensemble_members_s2.json` → `v7s2`，不覆蓋 `v7_ens.json`）；提交檔名中的模型數改為實際數量（`ens20`）；`PREVIOUS` 的架構數與成員不同時報錯 |
| `tests/test_v8.py` | `run_version` 的命名；`ensemble_members_s2.json` 的結構；四架構的權重格點 |

E12b 與 E12a-60ep 不需要修改 `src/`：`smp.Unet` 已支援 timm 的 ConvNeXt-Small。

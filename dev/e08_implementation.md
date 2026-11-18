# e08 實作文件（第 8 版）：teacher ensemble 蒸餾（E31）與 ConvNeXt-Small 60 epochs

> 文件建立日期：2026-11-10（v8-c26 完成）；2026-11-11 加入 E31b、E31c（v8-c27，§2.4）
> 前一版：[e07_implementation.md](e07_implementation.md)、[e07_report.md](e07_report.md)（建立本文件時 S20 public 0.66723、第二階段進行中；第二階段已於 11/11 完成，S22 public 0.67780）
> 結果：[e08_report.md](e08_report.md)（E31 −0.0091，不如對照組；Small 60 epochs 0.6903，單一模型最高）

---

## 1. 動機

| 項目 | 依據 |
| --- | --- |
| **蒸餾（E31）** | 原始規劃的 Layer 4（00_implementation_plan.md §12.4）一直沒有執行（e07_implementation.md §1.1）。對 leaderboard 的預期效益不大（推論時間不受限，ensemble 可以直接提交），主要用於報告中「teacher ensemble、蒸餾後的 student、student 加回 ensemble」的比較 |
| **ConvNeXt-Small 60 epochs** | 第 7 版：Small（+0.0104）與 60 epochs（+0.0150）在 fold 0 的 ensemble 中大致可疊加；Small 40 的最佳 epoch 都在最後（e07_report.md §8.2），仍未收斂。要確認兩者能否在同一個模型中疊加 |

兩個實驗都只做 fold 0，放在同一個 Kaggle session（v8-c26），每張 T4 一個 run。

---

## 2. E31：teacher ensemble → student 蒸餾

### 2.1 設計

| 項目 | 設定 | 理由 |
| --- | --- | --- |
| Student | UNet + ConvNeXt-Tiny，40 epochs（`configs/v6/e12a_40ep.yaml` 的設定） | 與 `e12a_40ep` fold 0（0.6677）只差 KD 一項，可以直接比較 |
| Teacher | S20 的三個架構：B4、SegFormer、ConvNeXt-Tiny 40，權重 0.3 / 0.3 / 0.4 | S20 的 OOF 權重（e07_report.md §3.1） |
| Soft label | 訓練時線上推論，teacher 看 student 同一張增強後的 crop | 全解析度的 soft label 以 uint8 存約 30 GB（e07_implementation.md §1.1） |
| Teacher 的機率 | `p_T = Σ w_i · softmax(z_i / T)`，再以權重總和正規化 | 與 ensemble 的機率平均一致 |
| Loss | `CE + 0.5 Lovász + α · T² · KL(p_T ‖ softmax(z_s / T))`，α = 1.0、T = 2 | GT 的 loss 權重維持 1；T 取低值（00_implementation_plan.md §0.1.2 第 9 點：平滑不是好處） |
| Teacher 的 TTA | 不使用 | 每個 step 已多出三個模型的推論 |
| 驗證 | fold 0，EMA 權重，與其他 run 相同 | |

### 2.2 洩漏

student 訓練 fold f 時以 fold f 驗證，所以每個 teacher 也必須是 fold f 留出的模型：`load_teachers` 對每個 teacher checkpoint 執行與 `train.init_from` 相同的檢查（`check_init_compat`：checkpoint 的 fold 與切分參數 `split_seed`、`n_folds`、`group_size` 都要一致），不一致即報錯。成員清單中 15 個 teacher checkpoint 都通過檢查。

fold 0 的 teacher 只看過 fold 1 – 4，所以 E31 的 fold 0 分數沒有洩漏。student 加回 ensemble 時，所有成員都沒看過 fold 0，fold 0 的 ensemble 分數同樣沒有洩漏。

### 2.3 設定

```yaml
# configs/v8/e31_kd_convnext_tiny.yaml
_base_: ../v6/e12a_40ep.yaml
exp_name: e31_kd_convnext_tiny
distill:
  weight: 1.0
  t: 2.0
  members: configs/v7/ensemble_members.json
  teachers: {B4: 0.3, SegFormer: 0.3, ConvNeXt: 0.4}
train:
  time_budget_hours: 7.5
```

時間預估：student 每個 epoch 243 秒，加上三個 teacher 的推論估計約 250 秒，約 500 秒；40 epochs 約 5.6 小時。實測 387 秒（e08_report.md §2）。

### 2.4 E31b、E31c：減弱 KD 並加 warmup

E31 的 KD 項在第 1 個 epoch 約占總 loss 的 74%（e08_report.md §2.1）。兩個設定都把 α 減小，並在前 5 個 epoch 把 α 由 0 線性增加（`distill.warmup_epochs`，做法同 E25 的 `consistency.warmup_epochs`）。其餘（student、teacher、權重、seed、切分）與 E31 相同。

| Run | 設定檔 | α | T | 乘上 T² 後的 KD 權重 | 用途 |
| --- | --- | --- | --- | --- | --- |
| E31 | `configs/v8/e31_kd_convnext_tiny.yaml` | 1.0 | 2 | 4 | 已完成，−0.0091 |
| E31b | `configs/v8/e31b_kd_a05_t1.yaml` | 0.5 | 1 | 0.5 | 不平滑 soft label |
| E31c | `configs/v8/e31c_kd_a025_t2.yaml` | 0.25 | 2 | 1 | 與 E31 同 T，只減 α；與 E31b 比較 T 的影響 |

判斷：與對照組 `e12a_40ep` fold 0（0.6677）比較，差距在 ±0.005 內視為沒有差別。兩者都不如對照組時，E31 以 negative result 寫入報告。

```bash
python scripts/package_kaggle.py --name v8-c27 \
    --exp configs/v8/e31b_kd_a05_t1.yaml:0:e31b --exp configs/v8/e31c_kd_a025_t2.yaml:0:e31c \
    --kernel-source uav-seg-v4-c7 --kernel-source uav-seg-v7-c17 --kernel-source uav-seg-v7-c18
```

---

## 3. ConvNeXt-Small 60 epochs

`configs/v7/e12b_60ep.yaml`：以 `e12b_convnext_small.yaml` 為基礎，只把 epochs 改為 60（時間預算 6.5 小時）。與 `e12b_convnext_small`（Small 40）、`e12a_60ep`（Tiny 60）的 fold 0 比較，同一切分與 seed。設定檔放在 `configs/v7/`，因為它是第 7 版兩個改動的組合。

---

## 4. Kaggle session

| Session | GPU 0 | GPU 1 | 預估 | 實際 |
| --- | --- | --- | --- | --- |
| v8-c26 | E31 fold 0 | Small 60 epochs fold 0 | 約 6 小時 | 5.21 小時（11/9 – 11/10） |
| v8-c27 | E31b fold 0 | E31c fold 0 | 約 4.4 小時 | 約 4.8 小時（11/11）；第一次推送前沒有上傳新版程式碼，啟動後找不到設定檔而失敗（約 0.04 小時），上傳後重新推送 |

```bash
python scripts/package_kaggle.py --name v8-c26 \
    --exp configs/v8/e31_kd_convnext_tiny.yaml:0:e31 --exp configs/v7/e12b_60ep.yaml:0:e12b60 \
    --kernel-source uav-seg-v4-c7 --kernel-source uav-seg-v7-c17 --kernel-source uav-seg-v7-c18
```

- teacher 的 checkpoint 來自掛載的 kernel 輸出（v4-c7：B4 fold 0；v7-c17：ConvNeXt-Tiny 40 fold 0；v7-c18：SegFormer fold 0）。runner 只解析該 fold 的 teacher，所以只需要掛載這三個 kernel。
- 與 v7-c23 同時執行（帳號同時最多 2 個 GPU session）。

### 4.1 Small 60 的 fold 1 – 4 與 ensemble（11/14 額度重置後）

| Session | GPU 0 | GPU 1 | 預估 | 實際 |
| --- | --- | --- | --- | --- |
| v8-c28 | Small 60 fold 1 | Small 60 fold 2 | 約 5.3 小時 | 5.33 小時（11/14） |
| v8-c29 | Small 60 fold 3 | Small 60 fold 4 | 約 5.3 小時 | 5.08 小時（11/14） |
| v8-c30 | swap：Small 60 取代 Small 40（四架構、20 個模型、格點 0.1） | | 約 3.8 小時 | 3.94 小時（11/14 – 11/15） |
| v8-c31 | add：Small 60 加為第五個架構（25 個模型、格點 0.2） | | 約 3.3 小時 | 2.61 小時（11/14 – 11/15） |

```bash
python scripts/package_kaggle.py --name v8-c28 --exp configs/v7/e12b_60ep.yaml:1:e12b60 --exp configs/v7/e12b_60ep.yaml:2:e12b60
python scripts/package_kaggle.py --name v8-c29 --exp configs/v7/e12b_60ep.yaml:3:e12b60 --exp configs/v7/e12b_60ep.yaml:4:e12b60

python scripts/package_kaggle.py --name v8-c30 --ensemble full --members configs/v8/ensemble_members_swap.json \
    --previous configs/presence/v7s2_ens.json \
    --kernel-source uav-seg-v4-c7 --kernel-source uav-seg-v6-c12 --kernel-source uav-seg-v6-c13 \
    --kernel-source uav-seg-v6-c14 --kernel-source uav-seg-v6-c15 --kernel-source uav-seg-v7-c18 \
    --kernel-source uav-seg-v7-c21 --kernel-source uav-seg-v7-c22 \
    --kernel-source uav-seg-v8-c26 --kernel-source uav-seg-v8-c28 --kernel-source uav-seg-v8-c29
python scripts/package_kaggle.py --name v8-c31 --ensemble full --members configs/v8/ensemble_members_add.json --steps 5 \
    --kernel-source uav-seg-v4-c7 --kernel-source uav-seg-v6-c12 --kernel-source uav-seg-v6-c13 \
    --kernel-source uav-seg-v6-c14 --kernel-source uav-seg-v6-c15 --kernel-source uav-seg-v7-c17 --kernel-source uav-seg-v7-c18 \
    --kernel-source uav-seg-v7-c21 --kernel-source uav-seg-v7-c22 --kernel-source uav-seg-v7-c23 --kernel-source uav-seg-v7-c24 \
    --kernel-source uav-seg-v8-c26 --kernel-source uav-seg-v8-c28 --kernel-source uav-seg-v8-c29
```

- c28、c29 不需要新的程式碼；c30、c31 推送前先上傳新版 `uav-seg-code`（含 `configs/v8/ensemble_members_*.json`）。
- swap 的第二個提交用 `--previous configs/presence/v7s2_ens.json`：S22 的權重與門檻，Small 40 的位置換成 Small 60。add 有五個架構，S22 的四個權重不適用，第二個提交為等權重 + `v4_f0_tta.json`。
- add 用 `--steps 5`（權重以 0.2 為單位，126 點）：五個架構在 0.1 格點上有 1001 點。依 c25 的 log，`collect` 每個 fold 約 57 分鐘（286 點），其中大部分是每個權重點的統計；1001 點估計每個 fold 約 3 小時、整個 session 9 小時以上。0.2 格點上等權重（0.2 × 5）在格點上。
- 輸出檔名前綴由成員檔名決定：`v8swap_`、`v8add_`。
- 結果見 e08_report.md §5。

---

## 5. 程式變更

| 檔案 | 變更 |
| --- | --- |
| `src/engine/distill.py`（新增） | `resolve_teachers`：由成員清單取出該 fold 的 teacher；`TeacherEnsemble`：凍結的模型，`train()` 時仍維持 eval 模式，`probs()` 回傳加權的 tempered softmax；`load_teachers`：建模型、載入 EMA 權重並檢查 fold |
| `src/losses/seg_losses.py` | `kd_kl(student_logits, teacher_probs, masks, t)`：每個 pixel 的 KL(teacher ‖ student)，對有標註的 pixel 平均，乘上 T²。E25 的 `consistency_kl` 改為呼叫 `kd_kl`（數值相同，有測試確認） |
| `src/engine/train.py` | `distill.weight > 0` 時載入 teacher，每個 step 加上 KD 項；`metrics.csv` 多一欄 `train_kd`；`check_init_compat` 的錯誤訊息可指定來源（`what`） |
| `configs/base.yaml` | `distill: null`（預設關閉，既有設定不受影響） |
| `configs/v8/e31_kd_convnext_tiny.yaml`（新增） | §2.3 |
| `configs/v7/e12b_60ep.yaml`（新增） | §3 |
| `kaggle/run_experiment.py` | 設定檔有 `distill` 時，`attach_teachers` 把該 fold 的 teacher 路徑換成 `/kaggle/input` 中的位置，寫成新的成員清單，以 `--set distill.members=...` 傳給訓練 |
| `src/engine/distill.py`、`src/engine/train.py`（v8-c27） | `distill_ramp`：`distill.warmup_epochs` 內 α 由 0 線性增加；未設定時為 1（E31 不受影響） |
| `configs/v8/e31b_kd_a05_t1.yaml`、`e31c_kd_a025_t2.yaml`（新增） | §2.4 |
| `kaggle/run_experiment.py`、`scripts/package_kaggle.py`（v8-c31） | `STEPS` / `--steps`：ensemble `collect` 的權重格點（預設 None，即 0.1）；c31 用 5 |
| `configs/v8/ensemble_members_swap.json`、`ensemble_members_add.json`（新增） | §4.1 |
| `configs/presence/v8swap_ens.json`、`v8add_ens.json`（新增） | c30、c31 以全部 OOF 擬合的權重與門檻 |
| `tests/test_v8.py`（新增） | `kd_kl` 在相同分布時為 0；`consistency_kl` 數值不變；E31 每個 fold 的 teacher；teacher 的 fold 不符時報錯；teacher 的機率總和為 1、凍結且維持 eval 模式、梯度只流向 student；時間預算；runner 只解析該 fold 的 teacher；（c30、c31）swap / add 的成員與輸出前綴、S22 的權重數與 swap 相符、0.2 格點的點數與等權重、`STEPS` 的替換 |

---

## 6. 下一步

| 項目 | 內容 | 預估額度 | 優先度 |
| --- | --- | --- | --- |
| v7-c24、c25 | 第 7 版第二階段（e07_implementation.md §4） | 7.33 小時 | 完成（11/11）：S22 public 0.67780 |
| E31b、E31c（v8-c27，完成：−0.0015 / −0.0021，在雜訊內，e08_report.md §2.3） | 減弱 KD：E31b α = 0.5、T = 1；E31c α = 0.25、T = 2；兩者都在前 5 個 epoch 把 KD 權重由 0 線性增加（需加 `distill.warmup_epochs`，做法同 E25 的 `consistency.warmup_epochs`） | 約 4.3 小時 | 中：報告用。回答 E31 的下降來自「KD 主導前期梯度」還是蒸餾本身 |
| Small 60 epochs fold 1 – 4（v8-c28 – c31，完成：五折 0.7227，S24 public 0.68404，e08_report.md §5） | c25 已確認四架構有效（e07_report.md §8.3）；以 Small 60 取代 Small 40，或作為第五個架構 | 原估約 21 小時；實際 17.0 小時（含兩個 ensemble session） | 完成：ensemble +0.0053（粗估 +0.003 ~ +0.004 偏低） |
| student 加回 ensemble | 若 E31b / c 追上對照組，在 fold 0 上以 `arms` 比較 | 約 0.5 小時 | 不執行：student 沒有超過對照組 |

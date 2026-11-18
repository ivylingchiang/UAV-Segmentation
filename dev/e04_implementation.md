# e04 實作文件（第 4 版）：用真實的劣化影像做課程式微調

> 文件建立日期：2026-10-25
> 對應計畫：[00_implementation_plan.md](00_implementation_plan.md) §12.5–§12.6（test-time 策略、使用 test 影像）、§13.3（E21 課程學習）、§13.5（E42 pseudo-label、E43 TENT）
> 前一版：[e03_implementation.md](e03_implementation.md)、[e03_report.md](e03_report.md)（合成天氣：合成驗證集 +0.056，但 public −0.0032）
> 規則：使用 test 影像（不含任何人工標註）已確認可行（2026-10-25）；報告中須揭露（§12）
> 時程：2026-10-26 ~ 2026-11-08

第 3 版的結論是：依統計量校準的合成霧／沙塵，與真實的 Fog / Dust 外觀差距太大，合成驗證集上的改善沒有轉移到 public 分數（e03_report.md §8）。第 4 版改從**真實的劣化影像**取得資訊，並改變訓練的時間安排：

1. **取樣真實劣化影像**：以影像統計量（對比）自動挑出 test 中的劣化影像，不使用檔名。
2. **課程式訓練**：前段只用正常影像訓練（直接沿用 E08a 的 30 epochs），後段再以微調逐步加入劣化影像，比例與難度由低到高。
3. **劣化影像的兩種用法**：(a) 作為「外觀來源」，把它們的低頻外觀轉移到有標註的訓練影像上（FDA）；(b) 直接以模型預測作為 pseudo-label 參與訓練。

---

## 目錄

1. [相關研究](#1-相關研究)
2. [目標與範圍](#2-目標與範圍)
3. [劣化影像的取樣](#3-劣化影像的取樣)
4. [整體流程](#4-整體流程)
5. [方法設計](#5-方法設計)
6. [程式變更](#6-程式變更)
7. [設定檔與命令列](#7-設定檔與命令列)
8. [實驗設計](#8-實驗設計)
9. [Kaggle 執行方式與 GPU 預算](#9-kaggle-執行方式與-gpu-預算)
10. [評估與輸出物](#10-評估與輸出物)
11. [測試](#11-測試)
12. [提交策略與規則揭露](#12-提交策略與規則揭露)
13. [工作排程](#13-工作排程)
14. [完成標準](#14-完成標準)
15. [風險與對策](#15-風險與對策)
16. [資料洩漏檢查](#16-資料洩漏檢查)
17. [追加實驗：訓練長度](#17-追加實驗訓練長度)

---

## 1. 相關研究

### 1.1 文獻整理

| 主題 | 論文 | 出處 | 連結 | 與本作業的關係 |
| --- | --- | --- | --- | --- |
| 合成霧與霧中分割 | **Semantic Foggy Scene Understanding with Synthetic Data**（Sakaridis et al.） | IJCV 2018 | [arXiv:1708.07819](https://arxiv.org/abs/1708.07819) | Foggy Cityscapes 的合成方法；論文中比較了「先去霧再分割」，效果有限，改以合成霧微調 |
| **課程式適應（核心參考）** | **Model Adaptation with Synthetic and Real Data for Semantic Dense Foggy Scene Understanding**（Sakaridis et al.） | ECCV 2018 | [arXiv:1808.01265](https://arxiv.org/abs/1808.01265) | 先在輕霧上適應，再以輕霧的預測作為濃霧的起點 |
| **課程式適應（核心參考）** | **Curriculum Model Adaptation with Synthetic and Real Data (CMAda)**（Dai et al.） | IJCV 2020 | [arXiv:1901.01415](https://arxiv.org/abs/1901.01415) | 由輕霧到濃霧、由合成到真實的逐步適應；同時使用有標註的合成霧與**無標註的真實霧影像**（pseudo-label）。本版的課程設計主要依據這篇 |
| 霧不變特徵 | **FIFO: Learning Fog-invariant Features**（Lee et al.） | CVPR 2022 | [arXiv:2204.01587](https://arxiv.org/abs/2204.01587) | 把霧視為一種 style，縮小不同霧濃度在 style 空間的差異；也改善清晰影像的分數（第 3 版的 clean 下降是本作業的主要代價） |
| 低頻外觀轉移 | **FDA: Fourier Domain Adaptation**（Yang & Soatto） | CVPR 2020 | [arXiv:2004.05498](https://arxiv.org/abs/2004.05498) | 交換影像 Fourier 振幅的低頻部分，把目標域（真實 Fog / Dust）的整體色調與對比轉移到有標註的來源影像；不需額外模型 |
| 自我訓練 UDA | **DAFormer** / **HRDA** / **MIC**（Hoyer et al.） | CVPR 2022 / ECCV 2022 / CVPR 2023 | [2111.14887](https://arxiv.org/abs/2111.14887) / [2204.13132](https://arxiv.org/abs/2204.13132) / [2212.01322](https://arxiv.org/abs/2212.01322) | EMA teacher 產生 pseudo-label、信心加權；MIC 在 Cityscapes → ACDC（含霧）上評估 |
| 類別平衡 pseudo-label | **CBST: Class-Balanced Self-Training**（Zou et al.） | ECCV 2018 | [arXiv:1810.07911](https://arxiv.org/abs/1810.07911) | 每個類別各自決定信心門檻，避免 pseudo-label 偏向大類別（sky/bg、road） |
| 惡劣天氣適應 | **Refign**（Bruggemann et al.） | WACV 2023 | [arXiv:2207.06825](https://arxiv.org/abs/2207.06825) | 以同一場景的正常／惡劣影像對修正 pseudo-label；本資料沒有成對影像（01_dataset.md §7），只參考其「以正常條件的預測修正惡劣條件」的想法 |
| Test-time adaptation | **TENT**（Wang et al.） | ICLR 2021 | [arXiv:2006.10726](https://arxiv.org/abs/2006.10726) | 只更新 normalization 參數、最小化 entropy |
| 連續 test-time adaptation | **CoTTA**（Wang et al.） | CVPR 2022 | [arXiv:2203.13591](https://arxiv.org/abs/2203.13591) | 權重平均與增強平均的 pseudo-label、隨機還原部分權重以避免遺忘；在 Cityscapes → ACDC 上評估 |
| 惡劣天氣資料集 | **ACDC**（Sakaridis et al.） | ICCV 2021 | [arXiv:2104.13395](https://arxiv.org/abs/2104.13395) | 依天氣分組回報分數的評估方式 |
| 沙塵影像增強 | Sand-dust image enhancement using chromatic variance consistency and gamma correction-based dehazing（Jeon et al.） | Sensors 2022 | [PMC9738235](https://pmc.ncbi.nlm.nih.gov/articles/PMC9738235/) | 沙塵影像有偏黃／偏紅的色偏，直接套用一般去霧方法效果不佳，需先做色彩校正 |

### 1.2 對本版設計的影響

| 文獻的做法 | 第 3 版的情況 | 第 4 版的對應 |
| --- | --- | --- |
| 合成資料與**真實無標註資料**一起使用（CMAda、DAFormer） | 只用合成資料 | 加入真實 test 劣化影像：FDA 外觀轉移（§5.3）與 pseudo-label（§5.4） |
| **由輕到重**的課程（CMAda） | 從頭訓練，severity 1–5 均勻抽樣 | 先訓練正常影像（沿用 E08a），微調時劣化比例與難度逐步增加（§5.2） |
| 類別平衡的 pseudo-label 門檻（CBST） | — | 每個類別各自的信心門檻（§5.4） |
| 先去霧再分割的效益有限（Sakaridis 2018） | — | 只列為不需訓練的對照實驗（E28，低優先） |
| 減少對清晰影像的影響（FIFO） | clean 下降 0.006–0.018 | 微調的學習率較低、clean 影像始終佔多數，並以「只多訓練 10 epochs、不加劣化」作為對照（F0） |

---

## 2. 目標與範圍

### 2.1 目標

| 目標 | 說明 |
| --- | --- |
| G1. 劣化影像取樣 | 以對比自動選出 test 中的劣化影像（不使用檔名） |
| G2. 課程式微調 | 從 E08a 的 checkpoint 開始，10 epochs 微調，劣化樣本比例與難度逐步增加 |
| G3. FDA 外觀轉移（E27） | 用真實劣化影像的低頻外觀轉換有標註的訓練影像 |
| G4. Pseudo-label 自我訓練（E42） | 真實劣化影像以模型預測作為標註參與微調 |
| G5. 提交驗證 | 與 S3 做只差模型的比較；有效時擴展到 5 個 fold，與 S4 比較 |

### 2.2 實驗清單

所有微調實驗都從 **E08a fold 0 的 `best.pt`**（30 epochs、只用正常影像）開始，微調 10 epochs。

| ID | 內容 | 目的 |
| --- | --- | --- |
| **F0** | 微調 10 epochs，**不加任何劣化** | 對照組：分離「多訓練 10 epochs」本身的效果 |
| **E21** | 微調時加入第 3 版的合成天氣（第 2 版合成），比例由 0 增加到 0.3 | 課程式安排本身是否能減少 E20c 的 clean 下降 |
| **E27** | 微調時加入 FDA：以真實劣化影像為外觀來源，比例由 0 增加到 0.3 | 真實外觀轉移 |
| **E42** | 微調時加入 pseudo-label 的真實劣化影像，比例由 0 增加到 0.25，由輕到重 | 直接學習真實劣化影像 |
| E42+E27 | 兩者組合 | 視 E27、E42 結果 |
| E28 | 不訓練：對低對比影像先做色彩校正 + 去霧再推論 | 傳統影像處理的對照（低優先） |
| E43 | 不訓練：TENT / BN 統計量適應 | 低優先；視 E42 結果 |

### 2.3 不在範圍

- 從頭訓練新架構、更換 encoder。
- 依檔名對 4800–4999 套用不同模型或後處理（推論時一律相同處理）。
- 任何形式的人工標註或人工挑選 test 影像。

---

## 3. 劣化影像的取樣

以 01_dataset.md §8 的對比（160×120 縮圖的 RGB 標準差）作為劣化分數。在 1000 張 test 影像上的分佈：

| 門檻 | 選出張數 | 其中位於 Seen / Fog / Dust 區段（只用於檢查） |
| --- | --- | --- |
| < 0.20 | 181 | 16 / 69 / 96 |
| **< 0.22** | **207** | 25 / 83 / 99 |
| < 0.24 | 239 | 50 / 90 / 99 |
| < 0.26 | 273 | 76 / 98 / 99 |

- **門檻只由訓練集決定**：取訓練集 4000 張影像對比的**第 2 百分位（0.213）**，也就是「比 98% 的訓練影像更低對比」的 test 影像視為劣化。在 test 上選出 201 張（Seen / Fog / Dust 區段各 21 / 81 / 99 張）。
- 上表是用檔名區段檢查選取結果時看到的；為了避免依 test 的區段資訊調整門檻，**不採用表中看起來最好的值，而是用上面只依訓練集的規則**（§16）。選出結果與 0.22 相近。混入的一般影像不排除。
- 選擇只依影像統計量，不依檔名。
- 訓練集也有約 6% 的影像對比低於 0.24（最低 0.103），所以對比不是天氣的完美指標，只作為「劣化程度」的排序依據。
- 取樣清單（影像編號、對比、門檻 0.213 的來源）存為 `configs/v4/degraded_test.json`，固定不變。
- **課程的難度**也以對比排序：對比較高（較輕微）的劣化影像先加入，對比最低（最濃）的最後加入（§5.2）。

---

## 4. 整體流程

```mermaid
flowchart TB
    subgraph S1["Stage 1: clean training (already done)"]
        E08a["E08a fold 0<br/>30 epochs, clean images only"]
    end
    subgraph SEL["Sampling (no file names)"]
        T["Test images (1000)"] --> SC["Contrast score"] --> D["Degraded set<br/>contrast below train p2 (201 images)"]
    end
    subgraph PL["Pseudo-labels"]
        E08a --> TE["Teacher + hflip TTA"]
        D --> TE --> CB["Class-wise confidence thresholds<br/>(CBST)"] --> P["Pseudo-labelled degraded images"]
    end
    subgraph S2["Stage 2: curriculum fine-tuning (10 epochs)"]
        TR["Labelled train images"] --> MIX["Batch mixer<br/>degraded share 0 -> 0.25-0.3<br/>mild -> dense"]
        D -->|"FDA appearance donor"| FDA["Train image with<br/>real low-frequency appearance"] --> MIX
        P --> MIX
        E08a -->|"init"| FT["Fine-tune"]
        MIX --> FT
    end
    FT --> EV["Clean val, Adverse-Val,<br/>test diagnostics"]
    EV --> SUB["Submission vs S3<br/>(same thresholds)"]
```

> 上圖：第 4 版的流程。第一階段直接沿用 E08a（只用正常影像訓練 30 epochs）。以對比自動選出 test 的劣化影像，一方面作為 FDA 的外觀來源，一方面由 teacher 產生 pseudo-label。第二階段從 E08a 微調 10 epochs，劣化樣本的比例與難度隨 epoch 逐步增加。

---

## 5. 方法設計

### 5.1 微調的共同設定

| 項目 | 設定 | 理由 |
| --- | --- | --- |
| 初始權重 | E08a fold 0 `best.pt`（EMA 權重），EMA 也從同一組權重開始 | 第一階段「先學正常影像」已經完成，不需重訓 |
| Epochs | 10（4000 步） | E08a 第 25 → 30 epoch 仍增加 0.0025，模型尚未完全收斂，所以需要 F0 對照 |
| 學習率 | 1e-4（E08a 為 3e-4），warmup 0.5 epoch，cosine | 微調時降低學習率，減少對已學內容的破壞 |
| Loss | 與 E08a 相同（CE + 0.5 Lovász）；pseudo-label 的 ignore pixel 不計 | 一次只改一個變因 |
| 其他 | batch 8、512 crop、AMP、fold 0 | 同 E08a |

### 5.2 課程排程

劣化樣本在 batch 中的比例 $r(e)$ 與可用的難度範圍隨 epoch $e$ 增加：

| Epoch（微調） | 劣化比例 $r$ | 可用的劣化影像（依對比由高到低） |
| --- | --- | --- |
| 1–2 | 0 → 0.1 | 對比最高（最輕微）的 1/3 |
| 3–5 | 0.1 → 0.2 | 前 2/3 |
| 6–10 | 0.2 → 上限（E21、E27 為 0.3，E42 為 0.25） | 全部 |

- E21 的合成 severity 同樣由 [1, 2] 擴大到 [1, 5]。
- E42 的上限較低（0.25），因為 pseudo-label 有錯誤，比例過高時錯誤的影響較大。
- 排程以設定檔中的節點列表表示，例如 `[[0, 0.0], [2, 0.1], [5, 0.2], [10, 0.3]]`，epoch 之間線性內插（§7）。

### 5.3 FDA 外觀轉移（E27）

對一張有標註的訓練影像 $x_s$ 與一張隨機抽出的劣化 test 影像 $x_t$：

$$
x_{s \to t} = \mathcal{F}^{-1}\Bigl(\bigl[M_\beta \circ |\mathcal{F}(x_t)| + (1 - M_\beta) \circ |\mathcal{F}(x_s)|\bigr],\ \angle \mathcal{F}(x_s)\Bigr)
$$

- $M_\beta$ 為中心低頻區域（邊長為影像尺寸的 β 倍）的遮罩；β ∈ [0.01, 0.05] 隨機抽樣（FDA 論文使用 0.01–0.09）。
  - **實際使用 β ∈ [0.004, 0.012]**（`configs/v4/e27_fda.yaml`）：800×600 影像在 β ≥ 0.03 時出現色塊，0.004–0.008 即可轉移整體色調（e04_report.md §4）。
- 只換振幅、保留相位，因此影像的結構（物體位置與邊界）不變，標註可以直接沿用；轉移的是整體色調、亮度與低頻的霧感。
- 劣化影像的振幅頻譜預先計算並快取（約 200 張 × 低頻區塊，記憶體很小）。
- 限制：FDA 轉移的是整張影像的低頻外觀，無法重現「越遠越模糊」的深度關係。真實 Fog 的黃昏光線與暗色遠景，主要屬於低頻的色調與亮度，FDA 應能部分重現（第 3 版合成最大的差距正是這部分，e03_report.md §3）。
- 標註不受影響，不會有第 3 版的洩漏問題（轉換只依兩張影像本身）。

### 5.4 Pseudo-label 自我訓練（E42）

**Teacher**：E08a fold 0 + hflip TTA。

- 為了讓 fold 0 的本地驗證不受影響，本地實驗**只用 fold 0 模型當 teacher**。S4 的五折平均雖然較準，但其中 fold 1–4 的模型訓練時看過 fold 0 的影像，用它產生的 pseudo-label 會讓 fold 0 的分數偏高。
- 五折版本（§8.3）也**每個 fold 用自己的 E08a 模型當 teacher**（fold k 的 student 只用 fold k 的 teacher），不用 S4 的五折平均。原因：五折版本要用 OOF 重新調存在性門檻，若 teacher 看過該 fold 的驗證影像，OOF 預測會偏樂觀，調出的門檻也會偏鬆（§16）。

**標註產生**（[CBST](https://arxiv.org/abs/1810.07911) 式的類別門檻）：

1. Teacher 對劣化影像（約 200 張）輸出 softmax 機率 $p$，取 argmax 為預測類別。
2. 對每個類別 $c$，在所有被預測為 $c$ 的 pixel 中，取信心（$\max p$）的第 50 百分位為門檻 $\tau_c$；全域門檻至少 0.6。
3. 信心低於門檻的 pixel 設為 ignore（255），不參與 loss。
4. 再套用 E08a 的存在性過濾，被過濾掉的類別所在的 pixel 也改為 ignore（避免學習誤報）。
5. 統計每張影像保留的 pixel 比例與各類別的 pixel 數，寫入 `pseudo/summary.json`。

**訓練**：pseudo-label 影像與訓練影像使用相同的 crop / flip / 色彩 augmentation；batch 中的比例依 §5.2 的排程。

**風險**：teacher 在 Fog / Dust 上的分數估計只有約 0.50（e03_implementation.md §2.1），pseudo-label 的錯誤會被學進去。對策是類別門檻、ignore 低信心 pixel、較低的劣化比例上限，以及 F0 對照。若 E42 有效，可以用 E42 當新的 teacher 再做一輪（Noisy Student 式）。

### 5.5 不需訓練的對照（低優先）

- **E28 色彩校正 + 去霧**：對劣化清單中的影像（對比低於訓練集第 2 百分位），先以 gray-world 做色彩校正（沙塵的色偏，Jeon et al. 2022），再以 dark channel prior 去霧，然後用 E08a 推論。依影像統計量決定是否處理，不依檔名。
- **E43 TENT / BN 統計量**：以劣化影像更新 BN 統計量或 affine 參數。EfficientNet-B4 使用 BN，適用；但需要以一批影像為單位處理，作法待 E42 結果後再決定。

---

## 6. 程式變更

| 檔案 | 變更 | 對既有實驗的影響 |
| --- | --- | --- |
| `src/data/degradation.py`（新） | `degradation_score(img)`、`select_degraded(root, threshold)`；寫出 `configs/v4/degraded_test.json` | 無 |
| `src/data/fda.py`（新） | `FDADonors`（預先計算劣化影像的振幅頻譜）、`fda_transfer(src, donor_amp, beta)` | 無 |
| `src/data/weather.py` | `WeatherAug` 新增 `method: fda`；比例與 severity 可依 epoch 排程 | 未設定排程時行為不變 |
| 排程的傳遞（規劃時為 `src/data/schedule.py` 的 `EpochSchedule`，**沒有建立**） | 規劃：以 `multiprocessing.Value` 在 DataLoader worker 之間共享目前的 epoch（`persistent_workers=True` 時，主程序修改的屬性不會傳到 worker）。**實作**：改由 sampler 在主程序產生 `(來源, index, 進度 t)`，每個樣本自帶排程位置，不需要共享；內插函式 `interp` 在 `src/data/sampler.py` | 無 |
| `src/data/dataset.py` | `UAVPseudoDataset`（test 影像 + pseudo-label，ignore = 255） | 無 |
| `src/data/sampler.py`（新） | `CurriculumSampler`（規劃時的名稱是 `CurriculumMixSampler`）：每個位置依排程 `share(t)` 決定換成劣化樣本的機率，並從難度範圍 `difficulty(t)` 內抽樣；epoch 長度維持訓練集大小 | 無 |
| `src/engine/pseudo.py`（新） | 產生 pseudo-label（teacher + TTA、類別門檻、存在性過濾、統計） | 無 |
| `src/engine/train.py` | `train.init_from`：從 checkpoint 載入權重（含 EMA），並**檢查 checkpoint 的 fold 與 `split_seed` 與本次訓練相同**，不同時直接報錯（§16）；每個 epoch 開始時呼叫 sampler 的 `set_epoch`；分別記錄訓練影像與 pseudo-label 的 loss | 未設定時行為不變 |
| `main.py` | `select-degraded`、`pseudo-label` 子命令 | 新增 |
| `scripts/package_kaggle.py` | `--extra-dataset`：在 kernel 中掛上另一個私人 dataset（E08a checkpoint、pseudo-label） | 預設不變 |
| `configs/v4/` | `f0_finetune.yaml`、`e21_curriculum_synth.yaml`、`e27_fda.yaml`、`e42_pseudo.yaml` | 無 |

**Kaggle 上的檔案**：E08a fold 0 的 `best.pt`（93 MB）與 pseudo-label（約 200 張 PNG）在本機產生後，上傳為私人 dataset `uav-seg-v4-assets`，訓練 kernel 同時掛上 code、競賽資料與這個 dataset。

**重現性檢查**：所有新設定為空時，E08a 的評估分數不變；`init_from` 載入後、不訓練直接評估，分數應等於 E08a（0.6322）。

---

## 7. 設定檔與命令列

```yaml
# configs/v4/f0_finetune.yaml — control: fine-tune E08a fold 0 for 10 more epochs, no degradation
_base_: ../e08a_effb4_lovasz.yaml
exp_name: v4_f0_finetune
train:
  init_from: /kaggle/input/uav-seg-v4-assets/e08a_fold0_best.pt
  epochs: 10
  lr: 1.0e-4
  warmup_epochs: 0.5

# configs/v4/e27_fda.yaml
_base_: f0_finetune.yaml
exp_name: v4_e27_fda
augment:
  weather:
    method: fda
    donors: configs/v4/degraded_test.json
    beta: [0.01, 0.05]
    p_schedule: [[0, 0.0], [2, 0.1], [5, 0.2], [10, 0.3]]
    difficulty_schedule: [[0, 0.33], [2, 0.33], [5, 0.67], [10, 1.0]]   # share of donors, mild first

# configs/v4/e42_pseudo.yaml
_base_: f0_finetune.yaml
exp_name: v4_e42_pseudo
pseudo:
  dir: /kaggle/input/uav-seg-v4-assets/pseudo_e08a_f0
  share_schedule: [[0, 0.0], [2, 0.1], [5, 0.2], [10, 0.25]]
  difficulty_schedule: [[0, 0.33], [2, 0.33], [5, 0.67], [10, 1.0]]
```

```bash
# 1. 選出劣化影像（只看影像統計量）
python main.py select-degraded --config configs/base.yaml --train-percentile 2 --out configs/v4/degraded_test.json

# 2. 產生 pseudo-label（teacher = E08a fold 0 + hflip）
python main.py pseudo-label --config configs/e08a_effb4_lovasz.yaml \
    --ckpts outputs/kaggle/v2_b3/outputs/e08a_effb4_lovasz/fold0/best.pt --tta hflip \
    --ids configs/v4/degraded_test.json --presence configs/presence/e08a.json --out pseudo/e08a_f0

# 3. 上傳 assets、打包、推送（與 e02 / e03 相同）
python scripts/package_kaggle.py --name v4-c3 --extra-dataset uav-seg-v4-assets \
    --exp configs/v4/f0_finetune.yaml:0:f0 --exp configs/v4/e21_curriculum_synth.yaml:0:e21
```

---

## 8. 實驗設計

### 8.1 判斷指標

| 指標 | 用途 | 限制 |
| --- | --- | --- |
| Fold 0 clean（過濾後） | 不能比 **F0** 下降超過 0.005 | — |
| Adverse-Val（第 2 版合成） | E27、E42 **沒有用這個合成器訓練**，所以是不同來源的檢查；E21 用了同一個合成器，結果會偏高 | 合成影像與真實劣化影像差距大（e03） |
| Test 診斷（§10.2） | 預測在劣化影像上的變化方向 | 沒有標註 |
| **Public（與 S3 只差模型）** | 最終判斷 | 劣化影像約佔 20%，雜訊大 |

對照組改為 **F0**（而不是 E08a）：F0 與各實驗的訓練步數相同，差距才代表劣化資料的效果。

### 8.2 第一輪（fold 0）

| Session | GPU 0 | GPU 1 | 比較 |
| --- | --- | --- | --- |
| C3 | F0 | E21 | 課程式合成 vs 對照；E21 vs E20c（從頭訓練） |
| C4 | E27 | E42 | 真實外觀轉移、pseudo-label vs F0 |

結果出來後，選 1–2 個設定提交（門檻沿用 E08a），與 S3（0.61593）比較。

### 8.3 第二輪（視第一輪結果）

| 條件 | 下一步 |
| --- | --- |
| 有設定的 public 高於 S3 | 對 E08a 的 fold 1–4 做同樣的微調（每個 fold 約 1 小時），五折平均後與 S4（0.63026）比較 |
| E42 有效 | 以 E42 為 teacher 再產生一次 pseudo-label（第二輪自我訓練） |
| E27 與 E42 都有效 | 測試組合 |
| 都沒有比 S3 高 | 以 S4 為最終提交，第 4 版結論寫入報告 |

---

## 9. Kaggle 執行方式與 GPU 預算

| 項目 | 估計 |
| --- | --- |
| 每個微調實驗 | 10 epochs × 約 300 秒 ≈ 50 分鐘，加上快取與推論約 1 小時 |
| C3、C4（兩個實驗同時） | 各約 1.1 小時 |
| 第二輪五折（4 個 fold） | 2 個 session，約 2.2 小時 |
| **合計** | **約 4.5 小時**（本週剩 10.35 小時，10/31 重置為 30 小時） |

微調比從頭訓練便宜很多（第 3 版每個實驗 30 epochs，約 2.5–3.5 小時）。

---

## 10. 評估與輸出物

### 10.1 輸出檔案

| 檔案 | 內容 |
| --- | --- |
| `configs/v4/degraded_test.json` | 劣化影像清單與對比 |
| `pseudo/e08a_f0/*.png`、`summary.json` | pseudo-label 與保留比例、各類別 pixel 數 |
| `outputs/adverse/v4_*.csv` | 各模型的 Adverse-Val |
| `dev/figures/e04/` | 下列圖表（英文標示） |

### 10.2 圖表

| 檔名 | 內容 |
| --- | --- |
| `degraded_selection.png` | 訓練與 test 影像的對比分佈、訓練集第 2 百分位門檻；選出影像的範例 |
| `fda_samples.png` | 同一張訓練影像以不同劣化影像為來源、不同 β 的 FDA 結果，旁邊放來源影像 |
| `pseudo_samples.png` | 劣化影像、teacher 預測、保留的 pseudo-label（ignore 以灰色表示） |
| `pseudo_stats.png` | 各類別的門檻與保留 pixel 數 |
| `curriculum.png` | 劣化比例與難度隨 epoch 的排程 |
| `v4_summary.png` | F0、E21、E27、E42 的 clean / Adverse-Val 比較 |

**Test 診斷**（同 e03 §16.7）：每張預測類別數、下半部判為 sky/bg 的比例、與 S3 的一致率，依「是否在劣化清單中」分組（不依檔名）。

### 10.3 這一版要回答的問題

1. 課程式安排（先正常、後劣化）能否減少第 3 版的 clean 下降？
2. 以真實劣化影像為外觀來源（FDA）是否比手工合成好？
3. Pseudo-label 的真實劣化影像能否改善 public 分數？
4. 改善是否在五折平均（相對 S4）上仍然存在？

---

## 11. 測試

| 測試 | 內容 |
| --- | --- |
| 劣化分數 | 與 `color_stats` 的對比相同；選取結果固定（同一門檻得到同一份清單） |
| FDA | β = 0 時輸出等於輸入；輸出尺寸與 dtype 不變；標註不變 |
| 排程 | `interp` 的節點內插正確（`tests/test_v4.py`）；進度 t 由 sampler 的 key 帶入，不需要測試 worker 間的共享 |
| Pseudo-label | 低於門檻的 pixel 為 255；被存在性過濾刪掉的類別不出現；ignore 不計入 loss |
| Sampler | 每個 epoch 劣化樣本的比例與排程一致（容許 ±1 個樣本）；難度範圍正確 |
| `init_from` | 載入後不訓練直接評估，分數等於來源 checkpoint |
| 既有測試 | 第 3 版的 35 個測試全部通過 |

---

## 12. 提交策略與規則揭露

| 提交 | 內容 | 比較對象 |
| --- | --- | --- |
| S6 / S7 | 第一輪最佳 1–2 個設定（fold 0）+ E08a 門檻 | S3（0.61593）：只差模型 |
| S8 | 第二輪五折平均 + 門檻 | S4（0.63026） |

- 每次提交前先詢問使用者。
- **使用 test 影像的揭露**：報告的實作說明與附錄需寫明：(1) 以影像對比（低於訓練集第 2 百分位）自動選出 201 張 test 影像；(2) 用於 FDA 外觀轉移與模型產生的 pseudo-label；(3) 沒有任何人工標註、人工挑選或依檔名的處理。
- **保留不使用 test 影像的版本**：S4 不使用 test 影像，作為最終提交的備案。

---

## 13. 工作排程

| 日期 | 工作 |
| --- | --- |
| 10/26 | `degradation.py`、`fda.py`、`sampler.py`（含排程的內插）、`init_from`、測試；劣化清單與 FDA 範例圖 |
| 10/26–10/27 | Pseudo-label 產生與檢查（範例圖、各類別統計）；上傳 assets；推送 C3、C4 |
| 10/28 | 第一輪結果、Adverse-Val、test 診斷；選擇提交（先詢問） |
| 10/31 之後 | 第二輪（五折或第二輪自我訓練），視第一輪結果 |
| 11/01–11/08 | `e04_report.md`、`02_experiment_log.md`；決定最終提交 |

---

## 14. 完成標準

- [ ] 測試全部通過（既有 35 個 + 新增）
- [ ] `degraded_test.json`、FDA 範例圖、pseudo-label 範例與統計
- [ ] `init_from` 重現性：載入 E08a 後直接評估為 0.6322
- [ ] F0、E21、E27、E42 完成，與 F0 比較 clean / Adverse-Val / test 診斷
- [ ] 至少一次與 S3 只差模型的提交
- [ ] `dev/e04_report.md`、`02_experiment_log.md` 更新；報告中揭露 test 影像的使用方式

---

## 15. 風險與對策

| 風險 | 影響 | 對策 |
| --- | --- | --- |
| Pseudo-label 錯誤多（teacher 在 Fog / Dust 上約 0.50） | 學到錯誤的標註，劣化影像上反而變差 | 類別門檻、ignore 低信心 pixel、存在性過濾、比例上限 0.25、由輕到重；檢查 `pseudo_samples.png` |
| Pseudo-label 強化 teacher 的系統性錯誤（例如遠景被判為 sky/bg） | 錯誤被固定下來 | 在 `pseudo_stats.png` 檢查 sky/bg 佔比；必要時對 sky/bg 使用更高的門檻 |
| FDA 產生不自然的影像（β 過大時出現格狀紋路） | 訓練資料品質下降 | β 上限 0.05；先目視 `fda_samples.png` |
| 只多訓練 10 epochs 本身就改變分數 | 誤判劣化資料的效果 | 一律以 F0 為對照 |
| Clean 分數下降 | 佔 test 80% 的 seen weather 扣分 | 劣化比例上限 0.25–0.3、低學習率；clean 比 F0 低超過 0.005 視為代價過大 |
| Public 雜訊 | 0.003 以內的差距無法判斷 | 只與 S3 做單一變因的比較；最終以五折版本確認 |
| 劣化清單混入一般影像（21 張） | FDA 的外觀來源較雜 | 影響小；這些影像的對比仍偏低 |

---

## 16. 資料洩漏檢查

逐一檢查第 4 版每個步驟是否會讓標註或驗證資料的資訊進入模型或評估。第 3 版的洩漏是「輸入影像依標註產生」（e03_report.md §4），這一版也一併檢查同類問題。

### 16.1 輸入是否含有標註資訊

| 步驟 | 使用的資料 | 結論 |
| --- | --- | --- |
| 劣化分數與選取 | 影像的像素統計 | 無標註資訊 |
| FDA 外觀轉移 | 訓練影像與 test 影像的 Fourier 振幅／相位 | 不使用 mask；結構（相位）來自訓練影像本身，標註照常沿用 |
| Pseudo-label | teacher 的預測 | test 沒有標註，不涉及 |
| 合成天氣（E21） | 第 2 版合成，只依影像 | 已在第 3 版修正並有測試 |

測試中加入：FDA 輸出與 mask 無關（同一張影像換 mask，輸出相同）。

### 16.2 本地驗證（fold 0）是否會偏樂觀

| 可能的來源 | 情況 | 處理 |
| --- | --- | --- |
| 初始權重 | E08a fold 0 只用 fold 1–4 訓練，沒看過 fold 0 | 無洩漏；`init_from` 檢查 fold 與 `split_seed` 一致，避免載錯 fold 的 checkpoint |
| 微調用的訓練影像 | 與 E08a 相同的 fold 0 切分（`split_seed` 42） | 無洩漏 |
| **Pseudo-label 的 teacher** | 若用 S4 五折平均，其中 fold 1–4 模型看過 fold 0 影像，知識會經由 pseudo-label 傳給 student | **本地實驗只用 fold 0 的 teacher；五折版本每個 fold 用自己的 teacher**（§5.4） |
| 存在性門檻 | E08a 門檻由 fold 1–4 的 OOF 調整，沒用到 fold 0 | 無洩漏 |
| 五折版本的門檻重新調整 | 若 teacher 看過該 fold，OOF 偏樂觀 | 同上，每個 fold 用自己的 teacher |
| Adverse-Val | 由 fold 0 影像合成；E27、E42 沒用這個合成器訓練 | 無洩漏；E21 用同一個合成器，結果偏高（偏差，不是洩漏） |

### 16.3 Test 資訊的使用

| 項目 | 情況 | 處理 |
| --- | --- | --- |
| 使用 test 影像本身（pseudo-label、FDA） | transductive 方法，已確認可以使用；test 沒有標註 | 報告揭露（§12） |
| **劣化門檻的決定** | 若參考「各門檻選到多少 Fog / Dust 區段的影像」來挑門檻，等於用 test 的區段資訊調參數 | 改為只依訓練集的第 2 百分位（§3） |
| 推論 | 所有 test 影像相同處理，不依檔名 | 無 |
| **Public 分數用於選擇模型** | 每次依 public 選擇都會讓選出的模型稍微偏向 public 的 80%；最終分數中 private 佔 20% | 只做少數幾次、單一變因的比較（與 S3、S4）；不依 public 微調超參數 |

### 16.4 結論

- 方法本身沒有讓標註進入輸入（與第 3 版的問題不同）。
- 原計畫中有兩處會讓**本地驗證偏樂觀**或**用到 test 區段資訊**，已修改：(1) 五折版本的 teacher 改為各 fold 自己的模型；(2) 劣化門檻改為只依訓練集決定。
- 剩下的是使用 public 分數選擇模型的影響，以限制提交與比較次數處理。

---

## 17. 追加實驗：訓練長度

第一輪的結果中，唯一在 public 上確認有效的是 F0（多微調 10 epochs，S6 +0.0054；五折 S10 +0.0077）。這一節檢查訓練再長是否仍有增加，屬於第 4 版 F0 結果的延伸，因此放在 e04。

| ID | 設定 | 總訓練量 | 與誰比較 |
| --- | --- | --- | --- |
| F0（已完成） | E08a 30 epochs + 微調 10 epochs（lr 1e-4） | 40 epochs | — |
| **F0-20** | E08a 30 epochs + 微調 **20** epochs（lr 1e-4，cosine 20 epochs） | 50 epochs | F0：微調再延長是否有效 |
| **E08-40ep** | E08a 設定**從頭訓練 40 epochs**（lr 3e-4，cosine 40 epochs） | 40 epochs | F0：同樣 40 epochs，「一次訓練」與「30 + 微調 10」的差別 |

- 兩者都在 fold 0，session C7（每張 T4 一個），比較 fold 0 套用 F0 門檻後的分數；差距小於 seed 雜訊（約 0.005）時視為沒有差別。
- E08-40ep 使用 v2 時建立但未執行的 `configs/e08_effb4_lovasz_40ep.yaml`。
- 判斷：若 F0-20 或 E08-40ep 比 F0 高 0.005 以上，GPU 額度重置（10/31）後再擴展到五個 fold；否則維持 S10。
- 額度：約 3.4 小時（E08-40ep 每個 epoch 約 290 秒）；本週剩 6.79 小時。

**結果（2026-10-26）**：F0-20 過濾後 0.6586、E08-40ep 0.6599（F0 為 0.6516），兩者都超過判斷標準（+0.005）。五折版本留待 10/31 額度重置後執行（詳見 e04_report.md §7.2）。

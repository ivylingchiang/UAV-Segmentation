# e03 實作文件（第 3 版）：Fog / Dust 合成天氣與 Adverse-Val

> 文件建立日期：2026-10-25（結果與結論見 [e03_report.md](e03_report.md)）
> 對應計畫：[00_implementation_plan.md](00_implementation_plan.md) §9.4（天氣合成）、§12.1 / §12.3（Layer 1、Layer 3）、§13.3（E20、E21、E25）
> 前一版：[e02_implementation.md](e02_implementation.md)（架構）、[e02_report.md](e02_report.md)（E08a、S3、S4 結果）
> 資料依據：[01_dataset.md](01_dataset.md) §8（Train 與 Test 的分佈差異）
> 時程：規劃 2026-10-25 ~ 2026-11-07；實際於 2026-10-25 完成 C1、C2 與 S5 後結束（E10、S6 未執行，見 §16.8）

v3 只處理一件事：**test 中訓練集沒有的兩種天氣（Fog 4800–4899、Dust 4900–4999，佔 test 的 20%）**。

前兩版的本地驗證都不含這兩種天氣，因此目前無法在本地量測模型在 Fog / Dust 上的表現；本地與 public 之間 0.025–0.035 的差距推測主要來自這部分（e02_report.md §8 第 6 點）。v3 分成三部分：

1. **建立評估方式**：合成 Fog / Dust 的驗證集（Adverse-Val），並以 test 影像的整體色彩統計校準合成參數。
2. **訓練時加入合成天氣**（E20），以及 clean→adverse 一致性約束（E25）。
3. **以 E08a 為基準比較**，選出 v3 最終設定，補齊 5 個 fold 並提交。

---

## 目錄

1. [目標與範圍](#1-目標與範圍)
2. [現況與前置檢查](#2-現況與前置檢查)
3. [整體流程](#3-整體流程)
4. [程式變更](#4-程式變更)
5. [模組設計](#5-模組設計)
6. [設定檔](#6-設定檔)
7. [命令列介面](#7-命令列介面)
8. [實驗設計](#8-實驗設計)
9. [Kaggle 執行方式與 GPU 預算](#9-kaggle-執行方式與-gpu-預算)
10. [評估與輸出物](#10-評估與輸出物)
11. [測試](#11-測試)
12. [提交策略](#12-提交策略)
13. [工作排程](#13-工作排程)
14. [完成標準](#14-完成標準)
15. [風險與對策](#15-風險與對策)
16. [實際進度與差異](#16-實際進度與差異2026-10-25-更新)

---

## 1. 目標與範圍

### 1.1 目標

| 目標 | 說明 | 依據 |
| --- | --- | --- |
| **G1. 合成天氣函式與校準** | 實作 `synth_fog`、`synth_dust`，合成後的色彩統計（對比、飽和度、Blue − Red）要落在 test Fog / Dust 的範圍 | 01_dataset.md §8：Fog / Dust 對比 0.186 / 0.141，訓練集沒有對比低於約 0.2 的影像 |
| **G2. Adverse-Val** | fold 0 的 800 張驗證影像合成 Fog / Dust（severity 1–5，固定 seed），量測 E08a 的下降幅度 | e02 的 C 線延後，至今沒有量測 |
| **G3. 天氣 augmentation（E20）** | 在 E08a 設定上加入合成天氣訓練，比較兩種合成方法 | 00_implementation_plan.md §12.1 |
| **G4. 一致性約束（E25）** | EMA teacher 看 clean 影像，student 看合成天氣影像，加上 KL loss | 00_implementation_plan.md §12.3 |
| **G5. v3 最終模型與提交** | 最佳設定補齊 5 個 fold，重新調存在性門檻，提交單模型與五折平均 | e02 的 S3 / S4 流程 |

### 1.2 實驗清單

| ID | 內容 | 目的 | 需要訓練 |
| --- | --- | --- | --- |
| **AV0** | E08a（5 個 fold 模型的 fold 0 模型）在 Adverse-Val 上的分數 | v3 的基準；量化 Fog / Dust 造成的下降 | 否 |
| **E40** | E08a + 水平翻轉 TTA | 低成本的推論改善；跟天氣無關，順便量測 | 否 |
| **E20a** | E08a + Albumentations `RandomFog`（不校準） | 現成方法的對照組 | 是 |
| **E20b** | E08a + 校準過的物理模型合成（Fog / Dust，pseudo-depth） | v3 主要方法 | 是 |
| **E25** | E20b + clean→adverse 一致性（EMA teacher，KL） | 讓預測在天氣變化下保持一致 | 是 |
| **E20b-s7** | E20b 換訓練 seed | 判斷 E20b 與 E08a 的差距是否超過雜訊 | 是（視預算） |
| **E10** | 以上最佳設定的 5 個 fold | v3 最終模型，提供 OOF 調門檻 | 是（4 次，fold 0 沿用） |

### 1.3 不在 v3 範圍

| 項目 | 原因 | 預定 |
| --- | --- | --- |
| Pseudo-label、TENT（E42、E43） | 會用到 test 影像；規劃時仍待助教確認（00_implementation_plan.md §12.6），之後已確認可以使用 test 影像（不含人工標註）。v3 先完成只用訓練資料的方法 | 第 4 版（[e04_implementation.md](e04_implementation.md)） |
| Depth Anything 深度圖 | 需要額外模型與前處理；先確認 pseudo-depth 是否足夠 | 視 E20b 結果 |
| Teacher ensemble 蒸餾、SegFormer 等新架構 | 跟天氣是不同問題，混在一起無法判斷效益來源 | 第 4 版之後 |
| 依檔名對 4800–4999 套用不同模型或後處理 | 接近利用 test 的人工判讀（§12.6），不做 | 不做 |

### 1.4 實驗設計原則

沿用 e02 的原則，並增加兩點：

- **一次只改一個變因**：E20a、E20b 都以 E08a fold 0 為對照，E25 以 E20b 為對照。訓練 30 epochs、seed 42、fold 0。
- **每個實驗同時回報三個數字**：fold 0 原始分數、fold 0 套用 E08a 門檻後的分數、Adverse-Val 分數。
- **新增：不能只看自己的合成器。** 用 E20b 的合成器訓練、又用同一個合成器評估，結果會偏樂觀。所以 Adverse-Val 另外保留一組**訓練中沒用過的合成方式**（§5.3 的 Alt 組），並以 public LB 作為最終判斷。
- **新增：clean 分數不能明顯下降。** 合成天氣佔訓練樣本的比例越高，seen weather（佔 test 80%）的分數可能下降。fold 0 過濾後的分數下降超過 0.005 視為代價過大。

---

## 2. 現況與前置檢查

### 2.1 Fog / Dust 對分數的影響（粗估）

S3 的本地分數（fold 0，E08a + 門檻）為 0.6442，public 為 0.61593。若假設 public 中 seen weather 部分的分數與本地相同，且 Fog / Dust 佔 20%：

$$
0.8 \times 0.6442 + 0.2 \times x = 0.6159 \;\Rightarrow\; x \approx 0.50
$$

也就是 Fog / Dust 的分數可能只有約 0.50，比 seen weather 低約 0.14。這只是粗估：fold 0 與 test seen 部分的難度不一定相同，public 也只包含約 80% 的 test。若 Fog / Dust 能提高到與 seen weather 相同，public 的增加上限約為 0.2 × 0.14 ≈ 0.03。

### 2.2 Test 中 Fog / Dust 的外觀（以下為整體觀察，只用於設計合成參數）

觀察 4800–4999 的影像（01_dataset.md 的 `test_samples.png`）：

| | Fog（4800–4899） | Dust（4900–4999） |
| --- | --- | --- |
| 天空 | 橘粉色，像黃昏 | 米色／粉褐色，與遠景融成一片 |
| 地面與近景 | 整體偏藍綠，近處物體仍清楚，飽和度保留 | 近處清楚，遠處逐漸被遮住 |
| 霧的分佈 | 中等濃度，隨距離增加 | 很濃，隨距離快速增加，遠景幾乎看不到 |
| 其他 | 常有體積光（god rays） | 局部濃淡不均 |

兩者都是**隨距離增加的遮蔽**，這符合 atmospheric scattering model（00_implementation_plan.md §9.4）。不同的是 Fog 除了霧之外，還有**整體色調的改變**（天空變橘、地面偏藍綠）。

### 2.3 大氣光估計

以 dark channel prior 的做法（每張影像 dark channel 最高的 0.1% pixel 的平均顏色，取中位數）估計大氣光 $A$：

| 區段 | 上方 150 列平均 RGB | 下方 150 列平均 RGB | 估計的大氣光 $A$ |
| --- | --- | --- | --- |
| Train Normal | (0.642, 0.615, 0.506) | (0.363, 0.401, 0.340) | (0.988, 0.970, 0.924) |
| Test Fog | (0.380, 0.360, 0.391) | (0.466, 0.484, 0.468) | (0.798, 0.788, 0.779) |
| Test Dust | (0.540, 0.465, 0.415) | (0.416, 0.382, 0.335) | (0.796, 0.732, 0.675) |

Fog 影像的上方比下方暗，跟一般影像相反，表示 Fog 不只是加霧，整體亮度分佈也改變了（天空較暗、偏橘）。

### 2.4 合成原型的初步結果

用最簡單的版本測試：深度由 mask 推得（sky/bg = 最遠，其餘依列位置由下往上增加），$I = J t + A (1 - t)$，$t = e^{-\beta d}$。隨機取 80 張訓練影像，計算合成後的色彩統計中位數（與 01_dataset.md §8 相同的計算方式）：

| 設定 | Contrast | Saturation | Blue − Red |
| --- | --- | --- | --- |
| 原始影像 | 0.313 | 0.352 | −0.098 |
| Dust，$A$ = (0.80, 0.72, 0.64)，β = 1.5 | 0.164 | 0.201 | −0.125 |
| Dust，同上，β = 2.0 | 0.142 | 0.196 | −0.130 |
| Fog，灰藍色 $A$ = (0.75, 0.76, 0.80)，β = 1.0 | 0.190 | 0.099 | −0.026 |
| Fog，同上，β = 1.5 | 0.159 | 0.072 | −0.003 |
| **目標：Test Dust** | 0.13–0.16 | 0.20–0.26 | −0.12 ~ −0.09 |
| **目標：Test Fog** | 0.16–0.21 | 0.24–0.30 | +0.04 ~ +0.08 |

- **Dust**：β 約 2.0 時對比符合；飽和度略低、偏紅略多，把 $A$ 換成 §2.3 的估計值（紅色較少）應可修正。這個簡單模型大致可用。
- **Fog**：對比可以對上，但**飽和度只剩 0.07–0.10（目標約 0.27），色偏也不夠藍**。灰色的霧會把顏色洗掉，而真實的 Fog 保留了飽和度。所以 Fog 需要額外的**色調轉換**（§5.1），不能只加霧。

---

## 3. 整體流程

```mermaid
flowchart LR
    subgraph Calib["1. Calibration (CPU, local)"]
        T["Test Fog/Dust<br/>global color stats"] --> CAL["Fit synth params<br/>(contrast, saturation, blue-red)"]
        TR["Train images + masks"] --> CAL
    end
    subgraph Eval["2. Adverse-Val (no training)"]
        CAL --> AV["Fold 0 val x Fog/Dust<br/>severity 1-5, fixed seed"]
        AV --> AV0["AV0: E08a drop per severity"]
    end
    subgraph Train["3. Training (Kaggle)"]
        CAL --> E20["E20a / E20b<br/>weather augmentation"]
        E20 --> E25["E25: + clean-to-adverse<br/>consistency (EMA teacher)"]
    end
    AV0 & E20 & E25 --> SEL["Select by: fold 0 filtered score,<br/>Adverse-Val, Adverse-Val-Alt"]
    SEL --> F5["E10: 5 folds, refit thresholds"]
    F5 --> SUB["S5 single model, S6 5-fold ensemble"]
```

> 上圖：v3 的流程。先在本機用 test 的整體色彩統計校準合成參數（只用統計量，不涉及任何標註），再產生 Adverse-Val 量測 E08a 的基準。訓練實驗在 Kaggle 上執行，以 clean 分數、Adverse-Val 與不同合成方式的 Adverse-Val-Alt 共同決定最終設定，最後補齊 5 個 fold 並提交。

---

## 4. 程式變更

> §4–§13 為實作前的規劃。實際實作與規劃不同的地方列於 §16.5，最重要的是：**深度與天空區域改為只由影像估計，合成完全不使用 mask**（§16.6）。以下描述中「由 mask 推得深度」的部分只適用於已停用的第 1 版合成。

| 檔案 | 變更 | 對 E01 / E08a 重現性的影響 |
| --- | --- | --- |
| `src/data/weather.py`（新） | `pseudo_depth`、`synth_fog`、`synth_dust`、`synth_alt`、`color_stats`、`WeatherAug` | 無（只有設定 `augment.weather` 時才使用） |
| `src/data/dataset.py` | 訓練時在幾何 augmentation **之前**套用天氣合成（需要完整的 mask 來計算深度）；E25 另外回傳同一個 crop 的 clean 版本 | `augment.weather: null` 時行為不變 |
| `src/data/transforms.py` | 移除 `weather` 的 `NotImplementedError`；E25 用 `additional_targets={"clean": "image"}` 讓 clean / adverse 共用同一組幾何參數 | 同上 |
| `src/engine/train.py` | E25：EMA 模型對 clean 影像前向（不計梯度），student 對 adverse 影像，加上 KL loss；λ 在前 3 個 epoch 線性增加 | `loss.consistency: 0` 時不變 |
| `src/losses/seg_losses.py` | `ConsistencyKL(T)` | 無 |
| `src/engine/evaluate.py` | `evaluate(..., weather=("fog", 3))`：驗證影像以固定 seed（依影像 index）合成後再評估 | 預設 `None`，不變 |
| `src/engine/predict.py` | `tta=["hflip"]`：平均原圖與水平翻轉的 softmax | 預設不開 |
| `main.py` | `eval --weather fog:3`、`adverse-val`（一次跑完所有 severity 並輸出表格）、`predict/ensemble --tta hflip` | 新增子命令，既有命令不變 |
| `src/analysis/weather_calib.py`（新） | 合成 vs test 的色彩統計圖、合成範例圖 | 無 |
| `src/analysis/test_proxy.py`（規劃，**沒有建立**；§16.5） | 不需要標註的 test 診斷統計（§10.3） | 無 |
| `configs/` | `e20a_albu_fog.yaml`、`e20b_weather.yaml`、`e25_weather_consist.yaml`、`configs/weather/calib.json` | 無 |

**重現性檢查**：改完後以 E08a 的 `best.pt` 重新評估 fold 0，分數要與 e02 相同（0.6322，MPS fp32）。

---

## 5. 模組設計

### 5.1 `src/data/weather.py`：合成函式

所有函式的輸入都是 float32 RGB、值域 [0, 1]、800×600 的完整影像，加上對應的 mask；輸出同尺寸影像，**mask 不變**。

**Pseudo-depth**（零成本，訓練與 Adverse-Val 都有 mask 可用）：

```python
def pseudo_depth(mask, gamma=1.5, near=0.2):
    """Normalized depth in [0, 1] (1 = far). Sky/bg (class 0) is at infinity;
    other pixels get farther toward the top of the frame. Smoothed so that haze
    does not trace the label boundaries."""
    h = mask.shape[0]
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]          # 0 = top
    d = np.broadcast_to(near + (1 - near) * (1 - y) ** gamma, mask.shape).copy()
    d[mask == 0] = 1.0
    return cv2.GaussianBlur(d, (0, 0), 5)
```

UAV 影像有不同的俯角，以列位置估深度只是近似；§15 列出這個假設的風險。

**Dust**：

$$
I = J\,t + A\,(1 - t),\qquad t = \exp\bigl(-\beta\, d\,(1 + 0.15\,n)\bigr)
$$

- $A$：以 §2.3 的估計值 (0.80, 0.73, 0.68) 為中心，每個 channel 加 ±0.04 的隨機擾動。
- $n$：低頻雜訊（在 1/8 解析度產生高斯雜訊、模糊後放大），讓濃度不均勻。
- 輕微 blur（σ = 0.3–0.8）。
- severity 1–5 對應 β ∈ {1.0, 1.5, 2.0, 2.5, 3.0}；**severity 3 的統計量對準 test Dust 的中位數**。

**Fog**：在 haze 之外加兩個步驟。

1. **色調轉換**：非天空區域乘上偏藍綠的 channel 增益（例如 R × 0.85、B × 1.05），天空區域（class 0）與一個上暗下亮的橘粉色垂直漸層混合。
2. **Haze**：$A$ 取偏藍灰色，β 比 Dust 小（severity 3 約 1.0）。
3. **體積光**（機率 0.5）：在天空區域隨機選一個光源點，產生放射狀、低頻的亮帶，以加法疊加，強度 0.05–0.15。

色調增益、漸層顏色與 β 是**待校準參數**，存在 `configs/weather/calib.json`。

**校準方式**（`src/analysis/weather_calib.py`）：

1. 從訓練集隨機取 200 張（固定 seed），以 severity 3 合成。
2. 計算 Contrast、Saturation、Blue − Red 的中位數，與 test Fog / Dust 的中位數比較。
3. 以小範圍的格點搜尋調整參數，目標是三個統計量都落在 01_dataset.md §8 的範圍內。
4. 校準只使用 test 影像的**整體色彩統計**，與 01_dataset.md §8 已經算好的數字相同，不涉及任何 pixel 層級的資訊或標註；報告中會說明這一點。

### 5.2 `WeatherAug`：訓練時的使用方式

```python
class WeatherAug:
    """Applied to the full-resolution image before the albumentations pipeline,
    because pseudo-depth needs the whole frame (crops lose the sky/horizon context).
    (Plan: depth from the mask. Implemented: depth from the image only, see §16.6.)"""
    def __init__(self, cfg):          # cfg = augment.weather
        self.p, self.kinds, self.sev = cfg.p, cfg.kinds, cfg.severity
        self.method = cfg.method      # "physics" (E20b) or "albu" (E20a)
    def __call__(self, image, mask, rng):
        if rng.random() >= self.p:
            return image, False
        kind = rng.choice(self.kinds)
        s = rng.uniform(*self.sev)    # continuous severity, e.g. [1, 5]
        ...
        return out, True
```

- **p = 0.3**，Fog / Dust 各半。Test 中 Fog / Dust 佔 20%；p 略高於此，但不讓合成影像成為多數，以免影響 clean 分數。
- severity 在 [1, 5] 間連續均勻抽樣。
- **E20a** 使用 Albumentations `RandomFog(fog_coef_range=(0.3, 0.8), alpha_coef=0.1)` 再加上隨機色偏，作為不校準的對照。
- 每個 DataLoader worker 用自己的 `np.random.Generator`（以 `worker_info.seed` 初始化），確保可以重現。
- CPU 成本：Kaggle 每個實驗只有 2 個 worker。低頻雜訊在 1/8 解析度計算；預估每張 10–20 ms，實作後量測，若成為瓶頸則改為在 crop 後的 512×512 上合成（深度圖仍用完整 mask 計算後再一起裁切）。

### 5.3 Adverse-Val

| 組別 | 合成方式 | 用途 |
| --- | --- | --- |
| **Adverse-Val-Fog s1–s5** | §5.1 的 Fog，severity 1–5 | 主要指標用 s3；s1–s5 畫曲線 |
| **Adverse-Val-Dust s1–s5** | §5.1 的 Dust，severity 1–5 | 同上 |
| **Adverse-Val-Alt** | 訓練中**沒用過**的合成方式：均勻（不依深度）的對比降低 + 色偏，對比調到 0.14–0.19 | 檢查模型是否只學會辨認自己的合成器 |

- 影像：fold 0 的 800 張驗證影像。
- seed：每張影像以 `hash(index, kind, severity)` 決定隨機數，任何模型、任何時間的 Adverse-Val 都完全相同。
- **主要指標**：`AV = (Fog s3 + Dust s3) / 2`，加上存在性過濾（E08a 門檻）前後兩個數字。
- 評估時間：E08a 在本機 MPS 評估 800 張約需數分鐘；11 組（clean + 5 + 5）在本機可以完成，Alt 組另計。如果太慢，改在 Kaggle 上跟訓練一起跑。

### 5.4 E25：clean→adverse 一致性

```python
# inside the training step, only when loss.consistency > 0
with torch.no_grad():
    t_logits = ema.module(clean)["logits"]          # teacher sees the clean crop
s_out = model(adverse)                              # student sees the weather crop
loss = seg_loss(s_out, mask) + lam(epoch) * consistency_kl(s_out["logits"], t_logits, T=1.0)
```

- Teacher 是 student 的 EMA（不需要額外的預訓練模型）。EMA 在訓練初期與 student 差不多，所以 λ 在前 3 個 epoch 從 0 線性增加到 1。
- 只在**有套用天氣的樣本**上計算 KL；clean 樣本的 KL 為 0（teacher 與 student 看到同一張影像，計算也沒有意義）。
- 溫度 T = 1：01_dataset.md §9.2 顯示平滑過的預測會大幅降低分數，不希望 student 學到更平滑的輸出（00_implementation_plan.md §0.1 第 9 點）。
- 額外成本：每個 batch 多一次不計梯度的前向，預估每個 epoch 增加 25–35% 時間。

### 5.5 E40：水平翻轉 TTA

`predict` / `ensemble` / `evaluate` 加上 `tta` 參數，對原圖與水平翻轉後的影像各前向一次，翻轉回來後平均 softmax，再交給存在性過濾（與 S4 相同，以 log(平均機率) 作為 logits）。存在性門檻是在沒有 TTA 的機率上調的，TTA 後的機率較平滑，所以要同時回報「沿用門檻」與「用 TTA 後的 OOF 重新調門檻」兩種結果；後者需要 fold 1–4 的 TTA OOF，等 E10 時一起處理。

---

## 6. 設定檔

```yaml
# configs/base.yaml 中 augment.weather 的格式（null = 不使用）
augment:
  weather:
    p: 0.3
    kinds: [fog, dust]
    severity: [1, 5]
    method: physics              # physics (E20b) | albu (E20a)
    calib: configs/weather/calib.json
loss:
  consistency: 0.0               # E25: weight of clean-to-adverse KL
  consistency_t: 1.0
  consistency_warmup_epochs: 3
```

```yaml
# e20a_albu_fog.yaml
_base_: e08a_effb4_lovasz.yaml
exp_name: e20a_albu_fog
augment:
  weather: {p: 0.3, kinds: [fog, dust], severity: [1, 5], method: albu}

# e20b_weather.yaml
_base_: e08a_effb4_lovasz.yaml
exp_name: e20b_weather
augment:
  weather: {p: 0.3, kinds: [fog, dust], severity: [1, 5], method: physics,
            calib: configs/weather/calib.json}

# e25_weather_consist.yaml
_base_: e20b_weather.yaml
exp_name: e25_weather_consist
loss:
  consistency: 1.0
```

E10 的設定檔等 E20 / E25 結果出來後再建立，內容是被選中的設定加上不同 fold。

---

## 7. 命令列介面

```bash
# 校準：輸出 calib.json、合成 vs test 的統計圖與範例圖
python src/analysis/weather_calib.py --data datasets/UAV_dataset --out configs/weather/calib.json \
       --fig dev/figures/e03

# Adverse-Val：一個模型在 clean + Fog s1-s5 + Dust s1-s5 + Alt 上的分數（含過濾前後）
python main.py adverse-val --config configs/e08a_effb4_lovasz.yaml --ckpt <fold0 best.pt> \
       --presence configs/presence/e08a.json --out outputs/adverse/e08a.csv

# 單一條件評估
python main.py eval --config ... --ckpt ... --weather dust:3   # 規劃時的寫法；實作為 adverse-val --conditions dust:3（§16.5）

# TTA
python main.py ensemble --config ... --ckpts ... --out ... --presence ... --tta hflip

# Kaggle 打包（與 e02 相同）
python scripts/package_kaggle.py --name v3-c1 \
       --exp configs/e20a_albu_fog.yaml:0:e20a --exp configs/e20b_weather.yaml:0:e20b
```

---

## 8. 實驗設計

### 8.1 第一階段：評估（不需要訓練）

| 步驟 | 內容 | 產出 |
| --- | --- | --- |
| 1 | 校準合成參數（§5.1） | `calib.json`、`weather_calibration.png` |
| 2 | AV0：E08a fold 0 模型在 Adverse-Val 上的分數 | E08a 在 Fog / Dust s1–s5 的分數曲線 |
| 3 | AV0 的 sanity check：Adverse-Val s3 的分數是否接近 §2.1 粗估的約 0.50 | 判斷合成的難度是否合理（只是參考，粗估本身的誤差很大） |
| 4 | E40：hflip TTA 在 fold 0 與 Adverse-Val 上的效果 | 決定 S5 / S6 是否使用 TTA |

如果 AV0 的 s3 分數遠高於 0.50（例如 0.62 以上），表示合成的天氣比真實的容易，要回頭提高 severity 或修改 Fog 的色調轉換，再開始訓練實驗。

### 8.2 第二階段：訓練實驗（fold 0，30 epochs）

| ID | 對照 | 判斷方式 |
| --- | --- | --- |
| E20a | E08a | 現成方法是否就有效 |
| E20b | E08a、E20a | 校準過的合成是否比現成方法好 |
| E25 | E20b | 一致性約束在 E20b 之外是否有額外效果 |
| E20b-s7 | E20b | E20b 換 seed 的差距（只在 E20b 與 E08a 差距接近雜訊時才跑） |

**判斷標準**（以 E08a fold 0 為基準）：

| 指標 | 「有效」的條件 |
| --- | --- |
| Adverse-Val（s3，過濾後） | 增加至少 0.02 |
| Adverse-Val-Alt | 也增加（方向一致即可）；如果只有自己的合成器變好，視為過度擬合合成器 |
| fold 0 clean（過濾後） | 下降不超過 0.005（e02 的 seed 雜訊約 0.005） |

只要 clean 分數下降不超過 0.005，就以 Adverse-Val 決定；若兩個方法差距小於 0.01，選較簡單的那個（E20b 優先於 E25）。

### 8.3 第三階段：E10 與提交

選定設定後訓練 fold 1–4，用 OOF 重新調存在性門檻（訓練中加入天氣後，模型在 clean 影像上的信心可能改變，所以不沿用 E08a 的門檻）。OOF 只用 clean 影像調門檻；另外檢查同一組門檻在 Adverse-Val 上的效果，如果過濾在 Adverse-Val 上明顯造成扣分（例如合成霧的影像被刪掉太多類別），再考慮分別檢查 Fog / Dust 的漏報情形。

---

## 9. Kaggle 執行方式與 GPU 預算

沿用 e02 的方式：一個 session 兩張 T4，各跑一個實驗，共用 memmap 快取。E08a 設定每個 epoch 約 300–319 秒（兩個實驗同時跑），30 epochs 約 2.6 小時。

| Session | GPU 0 | GPU 1 | 估計時間 | 週次 |
| --- | --- | --- | --- | --- |
| C1 | E20a | E20b | 約 2.8 小時（天氣合成在 CPU 上增加的時間待量測） | 10/25 週（剩 16.5 小時） |
| C2 | E25 | E20b-s7 或保留 | 約 3.5 小時（E25 每個 epoch 多一次前向） | 同上 |
| C3 | E10 fold 1 | E10 fold 2 | 2.8–3.5 小時 | 10/31 重置後 |
| C4 | E10 fold 3 | E10 fold 4 | 2.8–3.5 小時 | 同上 |
| **合計** | | | **約 12–13 小時** | |

- Kaggle 同時最多 2 個 GPU session，C1 與 C2 可以同時執行；但 C2 的 E25 需要 E20b 的合成器正常運作，所以 C2 在 C1 開始執行、確認前幾個 epoch 正常之後再推送。
- 第一個 epoch 結束後檢查每個 epoch 的時間；如果天氣合成讓速度下降超過 20%，停止並改為在 crop 後合成（§5.2）。

---

## 10. 評估與輸出物

### 10.1 `metrics.csv` 新增欄位

訓練中的驗證仍只用 clean fold 0（不增加訓練時間）。Adverse-Val 在訓練結束後由 `adverse-val` 子命令計算，寫入 `adverse.csv`：

| 欄位 | 說明 |
| --- | --- |
| `condition` | clean / fog / dust / alt |
| `severity` | 1–5（clean 與 alt 為空） |
| `official`、`official_filtered` | 過濾前後的官方分數 |
| `fp_per_img`、`fn_per_img` | 每張影像的誤報 / 漏報類別數 |
| `iou_<class>` | 各類別 IoU |

### 10.2 要產生的圖（`dev/figures/e03/`，英文標示）

| 檔名 | 內容 |
| --- | --- |
| `weather_calibration.png` | 合成影像與 test Fog / Dust 的色彩統計 box plot（Contrast、Saturation、Blue − Red） |
| `weather_samples.png` | 同一張訓練影像在 Fog / Dust severity 1–5 下的樣子，旁邊放 test 的真實影像作比較 |
| `adverse_curve.png` | 各模型的分數 vs severity（Fog、Dust 兩張子圖） |
| `adverse_per_class.png` | E08a 在 Fog / Dust s3 上各類 IoU 的下降 |
| `adverse_confusion.png` | 合成霧中被誤判的類別流向（例如遠景 → sky/bg） |
| `v3_summary.png` | E08a、E20a、E20b、E25 的 clean / Adverse-Val / Alt 比較 |
| `test_proxy.png` | §10.3 的診斷統計 |

### 10.3 Test 上不需要標註的診斷

Test 沒有標註，但可以比較同一個模型在 test 各區段上的預測統計，作為輔助參考：

- 每張影像預測的類別數。
- 每個 pixel 最大機率的平均（信心）。
- sky/bg 佔影像下半部的比例（e01 觀察到被霧遮住的區域常被判成 sky/bg）。
- 不同模型（例如 E08a vs E20b）預測的 pixel 一致率。

依檔名分組**只用於分析**，推論時不使用任何天氣資訊（00_implementation_plan.md §12.6）。這些統計不是分數，只能看出預測是否往合理的方向改變（例如 Fog 區段的 sky/bg 比例下降、類別數接近 seen 區段）。

### 10.4 這一版要回答的問題

1. E08a 在合成 Fog / Dust 上掉多少？哪些類別掉最多？
2. 合成的難度與真實 Fog / Dust 是否大致相當（Adverse-Val 與 §2.1 粗估的比較）？
3. 天氣 augmentation 能拿回多少？clean 分數的代價是多少？
4. 校準過的合成是否比現成的 `RandomFog` 好？
5. 一致性約束是否有額外效果？
6. Adverse-Val 的改善是否反映在 public 分數上？

---

## 11. 測試

新增 `tests/test_weather.py`：

| 測試 | 內容 |
| --- | --- |
| 形狀與值域 | 輸出與輸入同尺寸、dtype float32、值域 [0, 1] |
| mask 不變 | 合成前後 mask 完全相同 |
| 可重現 | 相同 seed 產生相同影像；Adverse-Val 對同一個 index 永遠相同 |
| 單調性 | severity 越高，合成影像的對比越低 |
| 深度 | `pseudo_depth` 中 sky/bg 的深度為 1、值域 [0, 1] |
| 關閉時不變 | `augment.weather: null` 時 dataset 輸出與 e02 相同 |
| 一致性 loss | teacher 與 student logits 相同時 KL 為 0；clean 樣本不計入 |
| TTA | 左右對稱的輸入，hflip TTA 的結果與不用 TTA 相同 |

另外保留 e02 的 26 個測試，全部要通過。

---

## 12. 提交策略

| 提交 | 內容 | 目的 |
| --- | --- | --- |
| **S5** | v3 最佳單模型（fold 0）+ E08a 門檻 | 與 S3 只差模型；clean 部分的變化可由本地分數估計，public 的其餘變化主要來自 Fog / Dust |
| **S6** | E10 五個 fold 的 softmax 平均 + E10 自己的門檻（+ hflip TTA，若 E40 有效） | v3 最終提交候選，與 S4 比較 |

**用 public 分數估計 Fog / Dust 的變化**：

$$
\Delta_{\text{Fog/Dust}} \approx \frac{\Delta_{\text{public}} - 0.8\,\Delta_{\text{local}}}{0.2}
$$

例如 S5 相對 S3，本地（clean）下降 0.003、public 增加 0.010，則 Fog / Dust 約增加 0.06。這個估計誤差很大：public 只有約 800 張，其中 Fog / Dust 約 160 張，而且除以 0.2 會把雜訊放大 5 倍，所以只用來看方向。

v3 的方法全部只使用訓練資料（test 影像只用於 §5.1 的整體色彩統計），因此 S5、S6 都屬於 00_implementation_plan.md §12.6 所說「不使用 test 影像的版本」。

提交前先詢問使用者（沿用 e02 的做法）。

---

## 13. 工作排程

| 日期 | 工作 |
| --- | --- |
| 10/25 | `weather.py`、校準腳本、測試；產出 `calib.json` 與校準圖 |
| 10/26 | Adverse-Val 子命令；AV0（E08a 基準）、E40；必要時回頭調整合成難度 |
| 10/26–10/27 | 推送 C1（E20a、E20b）；E25 程式完成後推送 C2 |
| 10/28–10/29 | C1、C2 結果的 Adverse-Val 評估；選定 v3 設定；提交 S5（先詢問） |
| 10/31 | GPU 額度重置；推送 C3、C4（E10 fold 1–4） |
| 11/01–11/02 | 調 E10 門檻、fold 0 精確驗證；S6（先詢問） |
| 11/03–11/07 | `e03_report.md`、更新 02_experiment_log.md；預留給重跑或第 4 版準備 |

---

## 14. 完成標準

- [x] `pytest -q` 全部通過（35 個）
- [x] E08a 在 fold 0 重新評估的分數與 e02 相同（重現性）
- [x] `calib.json` 產生（Fog 三項接近；Dust 的 Saturation 與 Blue − Red 略偏離範圍，§16.2）
- [x] AV0：E08a 在 Adverse-Val 上的分數曲線
- [x] E20a、E20b、E20c、E25 完成，並整理成 clean / Adverse-Val / Alt 的比較表
- [ ] E10 五個 fold：**未執行**（S5 的 public 分數低於 S3，不支持繼續投入）
- [x] S5 提交（public 0.61272）；S6 未執行
- [x] `dev/e03_report.md`、`02_experiment_log.md` 更新

---

## 15. 風險與對策

| 風險 | 影響 | 對策 |
| --- | --- | --- |
| 合成的 Fog 與真實的差很多（色調、體積光難以模擬） | Adverse-Val 無法代表真實 Fog，訓練效益有限 | 以 Adverse-Val-Alt 與 public 交叉檢查；Fog 的色調轉換參數做隨機化，涵蓋範圍比校準值寬 |
| Pseudo-depth 不準（俯角大的影像，畫面上方不一定是遠處） | 霧的分佈不自然，例如近處的屋頂被霧遮住 | 先目視檢查 `weather_samples.png`；問題明顯時改用 Depth Anything 深度圖（§1.3） |
| 模型只學會辨認合成器 | Adverse-Val 提高，但真實 Fog / Dust 沒有改善 | Alt 組、§10.3 的 test 診斷、S5 的 public 分數 |
| clean 分數下降 | seen weather 佔 test 80%，小幅下降就可能抵消 Fog / Dust 的改善 | §8.2 的 0.005 標準；必要時把 p 從 0.3 降到 0.2 |
| 天氣合成拖慢資料讀取 | Kaggle 每個實驗只有 2 個 CPU worker | 先量測；改在 crop 後合成，或預先合成一批影像存進快取 |
| E25 記憶體不足 | EfficientNet-B4、batch 8、多一次前向 | teacher 前向不計梯度，記憶體增加有限；若不足則 batch 6、學習率等比例調整並註明 |
| 存在性門檻不適用於 Fog / Dust | 霧中的小類別信心較低，可能被過濾掉 | §8.3 在 Adverse-Val 上檢查過濾前後的漏報數 |
| Public 分數的雜訊 | 用 public 估計 Fog / Dust 變化的誤差很大 | 只看方向，不以單次提交的小差距下結論 |

---

## 16. 實際進度與差異（2026-10-25 更新）

### 16.1 進度

| 項目 | 狀態 | 結果 |
| --- | --- | --- |
| `weather.py`、校準腳本、`adverse.py`、hflip TTA、E25 訓練迴圈 | 完成 | 測試 35 個全部通過（e02 的 26 個 + `test_weather.py` 9 個） |
| 重現性檢查 | 完成 | E08a fold 0 重新評估 0.6322 / 過濾後 0.6442，與 e02 相同 |
| 合成天氣第 1 版（深度與天空取自 mask） | **發現標註洩漏，已停用**（§16.6） | — |
| 合成天氣第 2 版（深度與天空只由影像估計）與校準 | 完成 | §16.2 |
| C1（E20a、E20b，用第 1 版合成訓練） | 完成（session `uav-seg-v3-c1`，約 3.5 小時額度） | §16.3 |
| Adverse-Val（第 2 版）：E08a、E20a、E20b | 完成 | §16.3 |
| E40（hflip TTA） | 完成（第 1 版 Adverse-Val 上） | §16.4 |
| C2（E20c、E25，用第 2 版合成訓練） | 完成（session `uav-seg-v3-c2`，約 2.6 小時額度） | §16.3；本週 GPU 剩 10.35 小時 |
| S5（E20c fold 0 + E08a 門檻） | 已提交 | **Public 0.61272**（S3 為 0.61593）；§16.8 |
| E10、S6 | 未執行 | S5 的 public 分數低於 S3，不支持繼續投入（§16.8） |

### 16.2 校準結果（第 2 版合成，severity 3，訓練集隨機 200 張的中位數）

| | Contrast | Saturation | Blue − Red |
| --- | --- | --- | --- |
| 合成 Fog | 0.203 | 0.255 | +0.055 |
| Test Fog | 0.186 | 0.268 | +0.061 |
| 合成 Dust | 0.156 | 0.209 | −0.124 |
| Test Dust | 0.141 | 0.234 | −0.099 |

![Weather calibration](figures/e03/weather_calibration.png)

> 上圖：訓練影像、合成 Fog / Dust（severity 3）與 test Fog / Dust 的色彩統計分佈。中位數大致對齊；合成影像的分佈範圍比 test 寬，因為原始訓練影像本身包含四種天氣與各種場景。

![Weather samples](figures/e03/weather_samples.png)

> 上圖：同一張訓練影像在 severity 1、3、5 下的合成結果，最右欄是 test 的真實影像（只用於目視比較）。合成 Dust 的米褐色調與隨距離增加的遮蔽和真實影像接近。合成 Fog 的色調方向一致，但整體比真實影像亮（真實 Fog 接近黃昏光線）；天空的重新上色依影像估計的天空區域，在樹梢周圍留下輕微的光暈。

校準過程中的修正：

- **飽和度增益改在加霧之前套用。** 原本加在霧化之後，會連霧的顏色一起增加飽和度，使 Dust 變成粉紅色。
- **Dust 的大氣光色相固定**，不再搜尋藍色分量。只追 Blue − Red 時，搜尋結果會讓霧變成粉紅色；固定色相後 Blue − Red 略偏離目標（−0.124 vs −0.099），但外觀較接近。
- **Fog 的飽和度增益上限為 1.6。** 更大的增益能讓統計量更接近，但地面會變成不自然的青色。
- **參數搜尋改在原解析度進行。** 在半解析度上找到的參數換回原解析度時，Blue − Red 會偏移約 0.013。

### 16.3 Adverse-Val（第 2 版，過濾後分數，E08a 門檻）

| 模型 | Clean | Fog s3 | Dust s3 | **AV**（Fog s3 與 Dust s3 平均） | Alt Fog / Alt Dust |
| --- | --- | --- | --- | --- | --- |
| E08a | 0.6442 | 0.5627 | 0.5749 | 0.5688 | 0.6292 / 0.6246 |
| E20a（RandomFog） | 0.6261（−0.018） | 0.5850 | 0.5764 | 0.5807（+0.012） | 0.6152 / 0.6124 |
| E20b（第 1 版合成訓練） | 0.6356（−0.009） | 0.6136 | 0.6163 | 0.6149（+0.046） | 0.6242 / 0.6266 |
| E20c（第 2 版合成訓練） | 0.6382（−0.006） | 0.6271 | 0.6220 | 0.6246（+0.056） | 0.6271 / 0.6288 |
| E25（E20c + 一致性） | 0.6171（−0.027） | 0.6101 | 0.6049 | 0.6075（+0.039） | 0.6059 / 0.6089 |

![Adverse curve](figures/e03/adverse_curve.png)

> 上圖：各模型的過濾後分數隨合成天氣 severity 的變化（虛線為各模型的 clean 分數，x 為 Alt 合成方式）。加入合成天氣訓練的模型在所有 severity 上都高於 E08a，差距隨 severity 增加；Dust s5 時 E20c 比 E08a 高 0.110（0.597 vs 0.487）。

![Adverse per class](figures/e03/adverse_per_class.png)

> 上圖：E08a 在 clean、Fog s3、Dust s3 上的各類別 IoU。E08a 在 Fog s3 下降最多的是 driveway（−0.20）、ground-misc（−0.15）與 sky/bg（−0.11）。

觀察：

- **E20b 在第 2 版 Adverse-Val 上比 E08a 高 0.046**。E20b 是用有洩漏的第 1 版合成訓練的，但第 2 版的評估影像不含標註資訊，所以這個增加不是來自評估時從霧的分佈讀取標註。增加最多的類別為 driveway（Fog s3：0.276 → 0.440）、ground-misc（0.427 → 0.531）、sky/bg（Dust s3：0.769 → 0.825）。
- **代價是 clean 分數下降 0.009**，超過 §8.2 設定的 0.005。依 public 的組成粗算（seen weather 80%、Fog / Dust 20%），若合成天氣上的增加完全反映在真實 Fog / Dust，淨效果約為 0.8 × (−0.009) + 0.2 × 0.046 ≈ +0.002，增益很小；真實天氣上的效果仍需由 public 分數確認。
- **E20c 在 Adverse-Val 上分數最高**（S5 提交前的判斷；public 結果見 §16.8）：clean 下降 0.006（略超過 §8.2 的 0.005 標準），AV 增加 0.056。但 E20c 是用同一個合成器訓練與評估，AV 的增加可能偏樂觀；E20b 是用第 1 版合成訓練、第 2 版評估（不同合成器），增加 0.046，可以視為較保守的參考。粗算 public 淨效果約 0.8 × (−0.006) + 0.2 × 0.056 ≈ +0.006（假設合成上的增加完全反映在真實天氣）。
- **E25（一致性約束）在所有條件上都低於 E20c**：clean −0.021、AV −0.017，訓練 loss 也較高（0.47 vs 0.38）。可能原因是權重 1.0 過大，或訓練初期 EMA teacher 的預測品質不足；未進一步調整，第 3 版不採用。
- **E20a（未校準的 RandomFog）的效果小很多**（AV +0.012），clean 代價更大（−0.018）。
- **三個模型在 Alt 合成方式上沒有差別**（E20b 甚至略低於 E08a）。Alt 合成方式只讓 E08a 下降約 0.015–0.02，本身太容易，無法區分模型。
- 合成 Fog 在 severity 3 之後分數幾乎不再下降（Fog 的霧濃度校準為 β = 0.5，色調轉換在 severity 3 達到上限），報告時以 s3 為主。

### 16.4 E40：hflip TTA（E08a fold 0，第 1 版 Adverse-Val，沿用 E08a 門檻）

| 條件 | 不用 TTA | hflip TTA | 差異 |
| --- | --- | --- | --- |
| Clean | 0.6442 | 0.6476 | +0.0034 |
| Fog s3（第 1 版） | 0.5566 | 0.5597 | +0.0031 |
| Dust s3（第 1 版） | 0.5508 | 0.5550 | +0.0042 |

三個條件都增加 0.003–0.004，方向一致，但幅度小於訓練 seed 的雜訊（約 0.005）。Clean 的結果不受第 1 版合成的問題影響。是否用於 S6 待 E10 的 OOF 重新調門檻後再決定（§5.5）。

### 16.5 與規劃不同的地方

| 項目 | 規劃 | 實際 | 原因 |
| --- | --- | --- | --- |
| 深度與天空區域 | 由 mask 推得（§5.1） | **只由影像估計**（亮度、紋理與列位置） | 由 mask 推得會造成標註洩漏（§16.6） |
| 一致性 loss 的設定位置 | `loss.consistency` | `train.consistency: {weight, t, warmup_epochs}` | `loss` 區塊的每一項都會被 `build_loss` 當成 loss 項目；一致性需要 EMA teacher，在訓練迴圈中處理 |
| 單一條件評估 | `eval --weather dust:3` | `adverse-val --conditions dust:3` | 合併到同一個子命令 |
| Test 診斷的腳本與圖 | `src/analysis/test_proxy.py`、`test_proxy.png` | 沒有建立；§16.7 的統計是一次性的分析，repo 中沒有對應的腳本 | 只用於分析，沒有納入流程 |
| Adverse-Val 的合成參數 | — | 固定讀取 `configs/weather/calib.json`，不跟模型的設定檔 | 確保所有模型在完全相同的影像上評估 |
| E20a 的速度 | 與 E20b 相近 | 每個 epoch 431–475 秒（E20b 約 305 秒） | Albumentations `RandomFog` 在 CPU 上逐一繪製霧的區塊；C1 session 約 3.5 小時 |
| C2 的內容 | E25 + E20b-s7 | **E20c（第 2 版合成重新訓練）+ E25（以 E20c 為基礎）** | E20b 的訓練資料含洩漏，需要用第 2 版合成重新訓練作為對照 |

### 16.6 第 1 版合成的標註洩漏

第 1 版合成用 GT mask 決定深度（sky/bg 設為最遠）並重新上色天空區域，因此霧的分佈與天空的標註邊界完全對齊。用這個版本訓練的 E20b，在第 1 版 Adverse-Val 上出現不合理的結果：

| E20b（第 1 版 Adverse-Val） | Clean | Fog s3 | Dust s3 |
| --- | --- | --- | --- |
| 官方分數（過濾後） | 0.6356 | **0.6443** | 0.6293 |
| sky/bg IoU | 0.863 | **0.911** | 0.867 |
| house-B IoU | 0.545 | **0.637** | 0.591 |

加了霧的影像分數反而比 clean 高，sky/bg 與緊鄰天空的類別（house-B、roof-D）都上升，表示模型從霧的分佈讀出了標註。真實的 test 影像沒有這種線索。

處理方式：

1. 第 2 版合成只使用影像本身：天空以亮度、紋理與列位置估計（在 1/4 解析度計算後平滑，與真實天空的 IoU 中位數約 0.54），深度為列位置與天空估計的最大值。`synthesize` 不再接受 mask，並新增測試確認輸出與 mask 無關。
2. 第 1 版的結果與參數保留為 `outputs/adverse/*_v1.csv`、`configs/weather/calib_v1_mask_depth.json`，不再用於比較。
3. 所有模型的 Adverse-Val 改用第 2 版重新計算（§16.3）；E20b 以第 2 版合成重新訓練為 E20c。

### 16.7 Test 上不需要標註的診斷：S3（E08a）vs S5 候選（E20c）

兩者都是 fold 0 單模型 + E08a 門檻，只差模型。依檔名區段分組只用於分析（§10.3）。

| 區段 | 兩者 pixel 一致率 | 每張預測類別數（S3 / E20c） | 下半部被判為 sky/bg 的比例（S3 / E20c） |
| --- | --- | --- | --- |
| Seen（4000–4799） | 0.943 | 9.67 / 9.62 | 0.124 / 0.125 |
| Fog（4800–4899） | 0.904 | 9.67 / 9.61 | 0.121 / 0.114 |
| Dust（4900–4999） | 0.874 | 8.65 / 9.11 | 0.140 / 0.120 |

- 兩個模型的差異集中在 Dust 與 Fog 區段（一致率 0.874 / 0.904，seen 為 0.943）。
- 在 Dust 區段，E20c 每張預測的類別數由 8.65 增加到 9.11、下半部判為 sky/bg 的比例由 0.140 降到 0.120，兩者都往 seen 區段的數值靠近。這與「霧中的遠景被判成 sky/bg、小類別被漏掉」的推測方向一致，但沒有標註，無法確認預測是否正確。

### 16.8 S5 的 public 結果

| 提交 | 模型 | 門檻 | 本地 fold 0（過濾後） | Public |
| --- | --- | --- | --- | --- |
| S3 | E08a fold 0 | E08a | 0.6442 | 0.61593 |
| S5 | E20c fold 0 | E08a | 0.6382 | **0.61272** |
| 差 | | | −0.0060 | **−0.0032** |

依 §12 的方式分解（假設 public 中 seen weather 佔 80%、其變化與本地相同）：

$$
\Delta_{\text{Fog/Dust}} \approx \frac{-0.0032 - 0.8 \times (-0.0060)}{0.2} \approx +0.008
$$

- **S5 的 public 分數比 S3 低 0.0032。** clean 部分的下降（約 −0.0048）沒有被 Fog / Dust 的改善抵消。
- 粗估真實 Fog / Dust 的變化約 +0.008，遠小於合成 Adverse-Val 上的 +0.056。這個估計的雜訊很大（約 160 張影像、放大 5 倍），只能說明**合成天氣上的增加大部分沒有轉移到真實的 Fog / Dust**，或轉移的幅度在目前的量測精度內無法看出。
- 可能的原因：合成 Fog 的光線與真實 Fog 差異大（真實 Fog 是黃昏光線、整體較暗，合成的較亮，§16.2）；合成 Dust 的濃度分佈依列位置與天空估計，與真實場景的深度不一致；Adverse-Val 也因此高估了合成天氣訓練的效益。
- 撰寫時 public 分數最高的仍是 S4（E08a 五折平均，0.63026）。

# UAV Semantic Segmentation

Course project for NCKU EE Machine Learning (HW2): 16-class semantic segmentation of synthetic UAV images, evaluated on the Kaggle competition [2026-ncku-ee-ml-uav-segmentation](https://www.kaggle.com/competitions/2026-ncku-ee-ml-uav-segmentation).

> This README is a short overview and will be revised. Detailed design notes, experiment reports and analyses are in [`dev/`](dev/) (written in Chinese, figures in English).

## Task

- **Data**: 4,000 labelled training images (800×600; Normal, Rain, Snow and Fallen weather, 1,000 each) and 1,000 test images. About 200 test images show Fog or Dust, which do not appear in the training set. Masks contain 16 classes, including many 1–4 px fragments.
- **Metric**: mean IoU over the 16 classes, computed per image and averaged over images. A class absent from both the prediction and the ground truth counts as IoU 1, so predicting a single pixel of an absent class lowers that image's score by about 1/16.
- **Validation**: 5-fold GroupKFold over blocks of 50 consecutive frames (neighbouring frames are highly correlated). Fold 0 is the main comparison split; the run-to-run noise from changing the training seed is about 0.005.

## Approach and results

The work was done in nine versions, each changing a small number of factors and comparing against the previous best. Scores below are the official metric; "local" is fold 0 (800 validation images), "public" is the Kaggle public leaderboard (about 80% of the test set).

| Version | Focus | Outcome |
| --- | --- | --- |
| v1 | Baseline: U-Net + ResNet34, cross-entropy, full-resolution training | local 0.5542, public 0.5193 |
| v2 | Class-presence filtering (per-class thresholds fitted on out-of-fold predictions); per-image Lovász loss over all classes; EfficientNet-B4 encoder; 5-fold averaging | public 0.6303 (5-fold, S4) |
| v3 | Synthetic Fog/Dust augmentation calibrated to test colour statistics; synthetic-weather validation set | +0.056 on synthetic validation, but −0.003 on public; not adopted |
| v4 | Curriculum fine-tuning with real degraded test images (FDA, pseudo-labels); longer training; horizontal-flip TTA | degraded-image methods did not improve public; longer training and TTA did: public 0.6416 (S11) |
| v5 | Other architectures (SegFormer-B2, U-Net + ConvNeXt-Tiny) and cross-architecture ensembles | public 0.6534 (S17) |
| v6 | The three architectures on all five folds (15 models); ensemble weights and presence thresholds fitted on out-of-fold predictions | 5-fold leakage-free 0.7050, public 0.6667 (S19) |
| v7 | Fold-0 members retrained with the same 40-epoch schedule; 60-epoch ConvNeXt-Tiny and ConvNeXt-Small on all five folds as a four-architecture ensemble (20 models); upscaled multi-scale TTA | 5-fold leakage-free 0.7174, public 0.6778 (S22); multi-scale TTA −0.010 to −0.025, not adopted |
| v8 | Online distillation of the three-architecture ensemble into one ConvNeXt-Tiny; ConvNeXt-Small trained 60 epochs on all five folds and swapped into the ensemble | distillation −0.009 to −0.002 vs. the same model without KD, not adopted; ConvNeXt-Small 60 epochs: 5-fold mean 0.7091, the best CNN single model; ensemble 5-fold leakage-free 0.7227, public 0.6840 (S24) |
| v9 | DINOv3 encoders, trained on a lab RTX A5000: DPT + ViT-L/16 (E50) on all five folds; U-Net + ConvNeXt-L / ConvNeXt-S (E51 / E52, E52b); E50 combined with the ConvNeXt members; E50 fine-tuned on ×1.5 inputs (E54) | E50 fold 0 0.7223 (+0.032 over ConvNeXt-Small 60), 5-fold mean 0.7367; E50 five folds: leakage-free 0.7393, public 0.7072 (S28); E50 + ConvNeXt-Tiny + ConvNeXt-Small: leakage-free 0.7476, public 0.7125 (S30); E54 (E50 fine-tuned on ×1.5 inputs) fold 0 0.7471, single-model public **0.7215** (S31, best so far); DINOv3 ConvNeXt-S weights: 0.6748 with the encoder at the decoder learning rate, 0.7127 at ×0.1 |

Changes that improved both local and public scores:

| Change | Public gain |
| --- | --- |
| Class-presence filtering | +0.061 |
| EfficientNet-B4 + per-image Lovász | +0.036 |
| 5-fold averaging | +0.014 |
| 10 more training epochs (fine-tuning) | +0.005 (single model), +0.008 (5-fold) |
| Horizontal-flip TTA with re-fitted thresholds | +0.004 to +0.005 |
| Cross-architecture ensemble (B4 + SegFormer + ConvNeXt) | +0.016 over the best single model |
| Ensemble members on all five folds | +0.009 |
| Ensemble weights and presence thresholds fitted on out-of-fold predictions | +0.004 |
| Four architectures: 60-epoch ConvNeXt-Tiny and ConvNeXt-Small added (+0.011 on every fold, leakage-free) | +0.011 |
| ConvNeXt-Small trained 60 instead of 40 epochs in the ensemble (+0.005 leakage-free) | +0.006 |
| DPT + DINOv3 ViT-L/16 on five folds instead of the 20-model CNN / SegFormer ensemble (+0.017 leakage-free) | +0.023 |
| ConvNeXt-Tiny and ConvNeXt-Small added to the DINOv3 models with fitted weights (+0.008 on every fold, leakage-free) | +0.005 |

Changes without a confirmed effect: an auxiliary class-presence head, synthetic Fog/Dust training, clean-to-adverse consistency, fine-tuning with FDA or pseudo-labelled degraded test images, upscaled multi-scale TTA, and teacher-ensemble distillation. DINOv3 weights for a ConvNeXt U-Net encoder scored below the supervised weights when the encoder used the decoder learning rate (0.6748 vs. 0.6903 on fold 0) but above them at ×0.1 (0.7127 vs. 0.6996), so the difference came from the learning rate; the five-fold run of this model is in progress.

**Best submission so far (2026-11-17): S31, public 0.7215.** A single model: E54 on fold 0, which is E50 (DPT + DINOv3 ViT-L/16) fine-tuned for 10 epochs on inputs upscaled ×1.5, with hflip TTA and the class-presence filter (`configs/v9/e54_e50_hr15_ft10.yaml`, `configs/presence/v7s2_ens.json`). Its fold-0 validation score is 0.7497 (0.7471 without TTA and filter). The same settings with E50 on fold 0 give public 0.6999 (S26). Folds 1–4 of E54 are training.

**Best five-fold submission: S30, public 0.7125.** A weighted average of 15 models with hflip TTA, followed by the class-presence filter: DPT + DINOv3 ViT-L/16 (E50, 60 epochs, encoder learning rate ×0.1, bf16; weight 0.6), ConvNeXt-Tiny U-Net (60 epochs, 0.2) and ConvNeXt-Small U-Net (60 epochs, 0.2), each on five folds. The weights and the presence thresholds were fitted on out-of-fold predictions over five candidate architectures; EfficientNet-B4 and SegFormer-B2 received weight 0, and all five leave-one-fold-out runs selected the same weights (`configs/v9/ensemble_members_e50add.json`, `configs/presence/v9e50add_ens.json`). The 5-fold leakage-free score is 0.7476. With equal weights the same models score 0.7278, below E50 alone, so the fitted weights are required.

S28 (public 0.7072, leakage-free 0.7393) is the five E50 models alone, with thresholds fitted on their out-of-fold predictions (`configs/v9/ensemble_members_e50.json`, `configs/presence/v9e50_ens.json`). It does not depend on the choice of ensemble weights. S24 (public 0.6840, leakage-free 0.7227) is the best submission without a foundation-model encoder: EfficientNet-B4 U-Net (40 epochs, weight 0.2), SegFormer-B2 (40 epochs, 0.1), ConvNeXt-Tiny U-Net (60 epochs, 0.3) and ConvNeXt-Small U-Net (60 epochs, 0.4), each on five folds (`configs/presence/v8swap_ens.json`).

In progress (2026-11-17): folds 1–4 of E54. The inputs are upscaled to 900 × 1200, so that a 16-pixel patch covers about 11 pixels of the original image. Fold 0 scores 0.7471, +0.0248 over E50 on the same fold. E52b (U-Net + DINOv3 ConvNeXt-S, encoder learning rate ×0.1) is complete on five folds: mean 0.7269, +0.0178 over ConvNeXt-Small 60. It is not in the ensemble yet.

A summary of all versions and submissions is in [`dev/03_results_summary.md`](dev/03_results_summary.md).

## Repository structure

```
main.py                 # CLI: train / eval / predict / ensemble / submit / oof / tune-presence / adverse-val / ...
configs/                # YAML configs with _base_ inheritance (one file per experiment)
  presence/             # fitted class-presence thresholds
  weather/              # synthetic-weather calibration (v3)
  v4/ ... v9/           # experiments per version; v9/ensemble_members_e50add.json lists the models of S30
src/
  data/                 # datasets, memmap cache, fold split, augmentations, weather synthesis, FDA, curriculum sampler
  models/factory.py     # smp models (U-Net, U-Net++, SegFormer, DPT) with a common output dict, padding and TTA
  losses/               # cross-entropy, per-image Lovász (all classes), presence BCE, consistency / distillation KL
  engine/               # training loop, evaluation, OOF statistics, ensemble tuning, distillation, prediction, submission
  postprocess/          # class-presence filtering
  utils/                # official metric, RLE encoding, plots, logging, seeding
  analysis/, eda/       # figure and report scripts
kaggle/run_experiment.py  # Kaggle kernel entry: runs one experiment per T4 GPU
scripts/package_kaggle.py # packages the code as a private Kaggle dataset and builds the kernel
scripts/lab/run_ens.sh    # lab GPU: out-of-fold tuning, leakage-free evaluation and test prediction of an ensemble
tests/                  # pytest suite (metric, RLE, split, losses, presence filter, weather, components of v4-v9)
dev/                    # design documents, experiment logs and reports (Chinese)
report/                 # LaTeX report (English)
```

`datasets/`, `outputs/`, `submissions/`, `assets/` and `build/` are local and not tracked.

## Usage

```bash
pip install -r requirements.txt
python -m pytest -q

# data (requires a Kaggle API token)
kaggle competitions download -c 2026-ncku-ee-ml-uav-segmentation -p datasets/
cd datasets && unzip -q 2026-ncku-ee-ml-uav-segmentation.zip && cd ..

# train / evaluate one fold
python main.py train --config configs/e08a_effb4_lovasz.yaml --fold 0
python main.py eval  --config configs/e08a_effb4_lovasz.yaml --ckpt <best.pt> --presence configs/presence/e08a.json

# fit class-presence thresholds on out-of-fold statistics of folds 1-4, check exactly on fold 0
python main.py tune-presence --oof <fold1..4 oof_stats.npz> --out configs/presence/<name>.json \
    --check-config <config> --check-ckpt <fold 0 best.pt>

# predict the test set (single model or ensemble; members may use different configs) and write a submission
python main.py ensemble --config <config> --ckpts <config.yaml:best.pt> ... --out <dir> \
    --presence configs/presence/v4_f0_tta.json --tta hflip
python main.py submit --masks <dir> --out submissions/<name>.zip
```

Versions 1–8 were trained on Kaggle (2× T4 per session, one experiment per GPU) via `scripts/package_kaggle.py` and `kaggle/run_experiment.py`. The DINOv3 models of version 9 were trained on one RTX A5000 (24 GB, about 6.5 hours per fold for E50); the procedure is in [`dev/e09_lab_a5000.md`](dev/e09_lab_a5000.md). The DINOv3 weights need `timm>=1.0.20`. Local runs use Apple MPS.

## Notes

- Code and Kaggle datasets/kernels are kept private, as required by the competition rules.
- Two submissions (S8, S9) used unlabelled test images (FDA appearance transfer and model pseudo-labels); this is disclosed in the reports. The recommended submissions (S31, S30) do not use test images.
- The DINOv3 pretrained weights (loaded through `timm`) are released under the DINOv3 License.

## Documentation

| Document | Content |
| --- | --- |
| [dev/00_implementation_plan.md](dev/00_implementation_plan.md) | Overall plan, related work, experiment list |
| [dev/01_dataset.md](dev/01_dataset.md) | Dataset analysis and statistics |
| [dev/02_experiment_log.md](dev/02_experiment_log.md) | Every experiment: change, motivation, result |
| [dev/03_results_summary.md](dev/03_results_summary.md) | Summary of all versions and submissions |
| `dev/eNN_implementation.md` / `dev/eNN_report.md` | Design and results of version N (e01–e09) |
| [dev/e09_lab_a5000.md](dev/e09_lab_a5000.md) | Scripts and procedure on the lab GPU (version 9) |

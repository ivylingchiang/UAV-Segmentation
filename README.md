# UAV Semantic Segmentation

Course project for NCKU EE Machine Learning (HW2): 16-class semantic segmentation of synthetic UAV images, evaluated on the Kaggle competition [2026-ncku-ee-ml-uav-segmentation](https://www.kaggle.com/competitions/2026-ncku-ee-ml-uav-segmentation).

> This README is a short overview and will be revised. Detailed design notes, experiment reports and analyses are in [`dev/`](dev/) (written in Chinese, figures in English).

## Task

- **Data**: 4,000 labelled training images (800×600; Normal, Rain, Snow and Fallen weather, 1,000 each) and 1,000 test images. About 200 test images show Fog or Dust, which do not appear in the training set. Masks contain 16 classes, including many 1–4 px fragments.
- **Metric**: mean IoU over the 16 classes, computed per image and averaged over images. A class absent from both the prediction and the ground truth counts as IoU 1, so predicting a single pixel of an absent class lowers that image's score by about 1/16.
- **Validation**: 5-fold GroupKFold over blocks of 50 consecutive frames (neighbouring frames are highly correlated). Fold 0 is the main comparison split; the run-to-run noise from changing the training seed is about 0.005.

## Approach and results

The work was done in seven versions, each changing a small number of factors and comparing against the previous best. Scores below are the official metric; "local" is fold 0 (800 validation images), "public" is the Kaggle public leaderboard (about 80% of the test set).

| Version | Focus | Outcome |
| --- | --- | --- |
| v1 | Baseline: U-Net + ResNet34, cross-entropy, full-resolution training | local 0.5542, public 0.5193 |
| v2 | Class-presence filtering (per-class thresholds fitted on out-of-fold predictions); per-image Lovász loss over all classes; EfficientNet-B4 encoder; 5-fold averaging | public 0.6303 (5-fold, S4) |
| v3 | Synthetic Fog/Dust augmentation calibrated to test colour statistics; synthetic-weather validation set | +0.056 on synthetic validation, but −0.003 on public; not adopted |
| v4 | Curriculum fine-tuning with real degraded test images (FDA, pseudo-labels); longer training; horizontal-flip TTA | degraded-image methods did not improve public; longer training and TTA did: public 0.6416 (S11) |
| v5 | Other architectures (SegFormer-B2, U-Net + ConvNeXt-Tiny) and cross-architecture ensembles | public 0.6534 (S17) |
| v6 | The three architectures on all five folds (15 models); ensemble weights and presence thresholds fitted on out-of-fold predictions | 5-fold leakage-free 0.7050, public 0.6667 (S19) |
| v7 | Fold-0 members retrained with the same 40-epoch schedule; ConvNeXt-Small and 60-epoch ConvNeXt-Tiny on fold 0; upscaled multi-scale TTA | 5-fold leakage-free 0.7063, public 0.6672 (S20, current best); multi-scale TTA −0.010 to −0.025, not adopted |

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

Changes without a confirmed effect: an auxiliary class-presence head, synthetic Fog/Dust training, clean-to-adverse consistency, fine-tuning with FDA or pseudo-labelled degraded test images, and upscaled multi-scale TTA. The current best submission (S20) is a 15-model ensemble (EfficientNet-B4, SegFormer-B2, ConvNeXt-Tiny, each on five folds, all trained 40 epochs) with hflip TTA and the class-presence filter. On fold 0, replacing ConvNeXt-Tiny by its 60-epoch version and adding ConvNeXt-Small raised the ensemble by +0.011; training these on the other folds is the next step. A summary of all versions and submissions is in [`dev/03_results_summary.md`](dev/03_results_summary.md).

## Repository structure

```
main.py                 # CLI: train / eval / predict / ensemble / submit / oof / tune-presence / adverse-val / ...
configs/                # YAML configs with _base_ inheritance (one file per experiment)
  presence/             # fitted class-presence thresholds
  weather/              # synthetic-weather calibration (v3)
  v4/, v5/              # fine-tuning and architecture experiments
src/
  data/                 # datasets, memmap cache, fold split, augmentations, weather synthesis, FDA, curriculum sampler
  models/factory.py     # smp models (U-Net, U-Net++, SegFormer) with a common output dict, padding and TTA
  losses/               # cross-entropy, per-image Lovász (all classes), presence BCE, consistency KL
  engine/               # training loop, evaluation, OOF statistics, prediction, ensembles, pseudo-labels, submission
  postprocess/          # class-presence filtering
  utils/                # official metric, RLE encoding, plots, logging, seeding
  analysis/, eda/       # figure and report scripts
kaggle/run_experiment.py  # Kaggle kernel entry: runs one experiment per T4 GPU
scripts/package_kaggle.py # packages the code as a private Kaggle dataset and builds the kernel
tests/                  # pytest suite (metric, RLE, split, losses, presence filter, weather, v4/v5 components)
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

Training was run on Kaggle (2× T4 per session, one experiment per GPU) via `scripts/package_kaggle.py` and `kaggle/run_experiment.py`; local runs use Apple MPS.

## Notes

- Code and Kaggle datasets/kernels are kept private, as required by the competition rules.
- Two submissions (S8, S9) used unlabelled test images (FDA appearance transfer and model pseudo-labels); this is disclosed in the reports. The recommended submissions (S20, S18) do not use test images.

## Documentation

| Document | Content |
| --- | --- |
| [dev/00_implementation_plan.md](dev/00_implementation_plan.md) | Overall plan, related work, experiment list |
| [dev/01_dataset.md](dev/01_dataset.md) | Dataset analysis and statistics |
| [dev/02_experiment_log.md](dev/02_experiment_log.md) | Every experiment: change, motivation, result |
| [dev/03_results_summary.md](dev/03_results_summary.md) | Summary of all versions and submissions |
| `dev/eNN_implementation.md` / `dev/eNN_report.md` | Design and results of version N (e01–e07) |

# NCKU Machine Learning HW2: UAV Semantic Segmentation

Homework 2 of NCKU EE Machine Learning (115-1, Fall 2026): 16-class semantic segmentation of synthetic UAV images, evaluated on the Kaggle competition [2026-ncku-ee-ml-uav-segmentation](https://www.kaggle.com/competitions/2026-ncku-ee-ml-uav-segmentation). Final standing: **5th on the private (final) leaderboard** and 7th on the public leaderboard (top scores: private 0.8009, public 0.8121). The submission was 1st on the public leaderboard on 2026-12-04, before other teams' later submissions.

| Assignment | Topic | Result |
| --- | --- | --- |
| [HW1](hw1/) | Perceptron learning rule and backpropagation, worked by hand | 100 / 100 |
| **HW2** (this README) | UAV semantic segmentation (Kaggle) | public 0.7517 (7th), private 0.7192 (5th, final) |

**Final submission: S41, Kaggle public 0.7517 (7th), private 0.7192 (5th, final ranking)** (5-fold leakage-free estimate 0.7875), up from 0.5193 for the first baseline. It averages ten models of two architectures, each trained on all five folds: a DPT decoder on a DINOv3 ViT-L/16 encoder fine-tuned on inputs upscaled x2 (weight 0.6) and a U-Net on a DINOv3 ConvNeXt-S encoder fine-tuned on inputs upscaled x1.5 (weight 0.4). A class-presence filter follows. Versions 1-9 ran until 2026-11-18; versions 10-12 (an augmentation ablation and further fine-tuning on an RTX 5090) followed until December. A ViT-H+ encoder (E53) was trained on fold 0 only (0.7291, against 0.7223 for E50) and is not part of the final model.


| Submission     | Models                                                                                                          | Local (5-fold leakage-free) | Public     | Private    |
| ---------------- | ----------------------------------------------------------------------------------------------------------------- | ----------------------------- | ------------ | ------------ |
| **S41 (best)** | E55 x 5 folds (weight 0.6) + E56L x 5 folds (weight 0.4); weights and presence thresholds fitted on out-of-fold predictions | 0.7875                      | **0.7517** | **0.7192** |
| S39            | E55 x 5 folds, presence thresholds fitted on out-of-fold predictions                                            | 0.7811                      | 0.7486     | -          |
| S40            | E55 x 5 folds, thresholds of an earlier single model instead of fitted ones                                    | 0.7784                      | 0.7451     | -          |
| S38            | E55, fold 0 only                                                                                                | 0.7663 (fold 0)             | 0.7394     | -          |
| S32            | E54 x 5 folds (weight 0.8) + E52b x 5 folds (weight 0.2); best until 2026-12-02                                | 0.7651                      | 0.7315     | -          |
| S33            | E54 x 5 folds                                                                                                   | 0.7626                      | 0.7299     | -          |
| S31            | E54, fold 0 only                                                                                                | 0.7471 (fold 0)             | 0.7215     | -          |
| S24            | Best without a foundation-model encoder: EfficientNet-B4, SegFormer-B2, ConvNeXt-T, ConvNeXt-S (x 5 folds each) | 0.7227                      | 0.6840     | -          |
| S1             | Baseline: U-Net + ResNet34, fold 0                                                                              | 0.5542 (fold 0)             | 0.5193     | -          |

Detailed design notes, experiment logs and reports are in [`dev/`](dev/) (Chinese, figures in English). The submitted report ([`report/report.pdf`](report/report.pdf), LaTeX, English) describes the final system S41. The complete 50-page report with all twelve rounds is kept in [`report/archive/full_v1/`](report/archive/full_v1/). See [Report and submission](#report-and-submission).

## Best model

![S41 architecture](dev/figures/readme/architecture.png)

- **E55 (weight 0.6)** is a DPT decoder on a DINOv3 ViT-L/16 encoder, trained in three stages on each fold, each stage starting from the checkpoint of the previous one: 60 epochs at native resolution (E50), 10 epochs on inputs upscaled x1.5 (E54), and 10 epochs on inputs upscaled x2 (E55). At x2 a 16-pixel patch covers about 8 pixels of the original image. At inference the image is upscaled x2 (1200 x 1600, padded to 1216 x 1600) and the logits are resized back to 600 x 800. Config: [`configs/v11/e55_e54_hr20_ft10.yaml`](configs/v11/e55_e54_hr20_ft10.yaml).
- **E56L (weight 0.4)** is a U-Net decoder on a DINOv3 ConvNeXt-S encoder (54M parameters). It starts from E52b (60 epochs at native resolution) and is fine-tuned for 60 epochs on inputs upscaled x1.5, the step that had raised the ViT-L model in E54. At inference the image is upscaled x1.5 (900 x 1200, padded to 928 x 1216). The fine-tuning raised the five-fold mean from 0.7269 (E52b) to 0.7543, by +0.025 to +0.031 on every fold. With 10 instead of 60 fine-tuning epochs (E56), fold 0 reached 0.7282 instead of 0.7395. Config: [`configs/v12/e56l_e52b_hr15_ft60.yaml`](configs/v12/e56l_e52b_hr15_ft60.yaml).
- **Averaging and post-processing.** The softmax probabilities of the ten models (with horizontal-flip TTA) are averaged with weight 0.6 for the E55 models and 0.4 for the E56L models (0.12 and 0.08 per fold model). The class-presence filter then removes, per image, every predicted class whose area or mean probability is below a per-class threshold. The weights (on a 0.2 grid) and the thresholds were fitted together on the out-of-fold predictions of five candidate members: E55, E55 run at x1.5, E52b, E56L, and E57 (a U-Net with a DINOv3 ConvNeXt-L encoder). Members: [`configs/v12/ensemble_members_v12all_sel.json`](configs/v12/ensemble_members_v12all_sel.json); in that file `E56` is E56L. Thresholds: [`configs/presence/v12all_ens.json`](configs/presence/v12all_ens.json). Fitted on four folds and evaluated on the fifth, every fold chose the same weights. The five-fold score is 0.7875, against 0.7811 for E55 alone (S39), and every fold gains between +0.0062 and +0.0066. With equal weights over the five members and fitted thresholds, the score is only 0.7750. The public score rose from 0.7486 (S39) to 0.7517 (S41). On the private leaderboard (the remaining ~20% of the test set, released after the deadline) S41 scores 0.7192, 0.033 below its public score.
- **Training.** Loss: cross-entropy + 0.5 x per-image Lovász over all classes. Optimizer and schedule: AdamW, cosine schedule, EMA 0.999, encoder learning rate x0.1 of the decoder. Inputs: random crops of 512 x 512 at native resolution, 768 x 768 at x1.5 and 1024 x 1024 at x2, with horizontal flips and colour jitter. E50 and E54 were trained on one RTX A5000 (about 6.5 + 2.6 hours per fold). E52b was trained on a Kaggle T4 (fold 0) and the RTX A5000 (folds 1-4). E55 and E56L were trained on one RTX 5090 (32 GB): E55 took about 1.7 hours per fold (17.7 GB peak memory), E56L about 1.3 hours.
- **Previous best (S39).** E55 x 5 folds alone, with thresholds fitted on its out-of-fold predictions. Before it, S32 averaged E54 (weight 0.8) with E52b (weight 0.2).

## Why the second model helps

![Why S41 beats S39](dev/figures/readme/ensemble.png)

Out-of-fold analysis of the 4,000 validation images ([`src/analysis/ensemble_pairs.py`](src/analysis/ensemble_pairs.py), output in [`outputs/gpu5090/ensemble_v12all/pair_analysis.json`](outputs/gpu5090/ensemble_v12all/pair_analysis.json)). The thresholds are refitted on all five folds for every weight vector, so these scores are approximate and slightly optimistic.

- **Left: E55 mixed with one other model.** On its own, E56L is 0.020 below E55, but at weight 0.4 it raises the mix from 0.7817 to 0.7877. E57 (U-Net + ConvNeXt-L, trained at native size only) adds at most 0.0015. E52b (E56L before the x1.5 fine-tuning) and E55 run at a second scale add nothing. The partner has to be close enough in score and make different errors. E56L scores higher than E55 on 35% of the images (E57: 10%), and the mix scores higher than E55 on 82% of them.
- **Middle: the gain per class.** Of the total gain of 0.0060, 0.0055 comes from a higher IoU on classes that are present in the image. The largest gains are ground-misc, tree-B, sky/background, tree-A and driveway. Fewer false-positive classes add 0.0004. Only tree-D loses.
- **Right: the gain per weather condition.** The gain appears in every condition, from +0.0046 (Snow) to +0.0068 (Fallen).

The two models differ in encoder (attention over 16-pixel patches against convolutions), in decoder (DPT from stride-16 tokens against a U-Net with skip connections from stride 4) and in input scale (x2 against x1.5). These differences are a plausible reason for the different errors, but they were not tested separately.

## Training

![Training curves of the two members](dev/figures/readme/training_curves.png)

Left: validation score of the ViT-L member on each held-out fold. E50 trains for 60 epochs at native size; the shaded parts are the 10-epoch fine-tuning stages, E54 at x1.5 and E55 at x2. The x1.5 stage gains +0.021 to +0.025 on every fold and the x2 stage a further +0.017 to +0.020; the five-fold mean rises from 0.7367 (E50) to 0.7600 (E54) and 0.7790 (E55). Most of each gain appears in the first epoch of the stage. Middle: the ConvNeXt-S member, E52b for 60 epochs at native size and then E56L for 60 epochs at x1.5. Here the gain builds up more slowly: after 10 epochs it is +0.016 to +0.022, and the remaining 50 epochs add +0.007 to +0.011 (five-fold mean 0.7269 -> 0.7543). Right: fold-0 losses of the ViT-L member. The validation loss reaches its minimum around epochs 20-30 and then rises slightly, while the score keeps improving. The metric depends on small regions and on class presence, not on the average pixel loss.

![Per-class IoU](dev/figures/readme/per_class_iou.png)

Per-class IoU at the best epoch, averaged over the five folds. Each fine-tuning stage improves every class. The x2 stage gains most on ground-misc, fence, car, tree-B and driveway (+0.023 to +0.034) and least on tree-D (+0.006), so small regions still benefit from a finer patch grid.

## Data

![Training samples](dev/figures/dataset/sample_grid.png)

4,000 labelled training images (800 x 600) in four weather conditions (Normal, Rain, Snow, Fallen; 1,000 each), and 1,000 test images. The class names were assigned by visual inspection; Kaggle provides only class IDs.

![Test samples with unseen weather](dev/figures/dataset/test_samples.png)

About 200 test images show Fog or Dust, which do not appear in the training set (bottom row).

![Class distribution](dev/figures/dataset/class_distribution.png)

The classes are strongly imbalanced: sky/background and tree-A cover 57% of the pixels, while seven classes each cover less than 1.1%. Most classes are absent from many images, which makes class presence important for the metric (see below).

![Mask fragments](dev/figures/dataset/mask_zoom.png)

The masks contain many fragments of 1-4 pixels (foliage, wires, snow), so most ground-truth components are smaller than 50 pixels. Small-region post-processing therefore cannot simply delete small components.

![Metric experiments](dev/figures/dataset/metric_experiments.png)

**Metric.** Mean IoU over the 16 classes, computed per image and averaged over images. A class absent from both the prediction and the ground truth counts as IoU 1. One wrong pixel of an absent class therefore lowers a perfect prediction to 0.946 (right bars). This is why the class-presence filter was the largest single gain (+0.061 public).

**Validation.** 5-fold GroupKFold over blocks of 50 consecutive frames, because neighbouring frames are highly correlated. Fold 0 is the main comparison split; changing the training seed changes the score by about 0.005. "Leakage-free" ensemble scores fit the weights and thresholds on four folds and evaluate on the fifth.

## Progress

![Public score over submissions](dev/figures/summary/progress.png)

The work was done in twelve versions. Each version changed a small number of factors and compared the result with the previous best. "Local" is fold 0 (800 validation images) unless noted. "Public" is the Kaggle public leaderboard (about 80% of the test set).


| Version | Focus                                                                                                                                                              | Outcome                                                                                                                            |
| --------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| v1      | Baseline: U-Net + ResNet34, cross-entropy, full-resolution training                                                                                                | local 0.5542, public 0.5193                                                                                                        |
| v2      | Class-presence filter (per-class thresholds fitted on out-of-fold predictions); per-image Lovász loss over all classes; EfficientNet-B4 encoder; 5-fold averaging | public 0.6303 (S4)                                                                                                                 |
| v3      | Synthetic Fog/Dust augmentation calibrated to test colour statistics                                                                                               | +0.056 on synthetic validation, −0.003 public; not adopted                                                                        |
| v4      | Curriculum fine-tuning with degraded test images (FDA, pseudo-labels); longer training; hflip TTA                                                                  | degraded-image methods did not help; longer training and TTA did: public 0.6416 (S11)                                              |
| v5      | SegFormer-B2 and U-Net + ConvNeXt-Tiny; cross-architecture ensembles                                                                                               | public 0.6534 (S17)                                                                                                                |
| v6      | Three architectures on all five folds (15 models); ensemble weights and thresholds fitted on out-of-fold predictions                                               | leakage-free 0.7050, public 0.6667 (S19)                                                                                           |
| v7      | 60-epoch ConvNeXt-Tiny and ConvNeXt-Small on five folds (four architectures, 20 models); upscaled multi-scale TTA                                                  | leakage-free 0.7174, public 0.6778 (S22); multi-scale TTA −0.010 to −0.025, not adopted                                          |
| v8      | Distillation of the ensemble into one ConvNeXt-Tiny; ConvNeXt-Small 60 epochs on five folds                                                                        | distillation not adopted; leakage-free 0.7227, public 0.6840 (S24)                                                                 |
| v9      | DINOv3 encoders on a lab RTX A5000: DPT + ViT-L/16 (E50), U-Net + ConvNeXt-L / -S (E51, E52, E52b); E50 fine-tuned at x1.5 (E54)                                   | E50 five folds: public 0.7072 (S28); E54 five folds: public 0.7299 (S33); E54 + E52b: leakage-free 0.7651, public 0.7315 (S32) |
| v10     | Augmentation ablation on the U-Net + ResNet34 baseline: without colour jitter (E61), without flips and jitter (E60)                                                | clean fold-0 score unchanged (0.5437-0.5498); jitter raises synthetic Fog/Dust by 0.093 but not the public score (0.5034-0.5061); augmentation kept |
| v11     | E54 fine-tuned 10 more epochs on inputs upscaled x2 (E55), on an RTX 5090                                                                                          | E55 fold 0: 0.7663 (E54 0.7471); public 0.7394 (S38; E54 fold 0: 0.7215)                                                         |
| v12     | E55 on five folds; E52b fine-tuned at x1.5 (E56, 10 epochs; E56L, 60 epochs); DINOv3 ConvNeXt-L with encoder learning rate x0.1 (E57); ensembles of these         | E55 five-fold mean 0.7790 (+0.017 to +0.020 over E54 on every fold); E55 x 5: leakage-free 0.7811, public 0.7486 (S39); E56L mean 0.7543 (E52b 0.7269); E57 mean 0.7466; E55 x 0.6 + E56L x 0.4: leakage-free 0.7875, public **0.7517**, private 0.7192 (S41) |

![Leakage-free scores of the v8-v9 ensembles](dev/figures/e09/ensemble_folds.png)

Changes that improved both local and public scores:


| Change                                                                               | Public gain                            |
| -------------------------------------------------------------------------------------- | ---------------------------------------- |
| Class-presence filter                                                                | +0.061                                 |
| EfficientNet-B4 + per-image Lovász                                                  | +0.036                                 |
| 5-fold averaging                                                                     | +0.014                                 |
| 10 more training epochs (fine-tuning)                                                | +0.005 (single model), +0.008 (5-fold) |
| Horizontal-flip TTA with re-fitted thresholds                                        | +0.004 to +0.005                       |
| Cross-architecture ensemble (B4 + SegFormer + ConvNeXt)                              | +0.016 over the best single model      |
| Ensemble members on all five folds                                                   | +0.009                                 |
| Ensemble weights and presence thresholds fitted on out-of-fold predictions           | +0.004                                 |
| Four architectures: 60-epoch ConvNeXt-Tiny and ConvNeXt-Small added                  | +0.011                                 |
| ConvNeXt-Small trained 60 instead of 40 epochs in the ensemble                       | +0.006                                 |
| DPT + DINOv3 ViT-L/16 on five folds instead of the 20-model CNN / SegFormer ensemble | +0.023                                 |
| ConvNeXt-Tiny and ConvNeXt-Small added to the DINOv3 models with fitted weights      | +0.005                                 |
| ViT-L fine-tuned for 10 epochs on inputs upscaled x1.5, five folds                   | +0.023                                 |
| DINOv3 ConvNeXt-S added to the fine-tuned ViT-L models with fitted weights           | +0.002                                 |
| ViT-L fine-tuned for 10 more epochs on inputs upscaled x2, five folds                | +0.019                                 |
| DINOv3 ConvNeXt-S fine-tuned 60 epochs at x1.5 (E56L) added with fitted weights      | +0.003                                 |

Changes without a confirmed effect: an auxiliary class-presence head, synthetic Fog/Dust training, clean-to-adverse consistency, fine-tuning with FDA or pseudo-labelled degraded test images, upscaled multi-scale TTA, and teacher-ensemble distillation. DINOv3 weights for a ConvNeXt U-Net encoder scored below the supervised weights when the encoder used the decoder learning rate (0.6748 vs. 0.6903 on fold 0), but above them at x0.1 (0.7127 vs. 0.6996). The difference therefore came from the learning rate.

Not run as of 2026-12-02: inputs larger than x2, multi-scale TTA on E55, and a second training seed. A ViT-H+ encoder ([`configs/v9/e53_dpt_vithp_dinov3.yaml`](configs/v9/e53_dpt_vithp_dinov3.yaml)) was trained on fold 0 only on the RTX 5090: 0.7291, against 0.7223 for E50 (report only; not in the final model).

A summary of all versions and submissions is in [`dev/03_results_summary.md`](dev/03_results_summary.md).

## Repository structure

```
main.py                 # CLI: train / eval / predict / ensemble / submit / oof / tune-presence / adverse-val / ...
configs/                # YAML configs with _base_ inheritance (one file per experiment)
  presence/             # fitted class-presence thresholds
  weather/              # synthetic-weather calibration (v3)
  v4/ ... v12/          # experiments per version; v12/ensemble_members_v12all_sel.json lists the candidate members of S41
src/
  data/                 # datasets, memmap cache, fold split, augmentations, weather synthesis, FDA, curriculum sampler
  models/factory.py     # smp models (U-Net, U-Net++, SegFormer, DPT) with a common output dict, padding and TTA
  losses/               # cross-entropy, per-image Lovász (all classes), presence BCE, consistency / distillation KL
  engine/               # training loop, evaluation, OOF statistics, ensemble tuning, distillation, prediction, submission
  postprocess/          # class-presence filtering
  utils/                # official metric, RLE encoding, plots, logging, seeding
  analysis/, eda/       # figure and report scripts (readme_figures.py draws the figures at the top of this README;
                        #   ensemble_pairs.py compares S41 with S39 on the out-of-fold statistics)
kaggle/run_experiment.py  # Kaggle kernel entry: runs one experiment per T4 GPU
scripts/package_kaggle.py # packages the code as a private Kaggle dataset and builds the kernel
scripts/lab/run_ens.sh    # lab GPU: out-of-fold tuning, leakage-free evaluation and test prediction of an ensemble
scripts/lab/run_v12.sh    # RTX 5090 queue of versions 11-12 (E55 folds, E56, E57, ensembles, E53)
scripts/package_moodle.py # builds the Moodle submission zip (report.pdf, code/, fig/)
tests/                  # pytest suite (metric, RLE, split, losses, presence filter, weather, components of v4-v9)
dev/                    # design documents, experiment logs, reports (Chinese) and figures
report/                 # submitted LaTeX report (English, final system only)
  archive/full_v1/      # complete report (50 pages, all twelve rounds), Chinese translation, review checklist
moodle_submission/      # the submitted Moodle zip and its file manifest
```

Run results are tracked without the large files: `outputs/kaggle/` (Kaggle kernels, v2-v9), `outputs/lab/` (lab A5000, v9) and `outputs/gpu5090/` (RTX 5090, v11-v12) keep each fold's config, metrics, logs and figures; `submissions/log.csv` lists every submission. Checkpoints (`*.pt`), OOF arrays, submission zips and `assets/` of v2-v9 are in the private Hugging Face repo `Ivyling000/uav-seg-checkpoints` at the same paths, except that `outputs/lab/` and `outputs/gpu5090/` files sit at the repo root (see `outputs/lab/README.md` and `outputs/gpu5090/README.md`). Of the v11-v12 runs, only the checkpoints of the final model (E55 and E56L, five folds each) and the v12 OOF arrays were kept. `datasets/` and `build/` are local only.

## Usage

```bash
pip install -r requirements.txt
python -m pytest -q

# data (requires a Kaggle API token)
kaggle competitions download -c 2026-ncku-ee-ml-uav-segmentation -p datasets/
cd datasets && unzip -q 2026-ncku-ee-ml-uav-segmentation.zip && cd ..

# train / evaluate one fold
python main.py train --config configs/v9/e54_e50_hr15_ft10.yaml --fold 0
python main.py eval  --config <config> --ckpt <best.pt> --presence configs/presence/<name>.json

# fit class-presence thresholds on out-of-fold statistics of folds 1-4, check exactly on fold 0
python main.py tune-presence --oof <fold1..4 oof_stats.npz> --out configs/presence/<name>.json \
    --check-config <config> --check-ckpt <fold 0 best.pt>

# predict the test set (single model or ensemble; members may use different configs) and write a submission
python main.py ensemble --config <config> --ckpts <config.yaml:best.pt> ... --out <dir> \
    --presence configs/presence/<name>.json --tta hflip
python main.py submit --masks <dir> --out submissions/<name>.zip

# regenerate the README figures (needs the local outputs/ metrics and outputs/gpu5090/ensemble_v12all/pair_analysis.json)
python src/analysis/readme_figures.py --out dev/figures/readme

# S41 vs S39 on the out-of-fold statistics (needs the OOF arrays of run_ens.sh, kept on the RTX 5090 only)
python src/analysis/ensemble_pairs.py <ensemble_v12all/oof> --out <ensemble_v12all>/pair_analysis.json
```

E54 starts from the E50 checkpoint of the same fold (`train.init_from`, a path relative to the lab layout), so E50 ([`configs/v9/e50_dpt_vitl_dinov3.yaml`](configs/v9/e50_dpt_vitl_dinov3.yaml)) must be trained first. E55 in turn starts from the E54 checkpoint of the same fold, so the order is E50 -> E54 -> E55. Likewise E56L starts from E52b ([`configs/v9/e52b_dinov3_small_enclr01.yaml`](configs/v9/e52b_dinov3_small_enclr01.yaml)). Versions 1-8 were trained on Kaggle (2x T4 per session, one experiment per GPU) via `scripts/package_kaggle.py` and `kaggle/run_experiment.py`. The DINOv3 models of version 9 were trained on one RTX A5000 (24 GB); the procedure is in [`dev/e09_lab_a5000.md`](dev/e09_lab_a5000.md). Versions 11-12 were trained on one RTX 5090 (32 GB) with the same code and package versions; the setup is in [`dev/e11_implementation.md`](dev/e11_implementation.md), S41 was built with `bash scripts/lab/run_ens.sh configs/v12/ensemble_members_v12all_sel.json v12all 5` and S39 with `bash scripts/lab/run_ens.sh configs/v12/ensemble_members_v12e55.json v12e55 5`. The DINOv3 weights need `timm>=1.0.20`.

## Report and submission

| Item | Location | Content |
| --- | --- | --- |
| Submitted report | [`report/report.pdf`](report/report.pdf) (sources in `report/sections/`) | Final system only (S41): dataset, preprocessing, the final DINOv3 ensemble, loss, training, comparison of approaches, error analysis |
| Full report | [`report/archive/full_v1/report_full.pdf`](report/archive/full_v1/report_full.pdf) (sources alongside; the version with nine rounds is git tag `report-full-v1`) | The complete 50-page report: all twelve rounds, 41 submissions, every ablation, including the approaches that were not adopted |
| Chinese translations | [`report/report_zh.md`](report/report_zh.md) (submitted report), [`report/archive/full_v1/report_zh.md`](report/archive/full_v1/report_zh.md) (full report) | Traditional Chinese translations numbered like their PDFs, for proofreading; not part of the submission |
| Review checklist | [`report/archive/full_v1/review_notes_zh.md`](report/archive/full_v1/review_notes_zh.md) | Issues found in the full report before finalization and how they were resolved (including corrections made after checking the code) |
| Moodle submission | [`moodle_submission/`](moodle_submission/) | The submitted `N26150728_江佩霖_HW2.zip` and `MANIFEST.tsv` (path, size and SHA-256 of every file in it) |

The submission zip is built with `python scripts/package_moodle.py --record` after `make -C report`; the script aborts if a packed text file contains a string from the local, git-ignored `.package_blocklist` (private host and account names). It contains `report.pdf`, `code/` (the code, configs, tests and scripts, and the full report `code/docs/report_full.pdf`; the development notes in `dev/` are not packed, and the packed README drops its links and images into them) and `fig/` (logs, metrics and the score and loss curves of every run, the confusion matrix and per-class IoU images of the final model's runs, `submissions/log.csv`, and the Kaggle screenshots). Checkpoints, OOF arrays, LR curves and the per-fold prediction grids are left out (`--with-predictions` adds the grids). If an upload fails because of the file size, `--compact` (needs `pillow` and `pikepdf`) builds a ~21 MB zip: photo-like images in the two PDFs are re-encoded as JPEG at the same resolution and the PNG figures of `fig/outputs/` are reduced to 256 colours; text, plots, logs and code are unchanged.

## Notes

- The competition is over, so the code is now public. The Kaggle datasets and kernels stay private, and the competition data and checkpoints are not in this repository.
- Two submissions (S8, S9) used unlabelled test images (FDA appearance transfer and model pseudo-labels); this is disclosed in the reports. The final submission (S41) does not use test images, and neither do S32, S33 or S38-S40.
- The DINOv3 pretrained weights (loaded through `timm`) are released under the DINOv3 License.

## Documentation


| Document                                                       | Content                                          |
| ---------------------------------------------------------------- | -------------------------------------------------- |
| [dev/00_implementation_plan.md](dev/00_implementation_plan.md) | Overall plan, related work, experiment list      |
| [dev/01_dataset.md](dev/01_dataset.md)                         | Dataset analysis and statistics                  |
| [dev/02_experiment_log.md](dev/02_experiment_log.md)           | Every experiment: change, motivation, result     |
| [dev/03_results_summary.md](dev/03_results_summary.md)         | Summary of all versions and submissions          |
| `dev/eNN_implementation.md` / `dev/eNN_report.md`              | Design and results of version N (e01-e09)        |
| [dev/e09_lab_a5000.md](dev/e09_lab_a5000.md)                   | Scripts and procedure on the lab GPU (version 9) |
| [dev/e11_implementation.md](dev/e11_implementation.md)         | E55 (x2 fine-tuning) and the RTX 5090 setup (version 11) |
| [dev/e12_plan.md](dev/e12_plan.md)                             | Plan and queue of version 12 (E55 folds, E56 / E56L, E57, ensembles, E53) |

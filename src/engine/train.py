"""Training loop for one fold: AMP (CUDA), EMA, warmup + cosine schedule, checkpoints, logs and figures."""
import csv
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import save_config
from src.data.dataset import MixedDataset, UAVDataset, UAVPseudoDataset
from src.data.degradation import load_degraded
from src.data.sampler import CurriculumSampler
from src.data.split import get_fold
from src.data.transforms import build_transforms
from src.data.weather import WeatherAug
from src.engine.common import ModelEMA, autocast, get_device, save_checkpoint
from src.engine.evaluate import evaluate, format_per_class, summarize
from src.engine.distill import distill_ramp, distill_weight, load_teachers
from src.losses.seg_losses import build_loss, consistency_kl, kd_kl
from src.models.factory import build_model, encoder_parameters
from src.utils.logger import get_logger
from src.utils.plots import plot_confusion, plot_curves, plot_per_class, plot_predictions
from src.utils.seed import seed_everything, worker_init_fn


def environment_summary(device) -> str:
    """One log line with the software versions and hardware used for this run."""
    import platform

    import albumentations
    import segmentation_models_pytorch as smp
    import timm
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else device.type
    return (f"env: python {platform.python_version()} | torch {torch.__version__} | smp {smp.__version__} | "
            f"albumentations {albumentations.__version__} | timm {timm.__version__} | "
            f"numpy {np.__version__} | device {hw}")


def build_loaders(cfg, fold: int, debug: bool):
    """Train / validation DataLoaders for one fold of the grouped, weather-stratified 5-fold split."""
    # 1. Image ids of this fold (groups of 50 consecutive frames never cross train/val; src/data/split.py).
    train_ids, val_ids = get_fold(cfg, fold)
    if debug:
        # Small, weather-balanced subset to check the pipeline end to end.
        train_ids = train_ids[::len(train_ids) // 64][:64]
        val_ids = val_ids[::len(val_ids) // 32][:32]
    nw = 0 if debug else cfg.data.num_workers
    # 2. Training set: random crop + flip + photometric jitter (src/data/transforms.py); optional
    #    synthetic weather (not used by the final models) and a clean copy for the consistency loss.
    cache = cfg.data.get("cache_dir")
    weather = WeatherAug(cfg.augment.weather, cfg.data.root, cache) if cfg.augment.get("weather") else None
    clean = consistency_weight(cfg) > 0
    train_ds = UAVDataset(cfg.data.root, train_ids, build_transforms(cfg, "train", clean_target=clean),
                          cache_dir=cache, weather=weather, return_clean=clean)
    sampler = None
    if uses_curriculum(cfg):
        # v4: keys carry the training progress t for the schedules (src/data/sampler.py)
        pc, pseudo = cfg.get("pseudo"), None
        if pc:
            pseudo = UAVPseudoDataset(cfg.data.root, pc.dir, load_degraded(pc.ids)["ids"],
                                      build_transforms(cfg, "train"), cache_dir=cache)
        sampler = CurriculumSampler(len(train_ds), len(pseudo) if pseudo else 0,
                                    pc.share_schedule if pc else None, pc.difficulty_schedule if pc else None,
                                    seed=cfg.seed)
        train_ds = MixedDataset(train_ds, pseudo)
    # 3. Validation set: full 800x600 images, normalization only, so scores use the official labels.
    val_ds = UAVDataset(cfg.data.root, val_ids, build_transforms(cfg, "val"), cache_dir=cache)
    train_loader = DataLoader(train_ds, batch_size=cfg.train.batch_size, shuffle=sampler is None, sampler=sampler,
                              drop_last=True, num_workers=nw, pin_memory=torch.cuda.is_available(),
                              worker_init_fn=worker_init_fn, persistent_workers=nw > 0)
    val_loader = DataLoader(val_ds, batch_size=cfg.eval.batch_size, shuffle=False,
                            num_workers=nw, persistent_workers=nw > 0)
    return train_loader, val_loader


def uses_curriculum(cfg) -> bool:
    """v4: pseudo-labels or any scheduled weather option switch to CurriculumSampler."""
    w = cfg.augment.get("weather") or {}
    scheduled = any(w.get(k) is not None for k in ("p_schedule", "severity_schedule", "difficulty_schedule"))
    return bool(cfg.get("pseudo")) or scheduled


def check_init_compat(ckpt: dict, cfg, fold: int, path: str, what: str = "init_from") -> None:
    """v4 fine-tuning must start from a model trained on the same fold split; otherwise the
    validation fold would contain images the initial model was trained on. v8 applies the same
    check to distillation teachers."""
    src_fold = ckpt.get("fold")
    if src_fold is None:
        m = re.search(r"fold(\d+)", str(path))
        src_fold = int(m.group(1)) if m else None
    if src_fold != fold:
        raise ValueError(f"{what} {path}: checkpoint fold {src_fold} != training fold {fold}")
    src_data = (ckpt.get("cfg") or {}).get("data", {})
    for k in ("split_seed", "n_folds", "group_size"):
        if src_data.get(k) != cfg.data.get(k):
            raise ValueError(f"{what} {path}: data.{k} {src_data.get(k)} != {cfg.data.get(k)}")


def consistency_weight(cfg) -> float:
    """E25: weight of the clean-to-adverse KL term (train.consistency.weight; 0 = off)."""
    c = cfg.train.get("consistency")
    return float(c.weight) if c else 0.0


def build_optimizer(cfg, model):
    """AdamW with two parameter groups: the pretrained encoder at lr * encoder_lr_mult
    (0.1 for the DINOv3 encoders) and the newly initialized decoder/head at the base lr."""
    enc, rest = encoder_parameters(model)
    lr = cfg.train.lr
    groups = [{"params": enc, "lr": lr * cfg.train.encoder_lr_mult}, {"params": rest, "lr": lr}]
    if cfg.train.optimizer != "adamw":
        raise ValueError(cfg.train.optimizer)
    return torch.optim.AdamW(groups, lr=lr, weight_decay=cfg.train.weight_decay)


def fit_epochs_to_budget(cfg, optimizer, scheduler, steps_per_epoch: int, epoch_seconds: float, log):
    """v5: with train.time_budget_hours, shorten the run after the first epoch so that it ends
    within the budget (a Kaggle session stopped by the GPU quota loses its outputs). The cosine
    schedule is rebuilt for the new length and advanced to the current step."""
    budget = cfg.train.get("time_budget_hours")
    if not budget:
        return scheduler
    fit = max(1, int(budget * 3600 // epoch_seconds))
    if fit >= cfg.train.epochs:
        log.info(f"time budget {budget} h: {cfg.train.epochs} epochs fit ({epoch_seconds:.0f} s/epoch)")
        return scheduler
    log.info(f"time budget {budget} h: {epoch_seconds:.0f} s/epoch -> epochs {cfg.train.epochs} -> {fit}")
    done = scheduler.last_epoch
    cfg.train.epochs = fit
    import warnings
    new = build_scheduler(cfg, optimizer, steps_per_epoch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(done):
            new.step()
    return new


def build_scheduler(cfg, optimizer, steps_per_epoch: int):
    """Per-iteration linear warmup followed by cosine decay to 1% of the base LR."""
    total = cfg.train.epochs * steps_per_epoch
    warmup = cfg.train.warmup_epochs * steps_per_epoch

    def factor(step):
        # multiplier of the base LR at iteration `step`
        if step < warmup:
            return (step + 1) / warmup                  # linear warmup from ~0 to 1
        progress = (step - warmup) / max(1, total - warmup)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def train(cfg, fold: int, debug: bool = False, resume: str | None = None) -> Path:
    """Train one fold and return its output directory (config.yaml, train.log, metrics.csv,
    last.pt, best.pt, figures/, val_summary.json, oof_stats.npz)."""
    if debug:
        cfg.train.epochs = 2
        cfg.exp_name = f"{cfg.exp_name}_debug"
    # ---- 1. output directory, logging and seeding ----
    out_dir = Path(cfg.output_dir) / cfg.exp_name / f"fold{fold}"
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out_dir / "config.yaml")
    log = get_logger(out_dir / "train.log")
    seed_everything(cfg.seed)

    # ---- 2. data, model and optional initialization from an earlier checkpoint (fine-tuning) ----
    device = get_device()
    train_loader, val_loader = build_loaders(cfg, fold, debug)
    model = build_model(cfg).to(device)
    init = cfg.train.get("init_from")
    if init:
        init = init.format(fold=fold)                 # e.g. assets/e08a_fold{fold}_best.pt
    if init and not resume:
        ckpt = torch.load(init, map_location="cpu", weights_only=False)
        check_init_compat(ckpt, cfg, fold, init)
        model.load_state_dict(ckpt.get("ema") or ckpt["model"])
        log.info(f"Initialized from {init} (epoch {ckpt.get('epoch')}, val {ckpt.get('best')})")
    # ---- 3. EMA of the weights, loss (CE + Lovasz), optimizer, LR schedule, mixed precision ----
    ema = ModelEMA(model, cfg.train.ema_decay)       # starts from the loaded weights when init_from is set
    criterion = build_loss(cfg)
    optimizer = build_optimizer(cfg, model)
    scheduler = build_scheduler(cfg, optimizer, len(train_loader))
    use_scaler = cfg.train.amp is True and device.type == "cuda"     # bf16 (v9) needs no loss scaling
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    # ---- 4. optionally resume an interrupted run (model, EMA, optimizer and schedule state) ----
    start_epoch, best = 1, -1.0
    if resume:
        ckpt = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"]); ema.module.load_state_dict(ckpt["ema"])
        ema.updates = ckpt.get("ema_updates", 0)
        optimizer.load_state_dict(ckpt["optimizer"]); scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch, best = ckpt["epoch"] + 1, ckpt["best"]
        log.info(f"Resumed from {resume} at epoch {start_epoch}")

    log.info(environment_summary(device))
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    log.info(f"exp={cfg.exp_name} fold={fold} device={device} params={n_params:.1f}M "
             f"train={len(train_loader.dataset)} val={len(val_loader.dataset)} "
             f"steps/epoch={len(train_loader)} epochs={cfg.train.epochs}")

    # Optional extra loss terms of earlier experiments (both 0 for the final models).
    lam_c = consistency_weight(cfg)
    if lam_c:
        cons = cfg.train.consistency
        log.info(f"clean-to-adverse consistency: weight {lam_c}, T {cons.t}, warmup {cons.warmup_epochs} epochs")
    lam_kd = distill_weight(cfg)
    teachers = load_teachers(cfg, fold, device, log) if lam_kd else None
    if lam_kd:
        log.info(f"distillation (E31): weight {lam_kd}, T {cfg.distill.t}, {len(teachers.models)} teachers, "
                 f"warmup {cfg.distill.get('warmup_epochs', 0) or 0} epochs")

    # ---- 5. epoch loop: train, validate, log, checkpoint ----
    metrics_csv = out_dir / "metrics.csv"
    for epoch in range(start_epoch, cfg.train.epochs + 1):
        t0 = time.time()
        # ---- train ----
        model.train()
        if hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)
        loss_sum, cons_sum, kd_sum, n_weathered, n_pseudo, n_seen = 0.0, 0.0, 0.0, 0, 0, 0
        for step, batch in enumerate(train_loader):
            n_weathered += int(batch["weathered"].sum())
            n_pseudo += int(batch["pseudo"].sum())
            n_seen += len(batch["weathered"])
            # forward pass and loss under autocast (fp16 or bf16)
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            with autocast(device, cfg.train.amp):
                out = model(images)
                loss = criterion(out, masks)
                weathered = batch["weathered"].to(device)
                if lam_c and weathered.any():
                    # EMA teacher on the clean crop; KL only on samples that received weather
                    with torch.no_grad():
                        t_logits = ema.module(batch["clean"].to(device, non_blocking=True)[weathered])["logits"]
                    kl = consistency_kl(out["logits"][weathered], t_logits, masks[weathered], cons.t)
                    ramp = min(1.0, (epoch - 1 + step / len(train_loader)) / max(cons.warmup_epochs, 1e-6))
                    loss = loss + lam_c * ramp * kl
                    cons_sum += kl.item()
                if lam_kd:
                    # online teacher ensemble on the same augmented crop (src/engine/distill.py)
                    kd = kd_kl(out["logits"], teachers.probs(images, cfg.distill.t), masks, cfg.distill.t)
                    loss = loss + lam_kd * distill_ramp(cfg, epoch - 1 + step / len(train_loader)) * kd
                    kd_sum += kd.item()
            # backward pass, gradient clipping, optimizer step, per-iteration LR step, EMA update
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if cfg.train.grad_clip:
                scaler.unscale_(optimizer)              # clip the true gradients, not the scaled ones
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ema.update(model)
            loss_sum += loss.item()
            if step % 50 == 0:
                log.info(f"epoch {epoch} step {step}/{len(train_loader)} loss {loss.item():.4f}")
        train_loss = loss_sum / len(train_loader)
        extra = {"train_consistency": cons_sum / len(train_loader)} if lam_c else {}
        if lam_kd:
            extra["train_kd"] = kd_sum / len(train_loader)
        if uses_curriculum(cfg):
            extra.update(train_weathered_share=n_weathered / n_seen, train_pseudo_share=n_pseudo / n_seen)

        # ---- validate (EMA weights) ----
        res = evaluate(ema.module, val_loader, device, cfg)    # official per-image metric on full images
        metric = res.metric
        # append one row per epoch to metrics.csv (source of the loss / score / LR curves)
        row = {"epoch": epoch, "lr": optimizer.param_groups[-1]["lr"], "train_loss": train_loss, **extra,
               **summarize(res, cfg.eval.sparse_max_classes), "time_sec": time.time() - t0}
        write_header = not metrics_csv.exists()
        with open(metrics_csv, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if write_header:
                writer.writeheader()
            writer.writerow(row)

        # checkpoints: last.pt every epoch (for resuming); best.pt when the official score improves,
        # which acts as early stopping (checkpoint selection by score, not by validation loss)
        improved = row["val_official"] > best
        best = max(best, row["val_official"])
        state = dict(model=model.state_dict(), ema=ema.module.state_dict(), ema_updates=ema.updates,
                     optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                     epoch=epoch, best=best, cfg=cfg.to_dict())
        save_checkpoint(out_dir / "last.pt", **state)
        if improved:
            # best.pt keeps only what inference needs (EMA weights), about 1/4 of last.pt.
            save_checkpoint(out_dir / "best.pt", ema=state["ema"], epoch=epoch, best=best, cfg=state["cfg"], fold=fold)
        weather = " ".join(f"{k}={v:.4f}" for k, v in metric.by_weather().items())
        log.info(f"epoch {epoch} | train_loss {train_loss:.4f} val_loss {res.loss:.4f} | "
                 f"val_official {row['val_official']:.4f}{' *best*' if improved else ''} | {weather} | "
                 f"fp/img {row['val_fp_per_img']:.2f} fn/img {row['val_fn_per_img']:.2f} | "
                 f"{row['time_sec']:.0f}s")
        plot_curves(metrics_csv, fig_dir)              # redraw figures/loss_curve.png, score_curve.png, lr_curve.png
        if epoch == start_epoch:
            scheduler = fit_epochs_to_budget(cfg, optimizer, scheduler, len(train_loader), row["time_sec"], log)
            save_config(cfg, out_dir / "config.yaml")
        if epoch >= cfg.train.epochs:
            break

    # ---- 6. final evaluation of best.pt and analysis outputs ----
    finalize(cfg, out_dir, val_loader, device, log, fold)
    return out_dir


def finalize(cfg, out_dir: Path, val_loader, device, log, fold: int | None = None) -> dict:
    """Re-evaluate best.pt, write val_summary.json, analysis figures and the out-of-fold
    presence statistics (oof_stats.npz) used to fit presence-filter thresholds (E41)."""
    from src.engine.common import load_inference_model
    from src.postprocess.presence import load_thresholds
    model = load_inference_model(build_model(cfg), out_dir / "best.pt", device)
    thresholds = load_thresholds(cfg.postprocess.get("presence_thresholds"))
    res = evaluate(model, val_loader, device, cfg, keep_samples=2 if cfg.eval.save_val_predictions else 0,
                   thresholds=thresholds, collect_stats=True)
    metric, samples = res.metric, res.samples
    # per-image, per-class area and mean probability of the out-of-fold predictions (presence-filter fitting)
    np.savez_compressed(out_dir / "oof_stats.npz", fold=fold if fold is not None else -1, **res.stats)
    summary = summarize(res, cfg.eval.sparse_max_classes)
    summary["best_epoch"] = int(torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)["epoch"])
    with open(out_dir / "val_summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    # confusion matrix, per-class IoU bar chart and example predictions
    fig_dir = out_dir / "figures"
    plot_confusion(metric.confusion(), fig_dir / "confusion_matrix.png")
    plot_per_class(metric.per_class_iou(), fig_dir / "per_class_iou.png")
    plot_predictions(samples, cfg.input.mean, cfg.input.std, fig_dir / "val_predictions.png")
    np.save(out_dir / "val_confusion.npy", metric.confusion(normalize=False))
    pp = f" | after presence filter {summary['val_official_pp']:.4f}" if "val_official_pp" in summary else ""
    log.info(f"best epoch {summary['best_epoch']} | val_official {summary['val_official']:.4f}{pp} | "
             f"dataset mIoU {summary['val_dataset_miou']:.4f} | fp/img {summary['val_fp_per_img']:.2f} "
             f"fn/img {summary['val_fn_per_img']:.2f} | sparse {summary['val_official_sparse']:.4f}")
    log.info("per-class IoU: " + format_per_class(metric))
    return summary

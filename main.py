"""Single entry point: train / eval / predict / submit / selfcheck / oof / tune-presence / build-cache / ensemble /
adverse-val / select-degraded / pseudo-label.

Examples:
    python main.py train   --config configs/e01_unet_r34.yaml --fold 0 [--debug]
    python main.py eval    --config configs/e01_unet_r34.yaml --ckpt outputs/e01_unet_r34/fold0/best.pt \
                           [--presence configs/presence/e01.json]
    python main.py predict --config configs/e01_unet_r34.yaml --ckpt outputs/e01_unet_r34/fold0/best.pt \
                           --out outputs/e01_unet_r34/fold0/test_masks [--presence configs/presence/e01.json]
    python main.py submit  --masks outputs/e01_unet_r34/fold0/test_masks --out submissions/e01.zip
    python main.py selfcheck --config configs/e01_unet_r34.yaml
    python main.py oof     --config configs/e01_unet_r34.yaml --ckpt <best.pt> --fold 0 --out oof/e01_fold0.npz
    python main.py tune-presence --oof oof/e01_fold1.npz oof/e01_fold2.npz --out configs/presence/e01.json \
                           [--check-config configs/e01_unet_r34.yaml --check-ckpt <fold0 best.pt>]
    python main.py build-cache --config configs/base.yaml --set data.cache_dir=/tmp/uav_cache
    python main.py ensemble --config configs/e08a_effb4_lovasz.yaml --ckpts <fold0 best.pt> ... <fold4 best.pt> \
                           --out <dir> [--presence configs/presence/e08a.json] [--tta hflip]
    python main.py adverse-val --config configs/e08a_effb4_lovasz.yaml --ckpt <fold0 best.pt> \
                           --presence configs/presence/e08a.json --out outputs/adverse/e08a.csv [--conditions fog:3 dust:3]
    python main.py select-degraded --config configs/base.yaml --train-percentile 2 --out configs/v4/degraded_test.json
    python main.py pseudo-label --config configs/e08a_effb4_lovasz.yaml --ckpts <fold0 best.pt> --tta hflip \
                           --ids configs/v4/degraded_test.json --presence configs/presence/e08a.json --out assets/pseudo_e08a_f0
Any config key can be overridden with --set key=value (e.g. --set train.epochs=2 data.root=/kaggle/...).
"""
import argparse
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def with_config(sp):
        sp.add_argument("--config", required=True)
        sp.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
        return sp

    t = with_config(sub.add_parser("train"))
    t.add_argument("--fold", type=int, default=0)
    t.add_argument("--debug", action="store_true", help="64 train / 32 val images, 2 epochs")
    t.add_argument("--resume", default=None)

    e = with_config(sub.add_parser("eval"))
    e.add_argument("--ckpt", required=True)
    e.add_argument("--fold", type=int, default=0)
    e.add_argument("--presence", default=None, help="presence-filter thresholds JSON")
    e.add_argument("--tta", nargs="*", default=None, help="test-time augmentation, e.g. hflip")

    pr = with_config(sub.add_parser("predict"))
    pr.add_argument("--ckpt", required=True)
    pr.add_argument("--out", required=True)
    pr.add_argument("--save-probs", action="store_true")
    pr.add_argument("--presence", default=None, help="presence-filter thresholds JSON")
    pr.add_argument("--tta", nargs="*", default=None, help="test-time augmentation, e.g. hflip")

    s = sub.add_parser("submit")
    s.add_argument("--masks", required=True)
    s.add_argument("--out", required=True)

    with_config(sub.add_parser("selfcheck"))

    o = with_config(sub.add_parser("oof"))
    o.add_argument("--ckpt", required=True)
    o.add_argument("--fold", type=int, required=True)
    o.add_argument("--out", required=True)

    tp = sub.add_parser("tune-presence")
    tp.add_argument("--oof", nargs="+", required=True)
    tp.add_argument("--out", required=True)
    tp.add_argument("--check-config", default=None)
    tp.add_argument("--check-ckpt", default=None)
    tp.add_argument("--check-fold", type=int, default=0)
    tp.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")

    with_config(sub.add_parser("build-cache"))

    en = with_config(sub.add_parser("ensemble"))
    en.add_argument("--ckpts", nargs="+", required=True)
    en.add_argument("--out", required=True)
    en.add_argument("--presence", default=None, help="presence-filter thresholds JSON")
    en.add_argument("--tta", nargs="*", default=None, help="test-time augmentation, e.g. hflip")
    en.add_argument("--weights", nargs="*", type=float, default=None, help="one per checkpoint; equal by default")

    av = with_config(sub.add_parser("adverse-val"))
    av.add_argument("--ckpt", required=True)
    av.add_argument("--out", required=True)
    av.add_argument("--fold", type=int, default=0)
    av.add_argument("--presence", default=None, help="presence-filter thresholds JSON")
    av.add_argument("--tta", nargs="*", default=None, help="test-time augmentation, e.g. hflip")
    av.add_argument("--conditions", nargs="+", default=None, help="clean, fog:3, dust:5, alt-fog:3, ... (default: all)")

    sd = with_config(sub.add_parser("select-degraded"))
    sd.add_argument("--train-percentile", type=float, default=2.0)
    sd.add_argument("--out", required=True)

    pl = with_config(sub.add_parser("pseudo-label"))
    pl.add_argument("--ckpts", nargs="+", required=True, help="teacher checkpoints (softmax averaged)")
    pl.add_argument("--ids", required=True, help="JSON from select-degraded")
    pl.add_argument("--out", required=True)
    pl.add_argument("--presence", default=None, help="presence-filter thresholds JSON")
    pl.add_argument("--tta", nargs="*", default=None, help="test-time augmentation, e.g. hflip")
    pl.add_argument("--percentile", type=float, default=50.0, help="per-class confidence percentile")
    pl.add_argument("--min-conf", type=float, default=0.6)
    return p.parse_args()


def main():
    args = parse_args()
    from src.config import load_config
    cfg = load_config(args.config, args.set) if getattr(args, "config", None) else None
    if getattr(args, "tta", None):
        cfg.eval.tta = args.tta

    if args.cmd == "train":
        from src.engine.train import train
        train(cfg, args.fold, debug=args.debug, resume=args.resume)
    elif args.cmd == "eval":
        from pathlib import Path
        from src.engine.common import get_device
        from src.engine.train import build_loaders, finalize
        from src.utils.logger import get_logger
        if args.presence:
            cfg.postprocess.presence_thresholds = args.presence
        out_dir = Path(args.ckpt).parent
        _, val_loader = build_loaders(cfg, args.fold, debug=False)
        finalize(cfg, out_dir, val_loader, get_device(), get_logger(out_dir / "train.log"), args.fold)
    elif args.cmd == "predict":
        from src.engine.predict import predict
        predict(cfg, args.ckpt, args.out, save_probs=args.save_probs, presence=args.presence)
    elif args.cmd == "submit":
        from src.engine.submit import make_submission
        make_submission(args.masks, args.out)
    elif args.cmd == "selfcheck":
        from src.engine.submit import selfcheck
        selfcheck(cfg)
    elif args.cmd == "oof":
        from src.engine.oof import dump_oof
        dump_oof(cfg, args.ckpt, args.fold, args.out)
    elif args.cmd == "tune-presence":
        from src.engine.oof import tune_presence
        check_cfg = load_config(args.check_config, args.set) if args.check_config else None
        tune_presence(args.oof, args.out, check_cfg, args.check_ckpt, args.check_fold)
    elif args.cmd == "ensemble":
        from src.engine.predict import predict_ensemble
        predict_ensemble(cfg, args.ckpts, args.out, presence=args.presence, weights=args.weights)
    elif args.cmd == "adverse-val":
        from src.engine.adverse import DEFAULT_CONDITIONS, adverse_val
        adverse_val(cfg, args.ckpt, args.out, presence=args.presence, fold=args.fold,
                    conditions=args.conditions or DEFAULT_CONDITIONS)
    elif args.cmd == "select-degraded":
        import json
        from pathlib import Path
        from src.data.degradation import select_degraded
        sel = select_degraded(cfg.data.root, args.train_percentile, cfg.data.get("cache_dir"))
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(sel, indent=1))
        print(f"{len(sel['ids'])} degraded test images (contrast < {sel['threshold']}) -> {args.out}")
    elif args.cmd == "pseudo-label":
        from src.engine.pseudo import make_pseudo_labels
        make_pseudo_labels(cfg, args.ckpts, args.ids, args.out, presence=args.presence,
                           percentile=args.percentile, min_conf=args.min_conf)
    elif args.cmd == "build-cache":
        from src.data.cache import build_cache
        build_cache(cfg.data.root, cfg.data.cache_dir)


if __name__ == "__main__":
    main()

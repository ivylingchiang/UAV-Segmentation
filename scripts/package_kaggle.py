"""Package the code as a private Kaggle dataset and prepare a GPU kernel that runs experiments.

Usage (from the repo root):
    # one session, two experiments in parallel (one per T4)
    python scripts/package_kaggle.py --name v2-b1 \
        --exp configs/e06_unet_r34_30ep.yaml:0:e06 --exp configs/e44_presence_head.yaml:0:e44
    kaggle datasets version -p build/kaggle/code -r zip -m "msg"   # upload the current code
    kaggle kernels push -p build/kaggle/kernel --accelerator NvidiaTeslaT4

    # v6: ensemble tuning, with the earlier kernels attached as checkpoint sources
    python scripts/package_kaggle.py --name v6-c16 --ensemble full --kernel-source uav-seg-v4-c7 ...
    # v7: other members; the second submission uses the previous fitted weights and thresholds
    python scripts/package_kaggle.py --name v7-c19 --ensemble full --members configs/v7/ensemble_members.json \
        --previous configs/presence/v6_ens.json --kernel-source uav-seg-v4-c7 ...
    # v8: five architectures on a 0.2 weight grid
    python scripts/package_kaggle.py --name v8-c31 --ensemble full --members configs/v8/ensemble_members_add.json \
        --steps 5 --kernel-source uav-seg-v4-c7 ...

The legacy single-experiment form (--config/--fold/--tag) still builds the E01 kernel.
Both the dataset and the kernels are private: code must not be shared with other participants.
"""
import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build" / "kaggle"
COMPETITION = "2026-ncku-ee-ml-uav-segmentation"
CODE_SLUG = "uav-seg-code"


def kaggle_username() -> str:
    out = subprocess.run([str(ROOT / ".venv" / "bin" / "kaggle"), "config", "view"],
                         capture_output=True, text=True, check=True).stdout
    for line in out.splitlines():
        if "username:" in line:
            return line.split("username:")[1].strip()
    raise RuntimeError("Kaggle username not configured")


def build_code_dataset(user: str) -> Path:
    out = BUILD / "code"
    shutil.rmtree(out, ignore_errors=True)
    pkg = out / "uav_seg"
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "eda", "analysis")
    shutil.copytree(ROOT / "src", pkg / "src", ignore=ignore)
    shutil.copytree(ROOT / "configs", pkg / "configs")
    for f in ("main.py", "requirements.txt"):
        shutil.copy2(ROOT / f, pkg / f)
    meta = {"title": CODE_SLUG, "id": f"{user}/{CODE_SLUG}", "licenses": [{"name": "other"}]}
    (out / "dataset-metadata.json").write_text(json.dumps(meta, indent=1))
    return out


def parse_exp(spec: str) -> dict:
    """config[:fold[:tag]]"""
    parts = spec.split(":")
    config, fold = parts[0], int(parts[1]) if len(parts) > 1 else 0
    tag = parts[2] if len(parts) > 2 else Path(config).stem.split("_")[0]
    return {"config": config, "fold": fold, "tag": tag, "overrides": []}


def build_kernel(user: str, slug: str, experiments: list[dict], extra_datasets: list[str] = (),
                 ensemble: str | None = None, kernel_sources: list[str] = (), members: str | None = None,
                 previous: str | None = None, steps: int | None = None) -> Path:
    out = BUILD / "kernel"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    script = (ROOT / "kaggle" / "run_experiment.py").read_text()
    start = script.index("EXPERIMENTS = ")
    end = script.index("\n", start)
    script = script[:start] + f"EXPERIMENTS = {experiments!r}" + script[end:]
    if ensemble:
        script = script.replace("\nENSEMBLE = None\n", f"\nENSEMBLE = {ensemble!r}\n")
    if members:
        script = re.sub(r"\nMEMBERS = .*\n", f"\nMEMBERS = {members!r}\n", script, count=1)
    if previous:
        script = script.replace("\nPREVIOUS = None\n", f"\nPREVIOUS = {previous!r}\n")
    if steps:
        script = script.replace("\nSTEPS = None\n", f"\nSTEPS = {steps!r}\n")
    (out / "run_experiment.py").write_text(script)
    meta = {
        "id": f"{user}/{slug}",
        "title": slug,
        "code_file": "run_experiment.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,          # pip install smp + ImageNet weights
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [f"{user}/{CODE_SLUG}"] + [f"{user}/{d}" for d in extra_datasets],
        "competition_sources": [COMPETITION],
        "kernel_sources": [f"{user}/{k}" for k in kernel_sources],
        "model_sources": [],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", action="append", default=[], help="config[:fold[:tag]]; repeat for several")
    ap.add_argument("--name", default=None, help="session name; kernel slug becomes uav-seg-<name>")
    ap.add_argument("--config", default="configs/e01_unet_r34.yaml")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--tag", default="e01")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--extra-dataset", action="append", default=[],
                    help="another private dataset of this user to attach (e.g. uav-seg-v4-assets)")
    ap.add_argument("--ensemble", choices=["check", "full", "arms"], default=None, help="v6: ensemble tuning instead of training; v7 arms: fold variants")
    ap.add_argument("--kernel-source", action="append", default=[], help="earlier kernel whose outputs are attached")
    ap.add_argument("--members", default=None, help="v7: ensemble members JSON (default configs/v6/ensemble_members.json)")
    ap.add_argument("--previous", default=None,
                    help="v7: thresholds JSON whose meta.weights give the second submission (instead of equal weights)")
    ap.add_argument("--steps", type=int, default=None,
                    help="v8: weight grid of the ensemble collect step in multiples of 1/steps (default 10)")
    args = ap.parse_args()

    if args.ensemble:
        experiments, slug = [], f"uav-seg-{args.name}"
    elif args.exp:
        experiments = [parse_exp(s) for s in args.exp]
        slug = f"uav-seg-{args.name or experiments[0]['tag']}"
    else:   # legacy single-experiment form used for E01
        experiments = [{"config": args.config, "fold": args.fold, "tag": args.tag, "overrides": args.set}]
        slug = f"uav-seg-{args.tag}-fold{args.fold}"
    for e in experiments:
        e["overrides"] = e["overrides"] or list(args.set)
    user = kaggle_username()
    code = build_code_dataset(user)
    kernel = build_kernel(user, slug.replace("_", "-"), experiments, args.extra_dataset, args.ensemble, args.kernel_source,
                          args.members, args.previous, args.steps)
    print(f"code dataset: {code}\nkernel: {kernel} ({slug})")
    for e in experiments:
        print(f"  {e}")


if __name__ == "__main__":
    main()

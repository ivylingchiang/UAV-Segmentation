"""Kaggle Notebook entry: run one or more experiments in a single GPU session.

Runs inside a Kaggle kernel with two inputs attached:
  - the private code dataset (contains main.py, src/, configs/)
  - the competition data (contains UAV_dataset/)
Steps: check GPUs -> install smp -> decode the dataset into a memmap cache (/tmp) ->
run the experiments, one per GPU in parallel (a GPU takes the next queued experiment when it
finishes) -> each experiment: train (writes OOF stats), predict the test set, zip the masks ->
delete last.pt to keep the output small. Everything lands in /kaggle/working.
EXPERIMENTS is filled in by scripts/package_kaggle.py.

ENSEMBLE mode (v6, also set by package_kaggle.py) trains nothing: the checkpoints come from earlier
kernels attached as kernel_sources. "check" scores the fold-0 ensemble with the old thresholds;
"full" fits weights and thresholds on all folds (src/engine/ensemble_tune.py) and writes the
submissions of the 15-model ensemble with the fitted and with the previous settings: equal weights and
BASELINE_TH, or (v7) the weights and thresholds of PREVIOUS. MEMBERS and PREVIOUS are set by
package_kaggle.py; output names start with run_version(MEMBERS) (v6, v7, v7s2).
STEPS (v8, set by package_kaggle.py --steps) is the weight-grid resolution of collect; None keeps the
default 0.1 grid. Five architectures need a coarser grid (1001 points at 0.1, 126 at 0.2).
"arms" (v7) scores the fixed fold variants of ARMS (other members, upscaled TTA; ensemble_tune.py arms),
one job per GPU, and writes no submission.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import threading
import zipfile
from pathlib import Path

EXPERIMENTS = [{"config": "configs/e01_unet_r34.yaml", "fold": 0, "tag": "e01", "overrides": []}]
ENSEMBLE = None
MEMBERS = "configs/v6/ensemble_members.json"
PREVIOUS = None
STEPS = None
ARMS = "configs/v7/fold0_arms.json"
BASELINE_TH = "configs/presence/v4_f0_tta.json"

WORK = Path("/kaggle/working")
CODE = WORK / "code"
CACHE = Path("/tmp/uav_cache")
WORKERS_PER_RUN = 2          # 4 CPUs shared by two training processes


def run(cmd, cwd=None, env=None, prefix=""):
    """Run a command, streaming its output with a prefix; raise on failure."""
    print(f"{prefix}+ {' '.join(map(str, cmd))}", flush=True)
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1)
    for line in proc.stdout:
        print(f"{prefix}{line}", end="", flush=True)
    if proc.wait() != 0:
        raise RuntimeError(f"{prefix}command failed with exit code {proc.returncode}")


def check_gpus() -> int:
    """Abort early instead of silently training on CPU for hours."""
    import torch
    print(f"torch {torch.__version__}, cuda available: {torch.cuda.is_available()}, "
          f"devices: {torch.cuda.device_count()}", flush=True)
    if not torch.cuda.is_available():
        raise SystemExit("No GPU attached to this session (check the accelerator setting and "
                         "that the Kaggle account is phone-verified).")
    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}", flush=True)
    return torch.cuda.device_count()


def find_code_dir() -> Path:
    hits = glob.glob("/kaggle/input/**/main.py", recursive=True)
    if not hits:
        for z in glob.glob("/kaggle/input/**/*.zip", recursive=True):
            with zipfile.ZipFile(z) as f:
                if any(n.endswith("main.py") for n in f.namelist()):
                    f.extractall(WORK / "code_zip")
        hits = glob.glob(str(WORK / "code_zip/**/main.py"), recursive=True)
    if not hits:
        raise FileNotFoundError("main.py not found in /kaggle/input")
    return Path(hits[0]).parent


def find_data_root() -> Path:
    for d in glob.glob("/kaggle/input/**/UAV_dataset", recursive=True):
        if (Path(d) / "train" / "imgs").is_dir():
            return Path(d)
    raise FileNotFoundError("UAV_dataset not found in /kaggle/input")


def copy_assets() -> None:
    """v4: the private assets dataset (marker file v4_assets.json: E08a checkpoint, pseudo-labels)
    is copied to code/assets/, where the v4 configs expect it. Zipped folders are extracted."""
    hits = glob.glob("/kaggle/input/**/v4_assets.json", recursive=True)
    if not hits:
        return
    dst = CODE / "assets"
    shutil.copytree(Path(hits[0]).parent, dst, dirs_exist_ok=True)
    for z in dst.glob("*.zip"):
        with zipfile.ZipFile(z) as f:
            f.extractall(dst / z.stem if not any("/" in n for n in f.namelist()) else dst)
        z.unlink()
    print(f"assets: {Path(hits[0]).parent} -> {dst}: {sorted(p.name for p in dst.iterdir())}", flush=True)


def exp_name(cfg: str) -> str:
    return subprocess.run([sys.executable, "-c", f"from src.config import load_config; "
                           f"print(load_config({cfg!r}).exp_name)"],
                          cwd=CODE, check=True, capture_output=True, text=True).stdout.strip()


def distill_members(cfg: str) -> str:
    """v8: the config's distill.members JSON, or "" when distillation is off."""
    return subprocess.run([sys.executable, "-c", f"from src.config import load_config; "
                           f"d = load_config({cfg!r}).get('distill'); print(d.members if d and d.weight else '')"],
                          cwd=CODE, check=True, capture_output=True, text=True).stdout.strip()


def attach_teachers(cfg: str, fold: int, tag: str) -> list[str]:
    """v8 (E31): point distill.members at the teacher checkpoints of this fold in the attached kernel
    outputs (same lookup as the ensemble mode). Only this fold's entries are resolved, so only the
    kernels holding them need to be attached."""
    members = distill_members(cfg)
    if not members:
        return []
    spec = json.loads((CODE / members).read_text())
    spec = attached_members({arch: {str(fold): folds[str(fold)]} for arch, folds in spec.items()})
    path = WORK / f"distill_members_{tag}_f{fold}.json"
    path.write_text(json.dumps(spec, indent=1))
    print(f"[{tag} f{fold}] distill teachers: {spec}", flush=True)
    return [f"distill.members={path}"]


def run_experiment(exp: dict, gpu: int, common: list[str]):
    prefix = f"[gpu{gpu} {exp['tag']} f{exp['fold']}] "
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    py, cfg, fold = [sys.executable, "main.py"], exp["config"], exp["fold"]
    sets = ["--set", *common, *exp.get("overrides", []), *attach_teachers(cfg, fold, exp["tag"])]
    run(py + ["train", "--config", cfg, "--fold", str(fold)] + sets, cwd=CODE, env=env, prefix=prefix)
    out_dir = WORK / "outputs" / exp_name(cfg) / f"fold{fold}"
    run(py + ["predict", "--config", cfg, "--ckpt", str(out_dir / "best.pt"),
              "--out", str(out_dir / "test_masks")] + sets, cwd=CODE, env=env, prefix=prefix)
    shutil.make_archive(str(out_dir / "test_masks"), "zip", out_dir / "test_masks")
    shutil.rmtree(out_dir / "test_masks")
    (out_dir / "last.pt").unlink(missing_ok=True)       # best.pt (EMA weights) is enough for inference
    summary = json.loads((out_dir / "val_summary.json").read_text())
    print(f"{prefix}DONE val_official {summary['val_official']:.4f} "
          f"fp/img {summary['val_fp_per_img']:.2f} best_epoch {summary['best_epoch']}", flush=True)


def run_queue(jobs: list, worker, n_gpus: int) -> list[str]:
    """One thread per GPU; a GPU takes the next job when it finishes. Returns the failures."""
    queue = list(jobs)
    lock, errors = threading.Lock(), []

    def gpu_worker(gpu: int):
        while True:
            with lock:
                if not queue:
                    return
                job = queue.pop(0)
            try:
                worker(job, gpu)
            except Exception as e:     # keep the other GPU running
                errors.append(f"{job}: {e}")
                print(f"[gpu{gpu}] FAILED {job}: {e}", flush=True)

    threads = [threading.Thread(target=gpu_worker, args=(g,)) for g in range(min(n_gpus, len(jobs)))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return errors


def attached_members(spec: dict | None = None) -> dict:
    """The members JSON with each checkpoint path replaced by where its kernel output is mounted."""
    spec = spec or json.loads((CODE / MEMBERS).read_text())
    for folds in spec.values():
        for fold, entry in folds.items():
            cfg, path = entry.split(":", 1)
            suffix = path.split("/outputs/", 1)[1]          # <exp>/fold<k>/best.pt
            hits = glob.glob(f"/kaggle/input/**/{suffix}", recursive=True)
            if ENSEMBLE == "check" and fold != "0":
                continue
            if not hits:
                raise FileNotFoundError(suffix)
            folds[fold] = f"{cfg}:{hits[0]}"
    return spec


def run_arms(common: list[str], n_gpus: int) -> list[str]:
    spec = json.loads((CODE / ARMS).read_text())
    out = WORK / "outputs" / "arms"
    out.mkdir(parents=True, exist_ok=True)
    members = attached_members(spec["members"])

    def job(name: str, gpu: int):
        path = out / f"{name}_spec.json"
        path.write_text(json.dumps({"members": members, "arms": spec["jobs"][name]}, indent=1))
        run([sys.executable, "-m", "src.engine.ensemble_tune", "arms", "--spec", str(path), "--thresholds",
             spec["thresholds"], "--fold", str(spec["fold"]), "--out", str(out / f"{name}.json"), "--set", *common],
            cwd=CODE, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}, prefix=f"[gpu{gpu} {name}] ")

    return run_queue(list(spec["jobs"]), job, n_gpus)


def run_version(members: str) -> str:
    """Output prefix: the members file's folder plus any suffix of its name, so that
    configs/v7/ensemble_members_s2.json writes v7s2_ens.json and does not overwrite v7_ens.json."""
    path = Path(members)
    return path.parent.name + path.stem.removeprefix("ensemble_members").strip("_")


def run_ensemble(common: list[str], n_gpus: int) -> list[str]:
    folds = [0] if ENSEMBLE == "check" else list(range(5))
    out = WORK / "outputs" / "ensemble"
    oof = out / "oof"
    oof.mkdir(parents=True, exist_ok=True)
    spec = attached_members()
    members = out / "members.json"
    members.write_text(json.dumps(spec, indent=1))
    tune = [sys.executable, "-m", "src.engine.ensemble_tune"]

    def on_gpu(cmd: list, gpu: int, prefix: str):
        run(cmd, cwd=CODE, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}, prefix=f"[gpu{gpu} {prefix}] ")

    steps = ["--steps", str(STEPS)] if STEPS else []
    errors = run_queue(folds, lambda f, g: on_gpu(tune + ["collect", "--members", str(members), "--folds", str(f),
                                                          *steps, "--out", str(oof), "--set", *common],
                                                  g, f"collect f{f}"), n_gpus)
    if errors:
        return errors
    version = run_version(MEMBERS)
    final = out / f"{version}_ens.json"
    if ENSEMBLE == "full":
        run(tune + ["select", "--dir", str(oof), "--baseline", BASELINE_TH, "--out", str(final)], cwd=CODE, prefix="[select] ")
    errors = run_queue(folds, lambda f, g: on_gpu(tune + ["exact", "--members", str(members), "--dir", str(oof),
                                                          "--baseline", BASELINE_TH, "--folds", str(f),
                                                          "--out", str(out / f"exact_f{f}.json"), "--set", *common],
                                                  g, f"exact f{f}"), n_gpus)
    if errors:
        return errors
    scores = {f: json.loads((out / f"exact_f{f}.json").read_text())[str(f)] for f in folds}
    means = {k: sum(s[k] for s in scores.values()) / len(scores) for k in scores[folds[0]]}
    (out / "exact.json").write_text(json.dumps({"folds": scores, "mean": means}, indent=1))
    print(f"exact {scores}\nmean {means}", flush=True)
    if ENSEMBLE != "full":
        return []

    fitted = json.loads(final.read_text())["meta"]
    ckpts = [folds_[str(f)] for folds_ in spec.values() for f in folds]
    arch_weights = [w / len(folds) for w in fitted["weights"] for _ in folds]
    tag = f"{version}_ens{len(ckpts)}"
    runs = {f"{tag}_tuned": (str(final), arch_weights)}
    if PREVIOUS:
        prev = json.loads((CODE / PREVIOUS).read_text())["meta"]["weights"]
        if len(prev) != len(spec):
            raise ValueError(f"PREVIOUS {PREVIOUS} has {len(prev)} weights for {len(spec)} architectures")
        runs[f"{tag}_prev"] = (PREVIOUS, [w / len(folds) for w in prev for _ in folds])
    else:
        runs[f"{tag}_equal"] = (BASELINE_TH, [1.0] * len(ckpts))

    def predict_run(name: str, gpu: int):
        presence, weights = runs[name]
        on_gpu([sys.executable, "main.py", "ensemble", "--config", "configs/e08_effb4_lovasz_40ep.yaml", "--ckpts", *ckpts,
                "--out", str(out / name), "--presence", presence, "--tta", "hflip",
                "--weights", *map(str, weights), "--set", *common], gpu, name)
        on_gpu([sys.executable, "main.py", "submit", "--masks", str(out / name), "--out", str(out / f"{name}.zip")], gpu, name)
        shutil.rmtree(out / name)

    return run_queue(list(runs), predict_run, n_gpus)


def main():
    n_gpus = check_gpus()
    src_code, data_root = find_code_dir(), find_data_root()
    print(f"code: {src_code}\ndata: {data_root}", flush=True)
    shutil.copytree(src_code, CODE, dirs_exist_ok=True)   # input datasets are read-only
    copy_assets()
    run([sys.executable, "-m", "pip", "install", "-q", "segmentation-models-pytorch>=0.3.4",
         "timm>=1.0.20"])                                  # v9: DINOv3 weights (ConvNeXt, ViT) need timm 1.0.20

    common = [f"data.root={data_root}", f"output_dir={WORK / 'outputs'}", f"data.num_workers={WORKERS_PER_RUN}"]
    try:
        run([sys.executable, "main.py", "build-cache", "--config", "configs/base.yaml", "--set",
             f"data.root={data_root}", f"data.cache_dir={CACHE}"], cwd=CODE, prefix="[cache] ")
        common.append(f"data.cache_dir={CACHE}")
    except RuntimeError as e:          # e.g. not enough disk space: fall back to reading PNGs
        print(f"cache unavailable ({e}); reading PNG files directly", flush=True)

    if ENSEMBLE == "arms":
        errors = run_arms(common, n_gpus)
    elif ENSEMBLE:
        errors = run_ensemble(common, n_gpus)
    else:
        errors = run_queue(EXPERIMENTS, lambda exp, gpu: run_experiment(exp, gpu, common), n_gpus)
    shutil.rmtree(CODE, ignore_errors=True)
    shutil.rmtree(WORK / "code_zip", ignore_errors=True)
    print("done:", sorted(os.listdir(WORK)), "errors:", errors, flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

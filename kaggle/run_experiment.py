"""Kaggle Notebook entry: run one or more experiments in a single GPU session.

Runs inside a Kaggle kernel with two inputs attached:
  - the private code dataset (contains main.py, src/, configs/)
  - the competition data (contains UAV_dataset/)
Steps: check GPUs -> install smp -> decode the dataset into a memmap cache (/tmp) ->
run the experiments, one per GPU in parallel (a GPU takes the next queued experiment when it
finishes) -> each experiment: train (writes OOF stats), predict the test set, zip the masks ->
delete last.pt to keep the output small. Everything lands in /kaggle/working.
EXPERIMENTS is filled in by scripts/package_kaggle.py.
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


def run_experiment(exp: dict, gpu: int, common: list[str]):
    prefix = f"[gpu{gpu} {exp['tag']} f{exp['fold']}] "
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    py, cfg, fold = [sys.executable, "main.py"], exp["config"], exp["fold"]
    sets = ["--set", *common, *exp.get("overrides", [])]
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


def main():
    n_gpus = check_gpus()
    src_code, data_root = find_code_dir(), find_data_root()
    print(f"code: {src_code}\ndata: {data_root}", flush=True)
    shutil.copytree(src_code, CODE, dirs_exist_ok=True)   # input datasets are read-only
    copy_assets()
    run([sys.executable, "-m", "pip", "install", "-q", "segmentation-models-pytorch>=0.3.4"])

    common = [f"data.root={data_root}", f"output_dir={WORK / 'outputs'}", f"data.num_workers={WORKERS_PER_RUN}"]
    try:
        run([sys.executable, "main.py", "build-cache", "--config", "configs/base.yaml", "--set",
             f"data.root={data_root}", f"data.cache_dir={CACHE}"], cwd=CODE, prefix="[cache] ")
        common.append(f"data.cache_dir={CACHE}")
    except RuntimeError as e:          # e.g. not enough disk space: fall back to reading PNGs
        print(f"cache unavailable ({e}); reading PNG files directly", flush=True)

    queue = list(EXPERIMENTS)
    lock, errors = threading.Lock(), []

    def gpu_worker(gpu: int):
        while True:
            with lock:
                if not queue:
                    return
                exp = queue.pop(0)
            try:
                run_experiment(exp, gpu, common)
            except Exception as e:     # keep the other GPU running
                errors.append(f"{exp['tag']} fold {exp['fold']}: {e}")
                print(f"[gpu{gpu}] FAILED {exp['tag']} fold {exp['fold']}: {e}", flush=True)

    threads = [threading.Thread(target=gpu_worker, args=(g,)) for g in range(min(n_gpus, len(EXPERIMENTS)))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    shutil.rmtree(CODE, ignore_errors=True)
    shutil.rmtree(WORK / "code_zip", ignore_errors=True)
    print("done:", sorted(os.listdir(WORK)), "errors:", errors, flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""Kaggle kernel (v10-b): Adverse-Val for the augmentation ablation checkpoints.

Evaluates the fold-0 checkpoints of E06 (seed 42 and 7), E61 (crop + flip) and E60 (crop only) on the clean
fold-0 validation set and on the synthetic weather conditions of report Table 8 (fog / dust severity 3 and the
alt variants). Raw scores, no presence filter, no TTA, the same as report Table 7. The checkpoints come from the
attached kernels uav-seg-v2-b1, uav-seg-v2-b3 and uav-seg-v10-a-p100; no training happens here.

Path discovery and the GPU check follow kaggle/run_experiment.py.
"""
import glob
import shutil
import subprocess
import sys
import threading
import zipfile
from pathlib import Path

WORK = Path("/kaggle/working")
CODE = WORK / "code"
OUT = WORK / "outputs" / "adverse"
CONDITIONS = ["clean", "fog:3", "dust:3", "alt-fog:3", "alt-dust:3"]
RUNS = [  # (name, config, checkpoint suffix under an attached kernel's outputs/)
    ("e06", "configs/e06_unet_r34_30ep.yaml", "e06_unet_r34_30ep/fold0/best.pt"),
    ("e06s7", "configs/e06s7_unet_r34_30ep.yaml", "e06s7_unet_r34_30ep/fold0/best.pt"),
    ("e61", "configs/e61_r34_30ep_fliponly.yaml", "e61_r34_30ep_fliponly/fold0/best.pt"),
    ("e60", "configs/e60_r34_30ep_noaug.yaml", "e60_r34_30ep_noaug/fold0/best.pt"),
]


def run(cmd, cwd=None, env=None, prefix=""):
    print(f"{prefix}+ {' '.join(map(str, cmd))}", flush=True)
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1)
    for line in proc.stdout:
        print(f"{prefix}{line}", end="", flush=True)
    if proc.wait() != 0:
        raise RuntimeError(f"{prefix}command failed with exit code {proc.returncode}")


def check_gpus() -> int:
    import torch
    print(f"torch {torch.__version__}, cuda available: {torch.cuda.is_available()}, "
          f"devices: {torch.cuda.device_count()}", flush=True)
    if not torch.cuda.is_available():
        raise SystemExit("No GPU attached to this session.")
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


def find_ckpt(suffix: str) -> str:
    hits = glob.glob(f"/kaggle/input/**/{suffix}", recursive=True)
    if not hits:
        raise FileNotFoundError(suffix)
    return hits[0]


def main():
    import os
    n_gpus = check_gpus()
    src_code, data_root = find_code_dir(), find_data_root()
    print(f"code: {src_code}\ndata: {data_root}", flush=True)
    shutil.copytree(src_code, CODE, dirs_exist_ok=True)
    run([sys.executable, "-m", "pip", "install", "-q", "segmentation-models-pytorch>=0.3.4", "timm>=1.0.20"])
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(name, cfg, find_ckpt(suffix)) for name, cfg, suffix in RUNS]   # fail early if one is missing
    errors, lock = [], threading.Lock()

    def worker(gpu: int):
        while True:
            with lock:
                if not jobs:
                    return
                name, cfg, ckpt = jobs.pop(0)
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
            try:
                run([sys.executable, "main.py", "adverse-val", "--config", cfg, "--ckpt", ckpt,
                     "--out", str(OUT / f"{name}.csv"), "--conditions", *CONDITIONS,
                     "--set", f"data.root={data_root}", f"output_dir={WORK / 'outputs'}", "data.num_workers=2"],
                    cwd=CODE, env=env, prefix=f"[gpu{gpu} {name}] ")
            except Exception as e:  # keep the other runs going
                with lock:
                    errors.append(f"{name}: {e}")

    threads = [threading.Thread(target=worker, args=(g,)) for g in range(min(n_gpus, len(jobs)))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    shutil.rmtree(CODE, ignore_errors=True)
    shutil.rmtree(WORK / "code_zip", ignore_errors=True)
    print("done:", sorted(os.listdir(OUT)), "errors:", errors, flush=True)


if __name__ == "__main__":
    main()

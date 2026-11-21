"""Build the Moodle submission zip: <student id>_<name>_HW2.zip.

Layout required by the assignment (a different layout costs 10 points):
    report.pdf
    code/   Python code, configs, tests, scripts, README
            code/docs/report_full.pdf  complete 43-page report (all nine rounds)
            code/docs/dev/             development notes per round (Chinese)
    fig/    execution logs, metrics, and figures of the training / evaluation runs

Only git-tracked files are packed, so checkpoints, OOF arrays, datasets and the
virtual environment are never included.

Usage (from the repo root, after `make -C report`):
    python scripts/package_moodle.py                     # -> build/N26150728_江佩霖_HW2.zip
    python scripts/package_moodle.py --with-predictions  # also pack val_predictions.png (~260 MB more)
    python scripts/package_moodle.py --record            # also keep a copy and a manifest in moodle_submission/
"""
import hashlib
import shutil
import argparse
import subprocess
import unicodedata
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDENT_ID = "N26150728"
STUDENT_NAME = "江佩霖"

# code/: everything needed to run the pipeline (paths relative to the repo root)
CODE_PATHS = ["main.py", "requirements.txt", "pytest.ini", "README.md",
              "configs", "src", "tests", "scripts", "kaggle"]
# code/docs/: the full report and the development notes
FULL_REPORT = "report/archive/full_v1/report_full.pdf"
DOCS_PATHS = ["dev"]
RECORD_DIR = "moodle_submission"
# Private strings (lab host alias, account names, ...) that must never be packed, one per line.
# The file is git-ignored, so the strings themselves never enter the repo or the zip.
BLOCKLIST = ".package_blocklist"
# fig/: run outputs; numeric arrays (OOF probabilities, cached stats) are not logs
FIG_PATHS = ["outputs", "submissions/log.csv"]
FIG_SKIP_SUFFIXES = {".npy", ".npz", ".pt"}
# Extra screenshots placed directly at the top of fig/
SCREENSHOTS = ["report/figures/fig_kaggle_submissions.png",
               "report/figures/fig_kaggle_leaderboard.png"]


def tracked(paths):
    """Return the git-tracked files under the given paths, relative to the repo root."""
    out = subprocess.run(["git", "ls-files", "-z", "--", *paths], cwd=ROOT,
                         check=True, capture_output=True, text=True).stdout
    return [p for p in out.split("\0") if p and "__pycache__" not in p]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="build")
    ap.add_argument("--with-predictions", action="store_true",
                    help="include the per-fold val_predictions.png grids")
    ap.add_argument("--record", action="store_true",
                    help=f"copy the zip and write a file manifest to {RECORD_DIR}/ (tracked in git)")
    args = ap.parse_args()

    report = ROOT / "report" / "report.pdf"
    if not report.exists():
        raise SystemExit("report/report.pdf is missing; run `make -C report` first")
    missing = [s for s in SCREENSHOTS if not (ROOT / s).exists()]
    if missing:
        print(f"WARNING: screenshot not found, fig/ will not contain it: {missing}")

    entries = [(report, "report.pdf")]
    entries += [(ROOT / p, f"code/{p}") for p in tracked(CODE_PATHS)]
    entries.append((ROOT / FULL_REPORT, "code/docs/report_full.pdf"))
    entries += [(ROOT / p, f"code/docs/{p}") for p in tracked(DOCS_PATHS)]
    for p in tracked(FIG_PATHS):
        if Path(p).suffix in FIG_SKIP_SUFFIXES:
            continue
        if not args.with_predictions and Path(p).name == "val_predictions.png":
            continue
        entries.append((ROOT / p, f"fig/{p}"))
    entries += [(ROOT / s, f"fig/{Path(s).name}") for s in SCREENSHOTS if (ROOT / s).exists()]

    check_blocklist(entries)

    name = unicodedata.normalize("NFC", f"{STUDENT_ID}_{STUDENT_NAME}_HW2.zip")
    out = ROOT / args.out_dir / name
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for src, arc in entries:
            if not src.is_file():  # tracked but deleted in the working tree
                print(f"skip (not on disk): {arc}")
                continue
            zf.write(src, unicodedata.normalize("NFC", arc))

    if args.record:
        record(out, entries)

    counts = {}
    for _, arc in entries:
        top = arc.split("/")[0]
        counts[top] = counts.get(top, 0) + 1
    print(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size / 2**20:.1f} MB)")
    for k, v in sorted(counts.items()):
        print(f"  {k}: {v} files")


def check_blocklist(entries):
    """Abort if any packed text file contains a string listed in the local blocklist."""
    path = ROOT / BLOCKLIST
    if not path.exists():
        print(f"WARNING: {BLOCKLIST} not found; private strings are not checked")
        return
    words = [w.strip().lower() for w in path.read_text(encoding="utf-8").splitlines()
             if w.strip() and not w.startswith("#")]
    hits = []
    for src, arc in entries:
        if not src.is_file() or src.suffix.lower() in {".png", ".jpg", ".pdf", ".zip", ".npz", ".npy"}:
            continue
        text = src.read_bytes().decode("utf-8", errors="ignore").lower()
        hits += [arc for w in words if w in text]
    if hits:
        raise SystemExit("blocked strings found, nothing written:\n  " + "\n  ".join(sorted(set(hits))))


def record(zip_path, entries):
    """Keep the submitted zip and a manifest (path, size, sha256 of every member) in the repo."""
    dst = ROOT / RECORD_DIR
    dst.mkdir(exist_ok=True)
    shutil.copy2(zip_path, dst / zip_path.name)
    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    lines = [f"# {zip_path.name}", f"sha256 {digest}", f"size {zip_path.stat().st_size} bytes", "",
             "member\tbytes\tsha256"]
    for src, arc in entries:
        if src.is_file():
            lines.append(f"{arc}\t{src.stat().st_size}\t{hashlib.sha256(src.read_bytes()).hexdigest()}")
    (dst / "MANIFEST.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"recorded {dst.relative_to(ROOT)}/{zip_path.name} and MANIFEST.tsv")


if __name__ == "__main__":
    main()

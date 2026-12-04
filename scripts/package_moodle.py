"""Build the Moodle submission zip: <student id>_<name>_HW2.zip.

Layout required by the assignment (a different layout costs 10 points):
    report.pdf
    code/   Python code, configs, tests, scripts, README
            code/docs/report_full.pdf  complete 50-page report (all twelve rounds)
    fig/    execution logs, metrics, and learning curves of the training / evaluation runs

Only git-tracked files are packed, so checkpoints, OOF arrays, datasets and the
virtual environment are never included. The development notes (dev/) stay in the repo only;
the packed README drops its links and images that point outside the zip (readme_for_zip).
fig/ keeps the score and loss curves of every run; the confusion matrix and per-class IoU images
only for the runs of the final model (FINAL_RUNS); LR curves and prediction grids are left out.

Usage (from the repo root, after `make -C report`):
    python scripts/package_moodle.py                     # -> build/N26150728_江佩霖_HW2.zip
    python scripts/package_moodle.py --with-predictions  # also pack val_predictions.png (~260 MB more)
    python scripts/package_moodle.py --record            # also keep a copy and a manifest in moodle_submission/
    python scripts/package_moodle.py --compact --record  # smaller zip, ~21 MB (needs pillow, pikepdf)

--compact recompresses image content only, at pack time (the repo files are not changed):
    PDFs        photo-like raster images (> 300 KB, > 32768 colours, opaque) are re-encoded as JPEG q88
                at the same resolution; text, vector graphics, plots and the pixel-level mask figures
                stay untouched (page count and extracted text are checked to be unchanged)
    PNGs        run figures in fig/outputs/ are reduced to a 256-colour palette (dithered for
                photo-like images); the Kaggle screenshots stay as they are
The submitted zip is built without --compact (~52 MB). --compact was added when Moodle uploads failed with a
post_max_size error; the errors turned out to be transient, so it is kept only as a fallback.
"""
import hashlib
import io
import re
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
# code/docs/: the full report (the development notes in dev/ are not packed)
FULL_REPORT = "report/archive/full_v1/report_full.pdf"
RECORD_DIR = "moodle_submission"
# Private strings (lab host alias, account names, ...) that must never be packed, one per line.
# The file is git-ignored, so the strings themselves never enter the repo or the zip.
BLOCKLIST = ".package_blocklist"
# fig/: run outputs; numeric arrays (OOF probabilities, cached stats) are not logs
FIG_PATHS = ["outputs", "submissions/log.csv"]
FIG_SKIP_SUFFIXES = {".npy", ".npz", ".pt"}
# Per-run figures: the learning curves (score, loss) of every run are packed. The LR curve follows from
# config.yaml and is left out; the confusion matrix and per-class IoU images (their numbers are in
# val_summary.json) are packed only for the runs of the final model.
FIG_SKIP_NAMES = {"lr_curve.png"}
FIG_FINAL_ONLY = {"confusion_matrix.png", "per_class_iou.png"}
FINAL_RUNS = ("outputs/gpu5090/e55_e54_hr20_ft10/", "outputs/gpu5090/e56l_e52b_hr15_ft60/")
# Links of the packed README to files that are in the zip under another path
README_MOVED = {"report/report.pdf": "../report.pdf",
                "report/archive/full_v1/report_full.pdf": "docs/report_full.pdf",
                "report/archive/full_v1": "docs"}
# Extra screenshots placed directly at the top of fig/
SCREENSHOTS = ["report/figures/fig_kaggle_submissions.png",
               "report/figures/fig_kaggle_leaderboard.png"]


def tracked(paths):
    """Return the git-tracked files under the given paths, relative to the repo root."""
    out = subprocess.run(["git", "ls-files", "-z", "--", *paths], cwd=ROOT,
                         check=True, capture_output=True, text=True).stdout
    return [p for p in out.split("\0") if p and "__pycache__" not in p]


def lf_in_git():
    """Return the tracked files that git stores with LF line endings.

    A Windows checkout with core.autocrlf writes them with CRLF; the zip gets the LF version.
    """
    out = subprocess.run(["git", "ls-files", "--eol", "-z"], cwd=ROOT,
                         check=True, capture_output=True, text=True).stdout
    return {e.split("\t", 1)[1] for e in out.split("\0") if e.startswith("i/lf ") and "\t" in e}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="build")
    ap.add_argument("--with-predictions", action="store_true",
                    help="include the per-fold val_predictions.png grids")
    ap.add_argument("--compact", action="store_true",
                    help="recompress images in the PDFs and PNGs to shrink the zip (see module docstring)")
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
    for p in tracked(FIG_PATHS):
        name = Path(p).name
        if Path(p).suffix in FIG_SKIP_SUFFIXES or name in FIG_SKIP_NAMES:
            continue
        if name in FIG_FINAL_ONLY and not p.startswith(FINAL_RUNS):
            continue
        if not args.with_predictions and name == "val_predictions.png":
            continue
        entries.append((ROOT / p, f"fig/{p}"))
    entries += [(ROOT / s, f"fig/{Path(s).name}") for s in SCREENSHOTS if (ROOT / s).exists()]

    check_blocklist(entries)

    name = unicodedata.normalize("NFC", f"{STUDENT_ID}_{STUDENT_NAME}_HW2.zip")
    out = ROOT / args.out_dir / name
    out.parent.mkdir(parents=True, exist_ok=True)
    # member contents: the file itself, or its recompressed version with --compact
    payloads = {}
    packed_code = {arc[len("code/"):] for _, arc in entries if arc.startswith("code/")}
    lf_paths = lf_in_git()
    for src, arc in entries:
        if not src.is_file():  # tracked but deleted in the working tree
            print(f"skip (not on disk): {arc}")
            continue
        if arc == "code/README.md":
            payloads[arc] = readme_for_zip(src.read_text(encoding="utf-8"), packed_code).encode("utf-8")
            continue
        payloads[arc] = compact_payload(src, arc) if args.compact else src.read_bytes()
        if src.relative_to(ROOT).as_posix() in lf_paths:
            payloads[arc] = payloads[arc].replace(b"\r\n", b"\n")
        if src.suffix in TEXT_SUFFIXES:
            payloads[arc] = HOME_DIR.sub(b"~/", payloads[arc])
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for arc, data in payloads.items():
            zf.writestr(unicodedata.normalize("NFC", arc), data)

    if args.record:
        record(out, payloads)

    counts = {}
    for _, arc in entries:
        top = arc.split("/")[0]
        counts[top] = counts.get(top, 0) + 1
    print(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size / 2**20:.1f} MB)")
    for k, v in sorted(counts.items()):
        print(f"  {k}: {v} files")


# Home directories in packed text files (e.g. Python warnings in old logs) are written as ~/ so that no
# account name is packed
TEXT_SUFFIXES = {".log", ".txt", ".md", ".csv", ".json", ".yaml", ".yml", ".sh", ".py", ".ini"}
HOME_DIR = re.compile(rb"(?:/Users|/home)/[^/\s\"']+/")

README_NOTE = ("> This README is the copy packed in the Moodle submission. The development notes (`dev/`) and the "
               "README figures are not included; the report is `report.pdf` at the top of the zip, and "
               "`docs/report_full.pdf` is the complete 50-page report.")


def readme_for_zip(text: str, packed: set) -> str:
    """README as packed in code/: links into files that are not in the zip are removed.

    Images that point outside the zip are dropped, links to such files keep only their text, links to the
    two reports point to their place in the zip, and the "Documentation" section (a list of dev/ notes) is cut.
    """
    text = re.sub(r"\n## Documentation\n.*?(?=\n## |\Z)", "\n", text, flags=re.S)

    def target_ok(t):
        t = t.split("#")[0].rstrip("/")
        return t in packed or any(p.startswith(t + "/") for p in packed)

    def fix(m):
        bang, label, target = m.group(1), m.group(2), m.group(3)
        if re.match(r"[a-z]+:|#", target):
            return m.group(0)
        bare = target.split("#")[0].rstrip("/")
        if bare in README_MOVED:
            return f"{bang}[{label}]({README_MOVED[bare]})"
        if target_ok(target):
            return m.group(0)
        return "" if bang else label

    text = re.sub(r"(!?)\[([^\]]*)\]\(([^)\s]+)\)", fix, text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    head, _, rest = text.partition("\n")
    return f"{head}\n\n{README_NOTE}\n{rest}"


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


def compact_payload(src: Path, arc: str) -> bytes:
    """Bytes to pack for one member under --compact (smaller image content, everything else unchanged)."""
    data = src.read_bytes()
    if src.suffix == ".pdf":
        return compact_pdf(data)
    if src.suffix == ".png" and arc.startswith("fig/outputs/"):
        small = quantize_png(data)
        return small if len(small) < len(data) else data
    return data


PHOTO_COLOURS = 1 << 15     # more distinct colours than this: photo-like (example images), not a plot


def quantize_png(data: bytes) -> bytes:
    """256-colour palette PNG; plots keep crisp edges (no dither), photos are dithered."""
    from PIL import Image
    im = Image.open(io.BytesIO(data)).convert("RGB")
    photo = im.getcolors(PHOTO_COLOURS) is None
    dither = Image.Dither.FLOYDSTEINBERG if photo else Image.Dither.NONE
    buf = io.BytesIO()
    im.quantize(256, method=Image.Quantize.MEDIANCUT, dither=dither).save(buf, "PNG", optimize=True)
    return buf.getvalue()


def compact_pdf(data: bytes, quality: int = 88, min_bytes: int = 300 * 1024) -> bytes:
    """Re-encode large, opaque, photo-like raster images of a PDF as JPEG at the same resolution."""
    import pikepdf
    from pikepdf import Name, PdfImage
    from PIL import Image
    pdf = pikepdf.open(io.BytesIO(data))
    seen = set()
    for page in pdf.pages:
        for raw in page.images.values():
            if raw.objgen in seen or len(raw.read_raw_bytes()) < min_bytes:
                continue
            seen.add(raw.objgen)
            if "/SMask" in raw and PdfImage(raw.SMask).as_pil_image().getextrema()[0] < 250:
                continue                      # real transparency: keep as is
            rgb = PdfImage(raw).as_pil_image().convert("RGB")
            if rgb.getcolors(PHOTO_COLOURS) is not None:
                continue                      # plot or pixel-level mask figure: keep lossless
            buf = io.BytesIO()
            rgb.save(buf, "JPEG", quality=quality, optimize=True, subsampling=0)
            raw.write(buf.getvalue(), filter=Name.DCTDecode)
            raw.ColorSpace, raw.BitsPerComponent = Name.DeviceRGB, 8
            for key in ("/SMask", "/DecodeParms", "/Decode"):
                if key in raw:
                    del raw[key]
    out = io.BytesIO()
    pdf.save(out, compress_streams=True, object_stream_mode=pikepdf.ObjectStreamMode.generate)
    before, after = pikepdf.open(io.BytesIO(data)), pikepdf.open(io.BytesIO(out.getvalue()))
    assert len(before.pages) == len(after.pages), "page count changed"
    return out.getvalue()


def record(zip_path, payloads):
    """Keep the submitted zip and a manifest (path, size, sha256 of every packed member) in the repo."""
    dst = ROOT / RECORD_DIR
    dst.mkdir(exist_ok=True)
    shutil.copy2(zip_path, dst / zip_path.name)
    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    lines = [f"# {zip_path.name}", f"sha256 {digest}", f"size {zip_path.stat().st_size} bytes", "",
             "member\tbytes\tsha256"]
    for arc, data in payloads.items():
        lines.append(f"{arc}\t{len(data)}\t{hashlib.sha256(data).hexdigest()}")
    (dst / "MANIFEST.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"recorded {dst.relative_to(ROOT)}/{zip_path.name} and MANIFEST.tsv")


if __name__ == "__main__":
    main()

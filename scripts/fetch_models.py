"""Download the trained models and the CPTAC-derived data the app needs to run.

These artefacts are too large for git (the propagation kernel alone is 72 MB), so they live as
assets on a GitHub release and are fetched on demand:

    python scripts/fetch_models.py                 # everything needed to run the full app
    python scripts/fetch_models.py --list          # what would be fetched, and what is already here
    python scripts/fetch_models.py --tag v1.0.0    # a specific release

Set HYPERONCO_RELEASE_REPO (default below) to point at your own fork's releases.

What is NOT fetched: the ~60 GB of raw CPTAC whole-slide images. The app does not need them - the
cohort runs on precomputed tile features. Raw slides are only required to encode a NEW patient's
slide, and scripts/download_cptac_slides.py gets those from the NCI Imaging Data Commons.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = os.environ.get("HYPERONCO_RELEASE_REPO", "uchennaanyaegbunam/hyperonco-lung")
DEFAULT_TAG = os.environ.get("HYPERONCO_RELEASE_TAG", "v1.0.0")

# asset name -> (files it provides, why the app needs it)
ASSETS = {
    "network-models.tar.gz": (
        ["models/network/kernel_weights.pkl", "models/network/reference.pkl"],
        "propagation kernel + training-normal reference (network stream)"),
    "histology-models.tar.gz": (
        ["models/histology_cptac/tumour/abmil.pt", "models/histology_cptac/subtype/abmil.pt",
         "models/histology_cptac/encoder.json"],
        "Phikon + ABMIL slide models"),
    "cptac-derived.tar.gz": (
        ["data/real/cptac/proteomics_gene_log2.pkl", "data/real/cptac/clinical.csv",
         "data/real/cptac/samples.csv", "data/real/cptac/slides_selected.csv"],
        "CPTAC proteomics matrix and sample tables"),
    "tile-features.tar.gz": (
        ["data/real/features_cptac"],
        "precomputed Phikon tile features for the 306 cohort slides"),
}


def have(paths) -> bool:
    return all((ROOT / p).exists() for p in paths)


def download(url: str, dest: Path, quiet: bool = False) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "hyperonco-research-client"})
    with urllib.request.urlopen(req) as r, dest.open("wb") as f:
        total = int(r.headers.get("content-length") or 0)
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if not quiet and total:
                pct = 100 * done / total
                print(f"\r  {dest.name}: {done/1e6:6.1f} / {total/1e6:.1f} MB ({pct:4.1f}%)", end="", flush=True)
    if not quiet:
        print()


def safe_extract(tar_path: Path, out: Path) -> None:
    """Extract, refusing any member that would land outside `out` (tarfile does not check this)."""
    out = out.resolve()
    with tarfile.open(tar_path) as tf:
        for m in tf.getmembers():
            target = (out / m.name).resolve()
            if not str(target).startswith(str(out) + os.sep):
                raise RuntimeError(f"refusing path outside the project: {m.name}")
            if m.issym() or m.islnk():
                raise RuntimeError(f"refusing link member: {m.name}")
        tf.extractall(out)          # noqa: S202  (members checked above)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default=DEFAULT_TAG)
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--only", nargs="+", choices=sorted(ASSETS), help="fetch only these assets")
    ap.add_argument("--list", action="store_true", help="show what is needed and what is already present")
    ap.add_argument("--force", action="store_true", help="re-download even if the files are present")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    wanted = a.only or list(ASSETS)
    if a.list:
        for name in wanted:
            paths, why = ASSETS[name]
            print(f"{'present' if have(paths) else 'MISSING':>8}  {name:<24} {why}")
        return 0

    todo = [n for n in wanted if a.force or not have(ASSETS[n][0])]
    if not todo:
        print("All model files are already present.")
        return 0

    base = f"https://github.com/{a.repo}/releases/download/{a.tag}"
    for name in todo:
        paths, why = ASSETS[name]
        print(f"{name}  ({why})")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td) / name
            try:
                download(f"{base}/{name}", tmp, a.quiet)
            except urllib.error.HTTPError as e:
                print(f"  could not download ({e.code} {e.reason}).")
                print(f"  Check that release {a.tag} of {a.repo} has this asset, or pass --repo/--tag.")
                return 1
            safe_extract(tmp, ROOT)
        if not have(paths):
            print(f"  WARNING: {name} unpacked but these are still missing: "
                  f"{[p for p in paths if not (ROOT / p).exists()]}")
    print("Done. Run the app with: bash scripts/run_app.sh")
    return 0


if __name__ == "__main__":
    sys.exit(main())

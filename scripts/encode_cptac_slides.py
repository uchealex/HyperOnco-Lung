"""Encode the downloaded CPTAC H&E slides (tile -> image encoder -> features .npz), as they arrive.

    python scripts/encode_cptac_slides.py              # encode every complete slide not yet encoded
    python scripts/encode_cptac_slides.py --watch      # keep going while the download runs

Features go to data/real/features_cptac/<sample id>.npz. CPU-only machines: --max-tiles 300 keeps it
to roughly a minute per slide.
"""
import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from hyperonco.histology.encoder import build_encoder  # noqa: E402
from hyperonco.histology.tiling import MAX_TILES  # noqa: E402
from hyperonco.realdata.cptac_histology import encode_missing, slide_table  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--features", default=str(ROOT / "data/real/features_cptac"), help="tile-feature folder")
ap.add_argument("--encoder", default=os.environ.get("HYPERONCO_ENCODER", "hf:owkin/phikon"))
ap.add_argument("--max-tiles", type=int, default=MAX_TILES)  # same cap as new-patient intake
ap.add_argument("--watch", action="store_true")
a = ap.parse_args()

sel, slides, feats = ROOT / "data/real/cptac/slides_selected.csv", ROOT / "data/real/cptac/slides", Path(a.features)
model, _, tf = build_encoder(a.encoder)
while True:
    t = slide_table(sel, slides, feats)
    n = encode_missing(t, model, tf, max_tiles=a.max_tiles)
    done = sum(Path(f).exists() for f in t.features)
    print(f"{time.strftime('%H:%M')} encoded {n} new; {done} slides encoded of {len(t)} downloaded", flush=True)
    if not a.watch:
        break
    downloading = (ROOT / "data/real/cptac/download.log").exists() and "done" not in (ROOT / "data/real/cptac/download.log").read_text()
    if not downloading and n == 0:
        break
    time.sleep(120)

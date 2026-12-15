"""Download the selected CPTAC lung H&E slides (DICOM) from the NCI Imaging Data Commons.

Patient-aligned with the CPTAC proteomics: one tumour and (where present) one normal slide per
proteomics patient, the smallest of each, listed in data/real/cptac/slides_selected.csv.
Order (default "balanced"): slides are interleaved across the 12 groups split × cohort × tissue,
smallest first within each group, in proportion to group size, so every group fills at the same
rate and both slide models (tumour, subtype) can be trained early from a balanced first batch.
"tissue" = all tumour slides first, then normal. Resumable: slides already complete are skipped.

    python scripts/download_cptac_slides.py [--tissue tumour|normal|all] [--order balanced|tissue] [--max-gb 20]
                                            [--splits calibration test]

--splits limits the download to those proteomics splits. "calibration test" = every held-out sample the app
shows gets its own slide (the minimal set for the app; training uses the train slides already on disk).

--max-gb caps the TOTAL on disk (slides already complete included): with the balanced order this
gives a smaller, still balanced subset. Rerun without it to continue to the full 438 slides.
"""
import argparse
from pathlib import Path

import pandas as pd
from idc_index import IDCClient

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--tissue", default="all", choices=["tumour", "normal", "all"])
ap.add_argument("--order", default="balanced", choices=["balanced", "tissue"])
ap.add_argument("--splits", nargs="+", default=None, choices=["train", "calibration", "test"])
ap.add_argument("--batch", type=int, default=12)
ap.add_argument("--max-gb", type=float, default=None, help="cap on the total size on disk, in GB")
a = ap.parse_args()

import sys
sys.path.insert(0, str(ROOT / "backend"))
from hyperonco.realdata.cptac_histology import is_complete, series_folder

sel = pd.read_csv(ROOT / "data/real/cptac/slides_selected.csv")
out = ROOT / "data/real/cptac/slides"
if a.tissue != "all":
    sel = sel[sel.tissue == a.tissue]
if a.splits:
    sel = sel[sel.split.isin(a.splits)]
done = sel.apply(lambda r: is_complete(series_folder(out, r.patient_id, r.series_uid), r.series_size_MB), axis=1)
print(f"{int(done.sum())} of {len(sel)} slides already complete", flush=True)
sel_done_mb = float(sel.series_size_MB[done].sum())
sel = sel[~done]
groups = ["split", "cohort", "tissue"]
if a.order == "balanced":
    sel = sel.sort_values("series_size_MB")
    sel["pos"] = (sel.groupby(groups).cumcount() + 0.5) / sel.groupby(groups).series_uid.transform("size")
    sel = sel.sort_values(["pos", "series_size_MB"])
else:
    sel = sel.sort_values(["label", "series_size_MB"], ascending=[False, True])
if a.max_gb is not None:
    budget = a.max_gb * 1000 - sel_done_mb
    sel = sel[sel.series_size_MB.cumsum() <= budget]
    print(f"--max-gb {a.max_gb}: {sel_done_mb / 1000:.1f} GB already on disk, {budget / 1000:.1f} GB left in the budget", flush=True)
print(f"to download: {len(sel)} slides, {sel.series_size_MB.sum() / 1000:.1f} GB, order = {a.order}", flush=True)

c = IDCClient()
uids, mb = sel.series_uid.tolist(), sel.series_size_MB.tolist()
for i in range(0, len(uids), a.batch):                  # batches, so progress is visible and restarts are cheap
    c.download_from_selection(downloadDir=str(out), seriesInstanceUID=uids[i:i + a.batch], use_s5cmd_sync=True, source_bucket_location="gcs",
                              show_progress_bar=False, quiet=True,
                              dirTemplate="%PatientID/%Modality_%SeriesInstanceUID")
    b = sel.iloc[:i + a.batch]
    print(f"  {min(i + a.batch, len(uids))}/{len(uids)} ({sum(mb[:i + a.batch]) / 1000:.1f} GB) | "
          + " ".join(f"{k[0][:3]}-{k[1]}-{k[2][:3]}:{v}" for k, v in b.groupby(groups).size().items()), flush=True)
print("done")

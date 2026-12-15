"""Train the CPTAC H&E slide models (aligned with the proteomics split) once slides are encoded.

    python scripts/train_cptac_histology.py [--tasks tumour subtype] [--epochs 40] [--min-train 10 --min-cal 4]
    python scripts/train_cptac_histology.py --wait      # retry every 30 min until every task has trained

tumour   tumour vs normal tissue (needs encoded normal slides too)
subtype  LSCC vs LUAD on tumour slides
Writes models/histology_cptac/<task>/ ; the app picks these up automatically.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from hyperonco.realdata.cptac_histology import slide_table, train_task  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tasks", nargs="+", default=["subtype", "tumour"])
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--features", default=str(ROOT / "data/real/features_cptac"), help="tile-feature folder")
ap.add_argument("--encoder", default=os.environ.get("HYPERONCO_ENCODER", "hf:owkin/phikon"))
ap.add_argument("--out", default=str(ROOT / "models/histology_cptac"), help="model folder")
ap.add_argument("--min-train", type=int, default=10, help="encoded slides per class needed in train")
ap.add_argument("--min-cal", type=int, default=4, help="encoded slides per class needed in calibration")
ap.add_argument("--wait", action="store_true", help="retry every 30 minutes until every task has trained")
a = ap.parse_args()


def classes(t, task):
    """Per-class slide counts by split for a task (tumour: tumour/normal; subtype: LSCC/LUAD tumours)."""
    if task == "subtype":
        t = t[t.tissue == "tumour"]
        lab = t.cohort
    else:
        lab = t.tissue
    return t.groupby([t.split, lab]).size().unstack(fill_value=0)


todo = list(a.tasks)
while True:
    t = slide_table(ROOT / "data/real/cptac/slides_selected.csv", ROOT / "data/real/cptac/slides", Path(a.features))
    t = t[[Path(f).exists() for f in t.features]]
    print(time.strftime("%H:%M"), f"{len(t)} encoded slides:", t.groupby(["split", "tissue"]).size().to_dict(), flush=True)
    for task in list(todo):
        c = classes(t, task)
        need = {"train": a.min_train, "calibration": a.min_cal}
        short = {s: c.loc[s].to_dict() if s in c.index else {} for s, n in need.items()
                 if s not in c.index or c.shape[1] < 2 or c.loc[s].min() < n}
        if short:
            print(f"  {task}: waiting (need {need} per class; have {short})", flush=True)
            continue
        try:
            r = train_task(t, task, Path(a.out), a.encoder, epochs=a.epochs)
            print(f"  {task} TRAINED", json.dumps(r["metrics"]), flush=True)
            todo.remove(task)
        except RuntimeError as e:
            print(f"  {task} skipped:", e, flush=True)
    if not todo or not a.wait:
        break
    time.sleep(1800)
print("all tasks trained" if not todo else f"not yet trained: {todo}")

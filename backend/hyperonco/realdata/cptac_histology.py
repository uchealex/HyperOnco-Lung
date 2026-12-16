"""Histology on CPTAC H&E slides that are PATIENT-ALIGNED with the CPTAC proteomics.

Every slide gets the id of the matching proteomics sample:
    tumour slide of patient C3L-00001 (LUAD)  ->  "LUAD:C3L-00001"
    normal slide of the same patient          ->  "LUAD:C3L-00001.N"
and inherits that sample's train / calibration / test split, so a patient is never on both sides
and both streams describe the same piece of the same person's disease.

Two slide models (ABMIL on frozen tile embeddings):
    tumour   tumour vs normal tissue (all slides)
    subtype  LSCC vs LUAD (tumour slides only)  <- the H&E subtype stream

Slides: DICOM whole-slide images from the NCI Imaging Data Commons (scripts/download_cptac_slides.py),
read by OpenSlide >= 4.0 from any one .dcm file of the series folder.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ..histology.abmil import train_abmil
from ..histology.encoder import encode_slide, load_features

TASKS = ("tumour", "subtype")


def series_folder(slide_dir: Path, patient_id: str, series_uid: str) -> Path:
    return Path(slide_dir) / patient_id / f"SM_{series_uid}"


def is_complete(folder: Path, expected_mb: float, tol: float = 0.98) -> bool:
    """A series counts as downloaded when its files add up to the size the IDC index reports."""
    if not folder.exists():
        return False
    got = sum(f.stat().st_size for f in folder.glob("*.dcm")) / 1e6          # IDC reports decimal MB
    return got >= tol * expected_mb


def slide_table(selected_csv: Path, slide_dir: Path, feature_dir: Path, only_complete: bool = True) -> pd.DataFrame:
    """One row per (downloaded) slide, indexed by the matching proteomics sample id."""
    sel = pd.read_csv(selected_csv)
    rows = []
    for r in sel.itertuples():
        folder = series_folder(slide_dir, r.patient_id, r.series_uid)
        done = is_complete(folder, r.series_size_MB)
        sid = f"{r.cohort}:{r.patient_id}" + (".N" if r.tissue == "normal" else "")
        feats = Path(feature_dir) / f"{sid.replace(':', '_')}.npz"
        # A slide counts as usable when its raw DICOM is on disk OR it has already been encoded.
        # scripts/fetch_models.py ships the tile features without the ~60 GB of slides, so a fresh
        # clone has features and no DICOM; requiring the DICOM here matched 0 slides and left the
        # histology frame without a slide_logit column.
        if only_complete and not done and not feats.exists():
            continue
        dcm = sorted(folder.glob("*.dcm")) if done else []
        rows.append({"slide_id": sid, "patient_id": f"{r.cohort}:{r.patient_id}", "cohort": r.cohort, "tissue": r.tissue,
                     "label": int(r.tissue == "tumour"), "lscc": int(r.cohort == "LSCC"), "split": r.split,
                     "path": str(dcm[0]) if dcm else "", "series_uid": r.series_uid,
                     "features": str(feats)})
    t = pd.DataFrame(rows, columns=["slide_id", "patient_id", "cohort", "tissue", "label", "lscc", "split", "path",
                                    "series_uid", "features"])
    return t.drop_duplicates("slide_id").set_index("slide_id")


def encode_missing(table: pd.DataFrame, model, transform, quiet: bool = False, **grid_kw) -> int:
    n = 0
    for i, (sid, r) in enumerate(table.iterrows(), 1):
        if Path(r.features).exists() or not r.path:
            continue
        if not quiet:
            print(f"[{i}/{len(table)}] {sid} ", end="", flush=True)
        try:
            encode_slide(r.path, model, transform, Path(r.features), quiet=quiet, **grid_kw)
            n += 1
        except Exception as e:  # noqa: BLE001  (a corrupt/unsupported slide must not stop the batch)
            print(f"  failed: {e.__class__.__name__}: {e}")
    return n


def _task_rows(table: pd.DataFrame, task: str):
    if task == "tumour":
        return table, table.label.values
    t = table[table.label == 1]
    return t, t.lscc.values


def train_task(table: pd.DataFrame, task: str, folder: Path, encoder_name: str, epochs: int = 40, seed: int = 0) -> dict:
    """Train ABMIL for one task on the TRAIN split, early-stop on CALIBRATION, report on TEST."""
    if task not in TASKS:
        raise ValueError(f"task must be one of {TASKS}")
    t = table[[Path(f).exists() for f in table.features]]
    t, y = _task_rows(t, task)
    bags = [load_features(Path(f))["features"] for f in t.features]
    keep = np.array([len(b) > 0 for b in bags])
    t, y, bags = t[keep], y[keep], [b for b, k in zip(bags, keep) if k]
    tr, va, te = (np.where(t.split == s)[0] for s in ("train", "calibration", "test"))
    if len(set(y[tr])) < 2 or len(set(y[va])) < 2:
        raise RuntimeError(f"Not enough encoded slides of both classes for task '{task}' yet "
                           f"(train {len(tr)}, calibration {len(va)}).")
    model, hist = train_abmil(bags, y, tr, va, epochs=epochs, seed=seed)
    p = np.array([model.predict(b)["slide_prob"] for b in bags])
    metrics = {f"{s}_auroc": float(roc_auc_score(y[i], p[i])) for s, i in (("calibration", va), ("test", te)) if len(set(y[i])) > 1}
    metrics.update({f"n_{s}": int(len(i)) for s, i in (("train", tr), ("calibration", va), ("test", te))})
    out = Path(folder) / task
    model.save(out, extra={"encoder": encoder_name, "task": task, "prevalence": 0.5, "metrics": metrics, "history": hist,
                           "positive_class": "tumour" if task == "tumour" else "LSCC",
                           "note": "class-balanced loss, so the implied prevalence is 0.5"})
    t.assign(pred_prob=p).to_csv(out / "slides.csv")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return {"model": model, "metrics": metrics, "history": hist, "table": t.assign(pred_prob=p)}

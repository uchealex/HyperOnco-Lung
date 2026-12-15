"""Histology stream on real TCGA tissue slides: encode -> train ABMIL -> evaluate -> save for the app."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ..histology.abmil import train_abmil
from ..histology.encoder import encode_slide, load_features


def slide_table(selection: pd.DataFrame, slide_dir: Path, feature_dir: Path, seed: int = 0, frac=(0.6, 0.2, 0.2)) -> pd.DataFrame:
    """One row per downloaded slide with label and a patient-level split."""
    t = selection.copy()
    t["path"] = [str(Path(slide_dir) / f) for f in t.file_name]
    t = t[[Path(p).exists() for p in t.path]].copy()
    t["slide_id"] = [f"TCGA:{p}:{s}" for p, s in zip(t.patient_id, t.tissue)]
    t = t.drop_duplicates("slide_id")
    t["label"] = (t.tissue == "tumour").astype(int)
    t["features"] = [str(Path(feature_dir) / (Path(f).stem + ".npz")) for f in t.file_name]
    rng = np.random.default_rng(seed)
    pts = np.array(sorted(t.patient_id.unique()))
    rng.shuffle(pts)
    n1, n2 = int(frac[0] * len(pts)), int((frac[0] + frac[1]) * len(pts))
    split = {p: ("train" if i < n1 else "calibration" if i < n2 else "test") for i, p in enumerate(pts)}
    t["split"] = t.patient_id.map(split)
    return t.set_index("slide_id")


def encode_all(table: pd.DataFrame, model, transform, **grid_kw):
    for i, (sid, r) in enumerate(table.iterrows(), 1):
        print(f"[{i}/{len(table)}] ", end="")
        encode_slide(r.path, model, transform, Path(r.features), **grid_kw)


def train_and_save(table: pd.DataFrame, folder: Path, encoder_name: str, epochs: int = 40, seed: int = 0) -> dict:
    bags = [load_features(Path(f))["features"] for f in table.features]
    keep = np.array([len(b) > 0 for b in bags])
    table, bags = table[keep], [b for b, k in zip(bags, keep) if k]
    y = table.label.values
    tr = np.where(table.split == "train")[0]
    va = np.where(table.split == "calibration")[0]
    te = np.where(table.split == "test")[0]
    model, hist = train_abmil(bags, y, tr, va, epochs=epochs, seed=seed)
    p = np.array([model.predict(b)["slide_prob"] for b in bags])
    metrics = {f"{s}_auroc": float(roc_auc_score(y[i], p[i])) for s, i in (("calibration", va), ("test", te)) if len(set(y[i])) > 1}
    folder = Path(folder)
    model.save(folder, extra={"encoder": encoder_name, "prevalence": 0.5, "metrics": metrics, "history": hist,
                              "note": "trained with class-balanced loss, so the implied prevalence is 0.5"})
    table.assign(pred_prob=p).to_csv(folder / "slides.csv")
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return {"model": model, "metrics": metrics, "history": hist, "table": table.assign(pred_prob=p)}

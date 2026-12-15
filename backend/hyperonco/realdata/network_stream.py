"""Network stream on real CPTAC data: z-scores, propagation, features, training, evaluation.

Leakage rules followed here:
  * the normal-tissue reference (mean, sd per protein) uses TRAINING normals only
  * splits are by patient, so a patient's tumour and normal sample are never on both sides
  * cross-validation folds are grouped by patient too
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..preview.state import network_block


def reference_stats(log2: pd.DataFrame, normal_train_index) -> pd.DataFrame:
    ref = log2.loc[normal_train_index]
    sd = ref.std(ddof=1)
    sd = sd.clip(lower=max(float(np.nanmedian(sd)) * 0.25, 0.05))          # floor: avoid huge z from near-constant proteins
    return pd.DataFrame({"mean": ref.mean(), "sd": sd, "n": ref.notna().sum()})


def to_z(log2: pd.DataFrame, ref: pd.DataFrame, min_ref_n: int = 5) -> pd.DataFrame:
    ok = ref.index[ref["n"] >= min_ref_n]
    return (log2.reindex(columns=ok) - ref.loc[ok, "mean"]) / ref.loc[ok, "sd"]


def model_pipeline(C: float = 0.5):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


FEATURE_SETS = ("nodes", "modules")
C_FOR = {"nodes": 0.05, "modules": 0.5}          # stronger L2 for ~1,200 node features


def stream_features(act: pd.DataFrame, mods: pd.DataFrame, dys: pd.Series, feature_set: str = "nodes") -> pd.DataFrame:
    """Model inputs of the network stream.

    nodes    every lipid/metabolite's inferred activity (+ dysregulation index). Default: keeps the
             information that averaging into 12 modules throws away (CPTAC grouped CV: subtype AUROC
             0.63 -> 0.99, tumour-vs-normal log-loss 0.036 -> 0.012). Nodes not reached in a sample -> 0
             (= "like normal tissue"); a sample with no proteins at all stays NaN.
    modules  the 12 module scores + dysregulation index (the original, more compact feature set)
    """
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"feature_set must be one of {FEATURE_SETS}")
    has = act.notna().any(axis=1)
    base = act.fillna(0.0) if feature_set == "nodes" else mods
    return base.join(dys).where(has, np.nan)


def grouped_cv_auroc(X: pd.DataFrame, y: pd.Series, groups: pd.Series, n_splits: int = 5, C: float = 0.5) -> tuple[float, float]:
    ok = X.notna().all(axis=1)
    X, y, groups = X[ok], y[ok], groups[ok]
    aucs = []
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        if len(set(y.iloc[te])) < 2:
            continue
        m = model_pipeline(C).fit(X.iloc[tr], y.iloc[tr])
        aucs.append(roc_auc_score(y.iloc[te], m.predict_proba(X.iloc[te])[:, 1]))
    return float(np.mean(aucs)), float(np.std(aucs))


def protein_baseline_features(z: pd.DataFrame, train_index, n_top: int = 500) -> pd.DataFrame:
    """Direct protein model for comparison: the n_top most variable proteins (training data only), missing -> 0."""
    var = z.loc[train_index].var().sort_values(ascending=False)
    keep = var.index[:n_top]
    return z[keep].fillna(0.0)


def compare_variants(z, samples, kernels: dict, nodes: pd.DataFrame, use_split=("train", "calibration"), protein_baseline=True):
    """Grouped-CV AUROC (tumour vs normal) for several kernels (+ direct protein baseline)."""
    m = samples.split.isin(use_split)
    y, groups = samples.label[m], samples.patient_id[m]
    rows = []
    for name, K in kernels.items():
        _, _, _, _, feat = network_block(z[m], K, nodes)
        auc, sd = grouped_cv_auroc(feat, y, groups)
        rows.append({"variant": name, "features": feat.shape[1], "proteins_used": K.proteins_used(),
                     "cv_auroc": auc, "cv_sd": sd})
    if protein_baseline:
        tr = samples.index[samples.split == "train"]
        feat = protein_baseline_features(z, tr).loc[m[m].index]
        auc, sd = grouped_cv_auroc(feat, y, groups, C=0.05)
        rows.append({"variant": "direct proteins (top 500, no network)", "features": feat.shape[1],
                     "proteins_used": feat.shape[1], "cv_auroc": auc, "cv_sd": sd})
    return pd.DataFrame(rows).set_index("variant")


def train_and_save(z, samples, kernel, nodes, folder: Path, ref: pd.DataFrame, gene_to_acc: dict,
                   feature_set: str = "nodes") -> dict:
    """Final network model (train split), subtype model, test metrics; everything the app needs."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    act, cov, mods, dys, _ = network_block(z, kernel, nodes)
    feat = stream_features(act, mods, dys, feature_set)
    C = C_FOR[feature_set]
    tr = samples.split == "train"
    ok = feat.notna().all(axis=1)
    model = model_pipeline(C).fit(feat[tr & ok], samples.label[tr & ok])
    tum = tr & ok & (samples.label == 1)
    subtype = model_pipeline(C).fit(feat[tum], (samples.cohort[tum] == "LSCC").astype(int))
    prevalence = float(samples.label[tr].mean())
    metrics = {}
    for split in ("calibration", "test"):
        msk = (samples.split == split) & ok
        p = model.predict_proba(feat[msk])[:, 1]
        metrics[f"{split}_auroc"] = float(roc_auc_score(samples.label[msk], p))
        mt = msk & (samples.label == 1)
        metrics[f"{split}_subtype_auroc"] = float(roc_auc_score((samples.cohort[mt] == "LSCC").astype(int),
                                                               subtype.predict_proba(feat[mt])[:, 1]))
    joblib.dump({"model": model, "subtype": subtype, "features": list(feat.columns), "prevalence": prevalence,
                 "feature_set": feature_set}, folder / "network_model.joblib")
    samples.to_csv(folder / "samples_split.csv")
    ref.to_pickle(folder / "reference.pkl")
    kernel.weights.astype("float32").to_pickle(folder / "kernel_weights.pkl")
    (folder / "gene_to_accession.json").write_text(json.dumps(gene_to_acc))
    (folder / "config.json").write_text(json.dumps({"k": kernel.k, "tau": kernel.tau, "mode": kernel.mode,
                                                    "feature_set": feature_set, "C": C,
                                                    "prevalence": prevalence, "metrics": metrics,
                                                    "n_train": int(tr.sum())}, indent=2))
    return {"metrics": metrics, "features": feat, "activity": act, "coverage": cov, "modules": mods, "dysregulation": dys,
            "model": model, "subtype": subtype}

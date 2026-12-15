"""Cohort-level marker panel: lipids/metabolites whose inferred activity is a REPRODUCIBLE tumour signal.

The per-sample metabolic report ranks nodes by how shifted they are in that one sample. A marker worth
monitoring must also shift in tumour across patients, in the same direction, robustly. This module
learns that panel ONCE from the TRAINING split and checks it on held-out patients:

    1. coverage   node measured well enough (coverage >= 0.5) in >= 80% of training samples
    2. separation tumour-vs-normal AUROC of the node's activity (direction-free: max(A, 1 - A)) >= 0.90
    3. FDR        Mann-Whitney U test, Benjamini-Hochberg q < 0.01 over all nodes tested
    4. direction  >= 90% of training tumours lie on the panel side of the training-normal median
    5. stability  directional AUROC >= 0.90 in >= 80% of 200 patient-grouped bootstrap resamples
    6. redundancy neighbouring nodes share proteins, so near-copies (|r| > 0.8 on training samples)
                  are collapsed onto the strongest one ("represents" = how many it stands for)

Tumour and normal lung differ so much that ~500 of ~860 covered nodes pass AUROC 0.75; the stricter
thresholds give a panel of ~35 (CPTAC: held-out test AUROC per marker median 0.94, min 0.87).
Held-out metrics (calibration, test AUROC per marker) are reported but NEVER used to select.
Per sample, a panel marker counts as shifted when its activity lies beyond the 95th percentile of
training normals in the panel direction (normal_q95 / normal_q05).

Still inferred from proteins (not measured metabolites) and learned on tissue (not blood): candidates
for targeted metabolomics/lipidomics, not validated circulating biomarkers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, rankdata

CRITERIA = {"min_coverage": 0.5, "min_covered_share": 0.8, "min_auroc": 0.90, "max_q": 0.01,
            "min_direction": 0.9, "min_stability": 0.8, "n_boot": 200, "max_corr": 0.8}


def _auroc(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """AUROC of every column of X for binary y (rank formula, ties averaged). NaN-free X expected."""
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    r = rankdata(X, axis=0)
    return (r[pos].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def _bh(p: np.ndarray) -> np.ndarray:
    n = len(p)
    order = np.argsort(p)
    q = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(q, 0, 1)
    return out


def learn_marker_panel(activity: pd.DataFrame, coverage: pd.DataFrame, samples: pd.DataFrame,
                       criteria: dict | None = None, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """activity, coverage: samples x nodes (all splits). samples: split, label (1 tumour), patient_id.

    Returns (panel, summary). panel is indexed by node id with selection statistics and held-out AUROCs;
    summary records the criteria and how many nodes passed each step.
    """
    c = {**CRITERIA, **(criteria or {})}
    s = samples.reindex(activity.index)
    tr = (s.split == "train").values
    A, C = activity.values[tr], coverage.values[tr]
    y = s.label.values[tr].astype(int)
    groups = s.patient_id.values[tr]

    covered = (C >= c["min_coverage"]).mean(0) >= c["min_covered_share"]
    keep = covered
    nodes = activity.columns[keep]
    X = np.nan_to_num(A[:, keep])          # not reached in a sample = "like normal tissue", as in the network stream
    steps = {"nodes": int(activity.shape[1]), "coverage": int(keep.sum())}

    auc = _auroc(X, y)
    direction = np.where(auc >= 0.5, 1, -1)
    auc_dir = np.maximum(auc, 1 - auc)
    p = np.array([mannwhitneyu(X[y == 1, j], X[y == 0, j]).pvalue for j in range(X.shape[1])])
    q = _bh(p)
    normal_med = np.median(X[y == 0], axis=0)
    dir_share = ((X[y == 1] - normal_med) * direction > 0).mean(0)

    step = auc_dir >= c["min_auroc"]
    steps["separation"] = int(step.sum())
    step &= q < c["max_q"]
    steps["fdr"] = int(step.sum())
    step &= dir_share >= c["min_direction"]
    steps["direction"] = int(step.sum())

    # patient-grouped bootstrap, only for nodes still in the running
    idx = np.where(step)[0]
    stab = np.full(X.shape[1], np.nan)
    if len(idx):
        rng = np.random.default_rng(seed)
        pats = np.unique(groups)
        rows_of = {g: np.where(groups == g)[0] for g in pats}
        hits = np.zeros(len(idx))
        done = 0
        for _ in range(c["n_boot"]):
            rows = np.concatenate([rows_of[g] for g in rng.choice(pats, len(pats), replace=True)])
            yb = y[rows]
            if yb.min() == yb.max():
                continue
            ab = _auroc(X[np.ix_(rows, idx)], yb)
            hits += (np.where(direction[idx] == 1, ab, 1 - ab) >= c["min_auroc"])
            done += 1
        stab[idx] = hits / max(done, 1)
    step &= np.nan_to_num(stab) >= c["min_stability"]
    steps["stability"] = int(step.sum())

    # collapse near-duplicates onto the strongest representative
    cand = np.where(step)[0]
    cand = cand[np.argsort(-auc_dir[cand])]
    R = np.corrcoef(X[:, cand].T) if len(cand) > 1 else np.ones((len(cand), len(cand)))
    chosen, represents, taken = [], {}, np.zeros(len(cand), bool)
    for i in range(len(cand)):
        if taken[i]:
            continue
        twins = (np.abs(R[i]) > c["max_corr"]) & ~taken
        taken |= twins
        chosen.append(cand[i])
        represents[cand[i]] = int(twins.sum())
    steps["panel"] = len(chosen)

    rows = []
    for j in chosen:
        rows.append({"node": nodes[j], "direction": "up" if direction[j] == 1 else "down",
                     "train_auroc": round(float(auc_dir[j]), 3), "q_value": float(q[j]),
                     "direction_share": round(float(dir_share[j]), 3), "stability": round(float(stab[j]), 3),
                     "represents": represents[j],
                     "normal_q05": float(np.quantile(X[y == 0, j], 0.05)), "normal_q95": float(np.quantile(X[y == 0, j], 0.95)),
                     "train_tumour_mean": round(float(X[y == 1, j].mean()), 3), "train_normal_mean": round(float(X[y == 0, j].mean()), 3)})
    panel = pd.DataFrame(rows).set_index("node") if rows else pd.DataFrame(columns=["direction"]).rename_axis("node")

    # held-out check (reported, never used for selection)
    for split in ("calibration", "test"):
        m = (s.split == split).values
        if not len(panel) or m.sum() == 0:
            continue
        ym = s.label.values[m].astype(int)
        Xm = activity.loc[m, panel.index].values
        ok = np.isfinite(Xm).any(1)
        Xm = np.nan_to_num(Xm)
        if ym[ok].min() == ym[ok].max():
            continue
        am = _auroc(Xm[ok], ym[ok])
        panel[f"{split}_auroc"] = np.round(np.where(panel.direction == "up", am, 1 - am), 3)
    summary = {"criteria": c, "steps": steps, "n_train": int(tr.sum()), "n_train_tumour": int(y.sum()),
               "n_train_normal": int((1 - y).sum())}
    if "test_auroc" in panel:
        summary["test_auroc_median"] = float(panel.test_auroc.median())
        summary["test_auroc_min"] = float(panel.test_auroc.min())
    return panel, summary


def shifted(panel: pd.DataFrame, activity: pd.Series) -> pd.Series:
    """Signed distance beyond the training-normal 95% band in the panel direction (<= 0: not shifted)."""
    a = activity.reindex(panel.index)
    up = panel.direction == "up"
    return pd.Series(np.where(up, a - panel.normal_q95, panel.normal_q05 - a), index=panel.index)

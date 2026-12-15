"""Does the HyperOnco network add value? Tests that do not saturate when AUROC is already 1.0.

Tumour vs normal adjacent tissue is so easy for proteomics that every reasonable feature set
reaches AUROC ~1.0, including a shuffled network. These tests separate the variants anyway:

  1. cv_scores        grouped cross-validation with log-loss and Brier score (lower = better);
                      they keep measuring confidence and correctness after AUROC saturates
  2. learning_curve   train on very few patients (2, 4, 8, 16, ...) and test on held-out
                      patients; structure (a good network) matters most when data is scarce
  3. harder task      LUAD vs LSCC among tumours (pass a different y)
  4. effect_sizes     per-module Cohen's d (tumour vs normal) for the real network compared
                      with many shuffled networks: is the biology concentrated in real modules?
All splits are by patient.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from ..network.propagation import PropagationKernel, shuffled_tables
from ..preview.state import network_block
from .network_stream import model_pipeline


def network_features(z, tables, nodes, k=5, tau=3.0, mode="two-way") -> pd.DataFrame:
    K = PropagationKernel.build(tables, k=k, tau=tau, mode=mode)
    return network_block(z, K, nodes)[4]


def feature_sets(z, tables, nodes, train_index, n_shuffles: int = 5, k=5, tau=3.0, mode="two-way", n_top=500,
                 quiet=False) -> dict[str, pd.DataFrame]:
    """Real network, n_shuffles shuffled networks, and direct proteins (top-n variable in training data)."""
    out = {"real network": network_features(z, tables, nodes, k, tau, mode)}
    for s in range(n_shuffles):
        if not quiet:
            print(f"\r  shuffled network {s + 1}/{n_shuffles}", end="")
        out[f"shuffled {s + 1}"] = network_features(z, shuffled_tables(tables, seed=100 + s), nodes, k, tau, mode)
    if not quiet:
        print()
    var = z.loc[train_index].var().sort_values(ascending=False)
    out["direct proteins"] = z[var.index[:n_top]].fillna(0.0)
    return out


def _fit_predict(Xtr, ytr, Xte, C):
    m = model_pipeline(C).fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def _scores(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"auroc": roc_auc_score(y, p) if len(set(y)) > 1 else np.nan,
            "log_loss": log_loss(y, p, labels=[0, 1]), "brier": brier_score_loss(y, p)}


def cv_scores(feats: dict, y: pd.Series, groups: pd.Series, n_splits=5) -> pd.DataFrame:
    """Grouped CV, out-of-fold AUROC / log-loss / Brier for every feature set."""
    rows = []
    for name, X in feats.items():
        X = X.reindex(y.index)
        ok = X.notna().all(axis=1)
        Xo, yo, go = X[ok], y[ok], groups[ok]
        p = pd.Series(np.nan, index=yo.index)
        C = 0.05 if X.shape[1] > 50 else 0.5
        for tr, te in GroupKFold(n_splits=n_splits).split(Xo, yo, go):
            p.iloc[te] = _fit_predict(Xo.iloc[tr], yo.iloc[tr], Xo.iloc[te], C)
        rows.append({"features": name, **_scores(yo.values, p.values)})
    return _summarise(pd.DataFrame(rows))


def learning_curve(feats: dict, y: pd.Series, patients: pd.Series, train_mask: pd.Series, eval_mask: pd.Series,
                   sizes=(2, 4, 8, 16, 32), reps: int = 30, seed: int = 0) -> pd.DataFrame:
    """Train on `n` randomly drawn training PATIENTS (all their samples), score on the eval samples."""
    rng = np.random.default_rng(seed)
    pts = np.array(sorted(patients[train_mask].unique()))
    rows = []
    for n in sizes:
        if n > len(pts):
            continue
        for r in range(reps):
            chosen = set(rng.choice(pts, n, replace=False))
            tr = train_mask & patients.isin(chosen)
            if y[tr].nunique() < 2:
                continue
            for name, X in feats.items():
                X = X.reindex(y.index)
                ok = X.notna().all(axis=1)
                C = 0.05 if X.shape[1] > 50 else 0.5
                p = _fit_predict(X[tr & ok], y[tr & ok], X[eval_mask & ok], C)
                rows.append({"n_patients": n, "rep": r, "features": name, **_scores(y[eval_mask & ok].values, p)})
    return _summarise(pd.DataFrame(rows), by=["n_patients"])


def _summarise(df: pd.DataFrame, by=()) -> pd.DataFrame:
    """Pool the shuffled networks into one 'shuffled (mean of N)' row, keeping the real network and baselines."""
    df = df.copy()
    df["group"] = np.where(df.features.str.startswith("shuffled"), "shuffled networks", df.features)
    keys = list(by) + ["group"]
    agg = df.groupby(keys)[["auroc", "log_loss", "brier"]].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    return agg.round(4)


def effect_sizes(feats: dict, y: pd.Series) -> pd.DataFrame:
    """Cohen's d (tumour vs normal) of each module score, for the real network and every shuffled one."""
    rows = []
    for name, X in feats.items():
        if name == "direct proteins":
            continue
        X = X.reindex(y.index)
        a, b = X[y == 1], X[y == 0]
        sd = np.sqrt(((a.var() * (len(a) - 1)) + (b.var() * (len(b) - 1))) / (len(a) + len(b) - 2))
        d = ((a.mean() - b.mean()) / sd).drop("dysregulation", errors="ignore")
        rows.append({"features": name, "max_abs_d": d.abs().max(), "mean_abs_d": d.abs().mean(),
                     "top_module": d.abs().idxmax(), **{f"d_{m}": v for m, v in d.items()}})
    return pd.DataFrame(rows).set_index("features")

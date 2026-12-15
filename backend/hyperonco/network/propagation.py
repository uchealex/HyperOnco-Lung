"""Network propagation: patient protein changes -> inferred lipid/metabolite activity -> module scores.

Proteins are the only nodes measured per patient (mass-spec proteomics). Lipids and
metabolites get an *inferred activity* from the proteins closest to them in the
hyperbolic network:

    w_jp = exp( -(D_jp - min_p D_jp) / tau )       for the k nearest proteins of node j
    s_j  = sum_p w_jp z_p / sum_p w_jp              (only proteins measured in this patient)
    coverage_j = sum_{p measured} w_jp / sum_p w_jp

Module score  = mean inferred activity of the module's lipids and metabolites
Dysregulation = hub-weighted mean |s|, hub weight h_j = exp(-(r_j - r_min) / 2)

Everything is matrix algebra, so a whole cohort is scored at once.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PropagationKernel:
    weights: pd.DataFrame      # rows = lipid/metabolite nodes, cols = proteins (sparse: k nonzeros per row)
    tau: float
    k: int

    mode: str = "nearest"

    @classmethod
    def build(cls, tables, k: int = 5, tau: float = 3.0, mode: str = "nearest", k_rev: int = 3) -> "PropagationKernel":
        """Build from NetworkTables holding lipid-protein and/or metabolite-protein blocks.

        mode="nearest"  each lipid/metabolite listens to its k nearest proteins
        mode="two-way"  additionally, each protein sends its signal to its k_rev nearest
                        lipids/metabolites, so every measured protein contributes somewhere.
                        Weight of a pair = max(closeness seen from the node, closeness seen from the protein).
        """
        if mode not in ("nearest", "two-way"):
            raise ValueError("mode must be 'nearest' or 'two-way'")
        blocks = [tables.get(kind, "protein") for kind in ("lipid", "metabolite")]
        blocks = [b for b in blocks if b is not None]
        if not blocks:
            raise ValueError("Propagation needs a lipid-protein or metabolite-protein distance table.")
        d = pd.concat(blocks)                               # (lipids + metabolites) x proteins
        d = d[~d.index.duplicated()]
        vals = d.values.astype(float)
        vals = np.where(np.isfinite(vals), vals, np.inf)
        w = np.zeros_like(vals)
        rows = np.arange(vals.shape[0])[:, None]
        order = np.argsort(vals, axis=1)[:, :k]
        near = vals[rows, order]
        w[rows, order] = np.exp(-(near - near[:, :1]) / tau)
        if mode == "two-way":
            cols = np.arange(vals.shape[1])[None, :]
            rorder = np.argsort(vals, axis=0)[:k_rev, :]
            rnear = vals[rorder, cols]
            w[rorder, cols] = np.maximum(w[rorder, cols], np.exp(-(rnear - rnear[:1, :]) / tau))
        W = pd.DataFrame(np.nan_to_num(w), index=d.index, columns=d.columns)
        return cls(W, tau, k, mode)

    def proteins_used(self) -> int:
        """How many proteins influence at least one lipid or metabolite."""
        return int((self.weights.values > 0).any(axis=0).sum())

    def propagate(self, z: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """z: patients x proteins (NaN = not measured). Returns (activity, coverage), patients x nodes."""
        z = z.reindex(columns=self.weights.columns)
        measured = z.notna().astype(float).values
        z0 = np.nan_to_num(z.values)
        W = self.weights.values.T                      # proteins x nodes
        num = z0 @ W
        den = measured @ W
        total = W.sum(0, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            act = np.where(den > 0, num / den, np.nan)
        cov = den / np.where(total > 0, total, 1)
        return (pd.DataFrame(act, index=z.index, columns=self.weights.index),
                pd.DataFrame(cov, index=z.index, columns=self.weights.index))

    def drivers(self, z_patient: pd.Series, nodes: list[str], top: int = 5) -> pd.Series:
        """Which proteins push the given nodes' activity most for one patient (signed)."""
        W = self.weights.loc[[n for n in nodes if n in self.weights.index]]
        Wn = W.div(W.sum(axis=1), axis=0)
        contrib = (Wn * z_patient.reindex(W.columns).fillna(0)).sum(axis=0)
        return contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(top)


def module_scores(activity: pd.DataFrame, protein_z: pd.DataFrame | None, nodes: pd.DataFrame) -> pd.DataFrame:
    """Mean inferred activity of each module's lipids and metabolites.

    Proteins enter through propagation, not directly. Averaging raw protein z-scores in as well
    would let a whole proteome (thousands of proteins) swamp the ~1,200 lipids and metabolites.
    """
    mod = nodes["module"].reindex(activity.columns)
    order = sorted(mod.dropna().unique(), key=lambda s: int(str(s)[1:]))
    return pd.DataFrame({m: activity.loc[:, (mod == m).values].mean(axis=1) for m in order})


def dysregulation_index(activity: pd.DataFrame, nodes: pd.DataFrame) -> pd.Series:
    r = nodes["r"].reindex(activity.columns)
    h = np.exp(-(r - r.min()) / 2).values
    a = activity.abs().values
    mask = ~np.isnan(a)
    with np.errstate(invalid="ignore", divide="ignore"):
        val = (np.nan_to_num(a) * h).sum(1) / (mask * h).sum(1)
    return pd.Series(val, index=activity.index, name="dysregulation")


def shuffled_tables(tables, seed: int = 0):
    """Null model: the same distances, but protein identities randomly permuted.

    Each protein inherits another protein's position. If the real network's structure carries
    biological signal, features built on the real tables should beat features built on these.
    """
    from .loader import NetworkTables
    rng = np.random.default_rng(seed)
    prots = sorted({c for (a, b), df in tables.blocks.items() if b == "protein" for c in df.columns}
                   | {i for (a, b), df in tables.blocks.items() if a == "protein" for i in df.index})
    perm = dict(zip(prots, rng.permutation(prots)))
    blocks = {}
    for (a, b), df in tables.blocks.items():
        df = df.copy()
        if b == "protein":
            df.columns = [perm[c] for c in df.columns]
        if a == "protein":
            df.index = [perm[i] for i in df.index]
        blocks[(a, b)] = df
    return NetworkTables(blocks)

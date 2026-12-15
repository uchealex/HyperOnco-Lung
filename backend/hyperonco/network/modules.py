"""Angular modules: in hyperbolic (popularity-similarity) embeddings, functional
communities occupy angular sectors. We cluster nodes on the unit circle."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def angular_modules(nodes: pd.DataFrame, k: int | None = None, k_range=range(4, 13), seed: int = 0):
    """Assign each node to an angular module.

    nodes: DataFrame with a 'theta' column. If k is None, pick k by silhouette score.
    Returns (labels Series, table of silhouette scores per k).
    """
    x = np.column_stack([np.cos(nodes["theta"]), np.sin(nodes["theta"])])
    scores = {}
    if k is None:
        for kk in k_range:
            lab = KMeans(kk, n_init=10, random_state=seed).fit_predict(x)
            scores[kk] = silhouette_score(x, lab)
        k = max(scores, key=scores.get)
    lab = KMeans(k, n_init=10, random_state=seed).fit_predict(x)
    # renumber modules by their mean angle so M1..Mk go counter-clockwise
    centre = {m: np.angle(np.exp(1j * nodes["theta"].values[lab == m]).mean()) % (2 * np.pi)
              for m in np.unique(lab)}
    order = {m: i + 1 for i, m in enumerate(sorted(centre, key=centre.get))}
    labels = pd.Series([f"M{order[m]}" for m in lab], index=nodes.index, name="module")
    return labels, pd.Series(scores, name="silhouette")


def module_table(nodes: pd.DataFrame) -> pd.DataFrame:
    """Per-module composition and hubs (lowest radius = most central)."""
    rows = []
    for m, g in nodes.groupby("module"):
        hubs = g.sort_values("r").index[:5].tolist()
        rows.append({"module": m, "n_nodes": len(g),
                     **{f"n_{t}": int((g["type"] == t).sum()) for t in ("metabolite", "lipid", "protein")},
                     "mean_r": g["r"].mean(), "hubs": ", ".join(hubs)})
    out = pd.DataFrame(rows).set_index("module")
    return out.loc[sorted(out.index, key=lambda m: int(str(m).lstrip("M")) if str(m).lstrip("M").isdigit() else 0)]

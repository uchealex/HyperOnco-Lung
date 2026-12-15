"""Recover hyperbolic coordinates (r, theta) from distance tables.

The network files give distances between node *types* (metabolite-lipid, lipid-protein,
metabolite-protein), not coordinates. To draw the network on the Poincare disk and to
define angular modules we fit coordinates that reproduce those distances:

    minimise  sum_blocks sum_ij ( d_H2(node_i, node_j) - D_ij )^2

with an analytic gradient and L-BFGS. If the original embedding was in more than two
dimensions, the 2-D fit is an approximation: check `FitResult.pearson_r` and
`FitResult.rmse` before relying on the angles. The distance tables themselves are always
used unchanged for scoring.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .geometry import pairwise_distance


@dataclass
class FitResult:
    nodes: pd.DataFrame          # index = node id; columns: type, r, theta
    rmse: float
    pearson_r: float
    n_pairs: int
    history: list = field(default_factory=list)


def _spectral_angles(blocks, index, n, rng):
    """Initial angles from the leading 2 eigenvectors of a distance-kernel affinity."""
    w = np.zeros((n, n))
    for a_ids, b_ids, d in blocks:
        ia = np.array([index[i] for i in a_ids])
        ib = np.array([index[i] for i in b_ids])
        # row-wise centred kernel so hubs do not dominate
        k = np.exp(-(d - d.min(axis=1, keepdims=True)))
        w[np.ix_(ia, ib)] += k
        w[np.ix_(ib, ia)] += k.T
    deg = w.sum(1) + 1e-9
    lap = w / np.sqrt(deg[:, None] * deg[None, :])
    vals, vecs = np.linalg.eigh(lap)
    v = vecs[:, -3:-1]  # skip the trivial top eigenvector
    theta = np.arctan2(v[:, 1], v[:, 0]) + rng.normal(0, 1e-3, n)
    return theta % (2 * np.pi)


def _initial_radii(blocks, index, n):
    """Additive model d_ij + 2 ln 2 ~ r_i + r_j (expected value for random angles).

    Note: one bipartite block only fixes r_a + r_b, so the mean radius of each node type
    is unidentifiable from that block alone; we split the grand mean equally. Adding the
    lipid-protein and metabolite-protein tables (a triangle of types) removes this.
    """
    sums = np.zeros(n)
    cnt = np.zeros(n)
    for a_ids, b_ids, d in blocks:
        ia = np.array([index[i] for i in a_ids])
        ib = np.array([index[i] for i in b_ids])
        adj = d + 2 * np.log(2)
        g = adj.mean()
        sums[ia] += adj.mean(1) - g / 2
        sums[ib] += adj.mean(0) - g / 2
        cnt[ia] += 1
        cnt[ib] += 1
    return np.maximum(sums / np.maximum(cnt, 1), 0.1)


def _angular_sweeps(blk_idx, types, r, t, n_sweeps=4, grid=360, batch=24):
    """Escape local minima by exact block-coordinate descent on angles.

    Nodes of the same type never share a distance term, so with every other type fixed,
    each node's best angle can be found independently by trying `grid` angles.
    Radii are left to the gradient step that follows.
    """
    cand = np.linspace(0, 2 * np.pi, grid, endpoint=False)
    for _ in range(n_sweeps):
        for kind in np.unique(types):
            cost = {}
            for ia, ib, d_obs in blk_idx:
                if types[ia[0]] == kind:
                    own, other, D = ia, ib, d_obs
                elif types[ib[0]] == kind:
                    own, other, D = ib, ia, d_obs.T
                else:
                    continue
                ro, to_ = r[other], t[other]
                for s in range(0, len(own), batch):
                    idx = own[s:s + batch]
                    ri = r[idx][:, None, None]
                    sn = np.sin((cand[None, :, None] - to_[None, None, :]) / 2)
                    a = np.cosh(ri - ro[None, None, :]) + 2 * np.sinh(ri) * np.sinh(ro)[None, None, :] * sn * sn
                    d = np.arccosh(np.maximum(a, 1.0))
                    c = ((d - D[s:s + batch][:, None, :]) ** 2).sum(-1)
                    for k, node in enumerate(idx):
                        cost[node] = cost.get(node, 0) + c[k]
            for node, c in cost.items():
                t[node] = cand[int(np.argmin(c))]
    return t


def fit_coordinates(
    blocks: list[tuple[list[str], list[str], np.ndarray]],
    node_types: dict[str, str],
    max_iter: int = 400,
    seed: int = 0,
    n_restarts: int = 3,
    verbose: bool = False,
    sweeps: int = 4,
) -> FitResult:
    """Fit (r, theta) for every node appearing in the blocks.

    blocks: list of (row_ids, col_ids, distance_matrix) - one per distance file.
    node_types: node id -> 'metabolite' | 'lipid' | 'protein'.
    sweeps: rounds of angular grid search before each gradient run (0 = off).
    """
    ids: list[str] = []
    for a_ids, b_ids, _ in blocks:
        for i in list(a_ids) + list(b_ids):
            if i not in node_types:
                raise KeyError(f"node {i} missing from node_types")
    seen = {}
    for a_ids, b_ids, _ in blocks:
        for i in list(a_ids) + list(b_ids):
            if i not in seen:
                seen[i] = len(ids)
                ids.append(i)
    index = seen
    n = len(ids)
    blk_idx = [
        (np.array([index[i] for i in a]), np.array([index[i] for i in b]), np.asarray(d, float))
        for a, b, d in blocks
    ]
    n_pairs = int(sum(d.size for _, _, d in blk_idx))
    types = np.array([node_types[i] for i in ids])

    def loss_grad(x):
        r, t = x[:n], x[n:]
        g_r = np.zeros(n)
        g_t = np.zeros(n)
        loss = 0.0
        for ia, ib, d_obs in blk_idx:
            ra, rb = r[ia][:, None], r[ib][None, :]
            dt = t[ia][:, None] - t[ib][None, :]
            s = np.sin(dt / 2)
            sh_a, sh_b = np.sinh(ra), np.sinh(rb)
            a = np.cosh(ra - rb) + 2 * sh_a * sh_b * s * s
            a = np.maximum(a, 1 + 1e-12)
            d = np.arccosh(a)
            res = d - d_obs
            loss += float((res ** 2).sum())
            dd_da = 1.0 / np.sqrt(a * a - 1)
            common = 2 * res * dd_da
            # dA/dra = sinh(ra-rb) + 2 cosh(ra) sinh(rb) s^2 ; symmetric for rb
            da_dra = np.sinh(ra - rb) + 2 * np.cosh(ra) * sh_b * s * s
            da_drb = -np.sinh(ra - rb) + 2 * sh_a * np.cosh(rb) * s * s
            # dA/d(dt) = 2 sinh ra sinh rb * s * cos(dt/2) = sinh ra sinh rb sin(dt)
            da_ddt = sh_a * sh_b * np.sin(dt)
            np.add.at(g_r, ia, (common * da_dra).sum(1))
            np.add.at(g_r, ib, (common * da_drb).sum(0))
            np.add.at(g_t, ia, (common * da_ddt).sum(1))
            np.add.at(g_t, ib, -(common * da_ddt).sum(0))
        return loss / n_pairs, np.concatenate([g_r, g_t]) / n_pairs

    rng = np.random.default_rng(seed)
    r0 = _initial_radii(blocks, index, n)
    best = None
    for k in range(n_restarts):
        t0 = _spectral_angles(blocks, index, n, rng) if k == 0 else rng.uniform(0, 2 * np.pi, n)
        if sweeps:
            t0 = _angular_sweeps(blk_idx, types, r0, t0.copy(), n_sweeps=sweeps)
        x0 = np.concatenate([r0, t0])
        bounds = [(0.0, None)] * n + [(None, None)] * n
        hist = []
        out = minimize(
            loss_grad, x0, jac=True, method="L-BFGS-B", bounds=bounds,
            options={"maxiter": max_iter}, callback=lambda xk: hist.append(loss_grad(xk)[0]),
        )
        if verbose:
            print(f"restart {k}: mse={out.fun:.4f} iters={out.nit}")
        if best is None or out.fun < best[0].fun:
            best = (out, hist)
    out, hist = best
    r, t = out.x[:n], out.x[n:] % (2 * np.pi)

    preds, obs = [], []
    for ia, ib, d_obs in blk_idx:
        preds.append(pairwise_distance(r[ia], t[ia], r[ib], t[ib]).ravel())
        obs.append(d_obs.ravel())
    p, o = np.concatenate(preds), np.concatenate(obs)
    nodes = pd.DataFrame(
        {"type": [node_types[i] for i in ids], "r": r, "theta": t}, index=pd.Index(ids, name="node")
    )
    return FitResult(
        nodes=nodes,
        rmse=float(np.sqrt(np.mean((p - o) ** 2))),
        pearson_r=float(np.corrcoef(p, o)[0, 1]),
        n_pairs=n_pairs,
        history=hist,
    )


def place_nodes(anchors: pd.DataFrame, D: pd.DataFrame, grid: int = 360, chunk: int = 256,
                max_iter: int = 200) -> tuple[pd.DataFrame, np.ndarray]:
    """Place new nodes (e.g. proteins) into an existing embedding, anchors held fixed.

    anchors: DataFrame (index = anchor ids) with r, theta (e.g. all metabolites and lipids).
    D: distances, rows = anchor ids, columns = new node ids (NaN allowed).

    New nodes have no distances among themselves, so each one is placed independently:
      1. angle: grid search using the large-radius form d ~ r_a + r_p + 2 ln sin(dtheta/2).
         For every candidate angle the best r_p has a closed form, so all nodes and angles
         are scored with one matrix multiplication.
      2. refine (r, theta) with the exact distance and L-BFGS, in chunks of nodes.
    Scales to tens of thousands of proteins. Returns (coords DataFrame, per-node RMSE).
    """
    D = D.reindex(anchors.index)
    ra, ta = anchors["r"].values, anchors["theta"].values
    Dv = D.values.astype(float)
    M = np.isfinite(Dv).astype(float)
    B = np.where(M > 0, Dv - ra[:, None], 0.0)                       # anchors x new
    cand = np.linspace(0, 2 * np.pi, grid, endpoint=False)
    L = 2 * np.log(np.maximum(np.abs(np.sin((cand[:, None] - ta[None, :]) / 2)), 1e-3))   # grid x anchors
    n = M.sum(0)                                                        # observed anchors per node
    S1, S2 = B.sum(0), (B ** 2).sum(0)
    LB = L @ B
    L1, L2 = L @ M, (L ** 2) @ M
    cost = S2[None, :] - 2 * LB + L2 - (S1[None, :] - L1) ** 2 / np.maximum(n, 1)[None, :]
    g = np.argmin(cost, axis=0)
    theta0 = cand[g]
    r0 = np.maximum((S1 - L1[g, np.arange(len(g))]) / np.maximum(n, 1), 0.1)

    r_out, t_out, rmse = r0.copy(), theta0.copy(), np.zeros(len(g))
    for s in range(0, Dv.shape[1], chunk):
        sl = slice(s, s + chunk)
        d_obs, m = Dv[:, sl], M[:, sl]
        c = d_obs.shape[1]

        def f(x):
            rp, tp = x[:c][None, :], x[c:][None, :]
            sn = np.sin((ta[:, None] - tp) / 2)
            sh_a, sh_p = np.sinh(ra)[:, None], np.sinh(rp)
            a = np.maximum(np.cosh(ra[:, None] - rp) + 2 * sh_a * sh_p * sn * sn, 1 + 1e-12)
            res = np.where(m > 0, np.arccosh(a) - np.nan_to_num(d_obs), 0.0)
            common = 2 * res / np.sqrt(a * a - 1)
            da_dr = -np.sinh(ra[:, None] - rp) + 2 * sh_a * np.cosh(rp) * sn * sn
            da_dt = -sh_a * sh_p * np.sin(ta[:, None] - tp)
            return float((res ** 2).sum()), np.concatenate([(common * da_dr).sum(0), (common * da_dt).sum(0)])

        x0 = np.concatenate([r0[sl], theta0[sl]])
        out = minimize(f, x0, jac=True, method="L-BFGS-B", bounds=[(0, None)] * c + [(None, None)] * c,
                       options={"maxiter": max_iter})
        r_out[sl], t_out[sl] = out.x[:c], out.x[c:] % (2 * np.pi)
        fitted = pairwise_distance(ra, ta, r_out[sl], t_out[sl])
        rmse[sl] = np.sqrt(np.nansum(np.where(m > 0, fitted - np.nan_to_num(d_obs), 0) ** 2, 0) / np.maximum(m.sum(0), 1))
    return pd.DataFrame({"r": r_out, "theta": t_out}, index=D.columns), rmse

"""Hyperbolic geometry helpers (native polar representation of the hyperbolic plane H2, curvature -1).

A node is (r, theta): r = radial coordinate ("popularity": small r = hub),
theta = angular coordinate ("similarity": nearby angles = functionally related).

Hyperbolic law of cosines, written in a numerically stable form:
    cosh d = cosh(r1 - r2) + 2 sinh(r1) sinh(r2) sin^2(dtheta / 2)
For large radii this reduces to d ~= r1 + r2 + 2 ln sin(dtheta / 2).
"""
from __future__ import annotations

import numpy as np


def angular_diff(t1: np.ndarray, t2: np.ndarray) -> np.ndarray:
    """Smallest absolute angle between t1 and t2, in [0, pi]."""
    d = np.abs(np.asarray(t1) - np.asarray(t2)) % (2 * np.pi)
    return np.minimum(d, 2 * np.pi - d)


def hyperbolic_distance(r1, t1, r2, t2) -> np.ndarray:
    """Distance in H2 between (r1, t1) and (r2, t2); broadcasts like numpy."""
    r1, t1, r2, t2 = map(np.asarray, (r1, t1, r2, t2))
    s = np.sin((t1 - t2) / 2.0)
    a = np.cosh(r1 - r2) + 2.0 * np.sinh(r1) * np.sinh(r2) * s * s
    return np.arccosh(np.maximum(a, 1.0))


def pairwise_distance(r_a, t_a, r_b, t_b) -> np.ndarray:
    """Matrix of distances between node set A (rows) and node set B (columns)."""
    return hyperbolic_distance(r_a[:, None], t_a[:, None], r_b[None, :], t_b[None, :])


def to_poincare_disk(r: np.ndarray, theta: np.ndarray, r_max: float | None = None,
                     stretch: bool = True) -> np.ndarray:
    """Map native coordinates to a disk for plotting.

    The true Poincare radius tanh(r/2) puts every node with r > ~8 on the rim, so we
    plot in the 'native disk' (angles kept exactly). With stretch=True the radii are
    min-max rescaled to [0.15, 1] so hubs (small r) sit visibly closer to the centre;
    radial order is preserved, absolute radial spacing is not.
    """
    r = np.asarray(r, dtype=float)
    if stretch and r.max() > r.min():
        rho = 0.15 + 0.85 * (r - r.min()) / (r.max() - r.min())
    else:
        rho = r / float(r_max or (r.max() * 1.02))
    return np.column_stack([rho * np.cos(theta), rho * np.sin(theta)])


def connection_probability(d: np.ndarray, radius: float, temperature: float = 0.5) -> np.ndarray:
    """Popularity-similarity (PSO / Fermi-Dirac) link probability for distance d.

    p = 1 / (1 + exp((d - R) / (2T)))
    Use it to turn distances back into a weighted network.
    """
    z = np.clip((np.asarray(d) - radius) / (2.0 * temperature), -50, 50)
    return 1.0 / (1.0 + np.exp(z))

"""How much the held-out numbers can actually carry.

A bare "AUROC 1.00" reads as "never wrong", which no test set of this size can support. Three
numbers put a bound on it, all computed on the TEST split only:

  error rate + exact CI   how often the decision is wrong, and how uncertain that estimate is.
                          Clopper-Pearson (exact, binomial) rather than normal/Wilson, because at
                          k = 0 or 1 out of ~50-90 the normal approximation is not usable.
  rule of three           the honest reading of ZERO observed errors: with 0 in n, the true rate can
                          still be as high as ~3/n (95%). Zero errors never means a zero error rate.
  margin                  lowest positive probability minus highest negative probability. AUROC only
                          measures ordering; the margin says how close the nearest case came to
                          crossing, i.e. how many slides would have to move to break the headline.
"""
from __future__ import annotations

import numpy as np


def clopper_pearson(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    """Exact binomial confidence interval for k events in n trials. Valid at k = 0 and k = n."""
    from scipy.stats import beta
    if n <= 0:
        return 0.0, 1.0
    a = (1 - conf) / 2
    lo = float(beta.ppf(a, k, n - k + 1)) if k > 0 else 0.0
    hi = float(beta.ppf(1 - a, k + 1, n - k)) if k < n else 1.0
    return lo, hi


def rule_of_three(n: int, conf: float = 0.95) -> float:
    """Upper bound on a rate after observing ZERO events in n trials (~3/n at 95%)."""
    if n <= 0:
        return 1.0
    return float(min(-np.log(1 - conf) / n, 1.0))


def decision_quality(y, p, cut: float = 0.5, near: float = 0.1) -> dict | None:
    """Error rate with an exact CI, plus the decision margin, for one stream on the test split.

    y: 0/1 truth. p: predicted probability. Rows where p is missing are dropped, so a stream that
    only some patients have is still summarised on the patients that do have it.
    """
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok].astype(int), p[ok]
    n = len(y)
    if n == 0 or len(set(y.tolist())) < 2:
        return None
    k = int(((p >= cut).astype(int) != y).sum())
    lo, hi = clopper_pearson(k, n)
    pos, neg = p[y == 1], p[y == 0]
    return {"n": n, "errors": k, "error_rate": k / n, "ci_low": lo, "ci_high": hi,
            # what the upper bound would be if the model made no mistakes at all on this many cases
            "zero_error_bound": rule_of_three(n),
            "margin": float(pos.min() - neg.max()),
            "n_borderline": int((np.abs(p - cut) < near).sum()), "near": near, "cut": cut}

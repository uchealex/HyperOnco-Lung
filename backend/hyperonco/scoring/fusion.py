"""From four evidence streams to one calibrated, explained score.

Stream models (one per modality) each output a probability of tumour. We turn each into an
*evidence logit*, centred so that 0 means "no evidence either way":

    e_m = logit(p_m) - logit(prevalence)

The fusion model is a logistic regression on the evidence logits:

    logit(P) = b + sum_m w_m * e_m          (missing stream -> e_m = 0, i.e. it adds nothing)

It is trained with random "modality dropout", so it has learned how to score patients who
lack a slide or a note. The contribution of stream m to one patient is simply w_m * e_m,
which is what the app shows in the "why" bar chart.

Uncertainty: split-conformal prediction on a held-out calibration set gives a prediction
set with ~90% coverage: {tumour}, {no tumour} or {both = cannot separate}.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

STREAMS = ["network", "histology", "notes", "clinical"]
TIERS = [(0, 30, "low"), (30, 70, "intermediate"), (70, 101, "high")]


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def tier_of(score: float) -> str:
    return next(name for lo, hi, name in TIERS if lo <= score < hi)


@dataclass
class ScoringModel:
    stream_models: dict = field(default_factory=dict)
    stream_features: dict = field(default_factory=dict)
    prevalence: float = 0.5
    fusion: LogisticRegression | None = None
    conformal_q: float = 0.5
    alpha: float = 0.1
    subtype_model: object = None
    metrics: dict = field(default_factory=dict)

    # ---------------------------------------------------------------- training
    def fit(self, X: dict[str, pd.DataFrame], y: pd.Series, split: pd.Series, subtype: pd.Series | None = None,
            subtype_features: pd.DataFrame | None = None, seed: int = 0):
        tr, ca, te = (split == "train"), (split == "calibration"), (split == "test")
        self.prevalence = float(y[tr].mean())
        oof = pd.DataFrame(0.0, index=y.index, columns=STREAMS)
        for m in STREAMS:
            if m not in X:
                continue
            f = X[m]
            has = f.notna().all(axis=1)
            idx = y.index[tr & has]
            model = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
            # out-of-fold predictions so the fusion layer never sees overfit stream outputs
            oof.loc[idx, m] = _logit(cross_val_predict(model, f.loc[idx], y[idx], cv=5,
                                                       method="predict_proba")[:, 1]) - _logit(self.prevalence)
            model.fit(f.loc[idx], y[idx])
            self.stream_models[m] = model
            self.stream_features[m] = list(f.columns)
        # fusion with modality dropout
        rng = np.random.default_rng(seed)
        E = oof[tr].values
        reps = [E] + [E * (rng.random(E.shape) > 0.3) for _ in range(4)]
        self.fusion = LogisticRegression(C=1.0, max_iter=2000).fit(np.vstack(reps), np.tile(y[tr].values, 5))
        # conformal calibration
        p_cal = self.predict_proba(X, index=y.index[ca])
        p_true = np.where(y[ca].values == 1, p_cal, 1 - p_cal)
        n = len(p_true)
        self.conformal_q = float(np.quantile(1 - p_true, min(1.0, np.ceil((n + 1) * (1 - self.alpha)) / n)))
        # subtype among tumours
        if subtype is not None and subtype_features is not None:
            st = tr & (y == 1) & subtype_features.notna().all(axis=1)
            self.subtype_model = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000)).fit(
                subtype_features[st], (subtype[st] == "LUSC").astype(int))
        # held-out metrics
        p_te = self.predict_proba(X, index=y.index[te])
        self.metrics = {"test_auroc_fused": float(roc_auc_score(y[te], p_te)), "n_test": int(te.sum())}
        for m in self.stream_models:
            e = self.evidence(X, y.index[te])[m]
            ok = X[m].loc[y.index[te]].notna().all(axis=1)
            if ok.sum() > 5:
                self.metrics[f"test_auroc_{m}"] = float(roc_auc_score(y[te][ok], e[ok]))
        sets = [self.prediction_set(p) for p in p_te]
        yt = y[te].values
        self.metrics["conformal_coverage"] = float(np.mean([int(t) in s for t, s in zip(yt, sets)]))
        self.metrics["uncertain_share"] = float(np.mean([len(s) == 2 for s in sets]))
        return self

    # ---------------------------------------------------------------- inference
    def evidence(self, X: dict, index) -> pd.DataFrame:
        E = pd.DataFrame(0.0, index=index, columns=STREAMS)
        for m, model in self.stream_models.items():
            f = X[m].reindex(index)
            has = f.notna().all(axis=1)
            if has.any():
                E.loc[has[has].index, m] = _logit(model.predict_proba(f[has])[:, 1]) - _logit(self.prevalence)
        return E

    def predict_proba(self, X: dict, index) -> np.ndarray:
        return self.fusion.predict_proba(self.evidence(X, index).values)[:, 1]

    def prediction_set(self, p: float) -> list[int]:
        """Conformal set. An empty set (neither class passes) is reported as both = uncertain."""
        s = [c for c, pc in ((1, p), (0, 1 - p)) if 1 - pc <= self.conformal_q]
        return s or [1, 0]

    def explain(self, X: dict, pid: str, subtype_features: pd.DataFrame | None = None) -> dict:
        e = self.evidence(X, [pid]).iloc[0]
        w = pd.Series(self.fusion.coef_[0], index=STREAMS)
        contrib = (w * e)
        p = float(self.predict_proba(X, [pid])[0])
        score = round(100 * p)
        used = [m for m in STREAMS if m in X and X[m].reindex([pid]).notna().all(axis=1).iloc[0]]
        out = {"probability": p, "score": score, "tier": tier_of(score),
               "prediction_set": ["tumour" if c == 1 else "no tumour" for c in self.prediction_set(p)],
               "baseline_logit": float(self.fusion.intercept_[0]),
               "contributions": {m: float(contrib[m]) for m in STREAMS},
               "stream_probability": {m: float(1 / (1 + np.exp(-(e[m] + _logit(self.prevalence))))) if m in used else None
                                      for m in STREAMS},
               "streams_used": used}
        if self.subtype_model is not None and subtype_features is not None and subtype_features.loc[[pid]].notna().all(axis=1).iloc[0]:
            out["p_lusc"] = float(self.subtype_model.predict_proba(subtype_features.loc[[pid]])[0, 1])
        return out

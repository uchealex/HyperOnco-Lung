"""Fusion for the real-data app.

Why the fusion is FIXED here (not learned as in the synthetic preview):
  public data has no patients with all streams AND a tumour/normal label:
    - CPTAC samples have proteomics (network stream), labelled tumour / normal adjacent tissue
    - TCGA tissue slides have histology, labelled tumour / normal
    - notes and clinical data exist per PATIENT, and every TCGA/CPTAC patient has cancer, so
      there are no negatives to learn "tumour vs no tumour" from them
  So the network and histology streams are each trained and calibrated on their own cohort, and
  combined as a sum of evidence logits (each centred on its training prevalence):
      logit(P) = logit(prior) + e_network + e_histology

  PATIENT-ALIGNED MODE (CPTAC proteomics + CPTAC H&E slides of the same samples):
  when enough calibration samples carry BOTH streams, the fusion weights are LEARNED
  (logistic regression on the two evidence logits) on one half of the calibration patients, and the
  conformal threshold is set on the other half, so neither is tuned on the data that checks it.
  The H&E subtype model also adds its LSCC evidence to the proteomics subtype model.
  This is the naive-Bayes combination: correct if the streams are conditionally independent
  given the label. Notes and clinical data are shown and used by the assistant, NOT scored,
  until hospital data with benign lesions allows training them (weights then become learnable).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ..scoring.fusion import STREAMS, tier_of


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


class RealScoring:
    def __init__(self, network_bundle: dict | None, histology_prevalence: float = 0.5, prior: float = 0.5, alpha: float = 0.1):
        self.net = network_bundle
        self.hist_prev = histology_prevalence
        self.prior = prior
        self.alpha = alpha
        self.conformal_q = 0.5
        self.metrics: dict = {}
        self.weights = {"network": 1.0 if network_bundle else 0.0, "histology": 1.0}
        self.intercept = float(_logit(prior))
        self.fusion_mode = "fixed (naive Bayes)"
        self._sync_fusion()

    def _sync_fusion(self):
        w = [self.weights["network"], self.weights["histology"], 0.0, 0.0]
        self.fusion = SimpleNamespace(coef_=np.array([w]), intercept_=np.array([self.intercept]))   # read by the Monitoring page

    # ------------------------------------------------------------------ evidence
    def evidence(self, X: dict, index) -> pd.DataFrame:
        E = pd.DataFrame(0.0, index=index, columns=STREAMS)
        if self.net is not None and "network" in X:
            f = X["network"].reindex(index)[self.net["features"]]
            ok = f.notna().all(axis=1)
            if ok.any():
                p = self.net["model"].predict_proba(f[ok])[:, 1]
                E.loc[ok[ok].index, "network"] = _logit(p) - _logit(self.net["prevalence"])
        if "histology" in X:
            h = X["histology"].reindex(index)["slide_logit"]
            ok = h.notna()
            E.loc[ok[ok].index, "histology"] = h[ok].values - _logit(self.hist_prev)
        return E

    def _weighted(self, E: pd.DataFrame) -> pd.DataFrame:
        return E.mul(pd.Series({m: self.weights.get(m, 0.0) for m in E.columns}), axis=1)

    def predict_proba(self, X, index) -> np.ndarray:
        return 1 / (1 + np.exp(-(self.intercept + self._weighted(self.evidence(X, index)).sum(axis=1).values)))

    def learn_fusion(self, X, labels: pd.Series, idx, min_both: int = 20) -> bool:
        """Learn stream weights on samples that have BOTH streams (patient-aligned data). Returns True if learned."""
        from sklearn.linear_model import LogisticRegression
        E = self.evidence(X, idx)
        both = (E["network"] != 0) & (E["histology"] != 0)
        y = labels[idx][both]
        if both.sum() < min_both or y.nunique() < 2:
            return False
        lr = LogisticRegression(C=1.0).fit(E.loc[both, ["network", "histology"]].values, y.values)
        self.weights = {"network": float(lr.coef_[0, 0]), "histology": float(lr.coef_[0, 1])}
        self.intercept = float(lr.intercept_[0])
        self.fusion_mode = f"learned on {int(both.sum())} calibration samples with both streams"
        self._sync_fusion()
        return True

    def prediction_set(self, p: float) -> list[int]:
        s = [c for c, pc in ((1, p), (0, 1 - p)) if 1 - pc <= self.conformal_q]
        return s or [1, 0]

    # ------------------------------------------------------------------ calibration + metrics
    def calibrate(self, X, labels: pd.Series, split: pd.Series, groups: pd.Series | None = None):
        cal = labels.index[(split == "calibration") & labels.notna()]
        if groups is not None:
            # patient-aligned: fusion on half of the calibration PATIENTS, conformal on the other half
            pts = np.array(sorted(groups[cal].unique()))
            np.random.default_rng(0).shuffle(pts)
            half = set(pts[: len(pts) // 2])
            fit_idx = [i for i in cal if groups[i] in half]
            if self.learn_fusion(X, labels, fit_idx):
                cal = pd.Index([i for i in cal if groups[i] not in half])
        p = self.predict_proba(X, cal)
        y = labels[cal].values
        p_true = np.where(y == 1, p, 1 - p)
        n = len(p_true)
        self.conformal_q = float(np.quantile(1 - p_true, min(1.0, np.ceil((n + 1) * (1 - self.alpha)) / n))) if n else 0.5
        te = labels.index[(split == "test") & labels.notna()]
        pt, yt = self.predict_proba(X, te), labels[te].values
        E = self.evidence(X, te)
        self.metrics = {"n_test": int(len(te)), "n_calibration": int(n), "fusion": self.fusion_mode}
        if len(set(yt)) > 1:
            self.metrics["test_auroc_fused"] = float(roc_auc_score(yt, pt))
        for m in ("network", "histology"):
            used = (E[m] != 0).values
            if used.sum() > 5 and len(set(yt[used])) > 1:
                self.metrics[f"test_auroc_{m}"] = float(roc_auc_score(yt[used], E[m].values[used]))
        sets = [self.prediction_set(x) for x in pt]
        self.metrics["conformal_coverage"] = float(np.mean([int(t) in s for t, s in zip(yt, sets)])) if len(yt) else float("nan")
        self.metrics["uncertain_share"] = float(np.mean([len(s) == 2 for s in sets])) if len(yt) else float("nan")
        return self

    # ------------------------------------------------------------------ per patient
    def explain(self, X: dict, pid: str, subtype_features: pd.DataFrame | None = None) -> dict:
        e = self._weighted(self.evidence(X, [pid])).iloc[0]
        raw = self.evidence(X, [pid]).iloc[0]
        p = float(1 / (1 + np.exp(-(self.intercept + e.sum()))))
        score = round(100 * p)
        used = []
        if self.net is not None and X["network"].reindex([pid])[self.net["features"]].notna().all(axis=1).iloc[0]:
            used.append("network")
        if X["histology"].reindex([pid])["slide_logit"].notna().iloc[0]:
            used.append("histology")
        prev = {"network": self.net["prevalence"] if self.net else 0.5, "histology": self.hist_prev}
        out = {"probability": p, "score": score, "tier": tier_of(score),
               "prediction_set": ["tumour" if c == 1 else "no tumour" for c in self.prediction_set(p)],
               "baseline_logit": float(self.intercept), "fusion_mode": self.fusion_mode,
               "contributions": {m: float(e[m]) for m in STREAMS},
               "stream_probability": {m: (float(1 / (1 + np.exp(-(raw[m] + _logit(prev[m]))))) if m in used else None)
                                      for m in STREAMS},
               "streams_used": used, "not_scored": ["notes", "clinical"]}
        # subtype: proteomics model and H&E subtype model, each centred at 0.5 -> evidence adds
        votes = {}
        if "network" in used and self.net.get("subtype") is not None:
            f = X["network"].loc[[pid], self.net["features"]]
            votes["proteomics"] = float(self.net["subtype"].predict_proba(f)[0, 1])
        if "subtype_logit" in X["histology"] and pd.notna(X["histology"].reindex([pid])["subtype_logit"].iloc[0]):
            votes["H&E"] = float(1 / (1 + np.exp(-X["histology"].loc[pid, "subtype_logit"])))
        if votes:
            out["p_lusc"] = float(1 / (1 + np.exp(-sum(_logit(v) for v in votes.values()))))
            out["p_lusc_sources"] = votes
        return out

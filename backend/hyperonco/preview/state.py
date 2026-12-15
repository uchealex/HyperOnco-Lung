"""Builds everything the preview app shows, end to end, from the HyperOnco network model + synthetic patients.

    proteomics (log2) --z-score vs normal reference--> protein z
    protein z --hyperbolic kernel--> lipid/metabolite activity --> module scores, dysregulation
    slide tiles --attention pooling--> slide evidence
    note --leakage guard--> redacted note --extraction--> risk factors
    4 stream models --fusion--> score, tier, prediction set, contributions
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..demo.synthetic import make_cohort, protein_layer
from ..histology.attention import attention_pool
from ..network import HyperbolicNetwork
from ..network.propagation import PropagationKernel, dysregulation_index, module_scores
from ..rag.simple import Retriever
from ..scoring.fusion import ScoringModel
from ..text.notes import evidence_spans, extract, redact

NOTE_FEATURES = ["pack_years", "nodule_mm", "spiculated", "haemoptysis", "weight_loss", "cough", "dyspnoea", "copd"]


@dataclass
class PreviewState:
    net: HyperbolicNetwork
    tables: object                         # distance tables incl. (demo) protein blocks
    nodes: pd.DataFrame                    # network nodes incl. demo proteins
    kernel: PropagationKernel
    cohort: object
    protein_z: pd.DataFrame
    activity: pd.DataFrame
    coverage: pd.DataFrame
    modules: pd.DataFrame
    dysregulation: pd.Series
    histology: dict
    notes: dict
    X: dict
    model: ScoringModel
    results: dict
    retriever: Retriever
    audit: list = field(default_factory=list)
    built_at: float = field(default_factory=time.time)
    note_medians: dict = field(default_factory=dict)
    arrival: dict = field(default_factory=dict)        # patient -> visit date
    outcomes: dict = field(default_factory=dict)       # patient -> confirmed diagnosis entered by staff
    protein_source: str = "placeholder"                # "real" protein tables or "placeholder" proteins


def zscore(log2: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    mu, sd = reference.mean(), reference.std(ddof=1)
    return (log2 - mu) / sd


def process_note(txt: str | None) -> dict | None:
    if not txt or not txt.strip():
        return None
    clean, removed = redact(txt)
    return {"original": txt, "redacted": clean, "removed": removed, "features": extract(clean),
            "spans": evidence_spans(clean)}


def note_feature_frame(notes: dict, medians: dict | None = None):
    """Note features with missing-value handling. Medians come from the cohort and are reused for new patients."""
    nf = pd.DataFrame({pid: (n["features"] if n else {f: np.nan for f in NOTE_FEATURES}) for pid, n in notes.items()}).T
    nf = nf.reindex(columns=NOTE_FEATURES).astype(float)
    if medians is None:
        medians = {"nodule_mm": float(nf["nodule_mm"].median()), "pack_years": float(nf["pack_years"].median())}
    nf["nodule_missing"] = nf["nodule_mm"].isna().astype(float)
    nf["nodule_mm"] = nf["nodule_mm"].fillna(medians["nodule_mm"])
    nf["spiculated"] = nf["spiculated"].fillna(0)
    nf["pack_years"] = nf["pack_years"].fillna(medians["pack_years"])
    nf.loc[[pid for pid, n in notes.items() if n is None]] = np.nan
    return nf, medians


def histology_feature_frame(histo: dict) -> pd.DataFrame:
    return pd.DataFrame({pid: ({"slide_logit": h["slide_logit"], "tumour_tile_share": h["tumour_tile_share"]}
                               if h else {"slide_logit": np.nan, "tumour_tile_share": np.nan})
                         for pid, h in histo.items()}).T.astype(float)


def network_block(z: pd.DataFrame, kernel: PropagationKernel, nodes: pd.DataFrame):
    act, cov = kernel.propagate(z)
    has_prot = z.notna().any(axis=1)
    act[~has_prot] = np.nan
    mods = module_scores(act, z, nodes)
    dys = dysregulation_index(act, nodes)
    return act, cov, mods, dys, mods.join(dys).where(has_prot, np.nan)


def build_state(root: Path, k: int = 5, tau: float = 3.0, seed: int = 11) -> PreviewState:
    root = Path(root)
    net = HyperbolicNetwork.load(root / "data" / "network" / "model")
    tables, prot, protein_source = protein_layer(net)   # real protein tables if present, else placeholders
    nodes = pd.concat([net.nodes[["type", "r", "theta", "module"]], prot])
    nodes = nodes[~nodes.index.duplicated()]            # real proteins are already part of the network model
    kernel = PropagationKernel.build(tables, k=k, tau=tau)

    cohort = make_cohort(prot, seed=seed)
    z = zscore(cohort.proteomics_log2, cohort.reference_log2)
    act, cov, mods, dys, net_feat = network_block(z, kernel, nodes)
    histo = {pid: (attention_pool(t) if t is not None else None) for pid, t in cohort.tiles.items()}
    notes = {pid: process_note(txt) for pid, txt in cohort.notes.items()}

    ids = cohort.clinical.index
    nf, medians = note_feature_frame(notes)
    clin = pd.DataFrame({"age": cohort.clinical.age, "male": (cohort.clinical.sex == "M").astype(float)})
    X = {"network": net_feat.reindex(ids), "histology": histology_feature_frame(histo).reindex(ids),
         "notes": nf.reindex(ids), "clinical": clin}

    y = cohort.clinical.label
    model = ScoringModel().fit(X, y, cohort.clinical.split, subtype=cohort.clinical.subtype,
                               subtype_features=X["network"])
    results = {pid: model.explain(X, pid, subtype_features=X["network"]) for pid in ids}

    ret = Retriever()
    ret.add_folder(root / "data" / "kb")
    for pid, n in notes.items():
        if n:
            ret.add_text(n["original"], source=f"Clinical note {pid}", heading="Doctor's note", patient_id=pid)
    ret.build()

    st = PreviewState(net, tables, nodes, kernel, cohort, z, act, cov, mods, dys, histo, notes, X, model, results, ret)
    st.note_medians = medians
    st.protein_source = protein_source
    rng = np.random.default_rng(3)   # simulated visit dates over the last 12 weeks
    st.arrival = dict(zip(ids, (pd.Timestamp("2026-12-07") - pd.to_timedelta(rng.integers(0, 84, len(ids)), unit="D"))))
    return st

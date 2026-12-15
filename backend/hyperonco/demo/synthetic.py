"""SYNTHETIC demo data for the app preview. Nothing here is real patient data.

1. Demo proteins: until the lipid-protein and metabolite-protein distance tables are added, we
   place 80 placeholder proteins ("demoprot:P01".."P80") inside the fitted disk and compute
   their distances to the real lipids and metabolites. Their positions are invented, so
   biological interpretations of them are meaningless.
2. Demo cohort: patients with proteomics (log2 abundances), H&E tile predictions,
   a doctor's note and basic clinical data, with a planted tumour signal.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..network.geometry import pairwise_distance
from ..network.loader import NetworkTables

DEMO_PREFIX = "demoprot"


def protein_layer(net, n_demo: int = 80, seed: int = 7):
    """Use the REAL protein tables if the network model has them; otherwise build placeholders.

    Returns (tables, protein_nodes, source) with source = "real" or "placeholder".
    """
    has_real = any("protein" in key for key in net.tables.blocks)
    if has_real:
        prot = net.nodes[net.nodes.type == "protein"][["type", "r", "theta", "module"]]
        return net.tables, prot, "real"
    tables, prot = add_demo_proteins(net, n=n_demo, seed=seed)
    return tables, prot, "placeholder"


def add_demo_proteins(net, n: int = 80, seed: int = 7):
    """Return (tables_with_protein_blocks, protein_nodes) without touching the network files."""
    rng = np.random.default_rng(seed)
    nodes = net.nodes
    mods = sorted(nodes["module"].unique(), key=lambda s: int(s[1:]))
    centre = {m: np.angle(np.exp(1j * nodes.theta[nodes.module == m]).mean()) for m in mods}
    pick = [mods[i % len(mods)] for i in range(n)]
    rng.shuffle(pick)
    theta = np.array([centre[m] for m in pick]) + rng.normal(0, 0.06, n)
    r = rng.uniform(nodes.r.quantile(0.05), nodes.r.quantile(0.6), n)
    ids = [f"{DEMO_PREFIX}:P{i + 1:02d}" for i in range(n)]
    prot = pd.DataFrame({"type": "protein", "r": r, "theta": theta % (2 * np.pi), "module": pick}, index=ids)

    blocks = dict(net.tables.blocks)
    for kind in ("lipid", "metabolite"):
        sub = nodes[nodes.type == kind]
        d = pairwise_distance(sub.r.values, sub.theta.values, r, prot.theta.values)
        d += rng.normal(0, 0.3, d.shape)  # same order of error as the real 2-D fit
        blocks[(kind, "protein")] = pd.DataFrame(d, index=sub.index, columns=ids)
    return NetworkTables(blocks), prot


@dataclass
class DemoCohort:
    clinical: pd.DataFrame          # patient_id -> age, sex, label, subtype, split
    proteomics_log2: pd.DataFrame   # patients x proteins, raw log2 abundance (NaN = not detected)
    reference_log2: pd.DataFrame    # normal-tissue reference samples x proteins
    tiles: dict                     # patient_id -> DataFrame(row, col, tumour_logit) or None
    notes: dict                     # patient_id -> str or None
    signature: dict                 # which modules carry the planted signal


def make_cohort(prot_nodes: pd.DataFrame, n: int = 160, n_reference: int = 40, seed: int = 11) -> DemoCohort:
    rng = np.random.default_rng(seed)
    proteins = list(prot_nodes.index)
    # planted signal: M4, M9 up, M7 down, M2 squamous; falls back to other modules that contain proteins
    mods = sorted(prot_nodes.module.unique(), key=lambda s: int(s[1:]))
    pick = lambda want, i: want if want in mods else mods[i % len(mods)]
    sig = {"up": [pick("M4", 3), pick("M9", 8)], "down": [pick("M7", 6)], "lusc_up": [pick("M2", 1)]}
    effect = np.zeros(len(proteins))
    effect[prot_nodes.module.isin(sig["up"]).values] = 1.1
    effect[prot_nodes.module.isin(sig["down"]).values] = -0.9
    lusc = prot_nodes.module.isin(sig["lusc_up"]).values * 1.0

    base = rng.normal(20, 2, len(proteins))          # protein-specific log2 abundance
    sd = rng.uniform(0.4, 0.8, len(proteins))

    def sample(m):
        return base + rng.normal(0, 1, (m, len(proteins))) * sd

    ref = pd.DataFrame(sample(n_reference), columns=proteins,
                       index=[f"REF-{i + 1:03d}" for i in range(n_reference)])

    ids = [f"DEMO-{i + 1:03d}" for i in range(n)]
    label = (rng.random(n) < 0.55).astype(int)
    subtype = np.where(label == 1, np.where(rng.random(n) < 0.55, "LUAD", "LUSC"), "none")
    strength = rng.uniform(0.15, 1.2, n) * label
    x = sample(n) + np.outer(strength, effect * sd) + np.outer((subtype == "LUSC") * strength, lusc * sd)
    x[rng.random(x.shape) < 0.08] = np.nan          # proteins not detected in some samples
    has_prot = rng.random(n) > 0.08
    x[~has_prot] = np.nan
    prot_df = pd.DataFrame(x, index=ids, columns=proteins)

    age = np.clip(rng.normal(62 + 5 * label, 9), 35, 89).round()
    sex = rng.choice(["F", "M"], n)
    pack = np.clip(rng.gamma(2.5 + 1.2 * label, 9), 0, 120).round()
    pack[rng.random(n) < 0.18 * (1 - label) + 0.06] = 0
    split = rng.choice(["train", "calibration", "test"], n, p=[0.6, 0.2, 0.2])
    clinical = pd.DataFrame({"age": age, "sex": sex, "pack_years": pack, "label": label,
                             "subtype": subtype, "split": split, "tumour_strength": strength}, index=ids)
    clinical.index.name = "patient_id"

    tiles, notes = {}, {}
    for i, pid in enumerate(ids):
        tiles[pid] = None if rng.random() < 0.1 else _slide(rng, label[i], strength[i])
        notes[pid] = None if rng.random() < 0.06 else _note(rng, clinical.loc[pid])
    return DemoCohort(clinical, prot_df, ref, tiles, notes, sig)


def _slide(rng, y, s, g=8):
    rr, cc = np.meshgrid(np.arange(g), np.arange(g), indexing="ij")

    def blob(rad):
        c = rng.uniform(1.5, g - 2.5, 2)
        return (rr - c[0]) ** 2 + (cc - c[1]) ** 2 <= rad ** 2

    tumour = blob(0.6 + 2.4 * s * rng.uniform(0.5, 1.0)) if y else np.zeros((g, g), bool)
    # inflammation / reactive changes look tumour-like to an H&E model: the main source of false positives
    mimic = blob(rng.uniform(0.8, 2.0)) if rng.random() < 0.3 else np.zeros((g, g), bool)
    tissue = rng.random((g, g)) > 0.12
    logit = np.where(tumour, 1.4, np.where(mimic, 0.6, -1.6)) + rng.normal(0, 1.5, (g, g))
    df = pd.DataFrame({"row": rr.ravel(), "col": cc.ravel(), "tumour_logit": logit.ravel(), "tissue": tissue.ravel()})
    return df[df.tissue].drop(columns="tissue").reset_index(drop=True)


SYMPTOMS = ["persistent cough", "haemoptysis", "unintentional weight loss", "dyspnoea on exertion", "chest pain"]


def _note(rng, row):
    y = row.label
    sx = "woman" if row.sex == "F" else "man"
    smoke = (f"Former smoker, approximately {int(row.pack_years)} pack-years." if row.pack_years > 0
             else "Never smoker.")
    p_sym = [0.5 + 0.05 * y, 0.08 + 0.12 * y, 0.08 + 0.12 * y, 0.3 + 0.08 * y, 0.15 + 0.05 * y]
    sym = [s for s, p in zip(SYMPTOMS, p_sym) if rng.random() < p]
    size = int(np.clip(rng.normal(11 + 7 * y * (0.4 + row.tumour_strength), 6), 3, 60))
    spic = rng.random() < (0.18 + 0.3 * y)
    lobe = rng.choice(["right upper", "right lower", "left upper", "left lower", "middle"])
    lines = [
        f"{int(row.age)}-year-old {sx} referred to the thoracic clinic.",
        smoke,
        ("Presents with " + ", ".join(sym) + ".") if sym else "Asymptomatic; incidental finding on imaging.",
        f"CT chest: {size} mm {'spiculated' if spic else 'smooth-margined'} nodule in the {lobe} lobe.",
    ]
    if rng.random() < 0.25:
        lines.append("History of COPD on inhaled therapy.")
    if y and rng.random() < 0.35:   # diagnosis leaks into some notes -> the leakage guard must remove it
        lines.append(f"Biopsy confirms {'adenocarcinoma' if row.subtype == 'LUAD' else 'squamous cell carcinoma'}.")
    lines.append("Plan: discuss at multidisciplinary tumour board.")
    return " ".join(lines)

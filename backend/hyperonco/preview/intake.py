"""Scoring a NEW patient entered by hospital staff.

Inputs (all but age/sex optional, so the score works with whatever evidence exists):
  - age, sex
  - doctor's note (free text)
  - proteomics result file (CSV) from the proteomics lab: protein, log2_abundance
  - slide result file (CSV): one row per tile with row, col, tumour_prob. In production the
    scanner's whole-slide image goes through the tile model automatically (milestone 3);
    in the preview, staff upload that tile output.

Nothing is retrained: the patient runs through the same frozen pipeline as everyone else.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

from ..demo.synthetic import _note, _slide
from ..histology.attention import attention_pool
from .state import histology_feature_frame, network_block, note_feature_frame, process_note, zscore


class IntakeError(ValueError):
    """Problem with uploaded data, explained in words staff can act on."""


# ------------------------------------------------------------------ parsing
def parse_proteomics(text: str, known: list[str]) -> tuple[pd.Series, dict]:
    try:
        df = pd.read_csv(io.StringIO(text.strip()))
    except Exception as e:  # noqa: BLE001
        raise IntakeError(f"Proteomics file is not a readable CSV ({e}).")
    cols = [c.strip().lower() for c in df.columns]
    if len(df.columns) >= 2 and cols[0] in ("protein", "gene", "id", "uniprot") and len(df) > 1:
        s = pd.Series(pd.to_numeric(df.iloc[:, 1], errors="coerce").values, index=df.iloc[:, 0].astype(str).str.strip())
    elif len(df) == 1:                      # wide: header = proteins, one row of values
        s = pd.to_numeric(df.iloc[0], errors="coerce")
        s.index = s.index.astype(str).str.strip()
    else:
        raise IntakeError("Proteomics CSV needs columns 'protein,log2_abundance' (one row per protein).")
    alias = {k.split(":")[-1]: k for k in known} | {k: k for k in known}
    s.index = [alias.get(i, alias.get(i.split(":")[-1], i)) for i in s.index]
    s = s[~s.index.duplicated()]
    matched = s.index.intersection(known)
    if s.notna().sum() == 0:
        raise IntakeError("No numeric values found in the proteomics file.")
    info = {"rows": int(len(s)), "matched": int(len(matched)), "network_proteins": len(known),
            "unmatched_examples": [i for i in s.index if i not in known][:5]}
    if len(matched) == 0:
        raise IntakeError(f"None of the {len(s)} proteins match the network (e.g. {info['unmatched_examples'][:3]}). "
                          "Check the protein ID format.")
    return s.reindex(known), info


def parse_tiles(text: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(io.StringIO(text.strip()))
    except Exception as e:  # noqa: BLE001
        raise IntakeError(f"Slide file is not a readable CSV ({e}).")
    df.columns = [c.strip().lower() for c in df.columns]
    if not {"row", "col"} <= set(df.columns) or not ({"tumour_prob"} & set(df.columns) or {"tumour_logit"} & set(df.columns)):
        raise IntakeError("Slide CSV needs columns 'row,col,tumour_prob' (one row per tissue tile).")
    if "tumour_logit" not in df:
        p = pd.to_numeric(df["tumour_prob"], errors="coerce").clip(1e-4, 1 - 1e-4)
        if p.isna().any() or (df["tumour_prob"].astype(float) > 1).any():
            raise IntakeError("tumour_prob must be numbers between 0 and 1.")
        df["tumour_logit"] = np.log(p / (1 - p))
    df = df[["row", "col", "tumour_logit"]].astype({"row": int, "col": int, "tumour_logit": float})
    if df.row.max() > 7 or df.col.max() > 7 or df.row.min() < 0 or df.col.min() < 0:
        raise IntakeError("The preview shows an 8 × 8 tile grid: row and col must be between 0 and 7.")
    if len(df) < 5:
        raise IntakeError("Too few tiles (need at least 5 tissue tiles).")
    return df.reset_index(drop=True)


# ------------------------------------------------------------------ scoring
def add_patient(state, age: float, sex: str, note: str | None = None, proteomics_csv: str | None = None,
                tiles_csv: str | None = None, patient_id: str | None = None, visit_date: str | None = None) -> dict:
    if not (0 < float(age) < 120):
        raise IntakeError("Age must be between 0 and 120.")
    if sex not in ("F", "M"):
        raise IntakeError("Sex must be F or M.")
    n_new = sum(1 for p in state.cohort.clinical.index if p.startswith("NEW-")) + 1
    pid = (patient_id or "").strip() or f"NEW-{n_new:03d}"
    if pid in state.results:
        raise IntakeError(f"Patient ID {pid} already exists.")

    proteins = list(state.protein_z.columns)
    info = {}
    log2 = pd.Series(np.nan, index=proteins)
    if proteomics_csv and proteomics_csv.strip():
        log2, info["proteomics"] = parse_proteomics(proteomics_csv, proteins)
    tiles = parse_tiles(tiles_csv) if tiles_csv and tiles_csv.strip() else None
    note_d = process_note(note)

    # 1 network: z-score against the normal reference, propagate, module scores
    z = zscore(log2.to_frame(pid).T, state.cohort.reference_log2)
    act, cov, mods, dys, net_feat = network_block(z, state.kernel, state.nodes)
    # 2 histology, 3 note features (same imputation values as the training cohort)
    histo = attention_pool(tiles) if tiles is not None else None
    nf, _ = note_feature_frame({pid: note_d}, state.note_medians)
    feats = {"network": net_feat, "histology": histology_feature_frame({pid: histo}), "notes": nf,
             "clinical": pd.DataFrame({"age": [float(age)], "male": [float(sex == "M")]}, index=[pid])}

    # register the patient everywhere the app looks
    st = state
    st.protein_z = pd.concat([st.protein_z, z])
    st.cohort.proteomics_log2 = pd.concat([st.cohort.proteomics_log2, log2.to_frame(pid).T])
    st.activity, st.coverage = pd.concat([st.activity, act]), pd.concat([st.coverage, cov])
    st.modules, st.dysregulation = pd.concat([st.modules, mods]), pd.concat([st.dysregulation, dys])
    for k, f in feats.items():
        st.X[k] = pd.concat([st.X[k], f.reindex(columns=st.X[k].columns)])
    pack = note_d["features"]["pack_years"] if note_d and note_d["features"]["pack_years"] is not None else np.nan
    row = pd.DataFrame({"age": [float(age)], "sex": [sex], "pack_years": [pack], "label": [np.nan],
                        "subtype": ["unknown"], "split": ["new"], "tumour_strength": [np.nan]}, index=[pid])
    st.cohort.clinical = pd.concat([st.cohort.clinical, row])
    st.cohort.clinical.index.name = "patient_id"
    st.cohort.tiles[pid], st.cohort.notes[pid] = tiles, note
    st.histology[pid], st.notes[pid] = histo, note_d
    st.arrival[pid] = pd.Timestamp(visit_date) if visit_date else pd.Timestamp.today().normalize()
    st.results[pid] = st.model.explain(st.X, pid, subtype_features=st.X["network"])
    if note_d:
        st.retriever.add_text(note_d["original"], source=f"Clinical note {pid}", heading="Doctor's note", patient_id=pid)
        st.retriever.build()
    st.audit.append({"time": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"), "patient_id": pid,
                     "question": "[new assessment scored]", "intent": "intake", "latency_ms": 0,
                     "tools": [k for k in ("proteomics", "slide", "note") if
                               {"proteomics": proteomics_csv, "slide": tiles_csv, "note": note}[k]]})
    return {"patient_id": pid, "score": st.results[pid]["score"], "info": info}


# ------------------------------------------------------------------ example files (synthetic)
def example_inputs(state, kind: str = "tumour", seed: int | None = None) -> dict:
    """Synthetic example files in exactly the upload formats, to try the form."""
    rng = np.random.default_rng(seed)
    ref = state.cohort.reference_log2
    mu, sd = ref.mean(), ref.std()
    y = 1 if kind == "tumour" else 0
    strength = rng.uniform(0.6, 1.1) if y else 0.0
    nodes = state.nodes.loc[ref.columns]
    sig = state.cohort.signature
    eff = np.where(nodes.module.isin(sig["up"]), 1.1, np.where(nodes.module.isin(sig["down"]), -0.9, 0.0))
    x = mu.values + rng.normal(0, 1, len(mu)) * sd.values + strength * eff * sd.values
    keep = rng.random(len(x)) > 0.08
    prot_csv = "protein,log2_abundance\n" + "\n".join(f"{p.split(':')[-1]},{v:.3f}" for p, v, k in zip(ref.columns, x, keep) if k)
    t = _slide(rng, y, strength)
    tiles_csv = "row,col,tumour_prob\n" + "\n".join(f"{r},{c},{1 / (1 + np.exp(-l)):.3f}" for r, c, l in zip(t.row, t.col, t.tumour_logit))
    age = int(np.clip(rng.normal(66 if y else 60, 8), 35, 89))
    sex = str(rng.choice(["F", "M"]))
    row = pd.Series({"age": age, "sex": sex, "pack_years": float(np.clip(rng.gamma(3.5 if y else 2.5, 9), 0, 90).round()),
                     "label": y, "subtype": "LUAD", "tumour_strength": strength})
    note = _note(rng, row)
    return {"age": age, "sex": sex, "note": note, "proteomics_csv": prot_csv, "tiles_csv": tiles_csv}

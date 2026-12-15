"""Assemble the app from REAL data and REAL models (the counterpart of preview.state.build_state).

Inputs (produced by notebooks 02-04):
  data/network/model/                     fitted network incl. protein layer (notebook 01)
  models/network/                         network-stream model, normal reference, kernel, samples split
  models/histology/                       ABMIL weights + slides.csv (split, features)   [optional]
  data/real/cptac/                        CPTAC proteomics + clinical
  data/real/gdc/clinical.csv              TCGA clinical                                   [optional]
  data/real/gdc/reports_text.csv          pathology report text (patient_id, text)       [optional]
  local models via Ollama                 chat + embeddings                               [optional]

App patients = the calibration and test samples of both cohorts (never the training samples):
  CPTAC sample  -> network stream (proteomics), tumour or normal adjacent tissue
  TCGA slide    -> histology stream, tumour or normal tissue slide
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd

from ..agent.llm_agent import LLMAgent
from ..models.llm import OllamaClient
from ..network import HyperbolicNetwork
from ..network.biology import CuratedBiology
from ..network.propagation import PropagationKernel
from ..preview.state import NOTE_FEATURES, PreviewState, network_block, process_note
from ..rag.hybrid import HybridRetriever
from ..text.llm_extract import llm_extract
from .config import Paths
from .cptac_data import load_saved
from .network_stream import stream_features, to_z
from .scoring import RealScoring
from .uniprot import map_columns


def load_network_stream(P: Paths, net: HyperbolicNetwork):
    folder = P.models / "network"
    if not (folder / "network_model.joblib").exists():
        return None
    cfg = json.loads((folder / "config.json").read_text())
    W = pd.read_pickle(folder / "kernel_weights.pkl").astype(float)
    return {"bundle": joblib.load(folder / "network_model.joblib"), "reference": pd.read_pickle(folder / "reference.pkl"),
            "kernel": PropagationKernel(W, cfg["tau"], cfg["k"], cfg.get("mode", "nearest")), "config": cfg,
            "gene_to_acc": json.loads((folder / "gene_to_accession.json").read_text()),
            "samples": pd.read_csv(folder / "samples_split.csv", index_col=0)}


def load_histology_stream(P: Paths):
    folder = P.models / "histology"
    if not (folder / "abmil.pt").exists():
        return None
    from ..histology.abmil import ABMIL
    m = ABMIL.load(folder)
    return {"model": m, "slides": pd.read_csv(folder / "slides.csv", index_col=0), "meta": m.meta}


def load_cptac_histology(P: Paths):
    """Slide models trained on CPTAC H&E slides aligned with the proteomics (scripts/train_cptac_histology.py)."""
    folder = P.models / "histology_cptac"
    if not (folder / "tumour" / "abmil.pt").exists():
        return None
    from ..histology.abmil import ABMIL
    from .cptac_histology import slide_table
    tm = ABMIL.load(folder / "tumour")
    sm = ABMIL.load(folder / "subtype") if (folder / "subtype" / "abmil.pt").exists() else None
    t = slide_table(P.cptac / "slides_selected.csv", P.cptac / "slides", P.real / "features_cptac")
    t = t[[Path(f).exists() for f in t.features]]
    return {"model": tm, "subtype_model": sm, "slides": t, "meta": tm.meta, "aligned": True}


def _score_slide(hs: dict, feat_file: str):
    from ..histology.encoder import load_features
    f = load_features(Path(feat_file))
    pred = hs["model"].predict(f["features"])
    g = f["grid"]
    tiles = pd.DataFrame({"row": g[:, 0] - g[:, 0].min(), "col": g[:, 1] - g[:, 1].min(), "tumour_logit": pred["tile_logits"]})
    histo = {"slide_logit": pred["slide_logit"], "slide_prob": pred["slide_prob"], "attention": pred["attention"],
             "n_tiles": int(len(g)), "tumour_tile_share": float((pred["tile_logits"] > 0).mean())}
    if hs.get("subtype_model") is not None:
        sp = hs["subtype_model"].predict(f["features"])
        histo["subtype_logit"], histo["p_lusc_he"] = float(sp["slide_logit"]), float(sp["slide_prob"])
    return tiles, histo


def build_real_state(root, use_llm: bool = True, quiet: bool = False) -> PreviewState:
    P = Paths(root)
    say = (lambda *a: None) if quiet else print
    net = HyperbolicNetwork.load(P.network_model)
    nodes = net.nodes[["type", "r", "theta", "module"]]
    if not (nodes.type == "protein").any():
        raise RuntimeError("The network model has no protein layer. Add the protein tables and rerun notebook 01.")
    ns = load_network_stream(P, net)
    hc = load_cptac_histology(P) if ns is not None else None
    hs = hc or load_histology_stream(P)          # aligned CPTAC slides replace the separate TCGA cohort
    if ns is None and hs is None:
        raise RuntimeError("No trained models found. Run notebook 03 (network) and/or 04 (histology) first.")
    client = OllamaClient() if use_llm else None
    llm_ok = bool(client and client.status().get("chat"))
    say(f"local LLM: {'available (' + client.chat_model + ')' if llm_ok else 'not available, template answers will be used'}")
    if llm_ok:
        client.warm_up()

    clin_rows, frames = [], {"network": [], "histology": []}
    protein_z = activity = coverage = modules = dysreg = None
    tiles, histo, notes_txt = {}, {}, {}

    # ---------------------------------------------------------------- CPTAC (network stream)
    if ns is not None:
        data = load_saved(P.cptac)
        smp = ns["samples"]
        app = smp.index[smp.split.isin(["calibration", "test"])]
        log2, _ = map_columns(data["proteomics"].loc[app], ns["gene_to_acc"], list(nodes.index[nodes.type == "protein"]))
        protein_z = to_z(log2, ns["reference"])
        activity, coverage, modules, dysreg, _ = network_block(protein_z, ns["kernel"], nodes)
        frames["network"].append(stream_features(activity, modules, dysreg, ns["bundle"].get("feature_set", "modules")))
        cl = data["clinical"]
        for sid in app:
            r = smp.loc[sid]
            c = cl.loc[r.patient_id] if r.patient_id in cl.index else pd.Series(dtype=object)
            clin_rows.append({"patient_id": sid, "age": c.get("age", np.nan), "sex": c.get("sex", np.nan),
                              "pack_years": c.get("pack_years", np.nan), "label": int(r.label),
                              "subtype": ("LUAD" if r.cohort == "LUAD" else "LUSC") if r.label == 1 else "none",
                              "split": r.split, "tumour_strength": np.nan, "source": f"CPTAC-{r.cohort}",
                              "patient": r.patient_id})
        say(f"CPTAC: {len(app)} held-out samples, {protein_z.shape[1]:,} network proteins measured")
        if hc is not None:
            rows = {}
            for sid in app:
                if sid in hc["slides"].index:
                    tiles[sid], histo[sid] = _score_slide(hc, hc["slides"].loc[sid, "features"])
                    rows[sid] = {k: histo[sid].get(k, np.nan) for k in ("slide_logit", "tumour_tile_share", "subtype_logit")}
            frames["histology"].append(pd.DataFrame(rows).T)
            say(f"CPTAC H&E: {len(rows)} of {len(app)} held-out samples have their own matched slide")
        ns["log2_gene"] = data["proteomics"]

    # ---------------------------------------------------------------- TCGA slides (histology stream, separate cohort)
    if hs is not None and hc is None:
        tcga_clin = pd.read_csv(P.gdc / "clinical.csv", index_col=0) if (P.gdc / "clinical.csv").exists() else pd.DataFrame()
        sl = hs["slides"]
        app_sl = sl[sl.split.isin(["calibration", "test"])]
        rows = {}
        for sid, r in app_sl.iterrows():
            from ..histology.encoder import load_features
            f = load_features(Path(r.features))
            pred = hs["model"].predict(f["features"])
            g = f["grid"]
            tiles[sid] = pd.DataFrame({"row": g[:, 0] - g[:, 0].min(), "col": g[:, 1] - g[:, 1].min(), "tumour_logit": pred["tile_logits"]})
            histo[sid] = {"slide_logit": pred["slide_logit"], "slide_prob": pred["slide_prob"], "attention": pred["attention"],
                          "n_tiles": int(len(g)), "tumour_tile_share": float((pred["tile_logits"] > 0).mean())}
            rows[sid] = {"slide_logit": pred["slide_logit"], "tumour_tile_share": histo[sid]["tumour_tile_share"]}
            c = tcga_clin.loc[r.patient_id] if r.patient_id in tcga_clin.index else pd.Series(dtype=object)
            clin_rows.append({"patient_id": sid, "age": c.get("age", np.nan), "sex": c.get("sex", np.nan),
                              "pack_years": c.get("pack_years", np.nan), "label": int(r.label),
                              "subtype": ({"TCGA-LUAD": "LUAD", "TCGA-LUSC": "LUSC"}.get(r.project, "none")) if r.label == 1 else "none",
                              "split": r.split, "tumour_strength": np.nan, "source": r.project, "patient": r.patient_id})
            notes_txt[sid] = r.patient_id
        frames["histology"].append(pd.DataFrame(rows).T)
        say(f"TCGA: {len(app_sl)} held-out slides scored with ABMIL")

    clinical = pd.DataFrame(clin_rows).set_index("patient_id")
    clinical.index.name = "patient_id"
    ids = clinical.index

    # ---------------------------------------------------------------- notes (TCGA pathology reports, context only)
    reports = pd.read_csv(P.gdc / "reports_text.csv", index_col=0) if (P.gdc / "reports_text.csv").exists() else None
    notes = {pid: None for pid in ids}
    raw_notes = {pid: None for pid in ids}
    if reports is not None:
        for sid, patient in notes_txt.items():
            if patient in reports.index and isinstance(reports.loc[patient, "text"], str):
                raw_notes[sid] = reports.loc[patient, "text"]
                n = process_note(raw_notes[sid])
                if n and llm_ok:
                    ex = llm_extract(n["redacted"], client)
                    n["features"], n["llm"] = ex["features"], ex
                notes[sid] = n
        say(f"pathology reports attached: {sum(v is not None for v in notes.values())}")

    note_feat = pd.DataFrame({pid: (n["features"] if n else {f: np.nan for f in NOTE_FEATURES}) for pid, n in notes.items()}).T
    X = {"network": (pd.concat(frames["network"]) if frames["network"] else pd.DataFrame(columns=["dysregulation"])).reindex(ids),
         "histology": (pd.concat(frames["histology"]) if frames["histology"] else pd.DataFrame(columns=["slide_logit", "tumour_tile_share"])).reindex(ids).astype(float),
         "notes": note_feat.reindex(columns=NOTE_FEATURES).reindex(ids).astype(float),
         "clinical": pd.DataFrame({"age": pd.to_numeric(clinical.age, errors="coerce"), "male": (clinical.sex == "M").astype(float)})}

    model = RealScoring(ns["bundle"] if ns else None, histology_prevalence=(hs["meta"].get("prevalence", 0.5) if hs else 0.5))
    model.calibrate(X, clinical.label, clinical.split, groups=clinical.patient if hc is not None else None)
    results = {pid: model.explain(X, pid) for pid in ids}
    say(f"scored {len(ids)} patients; held-out metrics: " + ", ".join(f"{k} {v:.3f}" for k, v in model.metrics.items() if isinstance(v, float)))

    ret = HybridRetriever(client if llm_ok else None)
    ret.add_folder(P.kb)
    for pid, t in raw_notes.items():
        if t:
            ret.add_text(t, source=f"Pathology report {pid}", heading="Pathology report", patient_id=pid)
    ret.build()
    say(f"knowledge base: {len(ret.chunks)} chunks, retrieval mode: {ret.mode}")

    empty = pd.DataFrame(index=ids)
    cohort = SimpleNamespace(clinical=clinical, tiles={pid: tiles.get(pid) for pid in ids}, notes=raw_notes, signature={},
                             proteomics_log2=None, reference_log2=None)
    st = PreviewState(net=net, tables=net.tables, nodes=nodes,
                      kernel=ns["kernel"] if ns else None, cohort=cohort,
                      protein_z=(protein_z.reindex(ids) if protein_z is not None else empty),
                      activity=(activity.reindex(ids) if activity is not None else empty),
                      coverage=(coverage.reindex(ids) if coverage is not None else empty),
                      modules=(modules.reindex(ids) if modules is not None else empty),
                      dysregulation=(dysreg.reindex(ids) if dysreg is not None else pd.Series(index=ids, dtype=float)),
                      histology={pid: histo.get(pid) for pid in ids}, notes=notes, X=X, model=model, results=results, retriever=ret)
    st.mode = "real"
    st.features_dir = str(P.features)
    st.protein_source = "real"
    st.client, st.llm_ok = client, llm_ok
    st.network_stream, st.histology_stream = ns, hs
    st.biology = CuratedBiology.from_network(net)
    if (P.models / "network" / "marker_panel.csv").exists():
        st.biology.set_panel(pd.read_csv(P.models / "network" / "marker_panel.csv", index_col=0),
                             json.loads((P.models / "network" / "marker_panel.json").read_text()))
        say(f"marker panel: {len(st.biology.panel) if st.biology.panel is not None else 0} cohort-validated lipid/metabolite markers")
    else:
        say("marker panel: not built (run scripts/build_marker_panel.py); candidate markers use the per-sample rule")
    lit_file = P.models / "network" / "literature_evidence.json"
    if lit_file.exists():
        st.biology.set_literature(json.loads(lit_file.read_text()))
        say(f"literature evidence (PubMed): {len(st.biology.literature.get('terms', {}))} terms for the panel markers and module annotation")
    else:
        say("literature evidence: not built (run scripts/build_literature_evidence.py)")
    st.drugs = None
    drug_file = P.models / "drugs" / "drug_repurposing.json"
    if drug_file.exists() and ns is not None:
        from ..drugs.service import DrugService
        dd = json.loads(drug_file.read_text())
        st.drugs = DrugService(dd, ns["kernel"].weights, ns["bundle"], nodes["r"], st.biology)
        say(f"drug repurposing: {len(dd['drugs']):,} approved drugs on network proteins, "
            f"{dd['counts']['mimicry_pairs']} metabolite-mimicry pairs (built {dd['built']})")
    else:
        say("drug repurposing: not built (run scripts/build_drug_repurposing.py)")
    say(f"curated biology: {len(st.biology.links):,} protein-lipid/metabolite links, "
        f"tissue map {'loaded' if st.biology.has_tissue else 'missing'}")
    st.arrival = {pid: pd.Timestamp.today().normalize() for pid in ids}     # research samples: date added, no invented visit history
    st.agent = LLMAgent(st, client) if client else None
    from . import intake_real
    st.intake_api = intake_real
    return st

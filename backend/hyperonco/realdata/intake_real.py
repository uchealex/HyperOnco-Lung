"""New-patient intake for the REAL app (same interface as preview.intake).

Inputs:
  proteomics CSV   protein (gene symbol OR UniProt accession), log2 abundance.
                   IMPORTANT: values must be on the same scale as the training data (CPTAC TMT
                   log2 ratio to the reference channel). Data from another lab or platform needs
                   batch correction / re-referencing first, otherwise z-scores are meaningless.
  slide_path       path to a whole-slide image ON THIS COMPUTER (.svs, .tif, .ndpi, …). It is
                   tiled, embedded with the same encoder used in training, and scored by ABMIL
                   (~1–3 minutes on CPU).
  note             free text: leakage guard + LLM/rule extraction; shown, not scored.
Nothing is retrained.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..preview.intake import IntakeError, parse_proteomics  # noqa: F401  (re-exported for the server)
from ..preview.state import NOTE_FEATURES, network_block, process_note
from ..text.llm_extract import llm_extract
from .network_stream import stream_features, to_z

_encoder_cache: dict = {}


def _encoder(name: str):
    if name not in _encoder_cache:
        from ..histology.encoder import build_encoder
        _encoder_cache[name] = build_encoder(name)
    return _encoder_cache[name]


def example_inputs(state, kind: str = "tumour", seed: int | None = None) -> dict:
    """A REAL held-out sample in the upload format: CPTAC proteomics (+ a held-out slide path if available)."""
    out = {"age": 65, "sex": "F", "note": "", "proteomics_csv": "", "tiles_csv": "", "slide_path": ""}
    rng = np.random.default_rng(seed)
    lab = 1 if kind == "tumour" else 0
    ns = state.network_stream
    if ns is not None:
        smp = ns["samples"]
        cand = smp.index[(smp.split == "test") & (smp.label == lab)]
        sid = cand[rng.integers(len(cand))]
        x = ns["log2_gene"].loc[sid].dropna()
        out["proteomics_csv"] = "protein,log2_abundance\n" + "\n".join(f"{g},{v:.4f}" for g, v in x.items())
        c = state.cohort.clinical
        out["source_sample"] = sid
        if sid in c.index and pd.notna(c.loc[sid, "age"]):
            out["age"], out["sex"] = int(c.loc[sid, "age"]), (c.loc[sid, "sex"] if pd.notna(c.loc[sid, "sex"]) else "F")
    hs = state.histology_stream
    if hs is not None:
        sl = hs["slides"]
        cand = sl[(sl.split == "test") & (sl.label == lab)]
        if len(cand) and Path(cand.iloc[0].path).exists():
            out["slide_path"] = cand.iloc[int(rng.integers(len(cand)))].path
    return out


def add_patient(state, age, sex, note=None, proteomics_csv=None, tiles_csv=None, patient_id=None, visit_date=None,
                slide_path=None) -> dict:
    if not (0 < float(age) < 120):
        raise IntakeError("Age must be between 0 and 120.")
    if sex not in ("F", "M"):
        raise IntakeError("Sex must be F or M.")
    if tiles_csv and tiles_csv.strip():
        raise IntakeError("The real app scores slides directly: enter the slide's file path instead of a tile CSV.")
    n_new = sum(1 for p in state.cohort.clinical.index if str(p).startswith("NEW-")) + 1
    pid = (patient_id or "").strip() or f"NEW-{n_new:03d}"
    if pid in state.results:
        raise IntakeError(f"Patient ID {pid} already exists.")
    info, X = {}, state.X
    ns, hs = state.network_stream, state.histology_stream

    # ---------------------------------------------------------------- proteomics -> network
    net_row = pd.DataFrame(np.nan, index=[pid], columns=X["network"].columns)
    if proteomics_csv and proteomics_csv.strip():
        if ns is None:
            raise IntakeError("No network model is trained yet (notebook 03).")
        known = list(state.nodes.index[state.nodes.type == "protein"])
        alias = {g.upper(): a for g, a in ns["gene_to_acc"].items()}
        import io
        df = pd.read_csv(io.StringIO(proteomics_csv.strip()))
        if df.shape[1] < 2:
            raise IntakeError("Proteomics CSV needs two columns: protein (gene symbol or UniProt), log2 abundance.")
        ids = df.iloc[:, 0].astype(str).str.strip()
        acc = [i if i in set(known) else alias.get(i.upper()) for i in ids]
        vals = pd.to_numeric(df.iloc[:, 1], errors="coerce")
        s = pd.Series(vals.values, index=acc)
        s = s[s.index.notna()].groupby(level=0).mean()
        if s.notna().sum() == 0:
            raise IntakeError("None of the proteins in the file match the network (check gene symbols / UniProt IDs).")
        info["proteomics"] = {"rows": int(len(df)), "matched": int(s.notna().sum()), "network_proteins": len(known)}
        z = to_z(s.to_frame(pid).T, ns["reference"])
        act, cov, mods, dys, _ = network_block(z, ns["kernel"], state.nodes)
        net_row = stream_features(act, mods, dys, ns["bundle"].get("feature_set", "modules")).reindex(columns=X["network"].columns)
        state.protein_z = pd.concat([state.protein_z, z.reindex(columns=state.protein_z.columns)])
        state.activity = pd.concat([state.activity, act.reindex(columns=state.activity.columns)])
        state.coverage = pd.concat([state.coverage, cov.reindex(columns=state.coverage.columns)])
        state.modules = pd.concat([state.modules, mods.reindex(columns=state.modules.columns)])
        state.dysregulation = pd.concat([state.dysregulation, dys])

    # ---------------------------------------------------------------- slide -> histology
    hist_row = pd.DataFrame({"slide_logit": [np.nan], "tumour_tile_share": [np.nan]}, index=[pid])
    tiles, histo = None, None
    if slide_path and str(slide_path).strip():
        if hs is None:
            raise IntakeError("No histology model is trained yet (notebook 04).")
        p = Path(str(slide_path).strip().strip('"'))
        if not p.exists():
            raise IntakeError(f"Slide file not found on this computer: {p}")
        from ..histology.encoder import encode_slide, load_features
        try:
            enc_name = hs["meta"].get("encoder", "resnet50")
            model, enc_dim, tf = _encoder(enc_name)
        except Exception as e:  # noqa: BLE001
            raise IntakeError(f"Could not load the image encoder '{hs['meta'].get('encoder', 'resnet50')}' ({e.__class__.__name__}). "
                              "Check that torch/torchvision are installed and the weights can be downloaded once.")
        from .. import progress
        # "finding tissue" covers tiling, which runs before the first batch and takes a few seconds;
        # the first on_batch call replaces it with real counts.
        progress.start("finding tissue on the slide", 1)
        started = [False]

        def on_batch(done, total):
            if not started[0]:
                progress.start("encoding tiles", total)
                started[0] = True
            progress.update(done)

        try:
            f = load_features(encode_slide(p, model, tf,
                                           Path(state.features_dir if hasattr(state, "features_dir") else p.parent) / f"{pid}.npz",
                                           quiet=True, expect_dim=enc_dim, encoder_name=enc_name, on_batch=on_batch))
        finally:
            progress.finish()                        # never leave the bar running after a failure
        if len(f["features"]) == 0:
            raise IntakeError("No tissue found on the slide.")
        want = hs["model"].config["in_dim"]                  # the slide model and the encoder must agree
        if f["features"].shape[1] != want:
            raise IntakeError(f"The slide model expects {want}-d tile features but the encoder '{enc_name}' produced "
                              f"{f['features'].shape[1]}-d. Retrain the slide models for this encoder, or delete the "
                              f"cached features for {pid}.")
        pred = hs["model"].predict(f["features"])
        g = f["grid"]
        tiles = pd.DataFrame({"row": g[:, 0] - g[:, 0].min(), "col": g[:, 1] - g[:, 1].min(), "tumour_logit": pred["tile_logits"]})
        histo = {"slide_logit": pred["slide_logit"], "slide_prob": pred["slide_prob"], "attention": pred["attention"],
                 "n_tiles": int(len(g)), "tumour_tile_share": float((pred["tile_logits"] > 0).mean())}
        hist_row = pd.DataFrame({"slide_logit": [pred["slide_logit"]], "tumour_tile_share": [histo["tumour_tile_share"]]}, index=[pid])
        if hs.get("subtype_model") is not None:                      # aligned CPTAC models: H&E subtype vote too
            sp = hs["subtype_model"].predict(f["features"])
            histo["subtype_logit"], histo["p_lusc_he"] = float(sp["slide_logit"]), float(sp["slide_prob"])
            hist_row["subtype_logit"] = histo["subtype_logit"]
        info["slide"] = {"tiles": int(len(g))}

    # ---------------------------------------------------------------- note (context only)
    n = process_note(note)
    if n and getattr(state, "llm_ok", False):
        ex = llm_extract(n["redacted"], state.client)
        n["features"], n["llm"] = ex["features"], ex
    note_row = pd.DataFrame([n["features"] if n else {f: np.nan for f in NOTE_FEATURES}], index=[pid]).reindex(columns=X["notes"].columns)

    # ---------------------------------------------------------------- register
    X["network"] = pd.concat([X["network"], net_row])
    X["histology"] = pd.concat([X["histology"], hist_row.astype(float)])
    X["notes"] = pd.concat([X["notes"], note_row.astype(float)])
    X["clinical"] = pd.concat([X["clinical"], pd.DataFrame({"age": [float(age)], "male": [float(sex == "M")]}, index=[pid])])
    row = pd.DataFrame({"age": [float(age)], "sex": [sex], "pack_years": [n["features"].get("pack_years") if n else np.nan],
                        "label": [np.nan], "subtype": ["unknown"], "split": ["new"], "tumour_strength": [np.nan],
                        "source": ["new assessment"]}, index=[pid])
    state.cohort.clinical = pd.concat([state.cohort.clinical, row])
    state.cohort.clinical.index.name = "patient_id"
    state.cohort.tiles[pid], state.cohort.notes[pid] = tiles, note
    state.histology[pid], state.notes[pid] = histo, n
    state.arrival[pid] = pd.Timestamp(visit_date) if visit_date else pd.Timestamp.today().normalize()
    state.results[pid] = state.model.explain(X, pid)
    if n:
        state.retriever.add_text(n["original"], source=f"Clinical note {pid}", heading="Doctor's note", patient_id=pid)
        state.retriever.build()
    state.audit.append({"time": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"), "patient_id": pid,
                        "question": "[new assessment scored]", "intent": "intake", "latency_ms": 0,
                        "tools": [k for k, v in (("proteomics", proteomics_csv), ("slide", slide_path), ("note", note)) if v]})
    if not state.results[pid]["streams_used"]:
        info["warning"] = "No scored evidence (proteomics or slide) was provided, so the score is the 50% prior."
    return {"patient_id": pid, "score": state.results[pid]["score"], "info": info}

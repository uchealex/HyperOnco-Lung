"""Offline end-to-end test of the real-data path with mocked services (cptac, UniProt, Ollama) and synthetic slides."""
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fake_ollama import start as start_ollama
from realdata_mocks import FakeUniProt, make_fake_cptac

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    """A scratch project with a small network that has a protein layer."""
    from hyperonco.demo.synthetic import add_demo_proteins
    from hyperonco.network import HyperbolicNetwork
    from hyperonco.network.loader import NetworkTables
    if not (ROOT / "data/network/model/network_meta.json").exists():
        pytest.skip("network model missing")
    root = tmp_path_factory.mktemp("proj")
    net = HyperbolicNetwork.load(ROOT / "data/network/model")
    # The project network may already carry the real protein layer; the test uses its own 300
    # placeholder proteins only, so drop the real ones (nodes and tables) before adding them.
    from hyperonco.network.loader import NetworkTables as _NT
    net.nodes = net.nodes[net.nodes.type != "protein"]
    net.tables = _NT({k: v for k, v in net.tables.blocks.items() if "protein" not in k})
    tables, prot = add_demo_proteins(net, n=300)
    prot.index = [i.split(":")[1].replace("P", "Q9") for i in prot.index]          # UniProt-like IDs
    ren = dict(zip([f"demoprot:P{i + 1:02d}" for i in range(300)], prot.index))
    blocks = {k: (v.rename(columns=ren) if k[1] == "protein" else v) for k, v in tables.blocks.items()}
    net2 = HyperbolicNetwork(NetworkTables(blocks))
    net2.nodes = pd.concat([net.nodes, prot])
    net2.fit_info = net.fit_info
    net2.save(root / "data/network/model")
    shutil.copytree(ROOT / "data/kb", root / "data/kb")
    return root


def test_network_stream_end_to_end(project):
    from hyperonco.network import HyperbolicNetwork
    from hyperonco.network.propagation import PropagationKernel, shuffled_tables
    from hyperonco.realdata.config import Paths
    from hyperonco.realdata.cptac_data import load_cptac_lung, patient_split
    from hyperonco.realdata.network_stream import compare_variants, reference_stats, to_z, train_and_save
    from hyperonco.realdata.uniprot import fetch_mapping, gene_to_accession, map_columns
    P = Paths(project)
    net = HyperbolicNetwork.load(P.network_model)
    prot = net.nodes[net.nodes.type == "protein"]
    data = load_cptac_lung(P.cptac, cptac_module=make_fake_cptac(prot, n_measured=250, n_patients=(20, 18)), quiet=True)
    mapping = fetch_mapping(list(prot.index), P.uniprot / "mapping.csv", sess=FakeUniProt(set(prot.index)), quiet=True)
    g2a = gene_to_accession(mapping, list(prot.index))
    log2, info = map_columns(data["proteomics"], g2a, list(prot.index))
    assert info["mapped_columns"] == 250
    samples = data["samples"].join(patient_split(data["samples"]))
    # patient-level split: tumour and normal of a patient always together
    assert samples.groupby("patient_id").split.nunique().max() == 1
    ref = reference_stats(log2, samples.index[(samples.split == "train") & (samples.label == 0)])
    z = to_z(log2, ref)
    K = {"nearest": PropagationKernel.build(net.tables, k=5), "two-way": PropagationKernel.build(net.tables, k=5, mode="two-way"),
         "shuffled": PropagationKernel.build(shuffled_tables(net.tables), k=5)}
    assert K["two-way"].proteins_used() >= K["nearest"].proteins_used()
    table = compare_variants(z, samples, K, net.nodes)
    assert table.loc["nearest", "cv_auroc"] > 0.8
    out = train_and_save(z, samples, K["two-way"], net.nodes, P.models / "network", ref, g2a)
    assert out["metrics"]["test_auroc"] > 0.8


def test_histology_stream_end_to_end(project):
    pytest.importorskip("torch")
    pytest.importorskip("openslide")
    tifffile = pytest.importorskip("tifffile")      # only needed to write the synthetic test slides
    from PIL import Image
    os.environ["HYPERONCO_ENCODER_PRETRAINED"] = "0"
    from hyperonco.histology.encoder import build_encoder
    from hyperonco.realdata.config import Paths
    from hyperonco.realdata.histology_stream import encode_all, slide_table, train_and_save
    P = Paths(project)
    rng = np.random.default_rng(0)
    files = []
    for i in range(8):
        a = np.full((2048, 2048, 3), 242, np.uint8)
        for _ in range(3):
            x, y = rng.integers(300, 1700, 2)
            a[y - 200:y + 200, x - 200:x + 200] = (120, 60, 150) if i % 2 else (220, 140, 190)
        name = f"slide{i}.tif"
        with tifffile.TiffWriter(P.slides / name) as tw:
            for f in (1, 4):
                tw.write(np.asarray(Image.fromarray(a).resize((2048 // f, 2048 // f))), tile=(256, 256), photometric="rgb",
                         compression="zlib", resolution=(4e4, 4e4), resolutionunit="CENTIMETER", subfiletype=0 if f == 1 else 1)
        files.append(name)
    sel = pd.DataFrame({"file_name": files, "patient_id": [f"TCGA-ZZ-{i:04d}" for i in range(8)],
                        "tissue": ["tumour" if i % 2 else "normal" for i in range(8)], "project": "TCGA-LUAD"})
    t = slide_table(sel, P.slides, P.features, frac=(0.5, 0.25, 0.25))
    m, _, tf = build_encoder("resnet50")
    encode_all(t, m, tf, max_tiles=20)
    res = train_and_save(t, P.models / "histology", "resnet50", epochs=3)
    assert (P.models / "histology" / "abmil.pt").exists() and len(res["table"]) == 8
    pd.DataFrame({"text": ["Former smoker, 30 pack-years. 25 mm spiculated mass. Diagnosis: adenocarcinoma, stage IB."] * 8},
                 index=pd.Index(sel.patient_id, name="patient_id")).to_csv(P.gdc / "reports_text.csv")


def test_real_app(project):
    from fastapi.testclient import TestClient
    from hyperonco.preview.server import create_app
    from hyperonco.realdata.app_state import build_real_state
    srv, url = start_ollama(11590)
    os.environ["HYPERONCO_OLLAMA_URL"] = url
    try:
        S = build_real_state(project, quiet=True)
        c = TestClient(create_app(S))
        o = c.get("/api/overview").json()
        assert o["mode"] == "real" and o["assistant"]["mode"] == "llm"
        pts = c.get("/api/patients").json()
        assert all(S.cohort.clinical.loc[p["id"], "split"] in ("calibration", "test") for p in pts)    # no training samples
        cp = next(p["id"] for p in pts if p["source"].startswith("CPTAC"))
        a = c.post("/api/chat", json={"question": "Which proteins drive the network signal?", "patient_id": cp}).json()
        facts = next(t for t in a["trace"] if t["tool"] == "patient facts (app)")["output"]     # default: one call, facts in prompt
        assert a["mode"] == "llm" and any("Tumour likelihood score" in f for f in facts)
        import hyperonco.agent.llm_agent as la
        la.USE_TOOLS = True                                                                   # tool-calling path (larger models)
        try:
            a = c.post("/api/chat", json={"question": "Which proteins drive the network signal?", "patient_id": cp}).json()
            assert "get_network_drivers" in [t["tool"] for t in a["trace"]]
        finally:
            la.USE_TOOLS = False
        a = c.post("/api/chat", json={"question": "Should we operate?", "patient_id": cp}).json()
        assert any("treatment advice detected" in g for g in a["guardrails"])
        ex = c.get("/api/example", params={"kind": "tumour"}).json()
        r = c.post("/api/intake", json={"age": 60, "sex": "F", "proteomics_csv": ex["proteomics_csv"], "slide_path": ex["slide_path"],
                                        "note": "30 pack-years. Biopsy confirms adenocarcinoma."})
        assert r.status_code == 200
        d = c.get(f"/api/patient/{r.json()['patient_id']}").json()
        expected = {"network"} | ({"histology"} if S.histology_stream is not None else set())   # histology test may be skipped
        assert set(d["result"]["streams_used"]) == expected and d["note"]["removed"]
        assert c.post("/api/intake", json={"age": 60, "sex": "F", "slide_path": "/missing.svs"}).status_code == 422
    finally:
        srv.shutdown()
    os.environ["HYPERONCO_OLLAMA_URL"] = "http://127.0.0.1:9"                       # LLM down -> template fallback
    S2 = build_real_state(project, quiet=True)
    assert TestClient(create_app(S2)).get("/api/overview").json()["assistant"]["mode"] == "template"


class _FakeGDC:
    """Answers /files and /cases like the GDC API (JSON with data.hits + data.pagination), paging 2 per call."""
    def __init__(self):
        self.calls = []

    def get(self, url, params=None, timeout=None, **kw):
        import json as _json
        from realdata_mocks import _Resp
        self.calls.append((url, params))
        flt = _json.loads(params["filters"])
        start, size = params["from"], params["size"]
        if url.endswith("/cases"):
            hits = [{"submitter_id": f"TCGA-05-{i:04d}", "project": {"project_id": "TCGA-LUAD"},
                     "demographic": {"gender": "female", "age_at_index": 60 + i},
                     "exposures": [{"pack_years_smoked": 20.0 + i, "tobacco_smoking_status": "Current Reformed Smoker for > 15 yrs"}],
                     "diagnoses": [{"primary_diagnosis": "Adenocarcinoma, NOS", "ajcc_pathologic_stage": "Stage IB"}]} for i in range(3)]
        else:
            assert {"op": "in", "content": {"field": "experimental_strategy", "value": ["Tissue Slide"]}} in flt["content"]
            types = ["Primary Tumor", "Solid Tissue Normal", "Primary Tumor", "Metastatic", "Solid Tissue Normal"]
            hits = [{"file_id": f"f{i}", "file_name": f"TCGA-05-{i:04d}-0{i}A.svs", "file_size": (i + 1) * 1e8, "md5sum": "x",
                     "cases": [{"submitter_id": f"TCGA-05-{i:04d}", "project": {"project_id": "TCGA-LUAD" if i % 2 else "TCGA-LUSC"},
                                "samples": [{"sample_type": t}]}]} for i, t in enumerate(types)]
        return _Resp(js={"data": {"hits": hits[start:start + size], "pagination": {"total": len(hits)}}})


def test_gdc_parsing_and_paging():
    from hyperonco.realdata import gdc
    s = _FakeGDC()
    m = gdc.slide_manifest(sess=s)
    assert len(m) == 4 and set(m.tissue) == {"tumour", "normal"}          # metastatic sample dropped
    gdc._query.__defaults__                                                # (paging exercised below)
    hits = gdc._query("files", gdc._flt(("experimental_strategy", "Tissue Slide")), ["file_id"], sess=s, page=2)
    assert len(hits) == 5 and sum(1 for u, _ in s.calls if u.endswith("/files")) >= 4
    sel = gdc.choose_slides(m, per_class=1, max_mb=1000)
    assert sorted(sel.tissue) == ["normal", "tumour"]
    c = gdc.clinical(sess=s)
    assert c.loc["TCGA-05-0001", "age"] == 61 and c.loc["TCGA-05-0001", "sex"] == "F" and c.loc["TCGA-05-0002", "pack_years"] == 22.0


def test_uniprot_mapping_is_robust(tmp_path):
    from hyperonco.realdata.uniprot import fetch_mapping
    accs = [f"Q{i:05d}" for i in range(500)]
    fake = FakeUniProt(set(accs), not_in_proteome={"Q00007", "Q00300"}, secondary={"Q00011": "P99999"},
                       invalid={"XBAD01"}, max_clauses=100)
    m = fetch_mapping(accs + ["XBAD01"], tmp_path / "m.csv", sess=fake, quiet=True)
    got = set(m.accession)
    assert set(accs) <= got                       # proteome + small-batch fallback + secondary ID kept as network ID
    assert "XBAD01" not in got                    # invalid accession isolated and skipped, not fatal
    assert fake.calls < 30                        # one proteome request + a few small lookups, not hundreds
    again = FakeUniProt(set())
    fetch_mapping(accs, tmp_path / "m.csv", sess=again, quiet=True)
    assert again.calls == 0                       # cached


def test_download_resumes_after_dropped_connection(tmp_path, monkeypatch):
    import hashlib
    import requests
    from hyperonco.realdata import http
    monkeypatch.setattr(http.time, "sleep", lambda s: None)
    data = bytes(range(256)) * 4000                       # ~1 MB
    md5 = hashlib.md5(data).hexdigest()

    class Resp:
        def __init__(self, body, status, total):
            self.body, self.status_code, self.headers = body, status, {"Content-Length": str(total)}
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def raise_for_status(self): pass
        def iter_content(self, n):
            for k in range(0, len(self.body), 100_000):
                if self.drop_at is not None and k >= self.drop_at:
                    raise requests.exceptions.ChunkedEncodingError("Connection broken: IncompleteRead")
                yield self.body[k:k + 100_000]

    class FlakyServer:                                    # drops the connection on the first 3 attempts
        def __init__(self): self.calls, self.ranges = 0, []
        def get(self, url, stream=True, timeout=None, headers=None):
            self.calls += 1
            start = int(headers["Range"].split("=")[1].rstrip("-")) if headers and "Range" in headers else 0
            self.ranges.append(start)
            r = Resp(data[start:], 206 if start else 200, len(data) - start)
            r.drop_at = 300_000 if self.calls <= 3 else None
            return r

    srv = FlakyServer()
    out = http.download("https://example/x", tmp_path / "slide.svs", expected_md5=md5, sess=srv, quiet=True)
    assert out.read_bytes() == data and srv.calls == 4
    assert srv.ranges[0] == 0 and srv.ranges[1] > 0 and srv.ranges == sorted(srv.ranges)    # resumed, never restarted
    assert http.download("https://example/x", tmp_path / "slide.svs", expected_md5=md5, sess=srv, quiet=True) == out
    assert srv.calls == 4                                  # already complete: no new request


def test_long_reports_are_chunked_without_losing_text():
    from hyperonco.rag.simple import Retriever
    report = ("SPECIMEN \nA. Left lower lobe \nB. Level 7 \n\nFROZEN SECTION DIAGNOSIS \nAFS: Left lower lobe: margin negative. \n\n"
              + " ".join(f"Sentence {i} describes lymph node station {i % 12} without tumour." for i in range(120)))
    r = Retriever()
    r.add_text(report, source="Pathology report X", heading="Pathology report", patient_id="X")
    r.add_text("Short note.", source="Note Y", patient_id="Y")
    r.build()
    parts = [c for c in r.chunks if c.patient_id == "X"]
    assert len(parts) > 3 and all(len(c.text) <= 900 for c in parts)
    joined = " ".join(c.text for c in parts)
    assert all(f"Sentence {i} " in joined for i in range(120))          # nothing lost
    hits = r.search("lymph node station 7", k=2, patient_id="X")
    assert hits and all(c.patient_id == "X" for c, _ in hits)
    assert not r.search("lymph node station 7", k=2, patient_id="Y")     # other patients' reports stay private

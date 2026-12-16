"""The demo bundle, the MCP server and the deployment files.

These guard the three ways the app ships: a recorded bundle for the free host, MCP tools for agents,
and the Docker/Render config. They use a tiny bundle built in a temp folder, so no model files and
no network are needed.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------- demo bundle
@pytest.fixture(scope="module")
def bundle(tmp_path_factory, state):
    from hyperonco.demo.bundle import build_bundle
    out = tmp_path_factory.mktemp("bundle")
    build_bundle(state, out, n_patients=4, quiet=True)
    return out


def test_bundle_records_every_page_the_ui_asks_for(bundle):
    for name in ("meta", "overview", "patients", "network", "monitoring"):
        assert (bundle / f"{name}.json").exists(), name
    meta = json.loads((bundle / "meta.json").read_text())
    assert meta["n_patients"] >= 1
    for pid in meta["patients"]:
        from hyperonco.demo.bundle import slug
        assert (bundle / "patient" / f"{slug(pid)}.json").exists()


def test_bundle_has_no_links_it_cannot_follow(bundle):
    """Every id the UI can click must have a recorded page, or the demo 404s on its own links."""
    from hyperonco.demo.bundle import slug
    meta = json.loads((bundle / "meta.json").read_text())
    kept = set(meta["patients"])
    for row in json.loads((bundle / "patients.json").read_text()):
        assert row["id"] in kept
    for row in json.loads((bundle / "overview.json").read_text()).get("recent", []):
        assert row["id"] in kept, f"dashboard links {row['id']}, which is not in the bundle"
        assert (bundle / "patient" / f"{slug(row['id'])}.json").exists()


def test_demo_serves_recorded_answers_and_refuses_to_invent(bundle):
    from fastapi.testclient import TestClient

    from hyperonco.demo.bundle import demo_app
    c = TestClient(demo_app(bundle))
    meta = json.loads((bundle / "meta.json").read_text())
    pid = meta["patients"][0]

    real = json.loads((bundle / "patients.json").read_text())
    assert c.get("/api/patients").json() == real          # replayed verbatim, not recomputed
    assert c.get(f"/api/patient/{pid}").status_code == 200
    assert c.get("/api/patient/NOPE:1").status_code == 404
    assert c.get("/api/overview").json()["demo"]["n_patients"] == meta["n_patients"]

    # the two things the demo must refuse rather than fake
    r = c.post("/api/intake", json={"age": 60, "sex": "M"})
    assert r.status_code == 503 and "Docker" in r.json()["detail"]
    assert c.post(f"/api/patient/{pid}/outcome", json={"outcome": "tumour"}).status_code == 503


def test_demo_chat_explains_itself_rather_than_erroring(bundle):
    """An unrecorded question must still answer, saying why, so the UI is not a dead button."""
    from fastapi.testclient import TestClient

    from hyperonco.demo.bundle import demo_app
    r = TestClient(demo_app(bundle)).post("/api/chat", json={"question": "something nobody recorded"})
    assert r.status_code == 200 and r.json()["demo"] is True


def test_demo_module_does_not_import_the_heavy_server():
    """The slim image installs no numpy/pandas. Importing preview.server at module level would
    break it at runtime - which it did, until STATIC was localised."""
    import ast
    tree = ast.parse((ROOT / "backend/hyperonco/demo/bundle.py").read_text())
    heavy = {"numpy", "pandas", "sklearn", "torch", "scipy"}
    for node in tree.body:                       # module level only; function-local imports are fine
        if isinstance(node, ast.Import):
            mods = {n.name.split(".")[0] for n in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods = {(node.module or "").split(".")[0]}
            if node.level and "preview" in (node.module or ""):
                pytest.fail("demo/bundle.py imports preview.server at module level; the slim "
                            "image has no numpy/pandas and would crash on boot")
        else:
            continue
        assert not (mods & heavy), f"module-level heavy import: {mods & heavy}"


# --------------------------------------------------------------------------- MCP
def test_mcp_exposes_the_api_and_hides_writes_by_default(bundle, monkeypatch):
    pytest.importorskip("mcp")
    import asyncio

    monkeypatch.setenv("HYPERONCO_DEMO", str(bundle))
    sys.modules.pop("hyperonco.mcp_server", None)
    from hyperonco.mcp_server import build_server

    names = {t.name for t in asyncio.run(build_server().list_tools())}
    assert {"get_overview", "list_patients", "get_patient", "get_drug_candidates",
            "get_network", "get_monitoring", "ask_assistant"} <= names
    assert "score_patient" not in names and "record_outcome" not in names   # never in demo mode
    # every tool must carry a description: it is all an agent has to choose by
    assert all(t.description for t in asyncio.run(build_server().list_tools()))


def test_mcp_returns_the_same_json_as_http(bundle, monkeypatch):
    pytest.importorskip("mcp")
    import asyncio

    monkeypatch.setenv("HYPERONCO_DEMO", str(bundle))
    sys.modules.pop("hyperonco.mcp_server", None)
    from hyperonco.mcp_server import build_server

    m = build_server()
    res = asyncio.run(m.call_tool("list_patients", {}))
    got = res.structured_content or json.loads(res.content[0].text)
    got = got.get("result", got)
    assert got["n"] == len(json.loads((bundle / "patients.json").read_text()))


# --------------------------------------------------------------------------- deployment files
def test_dockerfile_default_stage_is_the_small_one():
    """Render's blueprint has no build-target key, so `docker build .` must produce the demo image."""
    stages = [ln.split(" AS ")[-1].strip() for ln in (ROOT / "Dockerfile").read_text().splitlines()
              if ln.startswith("FROM ") and " AS " in ln]
    assert stages[-1] == "demo", f"last stage is {stages[-1]!r}; Render would build that"
    assert "full" in stages


def test_render_blueprint_is_consistent_with_the_dockerfile():
    y = (ROOT / "render.yaml").read_text()
    assert "plan: free" in y and "runtime: docker" in y
    assert "healthCheckPath: /api/overview" in y
    assert "dockerfilePath: ./Dockerfile" in y


def test_dockerignore_excludes_the_huge_folders():
    """Without these the build context is ~60 GB of whole-slide images."""
    ig = (ROOT / ".dockerignore").read_text()
    for pat in ("data/real/cptac/slides/", ".venv/", ".git/"):
        assert pat in ig, pat


# --------------------------------------------------------------------------- fetched-clone shape
def test_encoded_slides_count_without_the_raw_dicom(tmp_path):
    """A clone that ran scripts/fetch_models.py has tile features and NO slides: the 60 GB of
    DICOM is deliberately not shipped. Requiring the DICOM here matched 0 slides, so the histology
    frame had no slide_logit column and fusion died with a KeyError."""
    import pandas as pd

    from hyperonco.realdata.cptac_histology import slide_table

    sel = tmp_path / "slides_selected.csv"
    pd.DataFrame([
        {"patient_id": "C3L-00001", "series_uid": "1.2.3", "series_size_MB": 500.0,
         "cohort": "LUAD", "tissue": "tumour", "split": "test"},
        {"patient_id": "C3L-00002", "series_uid": "4.5.6", "series_size_MB": 500.0,
         "cohort": "LSCC", "tissue": "normal", "split": "test"},
    ]).to_csv(sel, index=False)

    slides = tmp_path / "slides"            # stays empty: no raw DICOM anywhere
    feats = tmp_path / "features"
    feats.mkdir()
    (feats / "LUAD_C3L-00001.npz").write_bytes(b"")          # encoded
    # LSCC_C3L-00002.N.npz deliberately absent: neither slide nor features

    t = slide_table(sel, slides, feats)
    assert list(t.index) == ["LUAD:C3L-00001"], "an encoded slide must survive without its DICOM"
    assert t.loc["LUAD:C3L-00001", "path"] == ""             # and admit it has no raw slide
    assert t.loc["LUAD:C3L-00001", "features"].endswith("LUAD_C3L-00001.npz")

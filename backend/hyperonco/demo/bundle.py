"""Record the real app's answers, then replay them from a small FastAPI app.

Layout of a bundle folder:
    meta.json                 version, build time, which patients, what is disabled
    overview.json             /api/overview
    patients.json             /api/patients
    network.json              /api/network
    monitoring.json           /api/monitoring
    example_tumour.json       /api/example?kind=tumour      (so the intake form still populates)
    example_normal.json       /api/example?kind=normal
    patient/<slug>.json       /api/patient/{pid}
    drugs/<slug>.json         /api/patient/{pid}/drugs
    chat/<sha1>.json          answers to the UI's suggested questions, keyed by question text
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

from pydantic import BaseModel as _BaseModel

BUNDLE_VERSION = 1

# The UI file, found WITHOUT importing preview.server: that module imports numpy and pandas, which
# the demo image deliberately does not install.
STATIC = Path(__file__).resolve().parents[1] / "preview" / "static"


# NOTE: these must stay at module level. With `from __future__ import annotations` every annotation is
# a string, and FastAPI resolves it against the MODULE globals. A model defined inside serve_demo() is
# invisible there, so FastAPI silently falls back to treating the body as a query parameter and the
# endpoint answers 422 instead of running.
class Ask(_BaseModel):
    question: str
    patient_id: str | None = None


class Intake(_BaseModel):
    age: float | None = None
    sex: str | None = None
    note: str | None = None
    proteomics_csv: str | None = None
    tiles_csv: str | None = None
    slide_path: str | None = None
    patient_id: str | None = None


def slug(pid: str) -> str:
    """Patient ids contain ':' and '.', which are awkward in filenames on some systems."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", pid)


def qkey(question: str) -> str:
    return hashlib.sha1(" ".join(question.lower().split()).encode()).hexdigest()[:16]


# --------------------------------------------------------------------------- build
def build_bundle(state, out: Path, n_patients: int = 24, questions: list[str] | None = None,
                 quiet: bool = False) -> dict:
    """Run every endpoint against a live state and write the answers to `out`."""
    from fastapi.testclient import TestClient

    from ..preview.server import create_app

    out = Path(out)
    (out / "patient").mkdir(parents=True, exist_ok=True)
    (out / "drugs").mkdir(parents=True, exist_ok=True)
    (out / "chat").mkdir(parents=True, exist_ok=True)
    c = TestClient(create_app(state))
    say = (lambda *a: None) if quiet else print

    def grab(url: str, path: Path):
        r = c.get(url)
        r.raise_for_status()
        path.write_text(json.dumps(r.json()))
        return r.json()

    for url, name in (("/api/overview", "overview"), ("/api/patients", "patients"),
                      ("/api/network", "network"), ("/api/monitoring", "monitoring")):
        grab(url, out / f"{name}.json")
        say(f"  {name}")
    for kind in ("tumour", "normal"):
        try:
            grab(f"/api/example?kind={kind}", out / f"example_{kind}.json")
        except Exception as e:                                  # noqa: BLE001
            say(f"  example_{kind}: skipped ({e.__class__.__name__})")

    rows = json.loads((out / "patients.json").read_text())
    # a spread of scores, not just the top of the list, so the demo shows tiers and uncertainty
    rows = sorted(rows, key=lambda r: r.get("score", 0))
    pick = rows if len(rows) <= n_patients else [rows[round(i * (len(rows) - 1) / (n_patients - 1))]
                                                 for i in range(n_patients)]
    # keep whoever the dashboard lists as recent, else "Most recent patients" is nearly empty
    recent_ids = {r.get("id") for r in json.loads((out / "overview.json").read_text()).get("recent", [])}
    by_id = {r["id"]: r for r in rows}
    pick = [by_id[i] for i in recent_ids if i in by_id] + pick
    seen, kept = set(), []
    for r in pick:
        pid = r["id"]
        if pid in seen:
            continue
        seen.add(pid)
        grab(f"/api/patient/{pid}", out / "patient" / f"{slug(pid)}.json")
        try:
            grab(f"/api/patient/{pid}/drugs?top=8", out / "drugs" / f"{slug(pid)}.json")
        except Exception as e:                                  # noqa: BLE001
            say(f"  drugs for {pid}: skipped ({e.__class__.__name__})")
        kept.append(pid)
        say(f"  patient {pid}")

    # Pre-answer the chips the UI offers, so the assistant is not a dead button in the demo.
    asked = {}
    for q in (questions or []):
        for pid in kept[:3]:
            r = c.post("/api/chat", json={"question": q, "patient_id": pid})
            if r.status_code == 200:
                (out / "chat" / f"{qkey(q)}_{slug(pid)}.json").write_text(json.dumps(r.json()))
                asked[q] = asked.get(q, 0) + 1
        say(f"  chat: {q[:48]}")

    # Every id the UI can click must have a recorded page, or the demo 404s on its own links.
    (out / "patients.json").write_text(json.dumps([r for r in json.loads((out / "patients.json").read_text())
                                                   if r["id"] in seen]))
    ov = json.loads((out / "overview.json").read_text())
    ov["recent"] = [r for r in ov.get("recent", []) if r.get("id") in seen]
    (out / "overview.json").write_text(json.dumps(ov))
    meta = {"version": BUNDLE_VERSION, "built": time.strftime("%Y-%m-%d %H:%M"),
            "patients": kept, "n_patients": len(kept), "questions_cached": len(asked),
            "disabled": ["score a new patient (needs the tile encoder, ~3 min of CPU per slide)",
                         "live LLM answers (llama3.2:3b needs ~3 GB of RAM)"]}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


# --------------------------------------------------------------------------- serve
def demo_app(bundle: Path):
    """Build (but do not run) a FastAPI app that answers from a recorded bundle.

    Separate from serve_demo so the MCP server can drive it in-process with a test client.
    """
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse, JSONResponse

    bundle = Path(bundle)
    if not (bundle / "meta.json").exists():
        raise RuntimeError(f"No demo bundle at {bundle}. Build one with scripts/build_demo_bundle.py")
    meta = json.loads((bundle / "meta.json").read_text())
    if meta.get("version") != BUNDLE_VERSION:
        raise RuntimeError(f"Bundle version {meta.get('version')} but this code expects {BUNDLE_VERSION}; rebuild it.")

    def load(rel: str):
        f = bundle / rel
        if not f.exists():
            raise HTTPException(404, "not in this demo bundle")
        return JSONResponse(json.loads(f.read_text()))

    app = FastAPI(title="HyperOnco Lung (demo)")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/static/plotly.min.js")
    def plotly_js():
        import plotly
        return FileResponse(Path(plotly.__file__).parent / "package_data" / "plotly.min.js",
                            media_type="application/javascript",
                            headers={"Cache-Control": "public, max-age=604800"})

    @app.get("/api/demo")
    def demo_meta():
        return meta

    @app.get("/api/overview")
    def overview():
        d = json.loads((bundle / "overview.json").read_text())
        d["demo"] = meta                       # the UI shows a banner when this key is present
        return d

    @app.get("/api/patients")
    def patients():
        return load("patients.json")

    @app.get("/api/network")
    def network():
        return load("network.json")

    @app.get("/api/monitoring")
    def monitoring():
        return load("monitoring.json")

    @app.get("/api/example")
    def example(kind: str = "tumour"):
        return load(f"example_{kind}.json")

    @app.get("/api/patient/{pid}")
    def patient(pid: str):
        return load(f"patient/{slug(pid)}.json")

    @app.get("/api/patient/{pid}/drugs")
    def drugs(pid: str, top: int = 8):
        return load(f"drugs/{slug(pid)}.json")

    @app.post("/api/chat")
    def chat(a: Ask):
        for pid in ([a.patient_id] if a.patient_id else []) + meta["patients"][:3]:
            f = bundle / "chat" / f"{qkey(a.question)}_{slug(pid or '')}.json"
            if f.exists():
                return JSONResponse(json.loads(f.read_text()))
        return {"answer": "This public demo replays recorded results and does not run the language model "
                          "(llama3.2:3b needs about 3 GB of RAM). The suggested questions below the box have "
                          "recorded answers; run the app locally with Docker for the live assistant.",
                "intent": "demo", "citations": [], "tools_used": [], "demo": True}

    @app.get("/api/intake/progress")
    def progress():
        return {"active": False}

    @app.post("/api/intake")
    def intake(i: Intake):
        raise HTTPException(503, "This public demo cannot score new patients: encoding one slide needs the "
                                 "Phikon encoder and about 3 minutes of CPU. Run it locally with Docker "
                                 "(see the README) to score your own sample.")

    @app.post("/api/patient/{pid}/outcome")
    def outcome(pid: str):
        raise HTTPException(503, "This public demo is read-only.")

    @app.get("/favicon.ico")
    def favicon():
        f = STATIC / "favicon.ico"
        return FileResponse(f) if f.exists() else JSONResponse({}, status_code=404)

    app.state.meta = meta
    return app


def serve_demo(bundle: Path, port: int = 8770, open_browser: bool = False, quiet: bool = False):
    """Run the demo app on a port."""
    import uvicorn

    app = demo_app(Path(bundle))
    if not quiet:
        m = app.state.meta
        print(f"demo bundle: {m['n_patients']} patients, built {m['built']}", flush=True)
    url = f"http://127.0.0.1:{port}"
    if open_browser:
        import webbrowser
        webbrowser.open(url)
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")  # noqa: S104 (container needs 0.0.0.0)
    return url

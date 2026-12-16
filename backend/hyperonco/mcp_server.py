"""MCP server: every HTTP endpoint of the app, exposed as a tool.

    python -m hyperonco.mcp_server                      # stdio, for Claude Desktop / Claude Code
    python -m hyperonco.mcp_server --http --port 8780   # streamable HTTP at /mcp
    HYPERONCO_DEMO=demo_bundle python -m hyperonco.mcp_server      # against a recorded bundle

Parity is structural, not hand-maintained: the tools call the SAME FastAPI app the browser does,
through an in-process test client. No network hop, no second implementation to drift, and anything
the UI can show, an agent can read.

Mutating tools (score_patient, record_outcome) are only registered when the server is started with
--allow-writes, and never in demo mode. score_patient can take minutes: it encodes 300 slide tiles
through a vision transformer on CPU, and the MCP client will be waiting the whole time.

Patient data never leaves the machine: this is a local server over stdio, or HTTP you bind yourself.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


def _client():
    """The app under an in-process client: the real one, or the recorded demo bundle."""
    from fastapi.testclient import TestClient

    demo = os.environ.get("HYPERONCO_DEMO")
    if demo:
        from .demo.bundle import demo_app
        return TestClient(demo_app(Path(demo))), True
    from .preview.server import create_app
    from .realdata.app_state import build_real_state
    return TestClient(create_app(build_real_state(str(ROOT)))), False


def _json(r) -> Any:
    """Turn a 4xx/5xx from the app into a ToolError.

    ToolError is the SDK's "failure you anticipated": the client receives this message and the server
    logs it at INFO. Any other exception is treated as a crash - the client gets a generic string
    naming only the tool, which would hide "unknown patient" behind "Error executing tool get_patient".
    """
    from mcp.server.mcpserver.exceptions import ToolError

    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except Exception:                                  # noqa: BLE001
            detail = r.text
        raise ToolError(f"{r.status_code}: {detail}")
    return r.json()


def build_server(allow_writes: bool = False):
    from mcp.server.mcpserver import MCPServer

    client, is_demo = _client()
    mcp = MCPServer(
        name="hyperonco-lung",
        instructions=(
            "Lung tumour decision support from CPTAC mass-spec proteomics read through a hyperbolic "
            "protein-lipid-metabolite network, plus H&E slides of the same samples. Research prototype on "
            "public data - NOT for clinical use, and scores are not diagnoses. Start with list_patients, "
            "then get_patient for one id. Drug candidates are hypotheses for lab testing: a negative delta "
            "logit means 'the inferred metabolic profile moves toward normal', never 'this patient will respond'."
            + (" This instance replays a recorded demo bundle: only some patients are present." if is_demo else "")),
    )

    @mcp.tool()
    def get_overview() -> dict:
        """Cohort summary: how many patients, tier counts, score distribution, which streams are scored."""
        return _json(client.get("/api/overview"))

    @mcp.tool()
    def list_patients() -> dict:
        """Every patient with their score, tier, subtype lean and which streams they have."""
        # Wrapped in a dict on purpose: a bare list comes back to the client as one content block per
        # element, which for a whole cohort is dozens of blocks instead of one readable payload.
        rows = _json(client.get("/api/patients"))
        return {"n": len(rows), "patients": rows}

    @mcp.tool()
    def get_patient(patient_id: str) -> dict:
        """Full result for one patient: score, conformal prediction set, per-stream evidence,
        network drivers, the metabolic report with its cohort-validated markers and PubMed counts,
        slide findings, and the note. patient_id looks like 'LUAD:C3L-00093' ('.N' = normal tissue)."""
        return _json(client.get(f"/api/patient/{patient_id}"))

    @mcp.tool()
    def get_drug_candidates(patient_id: str, top: int = 8) -> dict:
        """Drug repurposing for one patient. 'candidates': approved drugs whose curated targets, when
        normalised in silico and propagated through the same kernel, move this patient's inferred
        metabolic state toward normal (delta logit < 0 is toward normal). 'mimicry': approved drugs
        structurally similar to a network metabolite (Tanimoto >= 0.5), flagged when the drug also acts
        on that metabolite's own enzyme. Hypotheses for lab testing - no dose, selectivity or resistance."""
        return _json(client.get(f"/api/patient/{patient_id}/drugs", params={"top": top}))

    @mcp.tool()
    def get_network() -> dict:
        """The hyperbolic network: node coordinates, the 12 annotated modules with their enriched
        Reactome pathways and PubMed cancer / lung-cancer counts, and the geometry checks."""
        return _json(client.get("/api/network"))

    @mcp.tool()
    def get_monitoring() -> dict:
        """Model health on the held-out split: AUROC per stream, conformal coverage, input drift, fusion
        weights, and 'reliability' - errors at the decision line with exact binomial CIs and the decision
        margin. Read reliability before quoting an AUROC: 1.00 still means 1 of 88 wrong at the cut."""
        return _json(client.get("/api/monitoring"))

    @mcp.tool()
    def ask_assistant(question: str, patient_id: str | None = None) -> dict:
        """Ask the app's own assistant. It answers from an exact fact sheet for that patient plus
        retrieved knowledge-base passages, refuses treatment recommendations, and flags uncited answers.
        Slow in the full app (2-3 minutes on CPU); in demo mode only recorded questions have answers."""
        return _json(client.post("/api/chat", json={"question": question, "patient_id": patient_id}))

    @mcp.tool()
    def get_example_input(kind: str = "tumour") -> dict:
        """A held-out sample's proteomics CSV and slide path, in the format score_patient expects.
        kind: 'tumour' or 'normal'."""
        return _json(client.get("/api/example", params={"kind": kind}))

    @mcp.tool()
    def get_scoring_progress() -> dict:
        """Progress of a slide encode started by score_patient: tiles done, percent, seconds remaining."""
        return _json(client.get("/api/intake/progress"))

    if allow_writes and not is_demo:
        @mcp.tool()
        def score_patient(age: float, sex: str, proteomics_csv: str | None = None,
                          slide_path: str | None = None, note: str | None = None,
                          patient_id: str | None = None) -> dict:
            """Score a NEW patient and add them to the cohort. proteomics_csv is the file's CONTENTS
            ('protein,log2_abundance', one row per protein). slide_path is a whole-slide image path on
            the server's own filesystem. WARNING: with a slide this blocks for about 3 minutes while 300
            tiles go through the encoder. Only age and sex are required, but neither is scored - they are
            recorded for the record and the assistant."""
            return _json(client.post("/api/intake", json={
                "age": age, "sex": sex, "proteomics_csv": proteomics_csv, "slide_path": slide_path,
                "note": note, "patient_id": patient_id}))

        @mcp.tool()
        def record_outcome(patient_id: str, outcome: str, note: str | None = None) -> dict:
            """Record the confirmed histopathology diagnosis for a patient, for the monitoring page.
            outcome must be 'tumour', 'no tumour' or 'pending'. Does not retrain anything."""
            return _json(client.post(f"/api/patient/{patient_id}/outcome",
                                     json={"outcome": outcome, "note": note}))

    return mcp


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--http", action="store_true", help="serve streamable HTTP at /mcp instead of stdio")
    ap.add_argument("--port", type=int, default=int(os.environ.get("MCP_PORT", 8780)))
    ap.add_argument("--host", default=os.environ.get("MCP_HOST", "127.0.0.1"))
    ap.add_argument("--allow-writes", action="store_true",
                    help="also expose score_patient and record_outcome (ignored in demo mode)")
    ap.add_argument("--list-tools", action="store_true", help="print the tool names and exit")
    a = ap.parse_args()

    mcp = build_server(allow_writes=a.allow_writes)
    if a.list_tools:
        import asyncio
        tools = asyncio.run(mcp.list_tools())
        print(json.dumps([{"name": t.name, "description": (t.description or "").split("\n")[0]} for t in tools], indent=1))
        return 0
    if a.http:
        mcp.settings.host, mcp.settings.port = a.host, a.port
        print(f"MCP (streamable HTTP) on http://{a.host}:{a.port}/mcp", file=sys.stderr, flush=True)
        mcp.run(transport="streamable-http")
    else:
        mcp.run(transport="stdio")
    return 0


if __name__ == "__main__":
    sys.exit(main())

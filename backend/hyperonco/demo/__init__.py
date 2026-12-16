"""Read-only demo of real results, small enough for a 512 MB free host.

The full app holds the propagation kernel, the proteomics matrix, torch and the slide models in
memory: ~1.1 GB resident. That does not fit on a free tier and never will, so the demo does not try.

Instead `scripts/build_demo_bundle.py` runs the REAL app once and records what every endpoint
answered for a subset of patients. `serve_demo()` replays those recordings. Same URLs, same JSON,
same UI file - no torch, no sklearn models, no kernel, nothing to compute. Resident memory is the
size of the JSON, tens of MB.

What the demo cannot do, and says so in the UI: score a NEW patient (that needs the encoder and
~3 min of CPU per slide) and answer with the local LLM (llama3.2:3b needs ~3 GB). Everything a
visitor can click through - cohort, patient, network, monitoring, drug repurposing - is the real
output of the real models on held-out CPTAC samples.
"""
from .bundle import BUNDLE_VERSION, demo_app, serve_demo

__all__ = ["serve_demo", "demo_app", "BUNDLE_VERSION"]

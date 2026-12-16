"""Record the real app's answers into a small bundle the free-tier demo can replay.

    python scripts/build_demo_bundle.py                        # 24 patients, no recorded chat
    python scripts/build_demo_bundle.py --with-chat            # also record live LLM answers (SLOW)
    python scripts/build_demo_bundle.py -n 40 -o demo_bundle

Needs the full app to be runnable here (models fetched, see scripts/fetch_models.py). Writes to
`demo_bundle/`, which is committed so the Render deploy needs no model files at all.

--with-chat asks the local LLM for real answers to the UI's suggested questions. Each answer takes
2-3 minutes on a laptop CPU, so the default is 3 questions x 2 patients ~ 15 minutes. Without it the
demo's assistant explains that it replays recordings and points at the Docker setup.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from hyperonco.demo.bundle import build_bundle  # noqa: E402
from hyperonco.realdata.app_state import build_real_state  # noqa: E402

# the chips the patient page offers, most useful first
QUESTIONS = ["Why is the score high?",
             "What metabolic imbalance is inferred?",
             "Which approved drugs could be repurposed here?",
             "Which proteins drive the network signal?",
             "What did the slide show?",
             "How reliable is this score?"]

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("-o", "--out", default=str(ROOT / "demo_bundle"))
ap.add_argument("-n", "--n-patients", type=int, default=24)
ap.add_argument("--with-chat", action="store_true", help="record real LLM answers (2-3 min each)")
ap.add_argument("--chat-questions", type=int, default=3, help="how many of the suggested questions")
ap.add_argument("--clean", action="store_true", help="delete the output folder first")
a = ap.parse_args()

out = Path(a.out)
if a.clean and out.exists():
    shutil.rmtree(out)

t0 = time.time()
print("building the real app state (this is the slow part) ...")
state = build_real_state(str(ROOT), use_llm=a.with_chat)
print(f"state ready in {time.time() - t0:.0f}s; recording endpoints")

meta = build_bundle(state, out, n_patients=a.n_patients,
                    questions=QUESTIONS[:a.chat_questions] if a.with_chat else [])

size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
print(f"\nbundle: {meta['n_patients']} patients, {size/1e6:.1f} MB, {meta['questions_cached']} questions cached")
print(f"written to {out}")
print(f"serve it with: HYPERONCO_DEMO={out} bash scripts/run_app.sh")

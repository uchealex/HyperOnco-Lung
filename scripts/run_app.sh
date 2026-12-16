#!/usr/bin/env bash
# Start the HyperOnco Lung app.
#
#   bash scripts/run_app.sh            # full app on the real data, port 8770
#   bash scripts/run_app.sh 8780       # another port
#   HYPERONCO_DEMO=demo_bundle bash scripts/run_app.sh     # replay a recorded bundle (no models needed)
#   setsid nohup bash scripts/run_app.sh > app.log 2>&1 < /dev/null &    # keeps running after the terminal closes
#
# Full app needs: the model files (python scripts/fetch_models.py) and Ollama running with
# llama3.2:3b and nomic-embed-text pulled (`ollama list`).
# Restart it after scripts/finish_cptac_pipeline.sh finishes so it loads the new slide models.
set -euo pipefail
cd "$(dirname "$0")/.."
PORT="${1:-${PORT:-8770}}"
PY="${PYTHON:-.venv/bin/python}"
[ -x "$PY" ] || PY=python3

# ---- demo mode: replay a recorded bundle. No torch, no models, no Ollama; fits a 512 MB host.
if [ -n "${HYPERONCO_DEMO:-}" ]; then
  exec "$PY" -u -c "
import sys
sys.path.insert(0, 'backend')
from hyperonco.demo import serve_demo
serve_demo('${HYPERONCO_DEMO}', port=$PORT)
"
fi

if ! curl -sf http://localhost:11434/api/tags > /dev/null; then
  echo "Ollama is not reachable on localhost:11434: start it with 'sudo systemctl start ollama'" >&2
  echo "(or run the demo:  HYPERONCO_DEMO=demo_bundle bash scripts/run_app.sh)" >&2
  exit 1
fi
exec "$PY" -u -c "
import sys, time
sys.path.insert(0, 'backend')
from hyperonco.realdata.app_state import build_real_state
from hyperonco.preview.server import start_preview
print(start_preview(build_real_state('.'), port=$PORT, open_browser=False), flush=True)
while True:
    time.sleep(3600)
"

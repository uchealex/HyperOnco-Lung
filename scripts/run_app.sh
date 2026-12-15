#!/usr/bin/env bash
# Start the HyperOnco Lung app on the real data (CPTAC proteomics + aligned H&E + local LLM via Ollama).
#
#   bash scripts/run_app.sh            # foreground, port 8770
#   bash scripts/run_app.sh 8780       # another port
#   setsid nohup bash scripts/run_app.sh > app.log 2>&1 < /dev/null &    # keeps running after the terminal closes
#
# Needs: Ollama running with llama3.2:3b and nomic-embed-text pulled (`ollama list`).
# Restart it after scripts/finish_cptac_pipeline.sh finishes so it loads the new slide models.
set -euo pipefail
cd "$(dirname "$0")/.."
PORT="${1:-8770}"
if ! curl -sf http://localhost:11434/api/tags > /dev/null; then
  echo "Ollama is not reachable on localhost:11434: start it with 'sudo systemctl start ollama'" >&2
  exit 1
fi
exec .venv/bin/python -u -c "
import sys, time
sys.path.insert(0, 'backend')
from hyperonco.realdata.app_state import build_real_state
from hyperonco.preview.server import start_preview
print(start_preview(build_real_state('.'), port=$PORT, open_browser=False), flush=True)
while True:
    time.sleep(3600)
"

# HyperOnco Lung. Two targets:
#
#   demo  (default) replays demo_bundle/ - no torch, no model files, ~200 MB image, fits a 512 MB host.
#         docker build -t hyperonco .  &&  docker run -p 8770:8770 hyperonco
#
#   full  the real app: Phikon slide models, the propagation kernel, the drug screen, the MCP server.
#         Needs the model files, which the build fetches from a GitHub release.
#         docker build --target full -t hyperonco:full .
#         docker compose up            (brings up Ollama too, for the assistant)
#
# The assistant needs Ollama. docker-compose.yml runs it as a second service; on its own the full
# image answers without the model and says so.

# ----------------------------------------------------------------------------- base
FROM python:3.12-slim AS base
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8770
WORKDIR /app
# curl: the healthcheck and run_app.sh's Ollama probe
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# ----------------------------------------------------------------------------- full app
FROM base AS full
# openslide + its libs are only needed to read whole-slide images at intake
RUN apt-get update && apt-get install -y --no-install-recommends \
        libopenslide0 libgl1 libglib2.0-0 git \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements-real.txt ./
# CPU-only torch: the default wheel pulls ~2 GB of CUDA libraries that no part of this app uses.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install -r requirements.txt -r requirements-real.txt
COPY . .
# Model weights and CPTAC-derived data are too large for git; fetch them from the release.
# Override the repo/tag at build time:  --build-arg HYPERONCO_RELEASE_REPO=you/your-fork
ARG HYPERONCO_RELEASE_REPO=uchennaanyaegbunam/hyperonco-lung
ARG HYPERONCO_RELEASE_TAG=v1.0.0
ARG FETCH_MODELS=1
RUN if [ "$FETCH_MODELS" = "1" ]; then \
        HYPERONCO_RELEASE_REPO="$HYPERONCO_RELEASE_REPO" HYPERONCO_RELEASE_TAG="$HYPERONCO_RELEASE_TAG" \
        python scripts/fetch_models.py --quiet || echo "model fetch failed; run scripts/fetch_models.py in the container"; \
    fi
RUN useradd -m -u 10001 app && chown -R app:app /app
USER app
ENV PYTHONPATH=/app/backend \
    HYPERONCO_OLLAMA=http://ollama:11434
EXPOSE 8770 8780
HEALTHCHECK --interval=30s --timeout=10s --start-period=180s \
    CMD curl -fsS "http://127.0.0.1:${PORT}/api/overview" > /dev/null || exit 1
CMD ["python", "-u", "-c", "import os, sys, time; sys.path.insert(0, 'backend'); \
from hyperonco.realdata.app_state import build_real_state; \
from hyperonco.preview.server import start_preview; \
print(start_preview(build_real_state('.'), port=int(os.environ.get('PORT', 8770)), open_browser=False), flush=True); \
time.sleep(10**9)"]

# ----------------------------------------------------------------------------- demo (default)
FROM base AS demo
COPY requirements-demo.txt .
RUN pip install -r requirements-demo.txt
# Only what the demo serves: the recorded answers, the UI, and the replay server.
COPY backend/hyperonco/__init__.py backend/hyperonco/__init__.py
COPY backend/hyperonco/demo backend/hyperonco/demo
COPY backend/hyperonco/preview backend/hyperonco/preview
COPY demo_bundle demo_bundle
# Run as a non-root user: nothing here needs to write to the image.
RUN useradd -m -u 10001 app && chown -R app:app /app
USER app
EXPOSE 8770
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD curl -fsS "http://127.0.0.1:${PORT}/api/overview" > /dev/null || exit 1
# shell form so $PORT expands (Render assigns it)
CMD python -c "import sys; sys.path.insert(0,'backend'); from hyperonco.demo import serve_demo; \
    serve_demo('demo_bundle', port=int(__import__('os').environ.get('PORT', 8770)))"

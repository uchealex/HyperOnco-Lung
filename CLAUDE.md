# HyperOnco Lung — working notes for Claude Code

Research prototype: lung tumour decision support from **CPTAC mass-spec proteomics** (read through the
HyperOnco hyperbolic protein–lipid–metabolite network) plus **H&E slides of the same samples**.
FastAPI + single-page UI (`backend/hyperonco/preview/`), local LLM assistant via Ollama (template fallback).
CT was dropped on purpose. Not a git repo.

## Environment
- Python venv `.venv` (made with uv, **has no pip**): `uv pip install --python .venv/bin/python <pkg>`
- Tests: `.venv/bin/python -m pytest backend/tests -q` (59 pass)
- OpenSlide 4 reads the DICOM slides; `idc-index` + s5cmd download them (Google Cloud mirror, `source_bucket_location="gcs"`).

## Where things stand (2026-12-15)
- Network: published embedding from `new data/` (coordinates given, no fitting) → `data/network/model/`,
  with names (`node_names.csv`) and enriched module titles (`module_annotation.json`). Rebuild:
  `python scripts/build_network.py --k 12 && python scripts/annotate_network.py`.
- Network stream: node-level features, `models/network/` (test AUROC tumour 0.99, subtype 0.98).
  The network does not beat shuffled networks for prediction; its value is interpretive (metabolic report, module biology).
- **CPTAC H&E pipeline running (restarted 2026-12-15 12:54)**: `scripts/finish_cptac_pipeline.sh` (detached, nice 19),
  minimal scope = calibration + test slides only (175 slides; 88 / 35.3 GB left at restart, ~9 h on ≈4 GB/h Wi-Fi);
  the 131 train slides already on disk are enough for training. `all` adds the other ~132 train slides (~54 GB).
  Tile encoder = **Phikon** (`hf:owkin/phikon`, pathology ViT-B, not gated; user chose it over ImageNet ResNet50, no comparison run).
  First run encodes into `data/real/features_cptac_phikon/`, trains into `models/histology_cptac_phikon/`, then
  `scripts/install_histology_models.py` swaps them into `models/histology_cptac/` + `data/real/features_cptac/`
  (writes `encoder.json`) and deletes the ResNet50 ones. Until then the app runs on the 178-slide ResNet50 models.
  Phikon ≈137 s/slide at full clock (much slower throttled).
- Marker panel (2026-12-15): `network/marker_panel.py` + `scripts/build_marker_panel.py` → `models/network/marker_panel.csv/.json`.
  Learned on TRAIN only (AUROC ≥ 0.90, BH q < 0.01, direction ≥ 90%, bootstrap stability ≥ 80%, |r| > 0.8 collapsed): 36 markers,
  held-out test AUROC per marker median 0.93, min 0.87. Metabolic report's candidate markers = panel markers beyond the normal 95% band
  in this sample + curated-enzyme agreement (tumours ~30/36 shifted, normals ~1). Rebuild after retraining the network stream.
- Literature evidence (2026-12-15, replaces the MarkerDB/KEGG/HPA attempt at the user's request): `network/literature.py` +
  `scripts/build_literature_evidence.py` → `models/network/literature_evidence.json` (cache `data/network/annotation/pubmed_cache.json`).
  PubMed E-utilities counts per panel marker (metabolites by name, lipids by class) and per module (its top Reactome
  pathways, searched as concepts via `literature.PATHWAY_TERMS`; extend it if the network is re-annotated):
  cancer, lung cancer, lung cancer + blood, all. User asked for plain counts, NO base-rate/fold comparison. Kinase senses
  excluded (tyrosine, PI/phosphoinositide). Selection of the panel is unchanged (training cohort); literature is context only.
  Optional `NCBI_API_KEY` env for 10 req/s. Rebuild after rebuilding the marker panel.
- Drug repurposing (branch `drug-repurposing`, 2026-12-15): `drugs/{repurpose,sources,service}.py` +
  `scripts/build_drug_repurposing.py` -> `models/drugs/drug_repurposing.json` (API cache `data/drugs/api_cache.json`,
  both gitignored). Idea 1 = in-silico target normalisation: a drug's abnormal targets are set to z=0 (inhibitor lowers
  raised, activator raises lowered, unknown action treated as inhibition), propagated through the SAME kernel, re-scored
  by the network classifier; delta logit < 0 = toward normal. Linear propagation => all drugs in one sparse matmul
  (~0.4 s/patient), run live in `/api/patient/{pid}/drugs`. Idea 2 = metabolite mimicry: Tanimoto >= 0.5 (RDKit Morgan)
  drug vs network metabolite, PLUS the mechanistic check "does the drug act on that metabolite's own curated enzyme"
  (methotrexate ~ folate + DHFR). Evidence per drug: DGIdb (approved, curated/typed only), BindingDB affinity matched by
  InChIKey skeleton, PubChem properties + Lipinski, ClinicalTrials.gov lung trials, PubMed lung papers -> novelty tier.
  New UI tab "Drug repurposing"; assistant gets drug facts when the question mentions drugs/treatment.
  NOTE: hypothesis generator only - no dose/exposure/selectivity/resistance, classifier was trained on tissue type.
- TCGA data (slides, features, reports, `models/histology`) deleted 2026-12-15 at the user's request; CPTAC is the only cohort.
- Notes stream: no pathology reports exist for CPTAC lung patients (GDC has none, open or controlled), so 0 attached; by data, not a bug.
- LLM: Ollama service (systemd) with `llama3.2:3b` (default; 8B removed: ~15 min/answer on this CPU) and `nomic-embed-text`; retrieval is hybrid.
  Client timeout 600 s, keep_alive 60m, warm-up at app start (`models/llm.py`, env vars documented there).
  Agent = ONE model call: exact patient fact sheet (`LLMAgent.patient_facts`) + module info if the question names M1-M12
  + 3 RAG chunks; tool calling off by default (3B picked wrong tools, each round cost minutes; `HYPERONCO_AGENT_TOOLS=1` re-enables).
  ~2-3 min per answer on the throttled CPU. While answering, `data/.assistant_busy` pauses the slide encoder between tile
  batches (`hyperonco/busy.py`; stale after 15 min). Chat UI shows an elapsed-time "Thinking…" bubble and errors.
- Slide tiles per slide: `histology/tiling.py` **`MAX_TILES = 300`**, used by BOTH the batch encoder and new-patient
  intake (they were two independent defaults, 300 and 1000; intake scored bags 3.3x larger than any the model saw).
  Measured on the held-out split: subsampling the stored 300-tile bags to 50 flips no call and moves slide probability
  by < 0.011, and 300 is ~13% of the median slide (2,300 tissue tiles). That holds for bulk RESECTIONS, where tumour is
  diffuse; a slide with a small tumour focus does not exist in CPTAC and would be sampled thinly at any cap. Attention is
  near-uniform (top-10 of 300 tiles hold 8% of the mass), so the model averages rather than localises - raising the cap
  at inference will not fix small-focus sensitivity; that needs a retrain with top-k pooling.
- UI is ONE file served by `GET /` with `Cache-Control: no-cache`. FileResponse sends no Cache-Control by
  default, so browsers used heuristic freshness and kept a stale `index.html` after a restart - every UI change
  looked like it had not been applied. If the UI ever looks old, check this header before debugging the code.
- Intake progress: `hyperonco/progress.py` (one global slot) + `GET /api/intake/progress`; the UI polls it while its
  POST /api/intake is in flight. Scoring a slide = ~3 min at 300 tiles on this CPU (was ~8 min at 1000).
- Reliability on Monitoring (`scoring/reliability.py` -> `/api/monitoring` `reliability`): per stream on the TEST
  split, errors at the 0.5 cut with an exact Clopper-Pearson 95% CI, the rule-of-three bound for zero errors, the
  decision margin (min positive prob - max negative prob; NEGATIVE = classes overlap) and the borderline count.
  Point of it: AUROC measures ordering only, so 1.00 coexists with 1/88 wrong at the cut, and n=88 cannot support
  a claim tighter than ~6%. The fused AUROC tile prints 3 decimals so 0.995 is not shown as "1.00".
- Scored streams are ONLY network + histology. Age/sex ("clinical") and the note are recorded and given to the assistant
  but carry no weight (`scoring.py` not_scored). The intake form splits them into two rows, "Scored:" (network,
  histology) and "Recorded only:" (note, clinical); the page copy must stay consistent with that split.
- Shipping (2026-12-16): `Dockerfile` has two stages - `full` (torch, Phikon, MCP) and `demo`, which is
  LAST so `docker build .` and Render's blueprint get the small one. `docker-compose.yml` runs app + mcp +
  ollama. `render.yaml` deploys the demo on the free plan.
  - Demo = `backend/hyperonco/demo/` + committed `demo_bundle/` (31 patients, 38 MB): `scripts/build_demo_bundle.py`
    records the REAL app's answers, `serve_demo` replays them. 37 MB RSS vs 1.13 GB for the full app, image 293 MB.
    `demo/bundle.py` must NOT import `preview.server` at module level (it pulls numpy/pandas; the slim image
    has neither) - there is a test for this.
  - A clone that runs `fetch_models.py` has tile FEATURES and no DICOM. `cptac_histology.slide_table`
    used to require the raw slide, so such a clone matched 0 slides and fusion died on a missing
    `slide_logit`; it now accepts a slide whose features exist. Release v1.0.0 is published (4 assets).
  - Models/data too big for git live on a GitHub release: `scripts/fetch_models.py` (download),
    `scripts/package_release_assets.sh` (build + upload). ~220 MB. Raw slides (60 GB) are NOT needed.
  - MCP: `backend/hyperonco/mcp_server.py`, mcp SDK 2.x (`mcp.server.mcpserver.MCPServer`, not FastMCP).
    Tools drive the same FastAPI app via an in-process TestClient, so parity needs no maintenance.
    Writes (`score_patient`, `record_outcome`) only with `--allow-writes`, never in demo mode.
    Raise `ToolError` for expected failures, else the client sees a generic "Error executing tool X".
- Machine: i7-8665U (4 cores), 15 GB RAM, no GPU. On battery it clocks at 1.1 GHz: keep it on AC for the pipeline.
- Presentation: `docs/HyperOnco_Lung_presentation.pptx` (generator + assets in `docs/presentation/`).

## Resume / finish the work
1. **Pipeline status:** `cat data/real/cptac/pipeline.log; tail -n 2 data/real/cptac/download.log; ls data/real/features_cptac_phikon | wc -l` (after install: `cat models/histology_cptac/encoder.json`)
   Not running and not "finished"? Rerun (resumable):
   `setsid nohup nice -n 19 bash scripts/finish_cptac_pipeline.sh > data/real/cptac/pipeline.log 2>&1 < /dev/null &`
2. **Run the app:** `bash scripts/run_app.sh` (port 8770; restart after the pipeline finishes). The "How it works" page
   states fusion mode and slide source. Learned fusion switches on when ≥20 calibration samples have both streams.
3. Retrain only: `python scripts/train_cptac_histology.py --encoder <encoder in models/histology_cptac/*/abmil.json>`.

## Gotchas learned the hard way
- `HyperbolicNetwork.curated_edges` is the edge table; `edges()` is a method — don't shadow it.
- IDC sizes are decimal MB (`/1e6`), not MiB.
- Run `CuratedBiology.geometry_check()` **after** `find_modules`, else `same_module_share` is NaN and `/api/network` fails
  (server now sanitises NaN in `fit` anyway).
- Never `pkill -f`/`pgrep -f` with a pattern that also appears in your own shell command (it kills the shell). Kill s5cmd by
  `ps -eo pid,comm | awk '$2 ~ /s5cmd/'`.
- `train_cptac_histology.py` refuses to train below 10 slides/class in train and 4 in calibration (`--min-train/--min-cal`).
- Background jobs die when the Claude Code session ends; every long step is resumable instead.

## Backups
`backups/` — v0.7 fitted network model, v0.7 module-feature network stream, notebooks before the v0.8 update.

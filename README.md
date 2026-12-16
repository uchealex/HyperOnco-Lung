# HyperOnco Lung

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/uchennaanyaegbunam/hyperonco-lung)

Lung tumour decision support from **CPTAC mass-spec proteomics**, read through the HyperOnco
hyperbolic protein–lipid–metabolite network, plus **H&E slides of the same samples**. It gives a
0–100 tumour likelihood with a conformal uncertainty flag, explains the result through the network's
biology, proposes **monitoring metabolic biomarkers** with PubMed evidence, and screens 1,635
approved drugs for **repurposing** candidates. A local LLM assistant answers questions about any
patient. Everything runs on your own machine; no patient data leaves it.

> **Research prototype on public data.** Not a medical device, not validated for clinical use, and a
> score is not a diagnosis. Trained on tumour vs normal *tissue* in a research cohort — not on the
> clinical question (malignant vs benign lesion), which needs hospital data with benign lesions.

| Held-out (n = 88) | AUROC | Wrong at the 50 cut | Error rate, 95% CI |
|---|---|---|---|
| Fused score | 0.995 | 1 of 88 | 1.1% (0.0 – 6.2%) |
| Network (proteomics) | 0.983 | 1 of 88 | 1.1% (0.0 – 6.2%) |
| Histology (H&E, Phikon + ABMIL) | 1.000 | 1 of 88 | 1.1% (0.0 – 6.2%) |

AUROC measures ordering only, so 1.000 still coexists with one wrong decision; 88 patients cannot
bound the error rate below about 6%. The Monitoring page says exactly this, with margins and the
rule-of-three bound. Controls that matter: a label-shuffled model scores **0.52** (chance), and a
mean-pooling linear probe reaches **0.998** — so the discrimination lives in the pretrained tile
embeddings, not in the attention head.

## Try it

**Public demo** — click the Render button above (free plan). It replays a recorded bundle of the real
models' output on held-out patients: the numbers are real, they are simply not recomputed, which is
what lets it run in 512 MB. Scoring a new patient and the live assistant need the full app.

**Run the real thing with Docker:**

```bash
git clone https://github.com/uchennaanyaegbunam/hyperonco-lung && cd hyperonco-lung
docker compose up --build        # app on :8770, MCP on :8780/mcp, Ollama pulled automatically
```

First start downloads the model weights (~220 MB) from the GitHub release and the two Ollama models
(~2.3 GB). The app needs about 1.2 GB of RAM; the assistant adds ~3 GB.

**Or without Docker:**

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements-real.txt
python scripts/fetch_models.py                         # weights + CPTAC-derived data (~220 MB)
ollama pull llama3.2:3b && ollama pull nomic-embed-text
bash scripts/run_app.sh                                # http://127.0.0.1:8770
python -m pytest backend/tests -q                      # 48 tests
```

The ~60 GB of raw whole-slide images are **not** needed: the cohort runs on precomputed tile
features. `scripts/download_cptac_slides.py` fetches raw slides only if you want to re-encode them.

## MCP server

Every HTTP endpoint is also an MCP tool, so an agent can read any patient's results. Parity is
structural: the tools drive the same FastAPI app in-process, so there is no second implementation to
drift.

```bash
python -m hyperonco.mcp_server                      # stdio, for Claude Desktop / Claude Code
python -m hyperonco.mcp_server --http --port 8780   # streamable HTTP at /mcp
python -m hyperonco.mcp_server --list-tools
```

Claude Desktop / Claude Code (`claude mcp add`), stdio:

```json
{"mcpServers": {"hyperonco": {
  "command": "/path/to/hyperonco/.venv/bin/python", "args": ["-m", "hyperonco.mcp_server"],
  "env": {"PYTHONPATH": "/path/to/hyperonco/backend"}}}}
```

| Tool | Returns |
|---|---|
| `get_overview`, `list_patients` | cohort summary; every patient with score, tier and streams |
| `get_patient` | score, prediction set, per-stream evidence, network drivers, metabolic report, slide, note |
| `get_drug_candidates` | repurposing candidates (Δlogit toward normal) and metabolite-mimicry pairs |
| `get_network`, `get_monitoring` | modules with PubMed counts; AUROC, drift, reliability bounds |
| `ask_assistant`, `get_example_input`, `get_scoring_progress` | the app's own assistant; sample input; encode progress |
| `score_patient`, `record_outcome` | only with `--allow-writes`, never in demo mode |

Read-only by default. `score_patient` blocks for ~3 minutes while 300 tiles go through the encoder.

## Notebooks

| Notebook | Data | What it does |
|---|---|---|
| `01_hyperbolic_network.ipynb` | your network | Loads the published embedding (no fitting), checks that curated links are short in the disk, finds the modules, names every node and labels every module by enrichment, saves the network model |
| `00_build_the_app.ipynb` | synthetic patients | Builds the app component by component, with a primer on the AI building blocks, and launches the preview |
| `02_download_real_data.ipynb` | **real** | Downloads UniProt ID mapping, CPTAC lung proteomics, selects the **CPTAC H&E slides of the same patients** (Imaging Data Commons), TCGA clinical data and (optionally) TCGA slides and pathology reports |
| `03_real_network_model.ipynb` | **real** | Trains the network stream on CPTAC (node-level features, saved patient split); tests real vs shuffled network and direct proteins |
| `04_real_histology_model.ipynb` | **real** | Tiles the aligned CPTAC slides, embeds tiles, trains ABMIL for tumour vs normal and LUAD vs LSCC; compares H&E and proteomics subtype calls on the same samples |
| `05_build_real_app.ipynb` | **real** | Assembles the app (learned fusion, subtype votes, metabolic report, module biology) and launches it |

Order: **01 → 00** for the synthetic preview; **01 (with the protein tables) → 02 → 03 → 04 → 05** for the real-data app.

## Real data and real models

```bash
pip install -r requirements.txt -r requirements-real.txt
# local AI models (https://ollama.com):
ollama pull llama3.2:3b          # assistant + note extraction (tool calling)
ollama pull nomic-embed-text     # retrieval embeddings
```

| Component | Real model | Fallback when missing |
|---|---|---|
| Network stream | logistic regression on 12 module scores + dysregulation index, trained on CPTAC-LUAD/LSCC tumour vs normal adjacent tissue | – |
| Histology stream | **Phikon** (`hf:owkin/phikon`, pathology ViT-B) + ABMIL, trained on 306 patient-aligned CPTAC slides | – |
| Assistant | local LLM via Ollama (llama3.2:3b): RAG + exact fact sheet + guardrails | template answers |
| Retrieval | Ollama embeddings + TF-IDF (hybrid) | TF-IDF |
| Note extraction | local LLM (JSON), cross-checked with rules | rules |

Settings: `HYPERONCO_OLLAMA_URL`, `HYPERONCO_CHAT_MODEL`, `HYPERONCO_EMBED_MODEL`.

**What the real app can and can't claim.** It is validated on tumour vs normal *tissue* in research cohorts. Public data has no non-cancer patients with notes, and no patients with both proteomics and slides. So notes and clinical data are shown but not scored, and the two scored streams are combined by adding their evidence (naive Bayes). Clinical use needs hospital data with benign lesions, recalibration on the hospital's own lab and scanner, prospective validation, and regulatory approval.

**Offline tests.** `backend/tests/` includes stand-ins for the external services (cptac, UniProt, GDC, Ollama) and synthetic slides, so the whole real-data path is tested without internet.

## Quick start

```bash
cd hyperonco
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest backend/tests -q                      # 48 tests, about a minute
jupyter lab                                            # open notebooks/01_… then notebooks/00_…
```

Launch the app without a notebook:

```bash
python -c "import sys; sys.path.insert(0,'backend'); from hyperonco.preview.server import start_preview; import time; print(start_preview('.')); time.sleep(10**9)"
```

The app runs at http://127.0.0.1:8770 on the local machine; nothing is sent anywhere.

## Models at a glance

| Stream | Preparation | Model |
|---|---|---|
| Proteomics + network **(scored)** | z-score vs normal tissue → propagation to 1,213 lipids/metabolites → node activities + dysregulation index | L2 logistic regression (C = 0.05) |
| Histology **(scored)** | 300 tissue tiles → Phikon ViT-B (768-d) → attention pooling | ABMIL, 264k parameters |
| Doctor's note *(recorded, not scored)* | leakage guard → risk-factor extraction | shown and given to the assistant |
| Clinical *(recorded, not scored)* | age, sex | shown and given to the assistant |
| Fusion | the two scored evidence logits, missing stream = 0 | learned weights (network 0.66, histology 0.36) + split-conformal 90% sets |
| Drug repurposing | targets set to z = 0 → same kernel → re-scored; RDKit Tanimoto ≥ 0.5 vs network metabolites | 1,635 approved drugs, one sparse matmul per patient |
| Assistant | exact patient fact sheet + hybrid RAG + guardrails | local LLM via Ollama (llama3.2:3b) |

Note and clinical carry **no weight** in the score: no public cohort has non-cancer patients to train
them on (`scoring.py`, `not_scored`). The intake form labels them "Recorded only" for that reason.

## Roadmap

| Milestone | Content | Status |
|---|---|---|
| M1 | Network model + working preview | ✅ done |
| M2 | CPTAC and TCGA lung data download, protein ID mapping | ✅ code ready (notebook 02) |
| M3 | Stream models on real data, slide processing, shuffled-network comparison | ✅ code ready (notebooks 03, 04) |
| M4 | Local LLM agent (Ollama), hybrid RAG, LLM note extraction | ✅ code ready (notebook 05); add hospital guidelines to `data/kb/` |
| M5 | Docker, MCP server, free public demo, reliability bounds on Monitoring | ✅ done |

## Loading the protein layer (lipid–protein and metabolite–protein tables)

The metabolite–lipid layer is loaded from `data/network/metabolite_lipid_distance.csv`. Until the two protein tables are present, the app uses 80 **placeholder** proteins (`demoprot:…`) and says so in its banner.

1. Copy the two files into `data/network/` with exactly these names:
   - `lipid_protein_distance.csv`
   - `metabolite_protein_distance.csv`
2. Refit the network: run `notebooks/01_hyperbolic_network.ipynb`, or `python scripts/fit_network.py --k 12`. The summary table should list three blocks (`metabolite x lipid`, `lipid x protein`, `metabolite x protein`). For ~15,500 proteins, expect about **6 minutes and 1.5 GB of memory**. Metabolites and lipids are fitted jointly first; proteins are then placed against them, which is exact because the tables contain no protein–protein distances.
3. Run `notebooks/00_build_the_app.ipynb`. Component 1 should print `protein layer: real (N proteins)`. The app banner then says "real metabolite, lipid and protein layers".

**Accepted format.** The HyperOnco protein tables (header `id`, UniProt accessions as rows, `pubchem:` or `SLM:` IDs as columns) load as they are. In general: wide CSV: first column = row IDs, header = column IDs, cells = distances. Either orientation works: proteins as rows or as columns. Long format (`source,target,distance`) also works. Lipid IDs must start with `SLM:` and metabolite IDs with `pubchem:`, as in the existing file. Protein IDs may be plain (`P49327`, `FASN`) or prefixed (`uniprot:P49327`), but both protein files must use the **same** protein IDs.

**Matching patient data.** Proteomics files uploaded in the app must use the same protein IDs as the network (with or without the prefix). CPTAC reports gene symbols, so if the network uses UniProt accessions, a mapping step is needed (milestone 2).

## Layout

```
backend/hyperonco/network/   geometry, coordinate fitting, modules, network model, propagation
backend/hyperonco/text/      leakage guard + risk-factor extraction for notes
backend/hyperonco/histology/ attention pooling of tile evidence
backend/hyperonco/scoring/   stream models, fusion, conformal prediction
backend/hyperonco/rag/       retrieval over data/kb/ and patient notes
backend/hyperonco/agent/     assistant: tool calls, retrieval, guardrails, audit
backend/hyperonco/demo/      recorded-bundle demo for the free public deployment
backend/hyperonco/preview/   app state, intake, FastAPI server, single-page interface
backend/hyperonco/realdata/  real-data downloaders (UniProt, CPTAC, GDC), stream training, real app state + intake
backend/hyperonco/models/    local LLM / embedding client (Ollama)
models/                      trained models written by notebooks 03 and 04
backend/tests/               unit and API tests
data/network/                network distance files; model/ = fitted network model
data/kb/                     knowledge base the assistant cites (hospital guidelines go here)
docs/                        method notes
notebooks/                   01 network, 00 build-the-app walkthrough
scripts/                     command-line network fit
```

## Network from the published embedding (no fitting)

`new data/` holds the published HyperOnco embedding: coordinates for 16,625 nodes, curated links (HIPPIE, SwissLipids, PheWeb, PubChem) and a protein → tissue map.

```bash
python scripts/build_network.py --k 12          # ~2 s; replaces the ~6 min coordinate fit
python scripts/train_network_stream.py           # node-level features, same patient split
python scripts/annotate_network.py               # readable names + biological module labels (online once, then cached)
```

**Names and module biology.** Metabolites get PubChem titles, lipids get SwissLipids names, abbreviations and classes, and proteins get gene symbols. Modules M1–M12 are labelled by enrichment: Reactome pathways among each module's proteins and lipid classes among its lipids (hypergeometric test, FDR < 0.05). For example, M3 is aerobic respiration with sphingomyelin, M4 is extracellular matrix, M9 is phosphoinositide signalling and M12 is translation with triacylglycerol. Random modules of the same size give 0–1 significant pathways in total, against about 1,700 for the real modules. Results: `data/network/model/module_annotation.json`, `module_enrichment.csv`, and `data/kb/network_modules.md` (the source the assistant reads).

Distances are computed exactly from the coordinates (they match the old tables: r = 1.0000). The build also checks that curated links are short in the disk: AUROC 0.79–0.96 against random pairs. The patient page gains a **Metabolic report** tab: raised and lowered lipids and metabolites with their own curated enzymes, candidate circulating markers, and strongly raised proteins not normally expressed in lung.

## Patient-aligned H&E slides (CPTAC)

All 221 CPTAC proteomics patients also have H&E slides in the NCI Imaging Data Commons. TCGA slides came from different patients (0 overlap).

One command does it all, resumable (download → encode → train):

```bash
bash scripts/finish_cptac_pipeline.sh            # calibration + test slides → Phikon features → ABMIL; `all` = every slide
```

Or step by step:

```bash
python scripts/download_cptac_slides.py          # 438 slides (1 tumour + 1 normal per patient), ~117 GB, resumable;
                                                 # balanced order across split × subtype × tissue; --max-gb 20 for a subset
python scripts/encode_cptac_slides.py --watch    # tiles -> Phikon features as slides arrive (~2 min/slide on CPU)
python scripts/train_cptac_histology.py          # ABMIL: tumour vs normal, and LSCC vs LUAD (H&E subtype)
```

Slides take the id of their proteomics sample (`LUAD:C3L-00001`, `…​.N` for normal) and its split. When `models/histology_cptac/` exists, the app scores every CPTAC sample with both streams, learns the fusion weights (half of the calibration patients) and adds the H&E subtype vote to the proteomics one.

## Network: results of the earlier fit

- 273 metabolites × 940 lipids, 256,620 distances, none missing
- 2-D hyperbolic fit: distance correlation **r = 0.954**, RMSE 0.61 (distances range 14–39)
- 12 angular modules; Louvain communities fall ≥99% inside single modules, an independent check that the modules are real

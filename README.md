# HyperOnco Lung

HyperOnco Lung is an AI decision-support app that estimates how likely a lung lesion is to be a tumour (score 0–100). It combines four evidence streams:

1. **Proteomics**, read through the HyperOnco hyperbolic protein–lipid–metabolite network
2. **H&E histology**
3. **The doctor's note**
4. **Clinical data**

A local AI assistant explains every result, using retrieval (RAG) and read-only tools. The app has a dashboard, an intake form for new patients, and model monitoring.

> **Research prototype.** Not a medical device and not validated for clinical use. The preview runs on synthetic patients and is labelled as such.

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
| Histology stream | ResNet50 (ImageNet) or a timm/Hugging Face pathology encoder + ABMIL, trained on TCGA frozen tissue slides | – |
| Assistant | local LLM via Ollama: RAG + tool calling + guardrails | template answers |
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
python -m pytest backend/tests -q                      # 15 tests, about 20 seconds
jupyter lab                                            # open notebooks/01_… then notebooks/00_…
```

Launch the app without a notebook:

```bash
python -c "import sys; sys.path.insert(0,'backend'); from hyperonco.preview.server import start_preview; import time; print(start_preview('.')); time.sleep(10**9)"
```

The app runs at http://127.0.0.1:8765 on the local machine; nothing is sent anywhere.

## Models at a glance

| Stream | Preparation | Model |
|---|---|---|
| Proteomics + network | z-score vs. normal tissue → propagation to lipids/metabolites → 12 module scores + dysregulation index | logistic regression |
| Histology | tiles → image encoder → attention pooling (ABMIL) | logistic regression on slide evidence |
| Doctor's note | leakage guard → risk-factor extraction | logistic regression |
| Clinical | age, sex | logistic regression |
| Fusion | evidence logits, missing stream = 0, modality dropout | logistic regression + split-conformal prediction |
| Assistant | tool calls + retrieval | local LLM via Ollama (milestone 4; templates in the preview) |

## Roadmap

| Milestone | Content | Status |
|---|---|---|
| M1 | Network model + working preview | ✅ done |
| M2 | CPTAC and TCGA lung data download, protein ID mapping | ✅ code ready (notebook 02) |
| M3 | Stream models on real data, slide processing, shuffled-network comparison | ✅ code ready (notebooks 03, 04) |
| M4 | Local LLM agent (Ollama), hybrid RAG, LLM note extraction | ✅ code ready (notebook 05); add hospital guidelines to `data/kb/` |
| M5 | Production app: authentication, database, monitoring on confirmed outcomes, Docker | planned |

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
backend/hyperonco/demo/      SYNTHETIC patients and placeholder proteins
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
python scripts/encode_cptac_slides.py --watch    # tiles -> ResNet50 features as slides arrive (~1 min/slide on CPU)
python scripts/train_cptac_histology.py          # ABMIL: tumour vs normal, and LSCC vs LUAD (H&E subtype)
```

Slides take the id of their proteomics sample (`LUAD:C3L-00001`, `…​.N` for normal) and its split. When `models/histology_cptac/` exists, the app scores every CPTAC sample with both streams, learns the fusion weights (half of the calibration patients) and adds the H&E subtype vote to the proteomics one.

## Network: results of the earlier fit

- 273 metabolites × 940 lipids, 256,620 distances, none missing
- 2-D hyperbolic fit: distance correlation **r = 0.954**, RMSE 0.61 (distances range 14–39)
- 12 angular modules; Louvain communities fall ≥99% inside single modules, an independent check that the modules are real

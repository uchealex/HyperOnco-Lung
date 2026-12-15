# HyperOnco v0.8.0: published embedding, curated biology, patient-aligned H&E

| Area | Change |
|---|---|
| Network | Built from the published coordinates (`scripts/build_network.py`, 2 s, no fitting); curated edges and tissue map stored with the model; distances recomputed exactly on load |
| Network stream | Node-level features (≈1,200 inferred lipid/metabolite activities + dysregulation). Held-out subtype AUROC 0.68 → 0.98; tumour AUROC unchanged (0.99) |
| Biology | `network/biology.py`: curated-link geometry check, per-patient metabolic report (enzyme-backed shifts, candidate circulating markers, proteins not normally expressed in lung). New assistant tool `get_metabolic_report`, new "Metabolic report" tab |
| Histology | CPTAC H&E slides aligned with the proteomics samples (download, encode, train scripts; `realdata/cptac_histology.py`); tumour and H&E-subtype ABMIL models |
| Fusion | Learned stream weights when samples carry both streams (half of calibration patients), conformal on the other half; subtype = proteomics + H&E votes |
| Names & modules | `network/annotation.py` + `scripts/annotate_network.py`: PubChem/SwissLipids/gene names (cached in `data/network/annotation/`), lipid classes, Reactome and lipid-class enrichment per module with a title (e.g. "M3: Aerobic respiration · sphingomyelin"). Shown on the Network page, patient tabs, map hovers and metabolic report; new assistant tool `get_module_info` |
| Tests | Fixed the real-data fixture for the real protein layer; new tests for coordinates, biology report, aligned histology and learned fusion (23 pass) |

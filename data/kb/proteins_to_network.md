# From tissue to proteins to the network

## Where the protein values come from
Protein values do not come from the H&E image. They come from molecular profiling of tissue from the same tumour. In CPTAC lung cohorts, a piece of the resected tumour and of normal adjacent tissue is lysed and digested into peptides. The peptides are labelled with isobaric tandem mass tags (TMT), and the samples are measured by liquid chromatography–tandem mass spectrometry. The result is a relative abundance per protein, reported as a log2 ratio to a pooled reference sample. TCGA instead offers reverse-phase protein arrays (RPPA), which use antibodies to measure about 200 proteins and phosphoproteins. Immunohistochemistry (IHC) on a slide measures single proteins visually and can be added as an extra feature.

## Making values comparable: z-scores
Each protein's log2 abundance is compared with the distribution in normal lung tissue (the reference set):
z = (patient value − reference mean) / reference standard deviation.
A z of +2 means the protein is two standard deviations above normal tissue. Proteins that were not detected stay missing. They are never set to zero.

## Matching identifiers
Proteomics tables use gene symbols or RefSeq/Ensembl IDs, while the network may use UniProt accessions. A mapping table (for example from UniProt ID mapping) links them. Unmatched proteins are reported as coverage loss.

## Propagation through the hyperbolic network
Lipids and metabolites are not measured per patient. Their activity is inferred from nearby proteins. For every lipid or metabolite, the k closest proteins (by hyperbolic distance) get weights w = exp(−(d − d_min)/τ), and the inferred activity is the weighted mean of those proteins' z-scores. Closer proteins count more; τ sets how quickly influence falls with distance. Coverage reports how much of a node's neighbourhood was actually measured.

## Module scores and dysregulation index
Nodes are grouped into angular modules of the hyperbolic disk. A module score is the mean activity of its nodes: positive means the module's neighbourhood is up compared with normal tissue, negative means down. The dysregulation index is a hub-weighted mean of absolute activity, where hubs (small radius) count more. Module scores and the index are the features of the network stream.

## Drivers
For any module, the app lists the proteins that contribute most to its activity in this patient: weight × z-score, summed over the module's nodes.

## Network source: the published embedding
The network is no longer fitted from distance tables. The app reads the published HyperOnco coordinates (r, θ) for 16,625 nodes (15,412 proteins, 940 lipids, 273 metabolites); every distance is computed exactly from them and matches the original tables. Twelve angular modules are found by k-means on the angles.

## Curated links and the metabolic report
Alongside the coordinates come curated links: protein–lipid (SwissLipids, PheWeb), protein–metabolite (PubChem) and protein–protein interactions (HIPPIE). Every lipid and metabolite has at least one linked protein (874 proteins in total). The links are much shorter in the disk than random pairs (AUROC 0.79–0.96), so the geometry reflects real biochemistry.
Curated links do not make predictions more accurate than shuffled networks (tested on CPTAC), so prediction uses the propagation kernel. The links are used to explain: the metabolic report lists, for each strongly raised or lowered lipid or metabolite, its own curated enzymes and their measured z-scores.
- **Monitoring marker candidates (cohort-validated panel)**: the panel is learned once from the training patients (`scripts/build_marker_panel.py`). A lipid or metabolite enters it only if its inferred activity separates tumour from normal tissue across patients (AUROC ≥ 0.90, FDR q < 0.01), moves the same way in ≥ 90% of tumours, stays strong in ≥ 80% of patient bootstrap resamples, and is not a near-copy of a stronger marker (|r| > 0.8). On CPTAC this gives about 36 markers with held-out test AUROC per marker of median 0.93. For one patient, the report lists panel markers shifted beyond the 95% range of normal lung in the panel direction, most shifted first, whose own curated enzyme is measured and agrees (|z| ≥ 1). Held-out tumours typically show ~30 of 36 panel markers shifted, normal samples ~1.
- These are inferred from proteins (not measured metabolites) and learned on tissue (not blood): candidates to confirm by targeted metabolomics or lipidomics, not established or circulating biomarkers.
- **Proteins not normally expressed in lung**: proteins at least 3 SD above normal lung that the tissue map does not list for lung. They may be tumour-derived (ectopic) signal. The tissue map lists presence only, so absence can also mean "not detected" in the reference atlas.
- Everything in the report is inferred from proteins, not measured metabolites. It is for hypotheses and explanation, never treatment advice.

## Network-stream features
The tumour and subtype models use every lipid and metabolite's inferred activity (about 1,200 features) plus the dysregulation index, with strong L2 regularisation. Averaging into 12 module scores discarded signal: subtype AUROC was 0.68 with modules and 0.98 with node-level features on held-out CPTAC patients.

## Literature evidence (PubMed) for markers and modules
- The marker panel is chosen from the training patients only (see above); the literature does not change which markers are selected. It is added afterwards as context.
- For each panel marker the app counts PubMed publications (NCBI E-utilities, title/abstract) that mention it together with **cancer** (any), and together with **lung cancer**; also lung cancer together with blood/serum/plasma, and all papers mentioning it. Each number links to the exact PubMed search.
- Metabolites are searched by name (stereo prefixes removed, e.g. "ornithine"). Lipid species (e.g. PC(33:1)) almost never appear in abstracts, so lipids are searched by their **class** (phosphatidylcholine, ceramide, sphingomyelin...).
- Kinase meanings are excluded: "tyrosine kinase" and "PI3-kinase" papers would otherwise dominate tyrosine, phosphatidylinositol and phosphoinositide.
- Labels by lung cancer publications: well studied (≥100), studied (10–99), few (1–9), none.
- Network modules: the same counts for each module's most enriched Reactome pathways (from its proteins). Reactome titles rarely appear verbatim in abstracts, so each pathway is searched as the concept it names (e.g. "Respiratory electron transport" → "electron transport chain" OR "oxidative phosphorylation" OR "mitochondrial respiration"); pathways naming the same concept are merged. Examples: M4 extracellular matrix organization 38,761 cancer / 2,078 lung cancer publications; M3 respiratory electron transport 11,332 / 687; M7 mitochondrial translation 301 / 20.
- The counts show how much a marker or lipid class has been studied together with (lung) cancer, not that it is a validated clinical biomarker. Examples on CPTAC: ornithine 3,807 cancer / 123 lung cancer publications; spermine 2,079 / 115; hydroxyproline 1,507 / 101; sarcosine 367 / 14; indole-3-acetic acid 241 / 4; phosphohydroxypyruvic acid 1 / 0.

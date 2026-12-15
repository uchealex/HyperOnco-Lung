# Drug repurposing (research hypotheses)

## What the Drug repurposing tab does
- It lists approved drugs whose targets are proteins measured in this tumour, ranked by an in-silico experiment on the HyperOnco network. It generates hypotheses for research; it is not treatment advice.
- Drug–target pairs come from DGIdb (the Drug–Gene Interaction Database), keeping approved drugs with a curated source (ChEMBL, Guide to Pharmacology, TTD, Drug Repurposing Hub, clinical-trial records...) or a recorded action type. Text-mined links without an action type are dropped. Salt forms are merged (pemetrexed disodium = pemetrexed).

## The in-silico target normalisation (how candidates are ranked)
- For each drug, its targets that are abnormal in this tumour are brought back to normal-lung level: inhibitors lower raised targets to z = 0, activators raise lowered targets to z = 0. A target that is not abnormal in the direction the drug acts is left unchanged. If the action is not recorded, inhibition is assumed.
- The change is propagated through the network kernel to the inferred lipid and metabolite activity, and the network classifier (the same logistic regression that reads tumour vs normal from lipid/metabolite activity) re-scores it. The simulated effect is the change in tumour log-odds: more negative means the inferred metabolic state moves closer to normal lung. The tab also counts marker-panel lipids/metabolites that return inside the normal range.
- The same experiment is run on all held-out CPTAC tumours (not used to train the network model): rank, share of tumours where the drug corrects at least one target, and mean effect in LUAD and LSCC separately.
- Limits: dose, tissue exposure, selectivity, off-targets, compensation and resistance are not modelled; the classifier was trained to separate tissue types, not to predict drug response. Candidates need experimental testing (cell lines, organoids) before anything else.

## Evidence shown for each drug
- Binding strength: the best measured affinity of the drug on its target from BindingDB (Ki, Kd, IC50 or EC50), matched to the drug by chemical structure, shown as p-affinity = −log10(molar); 6 = 1 µM, 8 = 10 nM. If the drug itself was not measured, the number of known ligands under 1 µM for the target (how ligandable the target is).
- Molecule: PubChem compound, molecular weight, XLogP, polar surface area, and Lipinski rule-of-five violations (drug-likeness for oral use).
- Lung cancer status: number of registered lung cancer trials testing the drug (ClinicalTrials.gov) and PubMed papers with the drug and lung cancer. "Established" = ≥ 20 trials or ≥ 200 papers; "explored" = some trials or ≥ 10 papers; "new for lung cancer" = no trial and fewer than 10 papers. New candidates are the repurposing ideas; established ones (e.g. pemetrexed) are sanity checks.

## Metabolite-mimetic drugs (the second, independent idea)
- This part does not use the network classifier at all. It asks a chemistry question: does an approved drug look like a metabolite that is shifted in this tumour?
- Similarity is Tanimoto on Morgan fingerprints (radius 2, 2048 bits) between the drug's PubChem structure and the metabolite's, keeping pairs at 0.5 or above. A value of 1.0 means the drug is that metabolite (e.g. a supplement or replacement therapy).
- **Structure alone is a weak hypothesis, so each pair is checked for a mechanism**: is the drug already known (DGIdb) to act on one of the curated enzymes that make or use that metabolite? That is the antimetabolite principle in full: methotrexate both resembles folate and inhibits DHFR, a folate enzyme. Pairs with such a shared enzyme are listed first and badged "acts on its enzyme"; the rest are marked "structure only".
- Direction gives the hypothesis its wording: if the metabolite is raised in this tumour, a mimic could compete with it at its enzymes; if it is lowered, a mimic could stand in for it.
- Only metabolites are covered, not lipid species: lipids are not drug-like and the network's lipid nodes have no PubChem structure.

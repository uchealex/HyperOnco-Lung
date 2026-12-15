# Model card: HyperOnco Lung (preview build)

## Status
Preview with synthetic data. All patients, proteins marked demoprot, slides and notes in this build are generated, and the performance figures describe synthetic data only. They say nothing about real-world accuracy.

## Intended use
To support, not replace, clinicians assessing lung tumour likelihood. Not for screening decisions. Not a medical device. Clinical use in the EU would require conformity assessment under the Medical Device Regulation and compliance with the AI Act's high-risk requirements.

## Data plan
Training on public data: CPTAC-LUAD and CPTAC-LSCC proteomics with normal adjacent tissue, TCGA-LUAD and TCGA-LUSC diagnostic slides and clinical data, and TCGA pathology report text after the leakage guard. No single public cohort has all streams for the same patients, so streams are trained separately and fused late.

## Known limitations
- Tumour versus normal adjacent tissue from resections is an easier task than real diagnostic work-up.
- Proteins far from any lipid or metabolite contribute little to propagation; check coverage.
- The 2-D disk is a projection. Propagation uses the original distances.
- The language model can be wrong. Every assistant answer cites its sources and tool outputs, so they can be checked.

## Monitoring
Input drift (population stability index per feature), discrimination and calibration on confirmed outcomes, conformal coverage, and assistant usage are all tracked on the Monitoring page.

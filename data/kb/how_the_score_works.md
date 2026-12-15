# How the Tumour Likelihood Score works

## Evidence streams
The score combines four evidence streams. Each one is a separate model that outputs a probability of tumour.
- Network stream: the patient's protein changes are propagated through the hyperbolic protein–lipid–metabolite network into module scores and a dysregulation index.
- Histology stream: an H&E whole-slide image is cut into tiles, each tile gets a tumour likelihood, and attention pooling combines them into a slide probability.
- Notes stream: risk factors (pack-years, nodule size, spiculation, symptoms) are extracted from the doctor's note after diagnosis statements are removed.
- Clinical stream: age and sex.

## Fusion
Each stream probability is turned into an evidence logit, centred so that zero means no evidence either way. A logistic regression adds the weighted evidence logits to a baseline. A stream that is missing contributes zero. The model was trained with random modality dropout, so missing streams are handled as they were in training. The contribution of each stream to a patient's score is its weight times its evidence. That is what the bar chart under "Why this score" shows.

## Score, tier and uncertainty
Score = 100 × fused probability, rounded. Tiers: low below 30, intermediate 30–69, high 70 and above. The clinical team sets the cut-offs, not the model.
The prediction set comes from split-conformal prediction at 90% target coverage. If it contains both "tumour" and "no tumour", the model cannot separate the two for this patient, and the case should get standard work-up without leaning on the score.

## Subtype
For patients with network data, a second model gives the probability of squamous cell carcinoma (LUSC) versus adenocarcinoma (LUAD). It is only meaningful when the tumour score is high.

## Intended use
Research prototype. Decision support only: the score never replaces histopathological diagnosis, and every result must be reviewed by a clinician.

## Patient-aligned histology (CPTAC H&E)
When the app runs with CPTAC H&E slides, each proteomics sample is scored together with the slide from the same patient and the same tissue type (tumour or normal). Both streams describe the same person, so the fusion weights can be learned instead of assumed. They are fitted by logistic regression on the two evidence logits, using half of the calibration patients. The conformal threshold is set on the other half, so neither is tuned on the data that checks it. The "Why this score" panel states which fusion is in use.
Subtype then has two votes: the proteomics subtype model and an H&E subtype model (LSCC vs LUAD, trained on tumour slides). Both are centred at 50%, so their evidence adds. The page shows each vote and the combined P(LUSC).

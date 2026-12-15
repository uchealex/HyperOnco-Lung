# Histology and notes pipelines

## Whole-slide images
H&E diagnostic slides are scanned at 20× or 40×. A tissue mask removes background, and the tissue is cut into 256 × 256 pixel tiles. Each tile is turned into a feature vector by a pretrained image encoder. ImageNet models work as a baseline, and pathology foundation models are stronger where their licence allows. An attention-based multiple-instance learning (ABMIL) model learns which tiles to look at. The slide prediction is an attention-weighted combination of tile evidence, so a small tumour focus can make a slide positive. The attention weights become the heatmap in the patient view, which shows where the model looked.

## Doctor's notes
Notes and reports pass through a leakage guard first. Any sentence that states a diagnosis (carcinoma, adenocarcinoma, squamous cell carcinoma, malignancy, metastasis, TNM stage) is removed before the text can influence the score. Pathology reports state the diagnosis outright, so using them unfiltered would make the model look far more accurate than it is. The remaining text is mined for risk factors: smoking pack-years, nodule size and spiculation on CT, haemoptysis, weight loss, cough, dyspnoea, chest pain and COPD. The removed sentences remain visible to the clinician and to the assistant, but never to the score.

## Guideline orientation (to be replaced by institutional documents)
Nodule size, spiculated margins and smoking history are established risk factors for malignancy in pulmonary nodules. Validated clinical tools such as the Brock (PanCan) model combine them. The hospital's own nodule management and lung cancer guidelines are added to the knowledge base, so the assistant can cite them.

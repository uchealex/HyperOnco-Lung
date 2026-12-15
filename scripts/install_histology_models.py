"""Install freshly trained Phikon slide models (and their tile features) where the app reads them.

scripts/finish_cptac_pipeline.sh encodes into data/real/features_cptac_phikon/ and trains into
models/histology_cptac_phikon/ so the app keeps working on the old models meanwhile. This swaps them in:
    models/histology_cptac_phikon/      -> models/histology_cptac/
    data/real/features_cptac_phikon/    -> data/real/features_cptac/
and deletes the replaced (ImageNet ResNet50) models and features.

    python scripts/install_histology_models.py
"""
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NEW_MODELS, NEW_FEATURES = ROOT / "models/histology_cptac_phikon", ROOT / "data/real/features_cptac_phikon"
LIVE_MODELS, LIVE_FEATURES = ROOT / "models/histology_cptac", ROOT / "data/real/features_cptac"
TASKS = ("tumour", "subtype")

missing = [t for t in TASKS if not (NEW_MODELS / t / "abmil.pt").exists()]
if missing:
    raise SystemExit(f"not trained yet in {NEW_MODELS}: {missing}")
metrics = {t: json.loads((NEW_MODELS / t / "metrics.json").read_text()) for t in TASKS}
for t, m in metrics.items():
    print(f"{t:8s} calibration AUROC {m.get('calibration_auroc', float('nan')):.3f}  test AUROC {m.get('test_auroc', float('nan')):.3f}"
          f"  (train {m['n_train']}, calibration {m['n_calibration']}, test {m['n_test']})")

shutil.rmtree(LIVE_FEATURES, ignore_errors=True)
NEW_FEATURES.rename(LIVE_FEATURES)
shutil.rmtree(LIVE_MODELS, ignore_errors=True)
NEW_MODELS.rename(LIVE_MODELS)
for t in TASKS:                       # the slide tables saved with the models point at the feature folder
    csv = LIVE_MODELS / t / "slides.csv"
    if csv.exists():
        csv.write_text(csv.read_text().replace(str(NEW_FEATURES), str(LIVE_FEATURES)))
(LIVE_MODELS / "encoder.json").write_text(json.dumps({"encoder": "hf:owkin/phikon", "metrics": metrics}, indent=2))
print(f"installed Phikon slide models -> {LIVE_MODELS.relative_to(ROOT)} + {LIVE_FEATURES.relative_to(ROOT)}")

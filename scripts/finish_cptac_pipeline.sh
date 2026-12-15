#!/usr/bin/env bash
# Finish the real-data setup: download the CPTAC lung H&E slides, encode every slide with Phikon
# (owkin/phikon, a pathology ViT-B trained on 40M H&E tiles), train the ABMIL slide models (tumour, subtype)
# and install them where the app reads them.
#
#   bash scripts/finish_cptac_pipeline.sh           # minimal: calibration + test slides (every sample the app shows)
#   bash scripts/finish_cptac_pipeline.sh all       # every slide (also the remaining train slides, ~54 GB more)
#
# Resumable: rerun at any time; finished slides and features are skipped.
# Detached + low priority, so it survives closing the terminal and leaves the app responsive:
#   setsid nohup nice -n 19 bash scripts/finish_cptac_pipeline.sh > data/real/cptac/pipeline.log 2>&1 < /dev/null &
#
# Logs: data/real/cptac/pipeline.log (overview), data/real/cptac/download.log,
#       data/real/features_cptac_encode.log, models/train_cptac_histology.log
# When it prints "finished", restart the app (bash scripts/run_app.sh).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
ENC=hf:owkin/phikon
log() { echo "$(date '+%F %H:%M') $*"; }
SCOPE="${1:-minimal}"
SPLITS=(--splits calibration test); [ "$SCOPE" = "all" ] && SPLITS=()

# First run: the live folders still hold the old ResNet50 models, so Phikon goes to side folders and is
# swapped in at the end. Once Phikon is live, later runs encode and train in place.
if [ -f models/histology_cptac/encoder.json ]; then
  FEAT=data/real/features_cptac; OUT=models/histology_cptac; INSTALL=0
else
  FEAT=data/real/features_cptac_phikon; OUT=models/histology_cptac_phikon; INSTALL=1
fi

download() {
  # small batches + long cap: on a slow link big batches never finished inside a 40-min cap,
  # and s5cmd drops partial files when it is killed
  for attempt in $(seq 1 200); do
    if timeout 5400 $PY -u scripts/download_cptac_slides.py --batch 2 "${SPLITS[@]}" > data/real/cptac/download.log 2>&1; then
      log "download complete"; return 0
    fi
    log "download attempt $attempt stopped; retrying"
    ps -eo pid,comm | awk '$2 ~ /^s5cmd$/ {print $1}' | xargs -r kill 2>/dev/null
    sleep 30
  done
  return 1
}

encode() {
  $PY -u scripts/encode_cptac_slides.py --encoder $ENC --features $FEAT 2>&1 | grep --line-buffered -v -i warn >> data/real/features_cptac_encode.log
}

log "1/3 download slides ($SCOPE), encoding new ones with Phikon as they arrive"
download &
DL=$!
while kill -0 $DL 2>/dev/null; do
  encode
  sleep 120
done
wait $DL || { log "download failed repeatedly; rerun this script"; exit 1; }

log "2/3 final encode pass"
encode
tail -n 1 data/real/features_cptac_encode.log

log "3/3 train slide models"
$PY -u scripts/train_cptac_histology.py --encoder $ENC --features $FEAT --out $OUT > models/train_cptac_histology.log 2>&1
grep -E "TRAINED|skipped|not yet" models/train_cptac_histology.log
if [ $INSTALL = 1 ]; then
  $PY scripts/install_histology_models.py || { log "install failed"; exit 1; }
fi
log "finished: restart the app"

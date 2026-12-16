#!/usr/bin/env bash
# Build the release assets that scripts/fetch_models.py downloads, then upload them to a GitHub release.
#
#   bash scripts/package_release_assets.sh                 # build into dist/
#   bash scripts/package_release_assets.sh v1.0.0 upload   # build, then create/replace that release
#
# Keep the asset names in step with ASSETS in scripts/fetch_models.py.
set -euo pipefail
cd "$(dirname "$0")/.."
TAG="${1:-v1.0.0}"
DIST=dist
mkdir -p "$DIST"

pack () {                      # pack <asset-name> <paths...>
  local out="$DIST/$1"; shift
  local missing=0
  for p in "$@"; do [ -e "$p" ] || { echo "  missing: $p" >&2; missing=1; }; done
  [ "$missing" = 1 ] && { echo "skipping $out (sources missing)" >&2; return 0; }
  tar czf "$out" "$@"
  echo "  $(du -h "$out" | cut -f1)  $out"
}

echo "Packing release assets for $TAG"
pack network-models.tar.gz   models/network/kernel_weights.pkl models/network/reference.pkl
pack histology-models.tar.gz models/histology_cptac/tumour/abmil.pt models/histology_cptac/tumour/abmil.json \
                             models/histology_cptac/subtype/abmil.pt models/histology_cptac/subtype/abmil.json \
                             models/histology_cptac/encoder.json
pack cptac-derived.tar.gz    data/real/cptac/proteomics_gene_log2.pkl data/real/cptac/clinical.csv \
                             data/real/cptac/samples.csv data/real/cptac/slides_selected.csv
pack tile-features.tar.gz    data/real/features_cptac

if [ "${2:-}" = "upload" ]; then
  command -v gh >/dev/null || { echo "gh CLI not found: install it or upload the dist/ files by hand" >&2; exit 1; }
  echo "Uploading to release $TAG"
  gh release view "$TAG" >/dev/null 2>&1 || gh release create "$TAG" --title "$TAG" \
    --notes "Model weights and CPTAC-derived data for HyperOnco Lung. Fetch with: python scripts/fetch_models.py"
  gh release upload "$TAG" "$DIST"/*.tar.gz --clobber
  echo "Done."
else
  echo
  echo "Built in $DIST/. To publish:  bash scripts/package_release_assets.sh $TAG upload"
fi

#!/usr/bin/env bash
set -euo pipefail
POULTRY_FEATURES=${1:?Pass a prepared feature cache}
POULTRY_MAIN_CONFIG=${2:-configs/experiments/main.json}
python -m poultry sweep --config "$POULTRY_MAIN_CONFIG" --features "$POULTRY_FEATURES" --output runs/main --execute
python -m poultry sweep --config configs/experiments/context.json --features "$POULTRY_FEATURES" --output runs/context --execute
python -m poultry sweep --config configs/experiments/reset.json --features "$POULTRY_FEATURES" --output runs/reset --execute
python -m poultry sweep --config configs/experiments/cache_windows.json --features "$POULTRY_FEATURES" --output runs/cache_windows --execute
python -m poultry sweep --config configs/experiments/occlusion.json --features "$POULTRY_FEATURES" --output runs/occlusion --execute
for POULTRY_TABLE in main context reset cache_windows occlusion; do
  python -m poultry report --root "runs/$POULTRY_TABLE" --output "artifacts/paper/$POULTRY_TABLE" --plots
done

#!/usr/bin/env bash
set -euo pipefail

# Evaluate each validation-selected best checkpoint on the official test split.
POULTRY_PROJECT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$POULTRY_PROJECT"

for POULTRY_MODEL in frame tcn transformer mamba2 gated_delta; do
  POULTRY_BACKEND_ARGS=()
  case "$POULTRY_MODEL" in
    mamba2) POULTRY_BACKEND_ARGS=(--backend mamba_ssm) ;;
    gated_delta) POULTRY_BACKEND_ARGS=(--backend fla) ;;
  esac

  "$POULTRY_PROJECT/.venv/bin/python" -m poultry evaluate \
    --features "$POULTRY_PROJECT/data/research_features_local_fp32" \
    --checkpoint "$POULTRY_PROJECT/runs/manual/$POULTRY_MODEL/fit/best.pt" \
    --output "$POULTRY_PROJECT/runs/manual/$POULTRY_MODEL/test" \
    --split test --device cuda --chunk-size 256 \
    "${POULTRY_BACKEND_ARGS[@]}"
done

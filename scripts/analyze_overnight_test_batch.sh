#!/usr/bin/env bash
set -euo pipefail

POULTRY_PROJECT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$POULTRY_PROJECT"

if (( $# == 0 )); then
  echo "Usage: scripts/analyze_overnight_test_batch.sh --all | FINALIST_NAME [FINALIST_NAME ...]" >&2
  exit 2
fi

if [[ $1 == --all ]]; then
  if (( $# != 1 )); then
    echo "--all cannot be combined with explicit model names" >&2
    exit 2
  fi
  POULTRY_SELECTION=(--all)
else
  POULTRY_SELECTION=(--names "$@")
fi

POULTRY_SWEEP_ROOT=${POULTRY_SWEEP_ROOT:-runs/overnight_capacity}
POULTRY_TEST_OUTPUT=${POULTRY_TEST_OUTPUT:-$POULTRY_SWEEP_ROOT/posttrain_test_batch}
POULTRY_DEVICE=${POULTRY_DEVICE:-cuda}
POULTRY_CHUNK_SIZE=${POULTRY_CHUNK_SIZE:-256}
POULTRY_EVAL_BATCH_SIZE=${POULTRY_EVAL_BATCH_SIZE:-128}

exec "$POULTRY_PROJECT/.venv/bin/python" -u scripts/analyze_overnight_test_batch.py \
  --final-test \
  --root "$POULTRY_SWEEP_ROOT" \
  --output "$POULTRY_TEST_OUTPUT" \
  --device "$POULTRY_DEVICE" \
  --chunk-size "$POULTRY_CHUNK_SIZE" \
  --eval-batch-size "$POULTRY_EVAL_BATCH_SIZE" \
  "${POULTRY_SELECTION[@]}"

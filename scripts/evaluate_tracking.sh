#!/usr/bin/env bash
set -euo pipefail
TRACK_EVAL_REPO=${1:?Pass the local TrackEval checkout}
TRACKING_ROOT=${2:?Pass the tracking export root}
POULTRY_UV=${POULTRY_UV:-$(command -v uv || true)}
if [[ -z "$POULTRY_UV" && -x .tools/uv ]]; then POULTRY_UV=.tools/uv; fi
export UV_CACHE_DIR=${UV_CACHE_DIR:-$PWD/.tools/uv-cache}
"$POULTRY_UV" run --no-project --python "${POULTRY_TRACKING_PYTHON:-.venv-tracking/bin/python}" \
  scripts/run_trackeval.py --repo "$TRACK_EVAL_REPO" \
  --gt "$TRACKING_ROOT/gt" --trackers "$TRACKING_ROOT/trackers" \
  --seqmap "$TRACKING_ROOT/seqmap.txt" --workers 1

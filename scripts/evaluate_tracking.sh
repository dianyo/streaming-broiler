#!/usr/bin/env bash
set -euo pipefail
TRACK_EVAL_REPO=${1:?Pass the local TrackEval checkout}
TRACKING_ROOT=${2:?Pass the tracking export root}
python "$TRACK_EVAL_REPO/scripts/run_mot_challenge.py" \
  --GT_FOLDER "$TRACKING_ROOT/gt" --TRACKERS_FOLDER "$TRACKING_ROOT/trackers" \
  --BENCHMARK BROILER --SPLIT_TO_EVAL test --SEQMAP_FILE "$TRACKING_ROOT/seqmap.txt" \
  --METRICS HOTA CLEAR Identity --CLASSES_TO_EVAL pedestrian --USE_PARALLEL False

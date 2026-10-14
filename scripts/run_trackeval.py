#!/usr/bin/env python3
"""Typed TrackEval adapter; avoids upstream CLI list parsing for None-default paths."""

import argparse
import os
import sys
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--trackers", type=Path, required=True)
    parser.add_argument("--seqmap", type=Path, required=True)
    parser.add_argument("--output-folder", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--tracker-subfolder", default="data")
    parser.add_argument("--skip-split-folder", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        parser.error("--workers must be between 1 and 4")
    sys.path.insert(0, str(args.repo.resolve()))
    import trackeval

    settings = trackeval.Evaluator.get_default_eval_config()
    settings.update(USE_PARALLEL=args.workers > 1, NUM_PARALLEL_CORES=args.workers,
                    PRINT_CONFIG=False, TIME_PROGRESS=False, DISPLAY_LESS_PROGRESS=True,
                    PRINT_ONLY_COMBINED=True, PLOT_CURVES=False)
    dataset = trackeval.datasets.MotChallenge2DBox({
        "GT_FOLDER": str(args.gt), "TRACKERS_FOLDER": str(args.trackers),
        "SEQMAP_FILE": str(args.seqmap), "BENCHMARK": "BROILER", "SPLIT_TO_EVAL": "test",
        "TRACKERS_TO_EVAL": ["bytetrack", "ocsort"], "CLASSES_TO_EVAL": ["pedestrian"],
        "PRINT_CONFIG": False, "TRACKER_SUB_FOLDER": args.tracker_subfolder,
        "SKIP_SPLIT_FOL": args.skip_split_folder,
        "OUTPUT_FOLDER": str(args.output_folder) if args.output_folder else None,
    })
    evaluator = trackeval.Evaluator(settings)
    evaluator.evaluate([dataset], [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(),
                                   trackeval.metrics.Identity()])


if __name__ == "__main__":
    main()

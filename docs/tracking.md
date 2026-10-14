# Independent native-FPS tracking experiment

Behavior segmentation uses released identities. This experiment measures association separately: both trackers consume identical immutable detection CSVs, with one update per native frame including empty frames. Default detections are valid GT boxes scored 1. This is an **oracle association diagnostic**, not a detector benchmark or the behavior test selection.

## Pinned sources and isolated environment

The acquired [ByteTrack](https://github.com/ifzhang/ByteTrack), [OC-SORT](https://github.com/noahcao/OC_SORT), and [TrackEval](https://github.com/JonathonLuiten/TrackEval) checkouts are pinned to:

| Source | Commit |
| --- | --- |
| ByteTrack | d1bf0191adff59bc8fcfeaa0b33d3d1642552a99 |
| OC-SORT | 8462e7e729a93ccd3bd995c0a79a890336cb3a0b |
| TrackEval | 12c8791b303e0a0b50f753af204249e622d0281a |

Use the existing acquisition helper with `--revision EXACT_COMMIT --execute` and fresh destinations under `third_party/`. Resolved revisions are recorded beside each checkout.

```bash
export UV_CACHE_DIR="$PWD/.tools/uv-cache"
export UV_PYTHON_INSTALL_DIR="$PWD/.tools/python"
bash scripts/setup_tracking.sh
```

The executed isolated environment uses uv-managed Python **3.10.22** with `Python.h`, NumPy **1.23.5**, and CPU Torch **2.0.1+cpu**. Primary cu130 training remains separate. The older NumPy aliases used by these upstream sources require their pinned numerical environment. Freeze, header information, and setup log are in `artifacts/environment/tracking*`.

ByteTrack's untouched association sources load through a `yolox` namespace, bypassing its top-level detector initializer. No torchvision, detector checkpoint, detector training code, or GPU workload is needed. OC-SORT uses its unmodified association modules. Each worker caps BLAS/OpenMP/Torch at one CPU thread, and the driver allows at most four workers.

## Full-release export and annotation policy

```bash
.tools/uv run --no-sync poultry tracking-export \
  --raw-root data/remote/full_raw/big-broiler --output data/remote/tracking
```

Actual video dimensions, FPS, and frame counts determine bounds. Source frames convert from the declared base (default zero) to MOT's one-based convention without content shifts. Before-start and past-EOF annotations are excluded with original frame/CSV-line evidence. All rows for ambiguous duplicate `(frame, track)` keys are excluded rather than choosing one box. Invalid normalized boxes are excluded and counted.

The complete export contains **102 videos, 990,085 frames at 25 FPS, and 6,660,298 valid GT boxes**. It excludes 336 before-start rows, 154 past-EOF rows, 9,594 invalid-box rows, and 34 rows belonging to duplicate keys. All released videos are included, including videos excluded from the separate behavior protocol.

`tracking_manifest.json` records source video/annotation, GT, and detection SHA256 hashes and the frame policy. `exclusions/<video>.jsonl` and `excluded_annotations.jsonl` retain bounds/duplicate evidence; `export_status.json` reports progress. Python API `resume=True` verifies completed exports and repairs changed generated files. `out_of_video_policy="error"` provides strict bounds rejection.

For a real fixed detector, pass `--detections-root` containing per-video absolute-pixel CSVs with `frame,x1,y1,x2,y2,score`. The adapter checks scores/coordinates and rejects detection mutation. Report detector quality and compute separately. The full driver below explicitly requires the oracle source.

## Execute and inspect results

```bash
.tools/uv run --no-project --python .venv-tracking/bin/python \
  scripts/run_tracking_experiments.py --export data/remote/tracking \
  --output runs/tracking --workers 4
```

The driver executes all 204 video/tracker jobs, then TrackEval HOTA, CLEAR, and Identity metrics. `configs/tracking.json` supplies unchanged thresholds; no dataset-specific tuning is claimed. Class ID 1 / TrackEval's `pedestrian` name is only the MOTChallenge schema convention; the subjects remain broilers.

The completed full-release diagnostic produced these combined results. All 204 result-file hashes were verified after evaluation.

| Tracker | HOTA (%) | IDF1 (%) | MOTA (%) | Identity switches | Association loop FPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| ByteTrack | 90.107 | 85.947 | 99.890 | 1,944 | 807.5 |
| OC-SORT | 91.234 | 86.472 | 99.712 | 1,855 | 643.1 |

OC-SORT has higher identity-sensitive scores and fewer identity switches; ByteTrack has higher MOTA and measured association throughput. These are oracle-box association results with untuned defaults, not detector or Jetson results. The exact combined and per-video TrackEval tables are retained under each tracker folder.

Plans, live `status.json`, events, exact TrackEval command, and per-video logs are retained. MOT results live under `runs/tracking/trackers/BROILER-test/{bytetrack,ocsort}/data`. Per-result metadata contains upstream commit, config, detection/metadata/result hashes, frame count, association seconds/FPS, and thread cap. Completed results are reused only after hash/config verification; partial temporary outputs are regenerated.

After evaluation, `runs/tracking/research_proof.json` contains combined HOTA/IDF1/MOTA and other metrics, evaluator summary/table hashes, every video result's provenance, source/exclusion counts, the environment freeze hash, source snapshot, and limitations. HOTA/IDF1/MOTA are percentages; detection/identity count fields remain counts. Aggregate association FPS is processed native frames divided by association seconds. This loop includes tracker updates, MOT output writing, and throttled progress snapshots; it excludes imports, input loading, detector compute, and evaluator time. It is CPU throughput, not Jetson timing. Per-video association times survive verified resume; final-session wall time is labeled separately.

TrackEval runs through `scripts/run_trackeval.py` with typed Python API configuration. This avoids the pinned upstream CLI parser turning a `None`-default path, such as its sequence map, into a list; upstream evaluator and metric sources remain unchanged.

Single-tracker `poultry tracking-run` remains available; without `--execute` it writes a plan. `scripts/evaluate_tracking.sh` supports the original co-located data/results layout. The full driver uses separate data/results roots and saves its exact evaluator command.

MambaMOT is not mandatory and has no placeholder result: no verified public implementation was acquired. Detector performance, learned motion training, and Jetson tracking timing remain separate experiments.

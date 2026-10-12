# Separate fixed-detection tracking experiments

The behavior benchmark uses released tracks. Tracking experiments measure association independently, with identical per-video detection files for each tracker. No MambaMOT implementation is claimed; no mandatory dependency or failing placeholder is introduced for it.

On the remote VM, acquire pinned sources and create the older CPU environment:

```bash
python scripts/download_assets.py bytetrack --destination third_party/ByteTrack --execute
python scripts/download_assets.py ocsort --destination third_party/OC_SORT --execute
python scripts/download_assets.py trackeval --destination third_party/TrackEval --execute
bash scripts/setup_tracking.sh
```

Use `--revision EXACT_COMMIT` when promoting these runs to a reproducible benchmark. Resolved revisions are recorded. TrackEval is executed in the tracker environment with its pinned numerical dependencies.

Export native-FPS GT and detections using the main environment:

```bash
python -m poultry tracking-export --raw-root data/raw/big-broiler --output data/tracking
```

Default detections are the valid released GT boxes with score=1. This is an **oracle association diagnostic**, not an end-to-end detector/tracker baseline. It tests identity association when localization is provided and is explicitly labelled in the manifest. For real fixed detector outputs, pass `--detections-root YOUR_DETECTION_DIRECTORY`. Every file must be `VIDEO_STEM.csv` with `frame,x1,y1,x2,y2,score`: MOT **one-based frame numbers**, absolute native pixel xyxy coordinates, finite scores in [0,1]. Upstream annotations default to zero-based native frames; override `--frame-index-base` only after checking the release.

Each canonical detection CSV has a checksum; mutation is rejected before a tracker runs. Native image dimensions/FPS/length are probed from the actual video. Missing detections still trigger one update for every native frame. All valid GT tracks are exported; this tracking benchmark does not reuse the behavior track-level test selection. Define independent tracker train/test video sets if later training a learned motion model.

Materialize/run each adapter:

```bash
python -m poultry tracking-run --export data/tracking --tracker bytetrack \
  --repo third_party/ByteTrack --python .venv-tracking/bin/python --execute
python -m poultry tracking-run --export data/tracking --tracker ocsort \
  --repo third_party/OC_SORT --python .venv-tracking/bin/python --execute
```

Removing `--execute` just writes the command plan. `configs/tracking.json` controls thresholds and age buffers. The adapter writes MOT results plus upstream commit, fixed-detection SHA256 and measured processing time. Detection compute is excluded. Do not claim detector quality from association-only FPS or GT detections.

Evaluate HOTA, Identity/IDF1 and CLEAR/MOTA:

```bash
source .venv-tracking/bin/activate
bash scripts/evaluate_tracking.sh third_party/TrackEval data/tracking
```

The MOTChallenge adapter uses class ID 1 and TrackEval's `pedestrian` class name solely to fit that evaluator's schema; these annotations and trackers still describe broilers. Results live under `data/tracking/trackers/BROILER-test/{bytetrack,ocsort}`. External upstream execution remains a VM validation step. Local generated-data tests cover coordinate conversion, frame alignment, export structure and immutable detection metadata.

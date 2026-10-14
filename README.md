# Streaming broiler behavior experiments

Implementation of [the project plan](streaming_broiler_behavior_project_plan.txt). The primary task is **causal temporal action segmentation of provided individual-bird tracks**. Tracking is a separate fixed-detection experiment. Jetson work follows model selection.

![System overview](docs/system_overview.svg)

## Manual training: one model, one seed

Use `scripts/train_model.py` to choose one of `frame`, `tcn`, `transformer`, `mamba2`, or `gated_delta` with a batch size you control. Seed is fixed to 0. The entrypoint runs one experiment at a time and holds a workspace lock; explicit `--model all` queues the five models sequentially.

```bash
.venv/bin/python scripts/train_model.py --model mamba2 --batch-size 16
```

Both stdout and stderr are written to `runs/manual/mamba2/train.log` and displayed in the console, so no `2>&1` or additional log redirect is needed. TensorBoard events are under `artifacts/training/tensorboard/`. Resume this run with `--resume --batch-size 32` to change the batch size while keeping its checkpoint and completed-epoch history. See [the manual training guide](docs/training.md) for all model choices, viewer setup, output paths and checkpoint behavior. This workflow replaces the previous automatic multi-seed execution; full experiments remain stopped until the user runs the entrypoint.

## Current GPU research execution

**The previous automatic research run is stopped at the user's request.** The complete release and full shared FP32 DINOv2 feature cache are verified and saved. CUDA, dataset alignment, validation-only pilot and full-release oracle tracking checkpoints are complete. Primary training started and saved six first-epoch checkpoints (Frame/TCN, seeds 0/1/2); no full training experiment or primary test evaluation finished. The new manual entrypoint above supports complete-sequence minibatches and checkpoint resume with a user-selected batch size. See [the historical stopped handoff](docs/checkpoints.md) and `artifacts/research/STOPPED_HANDOFF.json` for the previous run's exact state.

The VM uses `uv`, Python 3.12.15 and Torch 2.14.1+cu130. Pinned Mamba-2/FLA kernels have passed output, final-state, input/parameter/initial-state gradient and streaming parity gates. Both tracking adapters run in an isolated CPU environment. Full-release fixed-detection tracking uses oracle ground-truth boxes; its scores are association diagnostics.

Live monitoring is stopped; its TensorBoard events are retained. After restarting the monitoring server, connect privately from your local machine:

```bash
ssh -N -L 6006:127.0.0.1:6006 root@86.38.238.51
```

Open `http://localhost:6006`. Feature progress, training objective/CE, validation metrics, gradient norms, throughput and sampled GPU utilization/memory/power are retained under `artifacts/research/tensorboard`. Each training run also has an atomic `fit/status.json` and lifecycle event log. Restart monitoring with `.venv/bin/python scripts/serve_training.py --logdir artifacts/research/tensorboard --host 127.0.0.1 --port 6006`.

**Jetson is TODO, explicitly deferred by the user.** Desktop A100 results cannot substitute for on-device correctness, latency, RAM, long-stream stability or power/energy. The final GPU report is generated with `scripts/write_research_report.py`; optional extensions are listed separately from the frozen core protocol.

## Start with checkpoints

The ranked [GPU checkpoint workflow](docs/checkpoints.md) records completed CUDA, annotation/crop and validation-only pilot gates. The user subsequently authorized the complete [frozen GPU research workflow](docs/research_execution.md), including recurrent sweeps, controls, multiple seeds and tracking. Jetson remains deferred.

`configs/experiments/pilot.json` caps training at ten epochs and three models. Pilot preparation preserves the full-release label schema and official assignments while excluding test sequences. Small-pilot results are exploratory; they cannot establish a full-dataset architecture ranking.

## Implemented

- Big Broiler release CSV ingestion, contiguous tracks, deterministic sampling, canonical split import, video/session group splits, filtering logs, frozen label schema and dataset audit.
- Local-weight DINOv3, DINOv2 and MobileNetV3 crop encoders; shared float32 feature caches with source/weight/preprocessing fingerprints. Inference never downloads weights or code.
- Frame MLP sanity baseline, causal residual TCN, causal RoPE Transformer with bounded/full KV cache, single-group Mamba-2 SSD and Gated DeltaNet.
- Stateful training with truncated gradients, optional posture auxiliary head, CE/weighted CE/focal loss, validation selection, resumable checkpoints and three-seed experiment specifications.
- Frame accuracy, full-taxonomy/present-class macro-F1, edit score, segmental F1@10/25/50, transition/boundary delays, occlusion/recovery and training-frequency long-tail analysis.
- Streaming/context/reset experiments, parameter matching, per-sequence probabilities, CSV paper tables and optional publication plots.
- Temporal-head and full encoder/head profiling, per-bird state management, measured Jetson power integration and desktop/device prediction comparison.
- ByteTrack/OC-SORT adapters, native-FPS MOT export and TrackEval commands. MambaMOT is optional and is not executed: no verified public repository was found.

## Local validation (no installation or downloads)

Use the existing Python with Torch and NumPy:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 scripts/smoke_cpu.py --output artifacts/my_cpu_smoke
PYTHONPATH=src python3 -m poultry doctor
```

The smoke generates tiny annotation/feature fixtures and trains all five families on **CPU**. Its accuracy/timing outputs are diagnostic fixtures, not research results. Choose a fresh output directory. The full local smoke completed on Python 3.13 / Torch 2.11.0 / NumPy 2.2.1; no local dependencies, datasets or weights were downloaded. Real encoders, CUDA scans, external trackers and Jetson hardware still require validation on the target VM/device.

## Remote VM setup

Run these steps **on Linux on the remote machine**. The checkpoint target is **Torch 2.14.1 / torchvision 0.29.1 / CUDA 13.0**, using `uv`. The setup uses the existing Python when its development headers are present; otherwise uv installs a project-local Python 3.12 with headers for Torch's eager Triton kernels. Inspect `nvidia-smi` first. The setup refuses to overwrite an existing environment.

```bash
POULTRY_TORCH_INDEX=https://download.pytorch.org/whl/cu130 bash scripts/setup_remote.sh
source .venv/bin/activate
python -m poultry doctor
```

These versions have published [Torch CUDA 13.0 wheels](https://download.pytorch.org/whl/cu130/torch/) and [matching torchvision wheels](https://download.pytorch.org/whl/cu130/torchvision/). The cu130 stack passed all five reference-family GPU smoke checks on this VM's A100 40 GB, driver 580.178.04. Optional Mamba/FLA scan packages remain a later validation gate; see [environment notes](docs/environments.md).

Environment freezes and runtime provenance are saved under `artifacts/environment/`. Later installs constrain the installed Torch/CUDA/Triton versions, including wheel suffixes, to avoid silently replacing the selected stack. If you change the stack, preserve its exact freeze alongside the experiment artifacts. `uv.lock` can be tracked when a VM-specific uv project lock is established; no lock was fabricated locally.

Recommended initial VM: **one L40S 48 GB, 16 vCPU, 64 GB RAM and 500 GB SSD**, running Linux with `uv`. RTX 5090 32 GB and RTX 4090 24 GB are alternatives for the current frozen-feature experiments. See [GPU sizing](docs/gpu_vm.md) for the reasoning, tradeoffs and remote validation sequence.

Optional Docker uses your explicitly chosen NGC image and preserves its Torch/torchvision pair:

```bash
docker build --build-arg BASE_IMAGE=YOUR_COMPATIBLE_NGC_IMAGE \
  --build-arg SOURCE_COMMIT="$(git rev-parse HEAD)" -f environments/Dockerfile -t poultry .
docker run --gpus all --rm -it -v "$PWD/data:/workspace/Poultry/data" \
  -v "$PWD/artifacts:/workspace/Poultry/artifacts" -v "$PWD/runs:/workspace/Poultry/runs" \
  poultry bash
```

See [environment notes](docs/environments.md) for isolated kernels and legacy trackers. Choose the NGC tag against the actual VM driver; the container does not use the standalone VM's Torch pins.

## Acquire assets remotely

The helper prints a plan by default. Only `--execute` downloads/clones. Pin `--revision` for source/model acquisition whenever possible; the resolved Git/model revision and dataset SHA256 are recorded. DINOv3 access may require accepting its model terms and authenticating with Hugging Face on the VM.

```bash
python scripts/download_assets.py dataset --destination data/raw --execute
python scripts/download_assets.py upstream --destination third_party/big-broiler-dataset --execute
python scripts/download_assets.py encoder --destination checkpoints/dinov3-small --execute
```

The labelled archive expands into `data/raw/big-broiler/`. Verify this layout before preparation. The archive and extracted data require at least 75 GiB free. A publisher checksum can be supplied through `--sha256`; absent that, the recorded SHA256 is a local content fingerprint, not independent authenticity verification.

## Prepare and audit

```bash
python -m poultry prepare --raw-root data/raw/big-broiler --output data/prepared \
  --official-splits third_party/big-broiler-dataset/preprocessing
python -m poultry audit --data data/prepared --output artifacts/dataset --plots
python -m poultry doctor --data data/prepared --checksums
```

Review `label_schema.json`, `filtering_report.json` and the audit before training. Confirm annotation frame numbering against the official viewer; `configs/data.json` explicitly defaults to zero-based frame indices, 25 native FPS and 5 sampled FPS. Annotation gaps split sequences; invalid visible crops mask supervision while retaining the timestep; invalid Out_of_sight observations keep their label and use a zero feature. Full released categorical action strings are retained, including explicitly reported compound labels. Posture labels are kept separately. There is no automatic reduction to eight classes.

Canonical official track assignments are imported unchanged; the official Setup 1 / age <=22 exclusion and IAA video 092–101 exclusion are logged. The IAA clips reuse local IDs and cannot share the regular global-ID split namespace. Out-of-video annotation rows are dropped against hashed release video metadata, with per-video counts and unchanged retained indices. Our continuous tracks are not the upstream equal-sized CUT clips, so this is the **official split protocol**, not a claim to reproduce an unpublished benchmark's complete preprocessing/metrics. A separate stronger video split is available:

```bash
python -m poultry prepare --raw-root data/raw/big-broiler --output data/prepared_video \
  --protocol group
```

For session/bird grouping, supply `--groups-json` mapping every video stem to a known independent group. Video grouping does not by itself establish disjoint physical birds across recordings. Use separate caches/reports for each protocol. Reduced debugging labels use `--labels configs/labels_reduced.json`; audit their mapping before drawing conclusions.

## Extract common frozen features

```bash
python -m poultry extract --data data/prepared --encoder configs/encoders/dinov3.json \
  --weights checkpoints/dinov3-small --output data/features_dinov3 --device cuda
python -m poultry doctor --data data/features_dinov3 --checksums
```

The extractor decodes each video once, batches all selected bird crops, and writes aligned memory-mapped `.npy` features. Labels, timestamps and boxes remain separate `.npz` files. DINOv2 uses its encoder config and a separately downloaded local model folder. MobileNet uses a local complete timm classification checkpoint (`.pth` or `.safetensors`); the classifier is removed after strict loading. Fresh extraction refuses nonempty outputs. Explicit `--resume` requires the identical source/encoder/weights/batch/raw-root identity and verifies every committed video checksum before reuse. The full-release `scripts/extract_parallel.py` runs isolated video workers and verifies one merged shared cache. It can adopt checksum-committed videos from an interrupted serial run without guessing which files are complete.

## Train and reproduce tables/figures

One-model exploration:

```bash
python -m poultry train --features data/features_dinov3 --config configs/models/tcn.json \
  --output runs/exploratory_tcn --device cuda
python -m poultry evaluate --features data/features_dinov3 --checkpoint runs/exploratory_tcn/best.pt \
  --output runs/exploratory_tcn/test --device cuda
python -m poultry analyze --evaluation runs/exploratory_tcn/test --output runs/exploratory_tcn/analysis
```

Resume in the same run directory with `--resume runs/exploratory_tcn/last.pt`. Model, feature contract, split and training controls must match. Only epochs/patience/CPU thread settings may change. Main action-only CE is unchanged across families; `posture_auxiliary.json`/the auxiliary sweep is a separate controlled experiment.

Materialize an inspectable command plan without running a workload:

```bash
python -m poultry sweep --config configs/experiments/main.json \
  --features data/features_dinov3 --output artifacts/planned_main
```

For a small exploratory GPU sequence, add `--execute` with a fresh run directory, or use the legacy driver:

```bash
bash scripts/run_paper.sh data/features_dinov3
```

This smaller matrix runs three seeds, then context/reset/cache/occlusion analyses and tables/figures. The complete controlled research matrix uses `scripts/run_research.py` and verified receipts as described above. The reference recurrent scans prioritize correctness and can be slow for large datasets. For optimized exploratory training, install the optional kernels, pass their numerical parity gate, then use:

```bash
bash scripts/run_paper.sh data/features_dinov3 configs/experiments/main_cuda.json
```

Single-frame recurrent inference uses the same portable PyTorch recurrence for both training backends, explicitly labelled in profiling logs. Optimized kernel performance is not implied by a reference-step latency number.

Capacity matching uses the actual feature dimension/taxonomy:

```bash
python -m poultry match-capacity --features data/features_dinov3 --output configs/matched
python -m poultry sweep --config configs/experiments/capacity.json \
  --features data/features_dinov3 --output runs/capacity --execute
python -m poultry report --root runs/capacity --output artifacts/paper/capacity --plots
```

The matcher searches widths/depths within 5% of the Transformer parameter count; depth and TCN receptive field are reported. Weighted loss, posture auxiliary, recurrent size and sampling-rate configs are included. For 1/25 FPS, prepare/extract fresh caches with `configs/data_1fps.json`/`configs/data_25fps.json` and change the corresponding sweep sampling rate; reports reject mixing different feature contracts.

Read [experiment semantics](docs/experiments.md) before comparing context or reset results. Ground-truth-triggered occlusion resets are labelled **oracle analyses**, never production visibility detectors.

## Tracking and Jetson

Follow [tracking instructions](docs/tracking.md) for identical-detection ByteTrack/OC-SORT comparison and HOTA/IDF1/MOTA. Use [Jetson instructions](docs/jetson.md) after selecting trained models. These paths have local interface tests; upstream tracker execution, CUDA kernels, real pretrained encoders and on-device performance were not run locally.

## Repository and provenance

Code lives in `src/poultry/{data,preprocessing,feature_extraction,models,training,evaluation,deployment,tracking}`; configuration and operational scripts are separate. `data/`, weights, clones, runs and generated artifacts are ignored by Git. Never add dataset archives or weights to the repository. Run provenance records Git commit/dirty state, seeds, frozen schema, split/encoder fingerprints, hardware and library versions; predictions and measurement logs are retained on disk.

The configured origin is `git@github.com:dianyo/streaming-broiler.git`. See [research and baseline notes](docs/research.md) for sources, licenses and distinctions between related tasks. Optional encoder fine-tuning, transfer datasets, state PCA/UMAP and TensorRT conversion are later extensions rather than completed experiments.

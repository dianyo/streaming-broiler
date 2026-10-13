# Streaming broiler behavior experiments

Implementation of [the project plan](streaming_broiler_behavior_project_plan.txt). The primary task is **causal temporal action segmentation of provided individual-bird tracks**. Tracking is a separate fixed-detection experiment. Jetson work follows model selection.

![System overview](docs/system_overview.svg)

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

Run these steps **on Linux on the remote machine**. An installed Python 3.11 and `uv` are expected. The primary target is **Torch 2.14.1 / torchvision 0.29.1 / CUDA 13.2**. Prefer a VM driver at least 595.45.04 for this stack, including Triton JIT; inspect `nvidia-smi` first. The setup scripts deliberately do not run on the local macOS machine.

```bash
POULTRY_TORCH_INDEX=https://download.pytorch.org/whl/cu132 bash scripts/setup_remote.sh
source .venv/bin/activate
python -m poultry doctor
```

These versions have published [Torch CUDA 13.2 wheels](https://download.pytorch.org/whl/cu132/torch/) and [matching torchvision wheels](https://download.pytorch.org/whl/cu132/torchvision/); the [NVIDIA release notes](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-toolkit-release-notes/index.html) give the driver pairing. They replace the unvalidated older starting pins. If the provider supports only a CUDA 13.0 driver, select `https://download.pytorch.org/whl/cu130` with the same Torch/vision versions; see the driver details in [environment notes](docs/environments.md). GPU validation of either stack remains a remote step.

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

Canonical official track assignments are imported unchanged; the official Setup 1 / age <=22 exclusion is logged. Our continuous tracks are not the upstream equal-sized CUT clips, so this is the **official split protocol**, not a claim to reproduce an unpublished benchmark's complete preprocessing/metrics. A separate stronger video split is available:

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

The extractor decodes each video once, batches all selected bird crops, and writes aligned memory-mapped `.npy` features. Labels, timestamps and boxes remain separate `.npz` files. DINOv2 uses its encoder config and a separately downloaded local model folder. MobileNet uses a local complete timm classification checkpoint (`.pth` or `.safetensors`); the classifier is removed after strict loading. Each cache is immutable; interrupted extraction requires a fresh output directory. This avoids mixing incompatible partial caches.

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

On the GPU VM, add `--execute` with a fresh run directory, or run the full sequence:

```bash
bash scripts/run_paper.sh data/features_dinov3
```

This runs three seeds, then context/reset/cache/occlusion analyses and tables/figures. The reference recurrent scans prioritize correctness and can be slow for large datasets. For optimized training, install the optional kernels, pass their numerical parity gate, then use:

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

There is no Git remote configured. Add your chosen origin and push the local `main` branch when ready, then clone/pull it on the VM. See [research and baseline notes](docs/research.md) for sources, licenses and distinctions between related tasks. Optional encoder fine-tuning, transfer datasets, state PCA/UMAP and TensorRT conversion are later extensions rather than completed experiments.

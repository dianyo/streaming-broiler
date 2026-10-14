# GPU checkpoints

The stopped state below is historical. The user subsequently requested manual single-seed training: [the new entrypoint](training.md) now supports true complete-sequence batches, seed 0, sequential execution, text/TensorBoard logs and explicit checkpoint resume with a changed batch size. Batch sizes are controlled by the user. The old frozen research manifest and multi-seed commands remain historical; changing the trainer invalidates their original source contract. No full experiment was started as part of creating the entrypoint.

## Stopped at the user's request

All task-owned training, scheduling and monitoring processes are stopped; GPU compute memory is released. The full dataset, full FP32 feature cache, tracking results and source/environment snapshots are saved. The exact machine-readable handoff is `artifacts/research/STOPPED_HANDOFF.json`.

Primary training did begin, but **0 of 69 complete training experiments finished**. Frame and TCN each saved their first epoch for seeds 0/1/2: six `best.pt`/`last.pt` model-and-optimizer checkpoint pairs under `runs/research/main/{frame,tcn}/seed{0,1,2}/fit`. Ten other started runs stopped before their first durable epoch checkpoint; only their logs/telemetry remain. The remaining 53 runs never started. The final-test gate was never opened and no primary held-out test predictions exist.

At cancellation, the user requested **one training experiment at a time, using batches within that experiment**. The trainer then required batch size 1 and the research driver permitted parallel workers; minibatching and revised orchestration were unfinished. Those facts describe the saved handoff, not the subsequent manual entrypoint above. Do not resume the old 16-worker command.

Remaining experimental work is the full training/ablation matrix, held-out context/reset/cache/occlusion evaluations, final streaming/decoded measurements, actual qualitative error inspection, the researcher report and the trained deployment bundle. Supporting scripts exist; these final results do not. Jetson remains deferred TODO.

Work is ranked by how much it helps decide whether the project should continue or pivot. The first three checkpoints are complete. The user subsequently authorized completion of the full GPU research protocol, researcher report and live observability; continue through the [frozen research workflow](research_execution.md). Jetson measurements are explicitly deferred as TODO. Keep each completed checkpoint inspectable rather than treating the original `run_paper.sh` as a completion certificate.

| Rank | Checkpoint | Evidence and decision |
| --- | --- | --- |
| 1 | Working CUDA stack and streaming correctness | Require all five reference families to pass whole/chunk/step/state parity, finite gradients, bf16 training and fp32 checkpoint inference. |
| 2 | Real dataset usability and shared features | Verify frame bounds, crop alignment, full taxonomy, class support, and official split namespace before training. Repair preprocessing if this fails. |
| 3 | Bounded frame/TCN/Transformer pilot | Seed 0, complete train/validation tracks, frozen common features, at most ten epochs. Review validation macro-F1, segmental scores and per-class failures. A small negative result calls for broader data/label inspection before a pivot. |
| 4 | Recurrent value and memory evidence | After the data/baseline gate: recurrent models, retained-state kernel parity, short context/reset comparisons and measured streaming scaling. |
| 5 | Confirmatory experiments and deployment | Capacity matching, three seeds, broader context/occlusion analyses, then Jetson. Tracking and optional encoder/FPS sweeps follow a specific research need. |

## Current machine and completed checks

The VM has one A100-SXM4 40 GB, driver 580.178.04, CUDA toolkit 13.0.88, and a mounted 500 GB NFS volume at `/mnt/SFS-uvwDb2nD`. Data live through `data/remote`; `checkpoints` and `runs` also point into the volume. The uv environment is project-local, using Python 3.12.15, Torch 2.14.1+cu130 and torchvision 0.29.1+cu130. No Docker or system package installation was used.

Checkpoint 1 passed for frame, TCN, Transformer, Mamba-2 and Gated DeltaNet. These are tiny generated fixtures, not research accuracy or full-size performance measurements. The first attempt exposed missing Python headers in system Python; the working environment uses uv-managed Python. The failed attempt is retained separately.

- Runtime and freeze: `artifacts/environment/doctor.json` and `primary.freeze.txt`.
- Passed diagnostics: `artifacts/checkpoints/00_gpu_smoke_headers/SMOKE_ONLY.json`.
- Test output: `artifacts/checkpoints/unit_tests.log`.

All 50 tests passed at the initial checkpoint; subsequent GPU research integrations add further correctness checks. The full annotation audit covers 84 eligible videos, 2,033 usable tracks, 4,476 sequences and 996,293 sampled observations. It logs 449 out-of-video rows, 1,848 invalid crops and 27,738 ignored targets. Median contiguous sequence length is 10.4 seconds; the 95th percentile is 298.2 seconds. Out_of_sight contributes 6.8% of supervised observations. The largest/smallest nonzero class-count ratio is about 6,152:1, so per-class support matters.

## Expanded GPU checkpoints

1. **Passed: optimized recurrence correctness.** Pinned Mamba/FLA kernels preserve the primary cu130 stack. Checks cover BF16 outputs, carried final state, parameter/input/initial-state gradients, AMP-to-FP32 inference and optimized FP32 chunk-to-portable-step parity. Exact reset/oracle acceleration passed 71 GPU cases with identical TAS reports.
2. **Passed: encoder numerical policy.** BF16 extraction in batches of 192 failed live singleton probability parity at the fixed 0.001 tolerance; the diagnostic caches are preserved and excluded from the final protocol. FP32 computation with both matmul and convolution TF32 disabled passed the same real-crop check: maximum feature difference 0.0000415, probability difference 0.00000116, identical decisions. The final cache uses `configs/encoders/dinov2_fp32.json` and `data/remote/features_research_dinov2_fp32`.
3. **Passed: complete shared feature cache.** All 84 eligible videos, 4,476 fragments and 996,293 observations are encoded and merged. Four isolated video workers verified source/feature SHA256, frame alignment, finite FP32 values and zero invalid-crop features. The complete receipt is `data/remote/features_research_dinov2_fp32/merged_receipt.json`; no primary training began before the encoder gate.
4. **Stopped: partial training and validation.** The core has 69 runs across three seeds, including main, capacity, recurrent sizes, weighted CE and posture controls. Six first-epoch checkpoints are saved; no complete training experiment finished. See the stopped handoff above before resuming. Semantic TensorBoard names identify suite/model/seed.
5. **Next: final held-out evaluation and quiet-GPU systems measurements.** All frozen training must finish before the final-test gate opens. Context, cache, reset and oracle interventions stay distinct; measured streaming/replay APIs process one current observation per call. Full-history Transformer scaling includes 100/1,000/10,000 observations.
6. **Passed: fixed-detection tracking.** Both trackers and TrackEval completed all 102 videos. See [tracking results](tracking.md); inputs are oracle boxes rather than learned detections.
7. **Next: decoded error review, researcher report and offline deployment package.** Require verified results, actual crop/context inspection and explicit limitations. Jetson correctness, latency, memory stability and power/energy remain TODO at the user's request. FPS/encoder/fine-tuning/transfer/state-visualization extensions remain separate optional work.

## Compute-cost checkpoint

Real-crop inference was measured at batches 192/384/768/1,024 before finishing extraction. All passed singleton probability/decision checks; throughput stayed between 1,038 and 1,052 crops/s while peak reserved memory per encoder rose from 1.80 to 8.98 GB. Bounded video decoding was the limiting stage: four workers with 16 FFmpeg threads achieved 328 native frames/s, versus 301 for eight workers with four threads and 233 for eight workers with two threads. These are tuning diagnostics, not isolated deployment measurements. Increasing memory occupancy had no demonstrated cost benefit, so completed clip checkpoints were preserved and the final two clips resumed unchanged. Evidence and caveats are in `artifacts/environment/extraction_cost_decision.json`. Independent training concurrency is measured separately before the full matrix; optimizer batching remains part of the scientific protocol.

## Pilot checkpoint result

The bounded pilot completed on shared DINOv2 features: one regular video, 12 training tracks, four validation tracks, 18 complete sequence fragments and 8,122 observations. Seed 0 uses the original model configurations, action-only CE, at most ten epochs and validation-based selection. No test predictions were made. This is a pipeline and learning diagnostic; it is neither capacity matched nor a full-dataset ranking.

| Model | Full-taxonomy macro-F1 | Present-class macro-F1 | Edit | Segment F1@50 |
| --- | ---: | ---: | ---: | ---: |
| Frame | 11.87 | 50.88 | 8.58 | 3.96 |
| TCN | 12.07 | 51.73 | 22.21 | 7.35 |
| Transformer | 11.35 | 48.66 | 4.77 | 3.52 |

Scores are percentages. Only seven of the frozen 30 classes occur in this pilot's validation data, so even perfect predictions would have full-taxonomy macro-F1 of 23.33. Frame and TCN trained for ten epochs; Transformer selected epoch 3 and stopped after six. Outputs include saved probabilities, per-class metrics, boundary/occlusion analysis and timelines under `runs/pilot/` and `artifacts/checkpoints/pilot_results/`.

TCN shows a useful segmentation signal, but absolute segment scores remain low. The dominant error is `Inactive` predicted as `Resting`: 430 frames for Frame, 456 for TCN and 457 for Transformer. Review those label semantics and representative videos, then expand to a broader, class-supported baseline pilot before the recurrent sweep. Preserve the existing taxonomy for the primary comparison until any harmonization is explicitly chosen and audited. This result does not justify abandoning temporal modeling or treating recurrent superiority as established.

## Data gate

The full archive is about 31 GiB compressed. The complete release is now downloaded and extracted at `data/remote/full_raw/big-broiler`: all 102 videos, 102 annotation CSVs and the release manifest. Acquisition used `scripts/download_dataset.py` with eight bounded workers, matching ETags, resumable SHA256-verified chunks, assembled archive SHA256 and ZIP CRC verification during extraction. The annotation content matches the release used in the checkpoint audit. Verification is saved in `artifacts/checkpoints/full_dataset_verified.json`; progress is `complete` under `data/remote/full_raw/.big-broiler_v1.parts/progress.json`. The log is `artifacts/checkpoints/full_dataset_download_parallel.log`. Four concurrent requests measured 41.68 MiB/s versus 11.61 MiB/s sequential. Downloaded chunk payloads were removed after successful extraction; the stopped sequential prefix is preserved.

`scripts/download_pilot.py` acquires selected ZIP members for quick diagnostics. Both helpers plan without downloading unless `--execute` is supplied. The first partial acquisition includes every annotation CSV and three small IAA videos; regular video 004 was acquired separately for the official-split pilot. Selected-file hashes and exact acquisition metadata live beside the raw data. Complete raw videos can be used with the existing annotation preparation by passing `extract --raw-root data/remote/full_raw/big-broiler`; the completed pilot cache remains unchanged.

The initial real-data check found issues that synthetic fixtures did not expose:

1. Regular video 004 has annotations beginning at frame -14. Bounds now come from the hashed release `dataset_manifest.csv`; the configured filter removes invalid pre-video/post-video rows, logs every removal and preserves retained indices. Video 004's 6,703-frame/25-FPS metadata and decoded first/middle/last frames were verified; `artifacts/checkpoints/video_alignment.png` contains crop evidence.
2. Regular videos 000–091 use globally unique IDs 0–3559. The ten IAA videos 092–101 reuse local IDs starting at zero and must be excluded from the official track-ID protocol. After the official young-Setup-1 exclusion, the regular ID set exactly matches the canonical 2,054 IDs: 1,554 train, 241 validation and 259 test. IAA diagnostics require a separate group protocol.
3. DINOv3 weights are gated and unavailable to this VM. The pilot uses public DINOv2-small weights at revision `ed25f3a31f01632728cabb09d1542f84ab7b0056`. Any later DINOv3 comparison needs its own feature cache and retrained heads.

Preparation with `--annotations-only` validates and audits labels before acquiring every video; it does not establish decoded crop alignment. Decoded video and real encoder checks are a separate part of checkpoint 2.

## Reproduce the bounded sequence

Run from the repository root with the existing `.venv`; the setup script is only for a fresh environment. GPU commands need access to the actual device.

```bash
source .venv/bin/activate
export PATH="$PWD/.tools:$PATH"
python scripts/smoke_gpu.py --output artifacts/checkpoints/new_gpu_smoke

python scripts/download_pilot.py --destination data/remote/raw --annotations
# Add --execute only for assets that have not already been acquired.

python -m poultry prepare --annotations-only \
  --raw-root data/remote/raw/big-broiler --output data/remote/prepared_annotations \
  --official-splits third_party/big-broiler-dataset/preprocessing
python -m poultry audit --data data/remote/prepared_annotations \
  --output artifacts/checkpoints/dataset --plots

python scripts/prepare_pilot.py --source data/remote/prepared_annotations \
  --output data/remote/prepared_pilot --videos 004_1_26_2688_044_0_01
python -m poultry extract --data data/remote/prepared_pilot \
  --encoder configs/encoders/dinov2.json --weights checkpoints/dinov2-small \
  --output data/remote/features_pilot_dinov2 --device cuda
python -m poultry doctor --data data/remote/features_pilot_dinov2 --checksums

python -m poultry sweep --config configs/experiments/pilot.json \
  --features data/remote/features_pilot_dinov2 --output runs/pilot_plan
# Inspect the plan, then use a fresh output and --execute for the bounded pilot.
```

Pilot selection copies the full-release taxonomy unchanged and retains complete fragments of selected tracks. It excludes test rows, preserves canonical assignments, records its parent hashes and regenerates feature fingerprints through extraction. The sweep now supports `evaluation_split`; the pilot explicitly uses validation, while final experiment specifications retain their test default.

The pilot's small class support limits its ranking claim. The authorized expanded protocol preserves the taxonomy and uses the complete eligible dataset to resolve that uncertainty. Numerical/data gates precede training; completed experiments and researcher conclusions remain tied to the frozen configurations and measured evidence.

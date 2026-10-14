# Frozen GPU research execution

The full GPU driver is `scripts/run_research.py`, using `configs/experiments/research_core.json`. It preserves the default 50-epoch budget and patience 10. Representative complete-sequence training and validation timing should be measured before freezing the final protocol; exploratory decisions use validation only. A frozen run rejects later source/configuration changes instead of mixing implementations in one table.

The protocol runs **69 training configurations** across seeds 0, 1, 2:

| Suite | Models | Training runs |
| --- | --- | ---: |
| Main | Original frame, TCN, Transformer, CUDA Mamba-2, CUDA Gated DeltaNet | 15 |
| Capacity control | Four temporal families within 5% of the original Transformer parameter count | 12 |
| Recurrent capacity | Both recurrent families at small and large sizes, original medium retained in main | 12 |
| Weighted cross-entropy | All five models | 15 |
| Posture auxiliary | All five models, action target unchanged | 15 |

All training uses the same complete feature cache, frozen full taxonomy, official split, optimizer controls and validation selection. Original TCN/Transformer widths stay in main; parameter matching is a separate control and may change depth/receptive field. Matched recurrent models retain their explicitly selected CUDA backend. Kernel parity runs for every distinct recurrent model configuration before training.

There are **237 full-test evaluations**: 69 trained checkpoints, 60 full-history/exact-context cells, 72 reset cells, 12 Transformer cache cells and 24 normal/oracle-occlusion cells. Every evaluation gets boundary, transition, long-tail and occlusion analysis. Context windows remain 2/8/30/60 seconds; exact rolling replay, periodic resets and cache truncation remain distinct protocols. Oracle occlusion resets are identified as ground-truth-dependent experiments. No frame/sequence truncation is used to make a cell appear complete.

The systems stage contains **111 real-feature benchmarks**: the 39 main/matched/size checkpoints at stream lengths 100/1,000/10,000, plus the 60 context and 12 cache cells. Full-history Transformer context benchmarks use all three stream lengths; finite-context and recurrent context/cache benchmarks use 1,000 steps. This produces 195 measurements across the 111 benchmark tasks. The normal Transformer retains its 300-step cache cap; the separate full-history curve demonstrates growing attention state. Timing includes the chosen streaming/replay API and retains its protocol label. Only recurrent exact-replay benchmarks select the trained native FP32 scan; they still process one current-frame update at a time and never batch future observations. All stream/cache/live timing retains the portable step path. Replay warmup covers all window-prefix shapes and records its separate cost. The decoded stage uses one predeclared test-containing video (default first sorted video stem) and seed 0 for each main model. It checks decoded-pipeline probabilities against all matching saved test sequences within tolerance 0.001. Video choice and seed never depend on test accuracy. Desktop A100 timing is labelled as such.

Jetson correctness, latency, RAM and measured power/energy are explicitly deferred. Separate 1/25 FPS extraction/model matrices, an alternative visual encoder and reduced-taxonomy auxiliary runs are declared stretch work. They require separate feature/split contracts and cannot silently replace the primary result.

## Freeze, execute and resume

After feature extraction and the validation-only protocol decision, freeze all commands and configurations:

```bash
uv run python scripts/run_research.py --freeze \
  --features data/research_features_local_fp32 \
  --data data/remote/prepared_annotations \
  --raw-root data/remote/full_raw/big-broiler \
  --encoder configs/encoders/dinov2_fp32.json \
  --weights checkpoints/dinov2-small \
  --output runs/research
```

The primary encoder contract uses FP32 with TF32 disabled. The earlier BF16 cache is diagnostic and cannot substitute for this contract. The canonical full cache is `data/remote/features_research_dinov2_fp32`; the frozen run reads the byte-identical local mirror `data/research_features_local_fp32`. Every one of its 8,955 files was SHA256 verified against the canonical cache; `artifacts/environment/research_feature_mirror.json` records the contract and copy proof. The bounded TRAIN-only probe reduced repeated `load_sequence` time, but its aggregate read-time projection is not a concurrent matrix wall-time claim. Raw video and preparation inputs remain on the mounted disk. Freeze reads the feature dimension and taxonomy to construct the capacity control, hashes the actual source (including uncommitted changes), records the feature manifest and resolved configurations, and freezes decoded-video inputs. It writes `research_manifest.json`, `frozen_configs/`, `commands.sh` and `status.json`. The shell file is for inspection; execute through the driver to retain receipts and resume behavior.

```bash
uv run python scripts/run_research.py --execute --output runs/research \
  --stages preflight main_train capacity_train capacity_sizes_train \
           weighted_loss_train posture_auxiliary_train
uv run python scripts/run_research.py --execute --output runs/research \
  --final-test
uv run python scripts/run_research.py --status --output runs/research
```

The final test gate opens only after every frozen training configuration has completed; `--final-test` records the operator's declaration that validation choices are final. An existing gate must still match the frozen contract and every verified training receipt before any work proceeds. A mismatch preserves the old gate and fails; an operator can archive it and explicitly revalidate before declaring a fresh gate. Test never selects checkpoints or stopping epochs. Stages can be run separately, but their dependencies must already be verified. `--max-tasks N` bounds one driver invocation, leaving the remaining scientific cells pending; it never shortens an individual experiment. `--workers N` permits independent training subprocesses to overlap (default 1); all evaluation, preflight, decoded processing and timing runs drain training first.

Each attempted command has its own log and timestamps in `status.json`. Successful tasks receive completion receipts containing input/dependency fingerprints, required output hashes and measured elapsed time. Merely finding a directory or `best.pt` never marks a run done. Corrupted/missing artifacts invalidate the cell and its downstream dependents. Nonzero exits and missing terminal outputs record failure and stop execution.

Interrupted training resumes `last.pt` in its original directory when both last/best checkpoints exist, or when the missing best checkpoint is recoverable because the last checkpoint has zero stale epochs. Trainer validation then checks the saved contract and selection history before repairing the selected checkpoint. Missing older selected weights cannot be recovered from a later stale checkpoint, so those outputs are quarantined and retrained. Partial evaluation/benchmark/analysis outputs are moved under `quarantine/` and rerun into fresh destinations. The next invocation verifies all feature/annotation file checksums before trusting receipts. One `execution.lock` prevents concurrent drivers. The scheduler terminates its own active subprocesses on failure and preserves attempt logs/checkpoints; after a force-killed driver, verify that its process and children have stopped before removing the stale lock.

Accuracy evaluation uses validated chunks/independent replay batches and exact reset-separated spans, including seeded random and oracle reset boundaries. Replay combined with oracle resets retains the explicit original step path. These accuracy accelerations never change the systems API being timed.

Training writes `fit/status.json`, TensorBoard events and measured epoch/validation durations. Frozen TensorBoard run names are `suite/model/seedN`; the central logging directory still comes from `POULTRY_TENSORBOARD_DIR`. Task logs preserve console output; `status.json` records the absolute log path. Status distinguishes verified completed cells from pending cells even when partial outputs exist.

## Runtime budgeting

The maximum default training workload is 69 × 50 = **3,450 complete epochs**, with patience-based early stopping. Estimate remaining training time by summing measured train-plus-validation epoch durations for each family/size/loss, multiplied by its remaining epoch budget and seeds. Weighted loss and posture are measured independently; do not assume the original baseline's stopping epoch or speed applies to them.

Exact rolling replay is the potentially dominant inference cost. At 5 FPS the windows contain 10/40/150/300 observations. Ignoring shorter track starts, the four exact windows across four families and three seeds require about **6,000 replayed feature observations per test frame**. GPU batching can reduce elapsed time but does not remove this workload. Measure complete representative tracks for each window, then extrapolate by total test frames and sequence lengths. Full-history Transformer timing also needs a long-track measurement because cache cost grows with history. Report measured durations and completion counts; an unfinished cell remains unfinished in the researcher report.

Reports under `reports/{suite}` are generated only after their corresponding evaluation, analysis and benchmark dependencies are complete. Keep the full manifest, all receipts, resolved configs, logs, environment freeze and measured timing records with the paper artifacts.

After the main final evaluations, `scripts/review_error_cases.py --root runs/research --features data/research_features_local_fp32 --raw-root data/remote/full_raw/big-broiler --output artifacts/research/error_review` prepares bounded deterministic native-frame/crop evidence with all five seed-0 timelines. Its manifest records explicit empty categories and pending manual verification for visual explanations. Inspect the real evidence sheets and record their checksummed case IDs in researcher notes before rendering a final report; these posthoc cases never tune models.

`scripts/profile_operations.py --root runs/research --output artifacts/research/operations` counts supported CPU matmul arithmetic plus otherwise uncounted Conv1d arithmetic for each main seed-0 head after 100/1,000 observations, with an additional full-history Transformer condition. It uses the same cyclic real-feature pool as timing benchmarks and emits checksummed JSON/CSV. These counts are explicitly partial: normalization, nonlinear functions, elementwise state updates, memory I/O and other unsupported operators are omitted. The script makes no CPU-speed or GPU-hardware FLOP claim and does not alter published timing measurements.

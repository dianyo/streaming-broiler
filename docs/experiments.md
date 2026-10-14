# Experimental protocol

## Labels, filtering and splits

`actions_ground` is the main prediction target. The full mode discovers and freezes all released categorical action values from the release, with comma/semicolon order canonicalized and the explicit Out_of_sight aliases applied. A compound target is a reported categorical combination, not an arbitrarily selected first action. `compound_policy=error` can reject such values; `ignore` is an explicit alternative requiring a new dataset audit. Missing targets receive `-100`, not Other. Posture labels have their own schema/head and never overwrite action labels.

The main CE taxonomy is frozen before training. Full-taxonomy macro-F1 includes absent classes as zero; present-class macro-F1 is also reported. Imbalance weights and frequent/medium/rare groups use **training counts only**. Fixed long-tail thresholds default to <1,000 / 1,000–9,999 / >=10,000 sampled training frames; change them in an analysis config if appropriate, then use it consistently.

Track keys include the video stem and track ID. Native annotation gaps create separate sequences and force a reset. Missing labels or invalid visible crops preserve the timestep and mask the loss/metrics. Bad boxes, truncation, short runs, unassigned official IDs and Setup 1 age exclusions are counted. No rare class is silently dropped. Per-video reports count track instances, not verified unique physical animals.

Official splits are compared separately from group-held-out splits. The importer preserves the canonical global-ID assignment and verifies disjoint ID lists. It explicitly excludes IAA videos 092–101, whose local IDs overlap regular global IDs, plus the official young-Setup-1 exclusion. Bounds from the hashed release video manifest remove negative and past-EOF annotation rows under the configured `drop` policy; retained frame indices are never shifted. Per-video filtering counts are saved. A group protocol uses a seeded allocation of independent videos/sessions; actual group assignments are saved. All fragments of a track remain in one split.

## Models and training

For exploratory pivot decisions, use `configs/experiments/pilot.json`, whose `evaluation_split` is `val`. Sweep specifications default to `test` for final reporting; set the split explicitly for exploratory work. The pilot contains only frame/TCN/Transformer, seed 0, at most ten epochs and no long streaming benchmarks. See [the checkpoint workflow](checkpoints.md) for the data gate and stopping criteria.

The frame MLP measures how much temporal modeling adds. The TCN is a causal residual dilated conv network, not a claim to reproduce the full multi-stage MS-TCN training recipe. The Transformer uses causal, optionally banded attention and RoPE, with a real per-layer K/V cache. Mamba-2 uses selective dt/B/C, scalar A per head, short depthwise conv and single-group SSD. Gated DeltaNet uses normalized Q/K, gated matrix-state corrections, short conv and a gated output. Shared residual/feedforward blocks and classification heads make architecture choices explicit.

Reference scans are original PyTorch implementations of the published recurrences. Optional Mamba/FLA kernels replace the scan while sharing the same weights. They require a remote output/gradient parity check; no silent CUDA fallback is allowed for multi-frame optimized training. One-frame inference always uses the portable recurrence, recorded as `pytorch_reference_step`.

Training visits complete sequences, carrying state between chunks and detaching gradients at chunk boundaries. A single optimizer update occurs after all chunks of a sequence, so the model weights do not change underneath retained state. Loss is normalized per sequence; class counts and epoch logs also report frame-normalized CE. This is batch-size-one stateful TBPTT, not arbitrary shuffled frame/window training. Chunk length is the gradient horizon and does not force a state reset. Validation uses one-frame inference and selects the best checkpoint; test labels never select epochs, thresholds, class weights or configurations.

The reference Transformer defaults to 300 cached observations (60s at 5 FPS). Cached intermediate representations can contain earlier context through previous layers. Main recurrent state propagates throughout each contiguous sequence. The configured optimization controls are shared; parameter matching is a separate required sweep, since equal hidden width does not imply equal parameter count.

## Context and reset experiments

| Mode | Operation | Interpretation |
| --- | --- | --- |
| `stream` | One new observation updates retained state/cache | True streaming |
| `stream` + `transformer_full_history` | Remove the Transformer cache cap | Full-history cached-attention ablation |
| `cached_window` | Limit each Transformer layer's retained K/V | Bounded direct attention history; deeper cached representations may contain older information |
| `periodic_reset` | Clear temporal state every K observations | Memory-value ablation; history since reset ranges from 0 to K-1 |
| `random_reset` | Seeded Bernoulli state resets | Reset robustness |
| `replay_window` | Recompute the last K raw features from fresh state at every step | Exact feature-history restriction with explicit reprocessing cost |

Exact replay is used for cross-family 2/8/30/60s input-history comparisons. Full-history inference is separate. Periodic resets are never presented as exact rolling windows. Context sweeps evaluate inference protocols on a fixed trained checkpoint, not independently retrained context-specific models; label this distinction in the paper. Cache truncation and the TCN's architectural receptive field also differ. Measurements retain these mode labels, and plots keep the curves separate.

## Metrics and interpretation

Edit scores average over sequences (and over their labelled runs when ignored gaps exist). Segmental F1 aggregates one-to-one TP/FP/FN counts across independent sequences. Ignored spans never collapse time or glue segments. Out_of_sight is included as a behavior class in the primary benchmark.

Boundary matches are one-to-one within a fixed tolerance (default 1s). Both direction-agnostic boundary F1 and behavior-pair-aware F1 are reported. Early/late delay summaries use matched boundaries only; missed boundaries are explicitly counted rather than discarded as perfect zero-delay events.

Occlusion buckets default to <2s, 2–8s and >=8s. Analysis reports two seconds before, the first two seconds after, and 2–8 seconds after reappearance. Recovery requires one second of consecutive correct visible predictions within ten seconds; unmatched events are censored. End-of-track occlusions are flagged as lacking a visible reappearance. Ground-truth-triggered reset-after-long-occlusion is an oracle experiment, not an inference-time feature.

Automatic failure inventory flags occlusion, short segments, rare classes and invalid crops. Visually similar behaviors, background crowding and annotation ambiguity remain manual review items. Publication timelines need human inspection against the raw video.

## Tables and figures

`poultry report --root RUN_ROOT --output REPORT_ROOT --plots` aggregates one feature/split contract at a time, rejects duplicate seeds in a comparison cell, and reports sample standard deviation (ddof=1) for >=2 seeds. A single seed has std=0 and its sample count is explicit.

- Table 1: `poultry audit ... --plots` followed by reporting a root containing that audit, or use `dataset_statistics.json` directly.
- Table 2/5: main/capacity/weighted-loss quality and per-class CSV files.
- Table 3: synchronized temporal-head scaling measurements.
- Table 4: only measurements explicitly labelled `jetson-orin-nano`; desktop timing is not relabelled as Jetson results.
- Context/reset figures: reports under the corresponding sweep roots.
- Occlusion/recovery and error timelines: generated from saved predictions, with censored events retained in analysis JSON.

The complete frozen GPU driver is `scripts/run_research.py`; follow [research execution](research_execution.md) for its 69 training runs, validation selection, final-test gate and verified receipts. `scripts/run_paper.sh` is a legacy exploratory driver with a smaller matrix. Start with exploratory runs and Gate 1/2 before committing GPU time to the full matrix. `docs/system_overview.svg` provides the architecture figure. Model descriptions include parameter counts/state bytes; hardware FLOPs remain unmeasured when profiling cannot provide a defensible value. Power fields remain null until timestamped measured rail data have >=99% coverage.

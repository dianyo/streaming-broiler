# When Does Memory Help? A Causal Streaming Benchmark for Fine-Grained Broiler Behavior Segmentation

Use this as the working checklist alongside the larger project plan. The result so far does not establish that Mamba is better than the Transformer, so the next study should not be framed as proving a recurrent-model win. It asks where temporal memory helps, how that answer changes with model size and input interval, and which behaviors expose meaningful differences.

Keep the source feature cache, taxonomy, split protocol, optimizer policy, and validation selection consistent. Change only the declared architecture/size or temporal input interval. Use validation for architecture investigation and case discovery; touch the test split only after finalists and reporting rules are frozen.

## Six experiment groups, in order

| Order | Experiment | Purpose and checkpoint |
| --- | --- | --- |
| 1 | Train Frame, TCN, and Transformer | Establish whether temporal modeling improves over individual frames. If TCN/Transformer provide no meaningful improvement, investigate labels, sampling, and the frame-only ceiling before expanding training. |
| 2 | Train Mamba2 and Gated Delta | Complete the five-model comparison. Look for value in accuracy, temporal consistency, memory, or compute; recurrent models need not win every metric. |
| 3 | Model-size and memory-capacity sweep | Compare capacity-matched depth-8 TCN, Transformer, Mamba2, and Gated Delta models, then vary recurrent state size/head geometry at roughly fixed total capacity. Report parameter count and recurrent state bytes next to quality. |
| 4 | Temporal input-interval sweep | Train matched models with consecutive 5 FPS observations and with stride-2/stride-3 inputs. This tests gaps of 0.2/0.4/0.6 seconds between state updates. It is an input-interval experiment, not a context-window or state-reset experiment. |
| 5 | Qualitative comparison and error analysis | Compare aligned predictions on the same tracks; examine confusing/rare classes, boundaries, occlusion/reappearance, long-track stability, confidence, and representative successes/failures. Use saved predictions and decoded evidence. |
| 6 | Deferred systems benchmark | Streaming latency, throughput, memory, decoded-video timing, Jetson, and power are useful later but are not part of the present model/interval investigation. |

**What `--model all` covers:** sequential training and validation for Orders 1 and 2 using the original default configurations. The overnight sweep covers Orders 3 and 4. Neither workflow performs final test evaluation or Order 5 post-training investigation automatically. See the [manual training guide](/root/streaming-broiler/docs/training.md).

Select checkpoints using validation. Evaluate the selected checkpoints on test data after model/configuration decisions are fixed. Report accuracy, macro-F1, per-class F1, edit score, and segmental F1@10/25/50. Report mean and standard deviation for the three-seed core sweep; label the configured interval sweep as exploratory seed 0 unless it is later repeated with more seeds.

## GPU work outside training

| Work | Resource needs |
| --- | --- |
| Final test evaluation | GPU model inference; CPU metric aggregation. |
| Temporal input-interval study | Separate GPU training on the stride-1/2/3 temporal views, followed by aligned validation inference within each interval. |
| Post-training prediction export | GPU inference once per checkpoint; CPU aggregation and plots afterward. |
| Qualitative evidence | CPU video decoding after predictions have been saved; it does not rerun the image encoder. |
| New feature extraction | GPU only if we introduce another encoder or sampling rate. The current FP32 feature cache is already available. |

CPU work includes dataset statistics, metrics from saved predictions, error analysis, contact sheets, timelines, plots, and report writing. Validation already runs inside training, but the post-training pass saves per-sequence probabilities needed for detailed analysis.

## Archive the paper evidence before shutting down the instance

`scripts/archive_paper_bundle.py` creates a Zip64 archive containing all current `runs/` and `artifacts/` content, including trained temporal checkpoints, saved predictions, analysis tables, figures, logs, TensorBoard events, frozen plans and receipts. It also includes the source, configurations, documentation and feature-contract metadata needed to interpret the results. The script discovers files when it is run, so outputs created after today are included automatically. Its manifest lists declared research and post-training outputs that still have not been generated.

First inspect the expected size and missing outputs without writing an archive:

```bash
.venv/bin/python scripts/archive_paper_bundle.py \
  --output /path/on/persistent-storage/streaming-broiler-paper.zip \
  --dry-run
```

Create the archive only after training/evaluation processes have stopped, then verify every saved SHA256 and the ZIP CRC before deleting the instance:

```bash
.venv/bin/python scripts/archive_paper_bundle.py \
  --output /path/on/persistent-storage/streaming-broiler-paper.zip
.venv/bin/python scripts/archive_paper_bundle.py \
  --verify /path/on/persistent-storage/streaming-broiler-paper.zip
```

The full feature cache, raw dataset and external DINO encoder weights are deliberately not dereferenced by default; their internal symlinks are preserved. Add `--include-features` if future inference must work without the current feature-cache mount, `--include-raw-data` if decoded qualitative evidence must be regenerated without the dataset mount, and `--include-encoder-weights` if feature extraction must also be reproducible offline. These flags can make the archive much larger. Model checkpoints and prediction files below `runs/` are always included.

There is no reset ablation in this study. Every model carries its normal causal state from the beginning to the end of each contiguous track and resets only at a true sequence boundary.

## Interpreting the interval sweep

The source cache is sampled at 5 FPS, so consecutive observations are 0.2 seconds apart. The temporal views change the gap between inputs:

| Temporal stride | Interval | Phase streams |
| --- | --- | --- |
| 1 | 0.2 s | `(x1, x2, x3, ...)` |
| 2 | 0.4 s | `(x1, x3, x5, ...)` and `(x2, x4, x6, ...)` |
| 3 | 0.6 s | Three corresponding phase streams |

All phase offsets are retained, so the validation summary still covers every labelled observation. The model experiences a larger interval inside each state stream, but this design is not a lower-compute deployment claim: pooling all offsets processes the same total number of observations. Compare interval results only against controls from the same sweep, and retain the launcher's declared batch-size and TBPTT adjustments.

The existing `interval_sweep` in `configs/experiments/overnight_capacity.json` already declares exactly this experiment: strides 2 and 3, seed 0, and the four matched depth-8 TCN/Transformer/Mamba2-medium/Gated-Delta-medium models. No second interval configuration is needed. The launcher materializes run names such as `transformer_depth8_matched_stride2` and `transformer_depth8_matched_stride3`; the post-training analyzer discovers these from `sweep_plan.json` rather than duplicating the list in code.

## Five qualitative comparison tasks

Compared temporal models follow the **same provided bird tracks** and predict behavior. Keep track IDs, boxes, timestamps, class colors, evaluated sequences, feature view, and split identical within each visual panel. A stride-1 panel cannot be frame-aligned directly with a stride-2/3 phase view, so render each interval as its own comparison. ByteTrack versus OC-SORT remains a separate association study.

| Task | Visual output | Question it answers |
| --- | --- | --- |
| 1. Same-track comparison | Ground-truth and model rows on one aligned timeline, plus decoded full-frame/crop evidence. | How do the models differ on identical observations? |
| 2. Behavior transitions | Bounded windows before/after annotated changes with errors and transition delays marked. | Which models recognize transitions late, switch prematurely, or flicker between labels? |
| 3. Occlusion and reappearance | Aligned windows spanning Out_of_sight and visible recovery, with confidence retained in the saved evidence. | Does memory support recovery, or preserve an outdated prediction? |
| 4. Confusing and rare behaviors | Matched crops and timelines for frequent confusion pairs and available rare behaviors; retain every class probability. | Are errors associated with ambiguous appearance, scarce examples, or temporal modeling? |
| 5. Long-track stability | A bounded window sampled from a behavior segment lasting at least 30 seconds, with selected decoded frames. | Which models sustain recognition and avoid false transitions or confidence drift? |

### Selection and collection

Choose overview tracks using annotations/metadata before inspecting predictions. For architecture development, prefer validation tracks containing multiple behaviors, several transitions, and an occlusion. After finalists are frozen, apply the same declared selection rules to held-out test predictions; a video containing test tracks is not necessarily entirely held out.

Reuse this video's results wherever possible. If it lacks a required event or class, select a few additional tracks using explicit criteria. Apply the same case set to every model, include successes and failures, and record missing categories. Posthoc error inspection must not tune models using test results.

Save the underlying inference results, rather than only rendered videos:

- Video, sequence/track ID, frame index, and timestamp.
- Ground-truth label, label schema, and validity mask.
- Predicted label and all class probabilities for each model.
- Checkpoint identity, feature contract, temporal interval, and inference protocol.
- Selected clip ranges and the reason each case was included.

Run one normal streaming inference pass per model/size/interval checkpoint, then reuse those predictions for crops, timelines, confusion matrices, and evidence sheets on CPU. Reset state only at true sequence boundaries. Display each view's actual prediction timestamps and sample rate.

Use a small number of readable comparisons rather than placing every sweep run into one figure:

1. One matched-size, stride-1 panel containing TCN, Transformer, Mamba2, and Gated Delta.
2. One within-family panel for recurrent memory sizes if their validation scores differ meaningfully.
3. One panel per selected stride, again comparing matched architectures on aligned phase streams.

**First qualitative deliverable:** aligned timelines and decoded evidence sheets for the matched stride-1 models, including transition and confusion cases. Then extend to interval-sensitive cases, occlusion/reappearance, rare behaviors, and long-track stability.

## After-training investigation commands

Training history contains overall validation metrics, but it does not retain the probabilities and per-sequence evidence required for Order 5. Generate them after the sweep:

```bash
.venv/bin/python scripts/analyze_overnight_sweep.py \
  --root runs/overnight_capacity --split val --device cuda \
  --eval-batch-size 128
```

This evaluates every completed sweep checkpoint under its normal causal stream, then writes `runs.csv`, seed-aggregated `summary.csv`, `per_class.csv`, `transitions.csv`, `error_sequences.csv`, `occlusion_events.csv`, `occlusion_subsets.csv`, `long_tail.csv`, confusion matrices, and a quality comparison figure under `runs/overnight_capacity/posttrain_val/`. Existing results are reused only when their checkpoint, feature manifest, split, chunk size, device, analysis code, and frozen sweep plan still match.
If more sweep runs finish later, repeating the same validation command extends that output
monotonically. Completed inference is also reused when a prior invocation stopped during analysis.
`--eval-batch-size` stacks independent, length-sorted tracks while retaining separate causal
state for every track; it defaults to 128 for new outputs. `--chunk-size` independently controls
the number of temporal steps per track (default 256). Existing outputs retain their frozen
batch size when the argument is omitted. To change either dimension, choose a fresh `--output`.

Add a decoded qualitative comparison for the four matched stride-1 models:

```bash
.venv/bin/python scripts/analyze_overnight_sweep.py \
  --root runs/overnight_capacity --split val --device cuda \
  --qualitative tcn_depth8_matched transformer_depth8_matched \
    mamba2_depth8_state_medium gated_delta_depth8_state_medium \
  --qualitative-seed 0 --raw-root data/raw/big-broiler
```

The qualitative comparison requires 2–12 explicitly aligned variants. Compare stride-2 and stride-3 models in separate invocations/outputs because they use different temporal feature views. The reviewer deterministically selects bounded error windows and preserves masks, timestamps, all class probabilities, decoded-frame hashes, and the manual status of visual-cause hypotheses.

For example, the stride-2 comparison uses the generated `*_stride2` names and a separate output directory:

```bash
.venv/bin/python scripts/analyze_overnight_sweep.py \
  --root runs/overnight_capacity --output runs/overnight_capacity/posttrain_val_stride2 \
  --split val --device cuda --seeds 0 \
  --names tcn_depth8_matched_stride2 transformer_depth8_matched_stride2 \
    mamba2_depth8_state_medium_stride2 gated_delta_depth8_state_medium_stride2 \
  --qualitative tcn_depth8_matched_stride2 transformer_depth8_matched_stride2 \
    mamba2_depth8_state_medium_stride2 gated_delta_depth8_state_medium_stride2 \
  --raw-root data/raw/big-broiler
```

Only after model names are frozen, run final test inference with both an explicit finalist list and the acknowledgement flag:

```bash
.venv/bin/python scripts/analyze_overnight_sweep.py \
  --root runs/overnight_capacity --split test --final-test \
  --names FINALIST_NAME_1 FINALIST_NAME_2 --device cuda
```

To test a frozen finalist set incrementally while its seeds finish, use the batch wrapper:

```bash
scripts/analyze_overnight_test_batch.sh FINALIST_NAME_1 FINALIST_NAME_2
```

Use `scripts/analyze_overnight_test_batch.sh --all` to request every model in the frozen
sweep plan without copying the model list into the command.

It skips unfinished requested runs. Repeating the command reuses completed test analyses
and adds newly finished seeds. The requested set in `posttrain_test_batch/batch_plan.json`
may grow to include additional models from the already-frozen sweep, but models cannot be
removed or replaced and evaluation settings cannot change. Every expansion is recorded in
the batch plan. Verified per-run receipts are reused, so adding model names does not rerun
models that already have matching test inference and analysis.
Override `POULTRY_SWEEP_ROOT`, `POULTRY_TEST_OUTPUT`, `POULTRY_DEVICE`, or
`POULTRY_CHUNK_SIZE` when needed. `POULTRY_EVAL_BATCH_SIZE` controls how many independent
test tracks are stacked and defaults to 128.

## Useful static visualizations already available

These are earlier audit/pilot artifacts, not results from the current manual training runs.

| Existing file | What it shows |
| --- | --- |
| [Video/crop alignment](/root/streaming-broiler/artifacts/checkpoints/video_alignment.png) | Three sampled dataset frames with annotated boxes, track IDs, bird crops, and behavior labels. Useful for checking crop geometry; it is not a tracker comparison video. |
| [Pilot behavior comparison](/root/streaming-broiler/artifacts/checkpoints/pilot_results/error_timeline_2.png) | Aligned ground truth versus Frame, TCN, and Transformer predictions for one sequence. Other `error_timeline_*.png` files are in the same directory. |
| [Example label timelines](/root/streaming-broiler/artifacts/checkpoints/dataset/example_timelines.png) | Ground-truth behavior sequences and transitions. |
| [Class frequency](/root/streaming-broiler/artifacts/checkpoints/dataset/class_frequency.png) | Label imbalance and rare classes. |
| [Sequence lengths](/root/streaming-broiler/artifacts/checkpoints/dataset/sequence_length.png) | Available track duration/context. |
| [Behavior durations](/root/streaming-broiler/artifacts/checkpoints/dataset/behavior_duration.png) | Behavior-segment duration distribution. |

The [error-review script](/root/streaming-broiler/scripts/review_error_cases.py) produces full-frame contact sheets, bird crops, aligned ground-truth/model timelines, and machine-readable probability windows. It retains its strict frozen five-model test mode and also accepts an explicit comparison manifest generated by the new sweep analyzer.

Saved ByteTrack and OC-SORT MOT outputs exist under `/root/streaming-broiler/runs/tracking/trackers/BROILER-test/`. Their comparison uses ground-truth boxes as oracle detections. No integrated side-by-side tracker-video renderer or rendered tracking comparison video was found during inspection.

## Final deliverables and deferred work

Combine the completed experiments into a researcher report with quality/efficiency tables, qualitative figures, failure cases, and measured limitations. This is the final deliverable, rather than a seventh experiment group.

Weighted loss, posture supervision, alternative encoders, image-encoder fine-tuning, reset ablations, and context-window truncation are outside the present experiment. **Streaming systems benchmarking, Jetson deployment, and on-device latency, memory, and power measurements remain deferred.**

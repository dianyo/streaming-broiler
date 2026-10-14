# Jetson phase after model selection

**TODO — explicitly deferred by the user.** Complete the GPU comparison and deployment package first. On-device prediction parity, long-stream memory stability, latency/FPS, RAM and measured power/energy remain pending until an Orin Nano is available. Desktop A100 measurements must not be labelled as Jetson results.

Select trained checkpoints from the controlled VM experiments first. Jetson Orin Nano is the eventual target; no deployment performance has been measured yet. Use the JetPack-compatible NVIDIA Torch/torchvision build for that device rather than installing desktop CUDA wheels. Keep its Python/library freeze, JetPack version, power mode, clock policy and thermal conditions with the run. The main project stack and optimized training scans do not determine the Jetson runtime stack.

The temporal reference recurrence needs ordinary PyTorch ops, not Triton/Mamba compiled extensions. If the Jetson Torch version cannot satisfy the main package's declared >=2.7 dependency, run from `PYTHONPATH=src` in a device-specific environment after checking its APIs. This is an unverified compatibility path, not a guarantee for arbitrary old builds. Run the CPU/reference unit tests and fixed-sample prediction comparison on-device before throughput claims.

## Temporal-head-only scaling

Copy a selected checkpoint and its identical feature cache onto the device. Run each architecture in a separate process so the RSS high-water marks can be interpreted:

```bash
python -m poultry benchmark --checkpoint SELECTED_BEST.pt --features SAME_FEATURE_CACHE \
  --lengths 100 1000 10000 100000 --output runs/jetson/SELECTED_MODEL \
  --device cuda --backend reference --hardware-label jetson-orin-nano
```

The command synchronizes CUDA at every observation and reports mean/P50/P95 latency, throughput, true tensor-storage state size, GPU allocator peaks, process lifetime RSS and state memory over stream length. Inputs are resident feature vectors; decode/encoder are excluded. If `--features` is omitted, repeated generated inputs are explicitly marked synthetic efficiency inputs. Repeating a feature pool extends stream length for systems scaling without inventing task-accuracy results.

Use `--protocol` to compare bounded direct cache, full Transformer cache, periodic reset or exact replay. Keep the protocol labels in every table. A bounded Transformer cache also bounds its state; only full history should be described as growing with stream length.

## Full decode, encoder and head

```bash
python -m poultry infer-video --data SAME_PREPARED_DATA --raw-root BIG_BROILER_ROOT \
  --checkpoint SELECTED_BEST.pt --encoder configs/encoders/dinov3.json \
  --weights SAME_LOCAL_ENCODER_WEIGHTS --video-stem FIXED_TEST_VIDEO_STEM \
  --output runs/jetson/live_MODEL --device cuda --hardware-label jetson-orin-nano
```

The encoder config, weights, sampling rate and crop margin must match the training cache. One state is retained per active sequence; it is deleted at that sequence's true end. Predictions are written incrementally to CSV. The report separates encoder batch time, temporal-head time per bird, native decode time, sampled-video-frame time, bird observations/s and sampled video frames/s. Full elapsed time includes native decode and output I/O; detector/tracker compute is excluded because tracks are given. Do not confuse flock/video frame throughput with per-bird crop throughput.

MobileNet and DINOv2 have separate cache/checkpoint variants. Switching a trained DINOv3 classifier to MobileNet features is not a deployment optimization without retraining/distillation. Encoder fine-tuning, quantization, ONNX/TensorRT export and fused step kernels should follow stable model selection and numerical checks.

## Correctness and power

Generate a desktop reference from the same test sample and compare on-device predictions:

```bash
python -m poultry evaluate --features SAME_FEATURE_CACHE --checkpoint SELECTED_BEST.pt \
  --output runs/jetson/feature_predictions --backend reference --device cuda
python -m poultry compare-predictions --reference DESKTOP_EVALUATION_DIRECTORY \
  --candidate runs/jetson/feature_predictions --output artifacts/jetson_parity.json
```

The candidate can also be an `infer-video` directory. Aligned frame IDs, maximum probability error and label agreement are reported; tolerance failures return a nonzero exit code. For a chosen single live video, matching coverage is explicit rather than silently claiming the whole test set was checked.

If the device exposes total input rail `VDD_IN`, capture measured power while running a benchmark:

```bash
python scripts/record_power.py --output artifacts/power_MODEL.jsonl --rail VDD_IN -- \
  python -m poultry benchmark --checkpoint SELECTED_BEST.pt --lengths 10000 \
  --output runs/jetson/powered_MODEL --device cuda --backend reference \
  --hardware-label jetson-orin-nano
python -m poultry attach-power --profile runs/jetson/powered_MODEL \
  --samples artifacts/power_MODEL.jsonl
```

Power integrates timestamped instantaneous rail readings over the actual profiling interval. Inadequate coverage keeps summary power/energy null. If `VDD_IN` is absent, select and report a real available rail; a component rail cannot be relabelled as board power. Profile long enough to cover warm-up and enough power samples. Report energy per bird observation for the live path and per new temporal feature for head-only profiling.

Collect Jetson tables from labelled measurements using `poultry report`; `live_profile.json` provides the full-pipeline results separately. A real-time pass/fail is relative to the selected input FPS and the chosen unit (video frame versus bird observation). No hardware measurements or deployment claims are produced locally.

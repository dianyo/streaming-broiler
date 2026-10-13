# GPU VM sizing

Recommendation for the current experiment plan, researched 2026-10-13: **one full L40S 48 GB GPU, 16 vCPU, 64 GB RAM, 500 GB fast SSD**, on an x86-64 Ubuntu 24.04 VM with an installed Python 3.11, `uv` and a driver compatible with the selected CUDA wheel. Prefer persistent storage so the dataset, feature caches and checkpoints survive VM replacement. Use the modern stack in [environment notes](environments.md).

This is an engineering sizing recommendation from the implemented workload, not a measured peak-memory or training-time result. The current default extracts frozen DINOv3 ViT-S/16 crops at 224 pixels, in batches of 64, and caches 384-dimensional float32 features on disk. Temporal training then reads those features; it does not backpropagate through DINO. The base heads use hidden width 128, batch size one, chunks of 256 observations and detached recurrent state between chunks. This calls for a single capable GPU with bf16 support rather than a large distributed training VM.

| GPU | When to choose it |
| --- | --- |
| **L40S 48 GB** | Default for a conventional cloud VM. ECC memory and capacity leave room for larger encoders, concurrent independent runs or future fine-tuning. [NVIDIA specifications](https://www.nvidia.com/en-us/data-center/l40s/) |
| **RTX 5090 32 GB** | Strong alternative when its total rental cost is attractive. Blackwell makes a current Torch/CUDA/Triton stack particularly relevant; run the exact kernel parity gate on this GPU. [NVIDIA specifications](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090/) |
| **RTX 4090 24 GB** | Lower-capacity option I expect to cover the current ViT-S frozen-feature pipeline; confirm extraction/training peaks remotely. Choose it if the rental saving matters. [NVIDIA specifications](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/) |
| **H100 SXM 80 GB** | Consider for future large-backbone fine-tuning, larger batched jobs, or an unusually favorable rental. The present pipeline has no measured need for this capacity. H100 NVL has 94 GB per GPU, so verify the offered variant. [NVIDIA specifications](https://www.nvidia.com/en-us/data-center/h100/) |

These rows do not rank measured project throughput. Compare the provider's actual GPU allocation, CPU/RAM, persistent disk charges and rental price, then time representative extraction and training jobs. An H100's high advertised tensor throughput does not establish faster cost-effective execution of our batch-one pipeline. Streaming validation uses one-frame PyTorch calls, and crop decoding currently uses CPU OpenCV. In particular, the implementation does not exploit the GPU's hardware video decoder merely because the GPU has NVDEC.

Sixteen vCPU and 64 GB RAM are comfortable starting allocations for video decoding, preparation, file hashing, compilation and analysis; the current decoder processes one video at a time, so more cores alone do not guarantee faster extraction. Eight vCPU / 32 GB RAM can be a reduced-cost starting point with constrained build parallelism. The acquisition helper requires at least 75 GiB free for the labelled archive plus extraction. The 500 GB recommendation adds room for environments, weights, multiple encoder/FPS caches, runs and temporary build files; final capacity depends on the acquired assets and experiments actually retained.

Feature storage can be estimated before extraction: every million bird observations needs about **1.54 GB decimal** for one 384-dimensional float32 encoder cache, excluding labels and metadata. Switching from 5 to 25 sampled FPS multiplies the feature rows by about five for the same retained tracks. Do not hold the entire dataset in GPU memory; the feature files are memory-mapped.

Before booking a long run, use a short VM allocation to complete the following:

1. Run the environment setup, inspect `python -m poultry doctor`, and retain the exact freeze and driver/toolkit versions.
2. Install optional kernels and pass `python -m poultry check-kernels` on the chosen hardware.
3. Extract a small prepared subset; check alignment and cache integrity. Tune `extract --batch-size` from actual GPU memory use if necessary.
4. Train and validate one representative sequence/job for every model family before the full three-seed sweep. The training summary records peak allocated GPU memory.
5. Benchmark the trained temporal head and record the timing environment. Choose throughput and concurrency from these measurements.

The current sweep runs jobs sequentially; it does not launch distributed training. Multiple GPUs would need separately scheduled independent runs and therefore do not accelerate the existing sweep automatically. Persistent feature caches let later runs avoid repeating encoder extraction.

Jetson Orin Nano is a separate deployment measurement target after checkpoint selection. Its JetPack/NVIDIA Torch environment follows [the Jetson guide](jetson.md); desktop CUDA pins do not determine that device's runtime.

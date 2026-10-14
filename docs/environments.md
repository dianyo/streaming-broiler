# Environments

| Environment | Purpose | Policy |
| --- | --- | --- |
| Existing local Python | CPU correctness/synthetic fixtures | No installs or downloads performed |
| `.venv` on Linux | Data, frozen features, training, evaluation | `uv`, Torch 2.14.1 / vision 0.29.1, cu130 for the current VM |
| NGC Docker | Optional main pipeline | Caller selects image; its Torch/torchvision ABI pair is retained |
| `.venv-kernels` if needed | Mamba/FLA training kernels | Separate stack allowed; same core model/checkpoint format |
| `.venv-tracking` | Legacy ByteTrack/OC-SORT/TrackEval | Python 3.10, NumPy 1.23, CPU Torch; no detector training |
| Jetson JetPack environment | Stateful inference/profiling | Device-compatible NVIDIA Torch build; reference recurrence |

The broad project dependencies allow the portable APIs, while `primary.constraints.txt` pins the main VM target. PyTorch publishes **2.14.1** and torchvision **0.29.1** at [cu130](https://download.pytorch.org/whl/cu130/torch/) and [the matching vision index](https://download.pytorch.org/whl/cu130/torchvision/). The current VM uses CUDA 13.0, driver 580.178.04 and an A100-SXM4 40 GB. All five reference model families passed the synthetic GPU checkpoint on uv-managed Python 3.12.15. This establishes CUDA execution and reference streaming correctness, not Big Broiler accuracy or optional scan-kernel parity.

Torch 2.14 may invoke Triton during ordinary eager backward operations. This VM's system Python lacked `Python.h`, causing the first recurrent-gradient smoke to fail. `setup_remote.sh` now checks headers and uses a project-local uv-managed Python when necessary; no system package installation is required. The first environment is preserved as `.venv-system-without-headers`; the working stack is `.venv`. Exact versions and doctor output are under `artifacts/environment/`.

For a fresh Linux VM, prefer a driver **>=595.45.04** with cu132, or **>=580.65.06** with cu130. These are the corresponding GA toolkit driver versions in [NVIDIA's CUDA 13.2 release notes](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-toolkit-release-notes/index.html). CUDA 13.x minor compatibility can allow some binaries on earlier 580-series drivers; [PTX JIT has additional restrictions](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html), so the lower family minimum is not our Triton setup recommendation. Use a supported driver for the specific GPU and provider.

The CUDA version displayed by `nvidia-smi` describes driver capability; `torch.version.cuda` records the installed wheel runtime; `nvcc --version` identifies the optional development toolkit. These can differ. Ordinary Torch wheels provide their CUDA runtime dependencies; compiling Mamba's released extension additionally needs a compatible CUDA development toolkit and compiler. A recent driver and a newer Torch wheel do not automatically guarantee that every third-party extension builds.

The previous Torch 2.7.1 / cu126 choice was an unvalidated conservative starting point, not a measured compatibility requirement. It is no longer the main setup. Keep any necessary older baseline environment isolated rather than imposing its requirements on the main experiments. NGC Docker uses the image's Torch/torchvision ABI pair and now constrains those installed versions while adding dependencies. Do not apply the standalone VM constraints to an NGC development build.

For optimized training, install the released, pinned kernel packages after the main setup:

```bash
bash scripts/install_kernels.sh
```

The script installs [mamba-ssm 2.3.2.post1](https://pypi.org/project/mamba-ssm/2.3.2.post1/) and [fla-core 0.5.2](https://pypi.org/project/fla-core/0.5.2/) with its CUDA extra. The model stays **Mamba-2**; updating the library does not switch it to Mamba-3. Only FLA kernels are needed by our Gated DeltaNet adapter. This avoids an unspecified source commit and selects the backend dependencies explicitly, as required by [FLA's current packaging](https://github.com/fla-org/flash-linear-attention/blob/main/INSTALL.md).

`preserve_torch_stack.py` captures installed Torch, torchvision, Triton and NVIDIA package versions before either main dependencies or kernels are added. The CUDA wheel suffix and NGC build identifier are retained in these constraints. Kernel installs must satisfy this stack; they cannot silently upgrade/downgrade it. The environment is then frozen, and the script runs a forward/gradient parity check against the reference scans. Failure is a remote compatibility gate, not permission to skip correctness checks.

The pinned Mamba release still imports `selective_scan_cuda` during package initialization, although this project uses its Triton SSD scan. Its [release setup source](https://github.com/state-spaces/mamba/blob/v2.3.2.post1/setup.py) may fall back to compiling the extension if no wheel matches Torch/Python/CUDA/ABI. Install a matching development toolkit (13.2 for cu132 or 13.0 for cu130), a supported C++ compiler, and allow build RAM; do not assume behavior documented for unreleased `main` applies to this release. `MAX_JOBS=4 bash scripts/install_kernels.sh` limits build parallelism if necessary. Optional `causal-conv1d` and FlashAttention packages are not required by our adapters.

If a kernel release fails on the modern main stack, investigate/pin its compatible release in an isolated `.venv-kernels`, install the project and matching Torch there, and point `POULTRY_KERNEL_PYTHON` at that environment's Python. Keep its freeze with the run and pass parity before the optimized sweep. Use separate result directories and disclose any stack differences in comparisons.

Reference recurrent models have no Triton dependency and can run with the main environment. They are a correctness/deployment path; long-sequence reference training may be slow. Use `configs/experiments/main.json` for that path and `main_cuda.json` only after the kernel gate. CUDA one-frame measurements explicitly profile the PyTorch recurrent step, not an optimized fused decode kernel.

Legacy tracking setup:

```bash
bash scripts/setup_tracking.sh
```

Trackers import from separate pinned local checkouts; their detector dependencies/training code are not imported intentionally. The standalone adapter avoids importing the main package in the older Python environment. The GPU VM now has a validated isolated environment with uv-managed Python 3.10.22 and headers, NumPy 1.23.5 and Torch 2.0.1+cpu. Both upstream association adapters and the TrackEval public API passed real-release smoke checks. Exact revisions and environment freezes are under `artifacts/environment/tracking*`; full tracking measurements and their detection/result hashes are under `runs/tracking`. Ground-truth box inputs make this an oracle association diagnostic.

The Docker container sets Hugging Face offline flags by default. Acquire weights with the host helper before mounting them, or perform the explicit acquisition step in a separate remote environment. No training/inference code calls `torch.hub`, `requests` or a pretrained-model automatic downloader.

Environment freezes are generated, not hand-written from assumptions. Preserve `artifacts/environment/*.freeze.txt` and `doctor.json` with result artifacts. Run metadata separately records installed library versions and the source Git commit. Keep generated freezes/result manifests out of the source branch unless deliberately promoting a reviewed stack to a committed constraint/lock file.

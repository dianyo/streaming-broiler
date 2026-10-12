# Environments

| Environment | Purpose | Policy |
| --- | --- | --- |
| Existing local Python | CPU correctness/synthetic fixtures | No installs or downloads performed |
| `.venv` on Linux | Data, frozen features, training, evaluation | `uv`, initial constraints, explicit CUDA wheel index |
| NGC Docker | Optional main pipeline | Caller selects image; its Torch/torchvision ABI pair is retained |
| `.venv-kernels` if needed | Mamba/FLA training kernels | Separate stack allowed; same core model/checkpoint format |
| `.venv-tracking` | Legacy ByteTrack/OC-SORT/TrackEval | Python 3.10, NumPy 1.23, CPU Torch; no detector training |
| Jetson JetPack environment | Stateful inference/profiling | Device-compatible NVIDIA Torch build; reference recurrence |

The broad project dependencies describe supported API requirements, while `primary.constraints.txt` is a reproducible starting stack for the main remote environment. CUDA compatibility depends on GPU architecture, driver, wheel runtime and any extension build toolkit. No generic newest-NGC promise is made. Do not overwrite an NGC Torch installation with an unrelated torchvision wheel.

For optimized training, choose an exact FLA commit and record it:

```bash
POULTRY_FLA_REVISION=EXACT_COMMIT_SHA bash scripts/install_kernels.sh
```

The script installs Mamba 2.2.6.post3, FLA at that commit, freezes the environment, and runs a forward/gradient parity check against the reference scans. Choose a version-compatible FLA revision; the current upstream API used by the adapter is documented in the source. Failure is a remote compatibility gate, not permission to skip correctness checks. `nvcc`/a compatible CUDA toolkit may be needed for Mamba installation. If required, create an isolated `.venv-kernels`, install the project and matching Torch there, and point `POULTRY_KERNEL_PYTHON` at that environment's Python. Keep its freeze with the run.

Reference recurrent models have no Triton dependency and can run with the main environment. They are a correctness/deployment path; long-sequence reference training may be slow. Use `configs/experiments/main.json` for that path and `main_cuda.json` only after the kernel gate. CUDA one-frame measurements explicitly profile the PyTorch recurrent step, not an optimized fused decode kernel.

Legacy tracking setup:

```bash
bash scripts/setup_tracking.sh
```

Trackers import from separate pinned local checkouts; their detector dependencies/training code are not imported intentionally. The standalone adapter avoids importing the main package in the older Python environment. This setup has not been executed locally; optional upstream dependency/API changes may need adjustment on the VM.

The Docker container sets Hugging Face offline flags by default. Acquire weights with the host helper before mounting them, or perform the explicit acquisition step in a separate remote environment. No training/inference code calls `torch.hub`, `requests` or a pretrained-model automatic downloader.

Environment freezes are generated, not hand-written from assumptions. Preserve `artifacts/environment/*.freeze.txt` and `doctor.json` with result artifacts. Run metadata separately records installed library versions and the source Git commit. Keep generated freezes/result manifests out of the source branch unless deliberately promoting a reviewed stack to a committed constraint/lock file.

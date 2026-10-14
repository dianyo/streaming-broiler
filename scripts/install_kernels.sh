#!/usr/bin/env bash
set -euo pipefail
if [[ $(uname -s) != Linux ]]; then
  echo 'CUDA kernels are installed only on the remote Linux VM.' >&2
  exit 1
fi
POULTRY_KERNEL_PYTHON=${POULTRY_KERNEL_PYTHON:-.venv/bin/python}
POULTRY_UV=${POULTRY_UV:-uv}
if ! command -v "$POULTRY_UV" >/dev/null 2>&1 && [[ -x .tools/uv ]]; then
  POULTRY_UV=.tools/uv
fi
# The caller can point this at an isolated .venv-kernels with its own CUDA stack.
mkdir -p artifacts/environment
"$POULTRY_KERNEL_PYTHON" scripts/preserve_torch_stack.py --output artifacts/environment/kernel-stack.constraints.txt
"$POULTRY_UV" pip install --python "$POULTRY_KERNEL_PYTHON" -c artifacts/environment/kernel-stack.constraints.txt \
  'einops>=0.8,<1' 'packaging>=24,<27' 'ninja>=1.11,<2' 'setuptools>=68' 'wheel>=0.43,<1'
# The released Mamba package still imports selective_scan_cuda, even for SSD.
# A matching nvcc toolkit may be required if upstream has no matching binary.
# Torch 2.14 requires C++20, while the pinned Mamba setup hardcodes C++17.
# This compiler adapter changes only that host-compiler flag, retaining source/version pins.
export POULTRY_KERNEL_CXX=${POULTRY_KERNEL_CXX:-${CXX:-c++}}
export CXX="$PWD/scripts/kernel_cxx20.sh"
chmod +x "$CXX"
printf '%s\n' 'Host compiler: C++17 flags adapted to C++20 for Torch ATen compatibility.' \
  > artifacts/environment/kernel-build-adapter.txt
"$POULTRY_UV" pip install --python "$POULTRY_KERNEL_PYTHON" --no-build-isolation \
  -c artifacts/environment/kernel-stack.constraints.txt -r environments/kernels.requirements.txt
"$POULTRY_UV" pip freeze --python "$POULTRY_KERNEL_PYTHON" > artifacts/environment/kernels.freeze.txt
"$POULTRY_KERNEL_PYTHON" scripts/preserve_torch_stack.py --output artifacts/environment/kernel-stack.after.txt
# Kernel packages may add CUTLASS distributions. Every PRE-EXISTING stack pin must survive.
comm -23 <(sort artifacts/environment/kernel-stack.constraints.txt) \
  <(sort artifacts/environment/kernel-stack.after.txt) \
  > artifacts/environment/kernel-stack.changed.txt
if [[ -s artifacts/environment/kernel-stack.changed.txt ]]; then
  echo 'An existing Torch/CUDA package changed during kernel installation:' >&2
  cat artifacts/environment/kernel-stack.changed.txt >&2
  exit 1
fi
"$POULTRY_KERNEL_PYTHON" -m poultry check-kernels --output artifacts/environment/kernel_parity.json


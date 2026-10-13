#!/usr/bin/env bash
set -euo pipefail
if [[ $(uname -s) != Linux ]]; then
  echo 'CUDA kernels are installed only on the remote Linux VM.' >&2
  exit 1
fi
POULTRY_KERNEL_PYTHON=${POULTRY_KERNEL_PYTHON:-.venv/bin/python}
# The caller can point this at an isolated .venv-kernels with its own CUDA stack.
mkdir -p artifacts/environment
"$POULTRY_KERNEL_PYTHON" scripts/preserve_torch_stack.py --output artifacts/environment/kernel-stack.constraints.txt
uv pip install --python "$POULTRY_KERNEL_PYTHON" -c artifacts/environment/kernel-stack.constraints.txt \
  'einops>=0.8,<1' 'packaging>=24,<27' 'ninja>=1.11,<2' 'setuptools>=68' 'wheel>=0.43,<1'
# The released Mamba package still imports selective_scan_cuda, even for SSD.
# A matching nvcc toolkit may be required if upstream has no matching binary.
uv pip install --python "$POULTRY_KERNEL_PYTHON" --no-build-isolation \
  -c artifacts/environment/kernel-stack.constraints.txt -r environments/kernels.requirements.txt
uv pip freeze --python "$POULTRY_KERNEL_PYTHON" > artifacts/environment/kernels.freeze.txt
"$POULTRY_KERNEL_PYTHON" -m poultry check-kernels --output artifacts/environment/kernel_parity.json


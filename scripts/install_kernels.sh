#!/usr/bin/env bash
set -euo pipefail
if [[ $(uname -s) != Linux ]]; then
  echo 'CUDA kernels are installed only on the remote Linux VM.' >&2
  exit 1
fi
POULTRY_FLA_REVISION=${POULTRY_FLA_REVISION:?Set an exact flash-linear-attention Git commit after choosing your VM stack}
POULTRY_KERNEL_PYTHON=${POULTRY_KERNEL_PYTHON:-.venv/bin/python}
# The caller can point this at an isolated .venv-kernels with its own CUDA stack.
uv pip install --python "$POULTRY_KERNEL_PYTHON" einops packaging ninja setuptools
uv pip install --python "$POULTRY_KERNEL_PYTHON" --no-build-isolation -r environments/kernels.requirements.txt
uv pip install --python "$POULTRY_KERNEL_PYTHON" "git+https://github.com/fla-org/flash-linear-attention.git@$POULTRY_FLA_REVISION"
mkdir -p artifacts/environment
uv pip freeze --python "$POULTRY_KERNEL_PYTHON" > artifacts/environment/kernels.freeze.txt
"$POULTRY_KERNEL_PYTHON" -m poultry check-kernels --output artifacts/environment/kernel_parity.json


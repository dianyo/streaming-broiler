#!/usr/bin/env bash
set -euo pipefail
if [[ $(uname -s) != Linux ]]; then
  echo 'Environment installation is restricted to the remote Linux VM.' >&2
  exit 1
fi
POULTRY_PYTHON=${POULTRY_PYTHON:-python3.11}
POULTRY_TORCH_INDEX=${POULTRY_TORCH_INDEX:?Set a PyTorch wheel index compatible with the VM driver, preferably https://download.pytorch.org/whl/cu132 (see docs/environments.md)}
uv venv --python "$POULTRY_PYTHON" --no-python-downloads .venv
uv pip install --python .venv/bin/python -c environments/primary.constraints.txt torch torchvision --index-url "$POULTRY_TORCH_INDEX"
mkdir -p artifacts/environment
.venv/bin/python scripts/preserve_torch_stack.py --output artifacts/environment/primary-stack.constraints.txt
uv pip install --python .venv/bin/python -c environments/primary.constraints.txt \
  -c artifacts/environment/primary-stack.constraints.txt -e '.[vision,plots,tracking]'
uv pip freeze --python .venv/bin/python > artifacts/environment/primary.freeze.txt
.venv/bin/python -m poultry doctor > artifacts/environment/doctor.json
git rev-parse HEAD > artifacts/environment/source_commit.txt


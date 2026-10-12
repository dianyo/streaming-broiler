#!/usr/bin/env bash
set -euo pipefail
if [[ $(uname -s) != Linux ]]; then
  echo 'External tracker installation is restricted to the remote Linux VM.' >&2
  exit 1
fi
POULTRY_TRACKING_PYTHON=${POULTRY_TRACKING_PYTHON:-python3.10}
uv venv --python "$POULTRY_TRACKING_PYTHON" --no-python-downloads .venv-tracking
uv pip install --python .venv-tracking/bin/python torch==2.0.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-tracking/bin/python numpy==1.23.5 Cython==0.29.37 setuptools wheel
uv pip install --python .venv-tracking/bin/python --no-build-isolation -r environments/tracking.requirements.txt
mkdir -p artifacts/environment
uv pip freeze --python .venv-tracking/bin/python > artifacts/environment/tracking.freeze.txt

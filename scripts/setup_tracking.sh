#!/usr/bin/env bash
set -euo pipefail
if [[ $(uname -s) != Linux ]]; then
  echo 'External tracker installation is restricted to the remote Linux VM.' >&2
  exit 1
fi
POULTRY_UV=${POULTRY_UV:-$(command -v uv || true)}
if [[ -z "$POULTRY_UV" && -x .tools/uv ]]; then POULTRY_UV=.tools/uv; fi
if [[ -z "$POULTRY_UV" ]]; then echo 'Install uv before tracking setup.' >&2; exit 1; fi
export UV_CACHE_DIR=${UV_CACHE_DIR:-$PWD/.tools/uv-cache}
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$PWD/.tools/python}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export OPENBLAS_NUM_THREADS=${POULTRY_TRACKING_THREADS:-4}
export MKL_NUM_THREADS=${POULTRY_TRACKING_THREADS:-4}
POULTRY_TRACKING_PYTHON=${POULTRY_TRACKING_PYTHON:-3.10}
"$POULTRY_UV" python install "$POULTRY_TRACKING_PYTHON"
"$POULTRY_UV" venv --python "$POULTRY_TRACKING_PYTHON" --managed-python --allow-existing .venv-tracking
.venv-tracking/bin/python - <<'PY'
import sysconfig
from pathlib import Path
header = Path(sysconfig.get_path('include')) / 'Python.h'
if not header.is_file():
    raise SystemExit(f'Tracker extension builds require Python.h: {header}')
print(f'Managed tracking Python headers: {header}')
PY
"$POULTRY_UV" pip install --python .venv-tracking/bin/python torch==2.0.1 --index-url https://download.pytorch.org/whl/cpu
"$POULTRY_UV" pip install --python .venv-tracking/bin/python numpy==1.23.5 Cython==0.29.37 'setuptools<81' wheel
"$POULTRY_UV" pip install --python .venv-tracking/bin/python --no-build-isolation -r environments/tracking.requirements.txt
mkdir -p artifacts/environment
"$POULTRY_UV" pip freeze --python .venv-tracking/bin/python > artifacts/environment/tracking.freeze.txt
.venv-tracking/bin/python - <<'PY'
import json, platform, sysconfig
from pathlib import Path
import torch, numpy
Path('artifacts/environment/tracking.json').write_text(json.dumps({
    'python': platform.python_version(), 'torch': torch.__version__,
    'cuda_runtime': torch.version.cuda, 'numpy': numpy.__version__,
    'python_header': str(Path(sysconfig.get_path('include')) / 'Python.h'),
    'role': 'isolated CPU association and TrackEval; no detector compute',
}, indent=2) + '\n')
PY

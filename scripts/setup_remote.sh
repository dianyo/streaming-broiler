#!/usr/bin/env bash
set -euo pipefail
if [[ $(uname -s) != Linux ]]; then
  echo 'Environment installation is restricted to the remote Linux VM.' >&2
  exit 1
fi
POULTRY_PYTHON=${POULTRY_PYTHON:-python3}
POULTRY_TORCH_INDEX=${POULTRY_TORCH_INDEX:-https://download.pytorch.org/whl/cu130}
POULTRY_UV=${POULTRY_UV:-uv}
if ! command -v "$POULTRY_UV" >/dev/null && [[ -x .tools/uv ]]; then
  POULTRY_UV=.tools/uv
fi
if [[ -e .venv ]]; then
  echo 'Refusing to replace an existing .venv; select/preserve its stack explicitly.' >&2
  exit 1
fi
if ! "$POULTRY_PYTHON" -c 'import pathlib, sysconfig; assert (pathlib.Path(sysconfig.get_path("include")) / "Python.h").is_file()' 2>/dev/null; then
  echo 'Python headers are required by Torch eager Triton kernels; using uv-managed Python 3.12.'
  "$POULTRY_UV" python install 3.12 --install-dir "$PWD/.tools/python" --no-bin
  POULTRY_PYTHON=$(UV_PYTHON_INSTALL_DIR="$PWD/.tools/python" "$POULTRY_UV" python find --managed-python 3.12)
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
"$POULTRY_UV" venv --python "$POULTRY_PYTHON" --no-python-downloads .venv
"$POULTRY_UV" pip install --python .venv/bin/python -c environments/primary.constraints.txt torch torchvision --index-url "$POULTRY_TORCH_INDEX"
mkdir -p artifacts/environment
.venv/bin/python scripts/preserve_torch_stack.py --output artifacts/environment/primary-stack.constraints.txt
"$POULTRY_UV" pip install --python .venv/bin/python -c environments/primary.constraints.txt \
  -c artifacts/environment/primary-stack.constraints.txt -e '.[vision,plots,tracking]'
"$POULTRY_UV" pip freeze --python .venv/bin/python > artifacts/environment/primary.freeze.txt
.venv/bin/python - <<'PY'
import torch
import torchvision

if not torch.cuda.is_available():
    raise RuntimeError('GPU setup requires a working CUDA device; CPU fallback is disabled')
x = torch.randn(32, 32, device='cuda')
assert torch.isfinite(x @ x).all()
# Recent Torch eager recurrent gradients may invoke Triton and compile its driver.
left = torch.randn(2, 16, 1, device='cuda', requires_grad=True)
right = torch.randn(2, 1, 16, device='cuda', requires_grad=True)
torch.bmm(left, right).square().mean().backward()
boxes = torch.tensor([[0., 0., 1., 1.]], device='cuda')
torchvision.ops.nms(boxes, torch.ones(1, device='cuda'), 0.5)
torch.cuda.synchronize()
print(f'GPU stack verified: Torch {torch.__version__}, torchvision {torchvision.__version__}, CUDA {torch.version.cuda}')
PY
.venv/bin/python -m poultry doctor > artifacts/environment/doctor.json
git rev-parse HEAD > artifacts/environment/source_commit.txt


# Choose a compatible NGC image explicitly; no assumption about the eventual GPU.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
ARG UV_VERSION=0.8.22
ARG SOURCE_COMMIT
RUN python -m pip install uv==${UV_VERSION}
WORKDIR /workspace/Poultry
COPY . .
# Retain the image's torch/torchvision/CUDA; do not replace NGC's ABI pair.
RUN python scripts/preserve_torch_stack.py --output artifacts/environment/image-stack.constraints.txt \
 && uv venv --system-site-packages --python python .venv \
 && uv pip install --python .venv/bin/python --no-deps -e . \
 && uv pip install --python .venv/bin/python -c artifacts/environment/image-stack.constraints.txt \
    "timm>=1.0.20,<2" "transformers>=4.56,<6" \
    "opencv-python-headless>=4.10,<5" "Pillow>=10,<13" "matplotlib>=3.8,<4"
ENV PATH="/workspace/Poultry/.venv/bin:${PATH}"
ENV POULTRY_SOURCE_COMMIT=${SOURCE_COMMIT}
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
CMD ["python", "-m", "poultry", "doctor"]

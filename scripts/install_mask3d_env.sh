#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
MASK3D_DIR="$ROOT_DIR/Mask3D"
VENV_DIR="${MASK3D_VENV_DIR:-${VIRTUAL_ENV:-}}"
CUDA_WHL_TAG="${MASK3D_CUDA_WHL_TAG:-cu113}"
TORCH_VERSION="${MASK3D_TORCH_VERSION:-1.12.1+${CUDA_WHL_TAG}}"
TORCHVISION_VERSION="${MASK3D_TORCHVISION_VERSION:-0.13.1+${CUDA_WHL_TAG}}"
PYG_TORCH_WHL_VERSION="${MASK3D_PYG_TORCH_WHL_VERSION:-1.12.0}"
TORCH_SCATTER_SPEC="${MASK3D_TORCH_SCATTER_SPEC:-torch-scatter==2.1.0+pt112cu113}"
TORCH_SCATTER_WHL="${MASK3D_TORCH_SCATTER_WHL:-https://data.pyg.org/whl/torch-${PYG_TORCH_WHL_VERSION}+${CUDA_WHL_TAG}.html}"
DETECTRON2_REF="${MASK3D_DETECTRON2_REF:-710e7795d0eeadf9def0e7ef957eea13532e34cf}"
MINKOWSKI_REF="${MASK3D_MINKOWSKI_REF:-02fc608bea4c0549b0a7b00ca1bf15dee4a0b228}"
TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-6.0 6.1 6.2 7.0 7.2 7.5 8.0 8.6}"
CUDA_HOME_OVERRIDE="${MASK3D_CUDA_HOME:-${CUDA_HOME:-}}"
SCANNET_REPO_DIR="${MASK3D_SCANNET_REPO_DIR:-$MASK3D_DIR/third_party/ScanNet}"
MINKOWSKI_DIR="$MASK3D_DIR/third_party/MinkowskiEngine"
POINTNET2_DIR="$MASK3D_DIR/third_party/pointnet2"
REQUIREMENTS_FILE="$MASK3D_DIR/requirements-uv.txt"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required to set up the Mask3D environment." >&2
  exit 1
fi

if [ ! -d "$MASK3D_DIR" ]; then
  echo "Mask3D directory not found at $MASK3D_DIR" >&2
  exit 1
fi

if [ ! -f "$REQUIREMENTS_FILE" ]; then
  echo "Mask3D uv requirements file not found at $REQUIREMENTS_FILE" >&2
  exit 1
fi

if [ -z "$VENV_DIR" ]; then
  echo "No existing virtual environment was provided." >&2
  echo "Activate your uv venv first, or set MASK3D_VENV_DIR=/path/to/venv." >&2
  exit 1
fi

if [ ! -x "$VENV_DIR/bin/python" ]; then
  echo "Existing virtual environment not found at $VENV_DIR" >&2
  echo "Expected interpreter: $VENV_DIR/bin/python" >&2
  exit 1
fi

echo "Using Mask3D directory: $MASK3D_DIR"
echo "Using existing uv venv: $VENV_DIR"
echo "TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST"
if [ -n "$CUDA_HOME_OVERRIDE" ]; then
  echo "CUDA_HOME=$CUDA_HOME_OVERRIDE"
fi

mkdir -p "$MASK3D_DIR/third_party"

VENV_PYTHON="$VENV_DIR/bin/python"

uv pip install --python "$VENV_PYTHON" pip "setuptools<81" wheel ninja "cython<3" packaging
uv pip install --python "$VENV_PYTHON" \
  "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" \
  --extra-index-url "https://download.pytorch.org/whl/${CUDA_WHL_TAG}"

TORCH_CUDA_VERSION="$("$VENV_PYTHON" -c 'import torch; print(torch.version.cuda or "")')"
NVCC_BIN=""
if [ -n "$CUDA_HOME_OVERRIDE" ] && [ -x "$CUDA_HOME_OVERRIDE/bin/nvcc" ]; then
  NVCC_BIN="$CUDA_HOME_OVERRIDE/bin/nvcc"
elif command -v nvcc >/dev/null 2>&1; then
  NVCC_BIN="$(command -v nvcc)"
fi

if [ -n "$NVCC_BIN" ]; then
  NVCC_VERSION="$("$NVCC_BIN" --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | tail -n1)"
  if [ -n "$NVCC_VERSION" ] && [ -n "$TORCH_CUDA_VERSION" ] && [ "$NVCC_VERSION" != "$TORCH_CUDA_VERSION" ]; then
    echo "CUDA toolkit mismatch detected." >&2
    echo "  torch was built against CUDA $TORCH_CUDA_VERSION" >&2
    echo "  nvcc reports CUDA $NVCC_VERSION from $NVCC_BIN" >&2
    echo "Set MASK3D_CUDA_HOME to a CUDA $TORCH_CUDA_VERSION toolkit before rerunning." >&2
    exit 1
  fi
fi

"$VENV_PYTHON" -m pip install --no-build-isolation --no-cache-dir "$TORCH_SCATTER_SPEC" -f "$TORCH_SCATTER_WHL"
uv pip install --python "$VENV_PYTHON" -r "$REQUIREMENTS_FILE"
uv pip install --python "$VENV_PYTHON" \
  "git+https://github.com/facebookresearch/detectron2.git@${DETECTRON2_REF}" --no-deps

BUILD_ENV=(env "TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST")
if [ -n "$CUDA_HOME_OVERRIDE" ]; then
  BUILD_ENV+=("CUDA_HOME=$CUDA_HOME_OVERRIDE")
fi

if [ ! -d "$MINKOWSKI_DIR/.git" ]; then
  git clone --recursive https://github.com/NVIDIA/MinkowskiEngine "$MINKOWSKI_DIR"
fi
git -C "$MINKOWSKI_DIR" fetch --all --tags
git -C "$MINKOWSKI_DIR" checkout "$MINKOWSKI_REF"
(cd "$MINKOWSKI_DIR" && "${BUILD_ENV[@]}" "$VENV_PYTHON" setup.py install --force_cuda --blas=openblas)

if [ ! -d "$SCANNET_REPO_DIR/.git" ]; then
  git clone https://github.com/ScanNet/ScanNet.git "$SCANNET_REPO_DIR"
fi
git -C "$SCANNET_REPO_DIR" fetch --all --tags
git -C "$SCANNET_REPO_DIR/Segmentator" checkout 3e5726500896748521a6ceb81271b0f5b2c0e7d2
(cd "$SCANNET_REPO_DIR/Segmentator" && make)

(cd "$POINTNET2_DIR" && "${BUILD_ENV[@]}" "$VENV_PYTHON" setup.py install)

echo
echo "Mask3D uv environment is ready."
echo "Use it with:"
echo "  ./scripts/demo_realsense_mask3d_scene.sh \\"
echo "    --mask3d-checkpoint /absolute/path/to/scannet_val.ckpt \\"
echo "    --mask3d-python $VENV_PYTHON \\"
echo "    --checkpoints-folder checkpoints/normalized \\"
echo "    --z-up \\"
echo "    --crop-bounds -0.50 0.50 -0.50 0.50 0.00 1.20"

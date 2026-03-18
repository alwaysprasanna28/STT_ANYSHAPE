#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
MASK3D_DIR="$ROOT_DIR/Mask3D"
ENV_NAME="${MASK3D_ENV_NAME:-mask3d_cuda113}"
CUDA_WHL_TAG="${MASK3D_CUDA_WHL_TAG:-cu113}"
TORCH_VERSION="${MASK3D_TORCH_VERSION:-1.12.1+${CUDA_WHL_TAG}}"
TORCHVISION_VERSION="${MASK3D_TORCHVISION_VERSION:-0.13.1+${CUDA_WHL_TAG}}"
TORCH_SCATTER_WHL="${MASK3D_TORCH_SCATTER_WHL:-https://data.pyg.org/whl/torch-1.12.1+cu113.html}"
DETECTRON2_REF="${MASK3D_DETECTRON2_REF:-710e7795d0eeadf9def0e7ef957eea13532e34cf}"
MINKOWSKI_REF="${MASK3D_MINKOWSKI_REF:-02fc608bea4c0549b0a7b00ca1bf15dee4a0b228}"
TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-6.0 6.1 6.2 7.0 7.2 7.5 8.0 8.6}"
SCANNET_REPO_DIR="${MASK3D_SCANNET_REPO_DIR:-$MASK3D_DIR/third_party/ScanNet}"
MINKOWSKI_DIR="$MASK3D_DIR/third_party/MinkowskiEngine"
POINTNET2_DIR="$MASK3D_DIR/third_party/pointnet2"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda is required to set up the Mask3D environment." >&2
  exit 1
fi

if [ ! -d "$MASK3D_DIR" ]; then
  echo "Mask3D directory not found at $MASK3D_DIR" >&2
  exit 1
fi

echo "Using Mask3D directory: $MASK3D_DIR"
echo "Creating or reusing conda env: $ENV_NAME"
echo "TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST"

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"

if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  conda env create -n "$ENV_NAME" -f "$MASK3D_DIR/environment.yml"
fi

conda activate "$ENV_NAME"

pip install "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" \
  --extra-index-url "https://download.pytorch.org/whl/${CUDA_WHL_TAG}"
pip install torch-scatter -f "$TORCH_SCATTER_WHL"
pip install "git+https://github.com/facebookresearch/detectron2.git@${DETECTRON2_REF}" --no-deps

mkdir -p "$MASK3D_DIR/third_party"

if [ ! -d "$MINKOWSKI_DIR/.git" ]; then
  git clone --recursive https://github.com/NVIDIA/MinkowskiEngine "$MINKOWSKI_DIR"
fi
git -C "$MINKOWSKI_DIR" fetch --all --tags
git -C "$MINKOWSKI_DIR" checkout "$MINKOWSKI_REF"
(cd "$MINKOWSKI_DIR" && python setup.py install --force_cuda --blas=openblas)

if [ ! -d "$SCANNET_REPO_DIR/.git" ]; then
  git clone https://github.com/ScanNet/ScanNet.git "$SCANNET_REPO_DIR"
fi
git -C "$SCANNET_REPO_DIR" fetch --all --tags
git -C "$SCANNET_REPO_DIR/Segmentator" checkout 3e5726500896748521a6ceb81271b0f5b2c0e7d2
(cd "$SCANNET_REPO_DIR/Segmentator" && make)

(cd "$POINTNET2_DIR" && python setup.py install)

pip install pytorch-lightning==1.7.2

echo
echo "Mask3D environment is ready."
echo "Python interpreter:"
echo "  $(which python)"
echo
echo "Use it with:"
echo "  ./scripts/demo_realsense_mask3d_scene.sh \\"
echo "    --mask3d-checkpoint /absolute/path/to/scannet_val.ckpt \\"
echo "    --mask3d-python $(which python) \\"
echo "    --checkpoints-folder checkpoints/normalized \\"
echo "    --z-up \\"
echo "    --crop-bounds -0.50 0.50 -0.50 0.50 0.00 1.20"

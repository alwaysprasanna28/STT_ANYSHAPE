#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
MASK3D_DIR="$ROOT_DIR/Mask3D"
CONDA_ENV_NAME="${MASK3D_CONDA_ENV_NAME:-mask3d_env}"
PYTHON_VERSION="${MASK3D_PYTHON_VERSION:-3.10.9}"
ENVIRONMENT_FILE="$MASK3D_DIR/environment.yml"
CUDA_WHL_TAG="${MASK3D_CUDA_WHL_TAG:-cu113}"
TORCH_VERSION="${MASK3D_TORCH_VERSION:-1.12.1+${CUDA_WHL_TAG}}"
TORCHVISION_VERSION="${MASK3D_TORCHVISION_VERSION:-0.13.1+${CUDA_WHL_TAG}}"
PYG_TORCH_WHL_VERSION="${MASK3D_PYG_TORCH_WHL_VERSION:-1.12.1}"
TORCH_SCATTER_SPEC="${MASK3D_TORCH_SCATTER_SPEC:-torch-scatter==2.0.9}"
TORCH_SCATTER_WHL="${MASK3D_TORCH_SCATTER_WHL:-https://data.pyg.org/whl/torch-${PYG_TORCH_WHL_VERSION}+${CUDA_WHL_TAG}.html}"
DETECTRON2_REF="${MASK3D_DETECTRON2_REF:-710e7795d0eeadf9def0e7ef957eea13532e34cf}"
MINKOWSKI_REF="${MASK3D_MINKOWSKI_REF:-02fc608bea4c0549b0a7b00ca1bf15dee4a0b228}"
TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-6.0 6.1 6.2 7.0 7.2 7.5 8.0 8.6}"
CONDA_CUDA_LABEL="${MASK3D_CONDA_CUDA_LABEL:-cuda-11.3.0}"
CUDA_HOME_OVERRIDE="${MASK3D_CUDA_HOME:-}"
SCANNET_REPO_DIR="${MASK3D_SCANNET_REPO_DIR:-$MASK3D_DIR/third_party/ScanNet}"
COCOAPI_DIR="${MASK3D_COCOAPI_DIR:-$MASK3D_DIR/third_party/cocoapi}"
MINKOWSKI_DIR="$MASK3D_DIR/third_party/MinkowskiEngine"
POINTNET2_DIR="$MASK3D_DIR/third_party/pointnet2"
REQUIREMENTS_FILE="$MASK3D_DIR/requirements.txt"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda is required to set up the Mask3D environment." >&2
  exit 1
fi

if [ ! -d "$MASK3D_DIR" ]; then
  echo "Mask3D directory not found at $MASK3D_DIR" >&2
  exit 1
fi

if [ ! -f "$ENVIRONMENT_FILE" ]; then
  echo "Mask3D environment file not found at $ENVIRONMENT_FILE" >&2
  exit 1
fi

if [ ! -f "$REQUIREMENTS_FILE" ]; then
  echo "Mask3D requirements file not found at $REQUIREMENTS_FILE" >&2
  exit 1
fi

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"

ensure_env_exists() {
  if ! conda run -n "$CONDA_ENV_NAME" python --version >/dev/null 2>&1; then
    conda env create -n "$CONDA_ENV_NAME" -f "$ENVIRONMENT_FILE"
  fi
}

if [ -n "${CONDA_PREFIX:-}" ]; then
  ACTIVE_ENV_NAME="${CONDA_DEFAULT_ENV:-$(basename "$CONDA_PREFIX")}"
  ACTIVE_PYTHON_MM="$("$CONDA_PREFIX/bin/python" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
  REQUIRED_PYTHON_MM="${PYTHON_VERSION%.*}"
  if [ "$ACTIVE_PYTHON_MM" != "$REQUIRED_PYTHON_MM" ]; then
    echo "Active conda env '$ACTIVE_ENV_NAME' uses Python $ACTIVE_PYTHON_MM, but Mask3D requires Python $REQUIRED_PYTHON_MM." >&2
    echo "Creating or switching to conda env '$CONDA_ENV_NAME' with Python $PYTHON_VERSION." >&2
    ensure_env_exists
    conda activate "$CONDA_ENV_NAME"
    ACTIVE_ENV_NAME="${CONDA_DEFAULT_ENV:-$CONDA_ENV_NAME}"
  fi
else
  ensure_env_exists
  conda activate "$CONDA_ENV_NAME"
  ACTIVE_ENV_NAME="${CONDA_DEFAULT_ENV:-$CONDA_ENV_NAME}"
fi

if [ -z "${CONDA_PREFIX:-}" ] || [ ! -x "$CONDA_PREFIX/bin/python" ]; then
  echo "Failed to activate the Mask3D conda environment." >&2
  exit 1
fi

echo "Using Mask3D directory: $MASK3D_DIR"
echo "Using conda env: $ACTIVE_ENV_NAME"
echo "Conda prefix: $CONDA_PREFIX"
echo "TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST"

mkdir -p "$MASK3D_DIR/third_party"

VENV_PYTHON="$CONDA_PREFIX/bin/python"
export PYTHONNOUSERSITE=1

python -m pip install "pip==23.1"
python -m pip install "cython<3" "setuptools<81" wheel
python -m pip install numpy==1.24.2
python -m pip install -r "$REQUIREMENTS_FILE"
python -m pip install \
  "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" \
  --extra-index-url "https://download.pytorch.org/whl/${CUDA_WHL_TAG}"
python -m pip install --no-build-isolation --no-cache-dir "$TORCH_SCATTER_SPEC" -f "$TORCH_SCATTER_WHL"

mapfile -t STALE_NVIDIA_PIP_PACKAGES < <(
  python -m pip list --format=freeze \
    | cut -d= -f1 \
    | grep -E '^nvidia-.*-cu[0-9]+$' \
    || true
)
if [ "${#STALE_NVIDIA_PIP_PACKAGES[@]}" -gt 0 ]; then
  python -m pip uninstall -y "${STALE_NVIDIA_PIP_PACKAGES[@]}"
fi

if ! conda install -y -c "nvidia/label/${CONDA_CUDA_LABEL}" \
  cuda-nvcc=11.3 \
  cuda-libraries-dev=11.3 \
  cuda-thrust=11.3 \
  cuda-nvtx=11.3; then
  echo "Falling back to the minimal CUDA 11.3 conda package set." >&2
  conda install -y -c "nvidia/label/${CONDA_CUDA_LABEL}" \
    cuda-nvcc=11.3 \
    cuda-libraries-dev=11.3 \
    cuda-thrust=11.3
fi

if [ -z "$CUDA_HOME_OVERRIDE" ]; then
  CUDA_HOME_OVERRIDE="$CONDA_PREFIX"
fi
export CUDA_HOME="$CUDA_HOME_OVERRIDE"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

EXTRA_INCLUDE_DIRS=()
append_include_dir() {
  local dir="$1"
  if [ -d "$dir" ]; then
    EXTRA_INCLUDE_DIRS+=("$dir")
  fi
}

append_include_dir "$CUDA_HOME/include"
append_include_dir "$CUDA_HOME/targets/x86_64-linux/include"
while IFS= read -r include_dir; do
  append_include_dir "$include_dir"
done < <(find "$CONDA_PREFIX/lib" -path '*/site-packages/nvidia/nvtx/include' -type d 2>/dev/null)

if [ "${#EXTRA_INCLUDE_DIRS[@]}" -gt 0 ]; then
  EXTRA_INCLUDE_PATH="$(IFS=:; echo "${EXTRA_INCLUDE_DIRS[*]}")"
  export CPATH="$EXTRA_INCLUDE_PATH${CPATH:+:$CPATH}"
  export CPLUS_INCLUDE_PATH="$EXTRA_INCLUDE_PATH${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
fi

have_cuda_header() {
  local rel_path="$1"
  local include_dir
  for include_dir in "${EXTRA_INCLUDE_DIRS[@]}"; do
    if [ -f "$include_dir/$rel_path" ]; then
      return 0
    fi
  done
  return 1
}

if ! have_cuda_header "thrust/complex.h"; then
  echo "Missing CUDA Thrust headers after conda install." >&2
  echo "Expected to find thrust/complex.h under one of: ${EXTRA_INCLUDE_DIRS[*]}" >&2
  exit 1
fi

if ! have_cuda_header "nvtx3/nvToolsExt.h"; then
  echo "Missing NVTX headers after conda install." >&2
  echo "Expected to find nvtx3/nvToolsExt.h under one of: ${EXTRA_INCLUDE_DIRS[*]}" >&2
  exit 1
fi

TORCH_CUDA_VERSION="$(python -c 'import torch; print(torch.version.cuda or "")')"
NVCC_BIN=""
if [ -x "$CUDA_HOME/bin/nvcc" ]; then
  NVCC_BIN="$CUDA_HOME/bin/nvcc"
elif command -v nvcc >/dev/null 2>&1; then
  NVCC_BIN="$(command -v nvcc)"
fi

if [ -n "$NVCC_BIN" ]; then
  NVCC_VERSION="$("$NVCC_BIN" --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | tail -n1)"
  if [ -n "$NVCC_VERSION" ] && [ -n "$TORCH_CUDA_VERSION" ] && [ "$NVCC_VERSION" != "$TORCH_CUDA_VERSION" ]; then
    echo "CUDA toolkit mismatch detected." >&2
    echo "  torch was built against CUDA $TORCH_CUDA_VERSION" >&2
    echo "  nvcc reports CUDA $NVCC_VERSION from $NVCC_BIN" >&2
    echo "Make sure CUDA_HOME points at a matching toolkit, or let the script use the conda-installed CUDA 11.3 nvcc." >&2
    exit 1
  fi
fi

if [ -x /usr/bin/gcc-9 ] && [ -x /usr/bin/g++-9 ]; then
  export CC=/usr/bin/gcc-9
  export CXX=/usr/bin/g++-9
elif [ -x /usr/bin/gcc-10 ] && [ -x /usr/bin/g++-10 ]; then
  export CC=/usr/bin/gcc-10
  export CXX=/usr/bin/g++-10
else
  echo "CUDA 11.3 requires a host compiler no newer than GCC 10." >&2
  echo "Install gcc-9/g++-9 or gcc-10/g++-10, then rerun." >&2
  exit 1
fi
echo "Using GCC toolchain: $CC / $CXX"
if ! dpkg -s build-essential >/dev/null 2>&1; then
  echo "build-essential is not installed on the host. Install it if native extension builds fail." >&2
fi
if ! dpkg -s libopenblas-dev >/dev/null 2>&1; then
  echo "libopenblas-dev is not installed on the host. MinkowskiEngine may fail without it." >&2
fi

if [ ! -d "$COCOAPI_DIR/.git" ]; then
  git clone https://github.com/cocodataset/cocoapi.git "$COCOAPI_DIR"
fi
(cd "$COCOAPI_DIR/PythonAPI" && "$VENV_PYTHON" -m pip install .)
python -m pip install more-itertools
python -m pip install "git+https://github.com/facebookresearch/detectron2.git@${DETECTRON2_REF}" --no-deps

BUILD_ENV=(env "TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST" "CUDA_HOME=$CUDA_HOME" "PATH=$PATH" "LD_LIBRARY_PATH=$LD_LIBRARY_PATH")
if [ -n "${CPATH:-}" ]; then
  BUILD_ENV+=("CPATH=$CPATH")
fi
if [ -n "${CPLUS_INCLUDE_PATH:-}" ]; then
  BUILD_ENV+=("CPLUS_INCLUDE_PATH=$CPLUS_INCLUDE_PATH")
fi
if [ -n "${CC:-}" ] && [ -n "${CXX:-}" ]; then
  BUILD_ENV+=("CC=$CC" "CXX=$CXX")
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
python -m pip install torchmetrics==0.11.4
python -m pip install pytorch-lightning==1.7.2 --no-deps
python -m pip install \
  "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" \
  --extra-index-url "https://download.pytorch.org/whl/${CUDA_WHL_TAG}"
python -m pip install torchtext==0.13.1 --extra-index-url "https://download.pytorch.org/whl/${CUDA_WHL_TAG}"

if [ -f "$MASK3D_DIR/setup.py" ] || [ -f "$MASK3D_DIR/pyproject.toml" ]; then
  (cd "$MASK3D_DIR" && python -m pip install .)
else
  echo "Skipping 'pip install .' because the vendored Mask3D tree has no root setup.py or pyproject.toml."
fi

echo
echo "Mask3D conda environment is ready."
echo "Use it with:"
echo "  ./scripts/demo_realsense_mask3d_scene.sh \\"
echo "    --mask3d-checkpoint /absolute/path/to/scannet_val.ckpt \\"
echo "    --mask3d-python $VENV_PYTHON \\"
echo "    --checkpoints-folder checkpoints/normalized \\"
echo "    --z-up \\"
echo "    --crop-bounds -0.50 0.50 -0.50 0.50 0.00 1.20"

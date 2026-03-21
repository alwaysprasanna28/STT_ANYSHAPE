#!/usr/bin/env bash
set -euo pipefail
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6}"
cd "$(dirname "$0")/../superdec"
exec python demo_realsense_mask3d_scene.py "$@"

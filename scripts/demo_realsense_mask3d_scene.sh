#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../superdec"
exec python demo_realsense_mask3d_scene.py "$@"

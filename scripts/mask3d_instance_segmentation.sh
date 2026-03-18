#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../Mask3D"
exec python main_instance_segmentation.py "$@"

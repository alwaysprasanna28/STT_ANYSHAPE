#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../superdec"
exec bash scripts/download_checkpoints.sh "$@"

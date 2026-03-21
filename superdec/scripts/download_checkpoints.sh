#!/usr/bin/env bash
set -euo pipefail

mkdir -p checkpoints/shapenet
mkdir -p checkpoints/normalized

if command -v gdown >/dev/null 2>&1; then
  GDOWN_CMD=(gdown)
elif python -m gdown --help >/dev/null 2>&1; then
  GDOWN_CMD=(python -m gdown)
else
  echo "gdown is required to download SuperDec checkpoints." >&2
  echo "Install it with: python -m pip install gdown" >&2
  exit 1
fi

"${GDOWN_CMD[@]}" 1Nsgtm_nCyp6qbRgnenoJVqL88eS1GXmC -O checkpoints/shapenet/config.yaml
"${GDOWN_CMD[@]}" 1ypCViehSOzkCFL6dcCDfdPRzuj_MIayz -O checkpoints/shapenet/ckpt.pt

"${GDOWN_CMD[@]}" 1l0wpNssH7f3V61SUA4VcjrVy-ganmIp_ -O checkpoints/normalized/config.yaml
"${GDOWN_CMD[@]}" 1r1ydYXkMf7q6U99ze78-zkLiKnO3ICGk -O checkpoints/normalized/ckpt.pt

# STT AnyShape

Top-level project for superquadric scene decomposition with two operating modes:

- `SuperDec` for single-object or pre-segmented object decomposition into superquadrics
- `Mask3D -> SuperDec` for multi-object scene decomposition, where Mask3D provides instance masks and SuperDec decomposes each instance independently

This repository vendors both components and adds a unified root-level `scripts/` entrypoint layer so common workflows can be started from one place.

## Overview

The practical pipeline in this repo is:

1. Acquire or load a scene point cloud
2. If the input is already a single object, run SuperDec directly
3. If the input is a full scene, run Mask3D to extract object instances
4. Feed each instance point cloud into SuperDec
5. Visualize segmented point clouds and fitted superquadrics

This matters because raw-scene SuperDec alone is not an instance segmentation system. It expects one object or one pre-segmented object cloud at a time.

## Repository Layout

```text
STT_anyshape/
├── README.md                 # this file
├── scripts/                  # root-level runnable wrappers
├── superdec/                 # SuperDec codebase and demos
├── Mask3D/                   # vendored Mask3D codebase
└── .venv/                    # local Python environment used in this workspace
```

Important subpaths:

- [scripts/](/home/prasanna/code_test/STT_anyshape/scripts) contains the top-level commands you should run first
- [superdec/](/home/prasanna/code_test/STT_anyshape/superdec) contains the SuperDec package, checkpoints folder, and demos
- [Mask3D/](/home/prasanna/code_test/STT_anyshape/Mask3D) contains the vendored Mask3D implementation
- [superdec/demo_mask3d_scene.py](/home/prasanna/code_test/STT_anyshape/superdec/demo_mask3d_scene.py) is the integrated scene-level demo

## Root Scripts

The root `scripts/` folder is the preferred entrypoint for day-to-day use:

- [demo_viser.sh](/home/prasanna/code_test/STT_anyshape/scripts/demo_viser.sh): single-object SuperDec visualization
- [demo_realsense.sh](/home/prasanna/code_test/STT_anyshape/scripts/demo_realsense.sh): live RealSense single-object pipeline
- [demo_realsense_mask3d_scene.sh](/home/prasanna/code_test/STT_anyshape/scripts/demo_realsense_mask3d_scene.sh): live RealSense scene pipeline with Mask3D instance extraction
- [demo_mask3d_scene.sh](/home/prasanna/code_test/STT_anyshape/scripts/demo_mask3d_scene.sh): scene-level Mask3D -> SuperDec pipeline
- [demo_planning.sh](/home/prasanna/code_test/STT_anyshape/scripts/demo_planning.sh): planning demo
- [download_checkpoints.sh](/home/prasanna/code_test/STT_anyshape/scripts/download_checkpoints.sh): SuperDec checkpoints
- [download_shapenet.sh](/home/prasanna/code_test/STT_anyshape/scripts/download_shapenet.sh): ShapeNet download helper
- [install_mask3d_env.sh](/home/prasanna/code_test/STT_anyshape/scripts/install_mask3d_env.sh): install Mask3D into a conda environment
- [run_on_scene.sh](/home/prasanna/code_test/STT_anyshape/scripts/run_on_scene.sh): existing SuperDec scene workflow for pre-segmented objects
- [run_on_shapenet.sh](/home/prasanna/code_test/STT_anyshape/scripts/run_on_shapenet.sh): ShapeNet evaluation workflow
- [mask3d_instance_segmentation.sh](/home/prasanna/code_test/STT_anyshape/scripts/mask3d_instance_segmentation.sh): raw Mask3D entrypoint

## Environments

### SuperDec Environment

For SuperDec-only workflows, the usual requirements are:

- Python with `torch`, `open3d`, `viser`, `omegaconf`
- optional `pyrealsense2` for RealSense

The vendored SuperDec dependency list is in [superdec/requirements.txt](/home/prasanna/code_test/STT_anyshape/superdec/requirements.txt).

Typical install flow:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r superdec/requirements.txt
```

If you want the RealSense demos, also install the RealSense Python bindings in the same environment.

### Mask3D Environment

Mask3D is much heavier and typically needs its own dedicated environment. In practice, treat it as separate from your everyday SuperDec runtime.

Mask3D’s vendored setup reference is in [Mask3D/environment.yml](/home/prasanna/code_test/STT_anyshape/Mask3D/environment.yml). It expects an older stack centered around:

- Python `3.10`
- CUDA-compatible PyTorch
- `MinkowskiEngine`
- `torch-scatter`
- `detectron2`
- ScanNet `Segmentator`
- `pointnet2`

Use a separate Mask3D environment and pass its interpreter into the integrated scene demo with `--mask3d-python`.

To install the vendored Mask3D stack, use conda and run:

```bash
./scripts/install_mask3d_env.sh
```

That script follows the vendored Mask3D setup and installs:

- the base conda environment from [environment.yml](/home/prasanna/code_test/STT_anyshape/Mask3D/environment.yml)
- the pure Python packages listed in [requirements.txt](/home/prasanna/code_test/STT_anyshape/Mask3D/requirements.txt)
- `torch==1.12.1+cu113`
- `torchvision==0.13.1+cu113`
- `torch-scatter==2.0.9` via `pip --no-build-isolation`
- `pycocotools` via a local `cocoapi` build
- conda `cuda-nvcc=11.3`
- conda `cuda-libraries-dev=11.3`
- conda `cuda-thrust=11.3`
- conda `cuda-nvtx=11.3` when available on the label
- pinned `detectron2`
- `MinkowskiEngine`
- ScanNet `Segmentator`
- local `pointnet2`
- `pytorch-lightning==1.7.2`
- a final Torch/TorchVision reinstall after `pytorch-lightning`

If a conda environment is already active, the script uses it. Otherwise it creates or reuses `mask3d_env`. Override that with `MASK3D_CONDA_ENV_NAME=my_env`.

For the source-built extensions (`detectron2`, `MinkowskiEngine`, and `pointnet2`), the CUDA toolkit must match the CUDA version used by PyTorch. With the default stack here, that means CUDA `11.3`. The conda installer handles this by installing the CUDA 11.3 compiler and dev headers (`cuda-nvcc`, `cuda-libraries-dev`, `cuda-thrust`, and `cuda-nvtx` when available) into the conda env, exporting `CUDA_HOME=$CONDA_PREFIX`, and extending the include path for NVTX headers when they land under `site-packages/nvidia`. If you rerun the installer in a reused env, it also removes stale `nvidia-*-cu*` pip packages left behind by newer Torch installs.

If you prefer the manual path, this repo's conda-based equivalent of the upstream [Mask3D/README.md](/home/prasanna/code_test/STT_anyshape/Mask3D/README.md#L60) flow is:

```bash
export TORCH_CUDA_ARCH_LIST="6.0 6.1 6.2 7.0 7.2 7.5 8.0 8.6"

conda env create -f Mask3D/environment.yml
conda activate mask3d_env

python -m pip install "pip==23.1"
python -m pip install "cython<3" "setuptools<81" wheel
python -m pip install numpy==1.24.2
git clone https://github.com/cocodataset/cocoapi.git Mask3D/third_party/cocoapi
cd Mask3D/third_party/cocoapi/PythonAPI
python -m pip install .
cd /home/prasanna/code_test/STT_anyshape
python -m pip install -r Mask3D/requirements.txt
python -m pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
python -m pip install --no-build-isolation --no-cache-dir torch-scatter==2.0.9 -f https://data.pyg.org/whl/torch-1.12.1+cu113.html
conda install -c nvidia/label/cuda-11.3.0 cuda-nvcc=11.3 cuda-libraries-dev=11.3 cuda-thrust=11.3
export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LD_LIBRARY_PATH"
export PYTHONNOUSERSITE=1
export CC=/usr/bin/gcc-9
export CXX=/usr/bin/g++-9
python -m pip install more-itertools
python -m pip install 'git+https://github.com/facebookresearch/detectron2.git@710e7795d0eeadf9def0e7ef957eea13532e34cf' --no-deps

git clone --recursive https://github.com/NVIDIA/MinkowskiEngine Mask3D/third_party/MinkowskiEngine
cd Mask3D/third_party/MinkowskiEngine
git checkout 02fc608bea4c0549b0a7b00ca1bf15dee4a0b228
python setup.py install --force_cuda --blas=openblas
cd /home/prasanna/code_test/STT_anyshape

git clone https://github.com/ScanNet/ScanNet.git Mask3D/third_party/ScanNet
cd Mask3D/third_party/ScanNet/Segmentator
git checkout 3e5726500896748521a6ceb81271b0f5b2c0e7d2
make
cd /home/prasanna/code_test/STT_anyshape

cd Mask3D/third_party/pointnet2
python setup.py install
cd /home/prasanna/code_test/STT_anyshape

python -m pip install torchmetrics==0.11.4
python -m pip install pytorch-lightning==1.7.2 --no-deps
python -m pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
python -m pip install torchtext==0.13.1 --extra-index-url https://download.pytorch.org/whl/cu113
```

This vendored `Mask3D/` tree does not have a root `setup.py`, so the final `pip install .` step from some issue threads does not apply here.

## Quick Start

### 1. Download SuperDec Checkpoints

From the repo root:

```bash
./scripts/download_checkpoints.sh
```

This populates [superdec/checkpoints/](/home/prasanna/code_test/STT_anyshape/superdec/checkpoints).

### 2. Download a Mask3D Checkpoint

For the integrated scene pipeline, the default dataset is `scannet`, so a good starting point is the published `ScanNet val` checkpoint from [Mask3D/README.md](/home/prasanna/code_test/STT_anyshape/Mask3D/README.md#L178).

From the repo root:

```bash
mkdir -p checkpoints/mask3d

wget -O checkpoints/mask3d/scannet_val.ckpt \
  https://omnomnom.vision.rwth-aachen.de/data/mask3d/checkpoints/scannet/scannet_val.ckpt
```

You can then pass that file with `--mask3d-checkpoint /home/prasanna/code_test/STT_anyshape/checkpoints/mask3d/scannet_val.ckpt`.

### 3. Sanity Check SuperDec on a Single Object

```bash
./scripts/demo_viser.sh
```

This is the fastest way to confirm the SuperDec side is working before adding Mask3D.

### 4. Live RealSense Single-Object Run

```bash
./scripts/demo_realsense.sh \
  --checkpoints-folder checkpoints/normalized \
  --z-up \
  --crop-bounds -0.40 0.40 -0.40 0.40 0.00 1.20
```

Use this only when the observed cloud is effectively one object or a tightly cropped object cluster.

### 5. Scene-Level Mask3D -> SuperDec Run

If you have a Mask3D-compatible environment and checkpoint:

```bash
./scripts/demo_mask3d_scene.sh \
  --scene-path /path/to/scene.npz \
  --run-mask3d \
  --mask3d-checkpoint /path/to/mask3d.ckpt \
  --mask3d-python /path/to/mask3d_env/bin/python \
  --checkpoints-folder checkpoints/normalized \
  --export-scene-name my_scene
```

What this does:

1. loads a scene point cloud
2. runs Mask3D on the scene
3. reads exported instance masks
4. extracts one cloud per instance
5. runs SuperDec once per instance
6. visualizes the scene plus all decomposed instances

### 6. Live RealSense Scene Run

If you want to use the D435 directly for a multi-object scene:

```bash
./scripts/demo_realsense_mask3d_scene.sh \
  --mask3d-checkpoint /path/to/mask3d.ckpt \
  --mask3d-python /path/to/mask3d_env/bin/python \
  --checkpoints-folder checkpoints/normalized \
  --z-up \
  --crop-bounds -0.50 0.50 -0.50 0.50 0.00 1.20
```

This runs:

1. RealSense RGB-D capture
2. scene point cloud filtering
3. Mask3D instance segmentation
4. SuperDec fitting for each surviving instance
5. live Viser visualization of the scene and fitted superquadrics

## Existing Mask3D Exports

If Mask3D has already been run and you have its exported `*.txt` prediction file:

```bash
./scripts/demo_mask3d_scene.sh \
  --scene-path /path/to/scene.npz \
  --mask3d-export-file /path/to/export.txt \
  --checkpoints-folder checkpoints/normalized \
  --export-scene-name my_scene
```

This skips Mask3D inference and reuses the exported masks.

## Pre-Segmented Scene Workflow

If you already have one point cloud or mesh per object, use the original SuperDec scene pipeline:

```bash
./scripts/run_on_scene.sh
```

That workflow is still useful when Mask3D is not needed or when segmentation has already been solved upstream.

## Input Formats

The integrated scene pipeline accepts scene files such as:

- `.npz` with `points`
- `.npy` with at least `Nx3`
- `.ply`
- `.txt` or `.xyz` with at least `Nx3`

For the Mask3D -> SuperDec contract, each instance should end up as:

- `float32 [N, 3]`
- one object only
- stable world or working-frame coordinates
- enough points to survive filtering and be resampled to `4096`

## Multi-Object Integration Files

The repo-specific integration layer is here:

- [demo_mask3d_scene.py](/home/prasanna/code_test/STT_anyshape/superdec/demo_mask3d_scene.py): top-level scene demo
- [instance_pipeline.py](/home/prasanna/code_test/STT_anyshape/superdec/superdec/instance_pipeline.py): run SuperDec on one or many instances
- [instance_sources/mask3d_adapter.py](/home/prasanna/code_test/STT_anyshape/superdec/superdec/instance_sources/mask3d_adapter.py): load Mask3D exports and construct commands
- [instance_sources/mask3d_dataset.py](/home/prasanna/code_test/STT_anyshape/superdec/superdec/instance_sources/mask3d_dataset.py): arbitrary-scene dataset bridge used by the adapter
- [instances_to_npz.py](/home/prasanna/code_test/STT_anyshape/superdec/superdec/utils/instances_to_npz.py): export Mask3D instances into SuperDec `pc_gt/*.npz`

## Current Limitations

- The RealSense path in [superdec/demo_realsense.py](/home/prasanna/code_test/STT_anyshape/superdec/demo_realsense.py) is still single-object oriented.
- Mask3D is vendored into this repo, but it does not automatically become runnable in the local `.venv`; use a dedicated compatible environment.
- Scene-level quality still depends heavily on Mask3D mask quality and on consistent frame handling.
- SuperDec remains object-centric; it does not replace instance segmentation.

## Typical Workflow Recommendation

For development, use this order:

1. verify SuperDec with [scripts/demo_viser.sh](/home/prasanna/code_test/STT_anyshape/scripts/demo_viser.sh)
2. verify single-object RealSense with [scripts/demo_realsense.sh](/home/prasanna/code_test/STT_anyshape/scripts/demo_realsense.sh)
3. verify Mask3D standalone in its own environment with [scripts/mask3d_instance_segmentation.sh](/home/prasanna/code_test/STT_anyshape/scripts/mask3d_instance_segmentation.sh)
4. run [scripts/demo_mask3d_scene.sh](/home/prasanna/code_test/STT_anyshape/scripts/demo_mask3d_scene.sh) for the full scene pipeline

## Related Docs

- [superdec/README.md](/home/prasanna/code_test/STT_anyshape/superdec/README.md): original SuperDec usage and training notes
- [Mask3D/README.md](/home/prasanna/code_test/STT_anyshape/Mask3D/README.md): original Mask3D setup and benchmark usage

## Status

This repo is now organized as a top-level project rather than a loose collection of subrepos:

- root `scripts/` contains the runnable commands
- `Mask3D/` is vendored into the repo
- `superdec/` contains the decomposition system
- the scene-level integration path exists and is ready to be used once a compatible Mask3D environment is available

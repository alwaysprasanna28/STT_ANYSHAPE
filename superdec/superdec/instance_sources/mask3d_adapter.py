from __future__ import annotations

import os
import shlex
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable
from uuid import uuid4

import numpy as np

from superdec.instance_types import InstanceCloud


def load_scene_points(path: str | Path) -> np.ndarray:
    scene_path = Path(path)
    suffix = scene_path.suffix.lower()
    if suffix == ".npz":
        data = np.load(scene_path)
        points = np.asarray(data["points"], dtype=np.float32)
    elif suffix == ".npy":
        array = np.asarray(np.load(scene_path), dtype=np.float32)
        if array.ndim != 2 or array.shape[1] < 3:
            raise ValueError(f"Expected Nx3+ array in {scene_path}, got shape {array.shape}")
        points = array[:, :3]
    elif suffix == ".ply":
        import trimesh

        mesh = trimesh.load(scene_path, process=False)
        if not hasattr(mesh, "vertices"):
            raise ValueError(f"Unsupported PLY content in {scene_path}")
        points = np.asarray(mesh.vertices, dtype=np.float32)
    elif suffix in {".txt", ".xyz"}:
        array = np.asarray(np.loadtxt(scene_path), dtype=np.float32)
        if array.ndim != 2 or array.shape[1] < 3:
            raise ValueError(f"Expected Nx3+ text array in {scene_path}, got shape {array.shape}")
        points = array[:, :3]
    else:
        raise ValueError(f"Unsupported scene format: {scene_path}")

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"Expected Nx3 points in {scene_path}, got shape {points.shape}")
    return points


def mask3d_export_file(
    mask3d_root: str | Path,
    experiment_name: str,
    scene_name: str,
    *,
    epoch: int = 0,
    decoder_id: int = -1,
) -> Path:
    root = Path(mask3d_root)
    return (
        root
        / "eval_output"
        / f"instance_evaluation_{experiment_name}_{epoch}"
        / f"decoder_{decoder_id}"
        / f"{scene_name}.txt"
    )


def load_mask3d_scene_exports(
    scene_points: np.ndarray,
    export_file: str | Path,
    *,
    score_threshold: float = 0.0,
    min_points: int = 1,
    allowed_classes: Iterable[int] | None = None,
) -> list[InstanceCloud]:
    scene_points = np.asarray(scene_points, dtype=np.float32)
    export_path = Path(export_file)
    if not export_path.is_file():
        raise FileNotFoundError(f"Mask3D export file not found: {export_path}")

    allowed = set(allowed_classes) if allowed_classes is not None else None
    pred_mask_dir = export_path.parent / "pred_mask"
    instances: list[InstanceCloud] = []

    with export_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            mask_relpath, class_id, score = stripped.split()
            class_id = int(class_id)
            score = float(score)
            if score < score_threshold:
                continue
            if allowed is not None and class_id not in allowed:
                continue

            mask_path = export_path.parent / mask_relpath
            if not mask_path.is_file():
                alt_mask_path = pred_mask_dir / Path(mask_relpath).name
                if alt_mask_path.is_file():
                    mask_path = alt_mask_path
                else:
                    raise FileNotFoundError(f"Mask file referenced by export is missing: {mask_relpath}")

            mask = np.loadtxt(mask_path, dtype=np.uint8)
            if mask.shape[0] != scene_points.shape[0]:
                raise ValueError(
                    f"Mask length mismatch for {mask_path}: expected {scene_points.shape[0]}, got {mask.shape[0]}"
                )

            selected = scene_points[mask.astype(bool)]
            if selected.shape[0] < min_points:
                continue

            instances.append(
                InstanceCloud(
                    instance_id=mask_path.stem,
                    points=selected,
                    score=score,
                    label=class_id,
                    metadata={"mask_path": str(mask_path), "export_file": str(export_path)},
                )
            )

    return instances


def build_mask3d_command(
    *,
    mask3d_root: str | Path,
    checkpoint: str | Path,
    input_glob: str,
    experiment_name: str,
    python_executable: str = "python",
    dataset_name: str = "scannet",
    extra_overrides: Iterable[str] | None = None,
) -> list[str]:
    run_id = uuid4().hex[:8]
    save_dir = Path(tempfile.gettempdir()) / f"{experiment_name}_{run_id}"
    command = [
        python_executable,
        "main_instance_segmentation.py",
        "general.train_mode=false",
        "general.export=true",
        "logging=offline",
        f"+general.experiment_id={experiment_name}",
        f"+general.version={run_id}",
        f"general.checkpoint={Path(checkpoint)}",
        f"general.experiment_name={experiment_name}",
        f"general.save_dir={save_dir}",
        "data.train_mode=test",
        "data.validation_mode=test",
        "data.test_mode=test",
        "data.batch_size=1",
        "data.num_workers=0",
        "data.test_batch_size=1",
        "data.add_instance=false",
        "data.add_raw_coordinates=true",
        "data.add_colors=true",
        "data.add_normals=false",
        "data.in_channels=3",
        "data.num_labels=20",
        "general.num_targets=19",
        "data.train_dataset._target_=superdec.instance_sources.mask3d_dataset.ArbitrarySceneDataset",
        "data.validation_dataset._target_=superdec.instance_sources.mask3d_dataset.ArbitrarySceneDataset",
        "data.test_dataset._target_=superdec.instance_sources.mask3d_dataset.ArbitrarySceneDataset",
        f"+data.train_dataset.input_glob={input_glob}",
        f"+data.validation_dataset.input_glob={input_glob}",
        f"+data.test_dataset.input_glob={input_glob}",
        f"data.train_dataset.dataset_name={dataset_name}",
        f"data.validation_dataset.dataset_name={dataset_name}",
        f"data.test_dataset.dataset_name={dataset_name}",
        "data.train_dataset.mode=test",
        "data.validation_dataset.mode=test",
        "data.test_dataset.mode=test",
        "data.train_dataset.add_colors=true",
        "data.validation_dataset.add_colors=true",
        "data.test_dataset.add_colors=true",
        "data.train_dataset.add_normals=false",
        "data.validation_dataset.add_normals=false",
        "data.test_dataset.add_normals=false",
        "data.train_dataset.add_raw_coordinates=true",
        "data.validation_dataset.add_raw_coordinates=true",
        "data.test_dataset.add_raw_coordinates=true",
        "data.train_dataset.ignore_label=255",
        "data.validation_dataset.ignore_label=255",
        "data.test_dataset.ignore_label=255",
        "data.train_dataset.num_labels=20",
        "data.validation_dataset.num_labels=20",
        "data.test_dataset.num_labels=20",
        "data.train_dataset.filter_out_classes=[0,1]",
        "data.validation_dataset.filter_out_classes=[0,1]",
        "data.test_dataset.filter_out_classes=[0,1]",
        "data.train_dataset.label_offset=2",
        "data.validation_dataset.label_offset=2",
        "data.test_dataset.label_offset=2",
    ]
    if extra_overrides:
        command.extend(extra_overrides)
    return command


def run_mask3d_inference(
    *,
    mask3d_root: str | Path,
    checkpoint: str | Path,
    input_glob: str,
    experiment_name: str,
    scene_name: str,
    python_executable: str = "python",
    dataset_name: str = "scannet",
    extra_overrides: Iterable[str] | None = None,
) -> Path:
    root = Path(mask3d_root)
    package_root = Path(__file__).resolve().parents[2]
    command = build_mask3d_command(
        mask3d_root=root,
        checkpoint=checkpoint,
        input_glob=input_glob,
        experiment_name=experiment_name,
        python_executable=python_executable,
        dataset_name=dataset_name,
        extra_overrides=extra_overrides,
    )
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        str(package_root)
        if not existing_pythonpath
        else f"{package_root}{os.pathsep}{existing_pythonpath}"
    )
    subprocess.run(command, cwd=root, check=True, env=env)
    return mask3d_export_file(root, experiment_name, scene_name)


def format_mask3d_command(command: Iterable[str]) -> str:
    return shlex.join(list(command))

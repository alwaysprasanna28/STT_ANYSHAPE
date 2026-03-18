from __future__ import annotations

import numpy as np
import torch

from superdec.data.dataloader import denormalize_outdict, normalize_points
from superdec.data.transform import rotate_around_axis
from superdec.instance_types import InstanceCloud, InstancePrediction
from superdec.utils.predictions_handler import PredictionHandler


def prepare_points(points: np.ndarray, z_up: bool) -> tuple[np.ndarray, np.ndarray, float]:
    prepared = np.asarray(points, dtype=np.float32)
    if z_up:
        prepared = rotate_around_axis(
            prepared,
            axis=(1, 0, 0),
            angle=-np.pi / 2,
            center_point=np.zeros(3, dtype=np.float32),
        )
    prepared, translation, scale = normalize_points(prepared)
    return prepared.astype(np.float32), translation.astype(np.float32), float(scale)


def sample_points(points: np.ndarray, num_points: int) -> np.ndarray:
    if points.shape[0] == 0:
        return points.astype(np.float32)
    replace = points.shape[0] < num_points
    indices = np.random.choice(points.shape[0], num_points, replace=replace)
    return np.asarray(points[indices], dtype=np.float32)


def filter_instance_clouds(
    instances: list[InstanceCloud],
    min_points: int,
) -> list[InstanceCloud]:
    filtered = []
    for instance in instances:
        if instance.points.shape[0] < min_points:
            continue
        filtered.append(
            InstanceCloud(
                instance_id=instance.instance_id,
                points=np.asarray(instance.points, dtype=np.float32),
                score=instance.score,
                label=instance.label,
                metadata=dict(instance.metadata),
            )
        )
    return filtered


def run_superdec_on_instance(
    model,
    instance: InstanceCloud,
    *,
    device: str,
    z_up: bool,
    mesh_resolution: int,
    num_points: int,
) -> InstancePrediction:
    sampled_points = sample_points(instance.points, num_points)
    prepared, translation, scale = prepare_points(sampled_points, z_up)
    points_tensor = torch.from_numpy(prepared).unsqueeze(0).to(device).float()

    started = torch.cuda.Event(enable_timing=True) if device.startswith("cuda") and torch.cuda.is_available() else None
    ended = torch.cuda.Event(enable_timing=True) if started is not None else None
    if started is not None:
        started.record()

    with torch.no_grad():
        outdict = model(points_tensor)
        for key, value in outdict.items():
            if isinstance(value, torch.Tensor):
                outdict[key] = value.cpu()
        outdict = denormalize_outdict(
            outdict,
            np.asarray([translation], dtype=np.float32),
            np.asarray([scale], dtype=np.float32),
            z_up,
        )

    if ended is not None:
        ended.record()
        torch.cuda.synchronize()
        infer_ms = float(started.elapsed_time(ended))
    else:
        infer_ms = 0.0

    points_display = torch.from_numpy(sampled_points).unsqueeze(0).float()
    pred_handler = PredictionHandler.from_outdict(outdict, points_display, [instance.instance_id])
    segmented_pc = pred_handler.get_segmented_pcs()[0]
    meshes = pred_handler.get_meshes(resolution=mesh_resolution)
    mesh = meshes[0] if meshes else None

    return InstancePrediction(
        instance=InstanceCloud(
            instance_id=instance.instance_id,
            points=sampled_points,
            score=instance.score,
            label=instance.label,
            metadata=dict(instance.metadata),
        ),
        segmented_points=np.asarray(segmented_pc.points),
        segmented_colors=np.asarray(segmented_pc.colors),
        mesh=mesh,
        infer_ms=infer_ms,
    )


def run_superdec_on_instances(
    model,
    instances: list[InstanceCloud],
    *,
    device: str,
    z_up: bool,
    mesh_resolution: int,
    num_points: int,
    min_points: int,
) -> list[InstancePrediction]:
    predictions = []
    for instance in filter_instance_clouds(instances, min_points=min_points):
        predictions.append(
            run_superdec_on_instance(
                model,
                instance,
                device=device,
                z_up=z_up,
                mesh_resolution=mesh_resolution,
                num_points=num_points,
            )
        )
    return predictions

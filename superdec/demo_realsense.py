from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
import trimesh
import viser
from omegaconf import OmegaConf

from superdec.data.dataloader import (
    denormalize_outdict,
    denormalize_points,
    normalize_points,
)
from superdec.data.transform import rotate_around_axis
from superdec.superdec import SuperDec
from superdec.utils.predictions_handler import PredictionHandler

try:
    import open3d as o3d
except ImportError:  # pragma: no cover - dependency is optional at import time.
    o3d = None

try:
    import pyrealsense2 as rs
except ImportError:  # pragma: no cover - dependency is optional at import time.
    rs = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream a RealSense D435 depth point cloud into SuperDec."
    )
    parser.add_argument(
        "--checkpoints-folder",
        default="checkpoints/normalized",
        help="Folder containing ckpt.pt and config.yaml.",
    )
    parser.add_argument(
        "--checkpoint-file",
        default="ckpt.pt",
        help="Checkpoint filename inside --checkpoints-folder.",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device to run inference on.",
    )
    parser.add_argument("--width", type=int, default=640, help="Depth width.")
    parser.add_argument("--height", type=int, default=480, help="Depth height.")
    parser.add_argument("--fps", type=int, default=30, help="Depth FPS.")
    parser.add_argument(
        "--min-depth",
        type=float,
        default=0.20,
        help="Minimum accepted depth in meters.",
    )
    parser.add_argument(
        "--max-depth",
        type=float,
        default=1.50,
        help="Maximum accepted depth in meters.",
    )
    parser.add_argument(
        "--num-points",
        type=int,
        default=4096,
        help="Point count expected by SuperDec.",
    )
    parser.add_argument(
        "--min-points",
        type=int,
        default=1024,
        help="Skip inference if fewer points survive filtering.",
    )
    parser.add_argument(
        "--voxel-size",
        type=float,
        default=0.005,
        help="Voxel downsample size in meters before sampling.",
    )
    parser.add_argument(
        "--crop-bounds",
        type=float,
        nargs=6,
        metavar=("MIN_X", "MAX_X", "MIN_Y", "MAX_Y", "MIN_Z", "MAX_Z"),
        help="Optional crop box in the working frame.",
    )
    parser.add_argument(
        "--dbscan-eps",
        type=float,
        default=0.03,
        help="Largest-cluster extraction epsilon in meters. Set <= 0 to disable.",
    )
    parser.add_argument(
        "--dbscan-min-points",
        type=int,
        default=150,
        help="Minimum points per DBSCAN cluster.",
    )
    parser.add_argument(
        "--infer-every",
        type=int,
        default=5,
        help="Run SuperDec every N frames to keep the stream responsive.",
    )
    parser.add_argument(
        "--mesh-resolution",
        type=int,
        default=30,
        help="Superquadric mesh resolution for visualization.",
    )
    parser.add_argument(
        "--point-size",
        type=float,
        default=0.004,
        help="Viser point size.",
    )
    parser.add_argument(
        "--camera-to-world",
        type=str,
        help="Optional path to a 4x4 camera-to-world transform (.npy or text).",
    )
    parser.add_argument(
        "--z-up",
        action="store_true",
        help="Treat the working frame as z-up, like the existing scene loader.",
    )
    parser.add_argument(
        "--lm-optimization",
        action="store_true",
        help="Enable LM optimization in SuperDec.",
    )
    parser.add_argument(
        "--save-latest-input",
        type=str,
        help="Optional .npz path to keep overwriting with the latest filtered input cloud.",
    )
    return parser.parse_args()


def require_dependencies() -> None:
    missing = []
    if rs is None:
        missing.append("pyrealsense2")
    if o3d is None:
        missing.append("open3d")
    if missing:
        joined = ", ".join(missing)
        raise ImportError(
            f"Missing dependency: {joined}. Install them in the SuperDec environment "
            "before running this script."
        )


def load_camera_to_world(path: str | None) -> np.ndarray:
    if path is None:
        return np.eye(4, dtype=np.float32)

    transform_path = Path(path)
    if transform_path.suffix == ".npy":
        transform = np.load(transform_path)
    else:
        transform = np.loadtxt(transform_path)

    if transform.shape != (4, 4):
        raise ValueError(
            f"Expected a 4x4 camera-to-world transform, got shape {transform.shape}."
        )
    return np.asarray(transform, dtype=np.float32)


def load_model(args: argparse.Namespace) -> SuperDec:
    ckp_path = os.path.join(args.checkpoints_folder, args.checkpoint_file)
    config_path = os.path.join(args.checkpoints_folder, "config.yaml")
    if not os.path.isfile(ckp_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckp_path}")
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Config not found: {config_path}")

    checkpoint = torch.load(ckp_path, map_location=args.device, weights_only=False)
    configs = OmegaConf.load(config_path)

    model = SuperDec(configs.superdec).to(args.device)
    model.lm_optimization = args.lm_optimization
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def apply_transform(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    if points.size == 0:
        return points
    homogeneous = np.concatenate(
        [points, np.ones((points.shape[0], 1), dtype=points.dtype)], axis=1
    )
    transformed = homogeneous @ transform.T
    return transformed[:, :3]


def crop_points(points: np.ndarray, crop_bounds: list[float] | None) -> np.ndarray:
    if crop_bounds is None or points.size == 0:
        return points
    min_x, max_x, min_y, max_y, min_z, max_z = crop_bounds
    mask = (
        (points[:, 0] >= min_x)
        & (points[:, 0] <= max_x)
        & (points[:, 1] >= min_y)
        & (points[:, 1] <= max_y)
        & (points[:, 2] >= min_z)
        & (points[:, 2] <= max_z)
    )
    return points[mask]


def voxel_downsample(points: np.ndarray, voxel_size: float) -> np.ndarray:
    if voxel_size <= 0 or points.size == 0:
        return points
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    downsampled = pcd.voxel_down_sample(voxel_size)
    return np.asarray(downsampled.points, dtype=np.float32)


def largest_cluster(
    points: np.ndarray, eps: float, min_points: int, keep_min_points: int
) -> np.ndarray:
    if eps <= 0 or points.shape[0] < max(min_points, keep_min_points):
        return points

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    labels = np.asarray(
        pcd.cluster_dbscan(eps=eps, min_points=min_points, print_progress=False)
    )
    valid = labels >= 0
    if not np.any(valid):
        return points

    cluster_ids, counts = np.unique(labels[valid], return_counts=True)
    largest_id = cluster_ids[np.argmax(counts)]
    clustered = points[labels == largest_id]
    if clustered.shape[0] < keep_min_points:
        return points
    return clustered


def sample_points(points: np.ndarray, num_points: int) -> np.ndarray:
    if points.shape[0] == 0:
        return points
    replace = points.shape[0] < num_points
    indices = np.random.choice(points.shape[0], num_points, replace=replace)
    return np.asarray(points[indices], dtype=np.float32)


def superdec_prepare_points(points: np.ndarray, z_up: bool) -> tuple[np.ndarray, np.ndarray, float]:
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


def infer_frame(
    model: SuperDec,
    points_world: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, trimesh.Trimesh | None, np.ndarray, dict[str, float]]:
    prepared, translation, scale = superdec_prepare_points(points_world, args.z_up)
    points_tensor = torch.from_numpy(prepared).unsqueeze(0).to(args.device).float()

    started = time.perf_counter()
    with torch.no_grad():
        outdict = model(points_tensor)
        for key, value in outdict.items():
            if isinstance(value, torch.Tensor):
                outdict[key] = value.cpu()
        outdict = denormalize_outdict(
            outdict,
            np.asarray([translation], dtype=np.float32),
            np.asarray([scale], dtype=np.float32),
            args.z_up,
        )
        points_denorm = denormalize_points(
            points_tensor.cpu(),
            np.asarray([translation], dtype=np.float32),
            np.asarray([scale], dtype=np.float32),
            args.z_up,
        )
    infer_ms = (time.perf_counter() - started) * 1000.0

    pred_handler = PredictionHandler.from_outdict(outdict, points_denorm, ["live_frame"])
    segmented_pc = pred_handler.get_segmented_pcs()[0]
    meshes = pred_handler.get_meshes(resolution=args.mesh_resolution)
    mesh = meshes[0] if meshes else None
    metrics = {
        "infer_ms": infer_ms,
        "input_points": float(points_world.shape[0]),
    }
    return (
        np.asarray(segmented_pc.points),
        mesh,
        np.asarray(segmented_pc.colors),
        metrics,
    )


def build_realsense_stream(args: argparse.Namespace) -> tuple[rs.pipeline, list[object], rs.pointcloud]:
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.fps)
    pipeline.start(config)

    filters = [
        rs.decimation_filter(),
        rs.spatial_filter(),
        rs.temporal_filter(),
        rs.hole_filling_filter(),
    ]
    pointcloud = rs.pointcloud()
    return pipeline, filters, pointcloud


def depth_frame_to_points(
    depth_frame: rs.depth_frame,
    pointcloud: rs.pointcloud,
) -> np.ndarray:
    rs_points = pointcloud.calculate(depth_frame)
    vertices = np.asanyarray(rs_points.get_vertices()).view(np.float32).reshape(-1, 3)
    return np.asarray(vertices, dtype=np.float32)


def main() -> None:
    args = parse_args()
    require_dependencies()

    model = load_model(args)
    camera_to_world = load_camera_to_world(args.camera_to_world)
    server = viser.ViserServer()

    if args.z_up:
        server.scene.set_up_direction([0.0, 0.0, 1.0])
    else:
        server.scene.set_up_direction([0.0, 1.0, 0.0])

    @server.on_client_connect
    def _(client: viser.ClientHandle) -> None:
        client.camera.position = (0.8, 0.8, 0.8)
        client.camera.look_at = (0.0, 0.0, 0.0)

    pipeline, filters, pointcloud = build_realsense_stream(args)
    frame_idx = 0

    print("Streaming from RealSense. Open the Viser URL shown above to inspect results.")
    print("Press Ctrl+C to stop.")

    try:
        while True:
            frames = pipeline.wait_for_frames()
            depth_frame = frames.get_depth_frame()
            if not depth_frame:
                continue

            for filt in filters:
                depth_frame = filt.process(depth_frame)

            points = depth_frame_to_points(depth_frame, pointcloud)
            valid = np.isfinite(points).all(axis=1)
            valid &= points[:, 2] >= args.min_depth
            valid &= points[:, 2] <= args.max_depth
            points = points[valid]
            points = apply_transform(points, camera_to_world)
            points = crop_points(points, args.crop_bounds)
            points = voxel_downsample(points, args.voxel_size)
            points = largest_cluster(
                points,
                eps=args.dbscan_eps,
                min_points=args.dbscan_min_points,
                keep_min_points=args.min_points,
            )

            if points.shape[0] < args.min_points:
                frame_idx += 1
                continue

            sampled_points = sample_points(points, args.num_points)
            if args.save_latest_input:
                np.savez_compressed(args.save_latest_input, points=sampled_points)

            if frame_idx % args.infer_every != 0:
                frame_idx += 1
                continue

            segmented_points, mesh, segmented_colors, metrics = infer_frame(
                model, sampled_points, args
            )

            server.scene.add_point_cloud(
                "/input_pointcloud",
                points=sampled_points,
                colors=np.full_like(sampled_points, 0.7),
                point_size=args.point_size,
            )
            server.scene.add_point_cloud(
                "/segmented_pointcloud",
                points=segmented_points,
                colors=segmented_colors,
                point_size=args.point_size,
            )
            if mesh is not None:
                server.scene.add_mesh_trimesh("/superquadrics", mesh=mesh, visible=True)

            print(
                "frame=%d raw=%d sampled=%d infer_ms=%.1f"
                % (
                    frame_idx,
                    points.shape[0],
                    sampled_points.shape[0],
                    metrics["infer_ms"],
                )
            )
            frame_idx += 1
    except KeyboardInterrupt:
        print("\nStopping RealSense stream.")
    finally:
        pipeline.stop()


if __name__ == "__main__":
    main()

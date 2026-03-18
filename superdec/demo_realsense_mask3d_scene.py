from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import viser

from demo_realsense import (
    apply_transform,
    load_camera_to_world,
    load_model,
    require_dependencies,
)
from superdec.instance_pipeline import run_superdec_on_instances
from superdec.instance_sources.mask3d_adapter import (
    build_mask3d_command,
    format_mask3d_command,
    load_mask3d_scene_exports,
    run_mask3d_inference,
)

try:
    import pyrealsense2 as rs
except ImportError:  # pragma: no cover - dependency is optional at import time.
    rs = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream RealSense RGB-D, segment the scene with Mask3D, then fit SuperDec superquadrics per instance."
    )
    parser.add_argument("--checkpoints-folder", default="checkpoints/normalized")
    parser.add_argument("--checkpoint-file", default="ckpt.pt")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--min-depth", type=float, default=0.20)
    parser.add_argument("--max-depth", type=float, default=1.50)
    parser.add_argument("--voxel-size", type=float, default=0.005)
    parser.add_argument(
        "--crop-bounds",
        type=float,
        nargs=6,
        metavar=("MIN_X", "MAX_X", "MIN_Y", "MAX_Y", "MIN_Z", "MAX_Z"),
        help="Optional crop box in the working frame.",
    )
    parser.add_argument("--infer-every", type=int, default=30, help="Run Mask3D + SuperDec every N frames.")
    parser.add_argument("--min-scene-points", type=int, default=2048, help="Skip a frame if fewer points survive scene filtering.")
    parser.add_argument("--min-instance-points", type=int, default=1024, help="Minimum points required for an instance to reach SuperDec.")
    parser.add_argument("--num-points", type=int, default=4096, help="Point count sampled for each SuperDec instance inference.")
    parser.add_argument("--max-instances", type=int, default=12, help="Limit the number of Mask3D instances sent to SuperDec per frame.")
    parser.add_argument("--mesh-resolution", type=int, default=30)
    parser.add_argument("--point-size", type=float, default=0.004)
    parser.add_argument("--camera-to-world", type=str, help="Optional path to a 4x4 camera-to-world transform (.npy or text).")
    parser.add_argument("--z-up", action="store_true")
    parser.add_argument("--lm-optimization", action="store_true")
    parser.add_argument("--save-latest-scene", type=str, help="Optional .npz path to overwrite with the latest filtered RGB-D scene cloud.")

    parser.add_argument("--mask3d-root", default="../Mask3D", help="Path to the vendored Mask3D repo.")
    parser.add_argument("--mask3d-checkpoint", required=True, help="Mask3D checkpoint to use for instance segmentation.")
    parser.add_argument("--mask3d-python", default="python", help="Python executable for the Mask3D runtime.")
    parser.add_argument("--mask3d-dataset-name", default="scannet")
    parser.add_argument("--mask3d-experiment-name", default="superdec_mask3d_live")
    parser.add_argument("--mask3d-score-threshold", type=float, default=0.0)
    parser.add_argument(
        "--mask3d-extra-override",
        action="append",
        default=[],
        help="Additional Hydra overrides forwarded to Mask3D.",
    )
    parser.add_argument(
        "--scene-temp-path",
        default=str(Path(tempfile.gettempdir()) / "superdec_realsense_scene.npz"),
        help="Temporary scene file written before each Mask3D run.",
    )
    return parser.parse_args()


def build_realsense_rgbd_stream(
    args: argparse.Namespace,
) -> tuple[rs.pipeline, rs.align, list[object], rs.pointcloud]:
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.fps)
    config.enable_stream(rs.stream.color, args.width, args.height, rs.format.rgb8, args.fps)
    pipeline.start(config)

    align = rs.align(rs.stream.color)
    filters = [
        rs.decimation_filter(),
        rs.spatial_filter(),
        rs.temporal_filter(),
        rs.hole_filling_filter(),
    ]
    pointcloud = rs.pointcloud()
    return pipeline, align, filters, pointcloud


def frames_to_colored_points(
    depth_frame: rs.depth_frame,
    color_frame: rs.video_frame,
    pointcloud: rs.pointcloud,
) -> tuple[np.ndarray, np.ndarray]:
    pointcloud.map_to(color_frame)
    rs_points = pointcloud.calculate(depth_frame)

    vertices = np.asanyarray(rs_points.get_vertices()).view(np.float32).reshape(-1, 3)
    texcoords = np.asanyarray(rs_points.get_texture_coordinates()).view(np.float32).reshape(-1, 2)
    color_image = np.asanyarray(color_frame.get_data())

    height, width = color_image.shape[:2]
    valid_tex = (
        np.isfinite(texcoords).all(axis=1)
        & (texcoords[:, 0] >= 0.0)
        & (texcoords[:, 0] < 1.0)
        & (texcoords[:, 1] >= 0.0)
        & (texcoords[:, 1] < 1.0)
    )

    u = np.clip((texcoords[:, 0] * width).astype(np.int32), 0, width - 1)
    v = np.clip((texcoords[:, 1] * height).astype(np.int32), 0, height - 1)
    colors = color_image[v, u]

    return np.asarray(vertices, dtype=np.float32), np.asarray(colors, dtype=np.float32)


def remove_handle(handle) -> None:
    if handle is None:
        return
    if hasattr(handle, "remove"):
        handle.remove()
    elif hasattr(handle, "visible"):
        handle.visible = False


def replace_handle(active_handles: dict[str, object], name: str, handle: object) -> None:
    existing = active_handles.get(name)
    if existing is not None:
        remove_handle(existing)
    active_handles[name] = handle


def clear_except(active_handles: dict[str, object], keep_names: set[str]) -> None:
    stale_names = sorted(set(active_handles) - keep_names)
    for stale_name in stale_names:
        remove_handle(active_handles.pop(stale_name))


def main() -> None:
    args = parse_args()
    require_dependencies()

    model = load_model(args)
    camera_to_world = load_camera_to_world(args.camera_to_world)
    scene_temp_path = Path(args.scene_temp_path)
    scene_temp_path.parent.mkdir(parents=True, exist_ok=True)
    save_latest_scene = Path(args.save_latest_scene) if args.save_latest_scene else None
    if save_latest_scene is not None:
        save_latest_scene.parent.mkdir(parents=True, exist_ok=True)

    server = viser.ViserServer()
    if args.z_up:
        server.scene.set_up_direction([0.0, 0.0, 1.0])
    else:
        server.scene.set_up_direction([0.0, 1.0, 0.0])

    @server.on_client_connect
    def _(client: viser.ClientHandle) -> None:
        client.camera.position = (0.8, 0.8, 0.8)
        client.camera.look_at = (0.0, 0.0, 0.0)

    pipeline, align, filters, pointcloud = build_realsense_rgbd_stream(args)
    frame_idx = 0
    active_handles: dict[str, object] = {}

    print("Streaming RealSense RGB-D -> Mask3D -> SuperDec.")
    command_preview = build_mask3d_command(
        mask3d_root=args.mask3d_root,
        checkpoint=args.mask3d_checkpoint,
        input_glob=str(scene_temp_path.resolve()),
        experiment_name=args.mask3d_experiment_name,
        python_executable=args.mask3d_python,
        dataset_name=args.mask3d_dataset_name,
        extra_overrides=args.mask3d_extra_override,
    )
    print("Mask3D command template:")
    print("  " + format_mask3d_command(command_preview))
    print("Press Ctrl+C to stop.")

    try:
        while True:
            frames = pipeline.wait_for_frames()
            frames = align.process(frames)
            depth_frame = frames.get_depth_frame()
            color_frame = frames.get_color_frame()
            if not depth_frame or not color_frame:
                continue

            for filt in filters:
                depth_frame = filt.process(depth_frame)

            points, colors = frames_to_colored_points(depth_frame, color_frame, pointcloud)
            valid = np.isfinite(points).all(axis=1)
            valid &= np.isfinite(colors).all(axis=1)
            valid &= points[:, 2] >= args.min_depth
            valid &= points[:, 2] <= args.max_depth
            points = points[valid]
            colors = colors[valid]

            points = apply_transform(points, camera_to_world)
            if args.crop_bounds is not None:
                cropped_mask = (
                    (points[:, 0] >= args.crop_bounds[0])
                    & (points[:, 0] <= args.crop_bounds[1])
                    & (points[:, 1] >= args.crop_bounds[2])
                    & (points[:, 1] <= args.crop_bounds[3])
                    & (points[:, 2] >= args.crop_bounds[4])
                    & (points[:, 2] <= args.crop_bounds[5])
                )
                points = points[cropped_mask]
                colors = colors[cropped_mask]

            if args.voxel_size > 0 and points.size > 0:
                voxel_indices = np.floor(points / args.voxel_size).astype(np.int32)
                _, unique_indices = np.unique(voxel_indices, axis=0, return_index=True)
                unique_indices = np.sort(unique_indices)
                points = points[unique_indices]
                colors = colors[unique_indices]

            if points.shape[0] < args.min_scene_points:
                clear_except(active_handles, set())
                frame_idx += 1
                continue

            if save_latest_scene is not None:
                np.savez_compressed(
                    save_latest_scene,
                    points=points.astype(np.float32),
                    colors=colors.astype(np.float32),
                )

            if frame_idx % args.infer_every != 0:
                frame_idx += 1
                continue

            np.savez_compressed(scene_temp_path, points=points.astype(np.float32), colors=colors.astype(np.float32))

            mask3d_started = time.perf_counter()
            try:
                export_file = run_mask3d_inference(
                    mask3d_root=args.mask3d_root,
                    checkpoint=args.mask3d_checkpoint,
                    input_glob=str(scene_temp_path.resolve()),
                    experiment_name=args.mask3d_experiment_name,
                    scene_name=scene_temp_path.stem,
                    python_executable=args.mask3d_python,
                    dataset_name=args.mask3d_dataset_name,
                    extra_overrides=args.mask3d_extra_override,
                )
            except Exception as exc:
                print(f"frame={frame_idx} Mask3D failed: {exc}")
                frame_idx += 1
                continue
            mask3d_ms = (time.perf_counter() - mask3d_started) * 1000.0

            instances = load_mask3d_scene_exports(
                points,
                export_file,
                score_threshold=args.mask3d_score_threshold,
                min_points=args.min_instance_points,
            )
            if args.max_instances > 0:
                instances = instances[: args.max_instances]
            if not instances:
                replace_handle(
                    active_handles,
                    "/scene_pointcloud",
                    server.scene.add_point_cloud(
                        "/scene_pointcloud",
                        points=points,
                        colors=colors / 255.0,
                        point_size=args.point_size,
                    ),
                )
                clear_except(active_handles, {"/scene_pointcloud"})
                print(f"frame={frame_idx} no Mask3D instances survived filtering")
                frame_idx += 1
                continue

            superdec_started = time.perf_counter()
            predictions = run_superdec_on_instances(
                model,
                instances,
                device=args.device,
                z_up=args.z_up,
                mesh_resolution=args.mesh_resolution,
                num_points=args.num_points,
                min_points=args.min_instance_points,
            )
            superdec_ms = (time.perf_counter() - superdec_started) * 1000.0

            current_names = {"/scene_pointcloud"}
            replace_handle(
                active_handles,
                "/scene_pointcloud",
                server.scene.add_point_cloud(
                    "/scene_pointcloud",
                    points=points,
                    colors=colors / 255.0,
                    point_size=args.point_size,
                ),
            )

            for instance_idx, prediction in enumerate(predictions):
                base = f"/instances/{instance_idx:03d}"
                pc_name = f"{base}/segmented_pointcloud"
                mesh_name = f"{base}/superquadrics"
                current_names.add(pc_name)
                replace_handle(
                    active_handles,
                    pc_name,
                    server.scene.add_point_cloud(
                        pc_name,
                        points=prediction.segmented_points,
                        colors=prediction.segmented_colors,
                        point_size=args.point_size,
                    ),
                )
                if prediction.mesh is not None:
                    current_names.add(mesh_name)
                    replace_handle(
                        active_handles,
                        mesh_name,
                        server.scene.add_mesh_trimesh(
                            mesh_name,
                            mesh=prediction.mesh,
                            visible=True,
                        ),
                    )

            clear_except(active_handles, current_names)

            print(
                "frame=%d scene_pts=%d instances=%d mask3d_ms=%.1f superdec_ms=%.1f"
                % (
                    frame_idx,
                    points.shape[0],
                    len(predictions),
                    mask3d_ms,
                    superdec_ms,
                )
            )
            frame_idx += 1
    except KeyboardInterrupt:
        print("\nStopping RealSense Mask3D scene stream.")
    finally:
        pipeline.stop()


if __name__ == "__main__":
    main()

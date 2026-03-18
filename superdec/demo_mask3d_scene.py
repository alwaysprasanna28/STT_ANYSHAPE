from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
import viser
from omegaconf import OmegaConf

from superdec.instance_pipeline import run_superdec_on_instances
from superdec.instance_sources.mask3d_adapter import (
    build_mask3d_command,
    format_mask3d_command,
    load_mask3d_scene_exports,
    load_scene_points,
    run_mask3d_inference,
)
from superdec.superdec import SuperDec
from superdec.utils.instances_to_npz import save_instances_to_scene_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Mask3D instance exports through SuperDec one instance at a time."
    )
    parser.add_argument("--scene-path", required=True, help="Input scene file (.npz/.npy/.ply/.txt).")
    parser.add_argument("--checkpoints-folder", default="checkpoints/normalized")
    parser.add_argument("--checkpoint-file", default="ckpt.pt")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--mesh-resolution", type=int, default=30)
    parser.add_argument("--point-size", type=float, default=0.004)
    parser.add_argument("--num-points", type=int, default=4096)
    parser.add_argument("--min-instance-points", type=int, default=1024)
    parser.add_argument("--score-threshold", type=float, default=0.0)
    parser.add_argument("--z-up", action="store_true")
    parser.add_argument("--mask3d-export-file", help="Existing Mask3D export txt file to consume.")
    parser.add_argument("--run-mask3d", action="store_true", help="Invoke Mask3D before loading exports.")
    parser.add_argument("--mask3d-root", default="../Mask3D", help="Path to the cloned Mask3D repo.")
    parser.add_argument("--mask3d-checkpoint", help="Mask3D checkpoint to use when --run-mask3d is set.")
    parser.add_argument("--mask3d-python", default="python", help="Python executable for the Mask3D runtime.")
    parser.add_argument("--mask3d-dataset-name", default="scannet", help="Mask3D label family for arbitrary-scene inference.")
    parser.add_argument("--mask3d-experiment-name", default="superdec_mask3d")
    parser.add_argument(
        "--mask3d-extra-override",
        action="append",
        default=[],
        help="Additional Hydra overrides forwarded to Mask3D.",
    )
    parser.add_argument(
        "--export-scene-name",
        help="If set, save Mask3D instances as data/<scene>/pc_gt/*.npz for SuperDec's existing scene pipeline.",
    )
    return parser.parse_args()


def load_superdec_model(args: argparse.Namespace) -> SuperDec:
    checkpoint_path = os.path.join(args.checkpoints_folder, args.checkpoint_file)
    config_path = os.path.join(args.checkpoints_folder, "config.yaml")
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Config not found: {config_path}")

    checkpoint = torch.load(checkpoint_path, map_location=args.device, weights_only=False)
    configs = OmegaConf.load(config_path)
    model = SuperDec(configs.superdec).to(args.device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def main() -> None:
    args = parse_args()
    scene_points = load_scene_points(args.scene_path)
    scene_name = Path(args.scene_path).stem

    export_file = args.mask3d_export_file
    if args.run_mask3d:
        if not args.mask3d_checkpoint:
            raise ValueError("--mask3d-checkpoint is required when --run-mask3d is set.")
        command = build_mask3d_command(
            mask3d_root=args.mask3d_root,
            checkpoint=args.mask3d_checkpoint,
            input_glob=os.path.abspath(args.scene_path),
            experiment_name=args.mask3d_experiment_name,
            python_executable=args.mask3d_python,
            dataset_name=args.mask3d_dataset_name,
            extra_overrides=args.mask3d_extra_override,
        )
        print("Running Mask3D command:")
        print("  " + format_mask3d_command(command))
        export_file = run_mask3d_inference(
            mask3d_root=args.mask3d_root,
            checkpoint=args.mask3d_checkpoint,
            input_glob=os.path.abspath(args.scene_path),
            experiment_name=args.mask3d_experiment_name,
            scene_name=scene_name,
            python_executable=args.mask3d_python,
            dataset_name=args.mask3d_dataset_name,
            extra_overrides=args.mask3d_extra_override,
        )
    elif not export_file:
        raise ValueError("Provide --mask3d-export-file or pass --run-mask3d.")

    instances = load_mask3d_scene_exports(
        scene_points,
        export_file,
        score_threshold=args.score_threshold,
        min_points=args.min_instance_points,
    )
    if not instances:
        raise RuntimeError("Mask3D returned no instances after filtering.")

    if args.export_scene_name:
        output_dir = save_instances_to_scene_dir(
            scene_points,
            export_file,
            scene_name=args.export_scene_name,
            score_threshold=args.score_threshold,
            min_points=args.min_instance_points,
        )
        print(f"Saved instance clouds to {output_dir}")

    model = load_superdec_model(args)
    predictions = run_superdec_on_instances(
        model,
        instances,
        device=args.device,
        z_up=args.z_up,
        mesh_resolution=args.mesh_resolution,
        num_points=args.num_points,
        min_points=args.min_instance_points,
    )

    server = viser.ViserServer()
    if args.z_up:
        server.scene.set_up_direction([0.0, 0.0, 1.0])
    else:
        server.scene.set_up_direction([0.0, 1.0, 0.0])

    server.scene.add_point_cloud(
        "/scene_pointcloud",
        points=scene_points,
        colors=np.full_like(scene_points, 0.7),
        point_size=args.point_size,
    )

    for prediction in predictions:
        node = f"/instances/{prediction.instance.instance_id}"
        server.scene.add_point_cloud(
            f"{node}/segmented_pointcloud",
            points=prediction.segmented_points,
            colors=prediction.segmented_colors,
            point_size=args.point_size,
        )
        if prediction.mesh is not None:
            server.scene.add_mesh_trimesh(f"{node}/superquadrics", mesh=prediction.mesh, visible=True)

    @server.on_client_connect
    def _(client: viser.ClientHandle) -> None:
        client.camera.position = (0.8, 0.8, 0.8)
        client.camera.look_at = (0.0, 0.0, 0.0)

    print(f"Loaded {len(instances)} Mask3D instances and {len(predictions)} SuperDec decompositions.")
    while True:
        time.sleep(10.0)


if __name__ == "__main__":
    main()

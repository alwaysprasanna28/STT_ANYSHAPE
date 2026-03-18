from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from superdec.instance_sources.mask3d_adapter import load_mask3d_scene_exports, load_scene_points


def save_instances_to_scene_dir(
    scene_points: np.ndarray,
    export_file: str | Path,
    *,
    scene_name: str,
    output_root: str | Path = "data",
    score_threshold: float = 0.0,
    min_points: int = 1024,
) -> Path:
    instances = load_mask3d_scene_exports(
        scene_points,
        export_file,
        score_threshold=score_threshold,
        min_points=min_points,
    )
    output_dir = Path(output_root) / scene_name / "pc_gt"
    output_dir.mkdir(parents=True, exist_ok=True)

    for instance in instances:
        output_path = output_dir / f"{instance.instance_id}.npz"
        np.savez_compressed(
            output_path,
            points=np.asarray(instance.points, dtype=np.float32),
            score=np.asarray(instance.score if instance.score is not None else -1.0, dtype=np.float32),
            label=np.asarray(instance.label if instance.label is not None else -1, dtype=np.int32),
        )
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert Mask3D instance exports into SuperDec pc_gt/*.npz files.")
    parser.add_argument("--scene-path", required=True, help="Scene file used by Mask3D (.npz/.npy/.ply/.txt).")
    parser.add_argument("--export-file", required=True, help="Mask3D export txt file for that scene.")
    parser.add_argument("--scene-name", required=True, help="Output scene name under data/<scene>/pc_gt.")
    parser.add_argument("--output-root", default="data", help="Root folder for SuperDec scene data.")
    parser.add_argument("--score-threshold", type=float, default=0.0, help="Discard Mask3D instances below this score.")
    parser.add_argument("--min-points", type=int, default=1024, help="Discard Mask3D instances below this point count.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scene_points = load_scene_points(args.scene_path)
    output_dir = save_instances_to_scene_dir(
        scene_points,
        args.export_file,
        scene_name=args.scene_name,
        output_root=args.output_root,
        score_threshold=args.score_threshold,
        min_points=args.min_points,
    )
    print(f"Saved Mask3D instances to {output_dir}")


if __name__ == "__main__":
    main()

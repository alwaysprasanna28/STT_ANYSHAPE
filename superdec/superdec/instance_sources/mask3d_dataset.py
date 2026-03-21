from __future__ import annotations

import glob
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import yaml
from torch.utils.data import Dataset


VALID_CLASS_IDS_20 = (
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
    11, 12, 14, 16, 24, 28, 33, 34, 36, 39,
)

CLASS_LABELS_20 = (
    "wall", "floor", "cabinet", "bed", "chair", "sofa", "table", "door", "window", "bookshelf",
    "picture", "counter", "desk", "curtain", "refrigerator", "shower curtain", "toilet", "sink", "bathtub", "otherfurniture",
)

SCANNET_COLOR_MAP_20 = {
    0: (0.0, 0.0, 0.0),
    1: (174.0, 199.0, 232.0),
    2: (152.0, 223.0, 138.0),
    3: (31.0, 119.0, 180.0),
    4: (255.0, 187.0, 120.0),
    5: (188.0, 189.0, 34.0),
    6: (140.0, 86.0, 75.0),
    7: (255.0, 152.0, 150.0),
    8: (214.0, 39.0, 40.0),
    9: (197.0, 176.0, 213.0),
    10: (148.0, 103.0, 189.0),
    11: (196.0, 156.0, 148.0),
    12: (23.0, 190.0, 207.0),
    14: (247.0, 182.0, 210.0),
    16: (219.0, 219.0, 141.0),
    24: (255.0, 127.0, 14.0),
    28: (158.0, 218.0, 229.0),
    33: (44.0, 160.0, 44.0),
    34: (112.0, 128.0, 144.0),
    36: (227.0, 119.0, 194.0),
    39: (82.0, 84.0, 163.0),
}

VALID_CLASS_IDS_200 = (
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 21, 22,
    23, 24, 26, 27, 28, 29, 31, 32, 33, 34, 35, 36, 38, 39, 40, 41, 42, 44, 45, 46,
    47, 48, 49, 50, 51, 52, 54, 55, 56, 57, 58, 59, 62, 63, 64, 65, 66, 67, 68, 69,
    70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 82, 84, 86, 87, 88, 89, 90, 93, 95,
    96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 110, 112, 115, 116, 118, 120, 121, 122,
    125, 128, 130, 131, 132, 134, 136, 138, 139, 140, 141, 145, 148, 154, 155, 156, 157, 159, 161, 163,
    165, 166, 168, 169, 170, 177, 180, 185, 188, 191, 193, 195, 202, 208, 213, 214, 221, 229, 230, 232,
    233, 242, 250, 261, 264, 276, 283, 286, 300, 304, 312, 323, 325, 331, 342, 356, 370, 392, 395, 399,
)

CLASS_LABELS_200 = (
    "wall", "chair", "floor", "table", "door", "couch", "cabinet", "shelf", "desk", "office chair",
    "bed", "pillow", "sink", "picture", "window", "toilet", "bookshelf", "monitor", "curtain", "book",
    "armchair", "coffee table", "box", "refrigerator", "lamp", "kitchen cabinet", "towel", "clothes", "tv", "nightstand",
    "counter", "dresser", "stool", "cushion", "plant", "ceiling", "bathtub", "end table", "dining table", "keyboard",
    "bag", "backpack", "toilet paper", "printer", "tv stand", "whiteboard", "blanket", "shower curtain", "trash can", "closet",
    "stairs", "microwave", "stove", "shoe", "computer tower", "bottle", "bin", "ottoman", "bench", "board",
    "washing machine", "mirror", "copier", "basket", "sofa chair", "file cabinet", "fan", "laptop", "shower", "paper",
    "person", "paper towel dispenser", "oven", "blinds", "rack", "plate", "blackboard", "piano", "suitcase", "rail",
    "radiator", "recycling bin", "container", "wardrobe", "soap dispenser", "telephone", "bucket", "clock", "stand", "light",
    "laundry basket", "pipe", "clothes dryer", "guitar", "toilet paper holder", "seat", "speaker", "column", "bicycle", "ladder",
    "bathroom stall", "shower wall", "cup", "jacket", "storage bin", "coffee maker", "dishwasher", "paper towel roll", "machine", "mat",
    "windowsill", "bar", "toaster", "bulletin board", "ironing board", "fireplace", "soap dish", "kitchen counter", "doorframe", "toilet paper dispenser",
    "mini fridge", "fire extinguisher", "ball", "hat", "shower curtain rod", "water cooler", "paper cutter", "tray", "shower door", "pillar",
    "ledge", "toaster oven", "mouse", "toilet seat cover dispenser", "furniture", "cart", "storage container", "scale", "tissue box", "light switch",
    "crate", "power outlet", "decoration", "sign", "projector", "closet door", "vacuum cleaner", "candle", "plunger", "stuffed animal",
    "headphones", "dish rack", "broom", "guitar case", "range hood", "dustpan", "hair dryer", "water bottle", "handicap bar", "purse",
    "vent", "shower floor", "water pitcher", "mailbox", "bowl", "paper bag", "alarm clock", "music stand", "projector screen", "divider",
    "laundry detergent", "bathroom counter", "object", "bathroom vanity", "closet wall", "laundry hamper", "bathroom stall door", "ceiling light", "trash bin", "dumbbell",
    "stair rail", "tube", "bathroom cabinet", "cd case", "closet rod", "coffee kettle", "structure", "shower head", "keyboard piano", "case of water bottles",
    "coat rack", "storage organizer", "folded chair", "fire alarm", "power strip", "calendar", "poster", "potted plant", "luggage", "mattress",
)

SCANNET_COLOR_MEAN_STD = (
    (0.47793125906962, 0.4303257521323044, 0.3749598901421883),
    (0.2834475483823543, 0.27566157565723015, 0.27018971370874995),
)


def _resolve_input_paths(input_glob: str) -> List[Path]:
    path = Path(input_glob)
    if path.exists():
        if path.is_dir():
            candidates = sorted(
                p for p in path.iterdir() if p.suffix.lower() in {".npz", ".npy", ".ply", ".txt", ".xyz"}
            )
        else:
            candidates = [path]
    else:
        candidates = sorted(Path(p) for p in glob.glob(input_glob))
    if not candidates:
        raise FileNotFoundError(f"No scene files matched: {input_glob}")
    return candidates


def _load_scene(path: Path):
    suffix = path.suffix.lower()
    if suffix == ".npz":
        data = np.load(path)
        points = np.asarray(data["points"], dtype=np.float32)
        colors = data["colors"] if "colors" in data else None
        normals = data["normals"] if "normals" in data else None
    elif suffix == ".npy":
        array = np.asarray(np.load(path), dtype=np.float32)
        if array.ndim != 2 or array.shape[1] < 3:
            raise ValueError(f"Expected Nx3+ array in {path}, got shape {array.shape}")
        points = array[:, :3]
        colors = array[:, 3:6] if array.shape[1] >= 6 else None
        normals = array[:, 6:9] if array.shape[1] >= 9 else None
    elif suffix in {".txt", ".xyz"}:
        array = np.asarray(np.loadtxt(path), dtype=np.float32)
        if array.ndim != 2 or array.shape[1] < 3:
            raise ValueError(f"Expected Nx3+ text array in {path}, got shape {array.shape}")
        points = array[:, :3]
        colors = array[:, 3:6] if array.shape[1] >= 6 else None
        normals = array[:, 6:9] if array.shape[1] >= 9 else None
    elif suffix == ".ply":
        import trimesh

        mesh = trimesh.load(path, process=False)
        if not hasattr(mesh, "vertices"):
            raise ValueError(f"Unsupported PLY content in {path}")
        points = np.asarray(mesh.vertices, dtype=np.float32)
        colors = None
        normals = None
        if hasattr(mesh, "visual") and hasattr(mesh.visual, "vertex_colors"):
            vertex_colors = np.asarray(mesh.visual.vertex_colors)
            if len(vertex_colors) == len(points):
                colors = vertex_colors[:, :3].astype(np.float32)
        if hasattr(mesh, "vertex_normals"):
            vertex_normals = np.asarray(mesh.vertex_normals)
            if len(vertex_normals) == len(points):
                normals = vertex_normals.astype(np.float32)
    else:
        raise ValueError(f"Unsupported scene file format: {path}")

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"Expected Nx3 points in {path}, got shape {points.shape}")
    return points, colors, normals


def _normalize_colors(colors: np.ndarray, mean_std):
    mean, std = mean_std
    colors = colors.astype(np.float32) / 255.0
    return (colors - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)


def _resolve_color_mean_std(color_mean_std):
    if isinstance(color_mean_std, (str, Path)) and Path(str(color_mean_std)).exists():
        with Path(color_mean_std).open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle)
        return tuple(loaded["mean"]), tuple(loaded["std"])

    if isinstance(color_mean_std, dict):
        return tuple(color_mean_std["mean"]), tuple(color_mean_std["std"])

    if len(color_mean_std) == 2 and len(color_mean_std[0]) == 3 and len(color_mean_std[1]) == 3:
        return color_mean_std[0], color_mean_std[1]

    raise ValueError("color_mean_std must be a YAML path, {'mean','std'} dict, or ((r,g,b),(r,g,b)) tuple")


class ArbitrarySceneDataset(Dataset):
    def __init__(
        self,
        input_glob: str,
        dataset_name: str = "scannet",
        mode: str = "test",
        add_colors: bool = True,
        add_normals: bool = False,
        add_raw_coordinates: bool = True,
        ignore_label: int = 255,
        num_labels: int = 20,
        filter_out_classes=None,
        label_offset: int = 2,
        color_mean_std=SCANNET_COLOR_MEAN_STD,
        **_: object,
    ):
        self.dataset_name = dataset_name
        self.mode = mode
        self.add_colors = add_colors
        self.add_normals = add_normals
        self.add_raw_coordinates = add_raw_coordinates
        self.ignore_label = ignore_label
        self.num_labels = num_labels
        self.filter_out_classes = filter_out_classes or []
        self.label_offset = label_offset
        self.color_mean_std = _resolve_color_mean_std(color_mean_std)

        self.paths = _resolve_input_paths(input_glob)
        self._data = [{"filepath": str(path), "name": path.stem} for path in self.paths]
        self.data_dir = [str(self.paths[0].parent)]
        self.color_map, self._labels = self._build_label_info(dataset_name)

    def _build_label_info(self, dataset_name: str):
        if dataset_name == "scannet":
            keys = VALID_CLASS_IDS_20
            names = CLASS_LABELS_20
            color_map = dict(SCANNET_COLOR_MAP_20)
        elif dataset_name == "scannet200":
            keys = VALID_CLASS_IDS_200
            names = CLASS_LABELS_200
            color_map = dict(SCANNET_COLOR_MAP_20)
        else:
            raise ValueError(
                f"Unsupported dataset_name={dataset_name!r}. Only 'scannet' and 'scannet200' are supported."
            )

        labels = {
            int(key): {"name": name, "validation": True}
            for key, name in zip(keys, names)
        }
        return color_map, labels

    def __len__(self):
        return len(self._data)

    def __getitem__(self, idx: int):
        entry = self._data[idx]
        points, colors, normals = _load_scene(Path(entry["filepath"]))

        if colors is None:
            colors = np.full((points.shape[0], 3), 127.5, dtype=np.float32)
        else:
            colors = np.asarray(colors, dtype=np.float32)
            if colors.max(initial=0.0) <= 1.0:
                colors = colors * 255.0

        if normals is None:
            normals = np.zeros((points.shape[0], 3), dtype=np.float32)
        else:
            normals = np.asarray(normals, dtype=np.float32)

        features = []
        if self.add_colors:
            features.append(_normalize_colors(colors, self.color_mean_std))
        if self.add_normals:
            features.append(normals.astype(np.float32))
        if self.add_raw_coordinates:
            features.append(points.astype(np.float32))
        if not features:
            raise ValueError("At least one feature channel must be enabled.")

        point_segments = np.arange(points.shape[0], dtype=np.int32)[:, None]
        return (
            points.astype(np.float32),
            np.hstack(features).astype(np.float32),
            point_segments,
            entry["name"],
            colors.astype(np.float32),
            normals.astype(np.float32),
            points.astype(np.float32),
            idx,
        )

    @property
    def data(self):
        return self._data

    @property
    def label_info(self):
        return self._labels

    def map2color(self, labels):
        labels = np.asarray(labels).reshape(-1)
        colors = np.zeros((labels.shape[0], 3), dtype=np.float32)
        for i, label in enumerate(labels):
            colors[i] = self.color_map.get(int(label), (255.0, 255.0, 255.0))
        return colors

    def _remap_model_output(self, output):
        output = np.asarray(output)
        remapped = output.copy()
        for i, key in enumerate(self.label_info.keys()):
            remapped[output == i] = key
        return remapped

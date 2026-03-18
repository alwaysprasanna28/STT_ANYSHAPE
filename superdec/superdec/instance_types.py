from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class InstanceCloud:
    instance_id: str
    points: np.ndarray
    score: float | None = None
    label: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class InstancePrediction:
    instance: InstanceCloud
    segmented_points: np.ndarray
    segmented_colors: np.ndarray
    mesh: Any | None
    infer_ms: float

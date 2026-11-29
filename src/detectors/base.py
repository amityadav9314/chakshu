from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass
class Detections:
    """Boxes in original-frame pixel coordinates."""

    xyxy: np.ndarray  # (N, 4) float32
    confidence: np.ndarray  # (N,) float32
    class_id: np.ndarray  # (N,) int64

    @classmethod
    def empty(cls) -> "Detections":
        return cls(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64))

    def __len__(self) -> int:
        return len(self.xyxy)


class Detector(Protocol):
    name: str
    class_names: dict[int, str]

    def detect(self, frame_bgr: np.ndarray) -> Detections: ...

"""Ultralytics detector for .pt / .onnx / other exported weights on GPU (CUDA, ROCm, MPS) or CPU."""

import os
import platform
from pathlib import Path

import numpy as np

from src.detectors.base import Detections


def configure_rocm_env() -> None:
    """RDNA 3 cards (e.g. RX 7800 XT) need this set before torch initialises ROCm."""
    if platform.system() == "Linux":
        os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "11.0.0")


def ultralytics_available() -> bool:
    try:
        import ultralytics  # noqa: F401
    except ImportError:
        return False
    return True


def default_torch_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class UltralyticsDetector:
    def __init__(
        self,
        model_path: Path | str,
        conf: float = 0.35,
        iou: float = 0.5,
        classes: tuple[int, ...] | None = (0,),
        imgsz: int = 640,
        device: str | None = None,
    ):
        configure_rocm_env()
        from ultralytics import YOLO

        self.model = YOLO(str(model_path), task="detect")
        self.device = device or default_torch_device()
        self.conf, self.iou, self.imgsz = conf, iou, imgsz
        self.classes = list(classes) if classes is not None else None
        self.name = f"Ultralytics {self.device} ({Path(model_path).name})"
        self.class_names = dict(self.model.names)

    def detect(self, frame_bgr: np.ndarray) -> Detections:
        result = self.model.predict(
            frame_bgr,
            conf=self.conf,
            iou=self.iou,
            classes=self.classes,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )[0]
        boxes = result.boxes
        if boxes is None or not len(boxes):
            return Detections.empty()
        return Detections(
            boxes.xyxy.cpu().numpy().astype(np.float32),
            boxes.conf.cpu().numpy().astype(np.float32),
            boxes.cls.cpu().numpy().astype(np.int64),
        )

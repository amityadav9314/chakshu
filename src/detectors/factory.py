"""
Pick a detector backend.

auto (default):
    1. Edge TPU  - if a Coral is plugged in and models/<prefix>_edgetpu.tflite exists
    2. Ultralytics on GPU/CPU - if ultralytics is installed (trained best.pt, else COCO yolov8n.pt)
    3. TFLite on CPU - models/<prefix>_int8.tflite (e.g. Raspberry Pi without a Coral)

<prefix> is "chakshu" for the person model and "chakshu_coco80" for the 80-class model.
"""

from pathlib import Path

from rich.console import Console

from src.constants import MODELS_DIR, PRETRAINED_WEIGHTS, TRAINED_WEIGHTS
from src.detectors.base import Detector
from src.detectors.tflite_backend import (
    TFLiteDetector,
    edgetpu_available,
    is_edgetpu_model,
    tflite_runtime_available,
)
from src.detectors.ultralytics_backend import UltralyticsDetector, ultralytics_available

console = Console()

BACKENDS = ("auto", "edgetpu", "tflite", "ultralytics")
PERSON_PREFIX = "chakshu"
COCO80_PREFIX = "chakshu_coco80"


def edgetpu_model(prefix: str = PERSON_PREFIX) -> Path:
    return MODELS_DIR / f"{prefix}_edgetpu.tflite"


def int8_model(prefix: str = PERSON_PREFIX) -> Path:
    return MODELS_DIR / f"{prefix}_int8.tflite"


EDGETPU_MODEL = edgetpu_model()
INT8_MODEL = int8_model()


def default_ultralytics_model() -> Path:
    return TRAINED_WEIGHTS if TRAINED_WEIGHTS.exists() else PRETRAINED_WEIGHTS


def backend_for_model(model: Path) -> str:
    if model.suffix == ".tflite":
        return "edgetpu" if is_edgetpu_model(model) else "tflite"
    return "ultralytics"


def resolve_backend(
    model: Path | None,
    tpu_device: str | None = None,
    prefix: str = PERSON_PREFIX,
    ultralytics_model: Path | None = None,
) -> tuple[str, Path]:
    """Choose (backend, model) for --backend auto."""
    if model is not None:
        backend = backend_for_model(model)
        if backend == "edgetpu" and not edgetpu_available(tpu_device):
            raise RuntimeError(
                f"{model.name} needs a Coral Edge TPU, but none was found (is it plugged in and libedgetpu installed?)"
            )
        return backend, model

    tpu_model, cpu_model = edgetpu_model(prefix), int8_model(prefix)
    if tpu_model.exists() and edgetpu_available(tpu_device):
        return "edgetpu", tpu_model
    if ultralytics_available():
        if tpu_model.exists():
            console.print("[yellow]No Edge TPU detected; falling back to Ultralytics on GPU/CPU[/yellow]")
        return "ultralytics", ultralytics_model or default_ultralytics_model()
    if cpu_model.exists() and tflite_runtime_available():
        if tpu_model.exists():
            console.print("[yellow]No Edge TPU detected; falling back to TFLite on CPU[/yellow]")
        return "tflite", cpu_model
    raise RuntimeError(
        "No usable backend. Either install the training extras (`make setup`) for GPU/CPU inference, "
        f"or install `make setup-edge` and export {cpu_model.name} / {tpu_model.name} into {MODELS_DIR}."
    )


def create_detector(
    backend: str = "auto",
    model: Path | None = None,
    conf: float = 0.35,
    iou: float = 0.5,
    classes: tuple[int, ...] | None = (0,),
    imgsz: int = 640,
    device: str | None = None,
    tpu_device: str | None = None,
    prefix: str = PERSON_PREFIX,
    ultralytics_model: Path | None = None,
) -> Detector:
    if backend == "auto":
        backend, model = resolve_backend(model, tpu_device, prefix, ultralytics_model)
    if model is None:
        model = {
            "edgetpu": edgetpu_model(prefix),
            "tflite": int8_model(prefix),
        }.get(backend) or ultralytics_model or default_ultralytics_model()

    if backend == "edgetpu":
        return TFLiteDetector(model, use_edgetpu=True, conf=conf, iou=iou, classes=classes, tpu_device=tpu_device)
    if backend == "tflite":
        return TFLiteDetector(model, use_edgetpu=False, conf=conf, iou=iou, classes=classes)
    if backend == "ultralytics":
        return UltralyticsDetector(model, conf=conf, iou=iou, classes=classes, imgsz=imgsz, device=device)
    raise ValueError(f"Unknown backend {backend!r}; choose from {BACKENDS}")

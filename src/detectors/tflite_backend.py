"""
TFLite detector: runs int8 YOLO models on CPU, or *_edgetpu.tflite models on a Google Coral Edge TPU.

Needs a TFLite runtime (tflite_runtime, ai_edge_litert or tensorflow). The Edge TPU additionally
needs the libedgetpu driver installed on the host.
"""

import ast
import ctypes
import os
import platform
import zipfile
from pathlib import Path

import cv2
import numpy as np

from src.detectors.base import Detections
from src.detectors.postprocess import decode_yolo, letterbox, scale_to_frame

EDGETPU_LIBRARY = {
    "Darwin": "libedgetpu.1.dylib",
    "Windows": "edgetpu.dll",
}.get(platform.system(), "libedgetpu.so.1")


def load_tflite_runtime():
    """Return (Interpreter, load_delegate) from whichever TFLite runtime is installed."""
    try:
        from tflite_runtime.interpreter import Interpreter, load_delegate
    except ImportError:
        try:
            from ai_edge_litert.interpreter import Interpreter, load_delegate
        except ImportError:
            try:
                import tensorflow as tf
            except ImportError as e:
                raise ImportError(
                    "No TFLite runtime found. Install one with `make setup-edge` (ai-edge-litert) "
                    "or `pip install tflite-runtime`."
                ) from e
            Interpreter, load_delegate = tf.lite.Interpreter, tf.lite.experimental.load_delegate
    return Interpreter, load_delegate


def tflite_runtime_available() -> bool:
    try:
        load_tflite_runtime()
    except ImportError:
        return False
    return True


_delegates: dict[str | None, object] = {}


def load_edgetpu_delegate(device: str | None = None):
    """Load (once) the Edge TPU delegate. Raises ValueError/OSError if the driver or the device is missing.

    device: None for the first TPU found, or e.g. "usb", "usb:0", "pci:0".
    """
    if device not in _delegates:
        # Fail fast on a missing driver: ai_edge_litert's Delegate prints a spurious traceback when dlopen fails.
        ctypes.CDLL(EDGETPU_LIBRARY)
        _, load_delegate = load_tflite_runtime()
        options = {"device": device} if device else {}
        _delegates[device] = load_delegate(EDGETPU_LIBRARY, options)
    return _delegates[device]


def edgetpu_available(device: str | None = None) -> bool:
    try:
        load_edgetpu_delegate(device)
    except (ImportError, ValueError, OSError, RuntimeError):
        return False
    return True


def is_edgetpu_model(path: Path | str) -> bool:
    return Path(path).stem.endswith("_edgetpu")


def read_class_names(model_path: Path) -> dict[int, str]:
    """Class names from the metadata Ultralytics appends to exported .tflite files (a small zip)."""
    try:
        with zipfile.ZipFile(model_path) as zf:
            metadata = ast.literal_eval(zf.read(zf.namelist()[0]).decode("utf-8"))
        return {int(k): str(v) for k, v in metadata["names"].items()}
    except (zipfile.BadZipFile, KeyError, IndexError, ValueError, SyntaxError):
        return {}


class TFLiteDetector:
    def __init__(
        self,
        model_path: Path | str,
        use_edgetpu: bool,
        conf: float = 0.35,
        iou: float = 0.5,
        classes: tuple[int, ...] | None = (0,),
        tpu_device: str | None = None,
        num_threads: int | None = None,
    ):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(model_path)
        if is_edgetpu_model(model_path) and not use_edgetpu:
            raise ValueError(f"{model_path.name} is compiled for the Edge TPU; use the *_int8.tflite model on CPU")

        Interpreter, _ = load_tflite_runtime()
        if use_edgetpu:
            self.interpreter = Interpreter(
                model_path=str(model_path), experimental_delegates=[load_edgetpu_delegate(tpu_device)]
            )
            self.name = f"Edge TPU ({model_path.name})"
        else:
            self.interpreter = Interpreter(model_path=str(model_path), num_threads=num_threads or os.cpu_count())
            self.name = f"TFLite CPU ({model_path.name})"
        self.interpreter.allocate_tensors()

        self.input = self.interpreter.get_input_details()[0]
        outputs = self.interpreter.get_output_details()
        self.output = max(outputs, key=lambda d: int(np.prod(d["shape"])))
        _, self.in_h, self.in_w, _ = self.input["shape"]
        self.conf, self.iou, self.classes = conf, iou, classes
        self.class_names = read_class_names(model_path)

    def _quantize_input(self, rgb: np.ndarray) -> np.ndarray:
        x = rgb.astype(np.float32) / 255.0
        dtype = self.input["dtype"]
        if dtype in (np.int8, np.uint8):
            scale, zero_point = self.input["quantization"]
            if scale:
                x = x / scale + zero_point
            info = np.iinfo(dtype)
            x = np.round(x).clip(info.min, info.max)
        return x.astype(dtype)[None]

    def _dequantize_output(self, y: np.ndarray) -> np.ndarray:
        if y.dtype in (np.int8, np.uint8):
            scale, zero_point = self.output["quantization"]
            return (y.astype(np.float32) - zero_point) * scale
        return y

    def detect(self, frame_bgr: np.ndarray) -> Detections:
        padded, ratio, pad = letterbox(frame_bgr, (self.in_h, self.in_w))
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        self.interpreter.set_tensor(self.input["index"], self._quantize_input(rgb))
        self.interpreter.invoke()
        raw = self._dequantize_output(self.interpreter.get_tensor(self.output["index"]))
        dets = decode_yolo(raw, (self.in_h, self.in_w), self.conf, self.iou, self.classes)
        return scale_to_frame(dets, ratio, pad, frame_bgr.shape[:2])

"""
Pre/post-processing for raw YOLO (v8/11) outputs, used by the TFLite and Edge TPU backends
so they do not need PyTorch or Ultralytics at runtime.
"""

import cv2
import numpy as np

from src.detectors.base import Detections

PAD_VALUE = 114
MAX_WH = 7680  # offset that separates classes for class-aware NMS


def letterbox(img: np.ndarray, new_hw: tuple[int, int]) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize keeping aspect ratio and pad to new_hw, like Ultralytics' LetterBox(auto=False).

    Returns the padded image, the scale ratio and the (left, top) padding.
    """
    h, w = img.shape[:2]
    new_h, new_w = new_hw
    r = min(new_h / h, new_w / w)
    unpad_w, unpad_h = round(w * r), round(h * r)
    dw, dh = (new_w - unpad_w) / 2, (new_h - unpad_h) / 2
    if (w, h) != (unpad_w, unpad_h):
        img = cv2.resize(img, (unpad_w, unpad_h), interpolation=cv2.INTER_LINEAR)
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(PAD_VALUE,) * 3)
    return img, r, (left, top)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Greedy NMS on xyxy boxes; returns kept indices sorted by descending score."""
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        iw = (np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest])).clip(0)
        ih = (np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest])).clip(0)
        inter = iw * ih
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_threshold]
    return np.asarray(keep, dtype=np.int64)


def _xywh_to_xyxy(xywh: np.ndarray) -> np.ndarray:
    xyxy = np.empty_like(xywh)
    xyxy[:, :2] = xywh[:, :2] - xywh[:, 2:] / 2
    xyxy[:, 2:] = xywh[:, :2] + xywh[:, 2:] / 2
    return xyxy


def decode_yolo(
    output: np.ndarray,
    input_hw: tuple[int, int],
    conf_threshold: float,
    iou_threshold: float,
    classes: tuple[int, ...] | None = None,
    max_det: int = 300,
) -> Detections:
    """Decode a raw YOLO head into boxes in model-input pixel coordinates.

    Handles the standard (1, 4 + num_classes, N) head and end-to-end (1, N, 6) heads.
    TFLite/Edge TPU exports emit box coordinates normalized to 0-1; those are detected and scaled.
    """
    out = np.asarray(output, dtype=np.float32)
    if out.ndim == 3:
        out = out[0]
    in_h, in_w = input_hw

    if out.shape[-1] == 6 and out.shape[0] != 6:
        boxes, conf, cls = out[:, :4].copy(), out[:, 4], out[:, 5].astype(np.int64)
        end_to_end = True
    else:
        if out.shape[0] < out.shape[1]:
            out = out.T  # -> (N, 4 + num_classes)
        boxes, scores = out[:, :4], out[:, 4:]
        cls = scores.argmax(1)
        conf = scores[np.arange(len(scores)), cls]
        end_to_end = False

    mask = conf >= conf_threshold
    if classes is not None:
        mask &= np.isin(cls, classes)
    boxes, conf, cls = boxes[mask], conf[mask], cls[mask]
    if not len(boxes):
        return Detections.empty()

    if boxes.max() <= 2.0:
        boxes = boxes * np.array([in_w, in_h, in_w, in_h], dtype=np.float32)
    xyxy = boxes if end_to_end else _xywh_to_xyxy(boxes)

    if not end_to_end:
        keep = nms(xyxy + cls[:, None] * MAX_WH, conf, iou_threshold)[:max_det]
        xyxy, conf, cls = xyxy[keep], conf[keep], cls[keep]
    return Detections(xyxy.astype(np.float32), conf.astype(np.float32), cls.astype(np.int64))


def scale_to_frame(dets: Detections, ratio: float, pad: tuple[int, int], frame_hw: tuple[int, int]) -> Detections:
    """Undo letterboxing: model-input pixels -> original frame pixels."""
    if not len(dets):
        return dets
    xyxy = dets.xyxy.copy()
    xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] - pad[0]) / ratio
    xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] - pad[1]) / ratio
    h, w = frame_hw
    xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w)
    xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h)
    return Detections(xyxy, dets.confidence, dets.class_id)

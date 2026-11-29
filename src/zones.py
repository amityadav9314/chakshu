"""
Perimeter zones: polygons stored in zones.json with coordinates normalized to 0..1,
so the same file works for any camera resolution.

    {"zones": [{"name": "gate", "points": [[0.1, 0.5], [0.4, 0.5], [0.4, 0.9], [0.1, 0.9]]}]}
"""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ZONE_COLOR = (0, 200, 255)
ALARM_COLOR = (0, 0, 255)


@dataclass
class Zone:
    name: str
    points: list[tuple[float, float]]  # normalized (x, y)

    def polygon(self, width: int, height: int) -> np.ndarray:
        return (np.asarray(self.points, np.float32) * [width, height]).astype(np.int32)

    def contains(self, x: float, y: float, width: int, height: int) -> bool:
        poly = self.polygon(width, height).astype(np.float32)
        return cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0


def load_zones(path: Path) -> list[Zone]:
    data = json.loads(path.read_text())
    zones = [Zone(z["name"], [tuple(p) for p in z["points"]]) for z in data["zones"]]
    for zone in zones:
        if len(zone.points) < 3:
            raise ValueError(f"Zone {zone.name!r} in {path} needs at least 3 points")
    return zones


def save_zones(path: Path, zones: list[Zone]) -> None:
    data = {"zones": [{"name": z.name, "points": [[round(x, 4), round(y, 4)] for x, y in z.points]} for z in zones]}
    path.write_text(json.dumps(data, indent=2) + "\n")


def draw_zones(frame: np.ndarray, zones: list[Zone], alarmed: set[str] = frozenset()) -> np.ndarray:
    h, w = frame.shape[:2]
    overlay = frame.copy()
    for zone in zones:
        color = ALARM_COLOR if zone.name in alarmed else ZONE_COLOR
        poly = zone.polygon(w, h)
        cv2.fillPoly(overlay, [poly], color)
        cv2.polylines(frame, [poly], True, color, 2)
        x, y = poly.min(axis=0)
        cv2.putText(frame, zone.name, (int(x) + 4, int(y) + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, dst=frame)
    return frame

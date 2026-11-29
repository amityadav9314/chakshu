"""
Draw perimeter zones on a frame from your camera and save them to zones.json.

    uv run python main.py zone --source rtsp://user:pass@cam/stream

Mouse: left click = add a corner.   Keys: n = finish zone (and start another),
u = undo last corner, c = clear everything, s = save and quit, q = quit without saving.

Coordinates are saved normalized (0..1), so you can draw on your laptop and copy zones.json to the Pi.
"""

import argparse
from pathlib import Path

import cv2

from src.constants import PROJECT_ROOT
from src.track import parse_source
from src.zones import ZONE_COLOR, Zone, draw_zones, load_zones, save_zones

WINDOW = "Chakshu zone editor"
HELP = "click = corner | n = finish zone | u = undo | c = clear | s = save | q = quit"


def grab_frame(source: int | str, warmup_frames: int = 10):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")
    frame = None
    for _ in range(warmup_frames):  # webcams/streams often give dark or stale first frames
        ok, f = cap.read()
        if ok:
            frame = f
    cap.release()
    if frame is None:
        raise RuntimeError(f"Could not read a frame from {source}")
    return frame


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Draw perimeter zones for the intrusion alarm")
    parser.add_argument("--source", required=True, help="video file, webcam index or rtsp/http URL")
    parser.add_argument("--zones", type=Path, default=PROJECT_ROOT / "zones.json")
    args = parser.parse_args(argv)

    frame = grab_frame(parse_source(args.source))
    h, w = frame.shape[:2]
    zones = load_zones(args.zones) if args.zones.exists() else []
    current: list[tuple[float, float]] = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            current.append((x / w, y / h))

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)

    while True:
        view = draw_zones(frame.copy(), zones)
        pts = [(int(x * w), int(y * h)) for x, y in current]
        for p in pts:
            cv2.circle(view, p, 4, ZONE_COLOR, -1)
        for a, b in zip(pts, pts[1:]):
            cv2.line(view, a, b, ZONE_COLOR, 2)
        cv2.rectangle(view, (0, 0), (w, 26), (0, 0, 0), -1)
        cv2.putText(view, HELP, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(WINDOW, view)

        key = cv2.waitKey(30) & 0xFF
        if key in (ord("n"), 13):
            if len(current) >= 3:
                zones.append(Zone(f"zone{len(zones) + 1}", list(current)))
                print(f"Added {zones[-1].name} with {len(current)} corners")
                current.clear()
            else:
                print("A zone needs at least 3 corners")
        elif key == ord("u") and current:
            current.pop()
        elif key == ord("c"):
            zones.clear()
            current.clear()
        elif key == ord("s"):
            if len(current) >= 3:
                zones.append(Zone(f"zone{len(zones) + 1}", list(current)))
            save_zones(args.zones, zones)
            print(f"Saved {len(zones)} zone(s) to {args.zones}. Rename them there if you like (e.g. \"gate\").")
            break
        elif key in (ord("q"), 27):
            print("Quit without saving")
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

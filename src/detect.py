"""
Identify objects (person, dog, car, cup, ... all 80 COCO classes) in images.

    uv run python main.py detect --image photo.jpg
    uv run python main.py detect --image photos/ --backend edgetpu --show
    uv run python main.py detect --source 0 --show     # live Mac webcam, prints what it sees

Default model: your trained 80-class model (runs/detect/chakshu_coco80/weights/best.pt),
else the COCO-pretrained yolov8n.pt. Annotated copies are saved to --save-dir.
"""

import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
from rich.console import Console
from rich.table import Table

from src.constants import COCO80_WEIGHTS, PRETRAINED_WEIGHTS, PROJECT_ROOT
from src.detectors import BACKENDS, Detections, create_detector
from src.detectors.factory import COCO80_PREFIX
from src.track import open_capture, parse_source, track_color

console = Console()

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_images(paths: list[Path]) -> list[Path]:
    images = []
    for path in paths:
        if path.is_dir():
            images += sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        elif path.exists():
            images.append(path)
        else:
            console.print(f"[red]Not found: {path}[/red]")
    return images


def draw(image, dets: Detections, names: dict[int, str]):
    for (x1, y1, x2, y2), conf, cls in zip(dets.xyxy.astype(int).tolist(), dets.confidence, dets.class_id):
        color = track_color(int(cls))
        label = f"{names.get(int(cls), f'class {cls}')} {conf:.2f}"
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(image, (x1, max(0, y1 - th - 8)), (x1 + tw + 4, y1), color, -1)
        cv2.putText(image, label, (x1 + 2, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    return image


def report(path: Path, dets: Detections, names: dict[int, str]) -> None:
    labels = [names.get(int(c), f"class {c}") for c in dets.class_id]
    summary = ", ".join(f"{n} {label}" for label, n in Counter(labels).most_common()) or "nothing found"
    table = Table(title=f"{path.name}: {summary}", show_lines=False)
    table.add_column("object")
    table.add_column("confidence", justify="right")
    table.add_column("box (x1, y1, x2, y2)")
    for label, conf, box in sorted(zip(labels, dets.confidence, dets.xyxy.astype(int).tolist()), key=lambda r: -r[1]):
        table.add_row(label, f"{conf:.0%}", str(tuple(box)))
    console.print(table)


def summarize(dets: Detections, names: dict[int, str]) -> str:
    labels = Counter(names.get(int(c), f"class {c}") for c in dets.class_id)
    return ", ".join(f"{n} {label}" for label, n in sorted(labels.items())) or "nothing"


def live(detector, source: int | str, stable_frames: int, show: bool) -> None:
    """Webcam/stream: print what is in view whenever it changes (after it is stable for a few frames)."""
    cap = open_capture(source)
    printed, candidate, streak = None, None, 0
    console.print("[bold]Watching... press q in the window (or Ctrl+C) to stop[/bold]\n")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                console.print("[red]Camera stopped giving frames[/red]")
                break
            dets = detector.detect(frame)
            summary = summarize(dets, detector.class_names)

            # Only print once the scene has looked the same for a few frames, so flickering boxes don't spam.
            streak = streak + 1 if summary == candidate else 1
            candidate = summary
            if streak == stable_frames and summary != printed:
                printed = summary
                console.print(f"[cyan]{datetime.now():%H:%M:%S}[/cyan]  detected: [bold]{summary}[/bold]")

            if show:
                cv2.imshow("Chakshu live detect (q = quit)", draw(frame, dets, detector.class_names))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if show:
            cv2.destroyAllWindows()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Identify objects in images, or live from a webcam/stream")
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--image", type=Path, nargs="+", help="image files and/or folders")
    what.add_argument("--source", help="live: webcam index (0 = Mac camera), video file or rtsp URL")
    parser.add_argument("--stable-frames", type=int, default=5, help="live: frames a change must last before printing")
    parser.add_argument("--backend", choices=BACKENDS, default="auto")
    parser.add_argument("--model", type=Path, default=None, help=".pt/.onnx, *_int8.tflite or *_edgetpu.tflite")
    parser.add_argument("--conf", type=float, default=0.25, help="minimum confidence to report an object")
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--imgsz", type=int, default=640, help="inference size (ultralytics backend only)")
    parser.add_argument("--device", default=None)
    parser.add_argument("--tpu-device", default=None)
    parser.add_argument("--save-dir", type=Path, default=PROJECT_ROOT / "runs" / "detect_images")
    parser.add_argument("--show", action="store_true", help="show each result in a window (any key = next)")
    args = parser.parse_args(argv)

    images = collect_images(args.image) if args.image else []
    if args.image and not images:
        return

    detector = create_detector(
        backend=args.backend,
        model=args.model,
        conf=args.conf,
        iou=args.iou,
        classes=None,
        imgsz=args.imgsz,
        device=args.device,
        tpu_device=args.tpu_device,
        prefix=COCO80_PREFIX,
        ultralytics_model=COCO80_WEIGHTS if COCO80_WEIGHTS.exists() else PRETRAINED_WEIGHTS,
    )
    console.print(f"[bold green]Backend: {detector.name}[/bold green]\n")
    if args.source is not None:
        live(detector, parse_source(args.source), args.stable_frames, args.show)
        return
    args.save_dir.mkdir(parents=True, exist_ok=True)

    for path in images:
        image = cv2.imread(str(path))
        if image is None:
            console.print(f"[red]Could not read {path}[/red]")
            continue
        dets = detector.detect(image)
        report(path, dets, detector.class_names)

        annotated = draw(image, dets, detector.class_names)
        out = args.save_dir / path.name
        cv2.imwrite(str(out), annotated)
        console.print(f"[dim]saved {out}[/dim]\n")

        if args.show:
            cv2.imshow("Chakshu detect (any key = next, q = quit)", annotated)
            if cv2.waitKey(0) & 0xFF == ord("q"):
                break
    if args.show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

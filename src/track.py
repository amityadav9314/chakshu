"""
Detect and track people in CCTV footage.

Sources: a video file, a webcam index (0) or a stream URL (rtsp://, http://).
Backends: auto | edgetpu | tflite | ultralytics (see src/detectors/factory.py).

    uv run python main.py track --source cctv.mp4 --output out.mp4 --log tracks.csv
    uv run python main.py track --source rtsp://user:pass@cam/stream --backend edgetpu --show
"""

import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeRemainingColumn

from src.alarm import ANCHORS, AlarmNotifier, IntrusionMonitor
from src.constants import PROJECT_ROOT
from src.detectors import BACKENDS, create_detector
from src.tracking import PersonTracker, TrackedPeople, TrackLog
from src.zones import ALARM_COLOR, Zone, draw_zones, load_zones

console = Console()

STREAM_PREFIXES = ("rtsp://", "rtmp://", "http://", "https://")
RECONNECT_ATTEMPTS = 10
RECONNECT_DELAY_S = 2.0
STATUS_INTERVAL_S = 5.0


def parse_source(source: str) -> int | str:
    return int(source) if source.isdigit() else source


def is_live(source: int | str) -> bool:
    return isinstance(source, int) or source.lower().startswith(STREAM_PREFIXES)


def open_capture(source: int | str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")
    return cap


def reconnect(source: int | str, cap: cv2.VideoCapture) -> cv2.VideoCapture | None:
    cap.release()
    for attempt in range(1, RECONNECT_ATTEMPTS + 1):
        console.print(f"[yellow]Stream lost, reconnecting ({attempt}/{RECONNECT_ATTEMPTS})...[/yellow]")
        time.sleep(RECONNECT_DELAY_S)
        cap = cv2.VideoCapture(source)
        if cap.isOpened():
            return cap
    return None


def track_color(track_id: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(track_id)
    return tuple(int(c) for c in rng.integers(64, 256, 3))


def annotate(
    frame: np.ndarray,
    people: TrackedPeople,
    header: str,
    zones: list[Zone] | None = None,
    intruders: set[int] = frozenset(),
    alarmed_zones: set[str] = frozenset(),
) -> np.ndarray:
    if zones:
        draw_zones(frame, zones, alarmed_zones)

    for (x1, y1, x2, y2), conf, tid in zip(people.xyxy.astype(int).tolist(), people.confidence, people.track_id):
        intruder = int(tid) in intruders
        color = ALARM_COLOR if intruder else track_color(int(tid))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if intruder else 2)
        label = f"#{tid} {conf:.2f}" + (" INTRUDER" if intruder else "")
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), color, -1)
        text_color = (255, 255, 255) if intruder else (0, 0, 0)
        cv2.putText(frame, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1, cv2.LINE_AA)

    w = frame.shape[1]
    cv2.rectangle(frame, (0, 0), (w, 28), (0, 0, 0), -1)
    cv2.putText(frame, header, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    if alarmed_zones:
        banner = f"INTRUSION: {', '.join(sorted(alarmed_zones))}"
        cv2.rectangle(frame, (0, 28), (w, 64), ALARM_COLOR, -1)
        cv2.putText(frame, banner, (8, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return frame


def run(args: argparse.Namespace) -> None:
    source = parse_source(args.source)
    live = is_live(source)

    if args.zones and not args.zones.exists():
        raise SystemExit(f"{args.zones} not found. Draw your perimeter first: make zone SOURCE={args.source}")
    zones = load_zones(args.zones) if args.zones else []
    if zones and args.all_classes:
        raise SystemExit("--zones raises alarms for people only; drop --all-classes")
    if zones:
        console.print(f"[bold]Guarding {len(zones)} zone(s): {', '.join(z.name for z in zones)}[/bold]")

    detector = create_detector(
        backend=args.backend,
        model=args.model,
        conf=args.conf,
        iou=args.iou,
        classes=None if args.all_classes else (0,),
        imgsz=args.imgsz,
        device=args.device,
        tpu_device=args.tpu_device,
    )
    console.print(f"[bold green]Backend: {detector.name}[/bold green]")

    cap = open_capture(source)
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 0 < fps < 240 else 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not live else 0

    tracker = PersonTracker(fps / args.vid_stride, activation_threshold=args.conf)
    log = TrackLog(fps)
    writer: cv2.VideoWriter | None = None
    monitor = notifier = None
    if zones:
        monitor = IntrusionMonitor(zones, fps / args.vid_stride, args.alarm_after, anchor=args.anchor)
        notifier = AlarmNotifier(args.alarm_dir, sound=not args.no_sound, webhook=args.webhook)

    frame_idx = -1
    processed_idx = -1
    infer_fps = 0.0
    last_status = 0.0
    progress = Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeRemainingColumn(),
        console=console,
        disable=live or total <= 0,
    )
    task = progress.add_task("Tracking", total=total or None)

    try:
        with progress:
            while True:
                ok, frame = cap.read()
                if not ok:
                    if not live:
                        break
                    cap = reconnect(source, cap)
                    if cap is None:
                        console.print("[bold red]Could not reconnect to the stream, stopping.[/bold red]")
                        break
                    continue

                frame_idx += 1
                progress.update(task, completed=frame_idx + 1)
                if frame_idx % args.vid_stride:
                    continue

                processed_idx += 1
                t0 = time.perf_counter()
                people = tracker.update(detector.detect(frame))
                dt = time.perf_counter() - t0
                infer_fps = 0.9 * infer_fps + 0.1 * (1 / dt) if infer_fps else 1 / dt
                log.update(people, frame_idx, datetime.now())
                events = monitor.update(people, processed_idx, frame.shape[:2]) if monitor else []

                if args.output or args.show or monitor:
                    header = (
                        f"{detector.name} | {infer_fps:.1f} FPS | in view: {len(people)} | "
                        f"total: {log.total_people}"
                    )
                    annotate(
                        frame,
                        people,
                        header,
                        zones,
                        monitor.intruders if monitor else set(),
                        monitor.alarmed_zones if monitor else set(),
                    )
                if events:
                    notifier.fire(events, frame)

                if args.output:
                    if writer is None:
                        args.output.parent.mkdir(parents=True, exist_ok=True)
                        h, w = frame.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(str(args.output), fourcc, fps / args.vid_stride, (w, h))
                    writer.write(frame)

                if args.show:
                    cv2.imshow("Chakshu", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                elif live and time.monotonic() - last_status >= STATUS_INTERVAL_S:
                    last_status = time.monotonic()
                    console.print(
                        f"{datetime.now():%H:%M:%S} in view: {len(people)} | total: {log.total_people} | "
                        f"{infer_fps:.1f} FPS"
                    )
    except KeyboardInterrupt:
        console.print("[yellow]Interrupted[/yellow]")
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    console.print(f"[bold cyan]Unique people tracked: {log.total_people}[/bold cyan]")
    if args.output:
        console.print(f"[green]Annotated video: {args.output}[/green]")
    if args.log:
        log.write_csv(args.log)
        console.print(f"[green]Track log: {args.log}[/green]")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Detect and track people in CCTV footage")
    parser.add_argument("--source", required=True, help="video file, webcam index or rtsp/http URL")
    parser.add_argument("--backend", choices=BACKENDS, default="auto")
    parser.add_argument("--model", type=Path, default=None, help=".pt/.onnx, *_int8.tflite or *_edgetpu.tflite")
    parser.add_argument("--conf", type=float, default=0.35, help="detection confidence threshold")
    parser.add_argument("--iou", type=float, default=0.5, help="NMS IoU threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="inference size (ultralytics backend only)")
    parser.add_argument("--device", default=None, help="ultralytics device: 0, cpu, mps (default: best available)")
    parser.add_argument("--tpu-device", default=None, help="Edge TPU to use, e.g. usb:0 (default: first found)")
    parser.add_argument("--vid-stride", type=int, default=1, help="process every Nth frame")
    parser.add_argument("--all-classes", action="store_true", help="track every class, not just people")
    parser.add_argument("--output", type=Path, default=None, help="save annotated video (.mp4)")
    parser.add_argument("--log", type=Path, default=None, help="save per-person CSV log")
    parser.add_argument("--show", action="store_true", help="display a live window (q to quit)")

    alarm = parser.add_argument_group("perimeter alarm")
    alarm.add_argument("--zones", type=Path, default=None, help="zones.json from `main.py zone`; enables the alarm")
    alarm.add_argument("--alarm-after", type=float, default=0.5, help="seconds inside a zone before alarming")
    alarm.add_argument("--anchor", choices=ANCHORS, default="bottom", help="bottom = feet (side view), center = top-down")
    alarm.add_argument("--alarm-dir", type=Path, default=PROJECT_ROOT / "alarms", help="snapshots + events.csv")
    alarm.add_argument("--webhook", default=None, help="POST alerts here, e.g. https://ntfy.sh/<your-topic>")
    alarm.add_argument("--no-sound", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()

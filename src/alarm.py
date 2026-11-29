"""
Perimeter intrusion alarm: decides when a tracked person has entered a zone, and raises the alarm
(console, sound, snapshot, CSV event log, optional webhook e.g. https://ntfy.sh/<topic> for phone alerts).
"""

import csv
import json
import platform
import shutil
import subprocess
import threading
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
from rich.console import Console

from src.tracking import TrackedPeople
from src.zones import Zone

console = Console()

ANCHORS = ("bottom", "center")


@dataclass
class IntrusionEvent:
    time: datetime
    track_id: int
    zone: str
    confidence: float


class IntrusionMonitor:
    """Raises one event per person per zone entry, after they stay inside for min_seconds."""

    def __init__(
        self,
        zones: list[Zone],
        fps: float,
        min_seconds: float = 0.5,
        forget_seconds: float = 3.0,
        anchor: str = "bottom",
    ):
        self.zones = zones
        self.min_frames = max(1, round(min_seconds * fps))
        self.forget_frames = max(1, round(forget_seconds * fps))
        self.anchor = anchor
        self._inside_frames: dict[tuple[int, str], int] = {}
        self._last_inside: dict[tuple[int, str], int] = {}
        self._alerted: set[tuple[int, str]] = set()
        self.intruders: set[int] = set()
        self.alarmed_zones: set[str] = set()

    def _anchor_point(self, box) -> tuple[float, float]:
        x1, y1, x2, y2 = box
        # Feet position: a person walking past the fence overlaps the zone in the image, but their feet don't.
        return ((x1 + x2) / 2, y2) if self.anchor == "bottom" else ((x1 + x2) / 2, (y1 + y2) / 2)

    def update(self, people: TrackedPeople, frame_idx: int, frame_hw: tuple[int, int]) -> list[IntrusionEvent]:
        h, w = frame_hw
        now = datetime.now()
        events = []
        self.intruders, self.alarmed_zones = set(), set()

        for box, conf, tid in zip(people.xyxy.tolist(), people.confidence.tolist(), people.track_id.tolist()):
            x, y = self._anchor_point(box)
            for zone in self.zones:
                if not zone.contains(x, y, w, h):
                    continue
                key = (tid, zone.name)
                self._inside_frames[key] = self._inside_frames.get(key, 0) + 1
                self._last_inside[key] = frame_idx
                if self._inside_frames[key] < self.min_frames:
                    continue
                self.intruders.add(tid)
                self.alarmed_zones.add(zone.name)
                if key not in self._alerted:
                    self._alerted.add(key)
                    events.append(IntrusionEvent(now, tid, zone.name, conf))

        # Once someone has been out of a zone long enough, a new entry raises a new alarm.
        for key, last in list(self._last_inside.items()):
            if frame_idx - last > self.forget_frames:
                del self._last_inside[key]
                self._inside_frames.pop(key, None)
                self._alerted.discard(key)
        return events


def _alarm_sound_command() -> list[str] | None:
    system = platform.system()
    if system == "Darwin":
        return ["afplay", "/System/Library/Sounds/Sosumi.aiff"]
    if system == "Linux":
        sound = Path("/usr/share/sounds/freedesktop/stereo/alarm-clock-elapsed.oga")
        if shutil.which("paplay") and sound.exists():
            return ["paplay", str(sound)]
    return None


def play_alarm_sound() -> None:
    command = _alarm_sound_command()
    if command:
        subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    elif platform.system() == "Windows":
        import winsound

        threading.Thread(target=winsound.Beep, args=(1500, 600), daemon=True).start()
    else:
        print("\a", end="", flush=True)


def _post_webhook(url: str, payload: dict) -> None:
    try:
        if "ntfy" in url:
            # ntfy shows the raw body as the phone notification text.
            body = f"{payload['message']} at {payload['time']}".encode()
            headers = {"Title": "Chakshu intrusion alert", "Priority": "high", "Tags": "rotating_light"}
        else:
            body = json.dumps(payload).encode()
            headers = {"Content-Type": "application/json"}
        request = urllib.request.Request(url, data=body, headers=headers)
        urllib.request.urlopen(request, timeout=10).close()
    except Exception as e:  # noqa: BLE001 - never let a notification failure stop the guard
        console.print(f"[yellow]Webhook failed: {e}[/yellow]")


class AlarmNotifier:
    def __init__(
        self,
        out_dir: Path,
        sound: bool = True,
        webhook: str | None = None,
        sound_cooldown_s: float = 5.0,
    ):
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.events_csv = out_dir / "events.csv"
        self.sound, self.webhook = sound, webhook
        self.sound_cooldown_s = sound_cooldown_s
        self._last_sound = 0.0
        if not self.events_csv.exists():
            with open(self.events_csv, "w", newline="") as f:
                csv.writer(f).writerow(["time", "zone", "track_id", "confidence", "snapshot"])

    def fire(self, events: list[IntrusionEvent], annotated_frame) -> None:
        if not events:
            return
        stamp = events[0].time
        snapshot = self.out_dir / f"{stamp:%Y%m%d_%H%M%S}_{events[0].zone}_id{events[0].track_id}.jpg"
        cv2.imwrite(str(snapshot), annotated_frame)

        with open(self.events_csv, "a", newline="") as f:
            writer = csv.writer(f)
            for e in events:
                writer.writerow([e.time.isoformat(timespec="seconds"), e.zone, e.track_id, f"{e.confidence:.2f}", snapshot.name])
                console.print(
                    f"[bold white on red] ALARM [/] {e.time:%H:%M:%S} person #{e.track_id} entered "
                    f"[bold]{e.zone}[/bold] ({e.confidence:.0%}) -> {snapshot}"
                )

        if self.sound and time.monotonic() - self._last_sound >= self.sound_cooldown_s:
            self._last_sound = time.monotonic()
            play_alarm_sound()

        if self.webhook:
            payload = {
                "message": ", ".join(f"person #{e.track_id} in {e.zone}" for e in events),
                "time": stamp.isoformat(timespec="seconds"),
                "snapshot": str(snapshot),
            }
            threading.Thread(target=_post_webhook, args=(self.webhook, payload), daemon=True).start()

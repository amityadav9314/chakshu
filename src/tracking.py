"""Multi-person tracking (ByteTrack) and a per-track appearance log."""

import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import supervision as sv

from src.detectors.base import Detections


@dataclass
class Track:
    track_id: int
    first_frame: int
    last_frame: int
    first_seen: datetime
    last_seen: datetime
    frames_seen: int = 1
    max_confidence: float = 0.0


@dataclass
class TrackedPeople:
    xyxy: np.ndarray  # (N, 4)
    confidence: np.ndarray  # (N,)
    track_id: np.ndarray  # (N,)

    def __len__(self) -> int:
        return len(self.track_id)


class PersonTracker:
    def __init__(self, fps: float, activation_threshold: float = 0.35, lost_seconds: float = 2.0):
        fps = max(1, round(fps))
        self._tracker = sv.ByteTrack(
            track_activation_threshold=activation_threshold,
            lost_track_buffer=max(1, round(lost_seconds * fps)),
            frame_rate=fps,
        )

    def update(self, dets: Detections) -> TrackedPeople:
        sv_dets = sv.Detections(xyxy=dets.xyxy, confidence=dets.confidence, class_id=dets.class_id)
        tracked = self._tracker.update_with_detections(sv_dets)
        if tracked.tracker_id is None or not len(tracked):
            return TrackedPeople(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64))
        conf = tracked.confidence if tracked.confidence is not None else np.ones(len(tracked), np.float32)
        return TrackedPeople(tracked.xyxy, conf, tracked.tracker_id.astype(np.int64))


class TrackLog:
    """Remembers when each track ID was first/last seen, and writes it to CSV."""

    def __init__(self, fps: float):
        self.fps = fps
        self.tracks: dict[int, Track] = {}

    def update(self, people: TrackedPeople, frame_idx: int, now: datetime | None = None) -> None:
        now = now or datetime.now()
        for tid, conf in zip(people.track_id.tolist(), people.confidence.tolist()):
            track = self.tracks.get(tid)
            if track is None:
                self.tracks[tid] = Track(tid, frame_idx, frame_idx, now, now, 1, conf)
                continue
            track.last_frame, track.last_seen = frame_idx, now
            track.frames_seen += 1
            track.max_confidence = max(track.max_confidence, conf)

    @property
    def total_people(self) -> int:
        return len(self.tracks)

    def write_csv(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "track_id",
                    "first_seen",
                    "last_seen",
                    "video_start_s",
                    "video_end_s",
                    "duration_s",
                    "frames_seen",
                    "max_confidence",
                ]
            )
            for t in sorted(self.tracks.values(), key=lambda t: t.track_id):
                start_s, end_s = t.first_frame / self.fps, t.last_frame / self.fps
                writer.writerow(
                    [
                        t.track_id,
                        t.first_seen.isoformat(timespec="seconds"),
                        t.last_seen.isoformat(timespec="seconds"),
                        f"{start_s:.2f}",
                        f"{end_s:.2f}",
                        f"{end_s - start_s:.2f}",
                        t.frames_seen,
                        f"{t.max_confidence:.3f}",
                    ]
                )

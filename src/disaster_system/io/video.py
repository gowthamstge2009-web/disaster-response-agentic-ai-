"""Memory-efficient frame-by-frame UAV video streaming."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from disaster_system.config.loader import SecuritySettings
from disaster_system.io.validators import validate_video_file


@dataclass(frozen=True)
class VideoMetadata:
    """Video stream metadata header."""

    path: Path
    width: int
    height: int
    fps: float
    frame_count: int
    duration_seconds: float


def inspect_video(path: str | Path, security: SecuritySettings | None = None) -> VideoMetadata:
    """Validate and extract metadata from a video file without buffering frames."""
    sec = security or SecuritySettings()
    resolved = validate_video_file(path, sec)
    cap = cv2.VideoCapture(str(resolved))
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 0.0:
            fps = 30.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        return VideoMetadata(
            path=resolved,
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
            duration_seconds=frame_count / fps if fps > 0 else 0.0,
        )
    finally:
        cap.release()


def stream_video_frames(
    path: str | Path,
    start_time: datetime,
    frame_skip: int = 1,
    security: SecuritySettings | None = None,
) -> Iterator[tuple[int, datetime, np.ndarray]]:
    """Stream video frames one at a time, honoring frame_skip and bounded memory."""
    sec = security or SecuritySettings()
    meta = inspect_video(path, sec)
    step = max(1, frame_skip)

    cap = cv2.VideoCapture(str(meta.path))
    try:
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if frame_idx % step == 0:
                ts = start_time + timedelta(seconds=(frame_idx / meta.fps))
                yield frame_idx, ts, frame
            frame_idx += 1
    finally:
        cap.release()

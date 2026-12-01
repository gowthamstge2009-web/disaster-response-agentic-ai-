"""DetectionAgent: streams UAV video frames, runs lightweight detection and tracking."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from disaster_system.agents.base import BaseAgent
from disaster_system.config.loader import AppConfig
from disaster_system.detection.detector import build_detector
from disaster_system.detection.tracker import ByteTrackLite
from disaster_system.io.video import stream_video_frames
from disaster_system.models import AgentMessage, Detection2D


class DetectionAgent(BaseAgent):
    """Runs frame-by-frame UAV object inference and ByteTrack-lite tracking."""

    name = "DetectionAgent"

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.detector = build_detector(config.detection)

    def handle(self, message: AgentMessage) -> AgentMessage:
        video_path = Path(str(message.payload["video_path"]))
        start_time_raw = message.payload["start_time"]
        start_time = (
            start_time_raw
            if isinstance(start_time_raw, datetime)
            else datetime.fromisoformat(str(start_time_raw))
        )

        tracker = ByteTrackLite(self.config.tracking)
        tracked_detections: list[Detection2D] = []
        frames_processed = 0

        for frame_idx, ts, frame in stream_video_frames(
            video_path,
            start_time=start_time,
            frame_skip=self.config.detection.frame_skip,
            security=self.config.security,
        ):
            frames_processed += 1
            raw_dets = self.detector.detect(frame, frame_idx, ts)
            tracked = tracker.update(raw_dets, frame_idx)
            tracked_detections.extend(tracked)

        return self.make_response(
            message,
            {
                "detections_2d": tracked_detections,
                "frames_processed": frames_processed,
            },
        )

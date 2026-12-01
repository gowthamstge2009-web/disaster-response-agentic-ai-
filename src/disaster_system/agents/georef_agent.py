"""GeoreferencingAgent: projects 2D tracked detections to WGS84 coordinates with uncertainty."""

from __future__ import annotations

from disaster_system.agents.base import BaseAgent
from disaster_system.config.loader import AppConfig
from disaster_system.georeferencing.projector import FrameGeorefCache, Georeferencer
from disaster_system.io.telemetry import interpolate_telemetry
from disaster_system.models import (
    AgentMessage,
    Detection2D,
    GeoreferencedDetection,
    GeoreferenceFailure,
    TelemetryRecord,
)


class GeoreferencingAgent(BaseAgent):
    """Converts 2D UAV detections into real-world WGS84 coordinates."""

    name = "GeoreferencingAgent"

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.georeferencer = Georeferencer(config.camera, config.georeferencing)

    def handle(self, message: AgentMessage) -> AgentMessage:
        detections_2d: list[Detection2D] = message.payload["detections_2d"]
        telemetry: list[TelemetryRecord] = message.payload["telemetry"]

        frame_caches: dict[int, FrameGeorefCache | str] = {}
        interpolated_by_frame: dict[int, TelemetryRecord] = {}
        georeferenced: list[GeoreferencedDetection] = []
        failures: list[GeoreferenceFailure] = []

        for det in detections_2d:
            if det.frame_index not in frame_caches:
                interp = interpolate_telemetry(
                    telemetry,
                    det.timestamp,
                    max_gap_seconds=self.config.georeferencing.max_interpolation_gap_seconds,
                )
                if interp is None:
                    frame_caches[det.frame_index] = "telemetry_gap_exceeded"
                else:
                    interpolated_by_frame[det.frame_index] = interp
                    frame_caches[det.frame_index] = self.georeferencer.build_frame_cache(interp)

            cache_or_err = frame_caches[det.frame_index]
            if isinstance(cache_or_err, str):
                failures.append(
                    GeoreferenceFailure(
                        detection_id=det.detection_id,
                        frame_index=det.frame_index,
                        reason=cache_or_err,
                    )
                )
                continue

            interp_rec = interpolated_by_frame[det.frame_index]
            res = self.georeferencer.georeference_detection(det, interp_rec, cache=cache_or_err)
            if isinstance(res, GeoreferenceFailure):
                failures.append(res)
            else:
                georeferenced.append(res)

        return self.make_response(
            message,
            {
                "georeferenced_detections": georeferenced,
                "georef_failures": failures,
            },
        )

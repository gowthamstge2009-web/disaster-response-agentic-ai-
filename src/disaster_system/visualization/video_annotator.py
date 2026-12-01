"""Stream-based UAV video annotator with high-contrast labels, flood overlay, and WebVTT captions."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import shape

from disaster_system.config.loader import AppConfig
from disaster_system.georeferencing.projector import Georeferencer
from disaster_system.io.telemetry import interpolate_telemetry
from disaster_system.io.video import inspect_video, stream_video_frames
from disaster_system.models import Detection2D, FloodChangeResult, ObjectClass, TelemetryRecord

# High-contrast BGR colors paired with distinct shape/letter prefixes
CLASS_STYLE: dict[ObjectClass, tuple[tuple[int, int, int], str]] = {
    ObjectClass.PERSON: ((180, 30, 220), "P"),
    ObjectClass.VEHICLE: ((0, 215, 255), "V"),
    ObjectClass.BUILDING: ((60, 120, 255), "B"),
}


def _format_vtt_time(seconds: float) -> str:
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = seconds % 60.0
    return f"{hrs:02d}:{mins:02d}:{secs:06.3f}"


def annotate_video(
    video_path: str | Path,
    output_video_path: str | Path,
    detections_2d: list[Detection2D],
    telemetry: list[TelemetryRecord],
    flood_result: FloodChangeResult,
    config: AppConfig,
) -> tuple[Path, Path, list[str]]:
    """Render annotated MP4 frame-by-frame plus WebVTT captions and plain-text event summary."""
    meta = inspect_video(video_path, config.security)
    out_mp4 = Path(output_video_path)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    out_vtt = out_mp4.with_suffix(".vtt")

    dets_by_frame: dict[int, list[Detection2D]] = defaultdict(list)
    for d in detections_2d:
        dets_by_frame[d.frame_index].append(d)

    georef = Georeferencer(config.camera, config.georeferencing)
    flood_polys = [
        shape(feat["geometry"]) for feat in flood_result.flood_geojson.get("features", [])
    ]

    fourcc = int(cv2.VideoWriter_fourcc(*config.visualization.video_codec))  # type: ignore[attr-defined]
    out_fps = max(1.0, meta.fps / max(1, config.detection.frame_skip))
    writer = cv2.VideoWriter(str(out_mp4), fourcc, out_fps, (meta.width, meta.height))

    start_time: datetime = telemetry[0].timestamp
    vtt_cues: list[str] = ["WEBVTT\n"]
    transcript_events: list[str] = []
    seen_tracks: set[tuple[ObjectClass, int]] = set()
    written = 0

    try:
        for frame_idx, ts, frame in stream_video_frames(
            video_path,
            start_time=start_time,
            frame_skip=config.detection.frame_skip,
            security=config.security,
        ):
            if written >= config.visualization.max_annotated_frames:
                break

            # 1. Re-project flood polygons onto camera view as translucent blue-cyan overlay
            interp = interpolate_telemetry(
                telemetry,
                ts,
                max_gap_seconds=config.georeferencing.max_interpolation_gap_seconds,
            )
            if interp is not None and flood_polys:
                cache = georef.build_frame_cache(interp)
                if not isinstance(cache, str):
                    overlay = frame.copy()
                    drew_poly = False
                    for poly in flood_polys:
                        ext = list(poly.exterior.coords)
                        # Sample exterior vertices for lightweight re-projection
                        step = max(1, len(ext) // 24)
                        pts: list[list[int]] = []
                        for lon, lat in ext[::step]:
                            uv = georef.project_ground_to_pixel(lat, lon, interp, cache=cache)
                            if uv is not None:
                                pts.append([int(round(uv[0])), int(round(uv[1]))])
                        if len(pts) >= 3:
                            arr = np.array(pts, dtype=np.int32)
                            cv2.fillPoly(overlay, [arr], color=(215, 130, 20))
                            cv2.polylines(frame, [arr], True, (255, 200, 60), 2)
                            drew_poly = True
                    if drew_poly:
                        alpha = config.visualization.overlay_alpha
                        cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0.0, frame)

            # 2. Draw bounding boxes + high-contrast dark label pills
            frame_dets = dets_by_frame.get(frame_idx, [])
            font = cv2.FONT_HERSHEY_SIMPLEX
            fscale = config.visualization.font_scale
            for det in frame_dets:
                color, prefix = CLASS_STYLE[det.object_class]
                x1, y1 = int(round(det.bbox.x1)), int(round(det.bbox.y1))
                x2, y2 = int(round(det.bbox.x2)), int(round(det.bbox.y2))
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                tid = det.track_id if det.track_id is not None else 0
                label = f"[{prefix}] {det.object_class.value} #{tid} {det.confidence:.2f}"
                (tw, th), baseline = cv2.getTextSize(label, font, fscale, 2)
                ly = max(th + 8, y1 - 4)
                cv2.rectangle(
                    frame, (x1, ly - th - 6), (x1 + tw + 8, ly + baseline), (15, 18, 24), -1
                )
                cv2.rectangle(frame, (x1, ly - th - 6), (x1 + tw + 8, ly + baseline), color, 1)
                cv2.putText(
                    frame, label, (x1 + 4, ly - 2), font, fscale, (255, 255, 255), 2, cv2.LINE_AA
                )

                if (det.object_class, tid) not in seen_tracks:
                    seen_tracks.add((det.object_class, tid))
                    t_rel = written / out_fps
                    transcript_events.append(
                        f"[{t_rel:.1f}s | Frame {frame_idx}] Detected {det.object_class.value} "
                        f"track #{tid} (confidence {det.confidence:.2f})"
                    )

            # 3. High-contrast status HUD banner at top-left
            hud = (
                f"Frame {frame_idx} | Flood Area: {flood_result.flooded_area_sq_km:.4f} sq km | "
                f"Active Detections: {len(frame_dets)}"
            )
            (hw, hh), _ = cv2.getTextSize(hud, font, 0.55, 1)
            cv2.rectangle(frame, (8, 8), (18 + hw, 18 + hh), (15, 18, 24), -1)
            cv2.putText(frame, hud, (12, 13 + hh), font, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

            if frame_dets:
                t0_s = written / out_fps
                t1_s = (written + 1) / out_fps
                summary_txt = ", ".join(
                    f"{d.object_class.value} #{d.track_id or 0}" for d in frame_dets[:4]
                )
                vtt_cues.append(
                    f"{_format_vtt_time(t0_s)} --> {_format_vtt_time(t1_s)}\n"
                    f"Frame {frame_idx}: {summary_txt}\n"
                )

            writer.write(frame)
            written += 1
    finally:
        writer.release()

    out_vtt.write_text("\n".join(vtt_cues), encoding="utf-8")
    return out_mp4, out_vtt, transcript_events

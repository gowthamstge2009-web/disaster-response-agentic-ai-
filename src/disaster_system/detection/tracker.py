"""ByteTrack-lite multi-object tracker preventing duplicate counting across frames."""

from __future__ import annotations

from dataclasses import dataclass

from disaster_system.config.loader import TrackingSettings
from disaster_system.models import BoundingBox, Detection2D, ObjectClass


def compute_iou(a: BoundingBox, b: BoundingBox) -> float:
    """Compute Intersection-over-Union between two bounding boxes."""
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    inter_w = max(0.0, ix2 - ix1)
    inter_h = max(0.0, iy2 - iy1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0
    union_area = a.area + b.area - inter_area
    return inter_area / union_area if union_area > 0.0 else 0.0


@dataclass
class _TrackState:
    track_id: int
    object_class: ObjectClass
    bbox: BoundingBox
    vx: float = 0.0
    vy: float = 0.0
    last_frame: int = 0
    hits: int = 1
    lost_frames: int = 0

    def predicted_bbox(self) -> BoundingBox:
        """Constant-velocity one-step prediction for UAV camera pan compensation."""
        return BoundingBox(
            x1=max(0.0, self.bbox.x1 + self.vx),
            y1=max(0.0, self.bbox.y1 + self.vy),
            x2=max(1.0, self.bbox.x2 + self.vx),
            y2=max(1.0, self.bbox.y2 + self.vy),
        )


class ByteTrackLite:
    """Two-stage (high/low confidence) IoU + velocity multi-object tracker."""

    def __init__(self, settings: TrackingSettings | None = None) -> None:
        self.settings = settings or TrackingSettings()
        self._next_id = 1
        self._tracks: list[_TrackState] = []

    def _match_stage(
        self,
        track_indices: list[int],
        detections: list[Detection2D],
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        """Greedy highest-IoU assignment within identical object classes."""
        candidates: list[tuple[float, int, int]] = []
        for t_idx in track_indices:
            trk = self._tracks[t_idx]
            pred_box = trk.predicted_bbox()
            for d_idx, det in enumerate(detections):
                if det.object_class != trk.object_class:
                    continue
                iou = compute_iou(pred_box, det.bbox)
                if iou >= self.settings.iou_match_threshold:
                    candidates.append((iou, t_idx, d_idx))

        candidates.sort(key=lambda item: item[0], reverse=True)
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        matches: list[tuple[int, int]] = []

        for _iou, t_idx, d_idx in candidates:
            if t_idx in matched_tracks or d_idx in matched_dets:
                continue
            matched_tracks.add(t_idx)
            matched_dets.add(d_idx)
            matches.append((t_idx, d_idx))

        unmatched_tracks = [t for t in track_indices if t not in matched_tracks]
        unmatched_dets = [d for d in range(len(detections)) if d not in matched_dets]
        return matches, unmatched_tracks, unmatched_dets

    def update(self, detections: list[Detection2D], frame_index: int) -> list[Detection2D]:
        """Assign persistent track IDs to frame detections."""
        high_dets = [d for d in detections if d.confidence >= self.settings.high_conf_threshold]
        low_dets = [
            d
            for d in detections
            if self.settings.low_conf_threshold <= d.confidence < self.settings.high_conf_threshold
        ]

        active_indices = list(range(len(self._tracks)))
        # Stage 1: match existing tracks with high-confidence detections
        matches1, rem_tracks, rem_high = self._match_stage(active_indices, high_dets)

        # Stage 2 (ByteTrack): match remaining tracks with low-confidence detections
        matches2, rem_tracks2, _ = self._match_stage(rem_tracks, low_dets)

        output: list[Detection2D] = []

        def _update_track(t_idx: int, det: Detection2D) -> None:
            trk = self._tracks[t_idx]
            dt = max(1, frame_index - trk.last_frame)
            old_cx, old_cy = trk.bbox.center
            new_cx, new_cy = det.bbox.center
            trk.vx = 0.6 * trk.vx + 0.4 * ((new_cx - old_cx) / dt)
            trk.vy = 0.6 * trk.vy + 0.4 * ((new_cy - old_cy) / dt)
            trk.bbox = det.bbox
            trk.last_frame = frame_index
            trk.hits += 1
            trk.lost_frames = 0
            if trk.hits >= self.settings.min_track_hits:
                output.append(det.model_copy(update={"track_id": trk.track_id}))

        for t_idx, d_idx in matches1:
            _update_track(t_idx, high_dets[d_idx])

        for t_idx, d_idx in matches2:
            _update_track(t_idx, low_dets[d_idx])

        # Age unmatched tracks
        for t_idx in rem_tracks2:
            self._tracks[t_idx].lost_frames += 1

        # Spawn new tracks for unmatched high-confidence detections
        for d_idx in rem_high:
            det = high_dets[d_idx]
            new_id = self._next_id
            self._next_id += 1
            self._tracks.append(
                _TrackState(
                    track_id=new_id,
                    object_class=det.object_class,
                    bbox=det.bbox,
                    last_frame=frame_index,
                )
            )
            if self.settings.min_track_hits <= 1:
                output.append(det.model_copy(update={"track_id": new_id}))

        # Prune expired tracks
        self._tracks = [t for t in self._tracks if t.lost_frames <= self.settings.max_lost_frames]
        return output

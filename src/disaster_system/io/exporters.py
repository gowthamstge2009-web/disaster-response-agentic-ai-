"""CSV and GeoJSON exporters for georeferenced detection records."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from disaster_system.models import GeoreferencedDetection

CSV_COLUMNS = [
    "id",
    "object_class",
    "confidence",
    "bbox_x1",
    "bbox_y1",
    "bbox_x2",
    "bbox_y2",
    "latitude",
    "longitude",
    "altitude",
    "timestamp",
    "frame_index",
    "track_id",
    "estimated_error_m",
]


def export_detections_csv(
    detections: list[GeoreferencedDetection], output_path: str | Path
) -> Path:
    """Write georeferenced detections to CSV with the required schema."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            writer.writerow(
                {
                    "id": det.id,
                    "object_class": det.object_class.value,
                    "confidence": round(det.confidence, 4),
                    "bbox_x1": round(x1, 2),
                    "bbox_y1": round(y1, 2),
                    "bbox_x2": round(x2, 2),
                    "bbox_y2": round(y2, 2),
                    "latitude": round(det.latitude, 7),
                    "longitude": round(det.longitude, 7),
                    "altitude": round(det.altitude, 3),
                    "timestamp": det.timestamp.isoformat(),
                    "frame_index": det.frame_index,
                    "track_id": det.track_id,
                    "estimated_error_m": round(det.estimated_error_m, 3),
                }
            )
    return out


def export_detections_geojson(
    detections: list[GeoreferencedDetection], output_path: str | Path
) -> Path:
    """Write georeferenced detections to GeoJSON FeatureCollection."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    features = []
    for det in detections:
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [round(det.longitude, 7), round(det.latitude, 7)],
                },
                "properties": {
                    "id": det.id,
                    "object_class": det.object_class.value,
                    "confidence": round(det.confidence, 4),
                    "bbox": [round(v, 2) for v in det.bbox],
                    "latitude": round(det.latitude, 7),
                    "longitude": round(det.longitude, 7),
                    "altitude": round(det.altitude, 3),
                    "timestamp": det.timestamp.isoformat(),
                    "frame_index": det.frame_index,
                    "track_id": det.track_id,
                    "estimated_error_m": round(det.estimated_error_m, 3),
                },
            }
        )
    fc = {"type": "FeatureCollection", "features": features}
    out.write_text(json.dumps(fc, indent=2), encoding="utf-8")
    return out

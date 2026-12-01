"""Input validation guards for video, telemetry, GeoJSON, CSV, and raster files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2

from disaster_system.config.loader import SecuritySettings
from disaster_system.utils.security import (
    SecurityValidationError,
    sanitize_untrusted_text,
    validate_file_size,
    validate_lat_lon,
    validate_safe_path,
)

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
TELEMETRY_EXTENSIONS = {".csv", ".json"}
RASTER_EXTENSIONS = {".tif", ".tiff", ".png"}
GEOJSON_EXTENSIONS = {".geojson", ".json"}


def validate_video_file(path: str | Path, security: SecuritySettings) -> Path:
    """Validate video path, extension, size, container readability, and duration limit."""
    resolved = validate_safe_path(path, allowed_extensions=VIDEO_EXTENSIONS, must_exist=True)
    validate_file_size(resolved, security.max_video_size_mb)

    cap = cv2.VideoCapture(str(resolved))
    try:
        if not cap.isOpened():
            raise SecurityValidationError(f"Corrupted or unreadable video file: {resolved.name}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if width <= 0 or height <= 0 or frame_count <= 0:
            raise SecurityValidationError(f"Empty or invalid video stream: {resolved.name}")
        if fps > 0:
            duration_s = frame_count / fps
            if duration_s > security.max_video_duration_seconds:
                raise SecurityValidationError(
                    f"Video duration {duration_s:.1f}s exceeds limit "
                    f"({security.max_video_duration_seconds:.1f}s)"
                )
    finally:
        cap.release()
    return resolved


def validate_telemetry_file(path: str | Path, security: SecuritySettings) -> Path:
    """Validate telemetry CSV/JSON file path, extension, and size."""
    resolved = validate_safe_path(path, allowed_extensions=TELEMETRY_EXTENSIONS, must_exist=True)
    limit = (
        security.max_csv_size_mb if resolved.suffix.lower() == ".csv" else security.max_json_size_mb
    )
    validate_file_size(resolved, limit)
    return resolved


def validate_raster_file(path: str | Path, security: SecuritySettings) -> Path:
    """Validate satellite raster file path, extension, and size."""
    resolved = validate_safe_path(path, allowed_extensions=RASTER_EXTENSIONS, must_exist=True)
    validate_file_size(resolved, security.max_raster_size_mb)
    return resolved


def _validate_coord_pair(coord: Any) -> None:
    if not isinstance(coord, (list, tuple)) or len(coord) < 2:
        raise SecurityValidationError("GeoJSON coordinate must have at least [lon, lat]")
    lon = float(coord[0])
    lat = float(coord[1])
    validate_lat_lon(lat, lon)


def _walk_coords(coords: Any, geom_type: str) -> None:
    if geom_type == "Point":
        _validate_coord_pair(coords)
    elif geom_type in {"MultiPoint", "LineString"}:
        for c in coords:
            _validate_coord_pair(c)
    elif geom_type in {"MultiLineString", "Polygon"}:
        for ring in coords:
            for c in ring:
                _validate_coord_pair(c)
    elif geom_type == "MultiPolygon":
        for poly in coords:
            for ring in poly:
                for c in ring:
                    _validate_coord_pair(c)
    else:
        raise SecurityValidationError(f"Unsupported GeoJSON geometry type: {geom_type}")


def validate_and_load_geojson(path: str | Path, security: SecuritySettings) -> dict[str, Any]:
    """Load, schema-check, coordinate-check, and sanitize a GeoJSON FeatureCollection."""
    resolved = validate_safe_path(path, allowed_extensions=GEOJSON_EXTENSIONS, must_exist=True)
    validate_file_size(resolved, security.max_geojson_size_mb)

    raw = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("type") != "FeatureCollection":
        raise SecurityValidationError(f"Expected GeoJSON FeatureCollection in {resolved.name}")
    features = raw.get("features")
    if not isinstance(features, list):
        raise SecurityValidationError(f"GeoJSON 'features' must be a list in {resolved.name}")

    sanitized_features: list[dict[str, Any]] = []
    for feat in features:
        if not isinstance(feat, dict) or feat.get("type") != "Feature":
            raise SecurityValidationError("Invalid GeoJSON Feature entry")
        geom = feat.get("geometry")
        if not isinstance(geom, dict) or "type" not in geom or "coordinates" not in geom:
            raise SecurityValidationError("GeoJSON Feature missing valid geometry")
        _walk_coords(geom["coordinates"], str(geom["type"]))

        props = feat.get("properties") or {}
        if not isinstance(props, dict):
            raise SecurityValidationError("GeoJSON properties must be an object")
        clean_props: dict[str, Any] = {}
        for k, v in props.items():
            clean_key = sanitize_untrusted_text(str(k), max_len=64)
            if isinstance(v, str):
                clean_props[clean_key] = sanitize_untrusted_text(v, max_len=240)
            else:
                clean_props[clean_key] = v
        sanitized_features.append(
            {
                "type": "Feature",
                "geometry": geom,
                "properties": clean_props,
            }
        )

    return {"type": "FeatureCollection", "features": sanitized_features}

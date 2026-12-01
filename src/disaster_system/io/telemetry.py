"""Telemetry ingestion (CSV/JSON) and timestamp-aligned interpolation."""

from __future__ import annotations

import csv
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from disaster_system.config.loader import SecuritySettings
from disaster_system.io.validators import validate_telemetry_file
from disaster_system.models import TelemetryRecord
from disaster_system.utils.logging import get_logger
from disaster_system.utils.security import SecurityValidationError, validate_lat_lon

logger = get_logger("io.telemetry")


def _parse_timestamp(raw: Any) -> datetime:
    if isinstance(raw, (int, float)):
        if not math.isfinite(float(raw)):
            raise SecurityValidationError("Non-finite numeric timestamp")
        return datetime.fromtimestamp(float(raw), tz=UTC)
    text = str(raw).strip()
    if not text:
        raise SecurityValidationError("Empty timestamp field")
    try:
        # Handle numeric epoch stored as string
        val = float(text)
        if math.isfinite(val):
            return datetime.fromtimestamp(val, tz=UTC)
    except ValueError:
        pass
    dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def _optional_float(raw: Any) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if text == "" or text.lower() in {"nan", "none", "null", "na"}:
        return None
    val = float(text)
    if not math.isfinite(val):
        return None
    return val


def _parse_bool(raw: Any, default: bool = True) -> bool:
    if raw is None or str(raw).strip() == "":
        return default
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() in {"1", "true", "yes", "y"}


def _record_from_dict(row: dict[str, Any]) -> TelemetryRecord:
    lat = _optional_float(row.get("latitude", row.get("lat")))
    lon = _optional_float(row.get("longitude", row.get("lon")))
    if lat is not None and lon is not None:
        validate_lat_lon(lat, lon)
    elif lat is not None or lon is not None:
        lat, lon = None, None

    alt_agl = _optional_float(
        row.get("altitude_agl_m", row.get("altitude_agl", row.get("alt_agl")))
    )
    if alt_agl is None:
        alt_agl = _optional_float(row.get("altitude"))
    if alt_agl is None:
        raise SecurityValidationError("Telemetry row missing finite altitude_agl_m")

    alt_msl = _optional_float(
        row.get("altitude_msl_m", row.get("altitude_msl", row.get("alt_msl")))
    )
    yaw = _optional_float(row.get("yaw_deg", row.get("yaw")))
    if yaw is None:
        raise SecurityValidationError("Telemetry row missing finite yaw_deg")

    gnss_fix = _parse_bool(row.get("gnss_fix"), default=(lat is not None and lon is not None))
    return TelemetryRecord(
        timestamp=_parse_timestamp(row.get("timestamp")),
        latitude=lat,
        longitude=lon,
        altitude_agl_m=alt_agl,
        altitude_msl_m=alt_msl,
        yaw_deg=yaw,
        pitch_deg=_optional_float(row.get("pitch_deg", row.get("pitch"))) or 0.0,
        roll_deg=_optional_float(row.get("roll_deg", row.get("roll"))) or 0.0,
        gimbal_yaw_deg=_optional_float(row.get("gimbal_yaw_deg", row.get("gimbal_yaw"))) or 0.0,
        gimbal_pitch_deg=(
            _optional_float(row.get("gimbal_pitch_deg", row.get("gimbal_pitch")))
            if _optional_float(row.get("gimbal_pitch_deg", row.get("gimbal_pitch"))) is not None
            else -90.0
        ),
        gimbal_roll_deg=_optional_float(row.get("gimbal_roll_deg", row.get("gimbal_roll"))) or 0.0,
        gnss_fix=gnss_fix,
        gnss_sigma_m=_optional_float(row.get("gnss_sigma_m")),
        altitude_sigma_m=_optional_float(row.get("altitude_sigma_m")),
        attitude_sigma_deg=_optional_float(row.get("attitude_sigma_deg")),
    )


def load_telemetry(
    path: str | Path, security: SecuritySettings | None = None
) -> list[TelemetryRecord]:
    """Load UAV telemetry from CSV or JSON, validate schemas, and sort chronologically."""
    sec = security or SecuritySettings()
    resolved = validate_telemetry_file(path, sec)

    rows: list[dict[str, Any]]
    if resolved.suffix.lower() == ".csv":
        with resolved.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
    else:
        raw = json.loads(resolved.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "records" in raw:
            raw = raw["records"]
        if not isinstance(raw, list):
            raise SecurityValidationError("JSON telemetry must be a list of records")
        rows = raw

    if not rows:
        raise SecurityValidationError(f"Telemetry file contains no records: {resolved.name}")

    records = [_record_from_dict(r) for r in rows]
    records.sort(key=lambda r: r.timestamp)
    logger.info("Loaded %d telemetry records from %s", len(records), resolved.name)
    return records


def _lerp_angle_deg(a0: float, a1: float, alpha: float) -> float:
    """Shortest-arc linear interpolation for angles in degrees."""
    diff = ((a1 - a0 + 180.0) % 360.0) - 180.0
    return (
        (a0 + alpha * diff) % 360.0 if (a0 + alpha * diff) >= 0 else ((a0 + alpha * diff) % 360.0)
    )


def _lerp_signed_angle_deg(a0: float, a1: float, alpha: float) -> float:
    """Shortest-arc interpolation returning angle in [-180, 180)."""
    diff = ((a1 - a0 + 180.0) % 360.0) - 180.0
    res = ((a0 + alpha * diff + 180.0) % 360.0) - 180.0
    return res


def interpolate_telemetry(
    records: list[TelemetryRecord],
    target_time: datetime,
    max_gap_seconds: float = 5.0,
) -> TelemetryRecord | None:
    """Interpolate UAV pose and GNSS position to target frame timestamp.

    Handles missing GNSS fixes by bridging across valid GNSS samples within
    ``max_gap_seconds``. Returns None if no valid GNSS telemetry bounds exist
    within tolerance.
    """
    if not records:
        return None

    target_ts = target_time.timestamp()
    valid_gnss = [r for r in records if r.has_valid_gnss]
    if not valid_gnss:
        return None

    # Find nearest valid GNSS records before/after target_ts for position
    gnss_times = [r.timestamp.timestamp() for r in valid_gnss]
    idx = 0
    while idx < len(gnss_times) and gnss_times[idx] < target_ts:
        idx += 1

    if idx == 0:
        if abs(gnss_times[0] - target_ts) > max_gap_seconds:
            return None
        r_gnss_0 = r_gnss_1 = valid_gnss[0]
        alpha_gnss = 0.0
    elif idx >= len(valid_gnss):
        if abs(target_ts - gnss_times[-1]) > max_gap_seconds:
            return None
        r_gnss_0 = r_gnss_1 = valid_gnss[-1]
        alpha_gnss = 0.0
    else:
        r_gnss_0 = valid_gnss[idx - 1]
        r_gnss_1 = valid_gnss[idx]
        span = gnss_times[idx] - gnss_times[idx - 1]
        if (
            span > max_gap_seconds * 2.0
            and min(abs(target_ts - gnss_times[idx - 1]), abs(gnss_times[idx] - target_ts))
            > max_gap_seconds
        ):
            return None
        alpha_gnss = (target_ts - gnss_times[idx - 1]) / span if span > 1e-9 else 0.0

    # Find bracketing attitude/altitude records across all records
    all_times = [r.timestamp.timestamp() for r in records]
    a_idx = 0
    while a_idx < len(all_times) and all_times[a_idx] < target_ts:
        a_idx += 1
    if a_idx == 0:
        r0 = r1 = records[0]
        alpha = 0.0
    elif a_idx >= len(records):
        r0 = r1 = records[-1]
        alpha = 0.0
    else:
        r0 = records[a_idx - 1]
        r1 = records[a_idx]
        span_a = all_times[a_idx] - all_times[a_idx - 1]
        alpha = (target_ts - all_times[a_idx - 1]) / span_a if span_a > 1e-9 else 0.0

    assert r_gnss_0.latitude is not None and r_gnss_0.longitude is not None
    assert r_gnss_1.latitude is not None and r_gnss_1.longitude is not None

    lat = r_gnss_0.latitude + alpha_gnss * (r_gnss_1.latitude - r_gnss_0.latitude)
    lon = r_gnss_0.longitude + alpha_gnss * (r_gnss_1.longitude - r_gnss_0.longitude)
    alt_agl = r0.altitude_agl_m + alpha * (r1.altitude_agl_m - r0.altitude_agl_m)
    alt_msl = (
        (r0.altitude_msl_m + alpha * (r1.altitude_msl_m - r0.altitude_msl_m))
        if (r0.altitude_msl_m is not None and r1.altitude_msl_m is not None)
        else (r0.altitude_msl_m or r1.altitude_msl_m)
    )

    return TelemetryRecord(
        timestamp=target_time,
        latitude=lat,
        longitude=lon,
        altitude_agl_m=alt_agl,
        altitude_msl_m=alt_msl,
        yaw_deg=_lerp_angle_deg(r0.yaw_deg, r1.yaw_deg, alpha),
        pitch_deg=_lerp_signed_angle_deg(r0.pitch_deg, r1.pitch_deg, alpha),
        roll_deg=_lerp_signed_angle_deg(r0.roll_deg, r1.roll_deg, alpha),
        gimbal_yaw_deg=_lerp_signed_angle_deg(r0.gimbal_yaw_deg, r1.gimbal_yaw_deg, alpha),
        gimbal_pitch_deg=_lerp_signed_angle_deg(r0.gimbal_pitch_deg, r1.gimbal_pitch_deg, alpha),
        gimbal_roll_deg=_lerp_signed_angle_deg(r0.gimbal_roll_deg, r1.gimbal_roll_deg, alpha),
        gnss_fix=True,
        gnss_sigma_m=r_gnss_0.gnss_sigma_m or r_gnss_1.gnss_sigma_m,
        altitude_sigma_m=r0.altitude_sigma_m or r1.altitude_sigma_m,
        attitude_sigma_deg=r0.attitude_sigma_deg or r1.attitude_sigma_deg,
    )

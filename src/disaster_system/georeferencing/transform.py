"""Coordinate frame rotations (Camera -> Gimbal -> UAV Body -> NED -> ENU) and WGS84 conversions.

Conventions documented explicitly:
1. Camera Optical Frame: +X right, +Y down, +Z forward along optical axis.
2. Gimbal / UAV Body Frame (FRD): +X forward (nose), +Y right wing, +Z down.
3. Local World Navigation Frame (NED): +X North, +Y East, +Z Down.
4. Local Tangent Plane (ENU): +X East, +Y North, +Z Up.
5. Euler Rotation Order: Intrinsic ZYX (Yaw around Z, then Pitch around Y, then Roll around X):
   - Yaw: clockwise from North in degrees (0=North, 90=East, 180=South, 270=West).
   - Pitch: nose-up positive in degrees (-90 = gimbal pointing nadir straight down).
   - Roll: right-wing-down positive in degrees.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from pyproj import Geod

_WGS84_GEOD = Geod(ellps="WGS84")

# Maps Camera (+x right, +y down, +z forward) -> Body/Gimbal FRD (+x forward, +y right, +z down)
R_FRD_FROM_CAM0 = np.array(
    [
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)

# Maps NED (North, East, Down) -> ENU (East, North, Up)
R_ENU_FROM_NED = np.array(
    [
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=np.float64,
)


def _rot_x(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def euler_zyx_matrix(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Compute intrinsic ZYX rotation matrix R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    mat = (
        _rot_z(math.radians(yaw_deg))
        @ _rot_y(math.radians(pitch_deg))
        @ _rot_x(math.radians(roll_deg))
    )
    return np.asarray(mat, dtype=np.float64)


def compute_camera_to_enu_matrix(
    yaw_deg: float,
    pitch_deg: float,
    roll_deg: float,
    gimbal_yaw_deg: float,
    gimbal_pitch_deg: float,
    gimbal_roll_deg: float,
    gimbal_mode: Literal["body_relative", "world_stabilized"] = "body_relative",
) -> np.ndarray:
    """Compute 3x3 rotation matrix mapping a vector in Camera Frame to World ENU Frame."""
    if gimbal_mode == "world_stabilized":
        # Stabilized gimbals compensate UAV pitch/roll directly against NED horizon
        r_ned_from_gimbal = euler_zyx_matrix(
            yaw_deg + gimbal_yaw_deg,
            gimbal_pitch_deg,
            gimbal_roll_deg,
        )
        r_ned_from_cam = r_ned_from_gimbal @ R_FRD_FROM_CAM0
    else:
        r_ned_from_body = euler_zyx_matrix(yaw_deg, pitch_deg, roll_deg)
        r_body_from_gimbal = euler_zyx_matrix(gimbal_yaw_deg, gimbal_pitch_deg, gimbal_roll_deg)
        r_ned_from_cam = r_ned_from_body @ r_body_from_gimbal @ R_FRD_FROM_CAM0

    return R_ENU_FROM_NED @ r_ned_from_cam


def enu_to_wgs84(
    origin_lat: float,
    origin_lon: float,
    east_m: float,
    north_m: float,
) -> tuple[float, float]:
    """Convert local ENU meter offsets to (latitude, longitude) on WGS84 ellipsoid."""
    dist_m = math.hypot(east_m, north_m)
    if dist_m < 1e-9:
        return float(origin_lat), float(origin_lon)
    azimuth_deg = math.degrees(math.atan2(east_m, north_m))
    lon_out, lat_out, _ = _WGS84_GEOD.fwd(origin_lon, origin_lat, azimuth_deg, dist_m)
    return float(lat_out), float(lon_out)


def wgs84_to_enu(
    origin_lat: float,
    origin_lon: float,
    target_lat: float,
    target_lon: float,
) -> tuple[float, float]:
    """Convert target WGS84 coordinates to local ENU (east_m, north_m) relative to origin."""
    az12, _, dist_m = _WGS84_GEOD.inv(origin_lon, origin_lat, target_lon, target_lat)
    az_rad = math.radians(az12)
    east_m = dist_m * math.sin(az_rad)
    north_m = dist_m * math.cos(az_rad)
    return float(east_m), float(north_m)

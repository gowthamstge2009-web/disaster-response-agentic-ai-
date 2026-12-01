"""Pure georeferencing projector with per-frame caching, DEM support, and error propagation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from disaster_system.config.loader import GeoreferencingSettings
from disaster_system.georeferencing.camera import pixel_to_camera_ray, world_ray_to_pixel
from disaster_system.georeferencing.transform import (
    compute_camera_to_enu_matrix,
    enu_to_wgs84,
    wgs84_to_enu,
)
from disaster_system.models import (
    CameraIntrinsics,
    Detection2D,
    GeoreferencedDetection,
    GeoreferenceFailure,
    ObjectClass,
    TelemetryRecord,
)


class DigitalElevationModel(Protocol):
    """Optional DEM interface returning terrain elevation (MSL meters) at (lat, lon)."""

    def elevation_msl(self, lat: float, lon: float) -> float: ...


@dataclass(frozen=True)
class FrameGeorefCache:
    """Cached per-frame rotation and telemetry constants to avoid redundant matrix math."""

    r_enu_from_cam: np.ndarray
    r_cam_from_enu: np.ndarray
    uav_lat: float
    uav_lon: float
    altitude_agl_m: float
    altitude_msl_m: float | None
    gnss_sigma_m: float
    altitude_sigma_m: float
    attitude_sigma_rad: float


class Georeferencer:
    """Converts 2D image detections into WGS84 coordinates with propagated uncertainty."""

    def __init__(
        self,
        camera: CameraIntrinsics,
        settings: GeoreferencingSettings | None = None,
        dem: DigitalElevationModel | None = None,
    ) -> None:
        self.camera = camera
        self.settings = settings or GeoreferencingSettings()
        self.dem = dem

    def build_frame_cache(self, telemetry: TelemetryRecord) -> FrameGeorefCache | str:
        """Precompute per-frame rotation matrix and validate telemetry sanity."""
        if not telemetry.has_valid_gnss:
            return "missing_gnss_fix"
        alt = telemetry.altitude_agl_m
        if (
            not math.isfinite(alt)
            or alt < self.settings.min_altitude_agl_m
            or alt > self.settings.max_altitude_agl_m
        ):
            return "invalid_altitude_agl"

        r_enu_cam = compute_camera_to_enu_matrix(
            yaw_deg=telemetry.yaw_deg,
            pitch_deg=telemetry.pitch_deg,
            roll_deg=telemetry.roll_deg,
            gimbal_yaw_deg=telemetry.gimbal_yaw_deg,
            gimbal_pitch_deg=telemetry.gimbal_pitch_deg,
            gimbal_roll_deg=telemetry.gimbal_roll_deg,
            gimbal_mode=self.camera.gimbal_mode,
        )
        assert telemetry.latitude is not None and telemetry.longitude is not None
        return FrameGeorefCache(
            r_enu_from_cam=r_enu_cam,
            r_cam_from_enu=r_enu_cam.T,
            uav_lat=telemetry.latitude,
            uav_lon=telemetry.longitude,
            altitude_agl_m=alt,
            altitude_msl_m=telemetry.altitude_msl_m,
            gnss_sigma_m=(
                telemetry.gnss_sigma_m
                if telemetry.gnss_sigma_m is not None
                else self.settings.default_gnss_sigma_m
            ),
            altitude_sigma_m=(
                telemetry.altitude_sigma_m
                if telemetry.altitude_sigma_m is not None
                else self.settings.default_altitude_sigma_m
            ),
            attitude_sigma_rad=math.radians(
                telemetry.attitude_sigma_deg
                if telemetry.attitude_sigma_deg is not None
                else self.settings.default_attitude_sigma_deg
            ),
        )

    def _intersect_ground(
        self,
        ray_enu: np.ndarray,
        cache: FrameGeorefCache,
    ) -> tuple[float, float, float, float] | str:
        """Intersect unit ENU ray with ground plane or iterative DEM surface.

        Returns (east_m, north_m, ground_alt_msl_m, slant_range_m) or failure reason string.
        """
        min_down_component = math.sin(math.radians(self.settings.min_depression_deg))
        # In ENU, downward rays have ray_enu[2] < 0
        if ray_enu[2] >= -min_down_component:
            return "ray_above_or_near_horizon"

        # Initial flat-ground intersection using AGL altitude
        t = -cache.altitude_agl_m / float(ray_enu[2])
        if t <= 0.0 or not math.isfinite(t):
            return "invalid_ray_intersection"

        east_m = float(ray_enu[0]) * t
        north_m = float(ray_enu[1]) * t
        ground_alt_msl = (
            (cache.altitude_msl_m - cache.altitude_agl_m)
            if cache.altitude_msl_m is not None
            else 0.0
        )

        # Optional DEM refinement (3 fixed-point iterations for terrain relief)
        if self.dem is not None and cache.altitude_msl_m is not None:
            for _ in range(3):
                lat_est, lon_est = enu_to_wgs84(cache.uav_lat, cache.uav_lon, east_m, north_m)
                ground_alt_msl = self.dem.elevation_msl(lat_est, lon_est)
                dz = cache.altitude_msl_m - ground_alt_msl
                if dz <= 1.0:
                    return "invalid_dem_clearance"
                t = -dz / float(ray_enu[2])
                east_m = float(ray_enu[0]) * t
                north_m = float(ray_enu[1]) * t

        return east_m, north_m, ground_alt_msl, t

    def _estimate_error_m(
        self,
        ray_enu: np.ndarray,
        slant_range_m: float,
        cache: FrameGeorefCache,
    ) -> float:
        """First-order covariance propagation of GNSS, altitude, and attitude uncertainty."""
        cos_theta = min(1.0, max(0.05, abs(float(ray_enu[2]))))
        tan_theta = math.sqrt(max(0.0, 1.0 - cos_theta * cos_theta)) / cos_theta
        err_gnss = cache.gnss_sigma_m
        err_alt = cache.altitude_sigma_m * tan_theta
        err_att = (slant_range_m / cos_theta) * cache.attitude_sigma_rad
        return float(math.sqrt(err_gnss * err_gnss + err_alt * err_alt + err_att * err_att))

    def project_pixel(
        self,
        u: float,
        v: float,
        telemetry: TelemetryRecord,
        cache: FrameGeorefCache | None = None,
    ) -> tuple[float, float, float, float] | str:
        """Project pixel (u, v) to (lat, lon, ground_alt_msl, estimated_error_m) or reason."""
        frame_cache = cache if cache is not None else self.build_frame_cache(telemetry)
        if isinstance(frame_cache, str):
            return frame_cache

        ray_cam = pixel_to_camera_ray(u, v, self.camera)
        ray_enu = frame_cache.r_enu_from_cam @ ray_cam
        hit = self._intersect_ground(ray_enu, frame_cache)
        if isinstance(hit, str):
            return hit

        east_m, north_m, ground_alt_msl, slant_range_m = hit
        lat, lon = enu_to_wgs84(frame_cache.uav_lat, frame_cache.uav_lon, east_m, north_m)
        err_m = self._estimate_error_m(ray_enu, slant_range_m, frame_cache)
        return lat, lon, ground_alt_msl, err_m

    def project_ground_to_pixel(
        self,
        target_lat: float,
        target_lon: float,
        telemetry: TelemetryRecord,
        cache: FrameGeorefCache | None = None,
    ) -> tuple[float, float] | None:
        """Inverse helper: project a WGS84 ground point back into pixel coordinates (u, v)."""
        frame_cache = cache if cache is not None else self.build_frame_cache(telemetry)
        if isinstance(frame_cache, str):
            return None
        east_m, north_m = wgs84_to_enu(
            frame_cache.uav_lat, frame_cache.uav_lon, target_lat, target_lon
        )
        vec_enu = np.array([east_m, north_m, -frame_cache.altitude_agl_m], dtype=np.float64)
        vec_cam = frame_cache.r_cam_from_enu @ vec_enu
        return world_ray_to_pixel(vec_cam, self.camera)

    def georeference_detection(
        self,
        detection: Detection2D,
        telemetry: TelemetryRecord,
        cache: FrameGeorefCache | None = None,
    ) -> GeoreferencedDetection | GeoreferenceFailure:
        """Georeference a tracked 2D detection using class-specific ground anchors."""
        if detection.object_class == ObjectClass.BUILDING:
            u, v = detection.bbox.center
        else:
            # Ground-contact anchor (bottom-center) for people and vehicles
            u, v = detection.bbox.bottom_center

        result = self.project_pixel(u, v, telemetry, cache=cache)
        if isinstance(result, str):
            return GeoreferenceFailure(
                detection_id=detection.detection_id,
                frame_index=detection.frame_index,
                reason=result,
            )
        lat, lon, alt_msl, err_m = result
        return GeoreferencedDetection(
            id=detection.detection_id,
            object_class=detection.object_class,
            confidence=detection.confidence,
            bbox=(
                detection.bbox.x1,
                detection.bbox.y1,
                detection.bbox.x2,
                detection.bbox.y2,
            ),
            latitude=lat,
            longitude=lon,
            altitude=alt_msl,
            timestamp=detection.timestamp,
            frame_index=detection.frame_index,
            track_id=detection.track_id if detection.track_id is not None else 0,
            estimated_error_m=err_m,
        )

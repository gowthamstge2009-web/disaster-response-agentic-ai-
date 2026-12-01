"""Unit and accuracy tests for camera undistortion, georeferencing math, and evaluation."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from disaster_system.config.loader import AppConfig
from disaster_system.georeferencing.camera import (
    distort_normalized,
    undistort_pixel,
)
from disaster_system.georeferencing.evaluate import (
    evaluate_georeferencing,
    haversine_distance_m,
    load_ground_truth_csv,
)
from disaster_system.georeferencing.projector import Georeferencer
from disaster_system.georeferencing.transform import enu_to_wgs84, wgs84_to_enu
from disaster_system.io.telemetry import interpolate_telemetry
from disaster_system.models import (
    BoundingBox,
    Detection2D,
    GeoreferencedDetection,
    GeoreferenceFailure,
    ObjectClass,
    TelemetryRecord,
)


class FlatOffsetDEM:
    """Test DEM stub adding 12 m terrain height."""

    def elevation_msl(self, lat: float, lon: float) -> float:
        return 12.0


def test_undistort_round_trip(default_config: AppConfig) -> None:
    cam = default_config.camera
    for u, v in [(200.0, 150.0), (640.0, 360.0), (1100.0, 620.0)]:
        x_u, y_u = undistort_pixel(u, v, cam)
        u_back, v_back = distort_normalized(x_u, y_u, cam)
        assert u_back == pytest.approx(u, abs=1e-4)
        assert v_back == pytest.approx(v, abs=1e-4)


def test_enu_wgs84_round_trip() -> None:
    lat0, lon0 = 13.012, 80.228
    lat1, lon1 = enu_to_wgs84(lat0, lon0, east_m=125.5, north_m=-84.2)
    east, north = wgs84_to_enu(lat0, lon0, lat1, lon1)
    assert east == pytest.approx(125.5, abs=1e-3)
    assert north == pytest.approx(-84.2, abs=1e-3)


def test_nadir_camera_center_and_offset(default_config: AppConfig) -> None:
    cam = default_config.camera.model_copy(update={"distortion_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0]})
    georef = Georeferencer(cam, default_config.georeferencing)
    rec = TelemetryRecord(
        timestamp=datetime(2026, 11, 15, 9, 0, tzinfo=UTC),
        latitude=13.0,
        longitude=80.0,
        altitude_agl_m=100.0,
        yaw_deg=0.0,
        pitch_deg=0.0,
        roll_deg=0.0,
        gimbal_yaw_deg=0.0,
        gimbal_pitch_deg=-90.0,
        gimbal_roll_deg=0.0,
    )
    res_center = georef.project_pixel(cam.cx, cam.cy, rec)
    assert not isinstance(res_center, str)
    lat_c, lon_c, _, err_c = res_center
    assert haversine_distance_m(13.0, 80.0, lat_c, lon_c) < 1e-4
    assert err_c > 0.0

    # Pixel shifted right by fx/2 -> 50 m East on ground at 100 m AGL
    res_right = georef.project_pixel(cam.cx + cam.fx * 0.5, cam.cy, rec)
    assert not isinstance(res_right, str)
    east, north = wgs84_to_enu(13.0, 80.0, res_right[0], res_right[1])
    assert east == pytest.approx(50.0, abs=0.05)
    assert north == pytest.approx(0.0, abs=0.05)


def test_tilted_camera_45deg_north(default_config: AppConfig) -> None:
    cam = default_config.camera.model_copy(update={"distortion_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0]})
    georef = Georeferencer(cam, default_config.georeferencing)
    rec = TelemetryRecord(
        timestamp=datetime(2026, 11, 15, 9, 0, tzinfo=UTC),
        latitude=13.0,
        longitude=80.0,
        altitude_agl_m=100.0,
        yaw_deg=0.0,
        pitch_deg=0.0,
        roll_deg=0.0,
        gimbal_yaw_deg=0.0,
        gimbal_pitch_deg=-45.0,
        gimbal_roll_deg=0.0,
    )
    res = georef.project_pixel(cam.cx, cam.cy, rec)
    assert not isinstance(res, str)
    east, north = wgs84_to_enu(13.0, 80.0, res[0], res[1])
    assert east == pytest.approx(0.0, abs=0.05)
    assert north == pytest.approx(100.0, abs=0.05)

    # World-stabilized gimbal mode ignores UAV roll/pitch
    cam_stab = cam.model_copy(update={"gimbal_mode": "world_stabilized"})
    georef_stab = Georeferencer(cam_stab, default_config.georeferencing)
    rec_pitched = rec.model_copy(update={"pitch_deg": 12.0, "roll_deg": -8.0})
    res_stab = georef_stab.project_pixel(cam.cx, cam.cy, rec_pitched)
    assert not isinstance(res_stab, str)
    e2, n2 = wgs84_to_enu(13.0, 80.0, res_stab[0], res_stab[1])
    assert e2 == pytest.approx(0.0, abs=0.05)
    assert n2 == pytest.approx(100.0, abs=0.05)


def test_georef_edge_cases_and_anchors(default_config: AppConfig) -> None:
    georef = Georeferencer(
        default_config.camera, default_config.georeferencing, dem=FlatOffsetDEM()
    )
    ts = datetime(2026, 11, 15, 9, 0, tzinfo=UTC)

    # Missing GNSS
    no_gnss = TelemetryRecord(
        timestamp=ts,
        latitude=None,
        longitude=None,
        altitude_agl_m=100.0,
        yaw_deg=0.0,
        gnss_fix=False,
    )
    assert georef.project_pixel(640.0, 360.0, no_gnss) == "missing_gnss_fix"

    # Invalid altitude
    bad_alt = TelemetryRecord(
        timestamp=ts, latitude=13.0, longitude=80.0, altitude_agl_m=1.0, yaw_deg=0.0
    )
    assert georef.project_pixel(640.0, 360.0, bad_alt) == "invalid_altitude_agl"

    # Ray above horizon (gimbal pitched upward +10 deg)
    horizon_rec = TelemetryRecord(
        timestamp=ts,
        latitude=13.0,
        longitude=80.0,
        altitude_agl_m=100.0,
        yaw_deg=0.0,
        gimbal_pitch_deg=10.0,
    )
    assert georef.project_pixel(640.0, 360.0, horizon_rec) == "ray_above_or_near_horizon"

    # Building uses center vs person uses bottom-center; DEM refines MSL
    ok_rec = TelemetryRecord(
        timestamp=ts,
        latitude=13.0,
        longitude=80.0,
        altitude_agl_m=100.0,
        altitude_msl_m=112.0,
        yaw_deg=0.0,
        gimbal_pitch_deg=-90.0,
    )
    det_person = Detection2D(
        frame_index=0,
        timestamp=ts,
        object_class=ObjectClass.PERSON,
        confidence=0.9,
        bbox=BoundingBox(x1=630, y1=340, x2=650, y2=360),
        track_id=1,
    )
    geo_res = georef.georeference_detection(det_person, ok_rec)
    assert isinstance(geo_res, GeoreferencedDetection)
    assert geo_res.altitude == pytest.approx(12.0, abs=0.1)

    fail_res = georef.georeference_detection(det_person, no_gnss)
    assert isinstance(fail_res, GeoreferenceFailure)


def test_telemetry_interpolation_bridges_missing_gnss() -> None:
    t0 = datetime(2026, 11, 15, 9, 0, 0, tzinfo=UTC)
    records = [
        TelemetryRecord(
            timestamp=t0,
            latitude=13.0,
            longitude=80.0,
            altitude_agl_m=100.0,
            yaw_deg=350.0,
            gnss_fix=True,
        ),
        TelemetryRecord(
            timestamp=t0 + timedelta(seconds=1),
            latitude=None,
            longitude=None,
            altitude_agl_m=100.0,
            yaw_deg=0.0,
            gnss_fix=False,
        ),
        TelemetryRecord(
            timestamp=t0 + timedelta(seconds=2),
            latitude=13.002,
            longitude=80.002,
            altitude_agl_m=100.0,
            yaw_deg=10.0,
            gnss_fix=True,
        ),
    ]
    mid = interpolate_telemetry(records, t0 + timedelta(seconds=1), max_gap_seconds=5.0)
    assert mid is not None
    assert mid.latitude == pytest.approx(13.001, abs=1e-6)
    assert mid.longitude == pytest.approx(80.001, abs=1e-6)
    # Circular interpolation between 350 and 10 passes through 0
    assert mid.yaw_deg == pytest.approx(0.0, abs=1e-3)


def test_accuracy_on_synthetic_ground_truth(
    default_config: AppConfig, synthetic_dataset: dict[str, Path], tmp_path: Path
) -> None:
    from disaster_system.agents.orchestrator import OrchestratorAgent

    orch = OrchestratorAgent(default_config)
    res = orch.run(
        video_path=synthetic_dataset["video"],
        telemetry_path=synthetic_dataset["telemetry"],
        sat_before_path=synthetic_dataset["sat_before"],
        sat_after_path=synthetic_dataset["sat_after"],
        roads_path=synthetic_dataset["roads"],
        population_path=synthetic_dataset["population"],
        hospitals_path=synthetic_dataset["hospitals"],
        shelters_path=synthetic_dataset["shelters"],
        critical_facilities_path=synthetic_dataset["critical_facilities"],
        resources_path=synthetic_dataset["resources"],
        buildings_path=synthetic_dataset["buildings"],
    )
    gt_rows = load_ground_truth_csv(synthetic_dataset["ground_truth"])
    report = evaluate_georeferencing(
        gt_rows,
        res["georeferenced_detections"],
        target_mean_error_m=10.0,
        report_dir=tmp_path,
    )
    assert report.matched_count > 0
    assert report.passed is True
    assert report.mean_error_m <= 10.0
    assert Path(str(report.histogram_path)).exists()

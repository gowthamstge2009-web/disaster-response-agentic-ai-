"""Deterministic synthetic flood disaster dataset generator for offline demo & testing."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from disaster_system.config.loader import AppConfig
from disaster_system.georeferencing.projector import Georeferencer
from disaster_system.georeferencing.transform import enu_to_wgs84
from disaster_system.models import ObjectClass, TelemetryRecord


@dataclass(frozen=True)
class SyntheticObject:
    object_id: str
    object_class: ObjectClass
    lat: float
    lon: float
    width_m: float
    height_m: float
    in_flood: bool


def generate_synthetic_dataset(
    output_dir: str | Path,
    config: AppConfig,
    num_frames: int = 45,
    fps: float = 15.0,
    seed: int = 42,
    inject_telemetry_noise: bool = True,
) -> dict[str, Path]:
    """Generate a physically consistent flood dataset (UAV, telemetry, satellite, GIS, GT)."""
    rng = np.random.default_rng(seed)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Anchor near Adyar River basin, Chennai (links to ISRO DMSP coastal flood use case)
    origin_lat, origin_lon = 13.0120, 80.2280

    # Define geographic bounding box (~600m x 600m)
    min_lat, min_lon = enu_to_wgs84(origin_lat, origin_lon, -300.0, -300.0)
    max_lat, max_lon = enu_to_wgs84(origin_lat, origin_lon, 300.0, 300.0)
    # Note: enu_to_wgs84 returns (lat, lon)
    south_lat, west_lon = min_lat, min_lon
    north_lat, east_lon = max_lat, max_lon

    # Define flood zone polygon in local ENU meters: roughly east [-110, 120], north [-70, 95]
    flood_enu = [(-110.0, -65.0), (120.0, -65.0), (120.0, 95.0), (-110.0, 95.0)]
    flood_wgs = [enu_to_wgs84(origin_lat, origin_lon, e, n) for e, n in flood_enu]

    # Create synthetic ground objects with known true WGS84 coordinates
    objects: list[SyntheticObject] = [
        SyntheticObject(
            "obj_person_1",
            ObjectClass.PERSON,
            *enu_to_wgs84(origin_lat, origin_lon, -15.0, 10.0),
            1.4,
            1.4,
            True,
        ),
        SyntheticObject(
            "obj_person_2",
            ObjectClass.PERSON,
            *enu_to_wgs84(origin_lat, origin_lon, 8.0, 18.0),
            1.4,
            1.4,
            True,
        ),
        SyntheticObject(
            "obj_person_3",
            ObjectClass.PERSON,
            *enu_to_wgs84(origin_lat, origin_lon, 45.0, -20.0),
            1.4,
            1.4,
            True,
        ),
        SyntheticObject(
            "obj_person_4",
            ObjectClass.PERSON,
            *enu_to_wgs84(origin_lat, origin_lon, -65.0, -90.0),
            1.4,
            1.4,
            False,
        ),
        SyntheticObject(
            "obj_vehicle_1",
            ObjectClass.VEHICLE,
            *enu_to_wgs84(origin_lat, origin_lon, -35.0, -10.0),
            4.6,
            2.4,
            True,
        ),
        SyntheticObject(
            "obj_vehicle_2",
            ObjectClass.VEHICLE,
            *enu_to_wgs84(origin_lat, origin_lon, 55.0, 35.0),
            4.8,
            2.5,
            True,
        ),
        SyntheticObject(
            "obj_vehicle_3",
            ObjectClass.VEHICLE,
            *enu_to_wgs84(origin_lat, origin_lon, -90.0, -105.0),
            4.5,
            2.3,
            False,
        ),
        SyntheticObject(
            "obj_bldg_1",
            ObjectClass.BUILDING,
            *enu_to_wgs84(origin_lat, origin_lon, -25.0, 40.0),
            14.0,
            11.0,
            True,
        ),
        SyntheticObject(
            "obj_bldg_2",
            ObjectClass.BUILDING,
            *enu_to_wgs84(origin_lat, origin_lon, 35.0, -30.0),
            15.0,
            12.0,
            True,
        ),
        SyntheticObject(
            "obj_bldg_3",
            ObjectClass.BUILDING,
            *enu_to_wgs84(origin_lat, origin_lon, 95.0, -110.0),
            14.0,
            10.0,
            False,
        ),
    ]

    # 1. Generate Satellite Before/After PNG + .pgw world file (300x300 covering 600m x 600m)
    sat_w, sat_h = 300, 300
    px_x = (east_lon - west_lon) / sat_w
    px_y = -(north_lat - south_lat) / sat_h

    # Dry green/tan land base
    before_rgb = np.zeros((sat_h, sat_w, 3), dtype=np.uint8)
    before_rgb[:, :] = [110, 145, 95]  # RGB earthy green-brown
    # Permanent narrow river channel at far north edge (always water)
    before_rgb[10:26, :] = [40, 105, 175]
    # Road grid lines in dry gray
    before_rgb[145:153, :] = [130, 130, 130]
    before_rgb[:, 145:153] = [130, 130, 130]

    after_rgb = before_rgb.copy()
    # Map flood_wgs to satellite pixels
    sat_poly = np.array(
        [
            [
                int((lon - west_lon) / px_x),
                int((lat - north_lat) / px_y),
            ]
            for lat, lon in flood_wgs
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(after_rgb, [sat_poly], color=(35, 110, 185))  # RGB floodwater

    before_path = out / "sat_before.png"
    after_path = out / "sat_after.png"
    cv2.imwrite(str(before_path), cv2.cvtColor(before_rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(after_path), cv2.cvtColor(after_rgb, cv2.COLOR_RGB2BGR))

    pgw_content = f"{px_x:.10f}\n0.0\n0.0\n{px_y:.10f}\n{west_lon:.10f}\n{north_lat:.10f}\n"
    before_path.with_suffix(".pgw").write_text(pgw_content, encoding="utf-8")
    after_path.with_suffix(".pgw").write_text(pgw_content, encoding="utf-8")

    # 2. Generate UAV trajectory, video frames, telemetry CSV, and Ground Truth CSV
    start_time = datetime(2026, 11, 15, 9, 0, 0, tzinfo=UTC)
    georef = Georeferencer(config.camera, config.georeferencing)

    video_path = out / "uav_mission.mp4"
    fourcc = int(cv2.VideoWriter_fourcc(*"mp4v"))  # type: ignore[attr-defined]
    writer = cv2.VideoWriter(
        str(video_path),
        fourcc,
        fps,
        (config.camera.image_width, config.camera.image_height),
    )

    telemetry_rows: list[dict[str, object]] = []
    gt_rows: list[dict[str, object]] = []

    for f_idx in range(num_frames):
        t_s = f_idx / fps
        ts = start_time + timedelta(seconds=t_s)
        # UAV flies smoothly from (-40, -50) to (+40, +35) at 115m AGL with slight pitch/roll
        uav_e = -30.0 + 60.0 * (f_idx / max(1, num_frames - 1))
        uav_n = -35.0 + 65.0 * (f_idx / max(1, num_frames - 1))
        uav_lat, uav_lon = enu_to_wgs84(origin_lat, origin_lon, uav_e, uav_n)
        true_rec = TelemetryRecord(
            timestamp=ts,
            latitude=uav_lat,
            longitude=uav_lon,
            altitude_agl_m=115.0,
            altitude_msl_m=122.0,
            yaw_deg=15.0,
            pitch_deg=2.0,
            roll_deg=-1.5,
            gimbal_yaw_deg=0.0,
            gimbal_pitch_deg=-78.0,  # Tilted forward-looking oblique view (~12 deg off nadir)
            gimbal_roll_deg=0.0,
            gnss_fix=True,
            gnss_sigma_m=1.2,
            altitude_sigma_m=0.8,
            attitude_sigma_deg=0.35,
        )

        # Render synthetic aerial frame (BGR)
        frame = np.full(
            (config.camera.image_height, config.camera.image_width, 3),
            (72, 108, 76),
            dtype=np.uint8,
        )
        cache = georef.build_frame_cache(true_rec)
        assert not isinstance(cache, str)

        # Draw flood zone polygon projected into camera frame
        flood_px = []
        for flat, flon in flood_wgs:
            uv = georef.project_ground_to_pixel(flat, flon, true_rec, cache=cache)
            if uv is not None:
                flood_px.append([int(round(uv[0])), int(round(uv[1]))])
        if len(flood_px) >= 3:
            cv2.fillPoly(frame, [np.array(flood_px, dtype=np.int32)], color=(160, 105, 40))

        # Draw ground road strip
        r_pts = [
            georef.project_ground_to_pixel(
                *enu_to_wgs84(origin_lat, origin_lon, -180.0, 0.0), true_rec, cache
            ),
            georef.project_ground_to_pixel(
                *enu_to_wgs84(origin_lat, origin_lon, 180.0, 0.0), true_rec, cache
            ),
        ]
        if r_pts[0] is not None and r_pts[1] is not None:
            cv2.line(
                frame,
                (int(r_pts[0][0]), int(r_pts[0][1])),
                (int(r_pts[1][0]), int(r_pts[1][1])),
                (65, 65, 68),
                18,
            )

        # Project and draw each synthetic object
        px_per_m = config.camera.fx / true_rec.altitude_agl_m
        for obj in objects:
            uv = georef.project_ground_to_pixel(obj.lat, obj.lon, true_rec, cache=cache)
            if uv is None:
                continue
            u, v = uv
            if not (
                25 <= u <= config.camera.image_width - 25
                and 25 <= v <= config.camera.image_height - 25
            ):
                continue
            bw = max(8, int(round(obj.width_m * px_per_m * 0.45)))
            bh = max(8, int(round(obj.height_m * px_per_m * 0.45)))

            if obj.object_class == ObjectClass.BUILDING:
                # Footprint center anchor
                x1, y1 = int(u - bw / 2), int(v - bh / 2)
                x2, y2 = int(u + bw / 2), int(v + bh / 2)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (50, 80, 215), -1)  # BGR terracotta roof
                cv2.rectangle(frame, (x1, y1), (x2, y2), (30, 40, 110), 2)
            elif obj.object_class == ObjectClass.VEHICLE:
                # Bottom-center anchor
                x1, y1 = int(u - bw / 2), int(v - bh)
                x2, y2 = int(u + bw / 2), int(v)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (18, 215, 240), -1)  # BGR bright yellow
                cv2.rectangle(frame, (x1, y1), (x2, y2), (20, 90, 110), 1)
            else:
                # Person: bottom-center anchor, high-vis magenta vest
                x1, y1 = int(u - bw / 2), int(v - bh)
                x2, y2 = int(u + bw / 2), int(v)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (190, 45, 225), -1)  # BGR magenta

            if f_idx % 5 == 0:
                gt_rows.append(
                    {
                        "id": f"{obj.object_id}_f{f_idx}",
                        "object_class": obj.object_class.value,
                        "latitude": round(obj.lat, 7),
                        "longitude": round(obj.lon, 7),
                        "frame_index": f_idx,
                    }
                )

        writer.write(frame)

        # Record every-3-frames telemetry (with optional realistic GNSS/attitude noise)
        if f_idx % 3 == 0 or f_idx == num_frames - 1:
            gnss_e_noise = float(rng.normal(0.0, 1.0)) if inject_telemetry_noise else 0.0
            gnss_n_noise = float(rng.normal(0.0, 1.0)) if inject_telemetry_noise else 0.0
            noisy_lat, noisy_lon = enu_to_wgs84(uav_lat, uav_lon, gnss_e_noise, gnss_n_noise)
            att_noise = float(rng.normal(0.0, 0.25)) if inject_telemetry_noise else 0.0
            # Simulate 1 dropped GNSS fix mid-flight to test interpolation resilience
            is_dropped = f_idx == 18
            telemetry_rows.append(
                {
                    "timestamp": ts.isoformat(),
                    "latitude": "" if is_dropped else round(noisy_lat, 7),
                    "longitude": "" if is_dropped else round(noisy_lon, 7),
                    "altitude_agl_m": round(
                        115.0 + (float(rng.normal(0.0, 0.4)) if inject_telemetry_noise else 0.0), 3
                    ),
                    "altitude_msl_m": 122.0,
                    "yaw_deg": round(15.0 + att_noise, 3),
                    "pitch_deg": round(2.0 + att_noise, 3),
                    "roll_deg": round(-1.5 + att_noise, 3),
                    "gimbal_yaw_deg": 0.0,
                    "gimbal_pitch_deg": -78.0,
                    "gimbal_roll_deg": 0.0,
                    "gnss_fix": "false" if is_dropped else "true",
                    "gnss_sigma_m": 1.2,
                    "altitude_sigma_m": 0.8,
                    "attitude_sigma_deg": 0.35,
                }
            )

    writer.release()

    telemetry_path = out / "telemetry.csv"
    with telemetry_path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = list(telemetry_rows[0].keys())
        csv_writer = csv.DictWriter(handle, fieldnames=fieldnames)
        csv_writer.writeheader()
        csv_writer.writerows(telemetry_rows)

    gt_path = out / "ground_truth.csv"
    with gt_path.open("w", encoding="utf-8", newline="") as handle:
        gt_writer = csv.DictWriter(
            handle, fieldnames=["id", "object_class", "latitude", "longitude", "frame_index"]
        )
        gt_writer.writeheader()
        gt_writer.writerows(gt_rows)

    # 3. Generate GeoJSON Geospatial Layers
    def _pt(e: float, n: float) -> list[float]:
        la, lo = enu_to_wgs84(origin_lat, origin_lon, e, n)
        return [round(lo, 7), round(la, 7)]

    roads_fc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [_pt(-240, 0), _pt(0, 0), _pt(240, 0)],
                },
                "properties": {
                    "id": "road_1",
                    "name": "Riverfront Causeway",
                    "road_type": "primary",
                },
            },
            {
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [_pt(0, -240), _pt(0, 0), _pt(0, 240)],
                },
                "properties": {
                    "id": "road_2",
                    "name": "Central Bridge Link",
                    "road_type": "secondary",
                },
            },
            {
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [
                        _pt(-240, -160),
                        _pt(0, -160),
                        _pt(240, -160),
                        _pt(240, 180),
                        _pt(-240, 180),
                    ],
                },
                "properties": {
                    "id": "road_3",
                    "name": "Southern Bypass Corridor",
                    "road_type": "arterial",
                },
            },
            {
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [_pt(-240, -160), _pt(-240, 0), _pt(-240, 180)],
                },
                "properties": {
                    "id": "road_4",
                    "name": "Western Perimeter Road",
                    "road_type": "arterial",
                },
            },
        ],
    }

    pop_poly = [_pt(-130, -90), _pt(130, -90), _pt(130, 110), _pt(-130, 110), _pt(-130, -90)]
    population_fc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [pop_poly]},
                "properties": {
                    "id": "pop_ward_12",
                    "name": "Kotturpuram Ward 12",
                    "population": 1450,
                    "vulnerability_index": 0.78,
                },
            }
        ],
    }

    hospitals_fc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": _pt(235, -155)},
                "properties": {
                    "id": "hosp_1",
                    "name": "Adyar General Hospital",
                    "beds_available": 42,
                },
            },
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": _pt(-235, 175)},
                "properties": {
                    "id": "hosp_2",
                    "name": "Guindy Trauma Center",
                    "beds_available": 28,
                },
            },
        ],
    }

    shelters_fc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": _pt(-225, -155)},
                "properties": {
                    "id": "shelter_1",
                    "name": "Anna University Relief Camp",
                    "capacity": 600,
                },
            },
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": _pt(230, 170)},
                "properties": {
                    "id": "shelter_2",
                    "name": "Velachery Community Shelter",
                    "capacity": 450,
                },
            },
        ],
    }

    critical_fc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": _pt(20, 20)},
                "properties": {
                    "id": "crit_1",
                    "name": "Substation Alpha-3",
                    "facility_type": "power_substation",
                },
            },
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": _pt(-45, 35)},
                "properties": {
                    "id": "crit_2",
                    "name": "Primary School Shelter Node",
                    "facility_type": "school",
                },
            },
        ],
    }

    resources_fc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": _pt(-220, -150)},
                "properties": {
                    "id": "boat_1",
                    "name": "NDRF Inflatable Boat 1",
                    "resource_type": "boat",
                    "capacity": 8,
                },
            },
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": _pt(225, -150)},
                "properties": {
                    "id": "amb_1",
                    "name": "108 Ambulance Unit A",
                    "resource_type": "ambulance",
                    "capacity": 2,
                },
            },
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": _pt(-230, 165)},
                "properties": {
                    "id": "team_1",
                    "name": "SDRF Swift Rescue Team",
                    "resource_type": "rescue_team",
                    "capacity": 12,
                },
            },
        ],
    }

    buildings_fc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [round(o.lon, 7), round(o.lat, 7)]},
                "properties": {
                    "id": o.object_id,
                    "name": f"Structure {o.object_id}",
                    "building_type": "residential",
                },
            }
            for o in objects
            if o.object_class == ObjectClass.BUILDING
        ],
    }

    paths: dict[str, Path] = {
        "video": video_path,
        "telemetry": telemetry_path,
        "ground_truth": gt_path,
        "sat_before": before_path,
        "sat_after": after_path,
        "roads": out / "roads.geojson",
        "population": out / "population.geojson",
        "hospitals": out / "hospitals.geojson",
        "shelters": out / "shelters.geojson",
        "critical_facilities": out / "critical_facilities.geojson",
        "resources": out / "resources.geojson",
        "buildings": out / "buildings.geojson",
    }
    for key, data in [
        ("roads", roads_fc),
        ("population", population_fc),
        ("hospitals", hospitals_fc),
        ("shelters", shelters_fc),
        ("critical_facilities", critical_fc),
        ("resources", resources_fc),
        ("buildings", buildings_fc),
    ]:
        paths[key].write_text(json.dumps(data, indent=2), encoding="utf-8")

    return paths

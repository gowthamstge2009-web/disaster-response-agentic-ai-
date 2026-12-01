"""Tests for WCAG 2.1 AA accessibility, XSS protection, and hardened HTTP viewer."""

from __future__ import annotations

import threading
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from disaster_system.api_or_ui.server import RateLimiter, create_mission_server
from disaster_system.config.loader import SecuritySettings
from disaster_system.io.vector import GeospatialLayers
from disaster_system.models import (
    DamageAssessmentResult,
    FloodChangeResult,
    GeoreferencedDetection,
    ObjectClass,
    PriorityZone,
    ResourceAllocation,
    ResponsePlan,
    RiskLevel,
    ScoringFactor,
)
from disaster_system.visualization.map_builder import build_interactive_map
from disaster_system.visualization.report_builder import build_recommendations_reports


def test_accessible_html_and_xss_escaping(tmp_path: Path) -> None:
    damage = DamageAssessmentResult(
        flooded_area_sq_km=0.12,
        buildings_affected_total=1,
        buildings_high_risk=1,
        buildings_medium_risk=0,
        buildings_low_risk=0,
        estimated_people_at_risk_layer=120,
        uav_detected_people_in_flood=2,
        uav_unique_people_total=2,
        uav_unique_vehicles_total=0,
        uav_unique_buildings_total=1,
        blocked_roads_count=1,
    )
    plan = ResponsePlan(
        generated_at=datetime.now(UTC),
        summary="Flood summary <script>alert('xss')</script>",
        priority_zones=[
            PriorityZone(
                zone_id="zone_1",
                rank=1,
                priority_level=RiskLevel.HIGH,
                score=0.82,
                centroid_lat=13.012,
                centroid_lon=80.228,
                people_detected=2,
                population_at_risk=120,
                vehicles_detected=0,
                buildings_affected=1,
                nearest_road_blocked=True,
                nearest_critical_facility="School <img src=x onerror=alert(1)>",
                nearest_critical_distance_km=0.1,
                factors=[
                    ScoringFactor(
                        name="people_at_risk",
                        raw_value=2.0,
                        normalized_value=0.8,
                        weight=0.4,
                        weighted_contribution=0.32,
                        detail="2 people in flood",
                    )
                ],
                explanation="Priority 1: 2 people stranded",
            )
        ],
        allocations=[
            ResourceAllocation(
                resource_id="boat_1",
                resource_type="boat",
                resource_name="Boat 1",
                assigned_zone_id="zone_1",
                target_lat=13.012,
                target_lon=80.228,
                nearest_hospital="General Hospital",
                hospital_distance_km=1.4,
                nearest_shelter="Relief Camp",
                shelter_distance_km=0.9,
                route_status="boat_water_access",
                route_distance_km=0.5,
                estimated_eta_minutes=2.0,
                route_coordinates=[(13.011, 80.227), (13.012, 80.228)],
                rationale="Water ingress",
            )
        ],
    )
    dets = [
        GeoreferencedDetection(
            id="det1",
            object_class=ObjectClass.PERSON,
            confidence=0.91,
            bbox=(10, 10, 20, 30),
            latitude=13.012,
            longitude=80.228,
            altitude=7.0,
            timestamp=datetime.now(UTC),
            frame_index=0,
            track_id=1,
            estimated_error_m=1.5,
        )
    ]
    flood_res = FloodChangeResult(
        sensor_type="optical",
        flooded_area_sq_km=0.12,
        polygon_count=0,
        flood_geojson={"type": "FeatureCollection", "features": []},
        pixel_count_changed=0,
        bounds_wgs84=(80.22, 13.01, 80.23, 13.02),
    )

    _, rec_html = build_recommendations_reports(tmp_path, damage, plan)
    map_html = build_interactive_map(
        tmp_path / "map.html",
        dets,
        flood_res,
        damage,
        plan,
        GeospatialLayers(),
        annotated_video_rel="annotated.mp4",
        captions_rel="annotated.vtt",
        transcript_events=["[0.0s] Person #1"],
    )

    for page in (rec_html.read_text(encoding="utf-8"), map_html.read_text(encoding="utf-8")):
        assert "<header" in page and "<main" in page and "<footer" in page
        assert page.count("<h1") == 1
        assert "skip-link" in page
        assert "prefers-reduced-motion" in page
        assert 'value="ta"' in page and 'value="hi"' in page
        assert "<script>alert('xss')</script>" not in page
        assert "<img src=x onerror=alert(1)>" not in page
    assert '<track kind="captions"' in map_html.read_text(encoding="utf-8")


def test_http_viewer_security_headers_and_rate_limit(tmp_path: Path) -> None:
    (tmp_path / "map.html").write_text("<h1>Safe Map</h1>", encoding="utf-8")
    limiter = RateLimiter(max_per_minute=2)
    assert limiter.allow("127.0.0.1") is True
    assert limiter.allow("127.0.0.1") is True
    assert limiter.allow("127.0.0.1") is False

    server = create_mission_server(tmp_path, host="127.0.0.1", port=0, security=SecuritySettings())
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as resp:
            assert resp.status == 200
            assert resp.headers.get("X-Content-Type-Options") == "nosniff"
            assert resp.headers.get("X-Frame-Options") == "SAMEORIGIN"
            assert "Content-Security-Policy" in resp.headers
    finally:
        server.shutdown()
        server.server_close()

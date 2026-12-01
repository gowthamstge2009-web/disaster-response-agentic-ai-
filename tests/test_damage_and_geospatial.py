"""Tests for spatial indexing, flood-avoiding Dijkstra routing, and damage analysis."""

from __future__ import annotations

from datetime import UTC, datetime

from shapely.geometry import LineString, Point, Polygon

from disaster_system.damage.analyzer import analyze_damage
from disaster_system.geospatial.index import SpatialIndex
from disaster_system.geospatial.routing import RoadGraph
from disaster_system.io.vector import GeoFeature, GeospatialLayers
from disaster_system.models import (
    FloodChangeResult,
    GeoreferencedDetection,
    ObjectClass,
    RiskLevel,
)


def test_road_graph_avoids_blocked_segments() -> None:
    roads = [
        GeoFeature(
            "r_blocked",
            LineString([(80.200, 13.000), (80.205, 13.000)]),
            {"name": "Flooded Direct"},
        ),
        GeoFeature(
            "r_detour_1", LineString([(80.200, 13.000), (80.200, 13.003)]), {"name": "Detour North"}
        ),
        GeoFeature(
            "r_detour_2", LineString([(80.200, 13.003), (80.205, 13.003)]), {"name": "Detour East"}
        ),
        GeoFeature(
            "r_detour_3", LineString([(80.205, 13.003), (80.205, 13.000)]), {"name": "Detour South"}
        ),
    ]
    graph = RoadGraph(roads, blocked_road_ids={"r_blocked"}, max_snap_distance_m=300.0)
    route = graph.shortest_path(13.000, 80.200, 13.000, 80.205)
    assert route.accessible is True
    # Detour goes north -> east -> south, so it visits lat 13.003
    assert any(abs(lat - 13.003) < 1e-4 for lat, _lon in route.coordinates)


def test_damage_analysis_and_spatial_index() -> None:
    flood_poly = Polygon([(80.220, 13.010), (80.223, 13.010), (80.223, 13.013), (80.220, 13.013)])
    flood_res = FloodChangeResult(
        sensor_type="optical",
        flooded_area_sq_km=0.10,
        polygon_count=1,
        flood_geojson={
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": flood_poly.__geo_interface__,
                    "properties": {"id": "f1"},
                }
            ],
        },
        pixel_count_changed=400,
        bounds_wgs84=(80.219, 13.009, 80.224, 13.014),
    )
    layers = GeospatialLayers(
        roads=[
            GeoFeature(
                "r1", LineString([(80.219, 13.0115), (80.224, 13.0115)]), {"name": "Main St"}
            ),
            GeoFeature(
                "r2", LineString([(80.219, 13.008), (80.224, 13.008)]), {"name": "Dry Bypass"}
            ),
        ],
        population=[
            GeoFeature("p1", flood_poly, {"population": 500}),
        ],
        buildings=[
            GeoFeature("b_in", Point(80.2215, 13.0115), {}),
            GeoFeature("b_far", Point(80.2300, 13.0200), {}),
        ],
    )
    dets = [
        GeoreferencedDetection(
            id="d1",
            object_class=ObjectClass.PERSON,
            confidence=0.9,
            bbox=(10, 10, 20, 30),
            latitude=13.0115,
            longitude=80.2215,
            altitude=10.0,
            timestamp=datetime.now(UTC),
            frame_index=0,
            track_id=1,
            estimated_error_m=1.5,
        )
    ]
    dmg = analyze_damage(flood_res, dets, layers)
    assert dmg.blocked_roads_count == 1
    assert dmg.blocked_roads[0].road_id == "r1"
    assert dmg.buildings_high_risk == 1
    assert dmg.buildings_low_risk == 1
    assert dmg.estimated_people_at_risk_layer >= 450
    assert dmg.uav_detected_people_in_flood == 1

    idx = SpatialIndex(layers.buildings)
    nearest = idx.nearest_feature(Point(80.2216, 13.0115))
    assert nearest is not None and nearest[0].feature_id == "b_in"
    assert RiskLevel.HIGH.value == "High"

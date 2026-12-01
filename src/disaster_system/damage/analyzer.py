"""Flood impact computation: affected buildings, people at risk, blocked roads, and risk rules."""

from __future__ import annotations

from pyproj import Transformer
from shapely.geometry import Point, mapping, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from disaster_system.config.loader import DamageAssessmentSettings
from disaster_system.georeferencing.evaluate import haversine_distance_m
from disaster_system.geospatial.index import SpatialIndex, project_geometry
from disaster_system.io.vector import GeospatialLayers
from disaster_system.models import (
    BlockedRoadSegment,
    BuildingRisk,
    DamageAssessmentResult,
    FloodChangeResult,
    GeoreferencedDetection,
    ObjectClass,
    RiskLevel,
)


def _deduplicate_tracks(
    detections: list[GeoreferencedDetection],
) -> dict[int, GeoreferencedDetection]:
    """Keep the highest-confidence georeferenced record per (object_class, track_id)."""
    best: dict[tuple[ObjectClass, int], GeoreferencedDetection] = {}
    for det in detections:
        key = (det.object_class, det.track_id)
        prev = best.get(key)
        if prev is None or det.confidence > prev.confidence:
            best[key] = det
    return {idx: d for idx, d in enumerate(best.values())}


def _classify_building_risk(
    dist_to_flood_m: float,
    near_critical: bool,
    settings: DamageAssessmentSettings,
) -> tuple[RiskLevel, str]:
    """Deterministic documented building damage/risk classification rule.

    Rule:
    - High: Building footprint intersects flood polygon (dist <= building_buffer_high_m),
      or is within medium buffer AND co-located near a critical facility.
    - Medium: Building lies within building_buffer_medium_m (default 35 m) of flood boundary.
    - Low: Outside medium proximity buffer.
    """
    if dist_to_flood_m <= settings.building_buffer_high_m:
        return RiskLevel.HIGH, "Direct flood inundation intersection (distance <= high buffer)"
    if dist_to_flood_m <= settings.building_buffer_medium_m:
        if near_critical:
            return (
                RiskLevel.HIGH,
                "Within flood proximity buffer and adjacent to critical facility",
            )
        return (
            RiskLevel.MEDIUM,
            f"Within {settings.building_buffer_medium_m:.0f}m flood proximity buffer",
        )
    return RiskLevel.LOW, "Outside immediate flood inundation buffer"


def analyze_damage(
    flood_result: FloodChangeResult,
    detections: list[GeoreferencedDetection],
    layers: GeospatialLayers,
    settings: DamageAssessmentSettings | None = None,
    equal_area_crs: str = "EPSG:6933",
) -> DamageAssessmentResult:
    """Combine satellite flood polygons, UAV detections, and GIS layers into impact metrics."""
    cfg = settings or DamageAssessmentSettings()
    to_metric = Transformer.from_crs("EPSG:4326", equal_area_crs, always_xy=True)

    flood_geoms = [
        shape(feat["geometry"]) for feat in flood_result.flood_geojson.get("features", [])
    ]
    flood_union_wgs: BaseGeometry | None = unary_union(flood_geoms) if flood_geoms else None
    flood_union_metric: BaseGeometry | None = (
        project_geometry(flood_union_wgs, to_metric)
        if flood_union_wgs is not None and not flood_union_wgs.is_empty
        else None
    )

    unique_dets = list(_deduplicate_tracks(detections).values())
    unique_people = [d for d in unique_dets if d.object_class == ObjectClass.PERSON]
    unique_vehicles = [d for d in unique_dets if d.object_class == ObjectClass.VEHICLE]
    unique_buildings = [d for d in unique_dets if d.object_class == ObjectClass.BUILDING]

    # Spatial indices for O(log n) lookups
    road_index = SpatialIndex(layers.roads, metric_crs=equal_area_crs)
    pop_index = SpatialIndex(layers.population, metric_crs=equal_area_crs)
    crit_index = SpatialIndex(layers.critical_facilities, metric_crs=equal_area_crs)

    # 1. Blocked roads intersecting flood polygon (with configurable buffer)
    blocked_roads: list[BlockedRoadSegment] = []
    if flood_union_wgs is not None:
        candidate_roads = road_index.query_within_distance_m(
            flood_union_wgs, cfg.road_intersection_buffer_m
        )
        for road in candidate_roads:
            road_m = road_index.to_metric(road.geometry)
            blocked_roads.append(
                BlockedRoadSegment(
                    road_id=road.feature_id,
                    name=str(road.properties.get("name", road.feature_id)),
                    road_type=str(road.properties.get("road_type", "road")),
                    length_m=round(float(road_m.length), 2),
                    geometry_geojson=mapping(road.geometry),
                )
            )

    # 2. Estimated people at risk from population polygons (area-weighted overlap)
    people_at_risk_layer = 0
    if flood_union_wgs is not None and flood_union_metric is not None:
        overlapping_pop = pop_index.query_intersecting(flood_union_wgs)
        for pop_feat in overlapping_pop:
            pop_val = float(pop_feat.properties.get("population", 0) or 0)
            pop_geom_m = pop_index.to_metric(pop_feat.geometry)
            if pop_geom_m.area > 0:
                overlap_ratio = min(
                    1.0, float(pop_geom_m.intersection(flood_union_metric).area / pop_geom_m.area)
                )
                people_at_risk_layer += int(round(pop_val * overlap_ratio))
            else:
                people_at_risk_layer += int(round(pop_val))

    # 3. UAV people inside flood zone
    uav_people_in_flood = 0
    if flood_union_metric is not None:
        for person in unique_people:
            pt_m = project_geometry(Point(person.longitude, person.latitude), to_metric)
            if pt_m.distance(flood_union_metric) <= 2.0:
                uav_people_in_flood += 1

    # 4. Building risk assessment (combine GIS buildings + unique UAV buildings, deduplicate <= 12m)
    building_candidates: list[tuple[str, str, float, float]] = []
    for b in layers.buildings:
        centroid = b.geometry.centroid
        building_candidates.append(
            (b.feature_id, "geospatial", float(centroid.y), float(centroid.x))
        )
    for ub in unique_buildings:
        # Deduplicate against GIS buildings within 12 m
        is_dup = any(
            haversine_distance_m(ub.latitude, ub.longitude, lat, lon) <= 12.0
            for _, _, lat, lon in building_candidates
        )
        if not is_dup:
            building_candidates.append(
                (f"uav_bldg_{ub.track_id}", "uav", ub.latitude, ub.longitude)
            )

    building_risks: list[BuildingRisk] = []
    high_cnt = med_cnt = low_cnt = 0
    for bid, src, blat, blon in building_candidates:
        pt_wgs = Point(blon, blat)
        pt_m = project_geometry(pt_wgs, to_metric)
        dist_m = (
            float(pt_m.distance(flood_union_metric)) if flood_union_metric is not None else 9999.0
        )
        near_crit = False
        if layers.critical_facilities:
            nearest_crit = crit_index.nearest_feature(pt_wgs)
            if nearest_crit is not None and nearest_crit[1] <= cfg.critical_facility_bonus_m:
                near_crit = True

        risk_level, reason = _classify_building_risk(dist_m, near_crit, cfg)
        if risk_level == RiskLevel.HIGH:
            high_cnt += 1
        elif risk_level == RiskLevel.MEDIUM:
            med_cnt += 1
        else:
            low_cnt += 1

        if risk_level in (RiskLevel.HIGH, RiskLevel.MEDIUM) or flood_union_metric is None:
            building_risks.append(
                BuildingRisk(
                    building_id=bid,
                    source="uav" if src == "uav" else "geospatial",
                    latitude=blat,
                    longitude=blon,
                    risk_level=risk_level,
                    distance_to_flood_m=round(dist_m, 2),
                    rule_reason=reason,
                )
            )

    return DamageAssessmentResult(
        flooded_area_sq_km=flood_result.flooded_area_sq_km,
        buildings_affected_total=high_cnt + med_cnt,
        buildings_high_risk=high_cnt,
        buildings_medium_risk=med_cnt,
        buildings_low_risk=low_cnt,
        building_risks=building_risks,
        estimated_people_at_risk_layer=people_at_risk_layer,
        uav_detected_people_in_flood=uav_people_in_flood,
        uav_unique_people_total=len(unique_people),
        uav_unique_vehicles_total=len(unique_vehicles),
        uav_unique_buildings_total=len(unique_buildings),
        blocked_roads_count=len(blocked_roads),
        blocked_roads=blocked_roads,
    )

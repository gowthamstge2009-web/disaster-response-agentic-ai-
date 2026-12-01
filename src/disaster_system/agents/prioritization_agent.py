"""PrioritizationAgent: deterministic explainable scoring of disaster intervention zones."""

from __future__ import annotations

from dataclasses import dataclass, field

from shapely.geometry import Point, shape
from shapely.ops import unary_union

from disaster_system.agents.base import BaseAgent
from disaster_system.config.loader import AppConfig
from disaster_system.georeferencing.evaluate import haversine_distance_m
from disaster_system.geospatial.index import SpatialIndex
from disaster_system.io.vector import GeospatialLayers
from disaster_system.models import (
    AgentMessage,
    DamageAssessmentResult,
    FloodChangeResult,
    GeoreferencedDetection,
    ObjectClass,
    PriorityZone,
    RiskLevel,
    ScoringFactor,
)


@dataclass
class _ZoneCluster:
    center_lat: float
    center_lon: float
    people: int = 0
    vehicles: int = 0
    buildings: int = 0
    detections: list[GeoreferencedDetection] = field(default_factory=list)


def _dedupe_by_track(detections: list[GeoreferencedDetection]) -> list[GeoreferencedDetection]:
    seen: dict[tuple[ObjectClass, int], GeoreferencedDetection] = {}
    for d in detections:
        k = (d.object_class, d.track_id)
        if k not in seen or d.confidence > seen[k].confidence:
            seen[k] = d
    return list(seen.values())


class PrioritizationAgent(BaseAgent):
    """Scores disaster zones by people at risk, vulnerability, access, and critical facilities."""

    name = "PrioritizationAgent"

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def _cluster_detections(
        self,
        unique_dets: list[GeoreferencedDetection],
        flood_result: FloodChangeResult,
    ) -> list[_ZoneCluster]:
        radius_m = self.config.prioritization.cluster_radius_m
        clusters: list[_ZoneCluster] = []

        # Prioritize clustering around people first, then vehicles/buildings
        ordered = sorted(
            unique_dets,
            key=lambda d: (0 if d.object_class == ObjectClass.PERSON else 1, -d.confidence),
        )
        for det in ordered:
            matched: _ZoneCluster | None = None
            for cl in clusters:
                if (
                    haversine_distance_m(det.latitude, det.longitude, cl.center_lat, cl.center_lon)
                    <= radius_m
                ):
                    matched = cl
                    break
            if matched is None:
                matched = _ZoneCluster(center_lat=det.latitude, center_lon=det.longitude)
                clusters.append(matched)
            matched.detections.append(det)
            n = len(matched.detections)
            matched.center_lat = (matched.center_lat * (n - 1) + det.latitude) / n
            matched.center_lon = (matched.center_lon * (n - 1) + det.longitude) / n
            if det.object_class == ObjectClass.PERSON:
                matched.people += 1
            elif det.object_class == ObjectClass.VEHICLE:
                matched.vehicles += 1
            else:
                matched.buildings += 1

        # If no UAV detections exist, synthesize cluster centers from flood polygons
        if not clusters:
            for feat in flood_result.flood_geojson.get("features", []):
                c = shape(feat["geometry"]).centroid
                clusters.append(_ZoneCluster(center_lat=float(c.y), center_lon=float(c.x)))

        return clusters

    def handle(self, message: AgentMessage) -> AgentMessage:
        detections: list[GeoreferencedDetection] = message.payload["georeferenced_detections"]
        flood_result: FloodChangeResult = message.payload["flood_result"]
        damage: DamageAssessmentResult = message.payload["damage_assessment"]
        layers: GeospatialLayers = message.payload["layers"]

        unique_dets = _dedupe_by_track(detections)
        clusters = self._cluster_detections(unique_dets, flood_result)

        eq_crs = self.config.change_detection.equal_area_crs
        pop_index = SpatialIndex(layers.population, metric_crs=eq_crs)
        crit_index = SpatialIndex(layers.critical_facilities, metric_crs=eq_crs)
        hosp_index = SpatialIndex(layers.hospitals, metric_crs=eq_crs)
        road_index = SpatialIndex(layers.roads, metric_crs=eq_crs)
        blocked_ids = {r.road_id for r in damage.blocked_roads}

        flood_geoms = [
            shape(feat["geometry"]) for feat in flood_result.flood_geojson.get("features", [])
        ]
        flood_union = unary_union(flood_geoms) if flood_geoms else None
        weights = self.config.prioritization.weights

        scored_zones: list[PriorityZone] = []
        for idx, cl in enumerate(clusters):
            pt = Point(cl.center_lon, cl.center_lat)
            in_flood = bool(flood_union is not None and flood_union.buffer(0.0002).intersects(pt))

            # Population overlap & vulnerability near zone
            pop_nearby = pop_index.query_within_distance_m(pt, 100.0)
            pop_est = sum(int(f.properties.get("population", 0) or 0) for f in pop_nearby)
            vuln_vals = [
                float(f.properties.get("vulnerability_index", 0.5) or 0.5) for f in pop_nearby
            ]
            vuln_norm = min(
                1.0, max(0.0, max(vuln_vals) if vuln_vals else (0.7 if in_flood else 0.3))
            )

            # People-at-risk normalized score (UAV detections carry high urgency weight)
            people_signal = cl.people * 2.5 + min(pop_est / 400.0, 2.0) + (1.0 if in_flood else 0.0)
            people_norm = min(1.0, people_signal / 6.0)

            # Accessibility penalty: check if nearest road is blocked
            nearest_road = road_index.nearest_feature(pt)
            road_blocked = bool(
                nearest_road is not None and nearest_road[0].feature_id in blocked_ids
            )
            access_norm = 1.0 if road_blocked else (0.45 if in_flood else 0.1)

            # Proximity to critical facilities or hospitals
            crit_nearest = crit_index.nearest_feature(pt)
            hosp_nearest = hosp_index.nearest_feature(pt)
            crit_name: str | None = None
            crit_dist_km: float | None = None
            if crit_nearest is not None:
                crit_name = str(crit_nearest[0].properties.get("name", crit_nearest[0].feature_id))
                crit_dist_km = round(crit_nearest[1] / 1000.0, 3)
                crit_norm = max(0.0, min(1.0, 1.0 - (crit_nearest[1] / 500.0)))
            elif hosp_nearest is not None:
                crit_name = str(hosp_nearest[0].properties.get("name", hosp_nearest[0].feature_id))
                crit_dist_km = round(hosp_nearest[1] / 1000.0, 3)
                crit_norm = max(0.0, min(1.0, 1.0 - (hosp_nearest[1] / 1500.0)))
            else:
                crit_norm = 0.2

            factors = [
                ScoringFactor(
                    name="people_at_risk",
                    raw_value=float(cl.people),
                    normalized_value=round(people_norm, 4),
                    weight=weights.people_at_risk,
                    weighted_contribution=round(people_norm * weights.people_at_risk, 4),
                    detail=(
                        f"{cl.people} UAV people, {pop_est} nearby population, "
                        f"in_flood={in_flood}"
                    ),
                ),
                ScoringFactor(
                    name="vulnerability",
                    raw_value=round(vuln_norm, 3),
                    normalized_value=round(vuln_norm, 4),
                    weight=weights.vulnerability,
                    weighted_contribution=round(vuln_norm * weights.vulnerability, 4),
                    detail=f"Vulnerability {vuln_norm:.2f}, {cl.buildings} nearby structures",
                ),
                ScoringFactor(
                    name="accessibility_penalty",
                    raw_value=1.0 if road_blocked else 0.0,
                    normalized_value=round(access_norm, 4),
                    weight=weights.accessibility_penalty,
                    weighted_contribution=round(access_norm * weights.accessibility_penalty, 4),
                    detail=(
                        f"Nearest road '{nearest_road[0].properties.get('name', 'road')}' BLOCKED"
                        if road_blocked and nearest_road is not None
                        else "Nearby road segment open or partially accessible"
                    ),
                ),
                ScoringFactor(
                    name="critical_facility_proximity",
                    raw_value=crit_dist_km if crit_dist_km is not None else 0.0,
                    normalized_value=round(crit_norm, 4),
                    weight=weights.critical_facility_proximity,
                    weighted_contribution=round(crit_norm * weights.critical_facility_proximity, 4),
                    detail=(
                        f"Nearest facility '{crit_name}' at {crit_dist_km:.2f} km"
                        if crit_name is not None and crit_dist_km is not None
                        else "No critical facility within range"
                    ),
                ),
            ]

            total_score = round(sum(f.weighted_contribution for f in factors), 4)
            if total_score >= self.config.prioritization.high_priority_threshold:
                p_level = RiskLevel.HIGH
            elif total_score >= self.config.prioritization.medium_priority_threshold:
                p_level = RiskLevel.MEDIUM
            else:
                p_level = RiskLevel.LOW

            road_note = "nearest road blocked" if road_blocked else "road access open"
            hosp_note = (
                f"hospital {hosp_nearest[1] / 1000.0:.2f} km away"
                if hosp_nearest is not None
                else "hospital distance unknown"
            )
            flood_note = "within flood zone" if in_flood else "near flood perimeter"
            reason = (
                f"{cl.people} people & {cl.vehicles} vehicles detected {flood_note}, "
                f"{road_note}, {hosp_note} (score={total_score:.2f})."
            )

            scored_zones.append(
                PriorityZone(
                    zone_id=f"zone_{idx + 1}",
                    rank=idx + 1,
                    priority_level=p_level,
                    score=total_score,
                    centroid_lat=round(cl.center_lat, 7),
                    centroid_lon=round(cl.center_lon, 7),
                    people_detected=cl.people,
                    population_at_risk=pop_est,
                    vehicles_detected=cl.vehicles,
                    buildings_affected=cl.buildings,
                    nearest_road_blocked=road_blocked,
                    nearest_critical_facility=crit_name,
                    nearest_critical_distance_km=crit_dist_km,
                    factors=factors,
                    explanation=reason,
                )
            )

        scored_zones.sort(key=lambda z: z.score, reverse=True)
        ranked: list[PriorityZone] = []
        for rank_idx, z in enumerate(
            scored_zones[: self.config.prioritization.max_priority_zones], start=1
        ):
            ranked.append(
                z.model_copy(
                    update={
                        "rank": rank_idx,
                        "zone_id": f"zone_{rank_idx}",
                        "explanation": f"Priority {rank_idx}: {z.explanation}",
                    }
                )
            )

        return self.make_response(message, {"priority_zones": ranked})

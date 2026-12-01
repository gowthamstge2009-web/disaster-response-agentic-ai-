"""ResponsePlanningAgent: assigns rescue resources, routes around blocked roads, and finds aid."""

from __future__ import annotations

from datetime import UTC, datetime

from disaster_system.agents.base import BaseAgent
from disaster_system.config.loader import AppConfig
from disaster_system.georeferencing.evaluate import haversine_distance_m
from disaster_system.geospatial.routing import RoadGraph
from disaster_system.io.vector import GeoFeature, GeospatialLayers
from disaster_system.models import (
    AgentMessage,
    DamageAssessmentResult,
    PriorityZone,
    ResourceAllocation,
    ResponsePlan,
)


def _nearest_facility_via_graph(
    lat: float,
    lon: float,
    facilities: list[GeoFeature],
    graph: RoadGraph,
) -> tuple[str | None, float | None]:
    if not facilities:
        return None, None
    best_name: str | None = None
    best_dist_km: float | None = None
    for fac in facilities:
        c = fac.geometry.centroid
        route = graph.shortest_path(lat, lon, float(c.y), float(c.x))
        dist_km = (
            route.distance_km
            if route.accessible
            else round(haversine_distance_m(lat, lon, float(c.y), float(c.x)) / 1000.0, 3)
        )
        if best_dist_km is None or dist_km < best_dist_km:
            best_dist_km = dist_km
            best_name = str(fac.properties.get("name", fac.feature_id))
    return best_name, best_dist_km


class ResponsePlanningAgent(BaseAgent):
    """Assigns boats, ambulances, and rescue teams to priority zones over open routes."""

    name = "ResponsePlanningAgent"

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def handle(self, message: AgentMessage) -> AgentMessage:
        zones: list[PriorityZone] = message.payload["priority_zones"]
        damage: DamageAssessmentResult = message.payload["damage_assessment"]
        layers: GeospatialLayers = message.payload["layers"]

        blocked_ids = {r.road_id for r in damage.blocked_roads}
        graph = RoadGraph(
            layers.roads,
            blocked_road_ids=blocked_ids,
            max_snap_distance_m=self.config.response_planning.max_route_snap_distance_m,
        )

        available = list(layers.resources)
        allocations: list[ResourceAllocation] = []

        for zone in zones:
            if not available:
                break

            # Select best matching resource: boats preferred when nearest road is blocked
            def _score_resource(
                res: GeoFeature, target_zone: PriorityZone = zone
            ) -> tuple[int, float]:
                rtype = str(res.properties.get("resource_type", "rescue_team")).lower()
                c = res.geometry.centroid
                straight_km = (
                    haversine_distance_m(
                        target_zone.centroid_lat,
                        target_zone.centroid_lon,
                        float(c.y),
                        float(c.x),
                    )
                    / 1000.0
                )
                if target_zone.nearest_road_blocked and rtype == "boat":
                    return (0, straight_km)
                if not target_zone.nearest_road_blocked and rtype in {"ambulance", "rescue_team"}:
                    return (0, straight_km)
                return (1, straight_km)

            chosen = min(available, key=_score_resource)
            available.remove(chosen)

            rc = chosen.geometry.centroid
            res_lat, res_lon = float(rc.y), float(rc.x)
            rtype = str(chosen.properties.get("resource_type", "rescue_team"))
            rname = str(chosen.properties.get("name", chosen.feature_id))

            hosp_name, hosp_km = _nearest_facility_via_graph(
                zone.centroid_lat, zone.centroid_lon, layers.hospitals, graph
            )
            shelter_name, shelter_km = _nearest_facility_via_graph(
                zone.centroid_lat, zone.centroid_lon, layers.shelters, graph
            )

            if rtype.lower() == "boat":
                straight_km = round(
                    haversine_distance_m(res_lat, res_lon, zone.centroid_lat, zone.centroid_lon)
                    / 1000.0,
                    3,
                )
                eta = round((straight_km / self.config.response_planning.boat_speed_kmh) * 60.0, 1)
                route_status = "boat_water_access"
                route_km = straight_km
                route_coords = [(res_lat, res_lon), (zone.centroid_lat, zone.centroid_lon)]
                rationale = (
                    f"Assigned {rname} (boat) for direct water ingress to {zone.zone_id} "
                    f"because road access is compromised; hospital: {hosp_name} ({hosp_km} km), "
                    f"shelter: {shelter_name} ({shelter_km} km)."
                )
            else:
                route = graph.shortest_path(res_lat, res_lon, zone.centroid_lat, zone.centroid_lon)
                if route.accessible:
                    route_status = "open_road"
                    route_km = route.distance_km
                    route_coords = route.coordinates
                    eta = round(
                        (route_km / self.config.response_planning.default_road_speed_kmh) * 60.0, 1
                    )
                    rationale = (
                        f"Assigned {rname} ({rtype}) via open road ({route_km:.2f} km, "
                        f"ETA {eta:.1f} min), avoiding {damage.blocked_roads_count} blocked road; "
                        f"hospital: {hosp_name} ({hosp_km} km), "
                        f"shelter: {shelter_name} ({shelter_km} km)."
                    )
                else:
                    straight_km = round(
                        haversine_distance_m(res_lat, res_lon, zone.centroid_lat, zone.centroid_lon)
                        / 1000.0,
                        3,
                    )
                    route_status = "no_open_road_fallback"
                    route_km = straight_km
                    route_coords = [(res_lat, res_lon), (zone.centroid_lat, zone.centroid_lon)]
                    eta = round(
                        (straight_km / self.config.response_planning.boat_speed_kmh) * 60.0, 1
                    )
                    rationale = (
                        f"Advisory fallback for {rname} ({rtype}) toward {zone.zone_id}: "
                        "open road unavailable; stage at perimeter and transfer via boat/foot. "
                        f"Hospital: {hosp_name} ({hosp_km} km), "
                        f"shelter: {shelter_name} ({shelter_km} km)."
                    )

            allocations.append(
                ResourceAllocation(
                    resource_id=chosen.feature_id,
                    resource_type=rtype,
                    resource_name=rname,
                    assigned_zone_id=zone.zone_id,
                    target_lat=zone.centroid_lat,
                    target_lon=zone.centroid_lon,
                    nearest_hospital=hosp_name,
                    hospital_distance_km=hosp_km,
                    nearest_shelter=shelter_name,
                    shelter_distance_km=shelter_km,
                    route_status=route_status,
                    route_distance_km=route_km,
                    estimated_eta_minutes=eta,
                    route_coordinates=route_coords,
                    rationale=rationale,
                )
            )

        summary = (
            f"Flooded area {damage.flooded_area_sq_km:.4f} sq km; "
            f"{damage.buildings_affected_total} buildings affected "
            f"({damage.buildings_high_risk} High, {damage.buildings_medium_risk} Medium); "
            f"{damage.blocked_roads_count} road(s) blocked; "
            f"{len(zones)} priority zone(s) ranked; {len(allocations)} resource(s) assigned."
        )

        plan = ResponsePlan(
            generated_at=datetime.now(UTC),
            advisory_only=True,
            human_approval_required=True,
            summary=summary,
            priority_zones=zones,
            allocations=allocations,
            unassigned_resources=[str(r.properties.get("name", r.feature_id)) for r in available],
        )
        return self.make_response(message, {"response_plan": plan})

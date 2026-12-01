"""Lightweight Dijkstra road router avoiding flood-blocked road segments."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

from shapely.geometry import LineString, MultiLineString

from disaster_system.georeferencing.evaluate import haversine_distance_m
from disaster_system.io.vector import GeoFeature


@dataclass(frozen=True)
class RouteResult:
    """Computed road path between origin and destination."""

    accessible: bool
    distance_km: float
    coordinates: list[tuple[float, float]]  # (lat, lon)


def _snap_key(lon: float, lat: float) -> tuple[float, float]:
    """Quantize vertex coordinates to ~0.1 m grid for topological graph connectivity."""
    return (round(lon, 6), round(lat, 6))


class RoadGraph:
    """Adjacency graph built from unblocked GeoJSON road segments."""

    def __init__(
        self,
        roads: list[GeoFeature],
        blocked_road_ids: set[str] | None = None,
        max_snap_distance_m: float = 500.0,
    ) -> None:
        self.blocked_ids = blocked_road_ids or set()
        self.max_snap_distance_m = max_snap_distance_m
        self.adj: dict[tuple[float, float], list[tuple[tuple[float, float], float]]] = {}
        self.nodes: list[tuple[float, float]] = []
        self._build_graph(roads)

    def _add_linestring(self, line: LineString) -> None:
        coords = list(line.coords)
        for i in range(len(coords) - 1):
            u = _snap_key(float(coords[i][0]), float(coords[i][1]))
            v = _snap_key(float(coords[i + 1][0]), float(coords[i + 1][1]))
            if u == v:
                continue
            dist_m = haversine_distance_m(u[1], u[0], v[1], v[0])
            self.adj.setdefault(u, []).append((v, dist_m))
            self.adj.setdefault(v, []).append((u, dist_m))

    def _build_graph(self, roads: list[GeoFeature]) -> None:
        for feat in roads:
            if feat.feature_id in self.blocked_ids:
                continue
            geom = feat.geometry
            if isinstance(geom, LineString):
                self._add_linestring(geom)
            elif isinstance(geom, MultiLineString):
                for part in geom.geoms:
                    self._add_linestring(part)
        self.nodes = list(self.adj.keys())

    def _nearest_node(self, lat: float, lon: float) -> tuple[tuple[float, float] | None, float]:
        if not self.nodes:
            return None, math.inf
        best_node: tuple[float, float] | None = None
        best_dist = math.inf
        for node in self.nodes:
            d = haversine_distance_m(lat, lon, node[1], node[0])
            if d < best_dist:
                best_dist = d
                best_node = node
        return best_node, best_dist

    def shortest_path(
        self,
        start_lat: float,
        start_lon: float,
        goal_lat: float,
        goal_lon: float,
    ) -> RouteResult:
        """Find shortest accessible route via Dijkstra on non-blocked road edges."""
        start_node, start_snap_m = self._nearest_node(start_lat, start_lon)
        goal_node, goal_snap_m = self._nearest_node(goal_lat, goal_lon)
        if (
            start_node is None
            or goal_node is None
            or start_snap_m > self.max_snap_distance_m
            or goal_snap_m > self.max_snap_distance_m
        ):
            return RouteResult(accessible=False, distance_km=0.0, coordinates=[])

        dist: dict[tuple[float, float], float] = {start_node: 0.0}
        prev: dict[tuple[float, float], tuple[float, float]] = {}
        heap: list[tuple[float, tuple[float, float]]] = [(0.0, start_node)]

        while heap:
            cur_d, u = heapq.heappop(heap)
            if u == goal_node:
                break
            if cur_d > dist.get(u, math.inf):
                continue
            for v, edge_m in self.adj.get(u, []):
                nd = cur_d + edge_m
                if nd < dist.get(v, math.inf):
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(heap, (nd, v))

        if goal_node not in dist:
            return RouteResult(accessible=False, distance_km=0.0, coordinates=[])

        # Reconstruct (lat, lon) path
        path_nodes: list[tuple[float, float]] = []
        cur: tuple[float, float] | None = goal_node
        while cur is not None:
            path_nodes.append((cur[1], cur[0]))
            cur = prev.get(cur)
        path_nodes.reverse()

        full_coords = [(start_lat, start_lon), *path_nodes, (goal_lat, goal_lon)]
        total_m = dist[goal_node] + start_snap_m + goal_snap_m
        return RouteResult(
            accessible=True,
            distance_km=round(total_m / 1000.0, 3),
            coordinates=full_coords,
        )

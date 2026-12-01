"""O(log n) STRtree spatial indexing and equal-area geometric helpers."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import shapely
from pyproj import Transformer
from shapely import STRtree
from shapely.geometry.base import BaseGeometry

from disaster_system.io.vector import GeoFeature


def project_geometry(geom: BaseGeometry, transformer: Transformer) -> BaseGeometry:
    """Vectorized Shapely 2.x coordinate projection without deprecation warnings."""

    def _fn(coords: np.ndarray) -> np.ndarray:
        if coords.size == 0:
            return coords
        xs, ys = transformer.transform(coords[:, 0], coords[:, 1])
        return np.column_stack((xs, ys))

    return shapely.transform(geom, _fn)


class SpatialIndex:
    """STRtree-backed spatial index for fast O(log n) geospatial queries."""

    def __init__(self, features: Iterable[GeoFeature], metric_crs: str = "EPSG:6933") -> None:
        self.features = list(features)
        self.metric_crs = metric_crs
        self._to_metric = Transformer.from_crs("EPSG:4326", metric_crs, always_xy=True)
        self._geometries_wgs = [f.geometry for f in self.features]
        self._geometries_metric = [
            project_geometry(g, self._to_metric) for g in self._geometries_wgs
        ]
        self._tree_wgs = STRtree(self._geometries_wgs) if self._geometries_wgs else None
        self._tree_metric = STRtree(self._geometries_metric) if self._geometries_metric else None

    def to_metric(self, geom_wgs: BaseGeometry) -> BaseGeometry:
        """Project a WGS84 geometry into equal-area metric meters."""
        return project_geometry(geom_wgs, self._to_metric)

    def query_intersecting(self, geom_wgs: BaseGeometry) -> list[GeoFeature]:
        """Return all features whose geometry intersects ``geom_wgs`` in O(log n) time."""
        if self._tree_wgs is None:
            return []
        indices = self._tree_wgs.query(geom_wgs, predicate="intersects")
        return [self.features[int(i)] for i in indices]

    def query_within_distance_m(
        self, geom_wgs: BaseGeometry, distance_m: float
    ) -> list[GeoFeature]:
        """Return features within ``distance_m`` meters using metric STRtree."""
        if self._tree_metric is None:
            return []
        geom_m = self.to_metric(geom_wgs)
        indices = self._tree_metric.query(geom_m.buffer(distance_m), predicate="intersects")
        return [self.features[int(i)] for i in indices]

    def nearest_feature(self, geom_wgs: BaseGeometry) -> tuple[GeoFeature, float] | None:
        """Return nearest feature and metric distance in meters in O(log n) time."""
        if self._tree_metric is None or not self.features:
            return None
        geom_m = self.to_metric(geom_wgs)
        nearest_idx = int(self._tree_metric.nearest(geom_m))
        dist_m = float(geom_m.distance(self._geometries_metric[nearest_idx]))
        return self.features[nearest_idx], dist_m

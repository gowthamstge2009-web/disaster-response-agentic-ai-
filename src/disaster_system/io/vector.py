"""GeoJSON geospatial layer loader with schema validation and text sanitization."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry

from disaster_system.config.loader import SecuritySettings
from disaster_system.io.validators import validate_and_load_geojson


@dataclass(frozen=True)
class GeoFeature:
    """Validated vector feature in WGS84."""

    feature_id: str
    geometry: BaseGeometry
    properties: dict[str, Any]


@dataclass
class GeospatialLayers:
    """Container for all mission GeoJSON layers."""

    roads: list[GeoFeature] = field(default_factory=list)
    population: list[GeoFeature] = field(default_factory=list)
    hospitals: list[GeoFeature] = field(default_factory=list)
    shelters: list[GeoFeature] = field(default_factory=list)
    critical_facilities: list[GeoFeature] = field(default_factory=list)
    resources: list[GeoFeature] = field(default_factory=list)
    buildings: list[GeoFeature] = field(default_factory=list)


def _parse_layer(
    path: str | Path | None, security: SecuritySettings, prefix: str
) -> list[GeoFeature]:
    if path is None:
        return []
    p = Path(path)
    if not p.exists():
        return []
    fc = validate_and_load_geojson(p, security)
    result: list[GeoFeature] = []
    for idx, feat in enumerate(fc["features"]):
        geom = shape(feat["geometry"])
        props = feat["properties"]
        fid = str(props.get("id") or f"{prefix}_{idx + 1}")
        result.append(GeoFeature(feature_id=fid, geometry=geom, properties=props))
    return result


def load_geospatial_layers(
    roads_path: str | Path | None = None,
    population_path: str | Path | None = None,
    hospitals_path: str | Path | None = None,
    shelters_path: str | Path | None = None,
    critical_facilities_path: str | Path | None = None,
    resources_path: str | Path | None = None,
    buildings_path: str | Path | None = None,
    security: SecuritySettings | None = None,
) -> GeospatialLayers:
    """Load and validate all available GeoJSON layers."""
    sec = security or SecuritySettings()
    return GeospatialLayers(
        roads=_parse_layer(roads_path, sec, "road"),
        population=_parse_layer(population_path, sec, "pop"),
        hospitals=_parse_layer(hospitals_path, sec, "hosp"),
        shelters=_parse_layer(shelters_path, sec, "shelter"),
        critical_facilities=_parse_layer(critical_facilities_path, sec, "crit"),
        resources=_parse_layer(resources_path, sec, "res"),
        buildings=_parse_layer(buildings_path, sec, "bldg"),
    )

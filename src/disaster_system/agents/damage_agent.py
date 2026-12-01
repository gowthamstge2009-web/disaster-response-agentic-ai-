"""DamageAssessmentAgent: satellite flood change detection + spatial impact analysis."""

from __future__ import annotations

from pathlib import Path

from disaster_system.agents.base import BaseAgent
from disaster_system.config.loader import AppConfig
from disaster_system.damage.analyzer import analyze_damage
from disaster_system.detection.change_detection import detect_flood_change
from disaster_system.io.raster import load_geo_raster
from disaster_system.io.vector import GeospatialLayers
from disaster_system.models import (
    AgentMessage,
    FloodChangeResult,
    GeoreferencedDetection,
)


class DamageAssessmentAgent(BaseAgent):
    """Performs multi-temporal flood mapping and infrastructure/population impact scoring."""

    name = "DamageAssessmentAgent"

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def handle(self, message: AgentMessage) -> AgentMessage:
        before_path = message.payload.get("sat_before_path")
        after_path = message.payload.get("sat_after_path")
        detections: list[GeoreferencedDetection] = message.payload["georeferenced_detections"]
        layers: GeospatialLayers = message.payload["layers"]

        if before_path and after_path:
            before_raster = load_geo_raster(Path(str(before_path)), self.config.security)
            after_raster = load_geo_raster(Path(str(after_path)), self.config.security)
            flood_result = detect_flood_change(
                before_raster, after_raster, self.config.change_detection
            )
        else:
            flood_result = FloodChangeResult(
                sensor_type=self.config.change_detection.sensor_type,
                flooded_area_sq_km=0.0,
                polygon_count=0,
                flood_geojson={"type": "FeatureCollection", "features": []},
                pixel_count_changed=0,
                bounds_wgs84=(0.0, 0.0, 0.0, 0.0),
            )

        damage = analyze_damage(
            flood_result=flood_result,
            detections=detections,
            layers=layers,
            settings=self.config.damage_assessment,
            equal_area_crs=self.config.change_detection.equal_area_crs,
        )
        return self.make_response(
            message,
            {
                "flood_result": flood_result,
                "damage_assessment": damage,
            },
        )

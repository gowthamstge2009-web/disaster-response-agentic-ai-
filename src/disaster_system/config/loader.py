"""YAML configuration models and startup validator."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from disaster_system.models import CameraIntrinsics
from disaster_system.utils.security import validate_safe_path


class SystemSettings(BaseModel):
    mode: Literal["standard", "lite"] = "standard"
    offline_only: bool = True
    enable_llm_explanations: bool = False
    max_agent_retries: int = Field(default=2, ge=0, le=5)
    retry_backoff_seconds: float = Field(default=0.2, ge=0.0, le=10.0)
    default_language: Literal["en", "ta", "hi"] = "en"


class SecuritySettings(BaseModel):
    max_video_size_mb: float = Field(default=500.0, gt=0.0)
    max_video_duration_seconds: float = Field(default=1800.0, gt=0.0)
    max_raster_size_mb: float = Field(default=250.0, gt=0.0)
    max_geojson_size_mb: float = Field(default=50.0, gt=0.0)
    max_csv_size_mb: float = Field(default=50.0, gt=0.0)
    max_json_size_mb: float = Field(default=20.0, gt=0.0)
    max_upload_size_mb: float = Field(default=25.0, gt=0.0)
    rate_limit_requests_per_minute: int = Field(default=60, ge=1)
    allowed_origins: list[str] = Field(
        default_factory=lambda: ["http://127.0.0.1:8080", "http://localhost:8080"]
    )


class GeoreferencingSettings(BaseModel):
    min_altitude_agl_m: float = Field(default=5.0, gt=0.0)
    max_altitude_agl_m: float = Field(default=1500.0, gt=0.0)
    min_depression_deg: float = Field(default=5.0, gt=0.1, le=89.0)
    max_interpolation_gap_seconds: float = Field(default=5.0, ge=0.0)
    default_gnss_sigma_m: float = Field(default=1.5, ge=0.0)
    default_altitude_sigma_m: float = Field(default=1.0, ge=0.0)
    default_attitude_sigma_deg: float = Field(default=0.5, ge=0.0)
    target_mean_error_m: float = Field(default=10.0, gt=0.0)

    @model_validator(mode="after")
    def check_alt_bounds(self) -> GeoreferencingSettings:
        if self.min_altitude_agl_m >= self.max_altitude_agl_m:
            raise ValueError("min_altitude_agl_m must be less than max_altitude_agl_m")
        return self


class DetectionSettings(BaseModel):
    backend: Literal["auto", "onnx", "edge_lite"] = "auto"
    onnx_model_path: str | None = None
    input_width: int = Field(default=640, ge=64)
    input_height: int = Field(default=384, ge=64)
    frame_skip: int = Field(default=1, ge=1, le=60)
    confidence_threshold: float = Field(default=0.35, gt=0.0, le=1.0)
    nms_iou_threshold: float = Field(default=0.45, gt=0.0, le=1.0)
    max_detections_per_frame: int = Field(default=100, ge=1, le=1000)
    target_classes: list[str] = Field(default_factory=lambda: ["person", "vehicle", "building"])


class TrackingSettings(BaseModel):
    high_conf_threshold: float = Field(default=0.50, gt=0.0, le=1.0)
    low_conf_threshold: float = Field(default=0.20, ge=0.0, le=1.0)
    iou_match_threshold: float = Field(default=0.25, gt=0.0, le=1.0)
    max_lost_frames: int = Field(default=15, ge=1, le=300)
    min_track_hits: int = Field(default=1, ge=1, le=20)

    @model_validator(mode="after")
    def check_thresholds(self) -> TrackingSettings:
        if self.low_conf_threshold > self.high_conf_threshold:
            raise ValueError("low_conf_threshold cannot exceed high_conf_threshold")
        return self


class ChangeDetectionSettings(BaseModel):
    sensor_type: Literal["optical", "sar"] = "optical"
    ndwi_threshold: float = Field(default=0.08, ge=-1.0, le=1.0)
    rgb_water_index_threshold: float = Field(default=0.05, ge=-1.0, le=1.0)
    sar_water_threshold_db: float = Field(default=-15.0, ge=-40.0, le=10.0)
    min_flood_polygon_area_m2: float = Field(default=200.0, ge=0.0)
    morphology_kernel_size: int = Field(default=5, ge=1, le=31)
    equal_area_crs: str = "EPSG:6933"


class DamageAssessmentSettings(BaseModel):
    building_buffer_high_m: float = Field(default=0.0, ge=0.0)
    building_buffer_medium_m: float = Field(default=35.0, ge=0.0)
    road_intersection_buffer_m: float = Field(default=2.0, ge=0.0)
    critical_facility_bonus_m: float = Field(default=150.0, ge=0.0)


class PrioritizationWeights(BaseModel):
    people_at_risk: float = Field(default=0.40, ge=0.0, le=1.0)
    vulnerability: float = Field(default=0.25, ge=0.0, le=1.0)
    accessibility_penalty: float = Field(default=0.20, ge=0.0, le=1.0)
    critical_facility_proximity: float = Field(default=0.15, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def check_sum(self) -> PrioritizationWeights:
        total = (
            self.people_at_risk
            + self.vulnerability
            + self.accessibility_penalty
            + self.critical_facility_proximity
        )
        if abs(total - 1.0) > 1e-4:
            raise ValueError(f"Prioritization weights must sum to 1.0, got {total:.4f}")
        return self


class PrioritizationSettings(BaseModel):
    weights: PrioritizationWeights = Field(default_factory=PrioritizationWeights)
    high_priority_threshold: float = Field(default=0.65, gt=0.0, le=1.0)
    medium_priority_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    max_priority_zones: int = Field(default=10, ge=1, le=100)
    cluster_radius_m: float = Field(default=80.0, gt=0.0)


class ResponsePlanningSettings(BaseModel):
    default_road_speed_kmh: float = Field(default=35.0, gt=0.0)
    boat_speed_kmh: float = Field(default=18.0, gt=0.0)
    max_route_snap_distance_m: float = Field(default=500.0, gt=0.0)
    require_human_approval: Literal[True] = True


class VisualizationSettings(BaseModel):
    annotate_video: bool = True
    video_codec: str = "mp4v"
    font_scale: float = Field(default=0.65, gt=0.1, le=3.0)
    overlay_alpha: float = Field(default=0.28, ge=0.0, le=1.0)
    max_annotated_frames: int = Field(default=3000, ge=1)


class AppConfig(BaseModel):
    """Top-level validated configuration."""

    system: SystemSettings = Field(default_factory=SystemSettings)
    security: SecuritySettings = Field(default_factory=SecuritySettings)
    camera: CameraIntrinsics
    georeferencing: GeoreferencingSettings = Field(default_factory=GeoreferencingSettings)
    detection: DetectionSettings = Field(default_factory=DetectionSettings)
    tracking: TrackingSettings = Field(default_factory=TrackingSettings)
    change_detection: ChangeDetectionSettings = Field(default_factory=ChangeDetectionSettings)
    damage_assessment: DamageAssessmentSettings = Field(default_factory=DamageAssessmentSettings)
    prioritization: PrioritizationSettings = Field(default_factory=PrioritizationSettings)
    response_planning: ResponsePlanningSettings = Field(default_factory=ResponsePlanningSettings)
    visualization: VisualizationSettings = Field(default_factory=VisualizationSettings)


def load_config(config_path: str | Path) -> AppConfig:
    """Safely load and validate a YAML configuration file."""
    path = validate_safe_path(config_path, allowed_extensions={".yaml", ".yml"})
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    raw_text = path.read_text(encoding="utf-8")
    data = yaml.safe_load(raw_text)
    if not isinstance(data, dict):
        raise ValueError("Configuration YAML root must be a mapping")
    return AppConfig.model_validate(data)

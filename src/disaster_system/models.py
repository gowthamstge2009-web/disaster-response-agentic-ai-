"""Strongly typed Pydantic data contracts for the disaster assessment pipeline."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator


class ObjectClass(StrEnum):
    """Supported UAV object detection classes."""

    PERSON = "person"
    VEHICLE = "vehicle"
    BUILDING = "building"


class RiskLevel(StrEnum):
    """Deterministic damage/risk classification levels."""

    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"


class TelemetryRecord(BaseModel):
    """Per-frame or per-second UAV and gimbal telemetry sample."""

    timestamp: datetime
    latitude: float | None = Field(default=None, ge=-90.0, le=90.0)
    longitude: float | None = Field(default=None, ge=-180.0, le=180.0)
    altitude_agl_m: float = Field(..., description="Height above ground level in meters")
    altitude_msl_m: float | None = Field(default=None, description="Altitude MSL in meters")
    yaw_deg: float = Field(..., description="UAV heading clockwise from North in degrees")
    pitch_deg: float = Field(default=0.0, ge=-90.0, le=90.0)
    roll_deg: float = Field(default=0.0, ge=-180.0, le=180.0)
    gimbal_yaw_deg: float = Field(default=0.0)
    gimbal_pitch_deg: float = Field(default=-90.0, ge=-180.0, le=90.0)
    gimbal_roll_deg: float = Field(default=0.0, ge=-180.0, le=180.0)
    gnss_fix: bool = Field(default=True)
    gnss_sigma_m: float | None = Field(default=None, ge=0.0)
    altitude_sigma_m: float | None = Field(default=None, ge=0.0)
    attitude_sigma_deg: float | None = Field(default=None, ge=0.0)

    @property
    def has_valid_gnss(self) -> bool:
        """Return True if GNSS fix is active and coordinates are present."""
        return (
            self.gnss_fix
            and self.latitude is not None
            and self.longitude is not None
            and -90.0 <= self.latitude <= 90.0
            and -180.0 <= self.longitude <= 180.0
        )


class CameraIntrinsics(BaseModel):
    """Pinhole camera intrinsics and Brown-Conrady distortion model."""

    image_width: int = Field(..., gt=0)
    image_height: int = Field(..., gt=0)
    focal_length_mm: float = Field(..., gt=0.0)
    sensor_width_mm: float = Field(..., gt=0.0)
    sensor_height_mm: float = Field(..., gt=0.0)
    fx: float = Field(..., gt=0.0)
    fy: float = Field(..., gt=0.0)
    cx: float = Field(..., ge=0.0)
    cy: float = Field(..., ge=0.0)
    distortion_coeffs: list[float] = Field(
        default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0],
        min_length=4,
        max_length=8,
    )
    gimbal_mode: Literal["body_relative", "world_stabilized"] = "body_relative"

    @property
    def matrix_k(self) -> list[list[float]]:
        """Return 3x3 intrinsic camera matrix K."""
        return [
            [self.fx, 0.0, self.cx],
            [0.0, self.fy, self.cy],
            [0.0, 0.0, 1.0],
        ]


class BoundingBox(BaseModel):
    """2D pixel bounding box [x1, y1, x2, y2]."""

    x1: float = Field(..., ge=0.0)
    y1: float = Field(..., ge=0.0)
    x2: float = Field(..., ge=0.0)
    y2: float = Field(..., ge=0.0)

    @model_validator(mode="after")
    def validate_order(self) -> BoundingBox:
        if self.x2 < self.x1 or self.y2 < self.y1:
            raise ValueError(
                f"Invalid bounding box ordering: {(self.x1, self.y1, self.x2, self.y2)}"
            )
        return self

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def bottom_center(self) -> tuple[float, float]:
        """Ground contact anchor for people and vehicles."""
        return ((self.x1 + self.x2) * 0.5, self.y2)

    @property
    def center(self) -> tuple[float, float]:
        """Footprint center anchor for buildings."""
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)


class Detection2D(BaseModel):
    """Single 2D object detection from UAV video before/after tracking."""

    detection_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    frame_index: int = Field(..., ge=0)
    timestamp: datetime
    object_class: ObjectClass
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox: BoundingBox
    track_id: int | None = Field(default=None, ge=0)


class GeoreferencedDetection(BaseModel):
    """Output detection record with WGS84 coordinates and uncertainty estimate."""

    id: str
    object_class: ObjectClass
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox: tuple[float, float, float, float]
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    altitude: float
    timestamp: datetime
    frame_index: int = Field(..., ge=0)
    track_id: int = Field(..., ge=0)
    estimated_error_m: float = Field(..., ge=0.0)


class GeoreferenceFailure(BaseModel):
    """Structured record of a skipped/failed georeference projection."""

    detection_id: str
    frame_index: int
    reason: str


class FloodChangeResult(BaseModel):
    """Satellite before/after flood change detection summary."""

    sensor_type: Literal["optical", "sar"]
    flooded_area_sq_km: float = Field(..., ge=0.0)
    polygon_count: int = Field(..., ge=0)
    flood_geojson: dict[str, Any]
    pixel_count_changed: int = Field(..., ge=0)
    bounds_wgs84: tuple[float, float, float, float]


class BuildingRisk(BaseModel):
    """Damage/risk assessment record for an affected or nearby building."""

    building_id: str
    source: Literal["uav", "geospatial"]
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    risk_level: RiskLevel
    distance_to_flood_m: float = Field(..., ge=0.0)
    rule_reason: str


class BlockedRoadSegment(BaseModel):
    """Road segment intersecting the flood polygon."""

    road_id: str
    name: str
    road_type: str
    length_m: float = Field(..., ge=0.0)
    geometry_geojson: dict[str, Any]


class DamageAssessmentResult(BaseModel):
    """Aggregated flood impact and damage metrics."""

    flooded_area_sq_km: float = Field(..., ge=0.0)
    buildings_affected_total: int = Field(..., ge=0)
    buildings_high_risk: int = Field(..., ge=0)
    buildings_medium_risk: int = Field(..., ge=0)
    buildings_low_risk: int = Field(..., ge=0)
    building_risks: list[BuildingRisk] = Field(default_factory=list)
    estimated_people_at_risk_layer: int = Field(..., ge=0)
    uav_detected_people_in_flood: int = Field(..., ge=0)
    uav_unique_people_total: int = Field(..., ge=0)
    uav_unique_vehicles_total: int = Field(..., ge=0)
    uav_unique_buildings_total: int = Field(..., ge=0)
    blocked_roads_count: int = Field(..., ge=0)
    blocked_roads: list[BlockedRoadSegment] = Field(default_factory=list)


class ScoringFactor(BaseModel):
    """Single transparent factor contributing to a priority score."""

    name: str
    raw_value: float
    normalized_value: float = Field(..., ge=0.0, le=1.0)
    weight: float = Field(..., ge=0.0, le=1.0)
    weighted_contribution: float = Field(..., ge=0.0, le=1.0)
    detail: str


class PriorityZone(BaseModel):
    """Ranked intervention zone with full explainability breakdown."""

    zone_id: str
    rank: int = Field(..., ge=1)
    priority_level: RiskLevel
    score: float = Field(..., ge=0.0, le=1.0)
    centroid_lat: float = Field(..., ge=-90.0, le=90.0)
    centroid_lon: float = Field(..., ge=-180.0, le=180.0)
    people_detected: int = Field(..., ge=0)
    population_at_risk: int = Field(..., ge=0)
    vehicles_detected: int = Field(..., ge=0)
    buildings_affected: int = Field(..., ge=0)
    nearest_road_blocked: bool
    nearest_critical_facility: str | None = None
    nearest_critical_distance_km: float | None = None
    factors: list[ScoringFactor]
    explanation: str


class ResourceAllocation(BaseModel):
    """Advisory assignment of an emergency resource to a priority zone."""

    resource_id: str
    resource_type: str
    resource_name: str
    assigned_zone_id: str
    target_lat: float = Field(..., ge=-90.0, le=90.0)
    target_lon: float = Field(..., ge=-180.0, le=180.0)
    nearest_hospital: str | None = None
    hospital_distance_km: float | None = None
    nearest_shelter: str | None = None
    shelter_distance_km: float | None = None
    route_status: Literal["open_road", "boat_water_access", "no_open_road_fallback"]
    route_distance_km: float | None = None
    estimated_eta_minutes: float | None = None
    route_coordinates: list[tuple[float, float]] = Field(default_factory=list)
    rationale: str


class ResponsePlan(BaseModel):
    """Advisory multi-zone response plan requiring human approval."""

    generated_at: datetime
    advisory_only: Literal[True] = True
    human_approval_required: Literal[True] = True
    summary: str
    priority_zones: list[PriorityZone]
    allocations: list[ResourceAllocation]
    unassigned_resources: list[str] = Field(default_factory=list)
    llm_narrative: str | None = None


class AgentMessage(BaseModel):
    """Typed message envelope passed between cooperating agents."""

    message_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    correlation_id: str
    sender: str
    recipient: str
    message_type: Literal["request", "response", "error"]
    timestamp: datetime
    payload: dict[str, Any] = Field(default_factory=dict)


class AgentTraceEntry(BaseModel):
    """Auditable execution trace entry logged by OrchestratorAgent."""

    step: int
    agent_name: str
    status: Literal["success", "retried", "failed", "fallback"]
    attempt: int
    duration_ms: float
    summary: str
    error: str | None = None


class StageProfile(BaseModel):
    """Runtime performance telemetry for a pipeline stage."""

    stage: str
    duration_ms: float
    items_processed: int = 0
    fps: float | None = None
    peak_rss_mb: float
    cpu_percent: float


class PipelineOutputs(BaseModel):
    """Paths and summary metrics produced by an end-to-end run."""

    output_dir: str
    annotated_video_path: str | None = None
    detections_csv_path: str
    detections_geojson_path: str
    map_html_path: str
    recommendations_json_path: str
    recommendations_html_path: str
    decision_trace_path: str
    damage_assessment: DamageAssessmentResult
    response_plan: ResponsePlan
    trace: list[AgentTraceEntry]
    profiles: list[StageProfile] = Field(default_factory=list)


class GeorefPointError(BaseModel):
    """Single matched ground-truth comparison point."""

    point_id: str
    object_class: str
    true_lat: float
    true_lon: float
    pred_lat: float
    pred_lon: float
    error_m: float
    within_10m: bool


class GeorefEvaluationReport(BaseModel):
    """Accuracy summary against the <= 10 m mean target."""

    total_ground_truth: int
    matched_count: int
    mean_error_m: float
    median_error_m: float
    rmse_m: float
    max_error_m: float
    pct_within_10m: float
    target_mean_error_m: float = 10.0
    passed: bool
    histogram_path: str | None = None
    points: list[GeorefPointError] = Field(default_factory=list)

    @field_validator("pct_within_10m")
    @classmethod
    def check_pct_bounds(cls, v: float) -> float:
        return max(0.0, min(100.0, v))

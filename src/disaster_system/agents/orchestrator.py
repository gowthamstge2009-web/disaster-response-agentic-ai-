"""OrchestratorAgent: coordinates cooperating agents with retries, fallbacks, and decision trace."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from disaster_system.agents.base import BaseAgent
from disaster_system.agents.damage_agent import DamageAssessmentAgent
from disaster_system.agents.detection_agent import DetectionAgent
from disaster_system.agents.georef_agent import GeoreferencingAgent
from disaster_system.agents.llm_explainer import LLMExplainer
from disaster_system.agents.planning_agent import ResponsePlanningAgent
from disaster_system.agents.prioritization_agent import PrioritizationAgent
from disaster_system.config.loader import AppConfig
from disaster_system.io.telemetry import load_telemetry
from disaster_system.io.vector import load_geospatial_layers
from disaster_system.models import (
    AgentMessage,
    AgentTraceEntry,
    DamageAssessmentResult,
    FloodChangeResult,
    GeoreferencedDetection,
    ResponsePlan,
)
from disaster_system.utils.logging import get_logger
from disaster_system.utils.profiling import Profiler

logger = get_logger("agents.orchestrator")


class OrchestratorAgent:
    """Coordinates Detection -> Georef -> Damage -> Prioritization -> Planning with audit trace."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.detection_agent = DetectionAgent(config)
        self.georef_agent = GeoreferencingAgent(config)
        self.damage_agent = DamageAssessmentAgent(config)
        self.prioritization_agent = PrioritizationAgent(config)
        self.planning_agent = ResponsePlanningAgent(config)
        self.llm_explainer = LLMExplainer(config.system)

    def _dispatch_with_retry(
        self,
        step: int,
        agent: BaseAgent,
        payload: dict[str, Any],
        correlation_id: str,
        trace: list[AgentTraceEntry],
        fallback_payload: dict[str, Any] | None = None,
    ) -> AgentMessage:
        max_attempts = 1 + self.config.system.max_agent_retries
        last_exc: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            t0 = time.perf_counter()
            req = AgentMessage(
                correlation_id=correlation_id,
                sender="OrchestratorAgent",
                recipient=agent.name,
                message_type="request",
                timestamp=datetime.now(UTC),
                payload=payload,
            )
            try:
                resp = agent.handle(req)
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                status = "retried" if attempt > 1 else "success"
                trace.append(
                    AgentTraceEntry(
                        step=step,
                        agent_name=agent.name,
                        status=status,
                        attempt=attempt,
                        duration_ms=elapsed_ms,
                        summary=f"Completed {agent.name} on attempt {attempt}",
                    )
                )
                return resp
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                logger.warning(
                    "%s failed on attempt %d/%d: %s",
                    agent.name,
                    attempt,
                    max_attempts,
                    exc,
                )
                if attempt < max_attempts and self.config.system.retry_backoff_seconds > 0:
                    time.sleep(self.config.system.retry_backoff_seconds)

        if fallback_payload is not None:
            trace.append(
                AgentTraceEntry(
                    step=step,
                    agent_name=agent.name,
                    status="fallback",
                    attempt=max_attempts,
                    duration_ms=0.0,
                    summary=f"Used deterministic fallback for {agent.name}",
                    error=str(last_exc),
                )
            )
            return AgentMessage(
                correlation_id=correlation_id,
                sender=agent.name,
                recipient="OrchestratorAgent",
                message_type="response",
                timestamp=datetime.now(UTC),
                payload=fallback_payload,
            )

        trace.append(
            AgentTraceEntry(
                step=step,
                agent_name=agent.name,
                status="failed",
                attempt=max_attempts,
                duration_ms=0.0,
                summary=f"{agent.name} failed after {max_attempts} attempt(s)",
                error=str(last_exc),
            )
        )
        assert last_exc is not None
        raise last_exc

    def run(
        self,
        video_path: str | Path,
        telemetry_path: str | Path,
        sat_before_path: str | Path | None = None,
        sat_after_path: str | Path | None = None,
        roads_path: str | Path | None = None,
        population_path: str | Path | None = None,
        hospitals_path: str | Path | None = None,
        shelters_path: str | Path | None = None,
        critical_facilities_path: str | Path | None = None,
        resources_path: str | Path | None = None,
        buildings_path: str | Path | None = None,
        profiler: Profiler | None = None,
    ) -> dict[str, Any]:
        """Execute full multi-agent pipeline and return typed artifacts & trace."""
        prof = profiler or Profiler(enabled=False)
        correlation_id = uuid4().hex[:12]
        trace: list[AgentTraceEntry] = []

        with prof.track("ingest_telemetry_and_gis"):
            telemetry = load_telemetry(telemetry_path, self.config.security)
            layers = load_geospatial_layers(
                roads_path=roads_path,
                population_path=population_path,
                hospitals_path=hospitals_path,
                shelters_path=shelters_path,
                critical_facilities_path=critical_facilities_path,
                resources_path=resources_path,
                buildings_path=buildings_path,
                security=self.config.security,
            )

        with prof.track("detection_and_tracking") as det_counter:
            det_resp = self._dispatch_with_retry(
                step=1,
                agent=self.detection_agent,
                payload={
                    "video_path": str(video_path),
                    "start_time": telemetry[0].timestamp,
                },
                correlation_id=correlation_id,
                trace=trace,
            )
            det_counter["items"] = int(det_resp.payload["frames_processed"])

        with prof.track("georeferencing") as geo_counter:
            geo_resp = self._dispatch_with_retry(
                step=2,
                agent=self.georef_agent,
                payload={
                    "detections_2d": det_resp.payload["detections_2d"],
                    "telemetry": telemetry,
                },
                correlation_id=correlation_id,
                trace=trace,
                fallback_payload={"georeferenced_detections": [], "georef_failures": []},
            )
            georef_dets: list[GeoreferencedDetection] = geo_resp.payload["georeferenced_detections"]
            geo_counter["items"] = len(georef_dets)

        with prof.track("damage_assessment"):
            empty_flood = FloodChangeResult(
                sensor_type=self.config.change_detection.sensor_type,
                flooded_area_sq_km=0.0,
                polygon_count=0,
                flood_geojson={"type": "FeatureCollection", "features": []},
                pixel_count_changed=0,
                bounds_wgs84=(0.0, 0.0, 0.0, 0.0),
            )
            empty_damage = DamageAssessmentResult(
                flooded_area_sq_km=0.0,
                buildings_affected_total=0,
                buildings_high_risk=0,
                buildings_medium_risk=0,
                buildings_low_risk=0,
                estimated_people_at_risk_layer=0,
                uav_detected_people_in_flood=0,
                uav_unique_people_total=0,
                uav_unique_vehicles_total=0,
                uav_unique_buildings_total=0,
                blocked_roads_count=0,
            )
            dmg_resp = self._dispatch_with_retry(
                step=3,
                agent=self.damage_agent,
                payload={
                    "sat_before_path": str(sat_before_path) if sat_before_path else None,
                    "sat_after_path": str(sat_after_path) if sat_after_path else None,
                    "georeferenced_detections": georef_dets,
                    "layers": layers,
                },
                correlation_id=correlation_id,
                trace=trace,
                fallback_payload={"flood_result": empty_flood, "damage_assessment": empty_damage},
            )

        with prof.track("prioritization"):
            prio_resp = self._dispatch_with_retry(
                step=4,
                agent=self.prioritization_agent,
                payload={
                    "georeferenced_detections": georef_dets,
                    "flood_result": dmg_resp.payload["flood_result"],
                    "damage_assessment": dmg_resp.payload["damage_assessment"],
                    "layers": layers,
                },
                correlation_id=correlation_id,
                trace=trace,
                fallback_payload={"priority_zones": []},
            )

        with prof.track("response_planning"):
            plan_resp = self._dispatch_with_retry(
                step=5,
                agent=self.planning_agent,
                payload={
                    "priority_zones": prio_resp.payload["priority_zones"],
                    "damage_assessment": dmg_resp.payload["damage_assessment"],
                    "layers": layers,
                },
                correlation_id=correlation_id,
                trace=trace,
            )

        response_plan: ResponsePlan = plan_resp.payload["response_plan"]
        narrative = self.llm_explainer.generate_narrative(response_plan)
        if narrative:
            response_plan = response_plan.model_copy(update={"llm_narrative": narrative})

        return {
            "telemetry": telemetry,
            "layers": layers,
            "detections_2d": det_resp.payload["detections_2d"],
            "georeferenced_detections": georef_dets,
            "georef_failures": geo_resp.payload["georef_failures"],
            "flood_result": dmg_resp.payload["flood_result"],
            "damage_assessment": dmg_resp.payload["damage_assessment"],
            "response_plan": response_plan,
            "trace": trace,
        }

"""Tests for PrioritizationAgent, ResponsePlanningAgent, LLMExplainer safety, and Orchestrator retries."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from disaster_system.agents.llm_explainer import LLMExplainer
from disaster_system.agents.orchestrator import OrchestratorAgent
from disaster_system.agents.planning_agent import ResponsePlanningAgent
from disaster_system.agents.prioritization_agent import PrioritizationAgent
from disaster_system.config.loader import AppConfig
from disaster_system.io.vector import load_geospatial_layers
from disaster_system.models import (
    AgentMessage,
    DamageAssessmentResult,
    FloodChangeResult,
    GeoreferencedDetection,
    ObjectClass,
)


def test_prioritization_and_planning_explainability(
    default_config: AppConfig, synthetic_dataset: dict[str, Path]
) -> None:
    layers = load_geospatial_layers(
        roads_path=synthetic_dataset["roads"],
        population_path=synthetic_dataset["population"],
        hospitals_path=synthetic_dataset["hospitals"],
        shelters_path=synthetic_dataset["shelters"],
        critical_facilities_path=synthetic_dataset["critical_facilities"],
        resources_path=synthetic_dataset["resources"],
        buildings_path=synthetic_dataset["buildings"],
    )
    dets = [
        GeoreferencedDetection(
            id="p1",
            object_class=ObjectClass.PERSON,
            confidence=0.9,
            bbox=(100, 100, 120, 140),
            latitude=13.0120,
            longitude=80.2280,
            altitude=7.0,
            timestamp=datetime.now(UTC),
            frame_index=0,
            track_id=1,
            estimated_error_m=1.4,
        )
    ]
    flood_res = FloodChangeResult(
        sensor_type="optical",
        flooded_area_sq_km=0.04,
        polygon_count=0,
        flood_geojson={"type": "FeatureCollection", "features": []},
        pixel_count_changed=100,
        bounds_wgs84=(80.225, 13.009, 80.231, 13.015),
    )
    damage = DamageAssessmentResult(
        flooded_area_sq_km=0.04,
        buildings_affected_total=2,
        buildings_high_risk=2,
        buildings_medium_risk=0,
        buildings_low_risk=1,
        estimated_people_at_risk_layer=900,
        uav_detected_people_in_flood=1,
        uav_unique_people_total=1,
        uav_unique_vehicles_total=0,
        uav_unique_buildings_total=1,
        blocked_roads_count=1,
        blocked_roads=[],
    )

    prio_agent = PrioritizationAgent(default_config)
    prio_resp = prio_agent.handle(
        AgentMessage(
            correlation_id=uuid4().hex[:8],
            sender="test",
            recipient="PrioritizationAgent",
            message_type="request",
            timestamp=datetime.now(UTC),
            payload={
                "georeferenced_detections": dets,
                "flood_result": flood_res,
                "damage_assessment": damage,
                "layers": layers,
            },
        )
    )
    zones = prio_resp.payload["priority_zones"]
    assert len(zones) >= 1
    assert len(zones[0].factors) == 4
    assert "Priority 1:" in zones[0].explanation

    plan_agent = ResponsePlanningAgent(default_config)
    plan_resp = plan_agent.handle(
        AgentMessage(
            correlation_id=uuid4().hex[:8],
            sender="test",
            recipient="ResponsePlanningAgent",
            message_type="request",
            timestamp=datetime.now(UTC),
            payload={
                "priority_zones": zones,
                "damage_assessment": damage,
                "layers": layers,
            },
        )
    )
    plan = plan_resp.payload["response_plan"]
    assert plan.advisory_only is True
    assert plan.human_approval_required is True
    assert len(plan.allocations) >= 1
    assert plan.allocations[0].nearest_hospital is not None
    assert plan.allocations[0].nearest_shelter is not None

    # Offline LLM explainer must return None when offline_only=True
    explainer = LLMExplainer(default_config.system)
    assert explainer.generate_narrative(plan) is None


def test_orchestrator_retry_and_fallback(default_config: AppConfig) -> None:
    orch = OrchestratorAgent(default_config)

    class _FlakyAgent:
        name = "FlakyAgent"

        def __init__(self) -> None:
            self.calls = 0

        def handle(self, message: AgentMessage) -> AgentMessage:
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("transient glitch")
            return AgentMessage(
                correlation_id=message.correlation_id,
                sender=self.name,
                recipient=message.sender,
                message_type="response",
                timestamp=datetime.now(UTC),
                payload={"ok": True},
            )

    trace = []
    resp = orch._dispatch_with_retry(1, _FlakyAgent(), {}, "corr1", trace)  # type: ignore[arg-type]
    assert resp.payload["ok"] is True
    assert trace[0].status == "retried"
    assert trace[0].attempt == 2

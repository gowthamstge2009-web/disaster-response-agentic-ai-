"""Thin CLI entry point for running the disaster assessment pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from disaster_system.agents.orchestrator import OrchestratorAgent
from disaster_system.config.loader import AppConfig, load_config
from disaster_system.io.exporters import export_detections_csv, export_detections_geojson
from disaster_system.models import PipelineOutputs
from disaster_system.utils.logging import get_logger
from disaster_system.utils.profiling import Profiler
from disaster_system.visualization.map_builder import build_interactive_map
from disaster_system.visualization.report_builder import build_recommendations_reports
from disaster_system.visualization.video_annotator import annotate_video

logger = get_logger("cli")


def run_pipeline(
    config: AppConfig,
    data_dir: str | Path,
    output_dir: str | Path,
    profile: bool = False,
) -> PipelineOutputs:
    """Execute the full disaster assessment workflow and write all mission artifacts."""
    data_root = Path(data_dir)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    profiler = Profiler(enabled=profile)
    orchestrator = OrchestratorAgent(config)

    telemetry_path = (
        data_root / "telemetry.csv"
        if (data_root / "telemetry.csv").exists()
        else data_root / "telemetry.json"
    )
    sat_before = data_root / "sat_before.tif"
    if not sat_before.exists():
        sat_before = data_root / "sat_before.png"
    sat_after = data_root / "sat_after.tif"
    if not sat_after.exists():
        sat_after = data_root / "sat_after.png"

    result = orchestrator.run(
        video_path=data_root / "uav_mission.mp4",
        telemetry_path=telemetry_path,
        sat_before_path=sat_before if sat_before.exists() else None,
        sat_after_path=sat_after if sat_after.exists() else None,
        roads_path=data_root / "roads.geojson",
        population_path=data_root / "population.geojson",
        hospitals_path=data_root / "hospitals.geojson",
        shelters_path=data_root / "shelters.geojson",
        critical_facilities_path=data_root / "critical_facilities.geojson",
        resources_path=data_root / "resources.geojson",
        buildings_path=data_root / "buildings.geojson",
        profiler=profiler,
    )

    with profiler.track("export_and_visualization"):
        csv_path = export_detections_csv(
            result["georeferenced_detections"], out_root / "detections.csv"
        )
        geojson_path = export_detections_geojson(
            result["georeferenced_detections"], out_root / "detections.geojson"
        )

        video_out: Path | None = None
        vtt_rel: str | None = None
        transcript: list[str] = []
        if config.visualization.annotate_video:
            video_out, vtt_out, transcript = annotate_video(
                video_path=data_root / "uav_mission.mp4",
                output_video_path=out_root / "annotated_mission.mp4",
                detections_2d=result["detections_2d"],
                telemetry=result["telemetry"],
                flood_result=result["flood_result"],
                config=config,
            )
            vtt_rel = vtt_out.name

        rec_json, rec_html = build_recommendations_reports(
            output_dir=out_root,
            damage=result["damage_assessment"],
            plan=result["response_plan"],
        )
        map_path = build_interactive_map(
            output_path=out_root / "map.html",
            detections=result["georeferenced_detections"],
            flood_result=result["flood_result"],
            damage=result["damage_assessment"],
            plan=result["response_plan"],
            layers=result["layers"],
            annotated_video_rel=video_out.name if video_out else None,
            captions_rel=vtt_rel,
            transcript_events=transcript,
        )

        trace_path = out_root / "decision_trace.json"
        trace_path.write_text(
            json.dumps([t.model_dump(mode="json") for t in result["trace"]], indent=2),
            encoding="utf-8",
        )

    if profile:
        prof_path = out_root / "profile_report.json"
        prof_path.write_text(
            json.dumps([p.model_dump(mode="json") for p in profiler.stages], indent=2),
            encoding="utf-8",
        )

    return PipelineOutputs(
        output_dir=str(out_root),
        annotated_video_path=str(video_out) if video_out else None,
        detections_csv_path=str(csv_path),
        detections_geojson_path=str(geojson_path),
        map_html_path=str(map_path),
        recommendations_json_path=str(rec_json),
        recommendations_html_path=str(rec_html),
        decision_trace_path=str(trace_path),
        damage_assessment=result["damage_assessment"],
        response_plan=result["response_plan"],
        trace=result["trace"],
        profiles=profiler.stages,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="disaster-assess",
        description="Agentic AI-Powered Disaster Assessment & Response System (Flood Scenario)",
    )
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config")
    parser.add_argument("--data-dir", default="data/sample", help="Input mission dataset directory")
    parser.add_argument("--output-dir", default="outputs/sample", help="Output artifacts directory")
    parser.add_argument("--lite", action="store_true", help="Use configs/lite.yaml overrides")
    parser.add_argument("--profile", action="store_true", help="Report per-stage FPS, RAM, and CPU")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg_path = Path("configs/lite.yaml") if args.lite else Path(args.config)
    config = load_config(cfg_path)
    outputs = run_pipeline(config, args.data_dir, args.output_dir, profile=args.profile)

    logger.info("Pipeline completed. Map: %s", outputs.map_html_path)
    print(f"Summary: {outputs.response_plan.summary}")
    print(f"Map: {outputs.map_html_path}")
    print(f"Report: {outputs.recommendations_html_path}")
    if args.profile and outputs.profiles:
        print("\nPerformance Profile:")
        for st in outputs.profiles:
            fps_str = f"{st.fps:.1f} FPS" if st.fps is not None else "-"
            print(
                f"  - {st.stage:28s}: {st.duration_ms:8.2f} ms | "
                f"FPS={fps_str:10s} | RSS={st.peak_rss_mb:.1f} MB | CPU={st.cpu_percent:.1f}%"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

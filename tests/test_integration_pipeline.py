"""End-to-end integration tests for standard and lite modes."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from disaster_system.cli import main as cli_main
from disaster_system.cli import run_pipeline
from disaster_system.config.loader import AppConfig
from disaster_system.io.exporters import CSV_COLUMNS


def test_full_pipeline_end_to_end(
    default_config: AppConfig, synthetic_dataset: dict[str, Path], tmp_path: Path
) -> None:
    data_dir = synthetic_dataset["video"].parent
    out_dir = tmp_path / "outputs"
    outputs = run_pipeline(default_config, data_dir=data_dir, output_dir=out_dir, profile=True)

    assert Path(outputs.detections_csv_path).exists()
    assert Path(outputs.detections_geojson_path).exists()
    assert Path(outputs.map_html_path).exists()
    assert Path(outputs.recommendations_json_path).exists()
    assert Path(outputs.recommendations_html_path).exists()
    assert Path(outputs.decision_trace_path).exists()
    assert outputs.annotated_video_path is not None and Path(outputs.annotated_video_path).exists()
    assert (out_dir / "annotated_mission.vtt").exists()
    assert (out_dir / "profile_report.json").exists()

    # Validate CSV schema
    with Path(outputs.detections_csv_path).open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == CSV_COLUMNS
        rows = list(reader)
        assert len(rows) > 0

    # Validate GeoJSON schema
    gj = json.loads(Path(outputs.detections_geojson_path).read_text(encoding="utf-8"))
    assert gj["type"] == "FeatureCollection"
    assert len(gj["features"]) == len(rows)

    # Validate advisory flag in recommendations JSON
    rec = json.loads(Path(outputs.recommendations_json_path).read_text(encoding="utf-8"))
    assert rec["advisory_only"] is True
    assert rec["human_approval_required"] is True
    assert outputs.damage_assessment.flooded_area_sq_km > 0.0
    assert outputs.damage_assessment.blocked_roads_count >= 1


def test_cli_lite_mode_runs(synthetic_dataset: dict[str, Path], tmp_path: Path) -> None:
    data_dir = synthetic_dataset["video"].parent
    out_dir = tmp_path / "lite_out"
    rc = cli_main(
        ["--lite", "--data-dir", str(data_dir), "--output-dir", str(out_dir), "--profile"]
    )
    assert rc == 0
    assert (out_dir / "map.html").exists()
    assert (out_dir / "recommendations.html").exists()

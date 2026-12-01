"""Georeferencing accuracy evaluation using Haversine error and lightweight histogram rendering."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

from disaster_system.models import (
    GeoreferencedDetection,
    GeorefEvaluationReport,
    GeorefPointError,
)


def haversine_distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle Haversine distance in meters between two WGS84 points."""
    earth_radius_m = 6_371_000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi * 0.5) ** 2 + math.cos(phi1) * math.cos(phi2) * (math.sin(dlambda * 0.5) ** 2)
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return float(earth_radius_m * c)


def load_ground_truth_csv(path: str | Path) -> list[dict[str, str]]:
    """Load ground-truth CSV (id, object_class, latitude, longitude, [frame_index])."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Ground truth CSV not found: {p}")
    with p.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_predictions_csv(path: str | Path) -> list[dict[str, str]]:
    """Load predicted georeferenced detections CSV."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Predictions CSV not found: {p}")
    with p.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _render_error_histogram(errors: list[float], output_path: Path, target_m: float) -> Path:
    """Render a crisp, dependency-free error histogram PNG using OpenCV."""
    width, height = 760, 420
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    margin_l, margin_r, margin_t, margin_b = 70, 30, 50, 60
    plot_w = width - margin_l - margin_r
    plot_h = height - margin_t - margin_b

    max_err = max(max(errors, default=target_m), target_m * 1.25)
    bins = np.linspace(0.0, max_err, 11)
    counts, edges = np.histogram(errors, bins=bins)
    max_count = max(int(counts.max(initial=1)), 1)

    # Axes
    cv2.line(
        canvas,
        (margin_l, margin_t),
        (margin_l, height - margin_b),
        (40, 40, 40),
        2,
    )
    cv2.line(
        canvas,
        (margin_l, height - margin_b),
        (width - margin_r, height - margin_b),
        (40, 40, 40),
        2,
    )

    bar_w = max(8, plot_w // len(counts) - 6)
    for idx, cnt in enumerate(counts):
        x0 = margin_l + int(idx * (plot_w / len(counts))) + 3
        bar_h = int((cnt / max_count) * (plot_h - 20))
        y0 = height - margin_b - bar_h
        midpoint = 0.5 * (edges[idx] + edges[idx + 1])
        color = (60, 150, 40) if midpoint <= target_m else (40, 60, 210)
        cv2.rectangle(canvas, (x0, y0), (x0 + bar_w, height - margin_b), color, -1)
        cv2.putText(
            canvas,
            str(int(cnt)),
            (x0 + 4, max(margin_t + 14, y0 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (20, 20, 20),
            1,
        )
        cv2.putText(
            canvas,
            f"{edges[idx]:.1f}",
            (x0, height - margin_b + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (50, 50, 50),
            1,
        )

    # Target threshold vertical line
    target_x = margin_l + int((target_m / max_err) * plot_w)
    cv2.line(
        canvas,
        (target_x, margin_t),
        (target_x, height - margin_b),
        (0, 0, 200),
        2,
    )
    cv2.putText(
        canvas,
        f"Target {target_m:.1f}m",
        (min(target_x + 6, width - 130), margin_t + 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 200),
        1,
    )
    cv2.putText(
        canvas,
        "Georeferencing Positional Error Distribution (meters)",
        (margin_l, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (20, 20, 20),
        2,
    )
    cv2.putText(
        canvas,
        "Error (m)",
        (width // 2 - 30, height - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (20, 20, 20),
        1,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), canvas)
    return output_path


def evaluate_georeferencing(
    ground_truth_rows: list[dict[str, str]],
    predictions: list[GeoreferencedDetection] | list[dict[str, str]],
    target_mean_error_m: float = 10.0,
    report_dir: str | Path | None = None,
) -> GeorefEvaluationReport:
    """Match predictions against ground truth and compute Haversine accuracy metrics."""
    pred_dicts: list[dict[str, float | str | int]] = []
    for item in predictions:
        if isinstance(item, GeoreferencedDetection):
            pred_dicts.append(
                {
                    "id": item.id,
                    "object_class": item.object_class.value,
                    "latitude": item.latitude,
                    "longitude": item.longitude,
                    "frame_index": item.frame_index,
                }
            )
        else:
            pred_dicts.append(
                {
                    "id": str(item.get("id", "")),
                    "object_class": str(item.get("object_class", "")),
                    "latitude": float(item["latitude"]),
                    "longitude": float(item["longitude"]),
                    "frame_index": int(float(item.get("frame_index", -1))),
                }
            )

    point_errors: list[GeorefPointError] = []
    for gt in ground_truth_rows:
        gt_id = str(gt.get("id", ""))
        gt_cls = str(gt.get("object_class", ""))
        gt_lat = float(gt.get("latitude") or gt["true_latitude"])
        gt_lon = float(gt.get("longitude") or gt["true_longitude"])
        gt_frame = (
            int(float(gt["frame_index"])) if gt.get("frame_index") not in (None, "") else None
        )

        candidates = [
            p
            for p in pred_dicts
            if (not gt_cls or str(p["object_class"]) == gt_cls)
            and (gt_frame is None or int(p["frame_index"]) == gt_frame)
        ]
        if not candidates:
            candidates = [p for p in pred_dicts if not gt_cls or str(p["object_class"]) == gt_cls]
        if not candidates:
            continue

        best = min(
            candidates,
            key=lambda p: haversine_distance_m(
                gt_lat, gt_lon, float(p["latitude"]), float(p["longitude"])
            ),
        )
        err_m = haversine_distance_m(
            gt_lat, gt_lon, float(best["latitude"]), float(best["longitude"])
        )
        point_errors.append(
            GeorefPointError(
                point_id=gt_id or str(best["id"]),
                object_class=gt_cls or str(best["object_class"]),
                true_lat=gt_lat,
                true_lon=gt_lon,
                pred_lat=float(best["latitude"]),
                pred_lon=float(best["longitude"]),
                error_m=round(err_m, 3),
                within_10m=err_m <= 10.0,
            )
        )

    if not point_errors:
        report = GeorefEvaluationReport(
            total_ground_truth=len(ground_truth_rows),
            matched_count=0,
            mean_error_m=float("inf"),
            median_error_m=float("inf"),
            rmse_m=float("inf"),
            max_error_m=float("inf"),
            pct_within_10m=0.0,
            target_mean_error_m=target_mean_error_m,
            passed=False,
            points=[],
        )
        return report

    errors_arr = np.array([pt.error_m for pt in point_errors], dtype=np.float64)
    mean_err = float(np.mean(errors_arr))
    median_err = float(np.median(errors_arr))
    rmse_err = float(np.sqrt(np.mean(errors_arr**2)))
    max_err = float(np.max(errors_arr))
    pct_10m = float(100.0 * np.mean(errors_arr <= 10.0))
    passed = mean_err <= target_mean_error_m

    hist_path_str: str | None = None
    if report_dir is not None:
        out_dir = Path(report_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        hist_path = _render_error_histogram(
            errors_arr.tolist(), out_dir / "georef_error_histogram.png", target_mean_error_m
        )
        hist_path_str = str(hist_path)

    report = GeorefEvaluationReport(
        total_ground_truth=len(ground_truth_rows),
        matched_count=len(point_errors),
        mean_error_m=round(mean_err, 3),
        median_error_m=round(median_err, 3),
        rmse_m=round(rmse_err, 3),
        max_error_m=round(max_err, 3),
        pct_within_10m=round(pct_10m, 2),
        target_mean_error_m=target_mean_error_m,
        passed=passed,
        histogram_path=hist_path_str,
        points=point_errors,
    )

    if report_dir is not None:
        out_dir = Path(report_dir)
        (out_dir / "georef_evaluation.json").write_text(
            report.model_dump_json(indent=2), encoding="utf-8"
        )
        summary_lines = [
            "# Georeferencing Accuracy Report",
            "",
            f"- **Status:** {'PASS' if passed else 'FAIL'} "
            f"(Target Mean <= {target_mean_error_m:.1f} m)",
            f"- **Matched Points:** {report.matched_count} / {report.total_ground_truth}",
            f"- **Mean Error:** {report.mean_error_m:.3f} m",
            f"- **Median Error:** {report.median_error_m:.3f} m",
            f"- **RMSE:** {report.rmse_m:.3f} m",
            f"- **Max Error:** {report.max_error_m:.3f} m",
            f"- **Within 10 m:** {report.pct_within_10m:.2f}%",
        ]
        (out_dir / "georef_evaluation.md").write_text("\n".join(summary_lines), encoding="utf-8")
        _ = json.loads(report.model_dump_json())

    return report

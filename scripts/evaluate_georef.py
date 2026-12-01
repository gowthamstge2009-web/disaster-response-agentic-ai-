"""CLI script to evaluate georeferencing accuracy against ground-truth CSV."""

from __future__ import annotations

import argparse

from disaster_system.georeferencing.evaluate import (
    evaluate_georeferencing,
    load_ground_truth_csv,
    load_predictions_csv,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate georeferencing Haversine error")
    parser.add_argument("--ground-truth", default="data/sample/ground_truth.csv")
    parser.add_argument("--predictions", default="outputs/sample/detections.csv")
    parser.add_argument("--output-dir", default="outputs/sample")
    parser.add_argument("--target-mean-m", type=float, default=10.0)
    args = parser.parse_args()

    gt_rows = load_ground_truth_csv(args.ground_truth)
    pred_rows = load_predictions_csv(args.predictions)
    report = evaluate_georeferencing(
        ground_truth_rows=gt_rows,
        predictions=pred_rows,
        target_mean_error_m=args.target_mean_m,
        report_dir=args.output_dir,
    )

    status = "PASS" if report.passed else "FAIL"
    print(
        f"Georeferencing Accuracy Evaluation: {status} (target mean <= {args.target_mean_m:.1f} m)"
    )
    print(f"  Matched: {report.matched_count}/{report.total_ground_truth}")
    print(f"  Mean Error:   {report.mean_error_m:.3f} m")
    print(f"  Median Error: {report.median_error_m:.3f} m")
    print(f"  RMSE:         {report.rmse_m:.3f} m")
    print(f"  Max Error:    {report.max_error_m:.3f} m")
    print(f"  Within 10 m:  {report.pct_within_10m:.2f}%")
    if report.histogram_path:
        print(f"  Histogram:    {report.histogram_path}")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""CLI script to generate the synthetic flood mission dataset."""

from __future__ import annotations

import argparse

from disaster_system.config.loader import load_config
from disaster_system.io.synthetic import generate_synthetic_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic UAV + satellite flood dataset")
    parser.add_argument("--config", default="configs/default.yaml", help="YAML configuration file")
    parser.add_argument("--output-dir", default="data/sample", help="Destination data directory")
    parser.add_argument("--frames", type=int, default=45, help="Number of UAV video frames")
    parser.add_argument("--fps", type=float, default=15.0, help="Video frames per second")
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths = generate_synthetic_dataset(
        output_dir=args.output_dir,
        config=cfg,
        num_frames=args.frames,
        fps=args.fps,
    )
    print(f"Generated {len(paths)} sample dataset files in {args.output_dir}:")
    for key, path in paths.items():
        print(f"  - {key}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

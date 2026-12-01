"""Shared pytest fixtures for fast offline unit and integration tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from disaster_system.config.loader import AppConfig, load_config
from disaster_system.io.synthetic import generate_synthetic_dataset


@pytest.fixture(scope="session")
def default_config() -> AppConfig:
    return load_config(Path("configs/default.yaml"))


@pytest.fixture(scope="session")
def lite_config() -> AppConfig:
    return load_config(Path("configs/lite.yaml"))


@pytest.fixture(scope="session")
def synthetic_dataset(
    tmp_path_factory: pytest.TempPathFactory, default_config: AppConfig
) -> dict[str, Path]:
    out_dir = tmp_path_factory.mktemp("synthetic_mission")
    return generate_synthetic_dataset(
        output_dir=out_dir,
        config=default_config,
        num_frames=18,
        fps=15.0,
        seed=7,
        inject_telemetry_noise=True,
    )

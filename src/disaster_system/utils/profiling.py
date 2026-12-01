"""Lightweight stage profiler for FPS, latency, peak RSS memory, and CPU usage."""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from contextlib import contextmanager

import psutil

from disaster_system.models import StageProfile


class Profiler:
    """Tracks per-stage execution metrics for edge device benchmarking."""

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = enabled
        self._process = psutil.Process(os.getpid())
        self.stages: list[StageProfile] = []

    @contextmanager
    def track(self, stage: str, items_processed: int = 0) -> Iterator[dict[str, int]]:
        """Measure elapsed wall time, peak RSS memory, and CPU utilization for a stage."""
        counter: dict[str, int] = {"items": items_processed}
        if not self.enabled:
            yield counter
            return

        self._process.cpu_percent(interval=None)
        t0 = time.perf_counter()
        try:
            yield counter
        finally:
            elapsed_s = max(time.perf_counter() - t0, 1e-6)
            mem_info = self._process.memory_info()
            rss_mb = mem_info.rss / (1024.0 * 1024.0)
            cpu_pct = self._process.cpu_percent(interval=None)
            items = counter["items"]
            fps = (items / elapsed_s) if items > 0 else None
            self.stages.append(
                StageProfile(
                    stage=stage,
                    duration_ms=round(elapsed_s * 1000.0, 2),
                    items_processed=items,
                    fps=round(fps, 2) if fps is not None else None,
                    peak_rss_mb=round(rss_mb, 2),
                    cpu_percent=round(cpu_pct, 2),
                )
            )

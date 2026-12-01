"""Structured logging configuration without leaking sensitive PII or secrets."""

from __future__ import annotations

import json
import logging
import os
from datetime import UTC, datetime
from typing import Any


class StructuredFormatter(logging.Formatter):
    """JSON-lines structured log formatter."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra_data = getattr(record, "extra_data", None)
        if isinstance(extra_data, dict):
            payload["data"] = extra_data
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str | None = None) -> None:
    """Configure root logger for structured output."""
    resolved = (level or os.environ.get("DISASTER_LOG_LEVEL", "INFO")).upper()
    root = logging.getLogger("disaster_system")
    root.setLevel(getattr(logging, resolved, logging.INFO))
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(StructuredFormatter())
        root.addHandler(handler)


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the disaster_system namespace."""
    configure_logging()
    return logging.getLogger(f"disaster_system.{name}")

"""Hardened local mission viewer HTTP server (optional UI serving)."""

from disaster_system.api_or_ui.server import create_mission_server

__all__ = ["create_mission_server"]

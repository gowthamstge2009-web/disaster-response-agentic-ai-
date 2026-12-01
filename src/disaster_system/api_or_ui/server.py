"""Hardened local HTTP server for serving mission outputs with security headers & rate limiting."""

from __future__ import annotations

import functools
import html
import json
import mimetypes
import time
from collections import defaultdict, deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from disaster_system.config.loader import SecuritySettings
from disaster_system.utils.security import SecurityValidationError, validate_safe_path

ALLOWED_STATIC_EXTENSIONS = {".html", ".json", ".csv", ".geojson", ".mp4", ".vtt", ".png"}


class RateLimiter:
    """Sliding-window per-IP request rate limiter."""

    def __init__(self, max_per_minute: int = 60) -> None:
        self.max_per_minute = max_per_minute
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, client_ip: str) -> bool:
        now = time.monotonic()
        q = self._hits[client_ip]
        while q and now - q[0] > 60.0:
            q.popleft()
        if len(q) >= self.max_per_minute:
            return False
        q.append(now)
        return True


class MissionRequestHandler(BaseHTTPRequestHandler):
    """Hardened static/API handler with CSP, XSS escaping, CORS allowlist, and size caps."""

    server_version = "DisasterViewer/1.0"
    sys_version = ""

    def __init__(
        self,
        *args: Any,
        output_dir: Path,
        security: SecuritySettings,
        limiter: RateLimiter,
        **kwargs: Any,
    ) -> None:
        self.output_dir = output_dir.resolve()
        self.security = security
        self.limiter = limiter
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_security_headers(self) -> None:
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self' 'unsafe-inline' https://unpkg.com https://cdn.jsdelivr.net "
            "https://*.tile.openstreetmap.org; frame-ancestors 'self'; object-src 'none';",
        )
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "SAMEORIGIN")
        self.send_header("Referrer-Policy", "no-referrer")
        origin = self.headers.get("Origin")
        if origin and origin in self.security.allowed_origins:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")

    def do_GET(self) -> None:  # noqa: N802
        client_ip = self.client_address[0]
        if not self.limiter.allow(client_ip):
            self.send_error(HTTPStatus.TOO_MANY_REQUESTS, "Rate limit exceeded")
            return

        rel = self.path.split("?", 1)[0].lstrip("/") or "map.html"
        if rel == "health":
            body = json.dumps({"status": "ok", "debug": False}).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self._send_security_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        try:
            target = validate_safe_path(
                rel,
                base_dir=self.output_dir,
                allowed_extensions=ALLOWED_STATIC_EXTENSIONS,
                must_exist=True,
            )
        except (SecurityValidationError, FileNotFoundError) as exc:
            msg = html.escape(str(exc)).encode("utf-8")
            self.send_response(HTTPStatus.NOT_FOUND)
            self._send_security_headers()
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(msg)))
            self.end_headers()
            self.wfile.write(msg)
            return

        content = target.read_bytes()
        ctype, _ = mimetypes.guess_type(str(target))
        self.send_response(HTTPStatus.OK)
        self._send_security_headers()
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_POST(self) -> None:  # noqa: N802
        client_ip = self.client_address[0]
        if not self.limiter.allow(client_ip):
            self.send_error(HTTPStatus.TOO_MANY_REQUESTS, "Rate limit exceeded")
            return
        max_bytes = int(self.security.max_upload_size_mb * 1024 * 1024)
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0 or length > max_bytes:
            self.send_error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Payload size rejected")
            return
        self.send_error(HTTPStatus.METHOD_NOT_ALLOWED, "Read-only advisory viewer")


def create_mission_server(
    output_dir: str | Path,
    host: str = "127.0.0.1",
    port: int = 8080,
    security: SecuritySettings | None = None,
) -> ThreadingHTTPServer:
    """Instantiate a non-debug ThreadingHTTPServer bound to localhost by default."""
    sec = security or SecuritySettings()
    limiter = RateLimiter(sec.rate_limit_requests_per_minute)
    handler = functools.partial(
        MissionRequestHandler,
        output_dir=Path(output_dir),
        security=sec,
        limiter=limiter,
    )
    return ThreadingHTTPServer((host, port), handler)

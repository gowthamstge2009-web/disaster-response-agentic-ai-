"""Security validation, path-traversal protection, and prompt-injection sanitization."""

from __future__ import annotations

import math
import re
from pathlib import Path


class SecurityValidationError(ValueError):
    """Raised when an untrusted input fails security or schema validation."""


_UNSAFE_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_PROMPT_INJECTION_PATTERNS = [
    re.compile(r"(?i)ignore\s+(all\s+)?(previous|prior|above)\s+instructions?"),
    re.compile(r"(?i)system\s*prompt"),
    re.compile(r"(?i)you\s+are\s+now"),
    re.compile(r"(?i)execute\s+(shell|command|code)"),
    re.compile(r"<\s*/?\s*(system|assistant|user|script|iframe)[^>]*>"),
]


def validate_safe_path(
    raw_path: str | Path,
    base_dir: str | Path | None = None,
    allowed_extensions: set[str] | None = None,
    must_exist: bool = False,
) -> Path:
    """Resolve a filesystem path safely and guard against path traversal and bad extensions."""
    raw_str = str(raw_path)
    if "\x00" in raw_str:
        raise SecurityValidationError("Null byte detected in file path")

    candidate = Path(raw_str)
    if base_dir is not None:
        base_resolved = Path(base_dir).resolve()
        resolved = (
            candidate.resolve()
            if candidate.is_absolute()
            else (base_resolved / candidate).resolve()
        )
        try:
            resolved.relative_to(base_resolved)
        except ValueError as exc:
            raise SecurityValidationError(
                f"Path traversal blocked: '{raw_str}' escapes base directory '{base_resolved}'"
            ) from exc
    else:
        if ".." in candidate.parts:
            raise SecurityValidationError(f"Parent traversal ('..') not permitted in '{raw_str}'")
        resolved = candidate.resolve()

    if allowed_extensions is not None:
        normalized_exts = {ext.lower() for ext in allowed_extensions}
        if resolved.suffix.lower() not in normalized_exts:
            exts_str = sorted(normalized_exts)
            raise SecurityValidationError(
                f"Disallowed file extension '{resolved.suffix}'; expected one of {exts_str}"
            )

    if must_exist and not resolved.exists():
        raise FileNotFoundError(f"Required file does not exist: {resolved}")

    return resolved


def sanitize_filename(filename: str) -> str:
    """Strip path separators and unsafe characters from an untrusted filename."""
    if not filename or "\x00" in filename:
        raise SecurityValidationError("Invalid empty or null-byte filename")
    if ".." in filename or "/" in filename or "\\" in filename:
        raise SecurityValidationError(f"Unsafe path separators in filename: '{filename}'")
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", filename).strip(".")
    if not cleaned:
        raise SecurityValidationError("Filename reduces to empty string after sanitization")
    return cleaned[:128]


def validate_file_size(path: Path, max_size_mb: float) -> None:
    """Ensure file exists and does not exceed configured byte limit."""
    if not path.is_file():
        raise SecurityValidationError(f"Expected regular file, got: {path}")
    size_bytes = path.stat().st_size
    max_bytes = int(max_size_mb * 1024 * 1024)
    if size_bytes > max_bytes:
        raise SecurityValidationError(
            f"File '{path.name}' exceeds size limit ({size_bytes} > {max_bytes} bytes)"
        )


def validate_lat_lon(lat: float, lon: float) -> tuple[float, float]:
    """Validate finite WGS84 coordinates."""
    if not (math.isfinite(lat) and math.isfinite(lon)):
        raise SecurityValidationError("Coordinates must be finite numbers")
    if not (-90.0 <= lat <= 90.0) or not (-180.0 <= lon <= 180.0):
        raise SecurityValidationError(f"Out-of-range WGS84 coordinates: ({lat}, {lon})")
    return float(lat), float(lon)


def sanitize_untrusted_text(text: str | None, max_len: int = 200) -> str:
    """Sanitize untrusted metadata/map text against XSS and prompt injection."""
    if not text:
        return ""
    cleaned = _UNSAFE_CONTROL_RE.sub(" ", str(text))
    for pattern in _PROMPT_INJECTION_PATTERNS:
        cleaned = pattern.sub("[redacted-directive]", cleaned)
    cleaned = cleaned.replace("<", "&lt;").replace(">", "&gt;")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:max_len]

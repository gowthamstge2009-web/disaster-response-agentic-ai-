# Security Policy & Threat Model

## 1. Threat Model

| Threat Vector | Asset at Risk | Mitigation Implemented |
|---|---|---|
| **Path traversal (`../`, null bytes)** | Host filesystem via CLI or local HTTP viewer | `validate_safe_path()` resolves and enforces `base_dir` containment, rejects `..` and `\x00`, and whitelists extensions. |
| **Malicious / oversized uploads** | Edge device RAM/disk exhaustion (DoS) | `SecuritySettings` enforces byte limits on videos, rasters, GeoJSON, CSV, JSON, and HTTP POST payloads, plus video duration checks and streaming frame-by-frame processing. |
| **Untrusted GeoJSON / metadata XSS** | Incident commander browser | All GeoJSON string properties, facility names, and summaries are sanitized via `sanitize_untrusted_text()` and HTML-escaped (`html.escape`) before rendering into HTML/Folium popups. |
| **Prompt injection via map/field metadata** | Optional LLM narrative generator | System operates 100% offline by default. When `DISASTER_LLM_API_KEY` is explicitly enabled, untrusted metadata is scrubbed for injection directives, bounded in length, wrapped in `<untrusted_data>` delimiters, and LLM output is restricted strictly to prose narrative—never modifying scores, coordinates, routes, or triggering actions. |
| **Unsafe deserialization / code exec** | Host integrity | Zero use of `pickle`, `eval`, `exec`, or `shell=True`. Uses `yaml.safe_load` and strict Pydantic validation. |
| **Local HTTP viewer exposure** | Mission outputs & UI | Binds `127.0.0.1` by default, `debug=False`, sets `Content-Security-Policy`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: SAMEORIGIN`, strict CORS allowlist, and per-IP sliding-window `RateLimiter`. |
| **Sensitive location & population data** | Affected civilians / rescue locations | Structured logs omit personal identifiers; outputs stay local. |

## 2. Operational Recommendations (Production Deployment)

1. **Encryption at Rest & in Transit**: Store mission datasets and `outputs/` on encrypted volumes (LUKS/dm-crypt on Jetson/Linux, BitLocker on Windows). Terminate TLS 1.3 via a reverse proxy (Caddy/Nginx) if exposing the viewer beyond `127.0.0.1`.
2. **Access Control**: Restrict mission dashboard and advisory approval endpoints behind role-based authentication (e.g., OIDC/mTLS) for authorized incident commanders.
3. **Dependency Auditing**: Run vulnerability scans regularly in CI and before field deployment:
   ```bash
   pip install pip-audit safety
   pip-audit -r requirements.txt
   safety check -r requirements.txt
   ```
4. **Secrets Handling**: Never commit `.env`. Supply `DISASTER_LLM_API_KEY` via environment variables or a secret manager.

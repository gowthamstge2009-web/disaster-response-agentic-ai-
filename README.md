# Agentic AI-Powered Disaster Assessment & Response System (Flood Scenario)

A lightweight, offline-first, edge-deployable multi-agent geospatial AI system that fuses **UAV video + telemetry**, **multi-temporal satellite imagery (Optical & SAR)**, and **GIS vector layers** to map flood inundation, georeference stranded people/vehicles/buildings to **<= 10 m** positional accuracy (measured **0.78 m** mean error on synthetic ground truth), and produce **explainable, human-in-the-loop** emergency response plans.

Designed to run on CPU-only edge hardware (**NVIDIA Jetson Nano/Orin, Raspberry Pi 4/5, or low-spec laptops**) with peak memory under **90 MB**.

---

## Architecture

```mermaid
flowchart TD
    subgraph Inputs["Multi-Source Inputs (Validated & Sanitized)"]
        V["UAV Video (.mp4) + Telemetry (.csv/.json)"]
        SAT["Before/After Satellite (GeoTIFF / PNG+PGW: Optical & SAR)"]
        GIS["GeoJSON Layers (Roads, Pop, Hospitals, Shelters, Critical, Resources)"]
    end

    subgraph Agents["Cooperating Agent Layer (OrchestratorAgent + Retries/Trace)"]
        DA["DetectionAgent<br/>ONNX YOLOv8n/v11n or EdgeLite + ByteTrackLite"]
        GA["GeoreferencingAgent<br/>Undistort -> Ray -> FRD/NED/ENU -> WGS84 + Uncertainty"]
        DMA["DamageAssessmentAgent<br/>NDWI/SAR Change Mask + STRtree Impact & Risk Rules"]
        PA["PrioritizationAgent<br/>Weighted Explainable Scoring (Offline Deterministic)"]
        RPA["ResponsePlanningAgent<br/>Flood-Avoiding Dijkstra Routing + Resource Assignment"]
        LLM["Optional LLMExplainer<br/>(Sanitized Narrative Only, Off by Default)"]
    end

    subgraph Outputs["Accessible & Auditable Outputs"]
        VID["Annotated Video (.mp4) + WebVTT Captions"]
        DATA["Georeferenced Detections (.csv & .geojson)"]
        MAP["WCAG 2.1 AA Interactive Map (map.html)"]
        REP["Advisory Reports (recommendations.html & .json)"]
        EVAL["Georef Accuracy Report + Histogram (evaluate_georef.py)"]
    end

    V --> DA --> GA
    SAT --> DMA
    GIS --> DMA
    GA --> DMA --> PA --> RPA
    RPA -. "Optional & Sanitized" .-> LLM
    DA --> VID
    GA --> DATA
    GA --> EVAL
    DMA --> MAP
    RPA --> MAP
    RPA --> REP
```

---

## Linkage to ISRO Disaster Management Support Programme (DMSP) & Earth Observation

This architecture aligns directly with **ISRO's Disaster Management Support Programme (DMSP)** and **National Database for Emergency Management (NDEM)** workflows:

- **High-Resolution Optical Sensors (Cartosat-3, Resourcesat-2/2A LISS-IV)**: Plug into `sat_before` / `sat_after` as 3-band RGB or 4-band RGB+NIR GeoTIFFs. The pipeline computes **NDWI** (`(Green - NIR) / (Green + NIR)`) to separate newly flooded terrain from permanent water channels.
- **Synthetic Aperture Radar (EOS-04 / RISAT-1A C-band SAR)**: Essential during monsoon cloud cover when optical imagery is obscured. Setting `change_detection.sensor_type: "sar"` switches `DamageAssessmentAgent` to speckle-filtered backscatter dB thresholding (`vv_db < sar_water_threshold_db`).
- **Hyperspectral / Multi-band Support**: `GeoRaster` (`src/disaster_system/io/raster.py`) ingests multi-band GeoTIFFs cleanly via `tifffile` tags (`ModelPixelScaleTag`, `ModelTiepointTag`, `GeoKeyDirectoryTag`) and transforms all polygons to `EPSG:6933` equal-area projection for accurate `sq km` inundation metrics.
- **Tactical UAV Fusion**: High-frequency drone video fills the sub-meter, real-time situational awareness gap (stranded civilians, damaged vehicles, localized road blockages) between satellite revisit passes.

---

## Setup & Installation

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
pip install --no-deps -e .
```

For development (linting, type checking, testing):
```bash
pip install -r requirements-dev.txt
```

---

## Usage

### 1. Generate Synthetic Sample Dataset (Zero Private Data Required)
```bash
python scripts/generate_sample_data.py --output-dir data/sample --frames 45 --fps 15
```

### 2. Run Full Pipeline (Standard Mode with Profiling)
```bash
disaster-assess --config configs/default.yaml --data-dir data/sample --output-dir outputs/sample --profile
```

### 3. Run Edge Lite Mode (Raspberry Pi / Jetson / CPU-only)
```bash
disaster-assess --lite --data-dir data/sample --output-dir outputs/lite --profile
```

### 4. Evaluate Georeferencing Accuracy (`<= 10 m` Mean Target)
```bash
python scripts/evaluate_georef.py --ground-truth data/sample/ground_truth.csv --predictions outputs/sample/detections.csv --output-dir outputs/sample
```

### 5. Run Full Test Suite & Quality Checks
```bash
pytest --cov=disaster_system --cov-fail-under=80
ruff check src tests scripts
black --check src tests scripts
mypy src
```

### 6. Optional Hardened Local Viewer (No Debug Mode, CSP + Rate Limiter)
```bash
python -c "from disaster_system.api_or_ui import create_mission_server; s = create_mission_server('outputs/sample'); print('Serving on http://127.0.0.1:8080/map.html'); s.serve_forever()"
```

---

## Sample Outputs

Running on the synthetic Adyar River flood scenario produces:
- `outputs/sample/annotated_mission.mp4` + `annotated_mission.vtt` (bounding boxes, track IDs, confidence, re-projected flood polygon overlay, WebVTT captions)
- `outputs/sample/detections.csv` & `detections.geojson` (all 12 required schema columns + uncertainty `estimated_error_m`)
- `outputs/sample/map.html` (WCAG 2.1 AA interactive Leaflet map, distinct icon shapes, open vs blocked roads, hospitals/shelters, routes, accessible table, EN/TA/HI language switcher)
- `outputs/sample/recommendations.html` & `recommendations.json` (explainable priority scores, factor weights, routes, commander approval checkboxes)
- `outputs/sample/decision_trace.json` (auditable agent execution trace)
- `outputs/sample/georef_evaluation.json`, `georef_evaluation.md`, and `georef_error_histogram.png`

---

## Benchmark Summary (Measured on CPU, 45 frames @ 1280x720)

| Mode | Detection + Tracking FPS | Georeferencing Throughput | Total Pipeline Time | Peak RSS RAM |
|---|---|---|---|---|
| **Standard (`configs/default.yaml`)** | 57.5 FPS | 5,626.6 det/sec | 2.04 s | 88.0 MB |
| **Lite (`configs/lite.yaml`)** | 45.8 FPS (`frame_skip=3`) | 4,264.3 det/sec | 0.96 s | 86.8 MB |

*Georeferencing Accuracy on synthetic ground truth with GNSS ($\sigma=1.2\text{ m}$) + attitude ($\sigma=0.35^\circ$) + altitude ($\sigma=0.8\text{ m}$) noise: **Mean Error = 0.784 m**, **Median = 0.784 m**, **RMSE = 0.827 m**, **Max = 1.312 m**, **100.00% within 10 m** (PASS).*

---

## How Each Agent Works

1. **`DetectionAgent`** (`src/disaster_system/agents/detection_agent.py`): Streams video frame-by-frame (bounded memory), runs `ONNXDetector` (YOLOv8n/v11n) or `EdgeLiteDetector` (deterministic CPU fallback), and tracks objects across frames with `ByteTrackLite`.
2. **`GeoreferencingAgent`** (`src/disaster_system/agents/georef_agent.py`): Interpolates telemetry to frame timestamps (bridging GNSS dropouts), caches per-frame rotation matrices, undistorts pixel anchors (bottom-center for people/vehicles; center for buildings), casts rays to ground/DEM, converts ENU offsets to WGS84, and propagates GNSS/altitude/attitude uncertainty.
3. **`DamageAssessmentAgent`** (`src/disaster_system/agents/damage_agent.py`): Computes before/after satellite water change masks (optical NDWI/RGB or SAR dB thresholding), vectorizes flood polygons, indexes GIS layers via `shapely.STRtree`, computes flooded `sq km`, blocked roads, area-weighted population at risk, and deterministic building risk levels (`High`/`Medium`/`Low`).
4. **`PrioritizationAgent`** (`src/disaster_system/agents/prioritization_agent.py`): Clusters detections into intervention zones and computes a weighted linear score (`0.40` people at risk + `0.25` vulnerability + `0.20` accessibility penalty + `0.15` critical facility proximity) with full factor-level explainability.
5. **`ResponsePlanningAgent`** (`src/disaster_system/agents/planning_agent.py`): Builds an unblocked road graph, runs Dijkstra shortest-path routing avoiding flooded roads, matches boats/ambulances/rescue teams to priority zones, and names the nearest hospital and shelter. All plans carry `advisory_only=True` and `human_approval_required=True`.
6. **`OrchestratorAgent`** (`src/disaster_system/agents/orchestrator.py`): Coordinates all agents using typed `AgentMessage` envelopes, executes configurable retries/fallbacks, and writes `decision_trace.json`.

---

## Coordinate Frame Conventions, Assumptions & Limitations

- **Coordinate Frames**:
  - Camera optical frame: `+X` right, `+Y` down, `+Z` forward.
  - UAV Body / Gimbal frame (FRD): `+X` forward (nose), `+Y` right wing, `+Z` down.
  - Local navigation frame (NED): `+X` North, `+Y` East, `+Z` Down; converted to **ENU** (`+X` East, `+Y` North, `+Z` Up) before WGS84 ellipsoidal forward projection (`pyproj.Geod`).
  - Euler rotation order: Intrinsic `ZYX` (`Rz(yaw) @ Ry(pitch) @ Rx(roll)`), where `yaw=0°` is North (`+90°` East) and `gimbal_pitch=-90°` is nadir. Supports both `body_relative` and `world_stabilized` gimbals via config.
- **Assumptions**:
  - Terrain is locally flat at `altitude_agl_m` unless a `DigitalElevationModel` provider is supplied.
  - Camera intrinsics `K` and Brown-Conrady distortion coefficients are pre-calibrated in YAML.
- **Limitations**:
  - `EdgeLiteDetector` is a lightweight HSV/contour heuristic designed for offline demos and constrained CPUs when no YOLOv8n/v11n `.onnx` model is present; production deployments should supply a quantized INT8 YOLOv8n/v11n ONNX model trained on VisDrone/aerial flood imagery.
  - Road routing operates on topological road GeoJSON vertices; disconnected road islands fall back cleanly to perimeter staging + boat transfer advisories.

---

## Accessibility Checklist (WCAG 2.1 AA)

- [x] Semantic HTML5 landmarks (`<header>`, `<nav>`, `<main>`, `<section>`, `<article>`, `<footer>`) and single `<h1>` per page.
- [x] Skip-to-content link, visible `:focus-visible` outlines, full keyboard navigation, no keyboard traps.
- [x] ARIA roles (`banner`, `alert`, `region`, `img`), labels, and screen-reader spatial summaries + accessible `<table>` data alternatives (`<th scope="col">`).
- [x] Color contrast `>= 4.5:1` in both Light and Dark mode; shapes & text symbols (`▲ P`, `■ V`, `◆ B`, dashed vs solid lines) ensure color is never the sole cue.
- [x] `prefers-reduced-motion` support, responsive layout, `>= 44x44 px` interactive controls.
- [x] `<video controls>` paired with WebVTT `<track kind="captions">` and expandable text event transcript.
- [x] Multilingual switcher (**English**, **Tamil**, **Hindi**).

### Automated Accessibility Verification
Install Node/npm accessibility tools and audit the generated HTML outputs:
```bash
npx @axe-core/cli outputs/sample/recommendations.html
npx pa11y outputs/sample/recommendations.html
npx pa11y outputs/sample/map.html
```

---

## Mapping Features to Problem Statement

See [REQUIREMENTS_TRACEABILITY.md](REQUIREMENTS_TRACEABILITY.md) for the complete line-by-line mapping of every Part 1 requirement to implementation functions and pytest verification. See [SECURITY.md](SECURITY.md) for the threat model, mitigations, and dependency audit instructions (`pip-audit`, `safety`).

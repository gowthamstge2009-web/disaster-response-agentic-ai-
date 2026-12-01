"""WCAG 2.1 AA interactive Folium/Leaflet mission map with accessible fallback & controls."""

from __future__ import annotations

import html
import json
from pathlib import Path

import folium

from disaster_system.io.vector import GeospatialLayers
from disaster_system.models import (
    DamageAssessmentResult,
    FloodChangeResult,
    GeoreferencedDetection,
    ObjectClass,
    ResponsePlan,
)
from disaster_system.utils.i18n import TRANSLATIONS


def _marker_badge_html(symbol: str, bg: str, label: str) -> str:
    safe_label = html.escape(label)
    return (
        f'<div role="img" aria-label="{safe_label}" '
        f'style="display:inline-flex;align-items:center;justify-content:center;'
        f"width:26px;height:26px;border-radius:4px;background:{bg};color:#ffffff;"
        f'border:2px solid #111827;font-weight:700;font-size:13px;box-shadow:0 1px 3px rgba(0,0,0,0.4);">'
        f"{symbol}</div>"
    )


def build_interactive_map(
    output_path: str | Path,
    detections: list[GeoreferencedDetection],
    flood_result: FloodChangeResult,
    damage: DamageAssessmentResult,
    plan: ResponsePlan,
    layers: GeospatialLayers,
    annotated_video_rel: str | None = None,
    captions_rel: str | None = None,
    transcript_events: list[str] | None = None,
) -> Path:
    """Create a standalone accessible HTML mission map with Folium + semantic WCAG 2.1 AA shell."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Determine map center
    if detections:
        center_lat = sum(d.latitude for d in detections) / len(detections)
        center_lon = sum(d.longitude for d in detections) / len(detections)
    elif plan.priority_zones:
        center_lat = plan.priority_zones[0].centroid_lat
        center_lon = plan.priority_zones[0].centroid_lon
    else:
        min_lon, min_lat, max_lon, max_lat = flood_result.bounds_wgs84
        center_lat = (min_lat + max_lat) * 0.5
        center_lon = (min_lon + max_lon) * 0.5

    fmap = folium.Map(location=[center_lat, center_lon], zoom_start=16, tiles="OpenStreetMap")

    # 1. Flood affected-area polygon layer
    fg_flood = folium.FeatureGroup(name="Affected Flood Area (Satellite Change)", show=True)
    if flood_result.flood_geojson.get("features"):
        folium.GeoJson(
            flood_result.flood_geojson,
            name="Flood Polygon",
            style_function=lambda _feat: {
                "fillColor": "#0284c7",
                "color": "#0c4a6e",
                "weight": 2.5,
                "fillOpacity": 0.42,
                "dashArray": "6 4",
            },
            tooltip=folium.GeoJsonTooltip(
                fields=["id", "area_sq_km"], aliases=["Zone:", "Area (sq km):"]
            ),
        ).add_to(fg_flood)
    fg_flood.add_to(fmap)

    # 2. Roads (open vs blocked)
    fg_roads = folium.FeatureGroup(name="Road Network (Open vs Blocked)", show=True)
    blocked_ids = {b.road_id for b in damage.blocked_roads}
    for road in layers.roads:
        is_blocked = road.feature_id in blocked_ids
        rname = html.escape(str(road.properties.get("name", road.feature_id)))
        folium.GeoJson(
            {
                "type": "Feature",
                "geometry": road.geometry.__geo_interface__,
                "properties": {"name": rname},
            },
            style_function=lambda _f, blk=is_blocked: {
                "color": "#b91c1c" if blk else "#15803d",
                "weight": 5 if blk else 4,
                "dashArray": "8 6" if blk else None,
            },
            tooltip=f"{'BLOCKED' if is_blocked else 'OPEN'}: {rname}",
        ).add_to(fg_roads)
    fg_roads.add_to(fmap)

    # 3. Hospitals & Shelters
    fg_fac = folium.FeatureGroup(name="Hospitals, Shelters & Critical Facilities", show=True)
    for hosp in layers.hospitals:
        c = hosp.geometry.centroid
        hname = html.escape(str(hosp.properties.get("name", hosp.feature_id)))
        folium.Marker(
            [c.y, c.x],
            popup=f"<strong>Hospital:</strong> {hname}",
            tooltip=f"Hospital: {hname}",
            icon=folium.DivIcon(html=_marker_badge_html("H+", "#b91c1c", f"Hospital {hname}")),
        ).add_to(fg_fac)
    for sh in layers.shelters:
        c = sh.geometry.centroid
        sname = html.escape(str(sh.properties.get("name", sh.feature_id)))
        folium.Marker(
            [c.y, c.x],
            popup=f"<strong>Shelter:</strong> {sname}",
            tooltip=f"Shelter: {sname}",
            icon=folium.DivIcon(html=_marker_badge_html("S", "#0f766e", f"Shelter {sname}")),
        ).add_to(fg_fac)
    for crit in layers.critical_facilities:
        c = crit.geometry.centroid
        cname = html.escape(str(crit.properties.get("name", crit.feature_id)))
        folium.Marker(
            [c.y, c.x],
            popup=f"<strong>Critical Facility:</strong> {cname}",
            tooltip=f"Critical: {cname}",
            icon=folium.DivIcon(html=_marker_badge_html("!", "#7c2d12", f"Critical {cname}")),
        ).add_to(fg_fac)
    fg_fac.add_to(fmap)

    # 4. Deduplicated UAV Detections (distinct shapes + letters: ▲ P, ■ V, ◆ B)
    fg_dets = folium.FeatureGroup(name="UAV Georeferenced Detections", show=True)
    seen_tracks: dict[tuple[ObjectClass, int], GeoreferencedDetection] = {}
    for d in detections:
        k = (d.object_class, d.track_id)
        if k not in seen_tracks or d.confidence > seen_tracks[k].confidence:
            seen_tracks[k] = d

    shape_map = {
        ObjectClass.PERSON: ("&#9650;P", "#9d174d"),
        ObjectClass.VEHICLE: ("&#9632;V", "#a16207"),
        ObjectClass.BUILDING: ("&#9670;B", "#1d4ed8"),
    }
    for det in seen_tracks.values():
        sym, bg = shape_map[det.object_class]
        popup_html = (
            f"<strong>{html.escape(det.object_class.value.title())} #{det.track_id}</strong><br>"
            f"Conf: {det.confidence:.2f} | Err: &plusmn;{det.estimated_error_m:.1f} m<br>"
            f"Coord: {det.latitude:.6f}, {det.longitude:.6f}"
        )
        folium.Marker(
            [det.latitude, det.longitude],
            popup=popup_html,
            tooltip=f"{det.object_class.value} #{det.track_id} (±{det.estimated_error_m:.1f}m)",
            icon=folium.DivIcon(
                html=_marker_badge_html(sym, bg, f"{det.object_class.value} {det.track_id}")
            ),
        ).add_to(fg_dets)
    fg_dets.add_to(fmap)

    # 5. Priority zones & recommended routes
    fg_routes = folium.FeatureGroup(name="Priority Zones & Recommended Routes", show=True)
    for zone in plan.priority_zones:
        folium.Circle(
            location=[zone.centroid_lat, zone.centroid_lon],
            radius=45,
            color="#b91c1c" if zone.priority_level.value == "High" else "#b45309",
            fill=True,
            fill_opacity=0.22,
            popup=html.escape(zone.explanation),
            tooltip=f"Priority {zone.rank} ({zone.priority_level.value})",
        ).add_to(fg_routes)
    for alloc in plan.allocations:
        if len(alloc.route_coordinates) >= 2:
            folium.PolyLine(  # type: ignore[no-untyped-call]
                alloc.route_coordinates,
                color="#7e22ce" if alloc.route_status == "open_road" else "#0369a1",
                weight=4,
                opacity=0.9,
                dash_array="5 5" if alloc.route_status != "open_road" else None,
                tooltip=html.escape(
                    f"{alloc.resource_name} -> {alloc.assigned_zone_id} ({alloc.route_status})"
                ),
            ).add_to(fg_routes)
    fg_routes.add_to(fmap)

    folium.LayerControl(collapsed=False).add_to(fmap)
    map_iframe_html = html.escape(fmap.get_root().render(), quote=True)

    # Build accessible detection table rows (limit 50 unique tracks for concise rendering)
    table_rows = []
    for det in sorted(seen_tracks.values(), key=lambda x: (x.object_class.value, x.track_id))[:50]:
        table_rows.append(
            "<tr>"
            f"<td>{html.escape(det.object_class.value)}</td>"
            f"<td>#{det.track_id}</td>"
            f"<td>{det.confidence:.2f}</td>"
            f"<td>{det.latitude:.6f}, {det.longitude:.6f}</td>"
            f"<td>&plusmn;{det.estimated_error_m:.2f} m</td>"
            "</tr>"
        )

    video_block = ""
    if annotated_video_rel:
        v_src = html.escape(annotated_video_rel)
        track_el = (
            f'<track kind="captions" src="{html.escape(captions_rel)}" srclang="en" label="English Events" default>'
            if captions_rel
            else ""
        )
        events_li = "".join(
            f"<li>{html.escape(ev)}</li>"
            for ev in (transcript_events or ["No discrete events logged."])[:25]
        )
        video_block = f"""
        <section id="video-section" class="card" aria-labelledby="video-heading">
          <h2 id="video-heading" data-i18n="video_heading">UAV Annotated Video &amp; Event Transcript</h2>
          <video controls preload="metadata" style="width:100%;max-width:860px;border-radius:8px;border:2px solid var(--border);">
            <source src="{v_src}" type="video/mp4">
            {track_el}
            Your browser does not support HTML5 video.
          </video>
          <details style="margin-top:0.75rem;">
            <summary style="cursor:pointer;min-height:44px;display:flex;align-items:center;font-weight:600;">
              Text Event Transcript Summary (Screen Reader Alternative)
            </summary>
            <ul>{events_li}</ul>
          </details>
        </section>
        """

    translations_json = json.dumps(TRANSLATIONS)
    page_html = f"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Disaster Assessment Interactive Mission Map</title>
  <style>
    :root {{
      --bg: #f8fafc;
      --surface: #ffffff;
      --text: #0f172a;
      --muted: #334155;
      --border: #94a3b8;
      --accent: #1d4ed8;
      --warn-bg: #fef3c7;
      --warn-text: #78350f;
      --focus: #d97706;
    }}
    html[data-theme="dark"] {{
      --bg: #0f172a;
      --surface: #1e293b;
      --text: #f8fafc;
      --muted: #cbd5e1;
      --border: #64748b;
      --accent: #60a5fa;
      --warn-bg: #451a03;
      --warn-text: #fef3c7;
      --focus: #fbbf24;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg); color: var(--text); line-height: 1.5;
    }}
    @media (prefers-reduced-motion: reduce) {{
      * {{ transition: none !important; animation: none !important; scroll-behavior: auto !important; }}
    }}
    :focus-visible {{ outline: 3px solid var(--focus); outline-offset: 2px; }}
    .skip-link {{
      position: absolute; left: -9999px; top: 0; background: var(--accent); color: #fff;
      padding: 0.75rem 1rem; z-index: 1000; min-height: 44px;
    }}
    .skip-link:focus {{ left: 0.5rem; top: 0.5rem; }}
    header {{
      background: var(--surface); border-bottom: 2px solid var(--border); padding: 1rem 1.5rem;
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 1rem;
    }}
    main {{ max-width: 1220px; margin: 0 auto; padding: 1rem 1.25rem; display: grid; gap: 1.25rem; }}
    .controls {{ display: flex; flex-wrap: wrap; gap: 0.75rem; align-items: center; }}
    button, select, a.nav-btn {{
      min-height: 44px; min-width: 44px; padding: 0.5rem 0.9rem; font-size: 0.95rem;
      border: 2px solid var(--border); border-radius: 6px; background: var(--surface);
      color: var(--text); cursor: pointer; text-decoration: none; display: inline-flex; align-items: center;
    }}
    .banner {{
      background: var(--warn-bg); color: var(--warn-text); border: 2px solid var(--focus);
      padding: 0.85rem 1rem; border-radius: 8px; font-weight: 600;
    }}
    .card {{
      background: var(--surface); border: 1.5px solid var(--border); border-radius: 8px; padding: 1rem;
    }}
    .legend-grid {{
      display: flex; flex-wrap: wrap; gap: 0.75rem; list-style: none; padding: 0; margin: 0;
    }}
    .legend-item {{
      border: 1.5px solid var(--border); border-radius: 6px; padding: 0.45rem 0.75rem;
      min-height: 44px; display: inline-flex; align-items: center; gap: 0.5rem;
    }}
    .badge {{
      display: inline-block; padding: 0.15rem 0.45rem; border-radius: 4px; color: #fff; font-weight: 700;
    }}
    table {{ width: 100%; border-collapse: collapse; }}
    th, td {{ border: 1px solid var(--border); padding: 0.55rem; text-align: left; }}
    th {{ background: var(--bg); }}
    footer {{ text-align: center; padding: 1rem; color: var(--muted); font-size: 0.9rem; }}
  </style>
</head>
<body>
  <a href="#main-content" class="skip-link" data-i18n="skip_to_content">Skip to main content</a>
  <header role="banner">
    <div>
      <h1 style="margin:0;font-size:1.45rem;" data-i18n="title">Disaster Assessment &amp; Response Command Report</h1>
      <p style="margin:0.2rem 0 0;color:var(--muted);" data-i18n="subtitle">Advisory Flood Situational Awareness (Human Approval Required)</p>
    </div>
    <nav class="controls" aria-label="Display and navigation controls">
      <label for="lang-select" data-i18n="language_label">Language</label>
      <select id="lang-select" aria-label="Language switcher">
        <option value="en">English</option>
        <option value="ta">தமிழ் (Tamil)</option>
        <option value="hi">हिन्दी (Hindi)</option>
      </select>
      <button type="button" id="theme-btn" data-i18n="theme_toggle">Toggle Dark/Light Mode</button>
      <a class="nav-btn" href="recommendations.html">Advisory Report</a>
    </nav>
  </header>

  <main id="main-content">
    <div class="banner" role="alert" data-i18n="advisory_banner">
      ADVISORY ONLY: All priority rankings and resource allocations require verification and explicit approval by an authorized incident commander.
    </div>

    <section class="card" aria-labelledby="legend-heading">
      <h2 id="legend-heading" data-i18n="legend_heading">Filterable Layer Legend</h2>
      <ul class="legend-grid">
        <li class="legend-item"><span class="badge" style="background:#9d174d;">&#9650; P</span> Person (Triangle + P)</li>
        <li class="legend-item"><span class="badge" style="background:#a16207;">&#9632; V</span> Vehicle (Square + V)</li>
        <li class="legend-item"><span class="badge" style="background:#1d4ed8;">&#9670; B</span> Building (Diamond + B)</li>
        <li class="legend-item"><span class="badge" style="background:#0284c7;">&#8776;</span> Affected Flood Area (Dashed Blue)</li>
        <li class="legend-item"><span class="badge" style="background:#b91c1c;">&#8212;</span> Blocked Road (Dashed Red)</li>
        <li class="legend-item"><span class="badge" style="background:#15803d;">&#8212;</span> Open Road (Solid Green)</li>
        <li class="legend-item"><span class="badge" style="background:#b91c1c;">H+</span> Hospital &nbsp;|&nbsp; <span class="badge" style="background:#0f766e;">S</span> Shelter</li>
      </ul>
    </section>

    <section class="card" aria-labelledby="map-heading">
      <h2 id="map-heading" data-i18n="map_heading">Interactive Mission Map</h2>
      <iframe
        title="Interactive Leaflet flood disaster map showing detections, flood polygons, roads, hospitals, shelters, and routes"
        aria-label="Interactive flood disaster map"
        srcdoc="{map_iframe_html}"
        style="width:100%;height:540px;border:2px solid var(--border);border-radius:8px;"
        sandbox="allow-scripts allow-same-origin"
      ></iframe>
    </section>

    <section class="card" aria-labelledby="sr-summary-heading">
      <h2 id="sr-summary-heading" data-i18n="sr_summary_heading">Screen Reader Spatial Summary</h2>
      <p>{html.escape(plan.summary)}</p>
      <ul>
        {"".join(f"<li><strong>{html.escape(z.priority_level.value)}:</strong> {html.escape(z.explanation)}</li>" for z in plan.priority_zones)}
      </ul>
    </section>

    {video_block}

    <section class="card" aria-labelledby="det-table-heading">
      <h2 id="det-table-heading" data-i18n="detections_heading">Georeferenced Detections (Accessible Table)</h2>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th scope="col">Class</th>
              <th scope="col">Track ID</th>
              <th scope="col">Confidence</th>
              <th scope="col">Coordinates (Lat, Lon)</th>
              <th scope="col">Est. Error</th>
            </tr>
          </thead>
          <tbody>
            {"".join(table_rows) if table_rows else '<tr><td colspan="5">No tracked detections recorded.</td></tr>'}
          </tbody>
        </table>
      </div>
    </section>
  </main>

  <footer role="contentinfo">
    ISRO DMSP-aligned Edge Flood Assessment Prototype &bull; Advisory Only &bull; Offline-capable
  </footer>

  <script>
    const I18N = {translations_json};
    const langSelect = document.getElementById("lang-select");
    langSelect.addEventListener("change", (e) => {{
      const lang = e.target.value;
      const dict = I18N[lang] || I18N.en;
      document.documentElement.lang = lang;
      document.querySelectorAll("[data-i18n]").forEach((el) => {{
        const key = el.getAttribute("data-i18n");
        if (dict[key]) el.textContent = dict[key];
      }});
    }});
    document.getElementById("theme-btn").addEventListener("click", () => {{
      const root = document.documentElement;
      root.setAttribute("data-theme", root.getAttribute("data-theme") === "dark" ? "light" : "dark");
    }});
  </script>
</body>
</html>
"""
    out.write_text(page_html, encoding="utf-8")
    return out

"""Accessible HTML5 (WCAG 2.1 AA) and JSON recommendations report builder."""

from __future__ import annotations

import html
import json
from pathlib import Path

from disaster_system.models import DamageAssessmentResult, ResponsePlan
from disaster_system.utils.i18n import TRANSLATIONS


def build_recommendations_reports(
    output_dir: str | Path,
    damage: DamageAssessmentResult,
    plan: ResponsePlan,
) -> tuple[Path, Path]:
    """Write advisory recommendations.json and accessible recommendations.html."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    json_path = out / "recommendations.json"
    json_payload = {
        "advisory_only": True,
        "human_approval_required": True,
        "damage_assessment": damage.model_dump(mode="json"),
        "response_plan": plan.model_dump(mode="json"),
    }
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    zone_cards = []
    for z in plan.priority_zones:
        factor_rows = "".join(
            "<tr>"
            f"<td>{html.escape(f.name)}</td>"
            f"<td>{f.raw_value}</td>"
            f"<td>{f.normalized_value:.2f}</td>"
            f"<td>{f.weight:.2f}</td>"
            f"<td>{f.weighted_contribution:.3f}</td>"
            f"<td>{html.escape(f.detail)}</td>"
            "</tr>"
            for f in z.factors
        )
        zone_cards.append(f"""
            <article class="card" aria-labelledby="zone-{z.rank}-title">
              <h3 id="zone-{z.rank}-title">
                Rank #{z.rank} &mdash; {html.escape(z.zone_id)}
                ({html.escape(z.priority_level.value)} Priority, Score {z.score:.2f})
              </h3>
              <p><strong>Plain-Language Reason:</strong> {html.escape(z.explanation)}</p>
              <p>
                <strong>Location:</strong> {z.centroid_lat:.6f}, {z.centroid_lon:.6f} |
                <strong>People Detected:</strong> {z.people_detected} |
                <strong>Vehicles:</strong> {z.vehicles_detected} |
                <strong>Road Blocked:</strong> {"Yes" if z.nearest_road_blocked else "No"}
              </p>
              <div style="overflow-x:auto;">
                <table>
                  <thead>
                    <tr>
                      <th scope="col">Factor</th>
                      <th scope="col">Raw</th>
                      <th scope="col">Normalized</th>
                      <th scope="col">Weight</th>
                      <th scope="col">Contribution</th>
                      <th scope="col">Evidence Detail</th>
                    </tr>
                  </thead>
                  <tbody>{factor_rows}</tbody>
                </table>
              </div>
            </article>
            """)

    alloc_rows = []
    for idx, a in enumerate(plan.allocations, start=1):
        alloc_rows.append(
            "<tr>"
            f"<td>{html.escape(a.assigned_zone_id)}</td>"
            f"<td>{html.escape(a.resource_name)} ({html.escape(a.resource_type)})</td>"
            f"<td>{html.escape(a.route_status)}</td>"
            f"<td>{a.route_distance_km if a.route_distance_km is not None else '-'} km</td>"
            f"<td>{a.estimated_eta_minutes if a.estimated_eta_minutes is not None else '-'} min</td>"
            f"<td>{html.escape(a.nearest_hospital or 'N/A')} ({a.hospital_distance_km or '-'} km)</td>"
            f"<td>{html.escape(a.nearest_shelter or 'N/A')} ({a.shelter_distance_km or '-'} km)</td>"
            f"<td><label style='display:inline-flex;align-items:center;gap:0.4rem;min-height:44px;'>"
            f"<input type='checkbox' aria-label='Approve assignment {idx} for {html.escape(a.resource_name)}'>"
            f"Approve</label></td>"
            "</tr>"
        )

    llm_section = (
        f'<section class="card" aria-labelledby="llm-heading">'
        f'<h2 id="llm-heading">Optional Narrative Briefing</h2>'
        f"<p>{html.escape(plan.llm_narrative)}</p></section>"
        if plan.llm_narrative
        else ""
    )

    translations_json = json.dumps(TRANSLATIONS)
    html_path = out / "recommendations.html"
    report_html = f"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Advisory Disaster Response Recommendations</title>
  <style>
    :root {{
      --bg: #f8fafc; --surface: #ffffff; --text: #0f172a; --muted: #334155;
      --border: #94a3b8; --accent: #1d4ed8; --warn-bg: #fef3c7; --warn-text: #78350f; --focus: #d97706;
    }}
    html[data-theme="dark"] {{
      --bg: #0f172a; --surface: #1e293b; --text: #f8fafc; --muted: #cbd5e1;
      --border: #64748b; --accent: #60a5fa; --warn-bg: #451a03; --warn-text: #fef3c7; --focus: #fbbf24;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }}
    @media (prefers-reduced-motion: reduce) {{ * {{ transition: none !important; animation: none !important; }} }}
    :focus-visible {{ outline: 3px solid var(--focus); outline-offset: 2px; }}
    .skip-link {{ position: absolute; left: -9999px; background: var(--accent); color: #fff; padding: 0.75rem 1rem; min-height: 44px; }}
    .skip-link:focus {{ left: 0.5rem; top: 0.5rem; z-index: 999; }}
    header {{
      background: var(--surface); border-bottom: 2px solid var(--border); padding: 1rem 1.5rem;
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 1rem;
    }}
    main {{ max-width: 1200px; margin: 0 auto; padding: 1rem 1.25rem; display: grid; gap: 1.25rem; }}
    .controls {{ display: flex; flex-wrap: wrap; gap: 0.75rem; align-items: center; }}
    button, select, a.nav-btn {{
      min-height: 44px; min-width: 44px; padding: 0.5rem 0.9rem; font-size: 0.95rem;
      border: 2px solid var(--border); border-radius: 6px; background: var(--surface);
      color: var(--text); cursor: pointer; text-decoration: none; display: inline-flex; align-items: center;
    }}
    .banner {{
      background: var(--warn-bg); color: var(--warn-text); border: 2px solid var(--focus);
      padding: 0.9rem 1rem; border-radius: 8px; font-weight: 600;
    }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 0.85rem; }}
    .kpi {{ background: var(--surface); border: 1.5px solid var(--border); border-radius: 8px; padding: 0.9rem; }}
    .kpi-val {{ font-size: 1.65rem; font-weight: 700; margin: 0.25rem 0 0; }}
    .card {{ background: var(--surface); border: 1.5px solid var(--border); border-radius: 8px; padding: 1rem; }}
    table {{ width: 100%; border-collapse: collapse; }}
    th, td {{ border: 1px solid var(--border); padding: 0.55rem; text-align: left; }}
    th {{ background: var(--bg); }}
    input[type="checkbox"] {{ width: 22px; height: 22px; }}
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
    <nav class="controls" aria-label="Report controls">
      <label for="lang-select" data-i18n="language_label">Language</label>
      <select id="lang-select" aria-label="Language switcher">
        <option value="en">English</option>
        <option value="ta">தமிழ் (Tamil)</option>
        <option value="hi">हिन्दी (Hindi)</option>
      </select>
      <button type="button" id="theme-btn" data-i18n="theme_toggle">Toggle Dark/Light Mode</button>
      <a class="nav-btn" href="map.html">Interactive Map</a>
    </nav>
  </header>

  <main id="main-content">
    <div class="banner" role="alert" data-i18n="advisory_banner">
      ADVISORY ONLY: All priority rankings and resource allocations require verification and explicit approval by an authorized incident commander.
    </div>

    <section aria-labelledby="summary-heading">
      <h2 id="summary-heading" data-i18n="summary_heading">Executive Flood Summary</h2>
      <div class="kpi-grid">
        <div class="kpi">
          <div data-i18n="flooded_area">Flooded Area (sq km)</div>
          <p class="kpi-val">{damage.flooded_area_sq_km:.4f}</p>
        </div>
        <div class="kpi">
          <div data-i18n="buildings_affected">Buildings Affected</div>
          <p class="kpi-val">{damage.buildings_affected_total} ({damage.buildings_high_risk} High)</p>
        </div>
        <div class="kpi">
          <div data-i18n="people_at_risk">Estimated People at Risk</div>
          <p class="kpi-val">{damage.estimated_people_at_risk_layer} (UAV: {damage.uav_detected_people_in_flood})</p>
        </div>
        <div class="kpi">
          <div data-i18n="blocked_roads">Blocked Road Segments</div>
          <p class="kpi-val">{damage.blocked_roads_count}</p>
        </div>
      </div>
    </section>

    {llm_section}

    <section aria-labelledby="priority-heading">
      <h2 id="priority-heading" data-i18n="priority_heading">Priority Intervention Zones</h2>
      <div style="display:grid;gap:1rem;">
        {"".join(zone_cards) if zone_cards else '<p class="card">No priority zones identified.</p>'}
      </div>
    </section>

    <section class="card" aria-labelledby="alloc-heading">
      <h2 id="alloc-heading" data-i18n="allocations_heading">Advisory Resource Deployment &amp; Routes</h2>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th scope="col">Zone</th>
              <th scope="col">Resource</th>
              <th scope="col">Access Mode</th>
              <th scope="col">Route Distance</th>
              <th scope="col">ETA</th>
              <th scope="col">Nearest Hospital</th>
              <th scope="col">Nearest Shelter</th>
              <th scope="col" data-i18n="approve_label">Commander Approval (Advisory Sign-off)</th>
            </tr>
          </thead>
          <tbody>
            {"".join(alloc_rows) if alloc_rows else '<tr><td colspan="8">No resource allocations generated.</td></tr>'}
          </tbody>
        </table>
      </div>
    </section>
  </main>

  <footer role="contentinfo">
    Generated {html.escape(plan.generated_at.isoformat())} &bull; Advisory Only &bull; Human-in-the-loop Required
  </footer>

  <script>
    const I18N = {translations_json};
    document.getElementById("lang-select").addEventListener("change", (e) => {{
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
    html_path.write_text(report_html, encoding="utf-8")
    return json_path, html_path

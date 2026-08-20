"""A landing page tying the individual scenario reports together.

The single-scenario report answers "did this batch drift". The landing page
answers the question the repository is actually about — *did the monitor's
verdict match what happened to the model* — by putting the two columns next to
each other and letting the two embarrassing rows speak for themselves.

Self-contained HTML, like the reports themselves. It publishes to GitHub Pages,
which is free on public repositories and needs no infrastructure.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import List, Sequence

from monitor.report.render import SEVERITY_COLOURS

VERDICT_COLOURS = {
    "correct alarm": "#3fb950",
    "correctly quiet": "#3fb950",
    "FALSE ALARM": "#d29922",
    "MISSED IT": "#f85149",
}


def _row(entry: dict) -> str:
    severity = str(entry.get("input_drift", "none"))
    verdict = str(entry.get("monitor_was", ""))
    scenario = str(entry.get("scenario", ""))
    colour = VERDICT_COLOURS.get(verdict, "#8b949e")

    link = f"report_{scenario}.html"
    return f"""
      <tr>
        <td><a href="{html.escape(link)}">{html.escape(scenario)}</a></td>
        <td><span class="pill" style="background:{SEVERITY_COLOURS.get(severity, '#8b949e')}22;
            color:{SEVERITY_COLOURS.get(severity, '#8b949e')}">{html.escape(severity)}</span></td>
        <td>{html.escape(str(entry.get('prediction_drift', '')))}</td>
        <td class="num">{entry.get('auc_delta', '')}</td>
        <td class="num">{entry.get('accuracy_delta', '')}</td>
        <td><span class="pill" style="background:{colour}22; color:{colour}">
            {html.escape(verdict)}</span></td>
      </tr>"""


def write_index(entries: Sequence[dict], path, extra_links: List[tuple] = ()) -> None:
    rows = "".join(_row(entry) for entry in entries)
    links = "".join(
        f'<li><a href="{html.escape(href)}">{html.escape(label)}</a></li>'
        for label, href in extra_links
    )

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Model Drift Monitor</title>
<style>
  :root {{ color-scheme: dark; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 2.5rem 1.25rem 4rem;
         font: 15px/1.6 ui-sans-serif, -apple-system, "Segoe UI", system-ui, sans-serif;
         background: #0d1117; color: #e6edf3; }}
  .wrap {{ max-width: 900px; margin: 0 auto; }}
  h1 {{ font-size: 1.75rem; margin: 0 0 .4rem; }}
  h2 {{ font-size: 1.1rem; margin: 2rem 0 .7rem; }}
  .sub {{ color: #8b949e; margin: 0 0 2rem; font-size: 1.02rem; }}
  .card {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px;
          padding: 1.1rem 1.25rem; margin-bottom: 1.25rem; }}
  .scroll {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: .9rem; min-width: 640px; }}
  th, td {{ text-align: left; padding: .55rem .6rem;
           border-bottom: 1px solid #21262d; white-space: nowrap; }}
  th {{ color: #8b949e; font-weight: 500; font-size: .76rem;
       text-transform: uppercase; letter-spacing: .05em; }}
  td.num {{ text-align: right; font-variant-numeric: tabular-nums;
           font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }}
  a {{ color: #79c0ff; }}
  .pill {{ padding: .12rem .55rem; border-radius: 999px; font-size: .74rem;
          font-weight: 600; text-transform: uppercase; letter-spacing: .04em;
          display: inline-block; }}
  .callout {{ border-left: 3px solid #f0883e; background: #f0883e10;
             padding: .9rem 1.1rem; border-radius: 0 8px 8px 0; margin: 1rem 0; }}
  ul {{ padding-left: 1.2rem; }}
  footer {{ color: #6e7681; font-size: .82rem; margin-top: 2.5rem;
           border-top: 1px solid #21262d; padding-top: 1rem; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Model Drift Monitor</h1>
  <p class="sub">The monitor's verdict on the left. What actually happened to
  the model on the right. Click a scenario for the full report.</p>

  <div class="card">
    <div class="scroll">
      <table>
        <thead><tr>
          <th>Scenario</th><th>Input drift</th><th>Prediction drift</th>
          <th>&Delta;AUC</th><th>&Delta;accuracy</th><th>Verdict</th>
        </tr></thead>
        <tbody>{rows}
        </tbody>
      </table>
    </div>
  </div>

  <div class="callout">
    <strong>The two rows that matter.</strong>
    <p style="margin:.5rem 0 0"><code>harmless_covariate_drift</code> &mdash; a
    three-sigma shift in a feature the model barely uses. Every distance measure
    screams; accuracy does not move, because that feature does not appear in
    P(y|x).</p>
    <p style="margin:.5rem 0 0"><code>concept_drift</code> &mdash; the inputs are
    the same distribution. Only the relationship changes. The monitor is silent
    while AUC falls to below random. No label-free method can catch this.</p>
    <p style="margin:.7rem 0 0"><em>Input drift monitoring is a leading indicator
    of one failure mode. It is not a proxy for model health.</em></p>
  </div>

  <h2>Also here</h2>
  <ul>{links}</ul>

  <footer>
    Generated by <code>python -m monitor.cli demo</code>. Every page is a single
    self-contained file &mdash; no CDN, no JavaScript, no build step.
  </footer>
</div>
</body>
</html>
""", encoding="utf-8", newline="\n")

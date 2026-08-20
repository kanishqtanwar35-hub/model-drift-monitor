"""Turn a DriftReport into something a person will actually read.

Three outputs, for three audiences:

  `to_markdown` — the CI comment and the cron job's Slack message. Short, and
  it leads with the verdict rather than burying it under a table.
  `to_html`     — the dashboard, self-contained, no CDN, no build step, works
  from a `file://` URL and from GitHub Pages.
  `to_json`     — the machine-readable record. Committing one per run gives a
  drift history for free, and `git log` becomes the time series.

The HTML deliberately has no JavaScript charting library. A single file with
inline SVG bars renders instantly, survives a strict content-security policy,
and can be opened from an email attachment five years from now. A dashboard
that needs npm install to look at is a dashboard nobody looks at.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Optional

from monitor.detect.detector import DriftReport

SEVERITY_COLOURS = {
    "none": "#3fb950",
    "low": "#d29922",
    "medium": "#f0883e",
    "high": "#f85149",
}

VERDICT = {
    "none": "No action needed.",
    "low": "Worth a glance. Individually these are within what sampling noise "
           "produces, so treat them as context rather than as an alert.",
    "medium": "Investigate. Something in the input distribution has moved "
              "beyond what resampling the reference produces.",
    "high": "Act. Either the population being scored has changed materially "
            "or the pipeline feeding the model has.",
}


def to_json(report: DriftReport, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.to_dict(), indent=2, default=str),
                    encoding="utf-8", newline="\n")


def to_markdown(report: DriftReport, title: str = "Drift report") -> str:
    lines = [
        f"# {title}",
        "",
        f"**{report.severity.upper()}** — {VERDICT[report.severity]}",
        "",
        f"{len(report.drifted)} of {len(report.features)} features flagged. "
        f"Reference {report.rows_reference:,} rows, current {report.rows_current:,}.",
        "",
    ]

    if warning := report.metadata.get("warning"):
        lines += [f"> {warning}", ""]
    if missing := report.metadata.get("missing_columns"):
        lines += [f"> **Schema drift:** columns absent from the batch: "
                  f"`{'`, `'.join(missing)}`", ""]
    if extra := report.metadata.get("unexpected_columns"):
        lines += [f"> Columns present that the reference does not know: "
                  f"`{'`, `'.join(extra)}`", ""]

    if report.prediction_drift is not None:
        drift = report.prediction_drift
        lines += [
            "## Prediction drift",
            "",
            f"`{drift.severity}` — {drift.summary() or 'no measurable change'}",
            "",
            "_Prediction drift needs no labels, so it is available immediately "
            "rather than whenever ground truth arrives. It is also the most "
            "direct evidence that input drift matters: if the output "
            "distribution has not moved, the model's behaviour has not changed "
            "whatever the inputs did._",
            "",
        ]

    if report.performance:
        lines += ["## Measured performance", "",
                  "| Metric | Value |", "|---|---|"]
        for key, value in report.performance.items():
            formatted = f"{value:.4f}" if isinstance(value, float) else value
            lines.append(f"| {key} | {formatted} |")
        lines += ["",
                  "_Present only because this is a demonstration with known "
                  "labels. In production these arrive late or never, which is "
                  "the entire reason drift monitoring exists._", ""]

    if report.drifted:
        lines += ["## Flagged features", "",
                  "| Feature | Severity | PSI | JS | p | Importance | Notes |",
                  "|---|---|---|---|---|---|---|"]
        for drift in report.drifted:
            lines.append(
                f"| `{drift.name}` | **{drift.severity}** "
                f"| {_num(drift.psi)} | {_num(drift.jensen_shannon)} "
                f"| {_sci(drift.p_value)} | {_pct(drift.importance)} "
                f"| {'; '.join(drift.notes) or '—'} |"
            )
        lines.append("")
    else:
        lines += ["No feature exceeded its threshold.", ""]

    lines += [
        "---",
        "",
        f"_False-discovery control applied across {len(report.features)} "
        f"features at alpha = {report.alpha}. Without it, testing this many "
        f"features produces roughly "
        f"{len(report.features) * report.alpha:.1f} false positives per run._",
    ]
    return "\n".join(lines)


def to_html(report: DriftReport, path, title: str = "Drift report",
            subtitle: Optional[str] = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    colour = SEVERITY_COLOURS[report.severity]
    rows = []
    for drift in sorted(report.features.values(),
                        key=lambda d: (-d.severity_rank,
                                       -(d.jensen_shannon or 0.0))):
        bar_width = min(100.0, (drift.jensen_shannon or 0.0) * 100 / 0.5)
        rows.append(f"""
      <tr>
        <td class="name">{html.escape(drift.name)}</td>
        <td><span class="pill" style="background:{SEVERITY_COLOURS[drift.severity]}22;
            color:{SEVERITY_COLOURS[drift.severity]}">{drift.severity}</span></td>
        <td class="num">{_num(drift.psi)}</td>
        <td class="num">{_num(drift.jensen_shannon)}</td>
        <td class="bar">
          <svg width="120" height="10" role="img"
               aria-label="Jensen-Shannon distance {_num(drift.jensen_shannon)}">
            <rect x="0" y="2" width="120" height="6" rx="3" fill="#30363d"/>
            <rect x="0" y="2" width="{bar_width * 1.2:.1f}" height="6" rx="3"
                  fill="{SEVERITY_COLOURS[drift.severity]}"/>
          </svg>
        </td>
        <td class="num">{_sci(drift.p_value)}</td>
        <td class="num">{_pct(drift.importance)}</td>
        <td class="notes">{html.escape('; '.join(drift.notes))}</td>
      </tr>""")

    prediction_block = ""
    if report.prediction_drift is not None:
        drift = report.prediction_drift
        prediction_block = f"""
    <section class="card">
      <h2>Prediction drift <span class="pill"
          style="background:{SEVERITY_COLOURS[drift.severity]}22;
                 color:{SEVERITY_COLOURS[drift.severity]}">{drift.severity}</span></h2>
      <p class="mono">{html.escape(drift.summary() or 'no measurable change')}</p>
      <p class="note">Needs no labels, so it is available immediately rather
      than whenever ground truth arrives &mdash; and if the output distribution
      has not moved, the model's behaviour has not changed whatever the inputs
      did.</p>
    </section>"""

    path.write_text(f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
  :root {{ color-scheme: dark; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 2rem 1.25rem 4rem;
         font: 15px/1.55 ui-sans-serif, -apple-system, "Segoe UI", system-ui, sans-serif;
         background: #0d1117; color: #e6edf3; }}
  .wrap {{ max-width: 1080px; margin: 0 auto; }}
  h1 {{ font-size: 1.6rem; margin: 0 0 .25rem; }}
  h2 {{ font-size: 1.05rem; margin: 0 0 .6rem; color: #e6edf3; }}
  .sub {{ color: #8b949e; margin: 0 0 1.5rem; }}
  .verdict {{ border-left: 4px solid {colour}; background: {colour}12;
             padding: 1rem 1.25rem; border-radius: 0 8px 8px 0; margin-bottom: 1.5rem; }}
  .verdict strong {{ color: {colour}; letter-spacing: .04em; }}
  .card {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px;
          padding: 1.1rem 1.25rem; margin-bottom: 1.25rem; }}
  .stats {{ display: flex; flex-wrap: wrap; gap: 2rem; }}
  .stat b {{ display: block; font-size: 1.5rem; font-weight: 600; }}
  .stat span {{ color: #8b949e; font-size: .82rem; }}
  .scroll {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: .88rem;
          min-width: 760px; }}
  th, td {{ text-align: left; padding: .5rem .6rem;
           border-bottom: 1px solid #21262d; white-space: nowrap; }}
  th {{ color: #8b949e; font-weight: 500; font-size: .78rem;
       text-transform: uppercase; letter-spacing: .05em; }}
  td.num {{ text-align: right; font-variant-numeric: tabular-nums;
           font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }}
  td.name {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
            color: #79c0ff; }}
  td.notes {{ color: #8b949e; white-space: normal; font-size: .82rem;
             min-width: 220px; }}
  .pill {{ padding: .12rem .5rem; border-radius: 999px; font-size: .74rem;
          font-weight: 600; text-transform: uppercase; letter-spacing: .04em; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
          font-size: .88rem; }}
  .note {{ color: #8b949e; font-size: .84rem; margin: .6rem 0 0; }}
  footer {{ color: #6e7681; font-size: .8rem; margin-top: 2rem;
           border-top: 1px solid #21262d; padding-top: 1rem; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>{html.escape(title)}</h1>
  <p class="sub">{html.escape(subtitle or '')}</p>

  <div class="verdict">
    <strong>{report.severity.upper()}</strong> &mdash; {VERDICT[report.severity]}
  </div>

  <section class="card">
    <div class="stats">
      <div class="stat"><b>{len(report.drifted)}</b>
        <span>of {len(report.features)} features flagged</span></div>
      <div class="stat"><b>{report.rows_current:,}</b>
        <span>rows scored</span></div>
      <div class="stat"><b>{report.rows_reference:,}</b>
        <span>rows in the reference</span></div>
      <div class="stat"><b>{report.alpha}</b>
        <span>alpha, FDR-controlled</span></div>
    </div>
  </section>
{prediction_block}
  <section class="card">
    <h2>Features</h2>
    <div class="scroll">
      <table>
        <thead><tr>
          <th>Feature</th><th>Severity</th><th>PSI</th><th>JS</th>
          <th>JS scale</th><th>p</th><th>Importance</th><th>Notes</th>
        </tr></thead>
        <tbody>{''.join(rows)}
        </tbody>
      </table>
    </div>
  </section>

  <footer>
    Benjamini-Hochberg false-discovery control applied across
    {len(report.features)} features at alpha = {report.alpha}. Without it,
    testing this many features would produce about
    {len(report.features) * report.alpha:.1f} false positives per run with no
    drift at all.
  </footer>
</div>
</body>
</html>
""", encoding="utf-8", newline="\n")


def _num(value: Optional[float]) -> str:
    return "—" if value is None else f"{value:.4f}"


def _sci(value: Optional[float]) -> str:
    if value is None:
        return "—"
    return f"{value:.2e}" if value < 0.001 else f"{value:.4f}"


def _pct(value: Optional[float]) -> str:
    return "—" if value is None else f"{value:.1%}"

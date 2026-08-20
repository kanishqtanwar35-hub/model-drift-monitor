import json

import pytest

from monitor.data import production_batch, training_set
from monitor.detect.detector import DriftDetector
from monitor.report.render import to_html, to_json, to_markdown
from monitor.settings import DEFAULTS, load
from monitor.stats.reference import capture


# -- settings ---------------------------------------------------------------

def test_a_missing_config_falls_back_to_defaults(tmp_path):
    """Refusing to run a scheduled monitor because a config file moved is a
    worse failure than running it with documented defaults."""
    assert load(tmp_path / "nope.yaml") == DEFAULTS


def test_config_overrides_the_defaults(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("detection:\n  alpha: 0.01\n", encoding="utf-8")
    assert load(path)["detection"]["alpha"] == 0.01


def test_a_partial_override_keeps_its_siblings(tmp_path):
    """A recursive merge, not a replace. Setting one threshold must not
    silently delete the other five."""
    path = tmp_path / "config.yaml"
    path.write_text("thresholds:\n  psi:\n    high: 0.9\n", encoding="utf-8")

    thresholds = load(path)["thresholds"]
    assert thresholds["psi"]["high"] == 0.9
    assert thresholds["psi"]["low"] == DEFAULTS["thresholds"]["psi"]["low"]
    assert thresholds["jensen_shannon"] == DEFAULTS["thresholds"]["jensen_shannon"]


def test_an_empty_config_is_not_an_error(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("", encoding="utf-8")
    assert load(path) == DEFAULTS


def test_the_shipped_config_matches_the_defaults():
    """The config file documents the cost of every number it contains. If it
    drifts away from the code defaults, the documentation is lying."""
    from pathlib import Path
    shipped = Path(__file__).resolve().parent.parent / "config" / "config.yaml"
    if not shipped.exists():
        pytest.skip("running outside the repository")

    settings = load(shipped)
    assert settings["detection"]["alpha"] == DEFAULTS["detection"]["alpha"]
    assert settings["thresholds"]["psi"] == DEFAULTS["thresholds"]["psi"]
    assert (settings["calibration"]["practical_floor"]
            == DEFAULTS["calibration"]["practical_floor"])


# -- reports ----------------------------------------------------------------

@pytest.fixture(scope="module")
def report():
    frame = training_set(n=2000).drop(columns=["default"])
    detector = DriftDetector(capture(frame))
    batch = production_batch("harmful_covariate_drift", n=1000)
    return detector.detect(batch.drop(columns=["default"]))


def test_markdown_leads_with_the_verdict(report):
    markdown = to_markdown(report)
    assert markdown.splitlines()[2].startswith("**HIGH**")


def test_markdown_names_the_drifted_features(report):
    markdown = to_markdown(report)
    assert "debt_ratio" in markdown


def test_markdown_states_the_multiple_testing_correction(report):
    assert "False-discovery control" in to_markdown(report)


def test_html_is_self_contained(tmp_path, report):
    """A dashboard that needs npm install to look at is a dashboard nobody
    looks at. No CDN, no external stylesheet, no fetch."""
    path = tmp_path / "report.html"
    to_html(report, path)
    text = path.read_text(encoding="utf-8")

    assert text.startswith("<!doctype html>")
    assert "http://" not in text
    assert "https://" not in text
    assert "<script" not in text


def test_html_escapes_feature_names(tmp_path):
    """Feature names come from a CSV header, which is user input."""
    import pandas as pd
    frame = pd.DataFrame({"<img src=x onerror=alert(1)>": range(200)})
    detector = DriftDetector(capture(frame))
    report = detector.detect(pd.DataFrame({"<img src=x onerror=alert(1)>": range(200)}))

    path = tmp_path / "report.html"
    to_html(report, path)
    text = path.read_text(encoding="utf-8")
    assert "<img src=x" not in text
    assert "&lt;img" in text


def test_json_round_trips(tmp_path, report):
    path = tmp_path / "report.json"
    to_json(report, path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["severity"] == report.severity
    assert len(payload["features"]) == len(report.features)


def test_json_uses_lf_line_endings(tmp_path, report):
    """These get committed as a drift history, and `git log` becomes the time
    series. A line-ending diff would bury the diff that matters."""
    path = tmp_path / "report.json"
    to_json(report, path)
    assert b"\r\n" not in path.read_bytes()


# -- the landing page -------------------------------------------------------

def test_the_index_links_every_scenario(tmp_path):
    from monitor.report.index import write_index

    entries = [
        {"scenario": "stable", "input_drift": "none", "prediction_drift": "none",
         "auc_delta": "+0.017", "accuracy_delta": "+0.005",
         "monitor_was": "correctly quiet"},
        {"scenario": "concept_drift", "input_drift": "none",
         "prediction_drift": "none", "auc_delta": "-0.403",
         "accuracy_delta": "-0.141", "monitor_was": "MISSED IT"},
    ]
    path = tmp_path / "index.html"
    write_index(entries, path, extra_links=[("Source", "https://example.com")])

    text = path.read_text(encoding="utf-8")
    assert 'href="report_stable.html"' in text
    assert 'href="report_concept_drift.html"' in text
    assert "MISSED IT" in text
    assert "https://example.com" in text


def test_the_index_escapes_scenario_names(tmp_path):
    from monitor.report.index import write_index

    path = tmp_path / "index.html"
    write_index([{"scenario": "<script>alert(1)</script>", "input_drift": "none",
                  "monitor_was": "correctly quiet"}], path)
    text = path.read_text(encoding="utf-8")
    assert "<script>alert(1)</script>" not in text
    assert "&lt;script&gt;" in text

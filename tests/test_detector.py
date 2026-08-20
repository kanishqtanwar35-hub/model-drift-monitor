import numpy as np
import pandas as pd
import pytest

from monitor.data import production_batch, training_set
from monitor.detect.detector import DriftDetector, DriftReport, FeatureDrift
from monitor.stats.reference import capture


@pytest.fixture(scope="module")
def frame():
    return training_set(n=3000).drop(columns=["default"])


@pytest.fixture(scope="module")
def reference(frame):
    return capture(frame)


@pytest.fixture
def detector(reference):
    return DriftDetector(reference)


def batch(scenario="stable", n=1500, **kwargs):
    return production_batch(scenario, n=n, **kwargs).drop(columns=["default"])


# -- the quiet case ---------------------------------------------------------

def test_an_undrifted_batch_is_quiet(detector):
    report = detector.detect(batch("stable"))
    assert report.severity in {"none", "low"}
    assert report.exit_code == 0


def test_every_feature_gets_a_verdict(detector, reference):
    report = detector.detect(batch("stable"))
    assert set(report.features) == set(reference.features)


# -- the loud cases ---------------------------------------------------------

def test_a_severe_shift_is_flagged(detector):
    report = detector.detect(batch("harmful_covariate_drift"))
    assert report.severity == "high"
    assert report.exit_code == 2
    assert "debt_ratio" in {d.name for d in report.drifted}


def test_the_shifted_feature_ranks_above_the_others(detector):
    report = detector.detect(batch("harmless_covariate_drift"))
    assert report.drifted[0].name == "noise"


def test_severity_is_the_maximum_not_the_average(detector):
    """One critical feature drifting is a critical situation regardless of how
    calm the other twenty-nine are. Averaging is how that gets hidden."""
    report = DriftReport(features={
        "a": FeatureDrift("a", "numeric", severity="none"),
        "b": FeatureDrift("b", "numeric", severity="none"),
        "c": FeatureDrift("c", "numeric", severity="high"),
    })
    assert report.severity == "high"


def test_exit_codes_are_ordered(detector):
    quiet = detector.detect(batch("stable")).exit_code
    loud = detector.detect(batch("harmful_covariate_drift")).exit_code
    assert quiet < loud


# -- schema -----------------------------------------------------------------

def test_a_missing_column_is_high_severity(detector):
    """Schema drift outranks distribution drift: a feature that has disappeared
    is not a feature that moved."""
    report = detector.detect(batch("stable").drop(columns=["credit_score"]))
    assert report.severity == "high"
    assert report.features["credit_score"].severity == "high"
    assert "credit_score" in report.metadata["missing_columns"]


def test_an_unexpected_column_is_reported_but_not_fatal(detector):
    frame = batch("stable")
    frame["surprise"] = 1.0
    report = detector.detect(frame)
    assert "surprise" in report.metadata["unexpected_columns"]


def test_a_new_category_carrying_real_mass_is_high(detector):
    report = detector.detect(batch("new_category"))
    assert report.features["channel"].severity == "high"
    assert "partner_api" in report.features["channel"].new_categories


def test_a_single_rare_value_is_not_a_schema_break(detector):
    """Found the hard way: a Poisson count column infers as categorical, and one
    observation of a value the training set happened not to contain raised a
    critical alert. One row in two thousand is a tail draw, not a schema break,
    and a monitor that cannot tell the difference gets muted in a week."""
    frame = batch("stable")
    frame.loc[frame.index[0], "channel"] = "brand_new"

    drift = detector.detect(frame).features["channel"]
    assert drift.new_categories == []
    assert drift.severity != "high"
    assert any("mass threshold" in note for note in drift.notes)


def test_the_mass_threshold_is_configurable(reference):
    frame = batch("stable")
    frame.loc[frame.index[:2], "channel"] = "brand_new"

    strict = DriftDetector(reference, new_category_mass=0.0)
    assert strict.detect(frame).features["channel"].severity == "high"


# -- range ------------------------------------------------------------------

def test_values_outside_the_training_range_are_called_out(detector):
    """The binned measures see these only as mass in an end bin, which
    understates how serious they are: the model has genuinely never seen this
    input, and trees clamp it while linear models extrapolate."""
    frame = batch("stable")
    frame.loc[frame.index[:200], "credit_score"] = 2000.0

    drift = detector.detect(frame).features["credit_score"]
    assert drift.out_of_range_fraction > 0.1
    assert any("outside the training range" in note for note in drift.notes)


# -- false discovery control -----------------------------------------------

def test_a_large_effect_that_fails_correction_is_downgraded_not_dropped(reference):
    """Losing it entirely would hide slow drift that has not reached
    significance; keeping it at full severity would page someone about noise."""
    detector = DriftDetector(reference, alpha=1e-12)
    report = detector.detect(batch("gradual", intensity=0.4))

    downgraded = [f for f in report.features.values()
                  if any("false-discovery" in note for note in f.notes)]
    for feature in downgraded:
        assert feature.severity in {"low", "medium"}


def test_correction_runs_across_every_feature(detector, reference):
    report = detector.detect(batch("stable"))
    assert all(isinstance(f.significant, bool) for f in report.features.values())


def test_a_stricter_alpha_flags_no_more_features(reference):
    loose = DriftDetector(reference, alpha=0.10).detect(batch("gradual", intensity=0.5))
    strict = DriftDetector(reference, alpha=0.001).detect(batch("gradual", intensity=0.5))
    loose_significant = sum(f.significant for f in loose.features.values())
    strict_significant = sum(f.significant for f in strict.features.values())
    assert strict_significant <= loose_significant


# -- importance -------------------------------------------------------------

def test_importance_escalates_severity(reference):
    """Drift in the model's most important feature matters more than the same
    drift in one it barely uses."""
    frame = batch("gradual", intensity=1.2)

    plain = DriftDetector(reference).detect(frame)
    weighted = DriftDetector(reference,
                             importance={"credit_score": 0.5}).detect(frame)

    plain_rank = plain.features["credit_score"].severity_rank
    weighted_rank = weighted.features["credit_score"].severity_rank
    assert weighted_rank >= plain_rank


# -- prediction drift -------------------------------------------------------

def test_prediction_drift_is_computed_when_predictions_are_supplied(detector):
    rng = np.random.default_rng(0)
    reference_predictions = pd.Series(rng.beta(2, 8, size=3000))
    current = pd.Series(rng.beta(2, 8, size=1500))

    report = detector.detect(batch("stable"),
                             predictions=current,
                             reference_predictions=reference_predictions)
    assert report.prediction_drift is not None
    assert report.prediction_drift.severity in {"none", "low"}


def test_a_shifted_prediction_distribution_is_detected(detector):
    rng = np.random.default_rng(0)
    reference_predictions = pd.Series(rng.beta(2, 8, size=3000))
    current = pd.Series(rng.beta(8, 2, size=1500))

    report = detector.detect(batch("stable"),
                             predictions=current,
                             reference_predictions=reference_predictions)
    assert report.prediction_drift.severity == "high"
    assert report.severity == "high"


# -- small batches ----------------------------------------------------------

def test_a_tiny_batch_is_flagged_as_provisional(detector):
    report = detector.detect(batch("stable", n=40))
    assert "warning" in report.metadata
    assert "sampling noise" in report.metadata["warning"]


# -- serialisation ----------------------------------------------------------

def test_the_report_serialises(detector):
    payload = detector.detect(batch("stable")).to_dict()
    assert payload["severity"] in {"none", "low", "medium", "high"}
    assert payload["feature_count"] == len(payload["features"])

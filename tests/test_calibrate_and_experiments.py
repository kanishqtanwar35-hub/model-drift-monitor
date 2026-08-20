"""The claims in the README, as assertions.

Every headline number this project makes is re-derived here, so the README
cannot quietly go stale while the code changes underneath it. These are slower
than the unit tests because they train a model; that is the price of the claims
being checked rather than asserted.
"""

import numpy as np
import pytest

from monitor.data import training_set
from monitor.detect.calibrate import (
    PRACTICAL_FLOOR,
    calibrate,
    null_distribution,
    sensitivity_table,
)
from monitor.stats.reference import capture
from monitor.stats.tests import quantile_edges


@pytest.fixture(scope="module")
def reference():
    return capture(training_set(n=4000).drop(columns=["default"]))


# -- the null distribution --------------------------------------------------

def test_the_null_distribution_of_psi_is_not_zero():
    """Two samples of the same distribution do not give PSI = 0. Everything
    else in this module follows from that."""
    rng = np.random.default_rng(0)
    values = rng.normal(size=20000)
    null = null_distribution(values, quantile_edges(values), batch_size=500,
                             iterations=100, random_state=1)
    assert min(null.psi) > 0
    assert null.percentile("psi", 50) > 0.005


def test_smaller_batches_produce_larger_psi_under_the_null():
    """The core claim: PSI depends on batch size, so a fixed threshold is a
    different test at every batch size."""
    rng = np.random.default_rng(0)
    values = rng.normal(size=40000)
    edges = quantile_edges(values)

    small = null_distribution(values, edges, batch_size=200, iterations=120,
                              random_state=1).percentile("psi", 99)
    large = null_distribution(values, edges, batch_size=5000, iterations=120,
                              random_state=1).percentile("psi", 99)

    assert small > large * 5, (
        f"p99 PSI at batch 200 is {small:.4f} and at batch 5000 is {large:.4f}; "
        f"a fixed threshold cannot be right for both"
    )


def test_more_bins_produce_larger_psi_under_the_null():
    rng = np.random.default_rng(0)
    values = rng.normal(size=40000)

    coarse = null_distribution(values, quantile_edges(values, bins=5),
                               batch_size=500, iterations=120,
                               random_state=1).percentile("psi", 99)
    fine = null_distribution(values, quantile_edges(values, bins=40),
                             batch_size=500, iterations=120,
                             random_state=1).percentile("psi", 99)
    assert fine > coarse


def test_the_folklore_threshold_fires_on_data_that_did_not_move(reference):
    """The empirical version of the argument: on small batches, a fixed PSI
    threshold of 0.10 flags batches drawn from the reference itself."""
    table = sensitivity_table(reference, batch_sizes=(100, 5000), iterations=100)
    small = table[table.batch_size == 100].iloc[0]
    large = table[table.batch_size == 5000].iloc[0]

    assert small.folklore_0_10_fires > large.folklore_0_10_fires
    assert small.psi_p99 > large.psi_p99 * 5


def test_the_null_distribution_is_reproducible():
    rng = np.random.default_rng(0)
    values = rng.normal(size=5000)
    edges = quantile_edges(values)
    a = null_distribution(values, edges, 500, iterations=30, random_state=42)
    b = null_distribution(values, edges, 500, iterations=30, random_state=42)
    assert a.psi == b.psi


# -- calibration ------------------------------------------------------------

def test_thresholds_are_ordered(reference):
    thresholds = calibrate(reference, batch_size=1000, iterations=60)
    for measure in ["psi", "jensen_shannon"]:
        levels = thresholds[measure]
        assert levels["low"] <= levels["medium"] <= levels["high"]


def test_thresholds_respect_the_practical_floor(reference):
    """Without the floor, the measured 99.9th percentile on a large reference is
    tiny and every real shift trips 'high' — statistically correct and
    operationally useless."""
    thresholds = calibrate(reference, batch_size=2000, iterations=60)
    for measure, floors in PRACTICAL_FLOOR.items():
        for level, floor in floors.items():
            assert thresholds[measure][level] >= floor


def test_a_measured_percentile_above_the_floor_wins(reference):
    """On tiny batches the noise floor exceeds the practical floor, and then the
    measurement is what should govern."""
    thresholds = calibrate(reference, batch_size=60, iterations=120,
                           floors={"psi": {"low": 0.0, "medium": 0.0, "high": 0.0},
                                   "jensen_shannon": {"low": 0.0, "medium": 0.0,
                                                      "high": 0.0}})
    assert thresholds["psi"]["high"] > 0.05


def test_calibration_needs_something_to_calibrate_on():
    import pandas as pd
    categorical_only = capture(pd.DataFrame({"x": ["a", "b"] * 100}))
    with pytest.raises(ValueError, match="no numeric features"):
        calibrate(categorical_only, batch_size=100)


# -- the experiments --------------------------------------------------------

@pytest.fixture(scope="module")
def decay():
    from monitor.experiments import drift_vs_decay
    return drift_vs_decay(batch_rows=1500, train_rows=6000)


def test_a_stable_batch_produces_no_alarm(decay):
    row = decay[decay.scenario == "stable"].iloc[0]
    assert row.input_drift in {"none", "low"}
    assert row.monitor_was == "correctly quiet"


def test_severe_drift_in_an_unused_feature_is_a_false_alarm(decay):
    """Headline claim 1. Every distance measure screams and the model does not
    care, because `noise` does not appear in P(y|x) at all."""
    row = decay[decay.scenario == "harmless_covariate_drift"].iloc[0]
    assert row.input_drift == "high"
    assert row.accuracy_delta > -0.02
    assert row.monitor_was == "FALSE ALARM"


def test_concept_drift_is_invisible_to_input_monitoring(decay):
    """Headline claim 2, and the more important one. The inputs are untouched,
    so no input-distribution measure can see anything — while the model's
    ranking inverts."""
    row = decay[decay.scenario == "concept_drift"].iloc[0]
    assert row.input_drift in {"none", "low"}
    assert row.auc_delta < -0.15
    assert row.monitor_was == "MISSED IT"


def test_drift_in_an_important_feature_is_caught(decay):
    row = decay[decay.scenario == "harmful_covariate_drift"].iloc[0]
    assert row.input_drift == "high"
    assert row.monitor_was == "correct alarm"


def test_covariate_shift_can_break_accuracy_while_auc_holds(decay):
    """AUC measures ranking; accuracy measures the deployed decision at a fixed
    threshold. Judging harm on AUC alone would score this correct alarm as a
    false one."""
    row = decay[decay.scenario == "harmful_covariate_drift"].iloc[0]
    assert row.auc_delta > -0.05
    assert row.accuracy_delta < -0.05


def test_prediction_drift_separates_harmful_from_harmless(decay):
    """The label-free signal earns its place: it responds far less to the drift
    that does not matter than to the drift that does.

    Asserted as an ORDERING rather than as fixed levels, and that is not a
    weakening to make the test pass - it is the claim that is actually true.
    An earlier version asserted `harmless == none`, which held locally on
    scikit-learn 1.4 / numpy 1.26 and failed in CI on 1.7 / numpy 2.x with
    `medium`. Both runs are correct: the model puts about 2% of its importance
    on `noise`, so a three-sigma shift in it does perturb the output
    distribution a little, and exactly how much depends on the fitted trees.

    Prediction drift is a much better filter than input drift, not a perfect
    one. A test that pinned it to a level would have been asserting a property
    of one library version.
    """
    rank = {"none": 0, "low": 1, "medium": 2, "high": 3}
    harmless = decay[decay.scenario == "harmless_covariate_drift"].iloc[0]
    harmful = decay[decay.scenario == "harmful_covariate_drift"].iloc[0]
    stable = decay[decay.scenario == "stable"].iloc[0]

    assert rank[stable.prediction_drift] <= rank[harmless.prediction_drift]
    assert rank[harmless.prediction_drift] < rank[harmful.prediction_drift]
    assert harmful.prediction_drift == "high"


@pytest.fixture(scope="module")
def frog():
    from monitor.experiments import boiling_frog
    return boiling_frog(days=30, batch_rows=1500, train_rows=6000)


def test_the_frozen_reference_detects_gradual_drift(frog):
    alerted = frog[frog.frozen_reference.isin(["medium", "high"])]
    assert len(alerted) > 0
    assert alerted.day.min() <= frog.day.max() // 2


def test_the_sliding_reference_is_nearly_blind(frog):
    """Headline claim 3, stated precisely.

    Comparing today against yesterday is the design people reach for, and it
    barely sees a shift that arrives slowly: adjacent days are nearly identical
    however far the population has travelled.

    The claim is comparative rather than absolute, because the absolute version
    is false and it is worth being exact about why. Whether the sliding window
    catches anything depends on the step size — halve the number of days and
    each daily increment doubles, and it starts firing. A sliding reference does
    not fail to detect drift; it fails to detect drift that arrives more slowly
    than its window. Since you cannot know in advance how fast drift will
    arrive, that is not a property to rely on.
    """
    frozen = frog[frog.frozen_reference.isin(["medium", "high"])]
    sliding = frog[frog.sliding_reference.isin(["medium", "high"])]

    assert len(sliding) * 3 < len(frozen), (
        f"sliding alerted on {len(sliding)} days and frozen on {len(frozen)}; "
        f"the gap the README describes has closed"
    )

    # And it is quiet exactly when it matters least useful: in the final third,
    # where the model is furthest from its training distribution.
    tail = frog.tail(len(frog) // 3)
    quiet = (~tail.sliding_reference.isin(["medium", "high"])).mean()
    assert quiet > 0.7


def test_the_model_really_does_decay_over_the_period(frog):
    """Without this the previous test is vacuous — a monitor that stays quiet
    while nothing happens is correct, not blind."""
    assert frog.accuracy_delta.iloc[-1] < frog.accuracy_delta.iloc[0] - 0.04


def test_frozen_severity_rises_with_the_drift(frog):
    rank = {"none": 0, "low": 1, "medium": 2, "high": 3}
    first = frog.frozen_reference.head(5).map(rank).mean()
    last = frog.frozen_reference.tail(5).map(rank).mean()
    assert last > first

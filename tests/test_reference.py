import numpy as np
import pandas as pd
import pytest

from monitor.data import training_set
from monitor.stats.reference import (
    MAX_CATEGORIES,
    MIN_REFERENCE_ROWS,
    ReferenceProfile,
    capture,
    infer_kind,
)


@pytest.fixture(scope="module")
def frame():
    return training_set(n=2000).drop(columns=["default"])


@pytest.fixture(scope="module")
def reference(frame):
    return capture(frame, metadata={"source": "test"})


# -- kind inference ---------------------------------------------------------

def test_continuous_columns_are_numeric(frame):
    assert infer_kind(frame["income"]) == "numeric"
    assert infer_kind(frame["credit_score"]) == "numeric"


def test_strings_are_categorical(frame):
    assert infer_kind(frame["region"]) == "categorical"


def test_small_integer_codes_are_categorical():
    """A 0/1/2 status column is a code, not a measurement. Quantile-binning it
    produces degenerate bins and a PSI that swings wildly on small count
    changes."""
    series = pd.Series([0, 1, 2, 1, 0] * 100)
    assert infer_kind(series) == "categorical"


def test_booleans_are_categorical():
    assert infer_kind(pd.Series([True, False] * 100)) == "categorical"


# -- capture ----------------------------------------------------------------

def test_every_column_is_profiled(frame, reference):
    assert set(reference.features) == set(frame.columns)


def test_too_few_rows_are_rejected():
    """A reference from a handful of rows is worse than none: the alerts it
    produces look authoritative and are sampling noise."""
    with pytest.raises(ValueError, match="too few"):
        capture(pd.DataFrame({"x": range(MIN_REFERENCE_ROWS - 1)}))


def test_numeric_profile_carries_the_pieces_the_detector_needs(reference):
    profile = reference.features["income"]
    assert profile.kind == "numeric"
    assert len(profile.edges) == len(profile.fractions) + 1
    assert sum(profile.fractions) == pytest.approx(1.0)
    assert profile.minimum < profile.mean < profile.maximum
    assert profile.sample, "KS and Wasserstein need retained samples"


def test_the_retained_sample_is_capped():
    frame = pd.DataFrame({"x": np.random.default_rng(0).normal(size=30000)})
    profile = capture(frame, sample_size=5000).features["x"]
    # A reference that carries the whole training set is a data-governance
    # problem wearing a monitoring hat.
    assert len(profile.sample) == 5000


def test_categorical_profile_orders_by_frequency(reference):
    profile = reference.features["channel"]
    fractions = profile.category_fractions[:-1]      # trailing bin is "unseen"
    assert fractions == sorted(fractions, reverse=True)


def test_high_cardinality_categoricals_are_truncated():
    frame = pd.DataFrame({"user_id": [f"u{i}" for i in range(1000)]})
    profile = capture(frame).features["user_id"]
    # One-hot comparing 10,000 user IDs produces a chi-square with no meaning.
    assert len(profile.categories) <= MAX_CATEGORIES


def test_missingness_is_recorded():
    frame = pd.DataFrame({"x": [1.0, np.nan] * 100})
    assert capture(frame).features["x"].missing_fraction == pytest.approx(0.5)


# -- persistence ------------------------------------------------------------

def test_round_trips_through_json(tmp_path, reference):
    path = tmp_path / "reference.json"
    reference.save(path)
    loaded = ReferenceProfile.load(path)

    assert set(loaded.features) == set(reference.features)
    assert loaded.rows == reference.rows
    assert loaded.metadata == reference.metadata
    for name in reference.features:
        original, copy = reference.features[name], loaded.features[name]
        assert original.kind == copy.kind
        if original.kind == "numeric":
            assert original.edges == copy.edges
            assert original.fractions == copy.fractions


def test_saving_twice_produces_identical_bytes(tmp_path, reference):
    """A reference that changes byte for byte on every save makes its own git
    history unreadable, and committing it next to the model is the point."""
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    reference.save(a)
    reference.save(b)
    assert a.read_bytes() == b.read_bytes()


def test_capture_is_deterministic(frame):
    one = capture(frame, random_state=0)
    two = capture(frame, random_state=0)
    assert one.features["income"].sample == two.features["income"].sample


def test_the_file_uses_lf_line_endings(tmp_path, reference):
    path = tmp_path / "reference.json"
    reference.save(path)
    assert b"\r\n" not in path.read_bytes()

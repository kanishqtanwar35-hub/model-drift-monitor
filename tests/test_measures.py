import math

import numpy as np
import pytest

from monitor.stats.tests import (
    EPSILON,
    benjamini_hochberg,
    category_fractions,
    chi_square_test,
    histogram,
    jensen_shannon_distance,
    ks_test,
    psi,
    quantile_edges,
    wasserstein,
)


@pytest.fixture
def rng():
    return np.random.default_rng(7)


# -- binning ----------------------------------------------------------------

def test_quantile_edges_produce_the_requested_number_of_bins(rng):
    edges = quantile_edges(rng.normal(size=5000), bins=10)
    assert len(edges) - 1 == 10


def test_quantile_bins_carry_roughly_equal_reference_mass(rng):
    """Equal-width bins on a skewed feature put almost all the reference mass in
    one bin, and PSI computed over that binning cannot see anything happening
    inside it."""
    values = rng.lognormal(mean=10, sigma=1.0, size=20000)
    fractions = histogram(values, quantile_edges(values, bins=10))
    assert fractions.min() > 0.05
    assert fractions.max() < 0.15


def test_the_outer_edges_are_open(rng):
    """Values beyond anything in the reference must still land in a bin.
    Clipping them into the end bins instead hides the most important drift there
    is: inputs the model has never seen."""
    values = rng.normal(size=1000)
    edges = quantile_edges(values, bins=5)
    assert edges[0] == -np.inf
    assert edges[-1] == np.inf
    assert math.isclose(histogram(np.array([1e9, -1e9]), edges).sum(), 1.0)


def test_a_constant_feature_does_not_crash():
    edges = quantile_edges(np.full(500, 3.0), bins=10)
    assert len(edges) >= 2
    assert math.isclose(histogram(np.full(10, 3.0), edges).sum(), 1.0)


def test_empty_reference_is_rejected():
    with pytest.raises(ValueError):
        quantile_edges(np.array([np.nan, np.inf]))


def test_histogram_of_nothing_is_all_zeros():
    edges = np.array([-np.inf, 0.0, np.inf])
    assert histogram(np.array([]), edges).tolist() == [0.0, 0.0]


# -- PSI --------------------------------------------------------------------

def test_psi_of_a_histogram_against_itself_is_zero(rng):
    values = rng.normal(size=5000)
    edges = quantile_edges(values)
    fractions = histogram(values, edges)
    assert psi(fractions, fractions) == pytest.approx(0.0, abs=1e-12)


def test_psi_is_symmetric(rng):
    edges = quantile_edges(rng.normal(size=5000))
    a = histogram(rng.normal(size=2000), edges)
    b = histogram(rng.normal(loc=0.6, size=2000), edges)
    assert psi(a, b) == pytest.approx(psi(b, a))


def test_psi_grows_with_the_size_of_the_shift(rng):
    reference = rng.normal(size=20000)
    edges = quantile_edges(reference)
    reference_fractions = histogram(reference, edges)

    values = [psi(reference_fractions, histogram(rng.normal(loc=shift, size=20000), edges))
              for shift in [0.0, 0.25, 0.5, 1.0, 2.0]]
    assert values == sorted(values)


def test_psi_is_finite_when_a_bin_empties(rng):
    """Without the epsilon this is infinite, and infinity is not a monitoring
    signal — it says 'different' and nothing about how much."""
    edges = quantile_edges(rng.normal(size=5000), bins=5)
    reference = histogram(rng.normal(size=5000), edges)
    current = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    value = psi(reference, current)
    assert np.isfinite(value)
    assert value > 1.0


def test_psi_rejects_mismatched_bin_counts():
    with pytest.raises(ValueError):
        psi(np.array([0.5, 0.5]), np.array([0.3, 0.3, 0.4]))


def test_psi_is_not_zero_between_two_samples_of_the_same_distribution(rng):
    """The fact the folklore thresholds ignore. PSI is a sample statistic with
    its own sampling distribution, and comparing it to a fixed number without
    knowing that distribution is how monitors produce false alarms."""
    population = rng.normal(size=50000)
    edges = quantile_edges(population)
    reference = histogram(population, edges)

    values = [psi(reference, histogram(rng.choice(population, 200), edges))
              for _ in range(50)]
    assert min(values) > 0.0
    assert np.median(values) > 0.01


# -- Jensen-Shannon ---------------------------------------------------------

def test_js_is_zero_for_identical_distributions():
    fractions = np.array([0.2, 0.3, 0.5])
    assert jensen_shannon_distance(fractions, fractions) == pytest.approx(0.0, abs=1e-9)


def test_js_is_bounded_at_one():
    """Boundedness is what makes JS comparable across features. PSI is not."""
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([0.0, 0.0, 1.0])
    value = jensen_shannon_distance(a, b)
    assert 0.99 <= value <= 1.0


def test_js_is_symmetric():
    a = np.array([0.7, 0.2, 0.1])
    b = np.array([0.1, 0.4, 0.5])
    assert jensen_shannon_distance(a, b) == pytest.approx(jensen_shannon_distance(b, a))


def test_js_never_returns_nan_from_floating_point_noise(rng):
    """Floating point can drive the divergence a hair below zero, and sqrt of
    that is nan — which compares False against every threshold and silently
    disables the check for that feature."""
    for _ in range(200):
        fractions = rng.dirichlet(np.ones(10))
        assert not math.isnan(jensen_shannon_distance(fractions, fractions))


def test_js_handles_unnormalised_input():
    assert jensen_shannon_distance(np.array([2.0, 2.0]),
                                   np.array([1.0, 1.0])) == pytest.approx(0.0, abs=1e-9)


# -- KS and Wasserstein -----------------------------------------------------

def test_ks_does_not_reject_two_samples_of_the_same_distribution(rng):
    result = ks_test(rng.normal(size=2000), rng.normal(size=2000))
    assert result.p_value > 0.01


def test_ks_rejects_a_shifted_distribution(rng):
    result = ks_test(rng.normal(size=2000), rng.normal(loc=0.5, size=2000))
    assert result.p_value < 1e-6


def test_ks_reports_no_p_value_when_there_is_no_data():
    assert ks_test([], [1.0, 2.0]).p_value is None


def test_wasserstein_is_in_the_features_own_units(rng):
    """The only measure a domain expert can read directly: shifting everything
    by 5 gives a distance of 5."""
    values = rng.normal(size=20000)
    assert wasserstein(values, values + 5.0) == pytest.approx(5.0, abs=0.1)


# -- categorical ------------------------------------------------------------

def test_category_fractions_sum_to_one():
    fractions = category_fractions(["a", "b", "a", "c"], ["a", "b"])
    assert fractions.sum() == pytest.approx(1.0)


def test_unseen_categories_get_their_own_bin():
    """A brand new category is drift of the most actionable kind — the encoder
    has probably never seen it either — and folding it into the others hides
    it."""
    fractions = category_fractions(["a", "zzz", "zzz"], ["a", "b"])
    assert fractions[-1] == pytest.approx(2 / 3)


def test_chi_square_does_not_reject_a_matching_distribution():
    reference = np.array([0.5, 0.3, 0.2])
    result = chi_square_test(reference, reference, current_n=1000)
    assert result.p_value > 0.99


def test_chi_square_rejects_a_shifted_distribution():
    result = chi_square_test(np.array([0.5, 0.3, 0.2]),
                             np.array([0.2, 0.3, 0.5]), current_n=1000)
    assert result.p_value < 1e-6


def test_chi_square_pools_rare_categories():
    """Below an expected count of about five the test is unreliable, and it
    fails in the wrong direction — enormous statistics from tiny absolute
    differences in rare categories."""
    reference = np.array([0.6, 0.39, 0.01])
    result = chi_square_test(reference, reference, current_n=100)
    assert "pooled" in result.detail


def test_chi_square_gives_up_rather_than_returning_nonsense():
    result = chi_square_test(np.array([0.98, 0.01, 0.01]),
                             np.array([0.98, 0.01, 0.01]), current_n=20)
    assert result.p_value is None
    assert "expected count" in result.detail


def test_chi_square_does_not_divide_by_zero_on_an_empty_pooled_tail():
    """Appending a zero-expectation pooled cell returns nan rather than raising,
    and nan compares False against every threshold — silently disabling the test
    for that feature."""
    result = chi_square_test(np.array([0.5, 0.5, 0.0]),
                             np.array([0.5, 0.5, 0.0]), current_n=1000)
    assert result.p_value is not None
    assert not math.isnan(result.p_value)


# -- multiple testing -------------------------------------------------------

def test_bh_rejects_nothing_when_nothing_is_significant():
    p_values = {f"f{i}": 0.5 for i in range(20)}
    assert not any(benjamini_hochberg(p_values).values())


def test_bh_rejects_an_obviously_significant_feature():
    p_values = {f"f{i}": 0.6 for i in range(20)}
    p_values["real"] = 1e-9
    assert benjamini_hochberg(p_values)["real"]


def test_bh_is_stricter_than_an_uncorrected_test():
    """The point of the whole exercise. 30 features at alpha=0.05 with no drift
    produces about 1.5 'significant' results per run; a daily monitor therefore
    raises roughly ten false alarms a fortnight, and then someone mutes it."""
    rng = np.random.default_rng(0)
    p_values = {f"f{i}": float(p) for i, p in enumerate(rng.uniform(size=30))}

    uncorrected = sum(1 for p in p_values.values() if p < 0.05)
    corrected = sum(benjamini_hochberg(p_values, alpha=0.05).values())

    assert uncorrected >= 1
    assert corrected <= uncorrected


def test_bh_uses_the_step_up_procedure():
    """The classic misimplementation rejects only the p-values that individually
    clear their own rank threshold. The step-up procedure finds the LARGEST k
    that qualifies and rejects the whole prefix, which rejects strictly more.

    Here p_(3) = 0.030 clears 3/4 * 0.05 = 0.0375 while p_(2) = 0.020 does not
    clear 2/4 * 0.05 = 0.025 — so a naive loop would reject two and the correct
    procedure rejects three.
    """
    p_values = {"a": 0.001, "b": 0.020, "c": 0.030, "d": 0.900}
    rejected = benjamini_hochberg(p_values, alpha=0.05)
    assert rejected == {"a": True, "b": True, "c": True, "d": False}


def test_bh_ignores_features_with_no_p_value():
    rejected = benjamini_hochberg({"a": 1e-9, "b": None, "c": float("nan")})
    assert rejected["a"] is True
    assert rejected["b"] is False
    assert rejected["c"] is False


def test_bh_on_an_empty_input():
    assert benjamini_hochberg({}) == {}


def test_a_smaller_alpha_rejects_no_more():
    p_values = {f"f{i}": 0.001 * (i + 1) for i in range(20)}
    strict = sum(benjamini_hochberg(p_values, alpha=0.01).values())
    loose = sum(benjamini_hochberg(p_values, alpha=0.10).values())
    assert strict <= loose


def test_epsilon_is_small_enough_not_to_mask_real_drift():
    """Too large and it masks drift; too small and one empty bin dominates the
    sum. Roughly 'one observation in a million'."""
    assert 1e-9 <= EPSILON <= 1e-4

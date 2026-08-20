"""Distribution distance measures, and the honest version of what each means.

Five measures, because no single one answers the question "has this feature
changed in a way I should care about". They disagree, and the disagreements are
informative:

  **PSI** — the industry standard in credit scoring, and the most misused
  number in monitoring. Its famous thresholds (0.1 "moderate", 0.25
  "significant") come from a specific domain with specific sample sizes and are
  quoted everywhere as if they were universal. They are not: PSI depends on
  bin count and sample size, and on small samples it reports "significant
  drift" between two draws from the *same* distribution. See
  `monitor.detect.calibrate`, which measures that instead of assuming it away.

  **KS** — a proper statistical test with a p-value, so multiple-testing
  correction applies. Sensitive to any difference in distribution shape, which
  cuts both ways: on large samples it flags differences too small to matter.

  **Chi-square** — the categorical counterpart to KS.

  **Jensen-Shannon distance** — bounded in [0, 1], symmetric, and a true metric.
  The one to reach for when you want to compare drift magnitude *between*
  features, because PSI values are not comparable across features with
  different binning.

  **Wasserstein** — measures how far mass moved, in the feature's own units. The
  only one whose value a domain expert can interpret directly: "the average
  transaction moved 12 dollars" means something.

Nothing here imports the rest of the project, so every function is testable in
isolation and reusable outside it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
from scipy import stats

#: Added to zero bins before taking a log. PSI and KL divergence are both
#: infinite when a bin is empty on one side, and infinity is not a useful
#: monitoring signal — it says "something is different" and nothing about how
#: much. The value matters: too large and it masks real drift, too small and an
#: empty bin dominates the sum. 1e-6 is roughly "one observation in a million".
EPSILON = 1e-6


@dataclass
class TestResult:
    name: str
    statistic: float
    p_value: Optional[float] = None
    detail: str = ""

    @property
    def has_p_value(self) -> bool:
        return self.p_value is not None


# ---------------------------------------------------------------------------
# Binning
# ---------------------------------------------------------------------------

def quantile_edges(reference: Sequence[float], bins: int = 10) -> np.ndarray:
    """Bin edges from the reference quantiles.

    Quantile binning, not equal-width. Equal-width bins on a skewed feature —
    income, transaction value, latency — put 95% of the reference mass in one
    bin, and PSI computed over that binning cannot see anything happening
    inside it. Quantile bins carry equal reference mass by construction, so
    every bin has the resolution to detect a change.

    The edges are computed **once, from the reference**, and frozen. Rebinning
    on each new batch would compare the new data against itself and report no
    drift ever.
    """
    reference = np.asarray(reference, dtype=float)
    reference = reference[np.isfinite(reference)]
    if reference.size == 0:
        raise ValueError("reference has no finite values")

    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if edges.size < 2:
        # A constant feature. One bin, and the outer edges pushed apart so
        # np.histogram does not reject a zero-width range.
        value = float(edges[0])
        span = abs(value) * 1e-6 or 1e-6
        edges = np.array([value - span, value + span])

    # Open the outer edges so values beyond the reference range still land in a
    # bin. Clipping them into the end bins instead would silently hide the most
    # important drift there is: values the model has never seen.
    edges[0] = -np.inf
    edges[-1] = np.inf
    return edges


def histogram(values: Sequence[float], edges: np.ndarray) -> np.ndarray:
    """Fraction of `values` in each bin defined by `edges`."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    counts, _ = np.histogram(values, bins=edges)
    total = counts.sum()
    if total == 0:
        return np.zeros(len(edges) - 1)
    return counts / total


# ---------------------------------------------------------------------------
# Numeric measures
# ---------------------------------------------------------------------------

def psi(reference_fractions: np.ndarray, current_fractions: np.ndarray) -> float:
    """Population Stability Index.

        PSI = sum (current - reference) * ln(current / reference)

    Symmetric in the sense that swapping the arguments gives the same value,
    unbounded above, and — the part people forget — **not zero for two samples
    of the same distribution.** It is a sample statistic with its own sampling
    distribution, and comparing it to a fixed threshold without knowing that
    distribution is how monitoring produces false alarms.
    """
    reference_fractions = np.asarray(reference_fractions, dtype=float)
    current_fractions = np.asarray(current_fractions, dtype=float)
    if reference_fractions.shape != current_fractions.shape:
        raise ValueError("histograms must have the same number of bins")

    ref = np.clip(reference_fractions, EPSILON, None)
    cur = np.clip(current_fractions, EPSILON, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def jensen_shannon_distance(reference_fractions: np.ndarray,
                            current_fractions: np.ndarray) -> float:
    """Square root of the Jensen-Shannon divergence, genuinely in [0, 1].

    Bounded and symmetric, which makes it the right choice for *ranking*
    features by how much they moved. PSI cannot be compared across features
    whose binning differs; this can.

    Two details that a test caught and that most implementations get wrong:

    **Log base 2, not natural log.** With `ln`, the divergence is bounded by
    ln 2 and the distance by sqrt(ln 2) = 0.8326. Two completely disjoint
    distributions then score 0.83, the docstring says "in [0, 1]", and every
    threshold derived from that bound is quietly off by 20%.

    **No epsilon.** Unlike PSI, JS does not need one: `0 * log(0/q)` is zero by
    convention, and the mixture in the denominator is non-zero wherever either
    input is. Clipping zeros to a floor and renormalising — which is what
    copying PSI's guard here would do — perturbs the metric and pulls the
    maximum down further still.
    """
    ref = np.asarray(reference_fractions, dtype=float)
    cur = np.asarray(current_fractions, dtype=float)
    if ref.sum() <= 0 or cur.sum() <= 0:
        return 0.0
    ref = ref / ref.sum()
    cur = cur / cur.sum()

    mean = 0.5 * (ref + cur)
    divergence = 0.5 * _kl(ref, mean) + 0.5 * _kl(cur, mean)
    # Floating point can drive this a hair below zero; sqrt of that is nan,
    # which compares False against every threshold and silently disables the
    # check for that feature.
    return float(math.sqrt(min(1.0, max(0.0, divergence))))


def _kl(p: np.ndarray, q: np.ndarray) -> float:
    """KL divergence in bits, treating 0 * log(0/q) as 0."""
    mask = p > 0
    return float(np.sum(p[mask] * np.log2(p[mask] / q[mask])))


def ks_test(reference: Sequence[float], current: Sequence[float]) -> TestResult:
    """Two-sample Kolmogorov-Smirnov.

    Unlike PSI this comes with a p-value, which is what makes false-discovery
    control possible across many features. The statistic is the largest gap
    between the two empirical CDFs, so it is scale-free but blind to *where*
    the difference is.
    """
    reference = _finite(reference)
    current = _finite(current)
    if reference.size == 0 or current.size == 0:
        return TestResult("ks", float("nan"), None, "not enough data")

    statistic, p_value = stats.ks_2samp(reference, current)
    return TestResult("ks", float(statistic), float(p_value))


def wasserstein(reference: Sequence[float], current: Sequence[float]) -> float:
    """Earth mover's distance, in the feature's own units.

    The only measure here a domain expert can read directly. A Wasserstein
    distance of 12 on a transaction-value feature means the average transaction
    moved by twelve currency units, which is a sentence you can take to a
    product owner. "PSI is 0.31" is not.
    """
    reference = _finite(reference)
    current = _finite(current)
    if reference.size == 0 or current.size == 0:
        return float("nan")
    return float(stats.wasserstein_distance(reference, current))


# ---------------------------------------------------------------------------
# Categorical measures
# ---------------------------------------------------------------------------

def category_fractions(values: Sequence, categories: Sequence) -> np.ndarray:
    counts = {c: 0 for c in categories}
    unseen = 0
    for value in values:
        if value in counts:
            counts[value] += 1
        else:
            unseen += 1
    total = sum(counts.values()) + unseen
    if total == 0:
        return np.zeros(len(categories) + 1)
    # The trailing bin is "a category the reference never contained". A brand
    # new category is drift of the most actionable kind — the encoder has
    # probably never seen it either — and folding it into the others hides it.
    return np.array([counts[c] for c in categories] + [unseen], dtype=float) / total


def chi_square_test(reference_fractions: np.ndarray, current_fractions: np.ndarray,
                    current_n: int) -> TestResult:
    """Chi-square goodness of fit of the current counts against reference shape.

    Categories the reference expects with near-zero probability are pooled,
    because chi-square is unreliable when an expected cell count drops below
    about five — and it fails loudly in the wrong direction, producing enormous
    statistics from tiny absolute differences in rare categories.
    """
    expected = np.asarray(reference_fractions, dtype=float) * current_n
    observed = np.asarray(current_fractions, dtype=float) * current_n

    keep = expected >= 5
    if keep.sum() < 2:
        return TestResult("chi2", float("nan"), None,
                          "too few categories with an expected count above 5")

    pooled_expected = expected[keep]
    pooled_observed = observed[keep]

    tail_expected = expected[~keep].sum()
    if tail_expected > 0:
        # Only append the pooled tail when it has expected mass. Appending a
        # zero-expectation cell divides by zero inside chisquare, which returns
        # nan rather than raising - and nan compares False against every
        # threshold, silently disabling the test for that feature.
        pooled_expected = np.append(pooled_expected, tail_expected)
        pooled_observed = np.append(pooled_observed, observed[~keep].sum())

    # chisquare requires the totals to match; pooling and rounding can drift
    # them apart by a fraction of an observation.
    pooled_expected = pooled_expected * (pooled_observed.sum() / pooled_expected.sum())

    statistic, p_value = stats.chisquare(pooled_observed, pooled_expected)
    return TestResult("chi2", float(statistic), float(p_value),
                      f"{int(keep.sum())} categories, {int((~keep).sum())} pooled")


# ---------------------------------------------------------------------------
# Multiple testing
# ---------------------------------------------------------------------------

def benjamini_hochberg(p_values: Dict[str, float], alpha: float = 0.05
                       ) -> Dict[str, bool]:
    """False discovery rate control across features.

    **The single most important function in this repository.**

    Testing 30 features at alpha = 0.05 with no drift at all produces about 1.5
    significant results *per run* by construction. A daily monitor on 30
    features therefore raises roughly ten false alarms a fortnight, someone
    mutes the channel, and the monitor is now worse than nothing — it provides
    the feeling of coverage with none of it.

    Benjamini-Hochberg controls the expected proportion of false positives
    among the features flagged, rather than the chance of any false positive at
    all. That is the right trade for monitoring: Bonferroni would control the
    latter but is so conservative on 30 features that real drift goes
    unreported.

    Returns {feature: rejected}, where rejected means "flagged as drifted".
    """
    usable = {k: v for k, v in p_values.items()
              if v is not None and not math.isnan(v)}
    if not usable:
        return {k: False for k in p_values}

    ordered = sorted(usable.items(), key=lambda item: item[1])
    m = len(ordered)

    # Find the largest k with p_(k) <= (k/m) * alpha, then reject everything up
    # to it. Rejecting only the individual p-values that pass their own
    # threshold is the classic misimplementation: it under-rejects, because the
    # step-up procedure rejects the whole prefix once any k qualifies.
    largest = 0
    for index, (_, p_value) in enumerate(ordered, start=1):
        if p_value <= (index / m) * alpha:
            largest = index

    rejected = {name: False for name in p_values}
    for name, _ in ordered[:largest]:
        rejected[name] = True
    return rejected


def _finite(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    return array[np.isfinite(array)]

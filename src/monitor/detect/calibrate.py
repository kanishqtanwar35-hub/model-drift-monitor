"""Measure what "no drift" looks like, instead of assuming it.

PSI thresholds of 0.10 and 0.25 are quoted in almost every drift-monitoring
article as if they were physical constants. They are not. They are rules of
thumb from credit-risk scorecards, and PSI is a **sample statistic** whose value
under the null hypothesis — two samples from the identical distribution —
depends on:

  * the number of bins (more bins, higher PSI, mechanically)
  * the size of the batch being scored (smaller batch, higher PSI)
  * the size of the reference

Run `python -m monitor.cli calibrate` and it prints the measurement. On this
project's demo data, splitting the *same* distribution in half and computing PSI
gives values well above zero, and the 99th percentile of that null distribution
moves by a factor of several between a 200-row batch and a 5,000-row one.

Which means: a fixed threshold of 0.10 is a different test at different batch
sizes. On small batches it fires constantly. On large ones it never fires until
the drift is enormous.

The fix is boring and correct. Resample the reference against itself many times,
build the null distribution of each measure at the batch size you actually score
at, and set the threshold at a percentile of it. Then "PSI above threshold"
means "larger than 99% of what pure sampling noise produces here", which is a
statement about drift rather than about folklore.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from monitor.stats.reference import ReferenceProfile
from monitor.stats.tests import histogram, jensen_shannon_distance, psi


@dataclass
class NullDistribution:
    """What each measure looks like when nothing has actually changed."""

    batch_size: int
    iterations: int
    psi: List[float] = field(default_factory=list)
    jensen_shannon: List[float] = field(default_factory=list)

    def percentile(self, measure: str, q: float) -> float:
        values = getattr(self, measure)
        return float(np.percentile(values, q)) if values else float("nan")

    def summary(self) -> str:
        return (
            f"batch={self.batch_size:>6}  "
            f"PSI  median {self.percentile('psi', 50):.4f}  "
            f"p95 {self.percentile('psi', 95):.4f}  "
            f"p99 {self.percentile('psi', 99):.4f}   |   "
            f"JS  p99 {self.percentile('jensen_shannon', 99):.4f}"
        )


def null_distribution(values: np.ndarray, edges: np.ndarray,
                      batch_size: int, iterations: int = 200,
                      random_state: int = 0) -> NullDistribution:
    """Resample `values` against its own histogram, `iterations` times.

    Both sides are drawn from the same data, so every value produced here is
    pure sampling noise by construction. That is the point: it is the
    distribution a *correctly behaving* monitor should stay inside.
    """
    rng = np.random.default_rng(random_state)
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    reference_fractions = histogram(values, edges)
    result = NullDistribution(batch_size=batch_size, iterations=iterations)

    for _ in range(iterations):
        # With replacement: the batch being scored in production is a fresh
        # draw from the same population, not a partition of the reference.
        # Sampling without replacement would understate the variance.
        batch = rng.choice(values, size=batch_size, replace=True)
        batch_fractions = histogram(batch, edges)
        result.psi.append(psi(reference_fractions, batch_fractions))
        result.jensen_shannon.append(
            jensen_shannon_distance(reference_fractions, batch_fractions)
        )

    return result


#: The smallest change worth waking someone for, regardless of how easily it
#: is detected. See `calibrate` for why this is not redundant with the measured
#: null distribution.
PRACTICAL_FLOOR = {
    "psi": {"low": 0.05, "medium": 0.12, "high": 0.25},
    "jensen_shannon": {"low": 0.05, "medium": 0.10, "high": 0.20},
}


def calibrate(reference: ReferenceProfile, batch_size: int,
              iterations: int = 200, percentiles: Optional[Dict[str, float]] = None,
              floors: Optional[Dict[str, Dict[str, float]]] = None,
              random_state: int = 0) -> Dict[str, Dict[str, float]]:
    """Thresholds measured on this reference, at this batch size.

    Returns {"psi": {"low": .., "medium": .., "high": ..}, "jensen_shannon": ...}.

    The percentiles are a policy choice with a real cost attached, so they are
    stated rather than buried:

      low    = 95th  → about 1 feature in 20 trips this by chance alone
      medium = 99th  → 1 in 100
      high   = 99.9th→ 1 in 1000

    **The threshold is the larger of the measured percentile and a practical
    floor**, and that second half is not redundant. On this project's demo data
    with a 5,000-row reference and 2,000-row batches, the measured 99.9th
    percentile of PSI is about 0.015 — so *every* real shift, however tiny,
    clears it and the whole severity ladder collapses to "high". That is a
    monitor that is statistically correct and operationally useless.

    The calibrated value answers "is this more than noise". The floor answers
    "do I care". An alert needs both to be true, and conflating the two is the
    reason so many monitors get muted.

    With 30 features scored daily, the "low" band alone produces roughly one
    false positive every day. That is why low is a *note*, not an alert, and
    why false-discovery control runs on top of all of it.

    The threshold is the **maximum across features** at each percentile. Using
    a per-feature threshold would be more precise, and is the obvious
    improvement; the maximum is chosen here because a single global number is
    something a person can hold in their head and argue with, and a
    configuration file with 30 different PSI thresholds is one nobody reads.
    """
    percentiles = percentiles or {"low": 95.0, "medium": 99.0, "high": 99.9}
    floors = floors if floors is not None else PRACTICAL_FLOOR
    rng_seed = random_state

    per_feature: Dict[str, NullDistribution] = {}
    for name in reference.numeric_features():
        profile = reference.features[name]
        if not profile.sample:
            continue
        rng_seed += 1
        per_feature[name] = null_distribution(
            np.array(profile.sample, dtype=float),
            np.array(profile.edges, dtype=float),
            batch_size=batch_size, iterations=iterations,
            random_state=rng_seed,
        )

    if not per_feature:
        raise ValueError("no numeric features with retained samples to calibrate on")

    thresholds: Dict[str, Dict[str, float]] = {"psi": {}, "jensen_shannon": {}}
    for measure in ["psi", "jensen_shannon"]:
        for level, q in percentiles.items():
            measured = max(null.percentile(measure, q)
                           for null in per_feature.values())
            floor = floors.get(measure, {}).get(level, 0.0)
            thresholds[measure][level] = max(measured, floor)

    return thresholds


def sensitivity_table(reference: ReferenceProfile,
                      batch_sizes=(200, 500, 1000, 5000),
                      iterations: int = 200,
                      random_state: int = 0) -> pd.DataFrame:
    """The evidence that a fixed PSI threshold is not a fixed test.

    One row per batch size, showing the null distribution of PSI. If the p99
    column is not roughly constant — and it will not be — then comparing PSI to
    0.10 means something different at every batch size, and any monitor that
    does so is miscalibrated in a way nobody has measured.
    """
    rows = []
    for size in batch_sizes:
        seed = random_state
        psi_values: List[float] = []
        js_values: List[float] = []
        for name in reference.numeric_features():
            profile = reference.features[name]
            if not profile.sample:
                continue
            seed += 1
            null = null_distribution(
                np.array(profile.sample, dtype=float),
                np.array(profile.edges, dtype=float),
                batch_size=size, iterations=iterations, random_state=seed,
            )
            psi_values.extend(null.psi)
            js_values.extend(null.jensen_shannon)

        rows.append({
            "batch_size": size,
            "psi_median": float(np.median(psi_values)),
            "psi_p95": float(np.percentile(psi_values, 95)),
            "psi_p99": float(np.percentile(psi_values, 99)),
            "psi_max": float(np.max(psi_values)),
            "js_p99": float(np.percentile(js_values, 99)),
            "folklore_0_10_fires": float(np.mean(np.array(psi_values) >= 0.10)),
            "folklore_0_25_fires": float(np.mean(np.array(psi_values) >= 0.25)),
        })

    return pd.DataFrame(rows)

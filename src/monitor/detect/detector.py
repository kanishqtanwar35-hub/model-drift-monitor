"""Run every measure against a reference profile and decide what to report.

The hard part of drift detection is not computing the statistics. It is
deciding which of them deserve a human's attention, and getting that wrong in
either direction destroys the monitor:

  * **Too sensitive** → alerts every day → the channel gets muted → the monitor
    is worse than nothing, because it provides the feeling of coverage without
    any.
  * **Too quiet** → the model rots in production and the first signal is a
    revenue number.

Three mechanisms here address that, in order of how much they matter:

  1. **False-discovery control across features** (`benjamini_hochberg`). With
     30 features at alpha = 0.05, roughly 1.5 features are "significant" per run
     with no drift at all.
  2. **Calibrated PSI thresholds** rather than the folklore 0.10 / 0.25, which
     depend on bin count and sample size and were derived for a different
     domain. See `monitor.detect.calibrate`.
  3. **Severity, not a boolean.** "Feature X drifted" is not actionable.
     "Feature X moved 0.42 in Jensen-Shannon terms, is in the model's top three
     by importance, and 6% of its values are now outside the training range" is.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from monitor.stats.reference import ReferenceProfile
from monitor.stats.tests import (
    benjamini_hochberg,
    category_fractions,
    chi_square_test,
    histogram,
    jensen_shannon_distance,
    ks_test,
    psi,
    wasserstein,
)

SEVERITIES = ["none", "low", "medium", "high"]


@dataclass
class FeatureDrift:
    name: str
    kind: str
    psi: Optional[float] = None
    jensen_shannon: Optional[float] = None
    wasserstein: Optional[float] = None
    ks_statistic: Optional[float] = None
    p_value: Optional[float] = None
    significant: bool = False        # after false-discovery control
    severity: str = "none"
    importance: Optional[float] = None
    out_of_range_fraction: float = 0.0
    new_categories: List[str] = field(default_factory=list)
    missing_fraction_reference: float = 0.0
    missing_fraction_current: float = 0.0
    notes: List[str] = field(default_factory=list)

    @property
    def severity_rank(self) -> int:
        return SEVERITIES.index(self.severity)

    def summary(self) -> str:
        parts = []
        if self.psi is not None:
            parts.append(f"PSI {self.psi:.3f}")
        if self.jensen_shannon is not None:
            parts.append(f"JS {self.jensen_shannon:.3f}")
        if self.p_value is not None:
            parts.append(f"p {self.p_value:.2e}")
        if self.out_of_range_fraction > 0:
            parts.append(f"{self.out_of_range_fraction:.1%} outside training range")
        if self.new_categories:
            parts.append(f"new: {', '.join(self.new_categories[:3])}")
        return ", ".join(parts)


@dataclass
class DriftReport:
    features: Dict[str, FeatureDrift] = field(default_factory=dict)
    rows_reference: int = 0
    rows_current: int = 0
    alpha: float = 0.05
    prediction_drift: Optional[FeatureDrift] = None
    performance: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    # -- verdicts -----------------------------------------------------------

    @property
    def drifted(self) -> List[FeatureDrift]:
        return sorted(
            [f for f in self.features.values() if f.severity != "none"],
            key=lambda f: (-f.severity_rank, -(f.jensen_shannon or 0.0)),
        )

    @property
    def severity(self) -> str:
        """The report's overall severity.

        Deliberately the maximum over features, not an average. One critical
        feature drifting is a critical situation regardless of how calm the
        other twenty-nine are, and averaging is how that gets hidden.
        """
        ranks = [f.severity_rank for f in self.features.values()]
        if self.prediction_drift is not None:
            ranks.append(self.prediction_drift.severity_rank)
        return SEVERITIES[max(ranks)] if ranks else "none"

    @property
    def exit_code(self) -> int:
        """For CI and cron. 0 clean, 1 worth a look, 2 act now."""
        return {"none": 0, "low": 0, "medium": 1, "high": 2}[self.severity]

    def to_dict(self) -> dict:
        return {
            "severity": self.severity,
            "rows_reference": self.rows_reference,
            "rows_current": self.rows_current,
            "alpha": self.alpha,
            "drifted_count": len(self.drifted),
            "feature_count": len(self.features),
            "metadata": self.metadata,
            "prediction_drift": (self.prediction_drift.__dict__
                                 if self.prediction_drift else None),
            "performance": self.performance,
            "features": {name: drift.__dict__
                         for name, drift in self.features.items()},
        }


class DriftDetector:

    def __init__(self, reference: ReferenceProfile,
                 psi_thresholds: Optional[Dict[str, float]] = None,
                 js_thresholds: Optional[Dict[str, float]] = None,
                 alpha: float = 0.05,
                 importance: Optional[Dict[str, float]] = None,
                 min_rows: int = 100,
                 new_category_mass: float = 0.005):
        self.reference = reference
        # Defaults are the folklore values, present only so the thing runs out
        # of the box. `calibrate.py` replaces them with numbers measured on this
        # specific reference, and the README explains why that matters.
        self.psi_thresholds = psi_thresholds or {"low": 0.10, "medium": 0.20,
                                                 "high": 0.30}
        self.js_thresholds = js_thresholds or {"low": 0.10, "medium": 0.20,
                                               "high": 0.30}
        self.alpha = alpha
        self.importance = importance or {}
        self.min_rows = min_rows
        # A new category has to carry at least this share of the batch before
        # it escalates to "high". Found the hard way: `n_recent_queries` is a
        # Poisson count that infers as categorical, and a single observation of
        # a value the training set happened not to contain was enough to raise
        # a critical alert on day one of a 60-day drift study. One row in two
        # thousand is a tail draw, not a schema break, and a monitor that
        # cannot tell the difference gets muted in a week.
        self.new_category_mass = new_category_mass

    # -- per feature --------------------------------------------------------

    def _numeric(self, name: str, current: pd.Series) -> FeatureDrift:
        profile = self.reference.features[name]
        values = current.dropna().astype(float).to_numpy()

        drift = FeatureDrift(
            name=name, kind="numeric",
            importance=self.importance.get(name),
            missing_fraction_reference=profile.missing_fraction,
            missing_fraction_current=float(current.isna().mean()),
        )
        if values.size == 0:
            drift.notes.append("no finite values in the current batch")
            return drift

        edges = np.array(profile.edges, dtype=float)
        reference_fractions = np.array(profile.fractions, dtype=float)
        current_fractions = histogram(values, edges)

        drift.psi = psi(reference_fractions, current_fractions)
        drift.jensen_shannon = jensen_shannon_distance(reference_fractions,
                                                       current_fractions)

        if profile.sample:
            sample = np.array(profile.sample, dtype=float)
            result = ks_test(sample, values)
            drift.ks_statistic = result.statistic
            drift.p_value = result.p_value
            drift.wasserstein = wasserstein(sample, values)

        # Values outside the training range deserve their own signal. The
        # binned measures see them only as mass in an end bin, which understates
        # how serious they are: the model has genuinely never seen this input,
        # and tree models will clamp it while linear models extrapolate.
        if profile.minimum is not None and profile.maximum is not None:
            outside = np.mean((values < profile.minimum) | (values > profile.maximum))
            drift.out_of_range_fraction = float(outside)
            if outside > 0.01:
                drift.notes.append(
                    f"{outside:.1%} of values are outside the training range "
                    f"[{profile.minimum:.4g}, {profile.maximum:.4g}]"
                )

        self._grade(drift)
        return drift

    def _categorical(self, name: str, current: pd.Series) -> FeatureDrift:
        profile = self.reference.features[name]
        values = [str(v) for v in current.dropna()]

        drift = FeatureDrift(
            name=name, kind="categorical",
            importance=self.importance.get(name),
            missing_fraction_reference=profile.missing_fraction,
            missing_fraction_current=float(current.isna().mean()),
        )
        if not values:
            drift.notes.append("no values in the current batch")
            return drift

        categories = list(profile.categories or [])
        reference_fractions = np.array(profile.category_fractions, dtype=float)
        current_fractions = category_fractions(values, categories)

        drift.psi = psi(reference_fractions, current_fractions)
        drift.jensen_shannon = jensen_shannon_distance(reference_fractions,
                                                       current_fractions)

        result = chi_square_test(reference_fractions, current_fractions, len(values))
        drift.p_value = result.p_value
        drift.ks_statistic = result.statistic
        if result.detail:
            drift.notes.append(result.detail)

        known = set(categories)
        new_counts: Dict[str, int] = {}
        for value in values:
            if value not in known:
                new_counts[value] = new_counts.get(value, 0) + 1

        if new_counts:
            mass = sum(new_counts.values()) / len(values)
            drift.notes.append(
                f"{len(new_counts)} category value(s) the model was never "
                f"trained on, {mass:.2%} of the batch"
            )
            if mass >= self.new_category_mass:
                drift.new_categories = sorted(new_counts)
            else:
                drift.notes.append(
                    f"below the {self.new_category_mass:.1%} mass threshold; "
                    f"graded on distance rather than escalated"
                )

        self._grade(drift)
        return drift

    def _grade(self, drift: FeatureDrift) -> None:
        """Assign severity from the measures, before FDR correction."""
        severity = "none"
        for level in ["low", "medium", "high"]:
            if drift.psi is not None and drift.psi >= self.psi_thresholds[level]:
                severity = level
            if (drift.jensen_shannon is not None
                    and drift.jensen_shannon >= self.js_thresholds[level]):
                severity = level

        # A category the model has never seen, carrying real mass, goes
        # straight to high. Rarity below the mass threshold is handled in
        # `_categorical`: an unseen category hits the encoder rather than the
        # model, and the failure is an exception or a silently-wrong default
        # rather than a slightly worse prediction - but one row in two thousand
        # is a tail draw, not a schema break.
        if drift.new_categories:
            severity = "high"

        # Escalate on feature importance. Drift in the model's most important
        # feature matters more than the same drift in one it barely uses, and a
        # monitor that treats all features alike buries the one that counts.
        if severity != "none" and drift.importance is not None:
            if drift.importance >= 0.10 and severity == "low":
                severity = "medium"
            elif drift.importance >= 0.20 and severity == "medium":
                severity = "high"

        drift.severity = severity

    # -- the whole report ---------------------------------------------------

    def detect(self, current: pd.DataFrame,
               predictions: Optional[pd.Series] = None,
               reference_predictions: Optional[pd.Series] = None,
               performance: Optional[Dict[str, Any]] = None) -> DriftReport:
        report = DriftReport(rows_reference=self.reference.rows,
                             rows_current=len(current), alpha=self.alpha,
                             performance=performance)

        if len(current) < self.min_rows:
            report.metadata["warning"] = (
                f"only {len(current)} rows; below {self.min_rows} the measures "
                f"are dominated by sampling noise and every verdict here should "
                f"be treated as provisional"
            )

        missing = [n for n in self.reference.features if n not in current.columns]
        extra = [c for c in current.columns if c not in self.reference.features]
        if missing:
            # Schema drift, and it outranks distribution drift: a feature that
            # has disappeared is not a feature that moved.
            report.metadata["missing_columns"] = missing
        if extra:
            report.metadata["unexpected_columns"] = extra

        for name, profile in self.reference.features.items():
            if name not in current.columns:
                report.features[name] = FeatureDrift(
                    name=name, kind=profile.kind, severity="high",
                    notes=["column is absent from the current batch"],
                )
                continue
            if profile.kind == "numeric":
                report.features[name] = self._numeric(name, current[name])
            else:
                report.features[name] = self._categorical(name, current[name])

        # False-discovery control across features. Without this the report is
        # a list of coin flips.
        p_values = {n: f.p_value for n, f in report.features.items()}
        rejected = benjamini_hochberg(p_values, alpha=self.alpha)
        for name, is_significant in rejected.items():
            feature = report.features[name]
            feature.significant = is_significant
            # A feature that clears an effect-size threshold but not the
            # corrected significance test is downgraded, not dropped. Losing it
            # entirely would hide slow drift that has not yet reached
            # significance; keeping it at full severity would page someone about
            # noise.
            if (feature.severity in {"medium", "high"} and not is_significant
                    and feature.p_value is not None and not feature.new_categories):
                feature.notes.append(
                    "effect size is large but does not survive false-discovery "
                    "control across features; downgraded"
                )
                feature.severity = "low" if feature.severity == "medium" else "medium"

        if predictions is not None and reference_predictions is not None:
            report.prediction_drift = self._prediction_drift(
                reference_predictions, predictions
            )

        return report

    def _prediction_drift(self, reference: pd.Series,
                          current: pd.Series) -> FeatureDrift:
        """Drift in the model's own output.

        The cheapest useful signal in production monitoring, and the one most
        often missing: it needs **no labels**, so it is available the moment the
        model serves traffic rather than weeks later when ground truth arrives.

        It is also the most direct evidence that input drift matters. Features
        can move a long way without the prediction distribution shifting at all
        — and if the output has not moved, the model's behaviour has not changed
        whatever the inputs did.
        """
        from monitor.stats.reference import capture

        frame = pd.DataFrame({"prediction": reference.astype(float)})
        profile = capture(frame, bins=self.reference.bins,
                          metadata={"kind": "prediction"})
        detector = DriftDetector(profile, self.psi_thresholds,
                                 self.js_thresholds, self.alpha,
                                 min_rows=self.min_rows)
        drift = detector._numeric("prediction", current.astype(float))
        drift.name = "prediction"
        return drift

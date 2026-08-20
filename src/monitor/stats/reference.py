"""The reference profile — what "normal" is, frozen at training time.

This module holds the decision that determines whether the whole monitor works
or quietly does nothing:

    **The reference is the training distribution, captured once, versioned with
    the model. It is NOT a sliding window over recent production data.**

Comparing today against last week feels natural and is the single most common
way to build a drift monitor that cannot detect drift. If a feature moves 1% a
day, every daily comparison is clean, and after a quarter the model is serving a
distribution it has never seen while the dashboard has been green throughout.
The frog boils.

There is a real cost to the frozen choice: seasonal variation shows up as
permanent drift, and the reference has to be re-captured deliberately when the
model is retrained. That is the right trade — a monitor that alerts on
September looking unlike March is annoying, and a monitor that cannot see a
quarter of gradual decay is useless.

A profile is a small JSON file. It stores bin edges and fractions rather than
the data, so it can be committed alongside the model without shipping the
training set — which matters when the training set is customer data.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from monitor.stats.tests import category_fractions, histogram, quantile_edges

#: Below this, a "distribution" is a handful of points and every drift measure
#: is dominated by sampling noise. Capturing a reference from fewer is worse
#: than having no reference, because the resulting alerts look authoritative.
MIN_REFERENCE_ROWS = 100

#: A column with more distinct values than this is treated as numeric-like or
#: an identifier rather than a category. One-hot comparing 10,000 user IDs
#: produces a chi-square statistic with no meaning.
MAX_CATEGORIES = 50


@dataclass
class FeatureProfile:
    name: str
    kind: str                       # "numeric" | "categorical"
    count: int
    missing_fraction: float

    # numeric
    edges: Optional[List[float]] = None
    fractions: Optional[List[float]] = None
    mean: Optional[float] = None
    std: Optional[float] = None
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    quantiles: Optional[Dict[str, float]] = None

    # categorical
    categories: Optional[List[str]] = None
    category_fractions: Optional[List[float]] = None

    #: Samples kept for the tests that need raw values (KS, Wasserstein).
    #: Capped, because a reference profile that carries the whole training set
    #: is a data-governance problem wearing a monitoring hat.
    sample: Optional[List[float]] = None


@dataclass
class ReferenceProfile:
    """Everything the monitor needs to decide whether new data looks normal."""

    features: Dict[str, FeatureProfile] = field(default_factory=dict)
    rows: int = 0
    bins: int = 10
    #: Free-form provenance. Which model, which dataset, which commit. A
    #: reference with no provenance cannot be audited when it disagrees with
    #: reality, and "which training run was this from" is the first question.
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.features)

    def numeric_features(self) -> List[str]:
        return [n for n, f in self.features.items() if f.kind == "numeric"]

    def categorical_features(self) -> List[str]:
        return [n for n, f in self.features.items() if f.kind == "categorical"]

    # -- persistence --------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "rows": self.rows,
            "bins": self.bins,
            "metadata": self.metadata,
            "features": {name: asdict(profile)
                         for name, profile in self.features.items()},
        }

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # LF and sorted keys so re-capturing identical data produces an
        # identical file. A reference profile that changes byte for byte on
        # every run makes its own git history unreadable.
        path.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True, default=_encode),
            encoding="utf-8", newline="\n",
        )

    @classmethod
    def load(cls, path) -> "ReferenceProfile":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        features = {name: FeatureProfile(**profile)
                    for name, profile in payload.get("features", {}).items()}
        return cls(features=features, rows=payload.get("rows", 0),
                   bins=payload.get("bins", 10),
                   metadata=payload.get("metadata", {}))


def _encode(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


# ---------------------------------------------------------------------------
# Capture
# ---------------------------------------------------------------------------

def infer_kind(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "categorical"
    if pd.api.types.is_numeric_dtype(series):
        # A numeric column with very few distinct values is a code, not a
        # measurement. Quantile-binning a 0/1/2 status column produces
        # degenerate bins and a PSI that swings wildly on small count changes.
        if series.nunique(dropna=True) <= 10:
            return "categorical"
        return "numeric"
    return "categorical"


def capture(frame: pd.DataFrame, bins: int = 10,
            sample_size: int = 5000,
            metadata: Optional[dict] = None,
            random_state: int = 0) -> ReferenceProfile:
    """Build a reference profile from the training data."""
    if len(frame) < MIN_REFERENCE_ROWS:
        raise ValueError(
            f"{len(frame)} rows is too few for a reference profile "
            f"(minimum {MIN_REFERENCE_ROWS}); every drift measure computed "
            f"against it would be dominated by sampling noise"
        )

    rng = np.random.default_rng(random_state)
    profile = ReferenceProfile(rows=len(frame), bins=bins, metadata=metadata or {})

    for name in frame.columns:
        series = frame[name]
        missing = float(series.isna().mean())
        kind = infer_kind(series)

        if kind == "numeric":
            values = series.dropna().astype(float).to_numpy()
            edges = quantile_edges(values, bins=bins)
            fractions = histogram(values, edges)

            if values.size > sample_size:
                sample = rng.choice(values, size=sample_size, replace=False)
            else:
                sample = values

            profile.features[name] = FeatureProfile(
                name=name, kind="numeric", count=int(values.size),
                missing_fraction=missing,
                edges=[float(e) for e in edges],
                fractions=[float(f) for f in fractions],
                mean=float(values.mean()), std=float(values.std()),
                minimum=float(values.min()), maximum=float(values.max()),
                quantiles={q: float(np.quantile(values, float(q)))
                           for q in ["0.01", "0.25", "0.5", "0.75", "0.99"]},
                sample=[float(v) for v in np.sort(sample)],
            )
        else:
            values = series.dropna()
            counts = values.value_counts()
            if len(counts) > MAX_CATEGORIES:
                # Keep the common ones; everything else falls into the "unseen"
                # bucket that category_fractions appends. Monitoring the tail of
                # a high-cardinality column measures sampling noise.
                counts = counts.head(MAX_CATEGORIES)
            categories = [str(c) for c in counts.index]
            fractions = category_fractions([str(v) for v in values], categories)

            profile.features[name] = FeatureProfile(
                name=name, kind="categorical", count=int(values.size),
                missing_fraction=missing,
                categories=categories,
                category_fractions=[float(f) for f in fractions],
            )

    return profile

"""A synthetic lending dataset with drift you can dial in.

Synthetic on purpose, and the reason is the whole point of this repository.

To show that **drift and decay are different things**, you have to be able to
change the input distribution while holding P(y|x) fixed, and change P(y|x)
while holding the inputs fixed. No real dataset lets you do that: you cannot
know which of the two happened, which is precisely why the question is hard in
production. Here the ground truth is known by construction, so the monitor's
verdict can be scored against what actually occurred.

The features are chosen to be the ones a monitor finds awkward:

  `income`            heavily right-skewed — breaks equal-width binning
  `age`               well-behaved and roughly normal
  `credit_score`      bounded, moderately correlated with the label
  `debt_ratio`        the strongest predictor; drift here should matter
  `n_recent_queries`  small-integer count — looks numeric, behaves categorical
  `region`            categorical, four levels
  `channel`           categorical, imbalanced, and where a new level appears
  `noise`             pure noise. Drift here should matter to nobody, and a
                      monitor that shouts about it is the problem being
                      demonstrated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

REGIONS = ["north", "south", "east", "west"]
CHANNELS = ["branch", "web", "broker", "app"]
CHANNEL_WEIGHTS = [0.45, 0.30, 0.20, 0.05]

FEATURES = ["income", "age", "credit_score", "debt_ratio",
            "n_recent_queries", "region", "channel", "noise"]


@dataclass
class Scenario:
    """A named shift, and what should happen to the model under it."""

    name: str
    description: str
    #: What a correct monitor should conclude.
    expected_input_drift: str      # none | some | severe
    expected_accuracy: str         # holds | degrades | collapses


SCENARIOS = [
    Scenario("stable", "Same distribution, same relationship.",
             "none", "holds"),
    Scenario("harmless_covariate_drift",
             "The 'noise' feature shifts hard. The model barely uses it.",
             "severe", "holds"),
    Scenario("harmful_covariate_drift",
             "debt_ratio shifts into a region the model saw rarely.",
             "severe", "degrades"),
    Scenario("concept_drift",
             "Inputs identical; the relationship between debt_ratio and "
             "default reverses. A recession, a policy change, a new fraud "
             "pattern.",
             "none", "collapses"),
    Scenario("new_category",
             "A new acquisition channel appears that did not exist in "
             "training.",
             "some", "degrades"),
    Scenario("gradual",
             "Every feature moves a little. Individually unremarkable; "
             "together the model is scoring a population it has not seen.",
             "some", "degrades"),
]


def _logit(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate(n: int = 8000, scenario: str = "stable", seed: int = 0,
             intensity: float = 1.0) -> pd.DataFrame:
    """Generate `n` rows under a named scenario.

    `intensity` scales the shift, so the gradual scenario can be replayed as a
    sequence of increasingly-drifted days.
    """
    rng = np.random.default_rng(seed)
    known = {s.name for s in SCENARIOS}
    if scenario not in known:
        raise ValueError(f"unknown scenario {scenario!r}; expected one of {sorted(known)}")

    # -- base population ----------------------------------------------------
    income = rng.lognormal(mean=10.6, sigma=0.55, size=n)
    age = np.clip(rng.normal(41, 12, size=n), 18, 90)
    credit_score = np.clip(rng.normal(680, 75, size=n), 300, 850)
    debt_ratio = np.clip(rng.beta(2.2, 5.0, size=n) * 1.4, 0, 1.6)
    n_recent_queries = rng.poisson(1.6, size=n)
    region = rng.choice(REGIONS, size=n, p=[0.3, 0.28, 0.24, 0.18])
    channel = rng.choice(CHANNELS, size=n, p=CHANNEL_WEIGHTS)
    noise = rng.normal(0, 1, size=n)

    # -- the shift ----------------------------------------------------------
    if scenario == "harmless_covariate_drift":
        # A three-sigma move in a feature with no relationship to the label.
        # Every distance measure will scream. Accuracy will not move at all.
        noise = noise + 3.0 * intensity

    elif scenario == "harmful_covariate_drift":
        # The population becomes more indebted and slightly poorer: the same
        # kind of move, in the feature the model actually relies on.
        debt_ratio = np.clip(debt_ratio + 0.28 * intensity, 0, 1.6)
        income = income * (1 - 0.18 * intensity)
        n_recent_queries = n_recent_queries + rng.poisson(1.2 * intensity, size=n)

    elif scenario == "new_category":
        # 22% of traffic arrives through a channel that did not exist at
        # training time, and it behaves differently.
        mask = rng.random(n) < 0.22 * intensity
        channel = np.where(mask, "partner_api", channel)

    elif scenario == "gradual":
        # Small daily moves in several features at once. No single day looks
        # remarkable; the cumulative shift after a quarter is large.
        income = income * (1 - 0.05 * intensity)
        age = np.clip(age + 2.0 * intensity, 18, 90)
        credit_score = np.clip(credit_score - 26 * intensity, 300, 850)
        debt_ratio = np.clip(debt_ratio + 0.09 * intensity, 0, 1.6)
        n_recent_queries = n_recent_queries + rng.poisson(0.35 * intensity, size=n)

    # -- the label ----------------------------------------------------------
    # P(default | x). Note that `noise` does not appear.
    linear = (
        2.6 * (debt_ratio - 0.45)
        - 0.010 * (credit_score - 680)
        - 0.35 * (np.log(income) - 10.6)
        + 0.18 * (n_recent_queries - 1.6)
        - 0.012 * (age - 41)
        - 1.15
    )

    if scenario == "concept_drift":
        # The inputs are untouched. Only the relationship changes: debt_ratio
        # now protects rather than predicts, and credit_score matters more.
        #
        # This is the case that matters most and that input drift monitoring
        # cannot see. Every distance measure in this repository will report a
        # clean bill of health while the model's accuracy falls off a cliff.
        linear = (
            -3.0 * (debt_ratio - 0.45) * intensity
            + 2.6 * (debt_ratio - 0.45) * (1 - intensity)
            + 0.008 * (credit_score - 680) * intensity
            - 0.010 * (credit_score - 680) * (1 - intensity)
            - 0.35 * (np.log(income) - 10.6)
            + 0.18 * (n_recent_queries - 1.6)
            - 1.15
        )

    if scenario == "new_category":
        # The new channel is genuinely riskier, which is why an unseen category
        # is not merely a schema annoyance.
        linear = linear + 0.9 * intensity * (channel == "partner_api")

    probability = _logit(linear)
    default = (rng.random(n) < probability).astype(int)

    return pd.DataFrame({
        "income": income,
        "age": age,
        "credit_score": credit_score,
        "debt_ratio": debt_ratio,
        "n_recent_queries": n_recent_queries,
        "region": region,
        "channel": channel,
        "noise": noise,
        "default": default,
    })


def split(frame: pd.DataFrame, label: str = "default"):
    return frame.drop(columns=[label]), frame[label]


def training_set(n: int = 8000, seed: int = 0) -> pd.DataFrame:
    return generate(n=n, scenario="stable", seed=seed)


def production_batch(scenario: str, n: int = 2000, seed: Optional[int] = None,
                     intensity: float = 1.0) -> pd.DataFrame:
    """A batch from a *different* seed than training.

    Different seed on purpose: reusing the training seed would compare a
    dataset against itself and report zero drift for the stable scenario, which
    is a much weaker claim than reporting near-zero drift between two
    independent draws.
    """
    return generate(n=n, scenario=scenario,
                    seed=1000 if seed is None else seed, intensity=intensity)

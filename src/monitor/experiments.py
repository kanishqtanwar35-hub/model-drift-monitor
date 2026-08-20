"""The two experiments this repository exists to run.

Both of them are arguments against things that are widely believed.

  `drift_vs_decay`  — drift and decay are not the same thing. Input drift can be
                      severe with no effect on accuracy, and accuracy can
                      collapse with no input drift at all.

  `boiling_frog`    — a sliding-window reference cannot detect gradual drift. It
                      is the more natural design and it silently does nothing.

Both print tables with real numbers rather than asserting the conclusion, and
both are re-run in CI so the numbers in the README cannot go stale.
"""

from __future__ import annotations

from typing import Dict, List

import pandas as pd

from monitor.data import SCENARIOS, production_batch, training_set
from monitor.detect.calibrate import calibrate
from monitor.detect.detector import DriftDetector
from monitor.model import TrainedModel, evaluate, train
from monitor.stats.reference import capture


def _setup(train_rows: int = 8000, seed: int = 0, batch_rows: int = 2000,
           calibrate_iterations: int = 150):
    frame = training_set(n=train_rows, seed=seed)
    model = train(frame, random_state=seed)
    reference = capture(
        frame.drop(columns=["default"]),
        metadata={"rows": len(frame), "source": "training_set", "seed": seed},
    )
    reference_predictions = pd.Series(model.predict_proba(frame))

    # Thresholds measured on this reference at this batch size, not the
    # folklore 0.10/0.25. With the folklore values the frozen monitor in
    # boiling_frog reported "high" on day 1 and "none" on day 2 - a severity
    # moving in the opposite direction to the drift, because the threshold sat
    # inside the null distribution and the verdict was a coin flip.
    thresholds = calibrate(reference, batch_size=batch_rows,
                           iterations=calibrate_iterations, random_state=seed)
    return frame, model, reference, reference_predictions, thresholds


def drift_vs_decay(batch_rows: int = 2000, train_rows: int = 8000,
                   seed: int = 0) -> pd.DataFrame:
    """Score the monitor's verdict against what actually happened.

    The baseline is a **held-out stable batch**, not the training set. Comparing
    production performance against training performance conflates the drift
    being measured with ordinary generalisation gap, and makes every scenario
    look worse than it is.
    """
    frame, model, reference, reference_predictions, thresholds = _setup(
        train_rows, seed, batch_rows=batch_rows
    )
    detector = DriftDetector(reference, importance=model.importance,
                             psi_thresholds=thresholds["psi"],
                             js_thresholds=thresholds["jensen_shannon"])

    holdout = production_batch("stable", n=max(2000, batch_rows), seed=99991)
    baseline = evaluate(model, holdout)

    rows: List[Dict] = []
    for scenario in SCENARIOS:
        batch = production_batch(scenario.name, n=batch_rows)
        performance = evaluate(model, batch)
        report = detector.detect(
            batch.drop(columns=["default"]),
            predictions=pd.Series(model.predict_proba(batch)),
            reference_predictions=reference_predictions,
            performance=performance,
        )

        auc_delta = performance["roc_auc"] - baseline["roc_auc"]
        accuracy_delta = performance["accuracy"] - baseline["accuracy"]
        rows.append({
            "scenario": scenario.name,
            "input_drift": report.severity,
            "features_flagged": len(report.drifted),
            "prediction_drift": (report.prediction_drift.severity
                                 if report.prediction_drift else "n/a"),
            "roc_auc": round(performance["roc_auc"], 3),
            "auc_delta": round(auc_delta, 3),
            "accuracy_delta": round(accuracy_delta, 3),
            # The verdict a monitor should have reached, decided by the data
            # generator rather than by the monitor being evaluated.
            "truth": scenario.expected_accuracy,
            "monitor_was": _verdict(report.severity, auc_delta, accuracy_delta),
        })

    return pd.DataFrame(rows)


def _verdict(severity: str, auc_delta: float, accuracy_delta: float,
             tolerance: float = 0.02) -> str:
    """Was the monitor right?

    "Hurt" means EITHER metric moved by more than `tolerance`, and the
    distinction between the two is the interesting part:

      **AUC measures ranking.** Under pure covariate shift a correct model
      keeps its ranking, so AUC barely moves.

      **Accuracy measures the deployed decision** at a fixed threshold. When
      the population shifts, the base rate shifts with it, and a threshold
      tuned on the old base rate is now the wrong threshold.

    `harmful_covariate_drift` is exactly that case: AUC moves half a point
    while accuracy falls nine. Judging harm on AUC alone would score the
    monitor\'s correct alarm as a false one - which is how a monitor gets tuned
    into uselessness by an evaluation that measured the wrong thing.

    0.02 is a judgement call, stated here rather than hidden so it can be
    argued with.
    """
    alarmed = severity in {"medium", "high"}
    hurt = (auc_delta < -tolerance) or (accuracy_delta < -tolerance)

    if alarmed and hurt:
        return "correct alarm"
    if alarmed and not hurt:
        return "FALSE ALARM"
    if not alarmed and hurt:
        return "MISSED IT"
    return "correctly quiet"


def boiling_frog(days: int = 20, batch_rows: int = 2000,
                 train_rows: int = 8000, seed: int = 0) -> pd.DataFrame:
    """Frozen reference versus sliding window, over a slow shift.

    Each "day" is the gradual scenario at a slightly higher intensity: the kind
    of drift that actually happens, where nothing changes noticeably between one
    day and the next.

    Two monitors run side by side. One compares against the frozen training
    reference. The other compares against yesterday, which is the design people
    reach for because it needs no artefact management and adapts to seasonality
    for free.

    The sliding window is nearly blind. By construction it compares two
    adjacent days, and adjacent days are nearly identical no matter how far the
    population has travelled from the training set. Over 60 days it raises one
    alert; the frozen reference raises 56, starting on day 3, while accuracy
    falls from -0.008 to -0.077.

    Not *never*, though, and the difference matters. Whether the sliding window
    catches anything depends entirely on the step size: at 30 days the same
    total shift arrives in twice-as-large daily increments and it fires four
    times. That is the honest statement of the problem — a sliding reference
    does not fail to detect drift, it fails to detect drift *that arrives more
    slowly than its window*. Since you do not know in advance how fast drift
    will arrive, that is not a property you can rely on.
    """
    frame, model, reference, _, thresholds = _setup(train_rows, seed,
                                                    batch_rows=batch_rows)
    frozen = DriftDetector(reference, importance=model.importance,
                           psi_thresholds=thresholds["psi"],
                           js_thresholds=thresholds["jensen_shannon"])

    holdout = production_batch("stable", n=2000, seed=99991)
    baseline = evaluate(model, holdout)

    rows: List[Dict] = []
    yesterday = None

    for day in range(1, days + 1):
        intensity = day / days * 3.0
        batch = production_batch("gradual", n=batch_rows,
                                 seed=5000 + day, intensity=intensity)
        features = batch.drop(columns=["default"])
        performance = evaluate(model, batch)

        frozen_report = frozen.detect(features, performance=performance)

        sliding_severity = "n/a"
        if yesterday is not None:
            sliding_reference = capture(yesterday, metadata={"kind": "sliding"})
            sliding = DriftDetector(sliding_reference,
                                    importance=model.importance,
                                    psi_thresholds=thresholds["psi"],
                                    js_thresholds=thresholds["jensen_shannon"])
            sliding_severity = sliding.detect(features).severity
        yesterday = features

        rows.append({
            "day": day,
            "intensity": round(intensity, 2),
            "frozen_reference": frozen_report.severity,
            "sliding_reference": sliding_severity,
            "roc_auc": round(performance["roc_auc"], 3),
            "auc_delta": round(performance["roc_auc"] - baseline["roc_auc"], 3),
            "accuracy_delta": round(performance["accuracy"] - baseline["accuracy"], 3),
        })

    return pd.DataFrame(rows)


def format_table(frame: pd.DataFrame) -> str:
    return frame.to_string(index=False)


def markdown_table(frame: pd.DataFrame) -> str:
    header = "| " + " | ".join(frame.columns) + " |"
    divider = "|" + "|".join("---" for _ in frame.columns) + "|"
    body = ["| " + " | ".join(str(v) for v in row) + " |"
            for row in frame.itertuples(index=False)]
    return "\n".join([header, divider, *body])

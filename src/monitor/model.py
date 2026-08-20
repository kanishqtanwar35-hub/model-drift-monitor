"""The model being monitored.

Kept deliberately ordinary — a gradient-boosted tree behind a preprocessing
pipeline. The interesting work in this repository is the monitoring, and a
clever model would only make the drift results harder to attribute.

Two choices that are not incidental:

`handle_unknown="infrequent_if_exist"` on the encoder. The default,
`handle_unknown="error"`, raises at inference when a category appears that was
not in the training data — so the *first* thing that happens in the
`new_category` scenario is a 500, not a slightly worse prediction. That is
arguably safer, but it means the drift monitor never gets to see the batch. This
setting lets the request through so the monitor can report on it, which is the
behaviour being demonstrated. In a real deployment which of the two you want is
a decision, and the point is that it *is* a decision.

Feature importances are extracted and passed to the detector, because drift in
the model's most important feature deserves more attention than the same drift
in one it barely uses.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

NUMERIC = ["income", "age", "credit_score", "debt_ratio", "n_recent_queries", "noise"]
CATEGORICAL = ["region", "channel"]


@dataclass
class TrainedModel:
    pipeline: Pipeline
    importance: Dict[str, float]
    feature_names: List[str]

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(frame[self.feature_names])[:, 1]

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(frame) >= 0.5).astype(int)


def build_pipeline(random_state: int = 0) -> Pipeline:
    return Pipeline([
        ("prep", ColumnTransformer([
            ("num", "passthrough", NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                  min_frequency=0.01, sparse_output=False),
             CATEGORICAL),
        ])),
        # Regularised deliberately. An overfitted model is a bad subject for a
        # drift study: it attributes importance to `noise` (which by
        # construction has none), and its training-set score is so far above
        # its production score that "performance dropped" stops meaning
        # anything. Early stopping on a held-out fraction is what keeps the
        # importance ranking trustworthy, and the whole "drift in an
        # unimportant feature does not matter" argument rests on that ranking.
        ("model", HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=15,
            min_samples_leaf=40, l2_regularization=1.0,
            early_stopping=True, validation_fraction=0.15, n_iter_no_change=20,
            random_state=random_state,
        )),
    ])


def permutation_importance(model: Pipeline, X: pd.DataFrame, y: pd.Series,
                           repeats: int = 3, random_state: int = 0
                           ) -> Dict[str, float]:
    """Drop in ROC-AUC when a column is shuffled, normalised to sum to 1.

    Permutation importance rather than the tree's own split-gain importance.
    Gain-based importance is biased toward high-cardinality and continuous
    features — it would rank `noise` above `region` for structural reasons that
    have nothing to do with predictive value, and the whole "drift in an
    unimportant feature does not matter" argument depends on the importance
    ranking being trustworthy.
    """
    rng = np.random.default_rng(random_state)
    baseline = roc_auc_score(y, model.predict_proba(X)[:, 1])

    scores: Dict[str, float] = {}
    for column in X.columns:
        drops = []
        for _ in range(repeats):
            shuffled = X.copy()
            shuffled[column] = rng.permutation(shuffled[column].to_numpy())
            drops.append(baseline - roc_auc_score(y, model.predict_proba(shuffled)[:, 1]))
        scores[column] = float(max(0.0, np.mean(drops)))

    total = sum(scores.values())
    if total <= 0:
        return {k: 0.0 for k in scores}
    return {k: v / total for k, v in scores.items()}


def train(frame: pd.DataFrame, label: str = "default",
          random_state: int = 0) -> TrainedModel:
    X = frame.drop(columns=[label])
    y = frame[label]

    pipeline = build_pipeline(random_state=random_state)
    pipeline.fit(X, y)

    return TrainedModel(
        pipeline=pipeline,
        importance=permutation_importance(pipeline, X, y, random_state=random_state),
        feature_names=list(X.columns),
    )


def evaluate(model: TrainedModel, frame: pd.DataFrame,
             label: str = "default") -> Dict[str, float]:
    """Ground-truth performance.

    In production this is what you do **not** have — labels arrive weeks late,
    or never. It is computed here so the monitor's verdict can be scored against
    what actually happened, which is the only way to show that drift and decay
    are different things.
    """
    y = frame[label]
    probabilities = model.predict_proba(frame)
    predictions = (probabilities >= 0.5).astype(int)

    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        # Brier score is the one to watch when the downstream decision uses the
        # probability rather than the class. A model can keep its accuracy while
        # its probabilities become badly calibrated, and every threshold tuned
        # against the old calibration is then wrong.
        "brier": float(brier_score_loss(y, probabilities)),
        "positive_rate": float(predictions.mean()),
        "n": int(len(frame)),
    }


def save(model: TrainedModel, path) -> None:
    import joblib
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load(path) -> TrainedModel:
    """Load a pickled model.

    joblib is pickle, and **unpickling executes arbitrary code**. This is only
    ever called on a file this project wrote itself, into a directory it
    controls. Loading a model artefact from an untrusted source — a user upload,
    a public bucket, an unauthenticated registry — is remote code execution, not
    a deserialisation convenience.
    """
    import joblib
    return joblib.load(Path(path))

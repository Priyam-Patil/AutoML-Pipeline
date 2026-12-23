"""Iterative confidence-threshold pseudo-label training."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.base import ClassifierMixin, clone

from automl.config.settings import SelfTrainingConfig
from automl.exceptions import DataValidationError, TrainingError


@dataclass(frozen=True)
class SelfTrainingIteration:
    iteration: int
    accepted_samples: int
    remaining_unlabeled: int
    mean_confidence: float | None


@dataclass(frozen=True)
class SelfTrainingResult:
    model: ClassifierMixin
    iterations: tuple[SelfTrainingIteration, ...]
    accepted_total: int
    remaining_unlabeled: int


def self_train_classifier(
    model: ClassifierMixin,
    X_labeled: np.ndarray,
    y_labeled: np.ndarray,
    X_unlabeled: np.ndarray,
    config: SelfTrainingConfig,
) -> SelfTrainingResult:
    """Fit on labeled rows, repeatedly adding confident pseudo-labels."""

    if len(X_labeled) == 0 or len(y_labeled) != len(X_labeled):
        raise DataValidationError("Labeled features and targets must be non-empty and have matching lengths")
    if X_unlabeled.ndim != 2 or X_labeled.ndim != 2:
        raise DataValidationError("Labeled and unlabeled features must be two-dimensional")
    if X_labeled.shape[1] != X_unlabeled.shape[1]:
        raise DataValidationError("Labeled and unlabeled feature counts must match")

    working_X = np.asarray(X_labeled)
    working_y = np.asarray(y_labeled)
    remaining = np.asarray(X_unlabeled)
    current_model = clone(model)
    current_model.fit(working_X, working_y)
    history: list[SelfTrainingIteration] = []

    for iteration in range(1, config.max_iterations + 1):
        if len(remaining) == 0:
            break
        if not hasattr(current_model, "predict_proba"):
            raise TrainingError("Self-training requires a classifier with predict_proba")
        probabilities = current_model.predict_proba(remaining)
        confidence = probabilities.max(axis=1)
        accepted = confidence >= config.confidence_threshold
        accepted_count = int(accepted.sum())
        if accepted_count < config.minimum_samples_per_iteration:
            history.append(SelfTrainingIteration(iteration, 0, len(remaining), None))
            break

        pseudo_labels = current_model.classes_[probabilities[accepted].argmax(axis=1)]
        working_X = np.concatenate((working_X, remaining[accepted]), axis=0)
        working_y = np.concatenate((working_y, pseudo_labels), axis=0)
        remaining = remaining[~accepted]
        current_model = clone(model)
        current_model.fit(working_X, working_y)
        history.append(
            SelfTrainingIteration(
                iteration,
                accepted_count,
                len(remaining),
                float(confidence[accepted].mean()),
            )
        )

    return SelfTrainingResult(current_model, tuple(history), len(working_y) - len(y_labeled), len(remaining))

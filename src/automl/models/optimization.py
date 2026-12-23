"""Validation-only Optuna search for the supported classifiers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import optuna
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from automl.config.settings import OptimizationConfig
from automl.evaluation.metrics import evaluate_classifier
from automl.exceptions import DataValidationError


@dataclass(frozen=True)
class OptimizedCandidate:
    model_name: str
    model: Any
    best_params: dict[str, Any]
    validation_metrics: Any
    best_value: float
    completed_trials: int


def optimize_classifier(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_validation: np.ndarray,
    y_validation: np.ndarray,
    metric: str,
    config: OptimizationConfig,
    random_seed: int,
) -> OptimizedCandidate:
    """Tune one model using training fit and validation scoring only."""

    if model_name not in {"logistic_regression", "random_forest"}:
        raise DataValidationError(f"Unsupported optimization model: {model_name}")

    def build_model(trial: optuna.Trial):
        if model_name == "logistic_regression":
            params = {
                "C": trial.suggest_float("C", 0.01, 10.0, log=True),
                "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
            }
            return LogisticRegression(
                **params, max_iter=1000, random_state=random_seed, solver="lbfgs"
            )
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 200, step=50),
            "max_depth": trial.suggest_categorical("max_depth", [None, 5, 10, 20]),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
        }
        return RandomForestClassifier(**params, random_state=random_seed, n_jobs=1)

    def objective(trial: optuna.Trial) -> float:
        model = build_model(trial)
        model.fit(X_train, y_train)
        scores = evaluate_classifier(model, X_validation, y_validation)
        return scores.get(metric)

    sampler = optuna.samplers.TPESampler(seed=random_seed)
    study = optuna.create_study(direction=config.direction, sampler=sampler)
    study.optimize(
        objective,
        n_trials=config.n_trials,
        timeout=config.timeout_seconds,
        show_progress_bar=False,
    )
    if study.best_trial is None:
        raise RuntimeError(f"No successful optimization trials for {model_name}")

    best_model = build_model_from_params(model_name, study.best_params, random_seed)
    best_model.fit(X_train, y_train)
    validation_metrics = evaluate_classifier(best_model, X_validation, y_validation)
    return OptimizedCandidate(
        model_name=model_name,
        model=best_model,
        best_params=dict(study.best_params),
        validation_metrics=validation_metrics,
        best_value=float(study.best_value),
        completed_trials=len(study.trials),
    )


def build_model_from_params(model_name: str, params: dict[str, Any], random_seed: int):
    if model_name == "logistic_regression":
        return LogisticRegression(**params, max_iter=1000, random_state=random_seed, solver="lbfgs")
    return RandomForestClassifier(**params, random_state=random_seed, n_jobs=1)

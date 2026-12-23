from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from automl.config.settings import OptimizationConfig, Settings
from automl.models.optimization import optimize_classifier
from automl.pipeline import run_pipeline


def test_optimize_logistic_regression_returns_valid_parameters_and_metrics():
    X = np.array([[-2.0], [-1.0], [1.0], [2.0], [-3.0], [3.0]])
    y = np.array([0, 0, 1, 1, 0, 1])
    result = optimize_classifier(
        "logistic_regression", X[:4], y[:4], X[4:], y[4:], "accuracy",
        OptimizationConfig(enabled=True, n_trials=2), 11,
    )
    assert result.best_params["C"] > 0
    assert result.completed_trials == 2
    assert 0 <= result.validation_metrics.accuracy <= 1


def test_optimization_is_reproducible_with_same_seed():
    X = np.array([[-2.0], [-1.0], [1.0], [2.0], [-3.0], [3.0]])
    y = np.array([0, 0, 1, 1, 0, 1])
    options = ("logistic_regression", X[:4], y[:4], X[4:], y[4:], "accuracy", OptimizationConfig(n_trials=3), 42)
    first = optimize_classifier(*options)
    second = optimize_classifier(*options)
    assert first.best_params == second.best_params
    assert first.best_value == second.best_value


def test_optimization_configuration_bounds_are_validated():
    with pytest.raises(ValueError):
        OptimizationConfig(n_trials=0)
    with pytest.raises(ValueError):
        OptimizationConfig(timeout_seconds=0)
    with pytest.raises(ValueError):
        OptimizationConfig(n_trials=101)


def test_pipeline_optimization_scores_validation_rows_not_test_rows(tmp_path, monkeypatch):
    rng = np.random.default_rng(19)
    frame = pd.DataFrame({
        "x": np.r_[rng.normal(-2, .5, 60), rng.normal(2, .5, 60)],
        "target": [0] * 60 + [1] * 60,
    })
    path = tmp_path / "data.csv"
    frame.to_csv(path, index=False)
    settings = Settings(
        data={"target_column": "target"},
        optimization={"enabled": True, "n_trials": 1},
    )
    import automl.models.trainer as trainer
    original = trainer.optimize_classifier
    observed = []

    def track(name, X_train, y_train, X_validation, y_validation, *args):
        observed.append((len(y_train), len(y_validation)))
        return original(name, X_train, y_train, X_validation, y_validation, *args)

    monkeypatch.setattr(trainer, "optimize_classifier", track)
    result = run_pipeline(settings, path)
    assert observed == [(72, 24), (72, 24)]
    assert set(result.training.optimized_candidates) == {"logistic_regression", "random_forest"}
    assert result.training.best_model_name in result.training.validation_results


def test_random_forest_optimizer_runs_with_bounded_cpu_configuration():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])
    result = optimize_classifier(
        "random_forest", X[:3], y[:3], X[3:], y[3:], "accuracy",
        OptimizationConfig(n_trials=1), 3,
    )
    assert result.model.n_jobs == 1

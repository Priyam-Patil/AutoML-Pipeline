from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from automl.config.settings import SelfTrainingConfig, Settings
from automl.exceptions import DataValidationError
from automl.models.self_training import self_train_classifier
from automl.pipeline import run_pipeline


def test_self_training_accepts_confident_rows_and_reports_iterations():
    result = self_train_classifier(
        LogisticRegression(), np.array([[-2.0], [-1.0], [1.0], [2.0]]),
        np.array([0, 0, 1, 1]), np.array([[-3.0], [3.0], [0.0]]),
        SelfTrainingConfig(confidence_threshold=0.75, max_iterations=4),
    )
    assert result.accepted_total >= 2
    assert result.remaining_unlabeled < 3
    assert result.iterations[0].accepted_samples >= 2


def test_high_threshold_stops_when_no_samples_are_confident():
    result = self_train_classifier(
        LogisticRegression(), np.array([[-1.0], [1.0]]), np.array([0, 1]),
        np.array([[0.0]]), SelfTrainingConfig(confidence_threshold=1.0, max_iterations=3),
    )
    assert result.accepted_total == 0
    assert result.remaining_unlabeled == 1
    assert len(result.iterations) == 1


@pytest.mark.parametrize("X,y,U", [
    (np.empty((0, 1)), np.array([]), np.ones((1, 1))),
    (np.ones((2, 1)), np.array([0]), np.ones((1, 1))),
    (np.ones((2, 1)), np.array([0, 1]), np.ones((1, 2))),
])
def test_invalid_self_training_inputs_are_rejected(X, y, U):
    with pytest.raises(DataValidationError):
        self_train_classifier(LogisticRegression(), X, y, U, SelfTrainingConfig())


def test_pipeline_pseudo_labels_only_training_rows_and_evaluates_holdouts(tmp_path, monkeypatch):
    rng = np.random.default_rng(17)
    labeled = pd.DataFrame({
        "x": np.r_[rng.normal(-2, .4, 60), rng.normal(2, .4, 60)],
        "kind": ["a"] * 60 + ["b"] * 60,
        "target": ["n"] * 60 + ["p"] * 60,
    })
    unlabeled = pd.DataFrame({"x": [-4.0, 4.0, 0.0], "kind": ["a", "b", "a"]})
    labeled_path, unlabeled_path = tmp_path / "labeled.csv", tmp_path / "unlabeled.csv"
    labeled.to_csv(labeled_path, index=False)
    unlabeled.to_csv(unlabeled_path, index=False)
    settings = Settings(data={"target_column": "target"}, self_training={"confidence_threshold": 0.7})

    import automl.pipeline as pipeline_module
    seen_lengths = []
    original = pipeline_module.self_train_classifier

    def observed(model, X_labeled, y_labeled, X_unlabeled, config):
        seen_lengths.append(len(y_labeled))
        return original(model, X_labeled, y_labeled, X_unlabeled, config)

    monkeypatch.setattr(pipeline_module, "self_train_classifier", observed)
    result = run_pipeline(settings, labeled_path, unlabeled_path)
    assert seen_lengths == [72]
    assert result.self_training is not None
    assert result.self_training_test_metrics is not None
    assert result.baseline_validation_metrics is not None


def test_pipeline_rejects_unlabeled_csv_with_target(tmp_path):
    labeled = pd.DataFrame({"x": np.arange(60), "target": [0, 1] * 30})
    labeled_path, unlabeled_path = tmp_path / "labeled.csv", tmp_path / "unlabeled.csv"
    labeled.to_csv(labeled_path, index=False)
    labeled.to_csv(unlabeled_path, index=False)
    with pytest.raises(ValueError, match="must not contain the target"):
        run_pipeline(Settings(), labeled_path, unlabeled_path)

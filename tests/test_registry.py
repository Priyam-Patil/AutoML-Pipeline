from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from automl.exceptions import DataValidationError, ModelArtifactError
from automl.models.registry import list_model_versions, load_model_version, predict_with_artifact, save_model_version


def _saved(tmp_path):
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])
    transformer = StandardScaler().fit(X)
    model = LogisticRegression().fit(transformer.transform(X), y)
    version = save_model_version(
        tmp_path / "registry", "logistic_regression", model, transformer,
        {"feature_schema": {"columns": ["x"], "target_column": "target"},
         "hyperparameters": model.get_params(), "validation_metrics": {"accuracy": 1.0},
         "test_metrics": {"accuracy": 1.0}},
    )
    return tmp_path / "registry", version, model, transformer


def test_save_load_and_prediction_are_consistent(tmp_path):
    root, version, model, transformer = _saved(tmp_path)
    payload, metadata = load_model_version(root, version)
    frame = pd.DataFrame({"x": [0.25, 2.5]})
    expected = model.predict(transformer.transform(frame[["x"]]))
    actual = predict_with_artifact(payload, metadata, frame)
    np.testing.assert_array_equal(actual, expected)


def test_versions_are_unique_and_listed_with_json_metadata(tmp_path):
    root, first, _, _ = _saved(tmp_path)
    second = save_model_version(root, "logistic_regression", *_saved_payload(), {"feature_schema": {"columns": ["x"]}})
    entries = list_model_versions(root)
    assert first != second
    assert {item["version"] for item in entries} == {first, second}
    metadata = json.loads((root / "logistic_regression" / first / "metadata.json").read_text())
    assert metadata["model_name"] == "logistic_regression"
    assert metadata["feature_schema"]["columns"] == ["x"]


def _saved_payload():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])
    transformer = StandardScaler().fit(X)
    model = LogisticRegression().fit(transformer.transform(X), y)
    return model, transformer


def test_prediction_rejects_missing_and_extra_columns(tmp_path):
    root, version, _, _ = _saved(tmp_path)
    payload, metadata = load_model_version(root, version)
    with pytest.raises(DataValidationError):
        predict_with_artifact(payload, metadata, pd.DataFrame({"other": [1]}))


def test_load_rejects_unregistered_or_traversal_version(tmp_path):
    root, _, _, _ = _saved(tmp_path)
    with pytest.raises(DataValidationError):
        load_model_version(root, "../outside")
    with pytest.raises(ModelArtifactError):
        load_model_version(root, "unknown")

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import automl.api.app as api
from automl.config.settings import Settings
from automl.exceptions import DataValidationError
from automl.models.registry import load_model_version, save_model_version, list_model_versions
from automl.monitoring import analyze_drift, evaluate_labeled_data, monitoring_summary, record_prediction_activity, summarize_features
from automl.pipeline import run_pipeline
from automl.retraining import ensure_independent, retrain_and_compare


def dataset(seed=7, n=120, shift=0):
    rng = np.random.default_rng(seed)
    y = np.array(["no"] * (n // 2) + ["yes"] * (n // 2))
    return pd.DataFrame({"signal": np.r_[rng.normal(-2 + shift, .5, n // 2), rng.normal(2 + shift, .5, n // 2)],
                         "kind": ["a"] * (n // 2) + ["b"] * (n // 2), "target": y})


def trained(tmp_path):
    frame = dataset()
    path = tmp_path / "labeled.csv"
    frame.to_csv(path, index=False)
    settings = Settings(data={"target_column": "target"}, registry={"path": tmp_path / "registry"})
    result = run_pipeline(settings, path)
    schema = result.preprocessing.feature_metadata
    version = save_model_version(settings.registry.path, result.training.best_model_name, result.training.best_model,
        result.preprocessing.preprocessor, {
            "feature_schema": {"columns": schema.numerical_columns + schema.categorical_columns, "target_column": "target"},
            "training_reference": result.preprocessing.training_reference,
            "test_metrics": result.training.test_metrics.as_dict(),
        })
    payload, metadata = load_model_version(settings.registry.path, version)
    return settings, payload, metadata


def test_training_reference_and_drift_are_real(tmp_path):
    settings, _, metadata = trained(tmp_path)
    reference = metadata["training_reference"]
    assert reference["row_count"] == 72
    assert reference["columns"]["signal"]["kind"] == "numeric"
    new = dataset(11, 30, shift=4).drop(columns="target")
    new.loc[0:5, "signal"] = np.nan
    new.loc[0:5, "kind"] = "new"
    report = analyze_drift(reference, new, .1)
    assert report["drift_detected"]
    assert report["features"]["kind"]["unseen_categories"] == ["new"]
    assert report["features"]["signal"]["missing_rate_change"] > .1
    assert report["features"]["signal"]["standardized_mean_change"] > .1
    with pytest.raises(DataValidationError):
        analyze_drift(reference, new.drop(columns="kind"))
    assert monitoring_summary(settings.registry.path, metadata)["activity"]["prediction_count"] == 0


def test_activity_and_measured_performance(tmp_path):
    settings, payload, metadata = trained(tmp_path)
    activity = record_prediction_activity(settings.registry.path, metadata, 3, .8)
    assert activity["prediction_count"] == 3
    assert activity["mean_confidence"] == pytest.approx(.8)
    assert activity["last_prediction_at"]
    evaluation = dataset(21, 20)
    measured = evaluate_labeled_data(payload, metadata, evaluation)
    assert measured["rows"] == 20
    assert measured["metrics"]["accuracy"] == 1
    with pytest.raises(DataValidationError):
        evaluate_labeled_data(payload, metadata, evaluation.drop(columns="target"))
    with pytest.raises(DataValidationError):
        evaluate_labeled_data(payload, metadata, evaluation.head(4))


def test_retrain_compares_without_replacing_and_rejects_overlap(tmp_path):
    settings, payload, metadata = trained(tmp_path)
    training, independent = dataset(13), dataset(29, 30)
    training_path, evaluation_path = tmp_path / "new.csv", tmp_path / "eval.csv"
    training.to_csv(training_path, index=False)
    independent.to_csv(evaluation_path, index=False)
    comparison = retrain_and_compare(payload, metadata, training_path, evaluation_path, settings)
    assert comparison.evaluation_rows == 30
    assert comparison.recommendation in {"candidate", "incumbent"}
    assert set(comparison.candidate_metrics) == {"accuracy", "precision", "recall", "f1"}
    assert len(list_model_versions(settings.registry.path)) == 1
    with pytest.raises(DataValidationError, match="shares feature rows"):
        ensure_independent(training, training.head(10), "target")


def test_retraining_supports_optimization_and_self_training(tmp_path):
    settings, payload, metadata = trained(tmp_path)
    training_path, evaluation_path, unlabeled_path = tmp_path / "new.csv", tmp_path / "eval.csv", tmp_path / "unlabeled.csv"
    dataset(13).to_csv(training_path, index=False)
    dataset(29, 30).to_csv(evaluation_path, index=False)
    dataset(44, 12).drop(columns="target").to_csv(unlabeled_path, index=False)
    combined_settings = settings.model_copy(update={
        "optimization": settings.optimization.model_copy(update={"enabled": True, "n_trials": 1}),
        "self_training": settings.self_training.model_copy(update={"enabled": True, "confidence_threshold": .7, "max_iterations": 2}),
    })
    comparison = retrain_and_compare(payload, metadata, training_path, evaluation_path, combined_settings, unlabeled_path)
    assert comparison.result.training.optimized_candidates
    assert comparison.result.self_training is not None
    assert comparison.evaluation_rows == 30
    assert len(list_model_versions(settings.registry.path)) == 1


def test_api_monitoring_retraining_and_version_comparison(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "REGISTRY_PATH", tmp_path / "api-registry")
    api._runs.clear()
    api._retraining.clear()
    client = TestClient(api.app)
    labeled = dataset().to_csv(index=False).encode()
    run = client.post("/train", files={"labeled": ("train.csv", labeled)}).json()
    saved = client.post(f"/runs/{run['run_id']}/save")
    assert saved.status_code == 200, saved.text
    version = saved.json()["version"]
    assert client.get(f"/models/{version}/monitoring").json()["has_training_reference"]
    features = dataset(32, 20, shift=5).drop(columns="target").to_csv(index=False).encode()
    drift = client.post(f"/models/{version}/drift", files={"features": ("new.csv", features)})
    assert drift.status_code == 200 and drift.json()["drift_detected"]
    eval_bytes = dataset(29, 30).to_csv(index=False).encode()
    measured = client.post(f"/models/{version}/evaluate", files={"labeled": ("eval.csv", eval_bytes)})
    assert measured.status_code == 200 and measured.json()["rows"] == 30
    prediction = client.post(f"/models/{version}/predict", json={"rows": [{"signal": -2, "kind": "a"}]})
    assert prediction.status_code == 200
    assert client.get(f"/models/{version}/monitoring").json()["activity"]["prediction_count"] == 1
    newer = dataset(13).to_csv(index=False).encode()
    retrained = client.post(f"/models/{version}/retrain", files={"labeled": ("new.csv", newer), "evaluation": ("eval.csv", eval_bytes)})
    assert retrained.status_code == 200, retrained.text
    assert retrained.json()["activated"] is False
    assert client.get(f"/retraining/{retrained.json()['run_id']}").status_code == 200
    assert len(client.get("/models").json()) == 1
    new_version = client.post(f"/runs/{retrained.json()['run_id']}/save").json()["version"]
    assert new_version != version
    compared = client.post("/models/compare-versions", data={"first": version, "second": new_version}, files={"evaluation": ("eval.csv", eval_bytes)})
    assert compared.status_code == 200, compared.text
    assert compared.json()["evaluation_rows"] == 30
    assert client.get("/models/missing/monitoring").status_code == 404
    assert client.post(f"/models/{version}/drift", files={"features": ("bad.csv", b"wrong\n1\n")}).status_code == 400
    assert client.post(f"/models/{version}/evaluate", files={"labeled": ("small.csv", dataset(4, 4).to_csv(index=False).encode())}).status_code == 400
    overlap = client.post(f"/models/{version}/retrain", files={"labeled": ("new.csv", newer), "evaluation": ("same.csv", newer)})
    assert overlap.status_code == 400
    assert "independent" in overlap.json()["detail"]
    assert client.get("/retraining/missing").status_code == 404

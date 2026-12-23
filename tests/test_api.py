from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import automl.api.app as api_module


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api_module, "REGISTRY_PATH", tmp_path / "registry")
    api_module._runs.clear()
    return TestClient(api_module.app)


def _csv_data():
    rng = np.random.default_rng(31)
    labeled = pd.DataFrame({
        "signal": np.r_[rng.normal(-2, .4, 60), rng.normal(2, .4, 60)],
        "kind": ["a"] * 60 + ["b"] * 60,
        "target": ["no"] * 60 + ["yes"] * 60,
    })
    unlabeled = pd.DataFrame({"signal": [-3., 3.], "kind": ["a", "b"]})
    return labeled.to_csv(index=False).encode(), unlabeled.to_csv(index=False).encode()


def test_info_health_and_documentation(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/").json()["scope"] == "trusted local demonstration"
    assert client.get("/docs").status_code == 200
    assert client.get("/redoc").status_code == 200
    assert "/train" in client.get("/openapi.json").json()["paths"]


def test_validate_train_save_list_and_predict(client):
    labeled, unlabeled = _csv_data()
    valid = client.post("/datasets/validate", files={"labeled": ("data.csv", labeled)}, data={"target": "target"})
    assert valid.status_code == 200
    assert valid.json()["rows"] == 120

    trained = client.post("/train", files={"labeled": ("data.csv", labeled)}, data={"target": "target"})
    assert trained.status_code == 200, trained.text
    run = trained.json()
    assert run["selected_model"] in run["validation_models"]
    assert 0 <= run["test_metrics"]["accuracy"] <= 1
    assert client.get(f"/runs/{run['run_id']}").status_code == 200

    saved = client.post(f"/runs/{run['run_id']}/save")
    assert saved.status_code == 200, saved.text
    version = saved.json()["version"]
    assert len(client.get("/models").json()) == 1
    assert client.get(f"/models/{version}").json()["feature_schema"]["target_column"] == "target"
    prediction = client.post(f"/models/{version}/predict", json={"rows": [{"signal": -3.0, "kind": "a"}]})
    assert prediction.status_code == 200, prediction.text
    assert len(prediction.json()["predictions"]) == 1
    batch = client.post(f"/models/{version}/predict-csv", files={"features": ("new.csv", unlabeled)})
    assert batch.status_code == 200, batch.text
    assert len(batch.json()["predictions"]) == 2


def test_optimization_and_self_training(client):
    labeled, unlabeled = _csv_data()
    response = client.post(
        "/train",
        files={"labeled": ("labeled.csv", labeled), "unlabeled": ("unlabeled.csv", unlabeled)},
        data={"target": "target", "optimize": "true", "trials": "1", "self_training": "true", "confidence_threshold": "0.7"},
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert set(result["optimized_parameters"]) == {"logistic_regression", "random_forest"}
    assert result["self_training"]["accepted_total"] >= 0


def test_invalid_uploads_limits_and_prediction_schema(client):
    labeled, _ = _csv_data()
    assert client.post("/datasets/validate", files={"labeled": ("bad.txt", labeled)}).status_code == 400
    assert client.post("/datasets/validate", files={"labeled": ("large.csv", b"x" * (api_module.MAX_UPLOAD_BYTES + 1))}).status_code == 413
    assert client.post("/datasets/validate", files={"labeled": ("bad.csv", b"x,target\n1,\xff")}).status_code == 400
    assert client.post("/train", files={"labeled": ("data.csv", labeled)}, data={"trials": "11"}).status_code == 422
    assert client.post("/train", files={"labeled": ("data.csv", labeled)}, data={"self_training": "true"}).status_code == 400
    assert client.post("/datasets/validate", files={"labeled": ("data.csv", labeled)}, data={"target": "missing"}).status_code == 400
    trained = client.post("/train", files={"labeled": ("data.csv", labeled)})
    version = client.post(f"/runs/{trained.json()['run_id']}/save").json()["version"]
    assert client.post(f"/models/{version}/predict", json={"rows": [{"other": 1}]}).status_code == 400
    assert client.post(f"/models/{version}/predict-csv", files={"features": ("bad.csv", b"other\n1\n")}).status_code == 400
    assert client.get("/models/unknown").status_code == 404
    assert client.post("/models/unknown/predict", json={"rows": [{"x": 1}]}).status_code == 404
    assert client.get("/runs/unknown").status_code == 404

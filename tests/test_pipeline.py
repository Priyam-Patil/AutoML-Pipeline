from __future__ import annotations

import numpy as np
import pandas as pd

from automl.__main__ import main
from automl.config.settings import Settings
from automl.pipeline import format_pipeline_result, run_pipeline


def _dataset() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    return pd.DataFrame(
        {
            "signal": np.r_[rng.normal(-2, 0.4, 60), rng.normal(2, 0.4, 60)],
            "group": ["left"] * 60 + ["right"] * 60,
            "target": ["no"] * 60 + ["yes"] * 60,
        }
    )


def test_run_pipeline_integrates_csv_validation_and_model_training(tmp_path):
    data_path = tmp_path / "classification.csv"
    _dataset().to_csv(data_path, index=False)
    settings = Settings(
        project={"random_seed": 7},
        data={"target_column": "target", "test_size": 0.2, "validation_size": 0.2},
    )

    result = run_pipeline(settings, data_path)

    assert result.data_validation.metadata.row_count == 120
    assert len(result.preprocessing.y_train) == 72
    assert len(result.preprocessing.y_validation) == 24
    assert len(result.preprocessing.y_test) == 24
    assert set(result.training.validation_results) == {"logistic_regression", "random_forest"}
    assert result.training.best_model_name in result.training.trained_models
    assert 0 <= result.training.test_metrics.accuracy <= 1
    assert "target" not in result.preprocessing.feature_metadata.transformed_feature_names


def test_cli_accepts_csv_and_target_overrides_and_prints_results(tmp_path, monkeypatch, capsys):
    data_path = tmp_path / "classification.csv"
    _dataset().to_csv(data_path, index=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "sys.argv",
        ["automl", "--config", str(tmp_path / "missing.yaml"), "--data", str(data_path), "--target", "target"],
    )

    assert main() == 0
    output = capsys.readouterr().out
    assert "Validation comparison" in output
    assert "Selected model:" in output
    assert "Held-out test metrics:" in output
    assert "logistic_regression" in output
    assert "random_forest" in output


def test_result_formatter_shows_validation_comparison_and_test_metrics(tmp_path):
    data_path = tmp_path / "classification.csv"
    _dataset().to_csv(data_path, index=False)
    settings = Settings(data={"target_column": "target"})
    result = run_pipeline(settings, data_path)

    output = format_pipeline_result(result, settings.training.metric)

    assert "Validation comparison (selection metric: accuracy)" in output
    assert "Held-out test metrics:" in output

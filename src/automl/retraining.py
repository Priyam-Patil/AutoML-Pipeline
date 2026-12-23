"""User-triggered retraining and independent, labeled model comparison."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from automl.config.settings import Settings
from automl.data import load_csv_data
from automl.exceptions import DataValidationError
from automl.models.registry import predict_with_artifact
from automl.monitoring import evaluate_labeled_data
from automl.pipeline import PipelineResult, run_pipeline


@dataclass(frozen=True)
class RetrainingComparison:
    result: PipelineResult
    incumbent_metrics: dict[str, float]
    candidate_metrics: dict[str, float]
    recommendation: str
    reason: str
    evaluation_rows: int


def ensure_independent(training: pd.DataFrame, evaluation: pd.DataFrame, target: str) -> None:
    """Reject shared feature rows so the comparison set stays outside training."""
    if target not in training or target not in evaluation:
        raise DataValidationError("Both training and evaluation CSVs need the target column")
    columns = [name for name in training if name != target]
    if set(columns) != set(evaluation.columns) - {target}:
        raise DataValidationError("Training and evaluation feature schemas differ")
    if len(evaluation) < 5 or evaluation[target].isna().any():
        raise DataValidationError("Independent evaluation needs at least five labeled rows")
    train_rows = set(pd.util.hash_pandas_object(training[columns], index=False))
    eval_rows = set(pd.util.hash_pandas_object(evaluation[columns], index=False))
    if train_rows & eval_rows:
        raise DataValidationError("Evaluation shares feature rows with training; provide an independent dataset")


def compare_predictions(payload: dict, metadata: dict, evaluation: pd.DataFrame) -> dict[str, float]:
    return evaluate_labeled_data(payload, metadata, evaluation)["metrics"]


def retrain_and_compare(
    incumbent_payload: dict,
    incumbent_metadata: dict,
    training_path: str | Path,
    evaluation_path: str | Path,
    settings: Settings,
    unlabeled_path: str | Path | None = None,
) -> RetrainingComparison:
    """Train a candidate; score both models on one untouched evaluation CSV."""
    if settings.target_column != incumbent_metadata.get("feature_schema", {}).get("target_column"):
        raise DataValidationError("Retraining target must match the incumbent model")
    training = load_csv_data(settings, training_path)
    evaluation = load_csv_data(settings, evaluation_path)
    ensure_independent(training, evaluation, settings.target_column)
    if unlabeled_path is not None:
        unlabeled = load_csv_data(settings, unlabeled_path)
        columns = [name for name in evaluation if name != settings.target_column]
        if set(columns) != set(unlabeled.columns):
            raise DataValidationError("Unlabeled feature schema differs from evaluation data")
        if set(pd.util.hash_pandas_object(unlabeled[columns], index=False)) & set(pd.util.hash_pandas_object(evaluation[columns], index=False)):
            raise DataValidationError("Evaluation shares feature rows with unlabeled data")
    result = run_pipeline(settings, training_path, unlabeled_path)
    candidate_model = result.self_training.model if result.self_training else result.training.best_model
    schema = result.preprocessing.feature_metadata
    candidate_payload = {"model": candidate_model, "preprocessor": result.preprocessing.preprocessor}
    candidate_metadata = {"feature_schema": {"columns": schema.numerical_columns + schema.categorical_columns,
                                                "target_column": settings.target_column}}
    incumbent_metrics = compare_predictions(incumbent_payload, incumbent_metadata, evaluation)
    candidate_metrics = compare_predictions(candidate_payload, candidate_metadata, evaluation)
    metric = settings.training.metric
    if metric not in candidate_metrics:
        raise DataValidationError(f"Unsupported comparison metric: {metric}")
    candidate_wins = candidate_metrics[metric] > incumbent_metrics[metric]
    recommendation = "candidate" if candidate_wins else "incumbent"
    reason = (f"Independent evaluation {metric}: candidate {candidate_metrics[metric]:.4f}, "
              f"incumbent {incumbent_metrics[metric]:.4f}. "
              + ("Candidate scores higher; save it as a new version only after review." if candidate_wins
                 else "Incumbent scores at least as high; keep the current version."))
    return RetrainingComparison(result, incumbent_metrics, candidate_metrics, recommendation, reason, len(evaluation))

"""End-to-end orchestration for the tabular classification workflow."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from automl.config.settings import Settings
from automl.data import DataValidationResult, load_csv_data, validate_dataset
from automl.models.trainer import TrainingResult, train_models
from automl.models.self_training import SelfTrainingResult, self_train_classifier
from automl.evaluation.metrics import ClassificationMetrics, evaluate_classifier
from automl.preprocessing import PreprocessingResult, preprocess_dataset


@dataclass(frozen=True)
class PipelineResult:
    """Outputs from one complete training and evaluation run."""

    data_validation: DataValidationResult
    preprocessing: PreprocessingResult
    training: TrainingResult
    self_training: SelfTrainingResult | None = None
    self_training_validation_metrics: ClassificationMetrics | None = None
    self_training_test_metrics: ClassificationMetrics | None = None
    baseline_validation_metrics: ClassificationMetrics | None = None


def run_pipeline(
    settings: Settings,
    data_path: str | Path | None = None,
    unlabeled_path: str | Path | None = None,
) -> PipelineResult:
    """Load, validate, preprocess, train, select, and evaluate a CSV dataset."""

    selected_path = Path(data_path) if data_path is not None else settings.data.input_path
    data_frame = load_csv_data(settings, selected_path)
    validation = validate_dataset(
        data_frame,
        target_column=settings.target_column,
        source_path=selected_path,
    )
    preprocessing = preprocess_dataset(data_frame, settings)
    training = train_models(preprocessing, settings)
    if unlabeled_path is None:
        return PipelineResult(validation, preprocessing, training)

    unlabeled_frame = load_csv_data(settings, unlabeled_path)
    if settings.target_column in unlabeled_frame.columns:
        raise ValueError("Unlabeled CSV must not contain the target column")
    expected = set(preprocessing.feature_metadata.numerical_columns + preprocessing.feature_metadata.categorical_columns)
    actual = set(unlabeled_frame.columns)
    if actual != expected:
        raise ValueError(f"Unlabeled CSV feature columns must match labeled data. Missing={sorted(expected-actual)}, extra={sorted(actual-expected)}")
    unlabeled_features = preprocessing.preprocessor.transform(
        unlabeled_frame[preprocessing.feature_metadata.numerical_columns + preprocessing.feature_metadata.categorical_columns]
    )
    self_training = self_train_classifier(
        training.best_model,
        preprocessing.X_train,
        preprocessing.y_train.to_numpy(),
        unlabeled_features,
        settings.self_training,
    )
    baseline_validation = training.validation_results[training.best_model_name]
    self_validation = evaluate_classifier(
        self_training.model, preprocessing.X_validation, preprocessing.y_validation.to_numpy()
    )
    self_test = evaluate_classifier(
        self_training.model, preprocessing.X_test, preprocessing.y_test.to_numpy()
    )
    return PipelineResult(
        validation, preprocessing, training, self_training, self_validation, self_test, baseline_validation
    )


def format_pipeline_result(result: PipelineResult, metric: str) -> str:
    """Format a concise human-readable comparison and final evaluation."""

    preprocessing = result.preprocessing
    training = result.training
    lines = [
        "AutoML-X classification run",
        f"Rows: {result.data_validation.metadata.row_count}",
        "Split sizes: "
        f"train={len(preprocessing.y_train)}, "
        f"validation={len(preprocessing.y_validation)}, "
        f"test={len(preprocessing.y_test)}",
        f"Transformed features ({len(preprocessing.feature_metadata.transformed_feature_names)}): "
        + ", ".join(preprocessing.feature_metadata.transformed_feature_names),
        f"Validation comparison (selection metric: {metric})",
    ]
    for model_name, metrics in training.validation_results.items():
        lines.append(
            f"  {model_name}: "
            + ", ".join(f"{name}={value:.4f}" for name, value in metrics.as_dict().items())
        )
    for model_name, candidate in training.optimized_candidates.items():
        lines.append(
            f"  {model_name}_optimized best parameters: {candidate.best_params}; "
            f"trials={candidate.completed_trials}; "
            f"best {metric}={candidate.best_value:.4f}"
        )
    for model_name, error in training.failed_models.items():
        lines.append(f"  {model_name}: FAILED ({error})")
    lines.extend(
        [
            f"Selected model: {training.best_model_name}",
            "Held-out test metrics: "
            + ", ".join(
                f"{name}={value:.4f}"
                for name, value in training.test_metrics.as_dict().items()
            ),
        ]
    )
    if result.data_validation.warnings:
        lines.append("Data warnings:")
        lines.extend(f"  - {warning}" for warning in result.data_validation.warnings)
    if result.self_training is not None:
        lines.append("Self-training iterations:")
        for item in result.self_training.iterations:
            lines.append(
                f"  iteration {item.iteration}: accepted={item.accepted_samples}, "
                f"remaining={item.remaining_unlabeled}, mean_confidence="
                f"{item.mean_confidence if item.mean_confidence is not None else 'n/a'}"
            )
        lines.append(f"Pseudo-labeled total: {result.self_training.accepted_total}")
        lines.append(f"Unlabeled remaining: {result.self_training.remaining_unlabeled}")
        lines.append(
            "Baseline validation: " + ", ".join(
                f"{k}={v:.4f}" for k, v in result.baseline_validation_metrics.as_dict().items()
            )
        )
        lines.append(
            "Self-training validation: " + ", ".join(
                f"{k}={v:.4f}" for k, v in result.self_training_validation_metrics.as_dict().items()
            )
        )
        lines.append(
            "Self-training held-out test: " + ", ".join(
                f"{k}={v:.4f}" for k, v in result.self_training_test_metrics.as_dict().items()
            )
        )
        if training.best_model_name.endswith("_optimized"):
            lines.append("Self-training initialized from the selected optimized estimator.")
    return "\n".join(lines)

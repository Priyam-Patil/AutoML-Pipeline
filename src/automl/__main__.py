"""Command-line entry point for the complete AutoML-X pipeline."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from automl.config.settings import OptimizationConfig, SelfTrainingConfig, load_settings
from automl.exceptions import AutoMLError
from automl.logging_config import configure_logging
from automl.pipeline import format_pipeline_result, run_pipeline
from automl.data import load_csv_data
from automl.models.registry import list_model_versions, load_model_version, predict_with_artifact, save_model_version
from automl.monitoring import prediction_confidence, record_prediction_activity


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate AutoML-X classifiers.")
    parser.add_argument("--config", type=Path, help="YAML settings file (default: configs/config.yaml)")
    parser.add_argument("--data", type=Path, help="Input CSV path (overrides configured input_path)")
    parser.add_argument("--target", help="Target column (overrides configured target_column)")
    parser.add_argument("--metric", choices=("accuracy", "precision", "recall", "f1"), help="Validation selection metric")
    parser.add_argument("--self-training", action="store_true", help="Enable confidence-based self-training")
    parser.add_argument("--unlabeled-data", type=Path, help="Unlabeled feature-only CSV for self-training")
    parser.add_argument("--confidence-threshold", type=float, help="Minimum predicted class probability (0 to 1)")
    parser.add_argument("--max-iterations", type=int, help="Maximum pseudo-label/retraining rounds")
    parser.add_argument("--optimize", action="store_true", help="Tune both supported classifiers with Optuna")
    parser.add_argument("--trials", type=int, help="Optuna trials per classifier (default: 5)")
    parser.add_argument("--optimization-timeout", type=int, help="Optional seconds allowed per classifier")
    parser.add_argument("--save-model", action="store_true", help="Save the selected model and fitted preprocessor")
    parser.add_argument("--model-name", help="Artifact registry name (default: selected model name)")
    parser.add_argument("--list-models", action="store_true", help="List locally registered model versions")
    parser.add_argument("--predict-version", help="Predict using a locally registered model version")
    parser.add_argument("--prediction-data", type=Path, help="Feature-only CSV for --predict-version")
    args = parser.parse_args()

    configure_logging()
    try:
        settings = load_settings(args.config)
        if args.list_models:
            entries = list_model_versions(settings.registry.path, args.model_name)
            if not entries:
                print("No registered model versions found.")
            for entry in entries:
                print(f"{entry['model_name']} {entry['version']} {entry['created_at']}")
            return 0
        if args.predict_version:
            if not args.prediction_data:
                parser.error("--predict-version requires --prediction-data")
            payload, metadata = load_model_version(settings.registry.path, args.predict_version, args.model_name)
            features = load_csv_data(settings, args.prediction_data)
            predictions = predict_with_artifact(payload, metadata, features)
            record_prediction_activity(settings.registry.path, metadata, len(predictions), prediction_confidence(payload, metadata, features))
            print("Predictions:")
            for prediction in predictions:
                print(prediction)
            return 0
        if args.target:
            settings = settings.model_copy(update={
                "data": settings.data.model_copy(update={"target_column": args.target})
            })
        if args.metric:
            settings = settings.model_copy(update={
                "training": settings.training.model_copy(update={"metric": args.metric})
            })
        if args.confidence_threshold is not None or args.max_iterations is not None:
            settings = settings.model_copy(update={
                "self_training": SelfTrainingConfig(
                    confidence_threshold=(args.confidence_threshold
                                          if args.confidence_threshold is not None
                                          else settings.self_training.confidence_threshold),
                    max_iterations=(args.max_iterations
                                    if args.max_iterations is not None
                                    else settings.self_training.max_iterations),
                    minimum_samples_per_iteration=settings.self_training.minimum_samples_per_iteration,
                )
            })
        if args.optimize or args.trials is not None or args.optimization_timeout is not None:
            settings = settings.model_copy(update={
                "optimization": OptimizationConfig(
                    enabled=True,
                    n_trials=args.trials if args.trials is not None else settings.optimization.n_trials,
                    timeout_seconds=(args.optimization_timeout if args.optimization_timeout is not None else settings.optimization.timeout_seconds),
                    direction=settings.optimization.direction,
                )
            })
        if args.self_training and not args.unlabeled_data:
            parser.error("--self-training requires --unlabeled-data")
        if args.unlabeled_data and not args.self_training:
            parser.error("--unlabeled-data requires --self-training")
        result = run_pipeline(settings, args.data, args.unlabeled_data if args.self_training else None)
        print(format_pipeline_result(result, settings.training.metric))
        if args.save_model:
            model = result.self_training.model if result.self_training else result.training.best_model
            model_name = args.model_name or result.training.best_model_name
            candidate_name = result.training.best_model_name.removesuffix("_optimized")
            optimized = result.training.optimized_candidates.get(candidate_name) if result.training.best_model_name.endswith("_optimized") else None
            metrics = result.self_training_test_metrics or result.training.test_metrics
            version = save_model_version(
                settings.registry.path,
                model_name,
                model,
                result.preprocessing.preprocessor,
                {
                    "feature_schema": {
                        "columns": result.preprocessing.feature_metadata.numerical_columns + result.preprocessing.feature_metadata.categorical_columns,
                        "numerical_columns": result.preprocessing.feature_metadata.numerical_columns,
                        "categorical_columns": result.preprocessing.feature_metadata.categorical_columns,
                        "target_column": settings.target_column,
                    },
                    "selected_model": result.training.best_model_name,
                    "hyperparameters": optimized.best_params if optimized else model.get_params(deep=False),
                    "selection_metric": settings.training.metric,
                    "training_reference": result.preprocessing.training_reference,
                    "validation_metrics": (result.self_training_validation_metrics or result.training.validation_results[result.training.best_model_name]).as_dict(),
                    "test_metrics": metrics.as_dict(),
                    "optimization": settings.optimization.model_dump() if optimized else None,
                    "self_training": ({"config": settings.self_training.model_dump(), "accepted_pseudo_labels": result.self_training.accepted_total, "remaining_unlabeled": result.self_training.remaining_unlabeled, "iterations": [item.__dict__ for item in result.self_training.iterations]} if result.self_training else None),
                },
            )
            print(f"Saved model version: {model_name}/{version}")
        return 0
    except (AutoMLError, OSError, ValueError) as exc:
        logging.getLogger(__name__).error("Pipeline failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

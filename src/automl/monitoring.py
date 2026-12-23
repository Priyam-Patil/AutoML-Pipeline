"""Aggregate drift, activity, and measured performance for registered models."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from automl.evaluation.metrics import evaluate_classifier
from automl.exceptions import DataValidationError, ModelArtifactError
from automl.models.registry import list_model_versions, predict_with_artifact


def summarize_features(frame: pd.DataFrame) -> dict:
    """Keep aggregate feature statistics without storing individual rows."""
    if frame.empty or frame.columns.duplicated().any():
        raise DataValidationError("Feature data must have rows and unique column names")
    columns = {}
    for name in frame.columns:
        series = frame[name]
        missing = float(series.isna().mean())
        if pd.api.types.is_numeric_dtype(series):
            values = pd.to_numeric(series, errors="coerce")
            columns[str(name)] = {"kind": "numeric", "missing_rate": missing,
                                  "mean": float(values.mean()) if values.notna().any() else None,
                                  "std": float(values.std(ddof=0)) if values.notna().any() else None}
        else:
            frequencies = series.dropna().astype(str).value_counts(normalize=True)
            columns[str(name)] = {"kind": "categorical", "missing_rate": missing,
                                  "frequencies": {str(key): float(value) for key, value in frequencies.items()}}
    return {"row_count": len(frame), "columns": columns}


def analyze_drift(reference: dict, current: pd.DataFrame, threshold: float = 0.1) -> dict:
    """Compare missing rates, standardized numeric means, and category frequencies."""
    if not 0 < threshold <= 1:
        raise DataValidationError("Drift threshold must be between 0 and 1")
    expected = reference.get("columns", {})
    missing, extra = set(expected) - set(current.columns), set(current.columns) - set(expected)
    if missing or extra:
        raise DataValidationError(f"Feature schema mismatch. Missing={sorted(missing)}, extra={sorted(extra)}")
    observed = summarize_features(current)
    changes = {}
    warnings = []
    for name, before in expected.items():
        after = observed["columns"][name]
        if before["kind"] != after["kind"]:
            raise DataValidationError(f"Feature type changed for {name}")
        missing_change = abs(after["missing_rate"] - before["missing_rate"])
        change = {"missing_rate_change": missing_change}
        if missing_change > threshold:
            warnings.append(f"{name}: missing-value rate changed")
        if before["kind"] == "numeric":
            if before["mean"] is None or after["mean"] is None:
                mean_change = None
            else:
                mean_change = abs(after["mean"] - before["mean"]) / max(before["std"] or 0, 1e-9)
            change["standardized_mean_change"] = mean_change
            if mean_change is not None and mean_change > threshold:
                warnings.append(f"{name}: numerical distribution shifted")
        else:
            old, new = before["frequencies"], after["frequencies"]
            categories = set(old) | set(new)
            change["total_variation"] = 0.5 * sum(abs(old.get(k, 0) - new.get(k, 0)) for k in categories)
            change["unseen_categories"] = sorted(set(new) - set(old))
            if change["total_variation"] > threshold:
                warnings.append(f"{name}: categorical distribution shifted")
            if change["unseen_categories"]:
                warnings.append(f"{name}: previously unseen categories detected")
        changes[name] = change
    return {"drift_detected": bool(warnings), "threshold": threshold, "features": changes,
            "warnings": warnings, "note": "Data drift does not establish model accuracy degradation."}


def evaluate_labeled_data(payload: dict, metadata: dict, frame: pd.DataFrame, threshold: float = 0.1) -> dict:
    if not 0 <= threshold <= 1:
        raise DataValidationError("Performance threshold must be between 0 and 1")
    target = metadata.get("feature_schema", {}).get("target_column")
    if not target or target not in frame.columns or frame[target].isna().any() or len(frame) < 5:
        raise DataValidationError("Evaluation requires at least five rows with non-missing target labels")
    predictions = predict_with_artifact(payload, metadata, frame.drop(columns=[target]))
    actual = frame[target].to_numpy()
    # Evaluate the saved model's predictions through the common metric implementation.
    class PredictedModel:
        def predict(self, _features):
            return predictions
    metrics = evaluate_classifier(PredictedModel(), np.empty((len(actual), 0)), actual).as_dict()
    reference = metadata.get("test_metrics", {})
    degradation = {name: float(reference[name] - value) for name, value in metrics.items() if name in reference}
    return {"rows": len(frame), "metrics": metrics, "reference_test_metrics": reference,
            "degradation": degradation,
            "performance_degraded": any(delta > threshold for delta in degradation.values()) if degradation else None,
            "threshold": threshold}


def record_prediction_activity(registry_path: str | Path, metadata: dict, count: int, mean_confidence: float | None) -> dict:
    """Update per-version aggregate activity; no prediction rows are stored."""
    root = Path(registry_path)
    version, name = metadata["version"], metadata["model_name"]
    if not any(item.get("version") == version and item.get("model_name") == name for item in list_model_versions(root, name)):
        raise ModelArtifactError("Model version is not registered")
    path = root / name / version / "activity.json"
    activity = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"prediction_count": 0, "batches": 0, "confidence_sum": 0.0, "confidence_count": 0}
    activity["prediction_count"] += count
    activity["batches"] += 1
    if mean_confidence is not None:
        activity["confidence_sum"] += mean_confidence * count
        activity["confidence_count"] += count
    activity["last_prediction_at"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(activity), encoding="utf-8")
    return activity_summary(activity)


def activity_summary(activity: dict) -> dict:
    count = activity.get("confidence_count", 0)
    return {"prediction_count": activity.get("prediction_count", 0), "batches": activity.get("batches", 0),
            "last_prediction_at": activity.get("last_prediction_at"),
            "mean_confidence": activity.get("confidence_sum", 0.0) / count if count else None}


def monitoring_summary(registry_path: str | Path, metadata: dict) -> dict:
    if not any(item.get("version") == metadata.get("version") and item.get("model_name") == metadata.get("model_name") for item in list_model_versions(registry_path)):
        raise ModelArtifactError("Model version is not registered")
    path = Path(registry_path) / metadata["model_name"] / metadata["version"] / "activity.json"
    activity = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return {"model_name": metadata["model_name"], "version": metadata["version"],
            "trained_at": metadata["created_at"], "activity": activity_summary(activity),
            "has_training_reference": bool(metadata.get("training_reference"))}


def prediction_confidence(payload: dict, metadata: dict, features: pd.DataFrame) -> float | None:
    model = payload["model"]
    if not hasattr(model, "predict_proba"):
        return None
    expected = metadata["feature_schema"]["columns"]
    transformed = payload["preprocessor"].transform(features[expected])
    return float(model.predict_proba(transformed).max(axis=1).mean())

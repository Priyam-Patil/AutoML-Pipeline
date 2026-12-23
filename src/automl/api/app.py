"""Trusted-local REST interface to the existing AutoML pipeline."""

from __future__ import annotations

import os
import io
import tempfile
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from automl.config.settings import Settings
from automl.data import validate_dataset
from automl.exceptions import AutoMLError
from automl.models.registry import list_model_versions, load_model_version, predict_with_artifact, save_model_version
from automl.pipeline import PipelineResult, run_pipeline
from automl.monitoring import analyze_drift, evaluate_labeled_data, monitoring_summary, prediction_confidence, record_prediction_activity
from automl.retraining import RetrainingComparison, retrain_and_compare, compare_predictions
from automl.resource_guard import training_slot, TrainingBusyError

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_DATA_ROWS = 10000
MAX_DATA_COLUMNS = 100
REGISTRY_PATH = Path(os.getenv("AUTOML_API_REGISTRY_PATH", "artifacts/api-registry"))
app = FastAPI(
    title="AutoML Pipeline API",
    description="Local demonstration API for classification training, model versions, and predictions. Run on a trusted machine only; authentication is not implemented.",
    version="0.1.0",
)
_runs: dict[str, tuple[PipelineResult, Settings]] = {}
_retraining: dict[str, RetrainingComparison] = {}


class PredictionRequest(BaseModel):
    rows: list[dict[str, Any]] = Field(min_length=1, max_length=1000, description="Feature rows matching the saved model schema")

    model_config = {"json_schema_extra": {"examples": [{"rows": [{"signal": -1.2, "kind": "a"}]}]}}


class PredictionResponse(BaseModel):
    version: str
    predictions: list[Any]


class TrainingResponse(BaseModel):
    run_id: str
    selected_model: str
    validation_models: dict[str, dict[str, float]]
    test_metrics: dict[str, float]
    optimized_parameters: dict[str, dict[str, Any]]
    self_training: dict[str, Any] | None = None


class MonitoringResponse(BaseModel):
    model_name: str
    version: str
    trained_at: str
    activity: dict[str, Any]
    has_training_reference: bool


class DriftResponse(BaseModel):
    drift_detected: bool
    threshold: float
    features: dict[str, dict[str, Any]]
    warnings: list[str]
    note: str


class EvaluationResponse(BaseModel):
    rows: int
    metrics: dict[str, float]
    reference_test_metrics: dict[str, float]
    degradation: dict[str, float]
    performance_degraded: bool | None
    threshold: float


class RetrainingResponse(BaseModel):
    run_id: str
    recommendation: str
    reason: str
    evaluation_rows: int
    incumbent_metrics: dict[str, float]
    candidate_metrics: dict[str, float]
    selected_candidate: str
    activated: bool


class VersionComparisonResponse(BaseModel):
    metrics: dict[str, dict[str, float]]
    winner: str
    metric: str
    evaluation_rows: int


async def _read_csv_upload(upload: UploadFile) -> bytes:
    if not upload.filename or Path(upload.filename).suffix.lower() != ".csv":
        raise HTTPException(400, "Upload must be a CSV file")
    data = await upload.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "CSV exceeds the 10 MB limit")
    if not data:
        raise HTTPException(400, "CSV is empty")
    return data


def _bounded_csv_frame(data: bytes) -> pd.DataFrame:
    try:
        frame = pd.read_csv(io.BytesIO(data))
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise HTTPException(400, "CSV could not be parsed") from exc
    if frame.empty:
        raise HTTPException(400, "CSV has no rows")
    if len(frame) > MAX_DATA_ROWS or len(frame.columns) > MAX_DATA_COLUMNS:
        raise HTTPException(413, "CSV exceeds the 10,000 row or 100 column computation limit")
    categorical_width = sum(frame[column].nunique(dropna=True) for column in frame.select_dtypes(exclude="number").columns)
    if categorical_width > 500:
        raise HTTPException(413, "CSV exceeds the 500-category computation limit")
    return frame


def _pipeline_error(exc: Exception) -> HTTPException:
    if isinstance(exc, (AutoMLError, ValueError)):
        return HTTPException(400, str(exc))
    return HTTPException(500, "Pipeline could not complete")


def _run_response(run_id: str, result: PipelineResult) -> TrainingResponse:
    return TrainingResponse(
        run_id=run_id,
        selected_model=result.training.best_model_name,
        validation_models={name: score.as_dict() for name, score in result.training.validation_results.items()},
        test_metrics=(result.self_training_test_metrics or result.training.test_metrics).as_dict(),
        optimized_parameters={name: candidate.best_params for name, candidate in result.training.optimized_candidates.items()},
        self_training=(
            {"accepted_total": result.self_training.accepted_total,
             "remaining_unlabeled": result.self_training.remaining_unlabeled,
             "iterations": [item.__dict__ for item in result.self_training.iterations],
             "validation_metrics": result.self_training_validation_metrics.as_dict()}
            if result.self_training else None
        ),
    )


@app.get("/", summary="API information")
def api_info() -> dict[str, str]:
    return {"name": "AutoML Pipeline API", "scope": "trusted local demonstration", "docs": "/docs", "redoc": "/redoc"}


@app.get("/health", summary="Health check")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/datasets/validate", summary="Validate a labeled CSV upload")
async def validate_upload(labeled: UploadFile = File(...), target: str = Form("target")) -> dict[str, Any]:
    import io
    try:
        frame = _bounded_csv_frame(await _read_csv_upload(labeled))
        result = validate_dataset(frame, target)
        return {"rows": result.metadata.row_count, "columns": result.metadata.column_names,
                "target": target, "missing_values": result.metadata.missing_value_counts,
                "duplicates": result.metadata.duplicate_count, "warnings": result.warnings}
    except HTTPException:
        raise
    except Exception as exc:
        raise _pipeline_error(exc) from exc


@app.post("/train", response_model=TrainingResponse, summary="Train, optionally tune and self-train classifiers")
async def train(
    labeled: UploadFile = File(...),
    unlabeled: UploadFile | None = File(None),
    target: str = Form("target"),
    metric: str = Form("accuracy", pattern="^(accuracy|precision|recall|f1)$"),
    optimize: bool = Form(False),
    trials: int = Form(5, ge=1, le=10),
    timeout_seconds: int | None = Form(None, ge=1, le=300),
    self_training: bool = Form(False),
    confidence_threshold: float = Form(0.9, ge=0.5, le=1.0),
    max_iterations: int = Form(5, ge=1, le=10),
    test_size: float = Form(0.2, gt=0, lt=0.5),
    validation_size: float = Form(0.2, gt=0, lt=0.5),
    random_seed: int = Form(42, ge=0),
) -> TrainingResponse:
    """Train using temporary uploads; evaluation rows never enter pseudo-labeling."""
    if self_training != (unlabeled is not None):
        raise HTTPException(400, "Self-training requires a separate unlabeled CSV, and unlabeled CSV requires self-training")
    if test_size + validation_size >= 0.8:
        raise HTTPException(400, "Test and validation fractions leave too few training rows")
    labeled_bytes = await _read_csv_upload(labeled)
    unlabeled_bytes = await _read_csv_upload(unlabeled) if unlabeled else None
    _bounded_csv_frame(labeled_bytes)
    if unlabeled_bytes is not None:
        _bounded_csv_frame(unlabeled_bytes)
    settings = Settings(
        project={"random_seed": random_seed},
        data={"target_column": target, "test_size": test_size, "validation_size": validation_size},
        training={"metric": metric},
        optimization={"enabled": optimize, "n_trials": trials, "timeout_seconds": timeout_seconds},
        self_training={"enabled": self_training, "confidence_threshold": confidence_threshold, "max_iterations": max_iterations},
        registry={"path": REGISTRY_PATH},
    )
    try:
        with tempfile.TemporaryDirectory(prefix="automl-api-") as tempdir:
            labeled_path = Path(tempdir) / "labeled.csv"
            labeled_path.write_bytes(labeled_bytes)
            unlabeled_path = None
            if unlabeled_bytes is not None:
                unlabeled_path = Path(tempdir) / "unlabeled.csv"
                unlabeled_path.write_bytes(unlabeled_bytes)
            with training_slot():
                result = run_pipeline(settings, labeled_path, unlabeled_path)
        run_id = uuid4().hex
        if len(_runs) >= 10:
            _runs.pop(next(iter(_runs)))
        _runs[run_id] = (result, settings)
        return _run_response(run_id, result)
    except TrainingBusyError as exc:
        raise HTTPException(429, str(exc)) from exc
    except Exception as exc:
        raise _pipeline_error(exc) from exc


@app.get("/runs/{run_id}", response_model=TrainingResponse, summary="Retrieve training results")
def get_run(run_id: str) -> TrainingResponse:
    if run_id not in _runs:
        raise HTTPException(404, "Run not found")
    return _run_response(run_id, _runs[run_id][0])


@app.post("/runs/{run_id}/save", summary="Save a trained model version")
def save_run(run_id: str) -> dict[str, str]:
    if run_id not in _runs:
        raise HTTPException(404, "Run not found")
    result, settings = _runs[run_id]
    model = result.self_training.model if result.self_training else result.training.best_model
    schema = result.preprocessing.feature_metadata
    metrics = result.self_training_test_metrics or result.training.test_metrics
    name = result.training.best_model_name
    try:
        version = save_model_version(REGISTRY_PATH, name, model, result.preprocessing.preprocessor, {
            "feature_schema": {"columns": schema.numerical_columns + schema.categorical_columns,
                               "numerical_columns": schema.numerical_columns,
                               "categorical_columns": schema.categorical_columns,
                               "target_column": settings.target_column},
            "selected_model": name,
            "hyperparameters": model.get_params(deep=False),
            "validation_metrics": (result.self_training_validation_metrics or result.training.validation_results[name]).as_dict(),
            "test_metrics": metrics.as_dict(),
            "training_reference": result.preprocessing.training_reference,
            "selection_metric": settings.training.metric,
            "optimization": settings.optimization.model_dump() if settings.optimization.enabled else None,
            "self_training": ({"config": settings.self_training.model_dump(), "accepted_total": result.self_training.accepted_total,
                               "remaining_unlabeled": result.self_training.remaining_unlabeled} if result.self_training else None),
        })
        return {"model_name": name, "version": version}
    except Exception as exc:
        raise _pipeline_error(exc) from exc


@app.get("/models", summary="List locally registered model versions")
def models() -> list[dict[str, Any]]:
    return list_model_versions(REGISTRY_PATH)


@app.get("/models/{version}", summary="Get registered model metadata")
def model_metadata(version: str) -> dict[str, Any]:
    matches = [entry for entry in list_model_versions(REGISTRY_PATH) if entry.get("version") == version]
    if len(matches) != 1:
        raise HTTPException(404, "Model version not found")
    return matches[0]


def _registered(version: str) -> tuple[dict, dict]:
    if not any(item.get("version") == version for item in list_model_versions(REGISTRY_PATH)):
        raise HTTPException(404, "Model version not found")
    return load_model_version(REGISTRY_PATH, version)


async def _upload_frame(upload: UploadFile) -> pd.DataFrame:
    return _bounded_csv_frame(await _read_csv_upload(upload))


@app.get("/models/{version}/monitoring", response_model=MonitoringResponse, summary="Get aggregate prediction activity and reference availability")
def get_monitoring(version: str) -> dict[str, Any]:
    _, metadata = _registered(version)
    return monitoring_summary(REGISTRY_PATH, metadata)


@app.post("/models/{version}/drift", response_model=DriftResponse, summary="Compare new feature data with training aggregates")
async def drift(version: str, features: UploadFile = File(...), threshold: float = Form(0.1, gt=0, le=1)) -> dict[str, Any]:
    _, metadata = _registered(version)
    reference = metadata.get("training_reference")
    if not reference:
        raise HTTPException(409, "Model was saved without a training reference")
    frame = await _upload_frame(features)
    try:
        return analyze_drift(reference, frame, threshold)
    except (AutoMLError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/models/{version}/evaluate", response_model=EvaluationResponse, summary="Measure performance on newly labeled data")
async def evaluate_version(version: str, labeled: UploadFile = File(...), threshold: float = Form(0.1, ge=0, le=1)) -> dict[str, Any]:
    payload, metadata = _registered(version)
    frame = await _upload_frame(labeled)
    try:
        return evaluate_labeled_data(payload, metadata, frame, threshold)
    except (AutoMLError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/models/{version}/retrain", response_model=RetrainingResponse, summary="User-triggered retraining; compare on independent labels without activation")
async def retrain(
    version: str,
    labeled: UploadFile = File(...),
    evaluation: UploadFile = File(...),
    unlabeled: UploadFile | None = File(None),
    metric: str = Form("accuracy", pattern="^(accuracy|precision|recall|f1)$"),
    optimize: bool = Form(False),
    trials: int = Form(5, ge=1, le=10),
    self_training: bool = Form(False),
    confidence_threshold: float = Form(0.9, ge=0.5, le=1),
    max_iterations: int = Form(5, ge=1, le=10),
    random_seed: int = Form(42, ge=0),
) -> dict[str, Any]:
    payload, metadata = _registered(version)
    if self_training != (unlabeled is not None):
        raise HTTPException(400, "Self-training requires a separate unlabeled CSV")
    data = await _read_csv_upload(labeled)
    evaluation_data = await _read_csv_upload(evaluation)
    unlabeled_data = await _read_csv_upload(unlabeled) if unlabeled else None
    _bounded_csv_frame(data)
    _bounded_csv_frame(evaluation_data)
    if unlabeled_data is not None:
        _bounded_csv_frame(unlabeled_data)
    settings = Settings(
        project={"random_seed": random_seed},
        data={"target_column": metadata["feature_schema"]["target_column"]},
        training={"metric": metric},
        optimization={"enabled": optimize, "n_trials": trials},
        self_training={"enabled": self_training, "confidence_threshold": confidence_threshold, "max_iterations": max_iterations},
        registry={"path": REGISTRY_PATH},
    )
    try:
        with tempfile.TemporaryDirectory(prefix="automl-retrain-") as tempdir:
            root = Path(tempdir)
            training_path, evaluation_path = root / "training.csv", root / "evaluation.csv"
            training_path.write_bytes(data)
            evaluation_path.write_bytes(evaluation_data)
            unlabeled_path = None
            if unlabeled_data is not None:
                unlabeled_path = root / "unlabeled.csv"
                unlabeled_path.write_bytes(unlabeled_data)
            with training_slot():
                comparison = retrain_and_compare(payload, metadata, training_path, evaluation_path, settings, unlabeled_path)
        run_id = uuid4().hex
        if len(_runs) >= 10:
            _runs.pop(next(iter(_runs)))
        if len(_retraining) >= 10:
            _retraining.pop(next(iter(_retraining)))
        _runs[run_id] = (comparison.result, settings)
        _retraining[run_id] = comparison
        return _retraining_response(run_id, comparison)
    except TrainingBusyError as exc:
        raise HTTPException(429, str(exc)) from exc
    except (AutoMLError, ValueError, OSError) as exc:
        raise HTTPException(400, str(exc)) from exc


def _retraining_response(run_id: str, comparison: RetrainingComparison) -> dict[str, Any]:
    return {"run_id": run_id, "recommendation": comparison.recommendation,
            "reason": comparison.reason, "evaluation_rows": comparison.evaluation_rows,
            "incumbent_metrics": comparison.incumbent_metrics, "candidate_metrics": comparison.candidate_metrics,
            "selected_candidate": comparison.result.training.best_model_name,
            "activated": False}


@app.get("/retraining/{run_id}", response_model=RetrainingResponse, summary="Retrieve a retraining comparison")
def retraining_result(run_id: str) -> dict[str, Any]:
    if run_id not in _retraining:
        raise HTTPException(404, "Retraining result not found")
    return _retraining_response(run_id, _retraining[run_id])


@app.post("/models/compare-versions", response_model=VersionComparisonResponse, summary="Score two saved versions on the same labeled CSV")
async def compare_versions(first: str = Form(...), second: str = Form(...), evaluation: UploadFile = File(...), metric: str = Form("accuracy", pattern="^(accuracy|precision|recall|f1)$")) -> dict[str, Any]:
    first_payload, first_meta = _registered(first)
    second_payload, second_meta = _registered(second)
    if first_meta["feature_schema"]["target_column"] != second_meta["feature_schema"]["target_column"]:
        raise HTTPException(400, "Model targets differ")
    frame = await _upload_frame(evaluation)
    try:
        scores = {first: compare_predictions(first_payload, first_meta, frame), second: compare_predictions(second_payload, second_meta, frame)}
        winner = first if scores[first][metric] >= scores[second][metric] else second
        return {"metrics": scores, "winner": winner, "metric": metric, "evaluation_rows": len(frame)}
    except (AutoMLError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/models/{version}/predict", response_model=PredictionResponse, summary="Predict JSON feature rows")
def predict(version: str, request: PredictionRequest) -> PredictionResponse:
    try:
        payload, metadata = load_model_version(REGISTRY_PATH, version)
        frame = pd.DataFrame(request.rows)
        predictions = predict_with_artifact(payload, metadata, frame)
        record_prediction_activity(REGISTRY_PATH, metadata, len(predictions), prediction_confidence(payload, metadata, frame))
        return PredictionResponse(version=version, predictions=predictions.tolist())
    except AutoMLError as exc:
        if "not found" in str(exc).lower():
            raise HTTPException(404, "Model version not found") from exc
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(400, "Prediction input is invalid") from exc


@app.post("/models/{version}/predict-csv", response_model=PredictionResponse, summary="Predict feature-only CSV rows")
async def predict_csv(version: str, features: UploadFile = File(...)) -> PredictionResponse:
    import io
    try:
        frame = _bounded_csv_frame(await _read_csv_upload(features))
        return predict(version, PredictionRequest(rows=frame.to_dict(orient="records")))
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(400, "Prediction CSV is invalid") from exc

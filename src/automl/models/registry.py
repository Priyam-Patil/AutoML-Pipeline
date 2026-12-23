"""Small local, append-only joblib model artifact registry."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import joblib
import pandas as pd

from automl.exceptions import DataValidationError, ModelArtifactError


FORMAT_VERSION = 1
IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}\Z")


def save_model_version(
    registry_path: str | Path,
    model_name: str,
    model,
    preprocessor,
    metadata: dict,
) -> str:
    """Save model and preprocessor with JSON metadata under a unique ID."""

    root = Path(registry_path)
    if not IDENTIFIER.fullmatch(model_name) or model_name in {".", ".."}:
        raise DataValidationError("Model name must use letters, numbers, dots, underscores, or hyphens")
    version = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid4().hex[:8]}"
    version_dir = root / model_name / version
    version_dir.mkdir(parents=True, exist_ok=False)
    document = {
        **metadata,
        "format_version": FORMAT_VERSION,
        "model_name": model_name,
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    try:
        joblib.dump({"model": model, "preprocessor": preprocessor}, version_dir / "model.joblib", compress=3)
        (version_dir / "metadata.json").write_text(json.dumps(document, indent=2, default=_json_default), encoding="utf-8")
    except Exception as exc:
        raise ModelArtifactError(f"Could not save model artifact: {exc}") from exc
    return version


def list_model_versions(registry_path: str | Path, model_name: str | None = None) -> list[dict]:
    root = Path(registry_path)
    if model_name is not None and (not IDENTIFIER.fullmatch(model_name) or model_name in {".", ".."}):
        raise DataValidationError("Invalid model name")
    if not root.exists():
        return []
    names = [root / model_name] if model_name else [item for item in root.iterdir() if item.is_dir() and not item.is_symlink()]
    entries = []
    for name_dir in names:
        if not name_dir.is_dir() or name_dir.is_symlink():
            continue
        for version_dir in name_dir.iterdir():
            meta_path = version_dir / "metadata.json"
            if version_dir.is_dir() and not version_dir.is_symlink() and meta_path.is_file() and not meta_path.is_symlink():
                try:
                    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
                    if (metadata.get("format_version") == FORMAT_VERSION
                        and metadata.get("model_name") == name_dir.name
                        and metadata.get("version") == version_dir.name
                        and IDENTIFIER.fullmatch(version_dir.name)):
                        entries.append(metadata)
                except (OSError, json.JSONDecodeError):
                    continue
    return sorted(entries, key=lambda item: item["created_at"], reverse=True)


def load_model_version(registry_path: str | Path, version: str, model_name: str | None = None) -> tuple[dict, dict]:
    """Load only a registered version beneath the configured registry root."""

    if not version or not IDENTIFIER.fullmatch(version) or version in {".", ".."}:
        raise DataValidationError("Invalid model version identifier")
    matches = [item for item in list_model_versions(registry_path, model_name) if item.get("version") == version]
    if len(matches) != 1:
        raise ModelArtifactError(f"Model version was not found uniquely in registry: {version}")
    metadata = matches[0]
    artifact_path = Path(registry_path) / metadata["model_name"] / version / "model.joblib"
    if artifact_path.is_symlink() or not artifact_path.is_file():
        raise ModelArtifactError(f"Model payload is missing for version: {version}")
    try:
        payload = joblib.load(artifact_path)
    except Exception as exc:
        raise ModelArtifactError(f"Could not load registered model artifact: {exc}") from exc
    if not isinstance(payload, dict) or set(payload) != {"model", "preprocessor"}:
        raise ModelArtifactError("Registered artifact has an invalid structure")
    return payload, metadata


def predict_with_artifact(payload: dict, metadata: dict, features: pd.DataFrame):
    """Validate raw feature schema, transform, and predict with saved objects."""

    expected = metadata.get("feature_schema", {}).get("columns")
    if not isinstance(expected, list) or not expected:
        raise ModelArtifactError("Artifact metadata has no valid feature schema")
    missing, extra = set(expected) - set(features.columns), set(features.columns) - set(expected)
    if missing or extra:
        raise DataValidationError(f"Prediction columns do not match artifact schema. Missing={sorted(missing)}, extra={sorted(extra)}")
    transformed = payload["preprocessor"].transform(features[expected])
    return payload["model"].predict(transformed)


def _json_default(value):
    if hasattr(value, "item"):
        return value.item()
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)

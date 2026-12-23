"""Streamlit interface for the local AutoML-X Python pipeline."""

from __future__ import annotations

import io
import hashlib
import tempfile
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st

from automl.config.settings import OptimizationConfig, SelfTrainingConfig, Settings
from automl.exceptions import AutoMLError
from automl.models.registry import (
    list_model_versions,
    load_model_version,
    predict_with_artifact,
    save_model_version,
)
from automl.pipeline import PipelineResult, run_pipeline
from automl.monitoring import analyze_drift, evaluate_labeled_data, monitoring_summary, prediction_confidence, record_prediction_activity
from automl.retraining import retrain_and_compare
from automl.csv_export import safe_csv_bytes
from automl.resource_guard import training_slot, TrainingBusyError
from automl.session_storage import cleanup_old_sessions, touch_session


MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_OPTUNA_TRIALS = 10


def read_uploaded_csv(uploaded_file) -> pd.DataFrame:
    """Parse a bounded CSV upload and return a useful validation error."""

    contents = uploaded_file.getvalue()
    if len(contents) > MAX_UPLOAD_BYTES:
        raise ValueError("CSV is larger than the 10 MB dashboard limit.")
    try:
        frame = pd.read_csv(io.BytesIO(contents))
    except Exception as exc:
        raise ValueError(f"Could not read CSV: {exc}") from exc
    if frame.empty or frame.shape[1] == 0:
        raise ValueError("CSV must contain at least one data row and one column.")
    if len(frame) > 10000 or len(frame.columns) > 100:
        raise ValueError("CSV exceeds the 10,000 row or 100 column computation limit.")
    categorical_width = sum(frame[column].nunique(dropna=True) for column in frame.select_dtypes(exclude="number").columns)
    if categorical_width > 500:
        raise ValueError("CSV exceeds the 500-category computation limit.")
    return frame


def session_registry_path(session_id: str) -> Path:
    """Return a relative-to-temp, session-scoped ephemeral artifact directory."""

    return Path(tempfile.gettempdir()) / "automl-x" / session_id / "registry"


def demo_dataset() -> pd.DataFrame:
    """Create deterministic binary classification data for the demo mode."""

    import numpy as np

    rng = np.random.default_rng(23)
    return pd.DataFrame(
        {
            "signal": np.r_[rng.normal(-1.5, 0.8, 100), rng.normal(1.5, 0.8, 100)],
            "group": ["A"] * 100 + ["B"] * 100,
            "target": ["negative"] * 100 + ["positive"] * 100,
        }
    )


def dataset_summary(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "column": frame.columns,
        "dtype": [str(dtype) for dtype in frame.dtypes],
        "missing": frame.isna().sum().to_numpy(),
        "unique": frame.nunique(dropna=False).to_numpy(),
    })


def render_results(result: PipelineResult) -> None:
    st.divider()
    st.subheader("Training results")
    st.subheader("Validation model comparison")
    values = {name: metric.as_dict() for name, metric in result.training.validation_results.items()}
    st.dataframe(pd.DataFrame(values).T, width="stretch")
    st.success(f"Selected model: {result.training.best_model_name}")
    st.subheader("Final held-out test evaluation")
    metric_columns = st.columns(4)
    final_test = result.self_training_test_metrics or result.training.test_metrics
    for column, (name, value) in zip(metric_columns, final_test.as_dict().items()):
        column.metric(name.title(), f"{value:.3f}")
    if result.self_training:
        st.caption("Final metrics use the self-trained model. Supervised baseline test metrics are shown below for comparison.")
        st.dataframe(pd.DataFrame([result.training.test_metrics.as_dict(), final_test.as_dict()], index=["supervised baseline", "self-trained"]), width="stretch")
    if result.training.optimized_candidates:
        st.subheader("Optimization")
        st.dataframe(pd.DataFrame([
            {"model": name, "best validation score": candidate.best_value,
             "completed trials": candidate.completed_trials,
             "best parameters": str(candidate.best_params)}
            for name, candidate in result.training.optimized_candidates.items()
        ]), width="stretch", hide_index=True)
    if result.self_training:
        st.subheader("Self-training")
        st.dataframe(pd.DataFrame([item.__dict__ for item in result.self_training.iterations]), width="stretch")
        st.metric("Accepted pseudo-labels", result.self_training.accepted_total)
        st.metric("Unlabeled remaining", result.self_training.remaining_unlabeled)
        baseline = result.baseline_validation_metrics.as_dict()
        trained = result.self_training_validation_metrics.as_dict()
        st.caption("Validation comparison. Test metrics remain reported separately above.")
        st.dataframe(pd.DataFrame([baseline, trained], index=["supervised baseline", "self-trained"]), width="stretch")


st.set_page_config(page_title="AutoML Pipeline", page_icon="🤖", layout="wide")
st.markdown(
    """
    <style>
    :root { --brand-blue:#2563eb; --brand-indigo:#4f46e5; --brand-teal:#0d9488; --brand-emerald:#10b981; --edge:#e2e8f0; }
    .stApp {
        color: #0f172a;
        font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        background: #f8fafc;
    }
    .block-container { max-width: 1240px; padding-top: 2.2rem; padding-bottom: 8rem; }
    .automl-hero { padding: clamp(1.5rem, 4vw, 3rem); border: 1px solid #dbeafe; border-radius: 1.35rem; background: linear-gradient(125deg, #eff6ff, #eef2ff 68%, #f0fdfa); box-shadow: 0 14px 36px rgba(30,64,175,.08); }
    .automl-eyebrow { color: #4338ca; font-size: .76rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; }
    .automl-hero h1 { margin: .5rem 0; color: #0f172a; font-size: clamp(2.1rem, 5vw, 3.6rem); }
    .automl-hero p { max-width: 690px; color: #475569; font-size: 1.05rem; line-height: 1.7; }
    .automl-card { min-height: 165px; padding: 1.35rem; border: 1px solid #e2e8f0; border-radius: 1rem; background: #fff; box-shadow: 0 6px 20px rgba(15,23,42,.05); transition: transform 160ms ease, box-shadow 160ms ease; }
    .automl-card:hover { transform: translateY(-2px); box-shadow: 0 12px 26px rgba(15,23,42,.09); }
    .automl-card strong { display:block; margin:.7rem 0 .35rem; color:#0f172a; font-size:1.06rem; }
    .automl-card span { color:#64748b; font-size:.92rem; line-height:1.55; }
    .automl-card-icon { color:#2563eb; font-size:1.25rem; }
    .automl-flow { padding: 1.1rem 1.25rem; border: 1px solid #dbeafe; border-radius: 1rem; background: #fff; color:#334155; line-height:2; font-weight:600; }
    .automl-flow b { color:#4f46e5; padding:0 .4rem; }
    h1 { font-size: clamp(1.85rem, 3vw, 2.55rem); letter-spacing: -0.04em; font-weight: 750; color: #0f172a; }
    h2, h3 { letter-spacing: -0.025em; font-weight: 680; color: #1e293b; }
    h3 { margin-top: 1.15rem; }
    p, label { line-height: 1.5; }
    button {
        min-height: 2.75rem;
        border-radius: 0.72rem !important;
        font-weight: 600 !important;
        transition: transform 160ms ease, box-shadow 160ms ease, background-color 160ms ease, border-color 160ms ease;
    }
    button:hover:not(:disabled) { transform: translateY(-1px); box-shadow: 0 7px 18px color-mix(in srgb, #1e40af 17%, transparent); }
    button:active:not(:disabled) { transform: translateY(0); box-shadow: none; }
    button[kind="primary"] { background: linear-gradient(125deg, var(--brand-blue), var(--brand-indigo)); color: #fff; border: 1px solid #3730a3; }
    button[kind="primary"]:hover:not(:disabled) { background: #3730a3; }
    button:focus-visible, input:focus-visible, textarea:focus-visible, select:focus-visible {
        outline: 2px solid var(--brand-indigo) !important; outline-offset: 2px !important;
    }
    button:disabled { opacity: 0.55; transform: none; box-shadow: none; }
    input, textarea, select { border-radius: 0.65rem !important; min-height: 2.6rem; }
    section[data-testid="stSidebar"] { border-right: 1px solid var(--edge); background: #f1f5f9; }
    .automl-sidebar-brand { padding: .5rem 0 1.4rem; border-bottom: 1px solid #cbd5e1; margin-bottom: 1rem; }
    .automl-sidebar-brand strong { display:block; color:#1e3a8a; font-size:1.16rem; letter-spacing:-.025em; }
    .automl-sidebar-brand span { display:block; color:#64748b; font-size:.83rem; margin-top:.25rem; }
    [data-testid="stSidebar"] label { color:#334155; font-weight:550; }
    [data-testid="stSidebar"] [data-testid="stButton"] button {
        width: 100%; min-height: 52px; padding: .7rem 1rem;
        justify-content: flex-start; gap: .65rem;
        border-radius: .7rem !important; font-size: .94rem;
        box-shadow: 0 2px 6px rgba(15,23,42,.035);
    }
    [data-testid="stSidebar"] [data-testid="stButton"] button[kind="secondary"] {
        color: #334155; background: #fff; border: 1px solid #e2e8f0;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] button[kind="secondary"]:hover {
        color: #1d4ed8; background: #eff6ff; border-color: #bfdbfe;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"] {
        color: #fff; background: linear-gradient(120deg, #2563eb, #4f46e5);
        border: 1px solid #4338ca; box-shadow: 0 5px 14px rgba(37,99,235,.18);
    }
    [data-testid="stSidebar"] [data-testid="stButton"] button:focus-visible {
        outline: 3px solid #0d9488 !important; outline-offset: 2px !important;
    }
    [data-testid="stFileUploader"], [data-testid="stDataFrame"], [data-testid="stExpander"] { border-radius: 0.85rem; overflow: hidden; }
    [data-testid="stFileUploader"] { border: 1px solid #cbd5e1; padding: 0.65rem; background: #fff; }
    [data-testid="stDataFrame"] { border: 1px solid #e2e8f0; box-shadow: 0 3px 12px rgba(15,23,42,.05); }
    [data-testid="stMetric"] {
        border: 1px solid #e2e8f0;
        border-radius: 1rem;
        padding: 1rem 1.1rem;
        background: #fff;
        box-shadow: 0 3px 12px rgba(15,23,42,.05);
        transition: box-shadow 160ms ease, transform 160ms ease;
    }
    [data-testid="stMetric"]:hover { transform: translateY(-1px); box-shadow: 0 6px 18px rgba(15,23,42,.10); }
    @keyframes automl-fade-in { from { opacity: 0; } to { opacity: 1; } }
    main > div { animation: automl-fade-in 230ms ease-out both; }
    [data-testid="stAlert"] { border-radius: 0.85rem; }
    [data-testid="stSpinner"] { color: var(--brand-teal); }
    .automl-footer {
        position: fixed;
        z-index: 999;
        bottom: 0;
        left: 0;
        right: 0;
        box-sizing: border-box;
        width: 100%;
        padding: 0.65rem max(1rem, env(safe-area-inset-right)) calc(0.6rem + env(safe-area-inset-bottom));
        border-top: 1px solid #e2e8f0;
        background: #fff;
        box-shadow: 0 -5px 18px rgba(15,23,42,.05);
        text-align: center;
        color: #0f172a;
        font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    .automl-footer-title {
        margin: 0;
        font-size: 0.95rem;
        font-weight: 600;
        line-height: 1.35;
    }
    .automl-footer-subtitle {
        margin: 0.2rem 0 0;
        color: #64748b;
        font-size: 0.78rem;
        font-weight: 400;
        line-height: 1.4;
    }
    @media (max-width: 480px) {
        .block-container { padding-top: 1.2rem; padding-bottom: 8rem; }
        .automl-card { min-height: 0; }
        .automl-footer { padding: 0.6rem max(.5rem, env(safe-area-inset-right)) calc(.55rem + env(safe-area-inset-bottom)); }
        h1 { font-size: 1.85rem; }
        [data-testid="stMetric"] { padding: 0.72rem; }
    }
    @media (max-width: 800px) {
        .automl-hero { padding: 1.5rem; }
        .automl-flow { line-height: 1.8; }
    }
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after { animation-duration: 0.01ms !important; transition-duration: 0.01ms !important; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)
if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex
if "pipeline_result" not in st.session_state:
    st.session_state.pipeline_result = None
if "registry_versions" not in st.session_state:
    st.session_state.registry_versions = []
if "section" not in st.session_state:
    st.session_state.section = "Overview"


def navigate_to(section: str) -> None:
    st.session_state.section = section


with st.sidebar:
    st.markdown('<div class="automl-sidebar-brand"><strong>AutoML Pipeline</strong><span>Machine learning workspace</span></div>', unsafe_allow_html=True)
    navigation = (
        ("Overview", "Overview", ":material/dashboard:"),
        ("Dataset & training", "Dataset & Training", ":material/table_chart:"),
        ("Registry & predictions", "Registry & Predictions", ":material/folder_open:"),
        ("Monitoring & retraining", "Monitoring & Retraining", ":material/monitoring:"),
    )
    for destination, label, icon in navigation:
        st.button(
            label, key=f"nav_{destination}", icon=icon, width="stretch",
            type="primary" if st.session_state.section == destination else "secondary",
            on_click=navigate_to, args=(destination,),
        )

section = st.session_state.section

if section != "Overview":
    st.title("AutoML Pipeline")
    st.caption("AUTOMATED MACHINE LEARNING · FINAL-YEAR ENGINEERING PROJECT")
    st.caption("Public demo: do not upload confidential, personal, or sensitive datasets. Session model files use temporary storage.")

registry_path = session_registry_path(st.session_state.session_id)
touch_session(registry_path.parent.parent, st.session_state.session_id)
cleanup_old_sessions(registry_path.parent.parent, st.session_state.session_id)

if section == "Overview":
    st.markdown('''<div class="automl-hero">
        <div class="automl-eyebrow">Final-year engineering project · 2026</div>
        <h1>AutoML Pipeline</h1>
        <p>Train, compare, and evaluate classification models in one clear workflow. Explore the full process from dataset validation to model monitoring.</p>
    </div>''', unsafe_allow_html=True)
    st.button("Get Started · Train a model", type="primary", on_click=navigate_to, args=("Dataset & training",))
    st.subheader("Explore the platform")
    capabilities = [
        ("◫", "Data preparation", "Validate CSV data, inspect quality, and transform features using training data only."),
        ("◇", "Model comparison", "Train Logistic Regression and Random Forest; select using validation metrics."),
        ("↗", "Hyperparameter tuning", "Optionally search model settings with Optuna before held-out evaluation."),
        ("◎", "Self-training", "Add high-confidence pseudo-labels from a separate unlabeled dataset."),
        ("▣", "Model registry", "Save local model versions with metadata and predict on new data."),
        ("◉", "Monitoring", "Inspect drift and labeled performance, then compare controlled retraining candidates."),
    ]
    for start in (0, 3):
        for column, (icon, title, description) in zip(st.columns(3), capabilities[start:start + 3]):
            with column:
                st.markdown(f'<div class="automl-card"><div class="automl-card-icon">{icon}</div><strong>{title}</strong><span>{description}</span></div>', unsafe_allow_html=True)
    st.subheader("How it works")
    st.markdown('<div class="automl-flow">Dataset <b>→</b> Validation <b>→</b> Split &amp; preprocessing <b>→</b> Training <b>→</b> Evaluation <b>→</b> Registry &amp; monitoring</div>', unsafe_allow_html=True)
    st.info("Start with the built-in synthetic demonstration dataset, or upload your own labeled CSV. Self-training requires a separate feature-only unlabeled CSV.")
    st.caption("Public demo: do not upload confidential, personal, or sensitive datasets. Session model files use temporary storage.")
elif section == "Dataset & training":
    st.subheader("1 · Prepare your dataset")
    source = st.radio("Labeled dataset", ["Built-in demonstration", "Upload CSV"], horizontal=True)
    labeled_upload = st.file_uploader("Labeled CSV (maximum 10 MB)", type=["csv"], key="labeled") if source == "Upload CSV" else None
    unlabeled_upload = st.file_uploader("Optional unlabeled feature-only CSV (maximum 10 MB)", type=["csv"], key="unlabeled")
    try:
        labeled_frame = demo_dataset() if source == "Built-in demonstration" else (read_uploaded_csv(labeled_upload) if labeled_upload else None)
        if labeled_frame is None:
            st.info("Upload a labeled CSV to continue.")
        else:
            summary_col, duplicate_col = st.columns(2)
            summary_col.metric("Dataset rows", f"{len(labeled_frame):,}")
            summary_col.metric("Columns", len(labeled_frame.columns))
            duplicate_col.metric("Duplicate rows", int(labeled_frame.duplicated().sum()))
            with st.expander("Dataset quality and preview", expanded=True):
                st.dataframe(dataset_summary(labeled_frame), width="stretch")
                st.dataframe(labeled_frame.head(20), width="stretch")
            target = st.selectbox("Target column", list(labeled_frame.columns), index=list(labeled_frame.columns).index("target") if "target" in labeled_frame.columns else len(labeled_frame.columns) - 1)
            st.subheader("2 · Configure training")
            mode = st.selectbox("Training mode", ["Supervised", "Self-training"])
            metric = st.selectbox("Validation selection metric", ["accuracy", "f1", "precision", "recall"])
            test_size = st.slider("Test fraction", 0.1, 0.3, 0.2, 0.05)
            validation_size = st.slider("Validation fraction", 0.1, 0.3, 0.2, 0.05)
            seed = st.number_input("Random seed", min_value=0, value=42)
            optimize = st.checkbox("Tune hyperparameters with Optuna")
            trials = st.slider("Trials per model", 1, MAX_OPTUNA_TRIALS, 5, disabled=not optimize)
            timeout = st.number_input("Optimization seconds per model (0 means no time limit)", min_value=0, max_value=300, value=0, disabled=not optimize)
            confidence = st.slider("Pseudo-label confidence threshold", 0.5, 1.0, 0.9, 0.01, disabled=mode != "Self-training")
            iterations = st.slider("Maximum self-training iterations", 1, 10, 5, disabled=mode != "Self-training")
            st.subheader("3 · Train and evaluate")
            if st.button("Train pipeline", type="primary", disabled=(mode == "Self-training" and unlabeled_upload is None)):
                try:
                    st.session_state.pipeline_result = None
                    with st.spinner("Validating data, training models, and evaluating held-out data…"):
                        settings = Settings(
                            project={"random_seed": int(seed)},
                            data={"target_column": target, "test_size": test_size, "validation_size": validation_size},
                            training={"metric": metric},
                            optimization={"enabled": optimize, "n_trials": trials, "timeout_seconds": int(timeout) or None},
                            self_training={"enabled": mode == "Self-training", "confidence_threshold": confidence, "max_iterations": iterations},
                            registry={"path": registry_path},
                        )
                        with tempfile.TemporaryDirectory(prefix="automl-x-session-") as tempdir:
                            labeled_path = Path(tempdir) / "labeled.csv"
                            labeled_frame.to_csv(labeled_path, index=False)
                            unlabeled_path = None
                            if mode == "Self-training":
                                unlabeled_frame = read_uploaded_csv(unlabeled_upload)
                                unlabeled_path = Path(tempdir) / "unlabeled.csv"
                                unlabeled_frame.to_csv(unlabeled_path, index=False)
                            with training_slot():
                                st.session_state.pipeline_result = run_pipeline(settings, labeled_path, unlabeled_path)
                    st.session_state.pipeline_settings = settings
                    st.success("Training completed.")
                except (AutoMLError, ValueError, OSError, TrainingBusyError) as exc:
                    st.error(f"Pipeline could not run. Check the data and settings. {exc}")
            if st.session_state.pipeline_result is not None:
                render_results(st.session_state.pipeline_result)
                if st.button("Save selected model to this session's registry"):
                    result = st.session_state.pipeline_result
                    model = result.self_training.model if result.self_training else result.training.best_model
                    schema = result.preprocessing.feature_metadata
                    metric_result = result.self_training_test_metrics or result.training.test_metrics
                    version = save_model_version(
                        registry_path, result.training.best_model_name.replace("_optimized", ""), model,
                        result.preprocessing.preprocessor,
                        {"feature_schema": {"columns": schema.numerical_columns + schema.categorical_columns,
                                            "numerical_columns": schema.numerical_columns,
                                            "categorical_columns": schema.categorical_columns,
                                            "target_column": st.session_state.pipeline_settings.target_column},
                         "selected_model": result.training.best_model_name,
                         "hyperparameters": model.get_params(deep=False),
                         "validation_metrics": (result.self_training_validation_metrics or result.training.validation_results[result.training.best_model_name]).as_dict(),
                         "test_metrics": metric_result.as_dict(),
                         "training_reference": result.preprocessing.training_reference,
                         "selection_metric": st.session_state.pipeline_settings.training.metric,
                         "optimization": st.session_state.pipeline_settings.optimization.model_dump(),
                         "self_training": ({"accepted_pseudo_labels": result.self_training.accepted_total,
                                            "remaining_unlabeled": result.self_training.remaining_unlabeled,
                                            "config": st.session_state.pipeline_settings.self_training.model_dump()} if result.self_training else None)},
                    )
                    st.session_state.registry_versions = list_model_versions(registry_path)
                    st.success(f"Saved version {version}")
    except (AutoMLError, ValueError, OSError) as exc:
        st.error(f"Dataset issue: {exc}")
elif section == "Registry & predictions":
    versions = list_model_versions(registry_path)
    st.subheader("Models saved in this session")
    if not versions:
        st.info("No models saved in this session yet. Train and save a model first.")
    else:
        st.dataframe(pd.DataFrame(versions), width="stretch")
        selected = st.selectbox("Model version", versions, format_func=lambda item: f"{item['model_name']} — {item['version']}")
        artifact_file = registry_path / selected["model_name"] / selected["version"] / "model.joblib"
        if artifact_file.is_file():
            st.download_button(
                "Download trusted model artifact",
                artifact_file.read_bytes(),
                file_name=f"{selected['model_name']}-{selected['version']}.joblib",
                mime="application/octet-stream",
            )
        prediction_upload = st.file_uploader("Feature-only prediction CSV (maximum 10 MB)", type=["csv"], key="predict")
        if prediction_upload:
            try:
                prediction_frame = read_uploaded_csv(prediction_upload)
                payload, metadata = load_model_version(registry_path, selected["version"], selected["model_name"])
                predictions = predict_with_artifact(payload, metadata, prediction_frame)
                fingerprint = (selected["version"], hashlib.sha256(prediction_upload.getvalue()).hexdigest())
                if st.session_state.get("last_prediction_batch") != fingerprint:
                    record_prediction_activity(registry_path, metadata, len(predictions), prediction_confidence(payload, metadata, prediction_frame))
                    st.session_state.last_prediction_batch = fingerprint
                output = prediction_frame.copy()
                output["prediction"] = predictions
                st.dataframe(output.head(100), width="stretch")
                st.download_button("Download predictions CSV", safe_csv_bytes(output), "predictions.csv", "text/csv")
                st.json(selected)
            except (AutoMLError, ValueError, OSError) as exc:
                st.error(f"Prediction failed. Verify the feature columns. {exc}")
elif section == "Monitoring & retraining":
    st.subheader("Monitoring & retraining")
    versions = list_model_versions(registry_path)
    if not versions:
        st.info("Save a trained model in this session to enable monitoring and retraining.")
    else:
        selected = st.selectbox("Registered model", versions, format_func=lambda item: f"{item['model_name']} — {item['version']}", key="monitor_version")
        payload, metadata = load_model_version(registry_path, selected["version"], selected["model_name"])
        summary = monitoring_summary(registry_path, metadata)
        st.caption(f"Trained {summary['trained_at']} · Version {selected['version']}")
        activity = summary["activity"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Predictions", activity["prediction_count"])
        c2.metric("Prediction batches", activity["batches"])
        c3.metric("Mean prediction confidence", f"{activity['mean_confidence']:.3f}" if activity["mean_confidence"] is not None else "Unavailable")
        st.caption(f"Last prediction: {activity['last_prediction_at'] or 'No predictions recorded'}")
        with st.expander("Model version history"):
            st.dataframe(pd.DataFrame([{"model": item["model_name"], "version": item["version"], "trained_at": item["created_at"]} for item in versions]), width="stretch", hide_index=True)
        st.divider()
        st.subheader("Data drift")
        drift_threshold = st.slider("Drift threshold", 0.01, 1.0, 0.1, 0.01)
        drift_upload = st.file_uploader("New feature-only CSV", type=["csv"], key="drift")
        if st.button("Analyze drift", disabled=drift_upload is None):
            try:
                st.session_state.drift_result = None
                if not metadata.get("training_reference"):
                    st.warning("This version has no saved training reference. Train and save a new version to enable drift analysis.")
                else:
                    drift_result = analyze_drift(metadata["training_reference"], read_uploaded_csv(drift_upload), drift_threshold)
                    st.session_state.drift_result = drift_result
                    st.session_state.drift_version = selected["version"]
            except (AutoMLError, ValueError, OSError) as exc:
                st.error(f"Drift analysis failed: {exc}")
        if st.session_state.get("drift_result") and st.session_state.get("drift_version") == selected["version"]:
            drift_result = st.session_state.drift_result
            (st.warning if drift_result["drift_detected"] else st.success)("Distribution changes detected." if drift_result["drift_detected"] else "No changes exceeded the threshold.")
            st.dataframe(pd.DataFrame.from_dict(drift_result["features"], orient="index"), width="stretch")
            for warning in drift_result["warnings"]:
                st.caption(warning)
            st.caption(drift_result["note"])
        st.divider()
        st.subheader("Measured performance")
        performance_threshold = st.slider("Performance drop threshold", 0.0, 1.0, 0.1, 0.01)
        performance_upload = st.file_uploader("New labeled evaluation CSV", type=["csv"], key="performance")
        if st.button("Evaluate saved model", disabled=performance_upload is None):
            try:
                st.session_state.performance_result = None
                st.session_state.performance_result = evaluate_labeled_data(payload, metadata, read_uploaded_csv(performance_upload), performance_threshold)
                st.session_state.performance_version = selected["version"]
            except (AutoMLError, ValueError, OSError) as exc:
                st.error(f"Evaluation failed: {exc}")
        if st.session_state.get("performance_result") and st.session_state.get("performance_version") == selected["version"]:
            performance = st.session_state.performance_result
            if performance["performance_degraded"] is None:
                st.info("No saved reference metrics are available for a drop comparison; current labeled metrics are shown below.")
            else:
                (st.warning if performance["performance_degraded"] else st.success)("Measured performance fell beyond the threshold." if performance["performance_degraded"] else "No measured drop beyond the threshold.")
            st.dataframe(pd.DataFrame([performance["reference_test_metrics"], performance["metrics"]], index=["saved test reference", "new labeled data"]), width="stretch")
        st.divider()
        st.subheader("Controlled retraining")
        st.caption("The candidate is compared with this saved version on the same independent labeled CSV. Nothing is activated automatically.")
        retrain_upload = st.file_uploader("New labeled training CSV", type=["csv"], key="retrain_labeled")
        compare_upload = st.file_uploader("Independent labeled comparison CSV", type=["csv"], key="retrain_evaluation")
        retrain_mode = st.checkbox("Use separate unlabeled data for self-training")
        retrain_unlabeled = st.file_uploader("Unlabeled feature-only CSV", type=["csv"], key="retrain_unlabeled") if retrain_mode else None
        retrain_optimize = st.checkbox("Tune with Optuna", key="retrain_optimize")
        retrain_trials = st.slider("Trials per model", 1, MAX_OPTUNA_TRIALS, 5, disabled=not retrain_optimize, key="retrain_trials")
        retrain_metric = st.selectbox("Comparison metric", ["accuracy", "f1", "precision", "recall"], key="retrain_metric")
        retrain_confidence = st.slider("Pseudo-label confidence", 0.5, 1.0, 0.9, 0.01, disabled=not retrain_mode, key="retrain_confidence")
        retrain_iterations = st.slider("Maximum iterations", 1, 10, 5, disabled=not retrain_mode, key="retrain_iterations")
        if st.button("Retrain and compare", type="primary", disabled=(retrain_upload is None or compare_upload is None or (retrain_mode and retrain_unlabeled is None))):
            try:
                st.session_state.retraining_comparison = None
                settings = Settings(data={"target_column": metadata["feature_schema"]["target_column"]}, training={"metric": retrain_metric},
                                    optimization={"enabled": retrain_optimize, "n_trials": retrain_trials},
                                    self_training={"enabled": retrain_mode, "confidence_threshold": retrain_confidence, "max_iterations": retrain_iterations},
                                    registry={"path": registry_path})
                with st.spinner("Training and comparing on independent labeled data…"):
                    with tempfile.TemporaryDirectory(prefix="automl-retrain-") as tempdir:
                        root = Path(tempdir)
                        training_path, evaluation_path = root / "training.csv", root / "evaluation.csv"
                        read_uploaded_csv(retrain_upload).to_csv(training_path, index=False)
                        read_uploaded_csv(compare_upload).to_csv(evaluation_path, index=False)
                        unlabeled_path = None
                        if retrain_mode:
                            unlabeled_path = root / "unlabeled.csv"
                            read_uploaded_csv(retrain_unlabeled).to_csv(unlabeled_path, index=False)
                        with training_slot():
                            st.session_state.retraining_comparison = retrain_and_compare(payload, metadata, training_path, evaluation_path, settings, unlabeled_path)
                        st.session_state.retraining_settings = settings
                        st.session_state.retraining_version = selected["version"]
                st.success("Retraining comparison completed.")
            except (AutoMLError, ValueError, OSError, TrainingBusyError) as exc:
                st.error(f"Retraining failed: {exc}")
        if st.session_state.get("retraining_comparison") and st.session_state.get("retraining_version") == selected["version"]:
            comparison = st.session_state.retraining_comparison
            st.dataframe(pd.DataFrame([comparison.incumbent_metrics, comparison.candidate_metrics], index=["incumbent", "candidate"]), width="stretch")
            st.info(comparison.reason)
            st.caption(f"Recommendation: {comparison.recommendation}. No version has been activated or replaced.")
            if st.button("Save candidate as a new version"):
                result = comparison.result
                settings = st.session_state.retraining_settings
                model = result.self_training.model if result.self_training else result.training.best_model
                schema = result.preprocessing.feature_metadata
                name = result.training.best_model_name.replace("_optimized", "")
                new_version = save_model_version(registry_path, name, model, result.preprocessing.preprocessor, {
                    "feature_schema": {"columns": schema.numerical_columns + schema.categorical_columns, "numerical_columns": schema.numerical_columns,
                                       "categorical_columns": schema.categorical_columns, "target_column": settings.target_column},
                    "selected_model": result.training.best_model_name, "hyperparameters": model.get_params(deep=False),
                    "validation_metrics": (result.self_training_validation_metrics or result.training.validation_results[result.training.best_model_name]).as_dict(),
                    "test_metrics": (result.self_training_test_metrics or result.training.test_metrics).as_dict(),
                    "training_reference": result.preprocessing.training_reference, "selection_metric": settings.training.metric,
                    "retraining_comparison": {"incumbent_version": selected["version"], "metric": settings.training.metric,
                                              "incumbent_metrics": comparison.incumbent_metrics, "candidate_metrics": comparison.candidate_metrics,
                                              "recommendation": comparison.recommendation},
                    "optimization": settings.optimization.model_dump() if settings.optimization.enabled else None,
                    "self_training": {"config": settings.self_training.model_dump(), "accepted_total": result.self_training.accepted_total} if result.self_training else None})
                st.success(f"Saved candidate version {new_version}. The incumbent remains available.")

st.markdown(
    """
    <footer class="automl-footer">
        <p class="automl-footer-title">AutoML Pipeline</p>
        <p class="automl-footer-subtitle">Final Year Engineering Project · 2026</p>
    </footer>
    """,
    unsafe_allow_html=True,
)

# AutoML Pipeline

**Automated Machine Learning Pipeline with Self-Training Capability**

A collaborative final-year engineering project demonstrating a modular classification workflow for tabular CSV data. It includes an interactive Streamlit dashboard, a command-line interface, and an optional FastAPI service for trusted local use.

## Implemented functionality

- CSV ingestion and dataset validation, including target checks, missing values, duplicates, empty features, and infinite numeric values.
- Reproducible train, validation, and test splitting. Numeric features are median-imputed and scaled; categorical features are mode-imputed and one-hot encoded. Preprocessing is fitted on training data only.
- Logistic Regression and Random Forest training, validation-based model selection, and held-out test evaluation using accuracy, weighted precision, weighted recall, and weighted F1.
- Optional Optuna optimization based on training fits and validation scores.
- Optional confidence-based pseudo-labeling using a separate feature-only dataset. Validation and test splits are excluded from pseudo-labeling.
- Local versioned model artifacts containing the fitted preprocessor and classifier, plus JSON metadata; prediction on schema-compatible CSV data.
- Aggregate training reference statistics, drift analysis, prediction activity/confidence tracking, labeled performance checks, and user-triggered retraining with an independent comparison dataset.
- Streamlit dashboard, CLI, optional REST API, and pytest suite.

Retraining compares the incumbent and candidate on the same supplied labeled evaluation CSV. The system can recommend and save a candidate as a new version after an explicit action; it does not automatically activate it. Repeated decisions on the same comparison dataset can overfit model selection to that dataset.

## Architecture

```text
app.py (Streamlit) ─┐
src/automl/__main__.py (CLI) ─┼─> pipeline.py ─> data validation ─> split and preprocessing
src/automl/api/app.py (optional) ┘                           └─> train / optimize / self-train / evaluate
                                                     ├─> models/registry.py
                                                     └─> monitoring.py and retraining.py
```

- `src/automl/data/`: CSV ingestion and validation.
- `src/automl/preprocessing/`: dataset splitting and leakage-safe transformations.
- `src/automl/models/`: training, Optuna search, pseudo-labeling, and registry persistence.
- `src/automl/evaluation/`: classification metrics and selection.
- `src/automl/monitoring.py`, `retraining.py`, `pipeline.py`: orchestration and monitoring logic.
- `configs/config.yaml`: local configuration defaults.
- `tests/`: unit and API integration tests.
- `scripts/`, `docs/`: project utilities and architecture notes.

## Requirements and installation

Python 3.11 or newer is declared in `pyproject.toml`. Python 3.11 is the recommended starting point for the hosted app and local setup.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

The optional API dependencies can be installed with `python -m pip install -e ".[dev,api]"`.

## Dashboard

```powershell
python -m streamlit run app.py
```

Choose the built-in deterministic synthetic demonstration dataset or upload a labeled CSV. Select the target and training options, then run the workflow. Self-training needs a separate feature-only CSV. Model versions and monitoring are available within the current dashboard session.

**Do not upload confidential, personal, regulated, or otherwise sensitive data to a public demonstration deployment.** The dashboard uses temporary local storage for session model artifacts; files may disappear when the process restarts or the hosting instance is recycled.

## CLI

```powershell
python -m automl --help
python -m automl --data data/raw/dataset.csv --target target
python -m automl --data data/raw/dataset.csv --target target --optimize --trials 5 --save-model
python -m automl --data data/raw/labeled.csv --target target --self-training --unlabeled-data data/raw/unlabeled.csv
python -m automl --list-models
python -m automl --predict-version VERSION_ID --prediction-data data/new-features.csv
```

Settings default to `configs/config.yaml`; `AUTOML_CONFIG_PATH` can select another YAML file. CLI artifacts use the configured registry path (default `artifacts/registry`).

## Optional local API

```powershell
python -m pip install -e ".[api]"
$env:AUTOML_API_REGISTRY_PATH = "artifacts/api-registry"
python -m uvicorn automl.api.app:app --host 127.0.0.1 --port 8000
```

Swagger UI is at `http://127.0.0.1:8000/docs`; ReDoc is at `/redoc`. Routes cover health/info, dataset validation, training and run retrieval/saving, model listing/metadata/prediction, monitoring, drift, labeled evaluation, retraining and result retrieval, and version comparison. FastAPI has no authentication or authorization: keep it on localhost and do not expose it publicly. The Streamlit dashboard calls the Python pipeline directly and does not require FastAPI.

## Tests

```powershell
python -m pytest -q
python -m pip check
```

## Deployment notes

The dashboard entry point is `app.py`; the package uses setuptools with a `src` layout and declares runtime dependencies in `pyproject.toml`. For Streamlit Community Cloud, connect the reviewed repository, select `app.py`, and deploy using the declared project dependencies. Cloud local storage is ephemeral, so saved model versions are not durable. No live deployment URL is claimed here.

### Deployment steps

1. After the project changes have been reviewed and published to your repository, sign in to Streamlit Community Cloud and choose **Create app**.
2. Select `Priyam-Patil/AutoML-Pipeline`, branch `main`, and entry point `app.py`.
3. In advanced settings select Python 3.11 if available. `requirements.txt` installs the local package from `pyproject.toml`, including dashboard dependencies. The optional API and development extras are excluded.
4. Choose an app name such as `automl-pipeline` if available. No application secrets or API keys are required. Configure app visibility in the hosting settings.
5. Deploy after approval. Inspect the build and app logs if startup fails. Check the selected branch, entry point, Python version and dependency installation before retrying.
6. Open the app, train the built-in synthetic demo, save a model, inspect predictions and monitoring, and confirm the session storage notice is visible.

The suggested app name is subject to availability. Deployment has not been performed. The dashboard calls the Python pipeline directly; no separate API service is required.

On Linux or macOS, create and activate an environment with `python3.11 -m venv .venv` and `source .venv/bin/activate`, then run `python -m pip install -e '.[dev]'` and `python -m streamlit run app.py`.

Upload limits and API compute limits are enforced in application code. Joblib is executable serialization: only load trusted application-generated artifacts from the configured local registry. Drift signals feature distribution changes and does not establish accuracy loss. Performance metrics require labeled evaluation data. This educational project is not production-certified and the API has no access control.

**Dependency security notice:** Streamlit currently installs Pillow 13.0.0, which is affected by CVE-2026-137940. Pillow's advisory lists 13.1.0 as patched, but that release was not available on PyPI at the final dependency review. This application accepts CSV uploads and does not use Pillow ImageMath on uploaded images; the unresolved transitive dependency still carries a potential availability risk. Recheck the published Pillow release and run `pip-audit` before deployment. Do not treat this issue as fixed until an unaffected version is installed and verified.

## Attribution and license

The original README identifies **Aniket S. M.** as author ([GitHub](https://github.com/Aniket-S-M)). Original contributor attribution is retained. This repository's Git history begins with a fresh initial import. No license has been added.

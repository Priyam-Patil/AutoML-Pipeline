<div align="center">

# 🤖 AutoML Pipeline

### Automated Machine Learning Pipeline with Self-Training Capability

**FINAL YEAR ENGINEERING PROJECT · 2026**

An intelligent, end-to-end machine learning platform that transforms raw datasets into trained, evaluated, and versioned machine learning models through an automated and interactive workflow.

[![Live Demo](https://img.shields.io/badge/🚀_Live_Demo-Launch_Application-2563EB?style=for-the-badge)](https://automl-workbench.streamlit.app/)
[![GitHub](https://img.shields.io/badge/Source_Code-GitHub-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Priyam-Patil/AutoML-Pipeline)

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine_Learning-AutoML-4F46E5?style=flat-square)
![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?style=flat-square&logo=fastapi&logoColor=white)
![Deployment](https://img.shields.io/badge/Deployment-Streamlit_Cloud-10B981?style=flat-square)

**Automated Training · Intelligent Model Selection · Self-Training · Model Monitoring**

</div>

---

## 📌 Project Overview

**AutoML Pipeline** is a final-year engineering project developed to automate and simplify the complete machine learning lifecycle for structured tabular classification datasets.

The platform combines supervised learning, semi-supervised learning, automated hyperparameter optimization, model versioning, prediction services, and performance monitoring into a single integrated system.

Through an interactive web dashboard, users can upload datasets, configure machine learning workflows, train and evaluate models, generate predictions, detect data drift, and compare retrained models.

The project demonstrates the practical integration of machine learning, artificial intelligence, software engineering, and web application development.

## 🌐 Live Application

<div align="center">

[![Explore AutoML Pipeline](https://img.shields.io/badge/Explore_AutoML_Pipeline-Launch_Live_Demo-4F46E5?style=for-the-badge&logo=streamlit&logoColor=white)](https://automl-workbench.streamlit.app/)

**[automl-workbench.streamlit.app](https://automl-workbench.streamlit.app/)**

</div>

| Resource | Access |
| :--- | :--- |
| Interactive Web Application | [Live Dashboard](https://automl-workbench.streamlit.app/) |
| Source Code | [GitHub Repository](https://github.com/Priyam-Patil/AutoML-Pipeline) |
| Interactive REST API Documentation | `http://localhost:8001/docs` |

## ✨ Key Features

| Feature | Description |
| :--- | :--- |
| 📂 Dataset Management | CSV upload, dataset inspection, schema validation, and target selection. |
| ⚙️ Automated Preprocessing | Missing value handling, categorical encoding, feature scaling, and dataset splitting. |
| 🧠 Automated Model Training | Train multiple classification algorithms through a unified pipeline. |
| 🏆 Intelligent Model Selection | Select the best-performing classifier using validation metrics. |
| 🔄 Semi-Supervised Self-Training | Utilize unlabeled data through confidence-based pseudo-labeling. |
| 🎯 Hyperparameter Optimization | Automated model parameter tuning using Optuna. |
| 📊 Performance Evaluation | Evaluate models using accuracy, precision, recall, and F1-score. |
| 📦 Model Versioning | Save trained models, preprocessing pipelines, and associated metadata. |
| 🔮 Batch Predictions | Generate predictions for new datasets and download results. |
| 📈 Performance Monitoring | Monitor prediction activity, confidence, and labeled model performance. |
| 🔍 Data Drift Detection | Analyze changes in feature distributions and dataset characteristics. |
| ♻️ Model Retraining | Train candidate models and compare them against existing versions. |
| 🔌 REST API | Programmatic access to training, prediction, monitoring, and model management. |
| 💻 Command-Line Interface | Execute machine learning workflows directly from the terminal. |
| 🎨 Interactive Dashboard | Professional interface with organized navigation and responsive layouts. |

## 🖥️ Application Modules

### 🏠 01 — Overview

The central dashboard introduces the platform, its capabilities, and the complete automated machine learning workflow.

- Interactive project overview
- Platform capabilities
- Machine learning workflow visualization
- Quick-start navigation
- Professional and responsive interface

### 📊 02 — Dataset & Training

A dedicated workspace for preparing datasets and configuring machine learning experiments.

- Labeled and unlabeled CSV dataset uploads
- Dataset inspection and validation
- Target column selection
- Automated data preprocessing
- Configurable evaluation metrics
- Supervised and semi-supervised training
- Hyperparameter optimization
- Model comparison and evaluation results

### 📦 03 — Registry & Predictions

A centralized workspace for managing trained models and generating predictions.

- Versioned model storage
- Model metadata and feature schemas
- Saved preprocessing pipelines
- Batch prediction generation
- Prediction confidence information
- Downloadable prediction results

### 📈 04 — Monitoring & Retraining

A dedicated module for analyzing model behavior and evaluating retraining opportunities.

- Prediction activity monitoring
- Confidence analysis
- Numerical and categorical data drift detection
- Labeled performance evaluation
- Candidate model retraining
- Incumbent and candidate model comparison
- Independent model version management

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[CSV Dataset Upload] --> B[Dataset Validation]
    B --> C[Train Validation Test Split]
    C --> D[Automated Preprocessing]

    D --> E[Model Training]
    E --> F[Logistic Regression]
    E --> G[Random Forest]
    E -. Optional .-> H[Optuna Optimization]

    F --> I[Intelligent Model Selection]
    G --> I
    H --> I

    I --> J{Self-Training Enabled?}
    J -->|Yes| K[Confidence-Based Pseudo-Labeling]
    J -->|No| L[Final Model Evaluation]
    K --> L

    L --> M[Versioned Model Registry]
    M --> N[Batch Predictions]
    N --> O[Performance Monitoring]
    O --> P[Data Drift Analysis]
    P --> Q[Candidate Retraining]
    Q --> R[Model Comparison]
    R --> M

    classDef primary fill:#2563EB,color:#FFFFFF,stroke:#1D4ED8
    classDef training fill:#4F46E5,color:#FFFFFF,stroke:#4338CA
    classDef evaluation fill:#0D9488,color:#FFFFFF,stroke:#0F766E
    classDef registry fill:#059669,color:#FFFFFF,stroke:#047857

    class A,B,C,D primary
    class E,F,G,H,I,J,K training
    class L,O,P,Q,R evaluation
    class M,N registry
```

## 🔄 Machine Learning Workflow

| Stage | Process |
| :---: | :--- |
| **01** | Upload and validate structured CSV datasets. |
| **02** | Separate training, validation, and testing datasets. |
| **03** | Fit preprocessing transformations using labeled training data. |
| **04** | Train supported machine learning classifiers. |
| **05** | Optimize model hyperparameters using Optuna when enabled. |
| **06** | Select the best model based on validation performance. |
| **07** | Apply confidence-based self-training when enabled. |
| **08** | Evaluate the final model using held-out test data. |
| **09** | Save the model and preprocessing pipeline in the registry. |
| **10** | Generate predictions and monitor model behavior. |
| **11** | Evaluate retrained candidates using independent labeled data. |

## 🧠 Machine Learning Techniques

### Logistic Regression

A supervised classification algorithm that estimates class probabilities and provides an efficient baseline for structured classification problems.

### Random Forest

An ensemble learning algorithm that combines multiple decision trees to capture complex relationships between dataset features.

### Semi-Supervised Self-Training

A confidence-based learning technique that combines labeled and unlabeled datasets.

The selected classifier generates pseudo-labels for unlabeled samples. Predictions satisfying the configured confidence threshold are incorporated into subsequent training iterations.

### Hyperparameter Optimization

Optuna automates the search for suitable model hyperparameters by evaluating candidate configurations using validation performance.

## 🎯 Supported Training Modes

| Training Mode | Supervised | Self-Training | Optuna |
| :--- | :---: | :---: | :---: |
| Standard Training | ✔ | — | — |
| Semi-Supervised Training | ✔ | ✔ | — |
| Optimized Training | ✔ | — | ✔ |
| Combined Training | ✔ | ✔ | ✔ |

### Self-Training Process

```mermaid
flowchart LR
    A[Labeled Data] --> B[Initial Model]
    C[Unlabeled Data] --> D[Generate Predictions]
    B --> D
    D --> E[Confidence Filtering]
    E --> F[Accepted Pseudo-Labels]
    F --> G[Retrain Model]
    G --> H[Final Evaluation]
    G -. Next Iteration .-> D

    classDef blue fill:#2563EB,color:#FFFFFF,stroke:#1D4ED8
    classDef green fill:#059669,color:#FFFFFF,stroke:#047857
    class A,B,C,D blue
    class E,F,G,H green
```

## 🛠️ Technology Stack

<div align="center">

### Core Technologies

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)

### Machine Learning & Data Science

![Scikit Learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Optuna](https://img.shields.io/badge/Optuna-4F46E5?style=for-the-badge)
![Joblib](https://img.shields.io/badge/Joblib-0D9488?style=for-the-badge)

### Interface & Backend

![HTML5](https://img.shields.io/badge/HTML5-E34F26?style=for-the-badge&logo=html5&logoColor=white)
![CSS3](https://img.shields.io/badge/CSS3-1572B6?style=for-the-badge&logo=css3&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-E92063?style=for-the-badge&logo=pydantic&logoColor=white)
![Uvicorn](https://img.shields.io/badge/Uvicorn-2094F3?style=for-the-badge)
![YAML](https://img.shields.io/badge/YAML-CB171E?style=for-the-badge&logo=yaml&logoColor=white)

### Testing, Version Control & Deployment

![Pytest](https://img.shields.io/badge/Pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)
![Git](https://img.shields.io/badge/Git-F05032?style=for-the-badge&logo=git&logoColor=white)
![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)
![Streamlit Cloud](https://img.shields.io/badge/Streamlit_Cloud-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

</div>

| Technology | Purpose |
| :--- | :--- |
| Python | Core application development |
| Streamlit | Interactive web dashboard |
| Scikit-learn | Machine learning and preprocessing |
| Pandas | Dataset manipulation and analysis |
| NumPy | Numerical computation |
| Optuna | Hyperparameter optimization |
| FastAPI | REST API development |
| Uvicorn | ASGI application server |
| Pydantic | Configuration and data validation |
| Joblib | Model serialization and persistence |
| PyYAML | Configuration management |
| HTML & CSS | Interface styling and presentation |
| Pytest | Automated application testing |
| Streamlit Community Cloud | Web application deployment |

## 📁 Project Structure

```text
AutoML-Pipeline/
│
├── .streamlit/
│   └── config.toml
│
├── src/
│   └── automl/
│       ├── api/
│       │   └── app.py
│       │
│       ├── models/
│       │   ├── trainer.py
│       │   ├── self_training.py
│       │   ├── optimization.py
│       │   └── registry.py
│       │
│       ├── preprocessing/
│       │   └── pipeline.py
│       │
│       ├── pipeline.py
│       ├── monitoring.py
│       ├── retraining.py
│       ├── resource_guard.py
│       ├── session_storage.py
│       ├── csv_export.py
│       └── __main__.py
│
├── scripts/
├── tests/
│
├── app.py
├── pyproject.toml
├── requirements.txt
├── .gitignore
└── README.md
```

The modular architecture separates machine learning logic, preprocessing, API services, model management, monitoring, and application presentation.

## 🚀 Installation & Setup

### Prerequisites

- Python 3.11 or later
- Git
- pip

### Step 1 — Clone the Repository

```bash
git clone https://github.com/Priyam-Patil/AutoML-Pipeline.git
cd AutoML-Pipeline
```

### Step 2 — Create a Virtual Environment

```bash
python -m venv .venv
```

**Windows PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

### Step 3 — Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Step 4 — Run the Application

```bash
python -m streamlit run app.py
```

Open the application in your browser:

**http://localhost:8501**

## 💻 Command-Line Interface

The platform also supports machine learning operations directly from the terminal.

### Standard Training

```bash
python -m automl --data data/raw/dataset.csv --target churn --metric f1
```

### Hyperparameter Optimization

```bash
python -m automl --data data/raw/dataset.csv --target churn --optimize --trials 5
```

### Self-Training

```bash
python -m automl --data data/raw/dataset.csv --target churn --self-training --unlabeled-data data/raw/unlabeled.csv --confidence-threshold 0.90 --max-iterations 5
```

### Save a Trained Model

```bash
python -m automl --data data/raw/dataset.csv --target churn --save-model
```

### List Registered Models

```bash
python -m automl --list-models
```

### Explore Available Commands

```bash
python -m automl --help
```

Replace the example dataset paths and target column with your actual dataset configuration.

## 🔌 REST API

AutoML Pipeline includes a modular FastAPI backend for programmatic access to machine learning services.

### Install API Dependencies

```bash
python -m pip install -e ".[api,dev]"
```

### Start the API Server

```bash
python -m uvicorn automl.api.app:app --host 127.0.0.1 --port 8001
```

### API Documentation

| Service | URL |
| :--- | :--- |
| API Home | http://localhost:8001/ |
| Swagger UI | http://localhost:8001/docs |
| ReDoc | http://localhost:8001/redoc |
| Health Check | http://localhost:8001/health |
| OpenAPI Schema | http://localhost:8001/openapi.json |

### Available Endpoints

| Method | Endpoint | Functionality |
| :---: | :--- | :--- |
| `GET` | `/` | API information |
| `GET` | `/health` | Application health |
| `POST` | `/datasets/validate` | Dataset validation |
| `POST` | `/train` | Model training |
| `GET` | `/runs/{run_id}` | Training results |
| `POST` | `/runs/{run_id}/save` | Model persistence |
| `GET` | `/models` | Registered models |
| `GET` | `/models/{version}` | Model metadata |
| `POST` | `/models/{version}/predict` | JSON predictions |
| `POST` | `/models/{version}/predict-csv` | CSV predictions |
| `GET` | `/models/{version}/monitoring` | Model monitoring |
| `POST` | `/models/{version}/drift` | Data drift analysis |
| `POST` | `/models/{version}/evaluate` | Labeled evaluation |
| `POST` | `/models/{version}/retrain` | Candidate retraining |
| `GET` | `/retraining/{run_id}` | Retraining results |
| `POST` | `/models/compare-versions` | Model comparison |

The REST API is designed for trusted local integration, while the Streamlit dashboard provides the hosted interactive application.

## 📊 Model Performance Evaluation

The platform provides comprehensive classification evaluation through multiple performance metrics.

| Metric | Description |
| :--- | :--- |
| **Accuracy** | Overall proportion of correct predictions. |
| **Precision** | Reliability of positive predictions. |
| **Recall** | Ability to identify actual positive samples. |
| **F1-Score** | Harmonic mean of precision and recall. |

### Evaluation Strategy

- Independent training, validation, and testing datasets
- Training-only preprocessing fitting
- Validation-based model selection
- Automated hyperparameter evaluation
- Held-out test performance measurement
- Independent candidate model comparison

All displayed performance metrics are calculated from actual model training and evaluation results.

## 📦 Model Registry & Versioning

The model registry provides structured management of trained machine learning artifacts.

Each saved model version includes:

- Trained classifier
- Fitted preprocessing pipeline
- Feature schema
- Target column information
- Model hyperparameters
- Evaluation metrics
- Training configuration
- Version metadata

Saved models can be loaded for batch predictions, monitoring, evaluation, and retraining comparisons.

## 📈 Monitoring & Retraining

The monitoring module provides insights into model behavior through prediction activity, confidence analysis, and data distribution comparisons.

The retraining workflow supports:

- Numerical feature drift analysis
- Categorical feature drift analysis
- Missing-value distribution monitoring
- Labeled performance evaluation
- Candidate model training
- Incumbent and candidate comparison
- Independent model version storage

Retraining decisions are based on measured performance using independent labeled evaluation data.

## 🎨 User Interface & Experience

The dashboard is designed with a modern, professional, and accessible interface.

- Clean light-theme presentation
- Blue, indigo, teal, and emerald color palette
- Structured sidebar navigation
- Interactive metric cards
- Organized forms and data tables
- Responsive application layouts
- Subtle transitions and visual feedback
- Consistent typography and spacing
- Fixed project footer
- Downloadable prediction outputs

The interface brings the complete machine learning workflow into a unified and intuitive application.

## 🧪 Testing & Quality Assurance

The project includes **91 passing automated tests** in its latest recorded regression run, covering core machine learning workflows, application services, and dashboard functionality.

![Automated Testing](https://img.shields.io/badge/Automated_Tests-91_Passed-16A34A?style=flat-square&logo=pytest&logoColor=white)
![Python Compatibility](https://img.shields.io/badge/Python_3.11-Verified-3776AB?style=flat-square&logo=python&logoColor=white)

### Test Coverage Areas

- Dataset validation and preprocessing
- Machine learning model training
- Self-training and hyperparameter optimization
- Model selection and evaluation
- Model persistence and batch predictions
- Monitoring and data drift detection
- Retraining and model comparison
- REST API and CLI workflows
- Dashboard navigation and resource management

### Run Automated Tests

```bash
python -m pip install -e ".[api,dev]"
python -m pytest -q
```

## 🛡️ Application Design & Data Handling

The application incorporates structured dataset validation, bounded processing workloads, session-specific model storage, trusted artifact management, and spreadsheet-safe prediction exports.

The hosted application is intended for demonstration using non-confidential tabular datasets. Model artifacts use temporary storage, and the optional REST API is intended for trusted local access.

<details>
<summary><strong>Technical deployment notes</strong></summary>

- The platform supports tabular classification workflows.
- Model performance depends on dataset characteristics and training configuration.
- Self-training and optimization are evaluated using measured results rather than guaranteed performance improvements.
- Hosted session artifacts are temporary.
- Cross-process session cleanup safety has not been fully verified.
- The recorded dependency audit identified CVE-2026-137940 in Pillow 13.0.0. The affected image-processing functionality is not directly used by the CSV-based application. The advisory remains unresolved in the verified environment.

</details>

## 🌍 Deployment

The interactive web application is deployed using **Streamlit Community Cloud**.

| Configuration | Details |
| :--- | :--- |
| Hosting Platform | Streamlit Community Cloud |
| Source Repository | Priyam-Patil/AutoML-Pipeline |
| Deployment Branch | `main` |
| Application Entry Point | `app.py` |
| Python Version | 3.11 |
| Dependency Configuration | `requirements.txt` |
| Application URL | [automl-workbench.streamlit.app](https://automl-workbench.streamlit.app/) |

<div align="center">

[![Launch Application](https://img.shields.io/badge/Launch_Live_Application-2563EB?style=for-the-badge&logo=streamlit&logoColor=white)](https://automl-workbench.streamlit.app/)

</div>

## 🎓 Academic Project Details

| Category | Details |
| :--- | :--- |
| Project Title | Automated Machine Learning Pipeline with Self-Training Capability |
| Project Name | AutoML Pipeline |
| Project Category | Final Year Engineering Project |
| Academic Year | 2026–2027 |
| Degree | Bachelor of Engineering (B.E.) |
| Department | Information Science & Engineering |
| Institution | KLS Gogte Institute of Technology, Belagavi |
| University | Visvesvaraya Technological University, Belagavi |
| Project Domain | Artificial Intelligence, Machine Learning & Software Engineering |

## 🤝 Project Acknowledgements

AutoML Pipeline is a collaborative final-year engineering project integrating machine learning research, practical implementation, and application development.

Original foundational contributions by Aniket S. M. and the contributions of the project team are acknowledged.

---

<div align="center">

## 👨‍💻 Priyam Patil

**Information Science & Engineering**

*KLS Gogte Institute of Technology, Belagavi*

[![GitHub](https://img.shields.io/badge/GitHub-Priyam--Patil-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Priyam-Patil)
[![Project Repository](https://img.shields.io/badge/Project-Repository-4F46E5?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Priyam-Patil/AutoML-Pipeline)
[![Live Application](https://img.shields.io/badge/Live-Application-10B981?style=for-the-badge&logo=streamlit&logoColor=white)](https://automl-workbench.streamlit.app/)

---

### From Raw Data to Intelligent Decisions.

**AutoML Pipeline · Final Year Engineering Project · 2026**

⭐ If you find this project interesting, consider starring the repository.

</div>

# 🤖 AutoML-X — Automated Machine Learning Pipeline

**Final Year Engineering Project | Automated Machine Learning | Python**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![Pytest](https://img.shields.io/badge/Tests-54%20Passed-success?style=flat-square)

## 📌 Overview

AutoML-X is a modular Automated Machine Learning framework designed to simplify and automate core machine learning workflows, from dataset ingestion and validation to preprocessing, model training, selection, and performance evaluation.

Developed as a final-year engineering team project, AutoML-X focuses on reducing repetitive manual tasks, improving data quality, preventing data leakage, and enabling reproducible machine learning workflows through a configurable and extensible architecture.

The framework provides a foundation for intelligent machine learning automation and future integration with self-training, automated retraining, and MLOps capabilities.

## 🎯 Project Objectives

- Automate repetitive machine learning tasks.
- Improve dataset quality through systematic validation.
- Automate numerical and categorical data preprocessing.
- Train and compare multiple machine learning models.
- Select suitable models based on validation performance.
- Prevent data leakage during model development.
- Enable configurable, reproducible, and extensible ML workflows.
- Establish a foundation for self-training and intelligent model lifecycle management.

## ✨ Key Features

### 📂 Automated Data Ingestion

- Load structured datasets from CSV files.
- Support tabular machine learning datasets.
- Handle dataset loading errors through explicit exception handling.

### 🔍 Data Validation

- Detect missing values and duplicate records.
- Identify empty features and non-finite numerical values.
- Validate dataset structure and target columns.
- Identify potential data quality issues before training.

### ⚙️ Automated Data Preprocessing

- Numerical and categorical feature processing.
- Missing-value imputation.
- Numerical feature scaling.
- Categorical feature encoding.
- Reusable preprocessing pipelines.
- Training-only preprocessing to prevent data leakage.

### 📊 Dataset Splitting

- Training, validation, and testing datasets.
- Reproducible dataset splitting.
- Independent validation and final model evaluation.

### 🧠 Machine Learning Models

The framework supports baseline classification algorithms:

- Logistic Regression
- Random Forest

Its modular architecture allows additional machine learning algorithms to be integrated.

### 🏆 Automated Model Selection

- Train multiple candidate models.
- Compare model performance using validation metrics.
- Select the best-performing candidate.
- Evaluate the selected model on held-out test data.

### 📈 Performance Evaluation

Classification performance is assessed using:

- Accuracy
- Precision
- Recall
- F1-score

These metrics support systematic model comparison and performance assessment.

### 🛠️ Configuration Management

- Centralized YAML-based configuration.
- Configurable pipeline parameters.
- Reproducible machine learning experiments.
- Separation of configuration and application logic.

### 🛡️ Logging and Error Handling

- Structured application logging.
- Explicit exception handling.
- Improved debugging and maintainability.

### 🧪 Automated Testing

- Unit and component testing using pytest.
- Validation of core machine learning components.
- 54 automated tests successfully passed.

## 🔄 Machine Learning Workflow

```text
             Input Dataset
                   |
                   v
             Data Ingestion
                   |
                   v
             Data Validation
                   |
                   v
             Dataset Splitting
          /        |         \
      Training  Validation   Testing
          \        |         /
                   v
          Data Preprocessing
          (Fit on training only)
                   |
                   v
             Model Training
          /                 \
 Logistic Regression    Random Forest
          \                 /
                   v
          Validation & Comparison
                   |
                   v
             Model Selection
                   |
                   v
          Held-out Test Evaluation
                   |
                   v
           Performance Metrics
```

The framework separates training, validation, and testing stages to ensure reliable model comparison and reduce the risk of data leakage.

## 🏗️ Project Architecture

```text
AutoML-Pipeline/
│
├── configs/
│   └── config.yaml
│
├── docs/
│   └── architecture.md
│
├── scripts/
│   ├── prepare_telco.py
│   └── preprocessing_demo.py
│
├── src/
│   └── automl/
│       ├── config/
│       │   └── settings.py
│       ├── data/
│       │   ├── ingestion.py
│       │   └── validation.py
│       ├── evaluation/
│       │   └── metrics.py
│       ├── models/
│       │   └── trainer.py
│       ├── preprocessing/
│       │   └── pipeline.py
│       ├── exceptions.py
│       └── logging_config.py
│
├── tests/
│   ├── fixtures/
│   │   └── data/
│   └── test_*.py
│
├── .env.example
├── .gitignore
├── pyproject.toml
└── README.md
```

## 💻 Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application development |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computation |
| Scikit-learn | Preprocessing and machine learning |
| YAML | Configuration management |
| pytest | Automated testing |
| Git & GitHub | Version control and source management |

## 🚀 Getting Started

### Prerequisites

- Python 3.10 or newer, subject to project dependency requirements
- Git
- pip

### 1. Clone the Repository

```bash
git clone https://github.com/Priyam-Patil/AutoML-Pipeline.git
cd AutoML-Pipeline
```

### 2. Create a Virtual Environment

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

If the development dependency group is unavailable:

```bash
pip install -e .
pip install pytest
```

### 4. Run the Preprocessing Demonstration

```bash
python scripts/preprocessing_demo.py
```

### 5. Run Automated Tests

```bash
python -m pytest -v
```

## ⚙️ Configuration

Pipeline configuration is maintained in:

```text
configs/config.yaml
```

The configuration module separates pipeline settings from application logic, allowing the framework to support reproducible and customizable machine learning workflows.

## 📋 Core Modules

| Module | Responsibility |
|---|---|
| Data Ingestion | Loading structured datasets |
| Data Validation | Dataset quality and structure verification |
| Preprocessing | Feature transformation and missing-value handling |
| Model Training | Training candidate machine learning models |
| Model Selection | Comparing candidates using validation performance |
| Evaluation | Calculating model performance metrics |
| Configuration | Managing pipeline settings |
| Logging | Tracking application events and errors |
| Testing | Verifying component functionality |

## ✅ Project Verification

The framework has been verified through automated testing and local machine learning demonstrations.

| Verification | Result |
|---|---|
| Data ingestion | Passed |
| Dataset validation | Passed |
| Data preprocessing | Passed |
| Dataset splitting | Passed |
| Model training | Passed |
| Model selection | Passed |
| Performance evaluation | Passed |
| Automated test suite | 54 tests passed |

## 🌐 Applications

AutoML-X provides a reusable foundation for machine learning applications such as:

- Customer churn prediction
- Customer classification
- Business data analysis
- Predictive analytics
- Tabular classification problems
- Machine learning experimentation
- Automated model comparison

## 🔮 Future Enhancements

The architecture is designed to support further extensions, including:

- End-to-end automated pipeline orchestration.
- Self-training and pseudo-labeling.
- Hyperparameter optimization using Optuna.
- Additional classification and regression algorithms.
- Model persistence and versioning.
- REST API integration using FastAPI.
- Interactive analytics and monitoring dashboards.
- Experiment tracking and model registry.
- Data drift and model performance monitoring.
- Automated retraining workflows.
- Apache Airflow integration.
- Docker-based deployment and CI/CD automation.

## 🎓 Academic Project

**Project Title:** Automated Machine Learning Pipeline with Self-Training Capability

**Project Name:** AutoML-X

**Project Type:** Final Year Engineering Team Project

**Domain:** Artificial Intelligence, Machine Learning, and MLOps

**Core Focus:** Automated machine learning workflows, data preprocessing, model training, intelligent model selection, and performance evaluation.

The current repository represents the verified foundational implementation of the broader academic project.

## 👨‍💻 Project Repository

**Priyam Patil**

- GitHub: [@Priyam-Patil](https://github.com/Priyam-Patil)
- Repository: [AutoML-Pipeline](https://github.com/Priyam-Patil/AutoML-Pipeline)

Developed collaboratively as part of a final-year engineering team project.

---

**AutoML-X — Simplifying Machine Learning Through Automation.**

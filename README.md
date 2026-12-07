# AgriVision AI

AgriVision AI is a multilingual crop-monitoring and decision-support prototype for disease
detection, weather-risk assessment, tomato ripeness grading, explainable yield prediction,
and district-level reporting.

This repository is initialized for the incremental implementation described in the project
documents. The AI models and complete feature behavior are intentionally not implemented yet.

## Intended stack

- Python 3.10+
- TensorFlow / Keras
- scikit-learn and XGBoost
- Grad-CAM and SHAP
- FastAPI
- Streamlit and Plotly
- SQLite
- Open-Meteo API

## Initial structure

- `app/` - Streamlit interface
- `src/agrivision/` - application modules and model components
- `tests/` - unit and integration test placeholders
- `data/` - raw and processed datasets
- `models/` - trained model artifacts
- `reports/` - generated reports
- `notebooks/` - training and exploration notebooks
- `scripts/` - setup and utility scripts

## Setup

Create and activate a virtual environment, then install dependencies:

```powershell
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

## Run placeholders

Open a PowerShell terminal in the project directory.

The full dependency set is installed by:

```powershell
py -3.12 -m pip install -r requirements.txt
```

TensorFlow 2.22 is available under `C:\tf` because Windows long-path policy blocked installation
inside the OneDrive/AppData path. The application adds this path automatically. If TensorFlow is
installed somewhere else, set `AGRIVISION_TENSORFLOW_PATH` to the directory containing the
`tensorflow` package:

```powershell
$env:AGRIVISION_TENSORFLOW_PATH="C:\path\to\python-packages"
```

Streamlit UI:

```powershell
python -m streamlit run app/app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
```

Open `http://127.0.0.1:8501`.

FastAPI service:

```powershell
python -m uvicorn src.agrivision.api:app --host 127.0.0.1 --port 8001 --reload
```

API documentation is available at `http://127.0.0.1:8001/docs`.

Health and report checks:

```powershell
Invoke-RestMethod http://127.0.0.1:8001/health
Invoke-RestMethod http://127.0.0.1:8001/reports
```

Run tests:

```powershell
python -m pytest -q
python -m pip check
```

## Streamlit Community Cloud deployment

The app entry point is `app/app.py`. To deploy it, push the project to a GitHub repository that
you control, then create an app in Streamlit Community Cloud using that repository, branch, and
entry-point path. The app uses `requirements.txt` for dependencies and `.streamlit/config.toml`
for its visual theme.

Before creating a public repository, review its staged files. `.gitignore` excludes the project
documents, raw/processed datasets, uploads, reports, and local database while allowing the trained
disease model and class mapping. Do not force-add ignored documents or user data.

This is a public demo app with no authentication. Its officer dashboard displays reports saved by
the app, so do not use it for private or personally identifying farm records. Streamlit Community
Cloud's filesystem is not a durable database; reports and uploaded files may be lost when the app
restarts.

The initial disease model is trained and saved in `models/disease_model.keras`. Ripeness and yield
model artifacts are not yet trained, so those modules still return explicit
`model_unavailable` states until they are implemented and trained.

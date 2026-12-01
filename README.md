# BridgeRisk

BridgeRisk is a prototype web application for exploring bridge deterioration risk from National Bridge Inventory (NBI) inspection data. It uses a Random Survival Forest trained on 2021–2025 inspection events and returns estimated survival probabilities, a risk category, and a survival curve for a bridge.

> **Important:** This is a research and decision-support prototype, not an engineering assessment or a replacement for inspections. Predictions depend on the training data and model assumptions; validate them before making operational decisions.

## What it does

- Accepts bridge age, average daily traffic (ADT), coordinates, structure kind, and structure type.
- Estimates survival probabilities at 1, 5, 10, 15, and 20 years, plus a yearly curve through 30 years.
- Assigns a relative risk category (Low, Moderate, High, or Critical).
- Provides structure-kind and structure-type options through the API.

## Project layout

```text
app.py                                      Flask application and prediction API
frontend/index.html                         Web interface
processing/train_5yr_model.py               Model-training pipeline
output/inspection_events/                   Large local training input
output/model_5yr/                           Trained model and supporting artifacts
```

## Requirements

Python and the packages Flask, NumPy, pandas, joblib, scikit-learn, scikit-survival, and DuckDB are used by the application and training script.

Create and activate a virtual environment on Windows, then install the packages:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install Flask numpy pandas joblib scikit-learn scikit-survival duckdb
```

Use a Python version supported by the installed `scikit-survival` release.

## Run the application

The API requires these trained artifacts in `output/model_5yr/`:

- `rsf_5yr_model.pkl`
- `rsf_5yr_imputer.pkl`
- `rsf_5yr_features.pkl`

With the artifacts available, start the app from the project directory:

```powershell
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). The API also provides `/api/health`, `/api/options`, and `POST /api/predict`.

The application and training script resolve the project directory from their own file locations, so they can be run from a clone without editing an absolute path.

## Train the model

Place the prepared inspection-events CSV at:

```text
output/inspection_events/bridge_inspection_events_provisional.csv
```

Then run:

```powershell
python processing/train_5yr_model.py
```

The script writes model artifacts and derived datasets to `output/model_5yr/`. Training also creates a full survival dataset, which can require substantial disk space. `N_ESTIMATORS` and `SAMPLE_SIZE` can be set as environment variables to adjust the training run.

## Large files and GitHub

The inspection-events CSV and trained model are data/artifact files, not source code. The CSV is several gigabytes and the current model file is over GitHub's 100 MB per-file limit. `.gitignore` keeps the CSV, the generated full survival dataset, and the oversized model file out of new commits while leaving local copies available. Keep the CSV at the training path above. To run the app from a fresh clone, obtain the model artifacts separately, use Git LFS where appropriate, or provide a separate download with suitable access and usage terms.

The local `.venv` environment should also not be uploaded; recreate it using the setup commands above.

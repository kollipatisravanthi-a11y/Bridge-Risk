@echo off
echo ============================================================
echo  Bridge Health Predictor — Startup
echo ============================================================
echo.

REM 1) Train model if not already trained
IF NOT EXIST "output\model_5yr\rsf_5yr_model.pkl" (
    echo [1/2] Training 5-year RSF model ...  (this may take 5-10 min)
    .venv\Scripts\python.exe processing\train_5yr_model.py
    echo.
) ELSE (
    echo [1/2] Model already trained - skipping.
)

REM 2) Start Flask server
echo [2/2] Starting Flask server on http://127.0.0.1:5000
echo       Press Ctrl+C to stop.
echo.
.venv\Scripts\python.exe app.py

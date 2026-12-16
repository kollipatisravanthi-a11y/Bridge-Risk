@echo off
echo ============================================================
echo  Bridge Health Predictor — Startup
echo ============================================================
echo.

REM 1) Train 15-year hybrid model if not already trained
IF NOT EXIST "output\model_15yr\rsf_15yr_model.pkl" (
    echo [1/2] Training 15-year RSF + Time-Series hybrid model ...
    .venv\Scripts\python.exe processing\train_15yr_hybrid.py
    echo.
) ELSE (
    echo [1/2] 15-year hybrid model already trained - skipping.
)

REM 2) Start Flask server
echo [2/2] Starting Flask server on http://127.0.0.1:5000
echo       Press Ctrl+C to stop.
echo.
.venv\Scripts\python.exe app.py

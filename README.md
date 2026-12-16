# BridgeRisk AI

**BridgeRisk AI** is a structural deterioration and survival forecasting web application built on **15+ years (`2010–2025`) of National Bridge Inventory (NBI)** inspection records. It combines a **Random Survival Forest (RSF)** for right-censored time-to-deterioration modeling with an **Autoregressive Panel Time-Series Forecaster** (`HistGradientBoostingRegressor`) to predict both survival probabilities and year-by-year NBI condition ratings (`0–9`).

> **Important:** This is a research and decision-support prototype, not an engineering assessment or a replacement for physical NBI inspections. Validate predictions against site-specific engineering data before making operational decisions.

---

## Key Capabilities

- **Manual Bridge Parameter Entry:** Evaluates bridges using `Year Built` (`NBI 027`), `Baseline Year`, `Current NBI Condition Rating` (`058–060`), `Average Daily Traffic` (`NBI 029`), `Latitude/Longitude` (`NBI 016/017`), `Structure Kind` (`NBI 043A`), and `Structure Type` (`NBI 043B`).
- **15-Year Hybrid Forecasting (`2010–2025`):**
  - **Random Survival Forest (RSF):** Estimates survival probability $S_{\text{RSF}}(t)$ that the overall condition rating remains $> 4$ (Fair or better) at `1`, `5`, `10`, `15`, and `20` years.
  - **Time-Series Condition Forecaster:** Rolls forward annual NBI condition rating predictions $\hat{R}(t)$ (`0–9` scale) and derives time-series survival $S_{\text{TS}}(t)$ using empirical forecast uncertainty ($\sigma / \sqrt{\text{yr}}$).
  - **Hybrid Ensemble:** Combines `0.60 × RSF + 0.40 × Time-Series` for unified survival and deterioration risk curves through Year 30.
- **Interactive Engineering Dashboard:** Includes one-click sample bridge presets, live US coordinate pin preview, cohort percentile gauge (`P25`/`P50`/`P75`), dual-mode chart (**Survival %** vs. **NBI Rating 0–9**), risk-tier inspection guidance (`Low`, `Moderate`, `High`, `Critical`), and print/PDF report export.

---

## Model Benchmarks

| Model | Data Span | Trees / Iterations | Sample / Transitions | Test Performance |
| :--- | :--- | :--- | :--- | :--- |
| **5-Year RSF** | `2021–2025` | `100` trees | `50,000` bridges | C-index: `0.7632` |
| **10-Year RSF** | `2016–2025` | `100` trees | `60,000` bridges | C-index: `0.7916` |
| **10-Year RSF** | `2016–2025` | `300` trees | `60,000` bridges | C-index: `0.7931` |
| **15-Year RSF (Active)** | `2010–2025` | `300` trees | `60,000` bridges (`478,316` eligible) | **C-index: `0.8010`** |
| **15-Year Time-Series (Active)** | `2010–2025` | `500` iterations | `150,000` transitions (`3,262,622` valid) | **MAE: `0.2309` · RMSE: `0.4427` · $R^2$: `0.8816`** |

---

## Project Layout

```text
app.py                                      Flask API & hybrid inference server
frontend/index.html                         BridgeRisk AI web dashboard
start.bat                                   Windows one-click train (if needed) + launch script
processing/
  train_5yr_model.py                        5-year RSF training script (2021–2025)
  train_10yr_hybrid.py                      10-year RSF + Time-Series training script (2016–2025)
  train_15yr_hybrid.py                      15-year RSF + Time-Series training script (2010–2025)
output/
  inspection_events/                        Prepared NBI inspection-event CSV (local, gitignored)
  model_15yr/                               Active 15-year RSF + Time-Series artifacts & metrics
  model_10yr/                               10-year RSF + Time-Series artifacts & metrics
  model_5yr/                                5-year RSF artifacts & metrics
```

---

## Requirements & Setup

Create and activate a virtual environment on Windows, then install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install Flask numpy pandas scipy joblib scikit-learn scikit-survival duckdb
```

---

## Training & Running the Application

1. Place the prepared inspection-events CSV at:
   `output/inspection_events/bridge_inspection_events_provisional.csv`
2. Train the 15-year hybrid models (generates `rsf_15yr_model.pkl`, `ts_15yr_model.pkl`, and metrics in `output/model_15yr/`):

   ```powershell
   .venv\Scripts\python.exe processing\train_15yr_hybrid.py
   ```

   *(Optional environment variables: `N_ESTIMATORS`, `RSF_SAMPLE_SIZE`, `TS_SAMPLE_SIZE`.)*

3. Start the Flask server (or double-click `start.bat`):

   ```powershell
   .venv\Scripts\python.exe app.py
   ```

4. Open [http://127.0.0.1:5000](http://127.0.0.1:5000).

### API Endpoints
- `GET /api/health` — Model status, active span, RSF C-index, and Time-Series MAE.
- `GET /api/options` — NBI Structure Kind (`043A`) and Structure Type (`043B`) lookup options.
- `POST /api/predict` — Returns `risk_category`, `risk_score`, `risk_percentiles`, `survival_probabilities` (hybrid), `rsf_probabilities`, `ts_probabilities`, and the 30-year `curve` (including `predicted_rating`).

---

## Large Files & GitHub

Raw NBI annual `.txt` files, `output/inspection_events/*.csv`, and the multi-gigabyte RSF forest files (`rsf_5yr_model.pkl`, `rsf_10yr_model.pkl`, `rsf_15yr_model.pkl`) exceed GitHub's 100 MB per-file limit and are excluded via `.gitignore`. After cloning, run `processing/train_15yr_hybrid.py` (or `start.bat`) to regenerate the local RSF `.pkl` artifact.

---

## Supporting Research

- Lu, M., & Guler, S. I. (2022). *Comparison of Random Survival Forest with Accelerated Failure Time-Weibull Model for Bridge Deck Deterioration*. Transportation Research Record, 2676(7), 296–311. https://doi.org/10.1177/03611981221078281
- Ishwaran, H., Kogalur, U. B., Blackstone, E. H., & Lauer, M. S. (2008). *Random survival forests*. The Annals of Applied Statistics, 2(3), 841–860. https://doi.org/10.1214/08-AOAS169

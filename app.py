"""
Bridge Risk Prediction API — 10-Year Hybrid (RSF + Time-Series)
===============================================================
Flask backend that:
 1. Accepts user inputs (year_built, current_year, current_rating, adt, lat/lon,
    structure_kind, structure_type)
 2. Runs both:
    - 10-Year Random Survival Forest (2016–2025)
    - 10-Year Autoregressive Panel Time-Series Forecaster (NBI rating 0–9)
 3. Returns combined hybrid survival probabilities (1, 5, 10, 15, 20 yr),
    individual RSF & Time-Series curves, predicted NBI condition rating trajectory,
    and risk tier (Low / Moderate / High / Critical).

Run:
    cd C:/Users/kolli/Downloads/Bridge_Risk
    .venv/Scripts/python app.py
Then open http://127.0.0.1:5000
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request
from scipy.stats import norm

BASE = Path(r"C:\Users\kolli\Downloads\Bridge_Risk")
MODEL_DIR = BASE / "output" / "model_15yr"
STATIC_DIR = BASE / "frontend" / "static"

app = Flask(__name__, static_folder=str(STATIC_DIR))

# ── Load 15-year hybrid model artifacts at startup ───────────────────────────
print("Loading 15-year hybrid models (RSF + Time-Series) …", flush=True)
rsf = joblib.load(MODEL_DIR / "rsf_15yr_model.pkl")
imputer = joblib.load(MODEL_DIR / "rsf_15yr_imputer.pkl")
rsf_features = joblib.load(MODEL_DIR / "rsf_15yr_features.pkl")
rsf.set_params(verbose=0)

ts_model = joblib.load(MODEL_DIR / "ts_15yr_model.pkl")
ts_features = joblib.load(MODEL_DIR / "ts_15yr_features.pkl")
ts_meta = json.loads((MODEL_DIR / "ts_15yr_metadata.json").read_text(encoding="utf-8"))

print(
    f"Models loaded. RSF features: {len(rsf_features)} | "
    f"TS features: {len(ts_features)} | C-index: {ts_meta['rsf_c_index']:.4f}",
    flush=True,
)

STRUCTURE_KIND_LABELS = {
    "0": "Other",
    "1": "Concrete",
    "2": "Concrete continuous",
    "3": "Steel",
    "4": "Steel continuous",
    "5": "Prestressed concrete",
    "6": "Prestressed concrete continuous",
    "7": "Wood or timber",
    "8": "Masonry",
    "9": "Aluminum / wrought / cast iron",
}

STRUCTURE_TYPE_LABELS = {
    "00": "Other",
    "01": "Slab",
    "02": "Stringer/multi-beam",
    "03": "Girder & floorbeam",
    "04": "T-beam",
    "05": "Box beam (precast)",
    "06": "Double tee",
    "07": "Tee-beam",
    "08": "Deck truss",
    "09": "Thru truss",
    "10": "Pony/half-thru truss",
    "11": "Suspension",
    "12": "Movable – lift",
    "13": "Movable – bascule",
    "14": "Movable – swing",
    "15": "Tunnel",
    "16": "Culvert",
    "17": "Mixed types",
    "21": "Segmental box girder",
    "22": "Channel beam",
}


def build_rsf_vector(
    age: float,
    adt: float,
    lat: float,
    lon: float,
    structure_kind: str,
    structure_type: str,
) -> pd.DataFrame:
    row = {f: 0.0 for f in rsf_features}
    row["BASELINE_AGE"] = age
    row["LOG_ADT"] = float(np.log1p(max(0.0, adt)))
    row["LATITUDE"] = lat if 17 <= lat <= 72 else np.nan
    row["LONGITUDE"] = -abs(lon) if abs(lon) <= 180 else np.nan

    kind_col = f"STRUCTURE_KIND_043A_{structure_kind}"
    if kind_col in row:
        row[kind_col] = 1.0

    type_key = structure_type.zfill(2)
    type_col = f"STRUCTURE_TYPE_043B_{type_key}"
    if type_col in row:
        row[type_col] = 1.0

    X_df = pd.DataFrame([row], columns=rsf_features)
    X_imp = imputer.transform(X_df)
    return pd.DataFrame(X_imp, columns=rsf_features)


def forecast_time_series(
    initial_rating: float,
    age: float,
    adt: float,
    lat: float,
    lon: float,
    structure_kind: str,
    structure_type: str,
    max_years: int = 30,
) -> list[dict]:
    """Autoregressive 1-year-step forecast of NBI Condition Rating (0-9)."""
    base_row = {f: 0.0 for f in ts_features}
    base_row["DELTA_YEARS"] = 1.0
    base_row["LOG_ADT"] = float(np.log1p(max(0.0, adt)))
    base_row["LATITUDE"] = lat if 17 <= lat <= 72 else np.nan
    base_row["LONGITUDE"] = -abs(lon) if abs(lon) <= 180 else np.nan

    kind_col = f"STRUCTURE_KIND_043A_{structure_kind}"
    if kind_col in base_row:
        base_row[kind_col] = 1.0

    type_key = structure_type.zfill(2)
    type_col = f"STRUCTURE_TYPE_043B_{type_key}"
    if type_col in base_row:
        base_row[type_col] = 1.0

    sigma_step = float(ts_meta.get("ts_sigma_per_sqrt_yr", 0.45))
    curr_rating = float(np.clip(initial_rating, 0.0, 9.0))
    results = []

    for yr in range(1, max_years + 1):
        step_row = dict(base_row)
        step_row["PREV_RATING"] = curr_rating
        step_row["AGE_AT_PREV"] = age + (yr - 1)
        X_step = pd.DataFrame([step_row], columns=ts_features)

        pred = float(ts_model.predict(X_step)[0])
        pred = float(np.clip(pred, 0.0, 9.0))
        # Natural aging trajectory without unmodeled major reconstruction
        pred = min(pred, curr_rating)
        curr_rating = pred

        sigma_t = sigma_step * np.sqrt(yr)
        # Probability condition rating stays > 4 (i.e. >= 4.5 continuous threshold)
        ts_surv_prob = float(1.0 - norm.cdf((4.5 - pred) / max(sigma_t, 1e-6)))
        ts_surv_prob = float(np.clip(ts_surv_prob, 0.0, 1.0))

        results.append(
            {
                "year": yr,
                "predicted_rating": round(pred, 2),
                "rating_low": round(float(np.clip(pred - sigma_t, 0.0, 9.0)), 2),
                "rating_high": round(float(np.clip(pred + sigma_t, 0.0, 9.0)), 2),
                "ts_surv_prob": ts_surv_prob,
            }
        )
    return results


def categorise_risk(risk_score: float, percentiles: dict) -> str:
    if risk_score >= percentiles["p75"]:
        return "Critical"
    if risk_score >= percentiles["p50"]:
        return "High"
    if risk_score >= percentiles["p25"]:
        return "Moderate"
    return "Low"


_PERCENTILES: dict = {}


def get_percentiles() -> dict:
    global _PERCENTILES
    if _PERCENTILES:
        return _PERCENTILES
    sample_path = MODEL_DIR / "survival_15yr_sample.csv"
    if sample_path.exists():
        df = pd.read_csv(sample_path, nrows=5000)
        X_rows = []
        for _, row_s in df.iterrows():
            age = row_s.get("BASELINE_AGE", np.nan)
            adt = row_s.get("ADT_029", 0)
            lat = row_s.get("LATITUDE", np.nan)
            lon = row_s.get("LONGITUDE", np.nan)
            kind = str(row_s.get("STRUCTURE_KIND_043A", "1")).strip()
            stype = str(row_s.get("STRUCTURE_TYPE_043B", "1")).strip().zfill(2)
            X_rows.append(build_rsf_vector(age, adt, lat, lon, kind, stype).iloc[0].to_numpy())
        X_df = pd.DataFrame(np.vstack(X_rows), columns=rsf_features)
        scores = rsf.predict(X_df)
        _PERCENTILES = {
            "p25": float(np.percentile(scores, 25)),
            "p50": float(np.percentile(scores, 50)),
            "p75": float(np.percentile(scores, 75)),
        }
    else:
        _PERCENTILES = {"p25": 0.33, "p50": 0.50, "p75": 0.67}
    return _PERCENTILES


@app.route("/")
def index():
    frontend = BASE / "frontend" / "index.html"
    return frontend.read_text(encoding="utf-8")


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    try:
        year_built = float(data["year_built"])
        current_year = float(data.get("current_year", 2025))
        current_rating = float(data.get("current_rating", 7.0))
        age = max(0.0, current_year - year_built)
        adt = float(data.get("adt", 5000))
        lat = float(data.get("latitude", 38.0))
        lon = float(data.get("longitude", -97.0))
        structure_kind = str(data.get("structure_kind", "1")).strip()
        structure_type = str(data.get("structure_type", "02")).strip().zfill(2)
        horizon_years = [1, 5, 10, 15, 20]
    except (KeyError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400

    X_rsf = build_rsf_vector(age, adt, lat, lon, structure_kind, structure_type)
    surv_fn = rsf.predict_survival_function(X_rsf)[0]
    risk_raw = float(rsf.predict(X_rsf)[0])

    ts_forecast = forecast_time_series(
        initial_rating=current_rating,
        age=age,
        adt=adt,
        lat=lat,
        lon=lon,
        structure_kind=structure_kind,
        structure_type=structure_type,
        max_years=30,
    )

    w_rsf = float(ts_meta.get("rsf_weight", 0.60))
    w_ts = float(ts_meta.get("ts_weight", 0.40))

    curve = []
    survival_probs = {}
    rsf_probs = {}
    ts_probs = {}

    for yrs in range(1, 31):
        days = yrs * 365
        idx = np.searchsorted(surv_fn.x, days, side="right") - 1
        p_rsf = float(surv_fn.y[max(0, idx)]) if idx >= 0 else 1.0
        ts_step = ts_forecast[yrs - 1]
        p_ts = ts_step["ts_surv_prob"]
        p_comb = float(np.clip(w_rsf * p_rsf + w_ts * p_ts, 0.0, 1.0))

        curve.append(
            {
                "year": yrs,
                "survival_prob": round(p_comb, 4),
                "rsf_prob": round(p_rsf, 4),
                "ts_prob": round(p_ts, 4),
                "deterioration_prob": round(1.0 - p_comb, 4),
                "predicted_rating": ts_step["predicted_rating"],
                "rating_low": ts_step["rating_low"],
                "rating_high": ts_step["rating_high"],
            }
        )
        if yrs in horizon_years:
            key = f"{yrs}yr"
            survival_probs[key] = round(p_comb, 4)
            rsf_probs[key] = round(p_rsf, 4)
            ts_probs[key] = round(p_ts, 4)

    pct = get_percentiles()
    risk_cat = categorise_risk(risk_raw, pct)

    return jsonify(
        {
            "age": age,
            "current_rating": current_rating,
            "adt": adt,
            "latitude": lat,
            "longitude": lon,
            "structure_kind_label": STRUCTURE_KIND_LABELS.get(structure_kind, "Unknown"),
            "structure_type_label": STRUCTURE_TYPE_LABELS.get(structure_type, "Unknown"),
            "risk_score": round(risk_raw, 4),
            "risk_category": risk_cat,
            "risk_percentiles": pct,
            "survival_probabilities": survival_probs,
            "rsf_probabilities": rsf_probs,
            "ts_probabilities": ts_probs,
            "curve": curve,
            "model_info": {
                "years": "2010–2025 (15+ Years)",
                "rsf_c_index": round(ts_meta["rsf_c_index"], 4),
                "ts_mae": round(ts_meta["ts_mae"], 4),
                "ts_r2": round(ts_meta["ts_r2"], 4),
                "ts_sigma": round(ts_meta.get("ts_sigma_per_sqrt_yr", 0.3374), 4),
                "weights": {"rsf": w_rsf, "time_series": w_ts},
            },
        }
    )


@app.route("/api/options", methods=["GET"])
def options():
    return jsonify(
        {
            "structure_kinds": [
                {"value": k, "label": f"{k} – {v}"}
                for k, v in STRUCTURE_KIND_LABELS.items()
            ],
            "structure_types": [
                {"value": k, "label": f"{k} – {v}"}
                for k, v in STRUCTURE_TYPE_LABELS.items()
            ],
        }
    )


@app.route("/api/health")
def health():
    return jsonify(
        {
            "status": "ok",
            "model": "Hybrid-RSF-TS-15yr-2010-2025",
            "rsf_c_index": round(ts_meta["rsf_c_index"], 4),
            "ts_mae": round(ts_meta["ts_mae"], 4),
        }
    )


if __name__ == "__main__":
    get_percentiles()
    app.run(host="0.0.0.0", port=5000, debug=False)

"""
Bridge Risk Prediction API
==========================
Flask backend that:
 1. Accepts user inputs (age, ADT, lat/lon, structure kind/type)
 2. Returns survival probability at 1-5-10-15-20 year horizons
 3. Returns risk category (Low / Moderate / High / Critical)
 4. Returns feature importance values

Run:
    cd C:/Users/kolli/Downloads/Bridge_Risk
    .venv/Scripts/python app.py
Then open http://127.0.0.1:5000
"""

from flask import Flask, request, jsonify, render_template_string, send_from_directory
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import os

BASE        = Path(__file__).resolve().parent
MODEL_DIR   = BASE / "output" / "model_5yr"
STATIC_DIR  = BASE / "frontend" / "static"

app = Flask(__name__, static_folder=str(STATIC_DIR))

# ── load model artifacts once at startup ─────────────────────────────────────
print("Loading model …", flush=True)
rsf      = joblib.load(MODEL_DIR / "rsf_5yr_model.pkl")
imputer  = joblib.load(MODEL_DIR / "rsf_5yr_imputer.pkl")
features = joblib.load(MODEL_DIR / "rsf_5yr_features.pkl")
rsf.set_params(verbose=0)
print(f"Model loaded. Features: {len(features)}", flush=True)

# NBI lookup tables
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


def build_input_vector(age: float, adt: float, lat: float, lon: float,
                       structure_kind: str, structure_type: str) -> np.ndarray:
    """Construct a feature row that matches training column layout."""
    row = {f: 0.0 for f in features}
    row["BASELINE_AGE"] = age
    row["LOG_ADT"]      = float(np.log1p(max(0, adt)))
    row["LATITUDE"]     = lat if 17 <= lat <= 72 else np.nan
    row["LONGITUDE"]    = -abs(lon) if abs(lon) <= 180 else np.nan  # always negative for US

    # One-hot encode structure kind
    kind_col = f"STRUCTURE_KIND_043A_{structure_kind}"
    if kind_col in row:
        row[kind_col] = 1.0

    # One-hot encode structure type (zero-pad to 2 digits)
    type_key = structure_type.zfill(2)
    type_col = f"STRUCTURE_TYPE_043B_{type_key}"
    if type_col in row:
        row[type_col] = 1.0

    X_df = pd.DataFrame([row], columns=features)
    X_imp = imputer.transform(X_df)
    return X_imp


def categorise_risk(risk_score: float, percentiles: dict) -> str:
    if risk_score >= percentiles["p75"]:
        return "Critical"
    elif risk_score >= percentiles["p50"]:
        return "High"
    elif risk_score >= percentiles["p25"]:
        return "Moderate"
    else:
        return "Low"


# Pre-compute baseline risk distribution from the training data
_BASELINE_SAMPLE = None
_PERCENTILES = {}

def get_percentiles():
    global _BASELINE_SAMPLE, _PERCENTILES
    if _PERCENTILES:
        return _PERCENTILES
    sample_path = MODEL_DIR / "survival_5yr_sample.csv"
    if sample_path.exists():
        from sklearn.impute import SimpleImputer
        df = pd.read_csv(sample_path, nrows=5000)
        # Build features for sample
        X_rows = []
        for _, row_s in df.iterrows():
            age = row_s.get("BASELINE_AGE", np.nan)
            adt = row_s.get("ADT_029", 0)
            lat = row_s.get("LATITUDE", np.nan)
            lon = row_s.get("LONGITUDE", np.nan)
            kind = str(row_s.get("STRUCTURE_KIND_043A", "1")).strip()
            stype = str(row_s.get("STRUCTURE_TYPE_043B", "1")).strip().zfill(2)
            X_rows.append(build_input_vector(age, adt, lat, lon, kind, stype)[0])
        X_arr = np.vstack(X_rows)
        scores = rsf.predict(X_arr)
        _PERCENTILES = {
            "p25": float(np.percentile(scores, 25)),
            "p50": float(np.percentile(scores, 50)),
            "p75": float(np.percentile(scores, 75)),
        }
    else:
        _PERCENTILES = {"p25": 0.33, "p50": 0.50, "p75": 0.67}
    return _PERCENTILES


# ── routes ───────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    frontend = BASE / "frontend" / "index.html"
    return frontend.read_text(encoding="utf-8")


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    try:
        year_built      = float(data["year_built"])
        current_year    = float(data.get("current_year", 2025))
        age             = max(0, current_year - year_built)
        adt             = float(data.get("adt", 5000))
        lat             = float(data.get("latitude", 38.0))
        lon             = float(data.get("longitude", -97.0))
        structure_kind  = str(data.get("structure_kind", "1")).strip()
        structure_type  = str(data.get("structure_type", "02")).strip().zfill(2)
        horizon_years   = [1, 5, 10, 15, 20]
    except (KeyError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400

    X_imp = build_input_vector(age, adt, lat, lon, structure_kind, structure_type)

    # Survival function
    surv_fn  = rsf.predict_survival_function(X_imp)[0]
    risk_raw = float(rsf.predict(X_imp)[0])

    survival_probs = {}
    for yrs in horizon_years:
        days = yrs * 365
        idx  = np.searchsorted(surv_fn.x, days, side="right") - 1
        prob = float(surv_fn.y[max(0, idx)]) if idx >= 0 else 1.0
        survival_probs[f"{yrs}yr"] = round(prob, 4)

    pct = get_percentiles()
    risk_cat = categorise_risk(risk_raw, pct)

    # Build fine-grained curve (every year up to 30)
    curve = []
    for yrs in range(1, 31):
        days = yrs * 365
        idx  = np.searchsorted(surv_fn.x, days, side="right") - 1
        prob = float(surv_fn.y[max(0, idx)]) if idx >= 0 else 1.0
        curve.append({"year": yrs, "survival_prob": round(prob, 4),
                      "deterioration_prob": round(1 - prob, 4)})

    # Feature contributions (approximate: effect of each categorical flag)
    contrib = {}
    if structure_kind in STRUCTURE_KIND_LABELS:
        contrib["structure_kind"] = STRUCTURE_KIND_LABELS[structure_kind]
    if structure_type.lstrip("0") in STRUCTURE_TYPE_LABELS or structure_type in STRUCTURE_TYPE_LABELS:
        contrib["structure_type"] = STRUCTURE_TYPE_LABELS.get(
            structure_type, STRUCTURE_TYPE_LABELS.get(structure_type.lstrip("0") or "00", "Unknown")
        )

    return jsonify({
        "age": age,
        "adt": adt,
        "latitude": lat,
        "longitude": lon,
        "structure_kind_label": STRUCTURE_KIND_LABELS.get(structure_kind, "Unknown"),
        "structure_type_label": STRUCTURE_TYPE_LABELS.get(structure_type, "Unknown"),
        "risk_score": round(risk_raw, 4),
        "risk_category": risk_cat,
        "risk_percentiles": pct,
        "survival_probabilities": survival_probs,
        "curve": curve,
    })


@app.route("/api/options", methods=["GET"])
def options():
    """Return dropdown options for the frontend."""
    return jsonify({
        "structure_kinds": [{"value": k, "label": f"{k} – {v}"}
                            for k, v in STRUCTURE_KIND_LABELS.items()],
        "structure_types": [{"value": k, "label": f"{k} – {v}"}
                            for k, v in STRUCTURE_TYPE_LABELS.items()],
    })


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "model": "RSF-5yr-2021-2025"})


if __name__ == "__main__":
    get_percentiles()          # warm up percentiles
    app.run(host="0.0.0.0", port=5000, debug=False)

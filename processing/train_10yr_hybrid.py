"""
Bridge Deterioration Hybrid Model — Last 10 Years (2016–2025)
=============================================================
Trains two complementary models on 10 years of NBI inspection data:
  1. Random Survival Forest (RSF) on right-censored time-to-deterioration (rating <= 4)
  2. Autoregressive Panel Time-Series Model (HistGradientBoostingRegressor) on
     longitudinal inspection transitions (R_t -> R_{t+dt}) to forecast future
     NBI Condition Ratings (0-9) and time-series survival probabilities.

Outputs in output/model_10yr/:
  - rsf_10yr_model.pkl
  - rsf_10yr_imputer.pkl
  - rsf_10yr_features.pkl
  - ts_10yr_model.pkl
  - ts_10yr_features.pkl
  - ts_10yr_metadata.json
  - hybrid_10yr_metrics.csv
  - survival_10yr_sample.csv
"""

import json
import os
import time
import warnings
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sksurv.ensemble import RandomSurvivalForest
from sksurv.metrics import concordance_index_censored
from sksurv.util import Surv

warnings.filterwarnings("ignore")

BASE = Path(r"C:\Users\kolli\Downloads\Bridge_Risk")
INPUT = BASE / "output" / "inspection_events" / "bridge_inspection_events_provisional.csv"
OUT = BASE / "output" / "model_10yr"
OUT.mkdir(parents=True, exist_ok=True)

YEARS = [2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
N_ESTIMATORS = int(os.environ.get("N_ESTIMATORS", "300"))
RSF_SAMPLE_SIZE = int(os.environ.get("RSF_SAMPLE_SIZE", "60000"))
TS_SAMPLE_SIZE = int(os.environ.get("TS_SAMPLE_SIZE", "150000"))
START_TIME = time.perf_counter()


def log(msg: str) -> None:
    print(f"[{time.perf_counter() - START_TIME:,.1f}s] {msg}", flush=True)


def decode_coordinate(value: object, degree_digits: int, west: bool = False) -> float:
    if pd.isna(value):
        return np.nan
    try:
        number = int(abs(float(value)))
        raw = str(number).zfill(degree_digits + 6)
        degrees = int(raw[:degree_digits])
        minutes = int(raw[degree_digits : degree_digits + 2])
        seconds = int(raw[degree_digits + 2 : degree_digits + 4])
        hundredths = int(raw[degree_digits + 4 : degree_digits + 6])
        if minutes >= 60 or seconds >= 60:
            return np.nan
        if degree_digits == 2 and degrees > 90:
            return np.nan
        if degree_digits == 3 and degrees > 180:
            return np.nan
        decimal = degrees + minutes / 60 + (seconds + hundredths / 100) / 3600
        return -decimal if west else decimal
    except (ValueError, TypeError, OverflowError):
        return np.nan


def build_rsf_features(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    X["BASELINE_AGE"] = df["BASELINE_AGE"]
    X["LOG_ADT"] = np.log1p(df["ADT_029"].where(df["ADT_029"] >= 0))
    X["LATITUDE"] = df["LATITUDE"]
    X["LONGITUDE"] = df["LONGITUDE"]

    cat = (
        df[["STRUCTURE_KIND_043A", "STRUCTURE_TYPE_043B"]]
        .astype("string")
        .apply(lambda c: c.str.strip().replace("", pd.NA).fillna("UNKNOWN"))
    )
    dummies = pd.get_dummies(cat, dtype=float)
    X = pd.concat([X, dummies], axis=1)
    return X.replace([np.inf, -np.inf], np.nan).dropna(axis=1, how="all")


def main() -> None:
    log("Loading 10-year inspection-event data (2016–2025) …")
    if not INPUT.exists():
        raise FileNotFoundError(f"Missing: {INPUT}")

    years_sql = ",".join(str(y) for y in YEARS)
    input_posix = INPUT.as_posix().replace("'", "''")
    con = duckdb.connect()

    con.execute(f"""
    CREATE OR REPLACE TEMP VIEW raw_events AS
    SELECT
        TRIM(CAST(BRIDGE_ID AS VARCHAR))                           AS BRIDGE_ID,
        TRY_CAST(DATA_YEAR AS INTEGER)                             AS DATA_YEAR,
        TRY_STRPTIME(
            LPAD(TRIM(CAST(DATE_OF_INSPECT_090 AS VARCHAR)), 4, '0'),
            '%m%y'
        )::DATE                                                    AS INSPECTION_DATE,
        TRIM(CAST(STRUCTURE_TYPE_043B AS VARCHAR))                 AS STRUCTURE_TYPE,
        TRIM(CAST(STRUCTURE_KIND_043A AS VARCHAR))                 AS STRUCTURE_KIND,
        TRY_CAST(YEAR_BUILT_027 AS DOUBLE)                         AS YEAR_BUILT,
        TRY_CAST(ADT_029 AS DOUBLE)                                AS ADT,
        TRY_CAST(LAT_016 AS DOUBLE)                                AS RAW_LATITUDE,
        TRY_CAST(LONG_017 AS DOUBLE)                               AS RAW_LONGITUDE,
        TRY_CAST(DECK_COND_058 AS INTEGER)                         AS DECK,
        TRY_CAST(SUPERSTRUCTURE_COND_059 AS INTEGER)               AS SUPERSTRUCTURE,
        TRY_CAST(SUBSTRUCTURE_COND_060 AS INTEGER)                 AS SUBSTRUCTURE
    FROM read_csv_auto('{input_posix}', header=true, all_varchar=true)
    """)

    con.execute(f"""
    CREATE OR REPLACE TEMP VIEW selected AS
    SELECT *
    FROM raw_events
    WHERE DATA_YEAR IN ({years_sql})
      AND YEAR(INSPECTION_DATE) IN ({years_sql})
      AND YEAR(INSPECTION_DATE) <= DATA_YEAR
      AND BRIDGE_ID IS NOT NULL
      AND INSPECTION_DATE IS NOT NULL
    """)

    events_df = con.execute("""
    SELECT
        BRIDGE_ID,
        INSPECTION_DATE,
        YEAR_BUILT AS YEAR_BUILT_027,
        ADT AS ADT_029,
        RAW_LATITUDE AS LAT_016,
        RAW_LONGITUDE AS LONG_017,
        STRUCTURE_KIND AS STRUCTURE_KIND_043A,
        STRUCTURE_TYPE AS STRUCTURE_TYPE_043B,
        DECK,
        SUPERSTRUCTURE,
        SUBSTRUCTURE
    FROM selected
    WHERE STRUCTURE_TYPE <> '19'
      AND STRUCTURE_TYPE IS NOT NULL
      AND STRUCTURE_TYPE <> ''
    """).df()
    con.close()
    log(f"Conventional 10-yr bridge records: {len(events_df):,}")

    # Clean & compute overall rating
    df = events_df.copy()
    df["INSPECTION_DATE"] = pd.to_datetime(df["INSPECTION_DATE"], errors="coerce")
    df["YEAR_BUILT_027"] = pd.to_numeric(df["YEAR_BUILT_027"], errors="coerce")
    df["ADT_029"] = pd.to_numeric(df["ADT_029"], errors="coerce")
    df["DECK"] = pd.to_numeric(df["DECK"], errors="coerce")
    df["SUPERSTRUCTURE"] = pd.to_numeric(df["SUPERSTRUCTURE"], errors="coerce")
    df["SUBSTRUCTURE"] = pd.to_numeric(df["SUBSTRUCTURE"], errors="coerce")

    df["OVERALL_RATING"] = df[["DECK", "SUPERSTRUCTURE", "SUBSTRUCTURE"]].min(axis=1)
    df = df[df["OVERALL_RATING"].between(0, 9)].copy()
    df.sort_values(["BRIDGE_ID", "INSPECTION_DATE"], inplace=True)

    # Decode coordinates & age once on clean events
    log("Decoding coordinates and ages …")
    df["LATITUDE"] = df["LAT_016"].apply(lambda v: decode_coordinate(v, 2))
    df["LONGITUDE"] = df["LONG_017"].apply(lambda v: decode_coordinate(v, 3, west=True))
    df["LATITUDE"] = df["LATITUDE"].where(df["LATITUDE"].between(17, 72))
    df["LONGITUDE"] = df["LONGITUDE"].where(df["LONGITUDE"].between(-180, -60))
    df["AGE"] = df["INSPECTION_DATE"].dt.year - df["YEAR_BUILT_027"]
    df["AGE"] = df["AGE"].where(df["AGE"].between(0, 200))

    # =========================================================================
    # PART 1: 10-YEAR RANDOM SURVIVAL FOREST (RSF)
    # =========================================================================
    log("Building 10-year survival dataset …")
    first = df.groupby("BRIDGE_ID").first().reset_index().copy()
    last = (
        df.groupby("BRIDGE_ID")
        .last()
        .reset_index()[["BRIDGE_ID", "INSPECTION_DATE", "OVERALL_RATING"]]
        .rename(columns={"INSPECTION_DATE": "LAST_DATE", "OVERALL_RATING": "LAST_RATING"})
    )

    df["PREV_RATING"] = df.groupby("BRIDGE_ID")["OVERALL_RATING"].shift(1)
    df["PREV_DATE"] = df.groupby("BRIDGE_ID")["INSPECTION_DATE"].shift(1)
    df["PREV_AGE"] = df.groupby("BRIDGE_ID")["AGE"].shift(1)

    events = df[(df["PREV_RATING"] > 4) & (df["OVERALL_RATING"] <= 4)].copy()
    first_event = (
        events.groupby("BRIDGE_ID")
        .first()
        .reset_index()[["BRIDGE_ID", "INSPECTION_DATE"]]
        .rename(columns={"INSPECTION_DATE": "EVENT_DATE"})
    )

    surv = first[first["OVERALL_RATING"] > 4].merge(last, on="BRIDGE_ID", how="left")
    surv = surv.merge(first_event, on="BRIDGE_ID", how="left")
    surv["EVENT"] = surv["EVENT_DATE"].notna().astype(int)
    surv["OUTCOME_DATE"] = surv["EVENT_DATE"].fillna(surv["LAST_DATE"])
    surv["DURATION_DAYS"] = (surv["OUTCOME_DATE"] - surv["INSPECTION_DATE"]).dt.days
    surv = surv[surv["DURATION_DAYS"] > 0].copy()
    surv["BASELINE_AGE"] = surv["AGE"]

    n_surv_total = len(surv)
    n_events_total = int(surv["EVENT"].sum())
    log(f"10-yr survival observations: {n_surv_total:,} | Events: {n_events_total:,}")

    if RSF_SAMPLE_SIZE < n_surv_total:
        surv_sample, _ = train_test_split(
            surv, train_size=RSF_SAMPLE_SIZE, random_state=42, stratify=surv["EVENT"]
        )
    else:
        surv_sample = surv.copy()

    surv_sample.to_csv(OUT / "survival_10yr_sample.csv", index=False)
    log(f"RSF sample size: {len(surv_sample):,} | Sample events: {int(surv_sample['EVENT'].sum()):,}")

    X_rsf = build_rsf_features(surv_sample)
    y_rsf = Surv.from_arrays(
        event=surv_sample["EVENT"].to_numpy().astype(bool),
        time=surv_sample["DURATION_DAYS"].to_numpy(),
    )

    X_tr, X_te, y_tr, y_te, idx_tr, idx_te = train_test_split(
        X_rsf, y_rsf, surv_sample.index,
        test_size=0.20, random_state=42, stratify=surv_sample["EVENT"]
    )
    imputer = SimpleImputer(strategy="median")
    X_tr_df = pd.DataFrame(imputer.fit_transform(X_tr), columns=X_rsf.columns, index=idx_tr)
    X_te_df = pd.DataFrame(imputer.transform(X_te), columns=X_rsf.columns, index=idx_te)

    log(f"Training 10-yr Random Survival Forest ({N_ESTIMATORS} trees) …")
    rsf = RandomSurvivalForest(
        n_estimators=N_ESTIMATORS,
        min_samples_split=15,
        min_samples_leaf=10,
        max_depth=15,
        max_features="sqrt",
        n_jobs=-1,
        random_state=42,
        verbose=0,
    )
    rsf.fit(X_tr_df, y_tr)
    risk_scores = rsf.predict(X_te_df)
    c_index = concordance_index_censored(y_te["event"], y_te["time"], risk_scores)[0]
    log(f"10-yr RSF Test C-index: {c_index:.4f}")

    joblib.dump(rsf, OUT / "rsf_10yr_model.pkl")
    joblib.dump(imputer, OUT / "rsf_10yr_imputer.pkl")
    joblib.dump(list(X_rsf.columns), OUT / "rsf_10yr_features.pkl")

    # =========================================================================
    # PART 2: 10-YEAR PANEL TIME-SERIES CONDITION FORECASTER
    # =========================================================================
    log("Building longitudinal panel time-series transitions …")
    ts_df = df[df["PREV_RATING"].notna() & df["PREV_DATE"].notna()].copy()
    ts_df["DELTA_YEARS"] = (ts_df["INSPECTION_DATE"] - ts_df["PREV_DATE"]).dt.days / 365.25
    # Keep valid positive inspection intervals (0.5 to 6 yrs) and natural aging/maintenance
    # Exclude large positive jumps (> +1 rating) which indicate full bridge replacement/rehab
    ts_df = ts_df[
        ts_df["DELTA_YEARS"].between(0.5, 6.0)
        & ((ts_df["OVERALL_RATING"] - ts_df["PREV_RATING"]) <= 1.0)
    ].copy()

    n_ts_total = len(ts_df)
    log(f"Valid longitudinal transitions: {n_ts_total:,}")

    if TS_SAMPLE_SIZE < n_ts_total:
        ts_sample = ts_df.sample(n=TS_SAMPLE_SIZE, random_state=42)
    else:
        ts_sample = ts_df.copy()

    # Build Time-Series feature matrix aligned with RSF features + lag terms
    X_ts = pd.DataFrame(index=ts_sample.index)
    X_ts["PREV_RATING"] = ts_sample["PREV_RATING"].astype(float)
    X_ts["DELTA_YEARS"] = ts_sample["DELTA_YEARS"].astype(float)
    X_ts["AGE_AT_PREV"] = ts_sample["PREV_AGE"].astype(float)
    X_ts["LOG_ADT"] = np.log1p(ts_sample["ADT_029"].where(ts_sample["ADT_029"] >= 0))
    X_ts["LATITUDE"] = ts_sample["LATITUDE"]
    X_ts["LONGITUDE"] = ts_sample["LONGITUDE"]

    # Reuse exact same dummy encoding for structure kind & type
    cat_ts = (
        ts_sample[["STRUCTURE_KIND_043A", "STRUCTURE_TYPE_043B"]]
        .astype("string")
        .apply(lambda c: c.str.strip().replace("", pd.NA).fillna("UNKNOWN"))
    )
    dummies_ts = pd.get_dummies(cat_ts, dtype=float)
    # Align dummy columns with RSF categorical columns
    rsf_cat_cols = [c for c in X_rsf.columns if c.startswith("STRUCTURE_")]
    dummies_ts = dummies_ts.reindex(columns=rsf_cat_cols, fill_value=0.0)
    X_ts = pd.concat([X_ts, dummies_ts], axis=1)
    y_ts = ts_sample["OVERALL_RATING"].astype(float)

    X_ts_tr, X_ts_te, y_ts_tr, y_ts_te = train_test_split(
        X_ts, y_ts, test_size=0.20, random_state=42
    )

    log(f"Training Time-Series Forecaster (HistGradientBoostingRegressor, 500 trees on {len(X_ts_tr):,} transitions) …")
    ts_model = HistGradientBoostingRegressor(
        max_iter=500,
        max_depth=8,
        learning_rate=0.05,
        min_samples_leaf=30,
        random_state=42,
    )
    ts_model.fit(X_ts_tr, y_ts_tr)
    y_ts_pred = np.clip(ts_model.predict(X_ts_te), 0.0, 9.0)

    ts_mae = float(mean_absolute_error(y_ts_te, y_ts_pred))
    ts_rmse = float(np.sqrt(mean_squared_error(y_ts_te, y_ts_pred)))
    ts_r2 = float(r2_score(y_ts_te, y_ts_pred))
    # Residual std per sqrt(year) for uncertainty propagation across multi-year steps
    dt_te = np.maximum(X_ts_te["DELTA_YEARS"].to_numpy(), 0.5)
    step_residuals = (y_ts_te.to_numpy() - y_ts_pred) / np.sqrt(dt_te)
    ts_sigma_per_sqrt_yr = float(np.std(step_residuals))

    log(f"Time-Series Test MAE: {ts_mae:.4f} | RMSE: {ts_rmse:.4f} | R²: {ts_r2:.4f} | Sigma/sqrt(yr): {ts_sigma_per_sqrt_yr:.4f}")

    joblib.dump(ts_model, OUT / "ts_10yr_model.pkl")
    joblib.dump(list(X_ts.columns), OUT / "ts_10yr_features.pkl")

    metadata = {
        "years": YEARS,
        "rsf_c_index": float(c_index),
        "rsf_sample_size": int(len(surv_sample)),
        "rsf_total_observations": int(n_surv_total),
        "rsf_total_events": int(n_events_total),
        "ts_mae": ts_mae,
        "ts_rmse": ts_rmse,
        "ts_r2": ts_r2,
        "ts_sigma_per_sqrt_yr": ts_sigma_per_sqrt_yr,
        "ts_transitions_used": int(len(ts_sample)),
        "rsf_weight": 0.60,
        "ts_weight": 0.40,
    }
    (OUT / "ts_10yr_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    metrics_df = pd.DataFrame([
        ("Training years", "2016–2025 (10 years)"),
        ("RSF total survival observations", n_surv_total),
        ("RSF total deterioration events", n_events_total),
        ("RSF sample size", len(surv_sample)),
        ("RSF N estimators", N_ESTIMATORS),
        ("RSF Test C-index", round(float(c_index), 4)),
        ("Time-Series transitions total", n_ts_total),
        ("Time-Series transitions sampled", len(ts_sample)),
        ("Time-Series Test MAE (NBI rating)", round(ts_mae, 4)),
        ("Time-Series Test RMSE (NBI rating)", round(ts_rmse, 4)),
        ("Time-Series Test R2", round(ts_r2, 4)),
        ("Time-Series sigma per sqrt(year)", round(ts_sigma_per_sqrt_yr, 4)),
        ("Hybrid Blend Weights", "0.60 RSF + 0.40 Time-Series"),
    ], columns=["METRIC", "VALUE"])
    metrics_df.to_csv(OUT / "hybrid_10yr_metrics.csv", index=False)

    log("All 10-year hybrid model artifacts saved successfully.")


if __name__ == "__main__":
    main()

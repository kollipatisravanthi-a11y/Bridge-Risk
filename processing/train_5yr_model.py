"""
Bridge Deterioration Model — Last 5 Years (2021-2025)
======================================================
Trains a Random Survival Forest on NBI inspection data from 2021-2025.
Outputs:
  output/model_5yr/rsf_5yr_model.pkl
  output/model_5yr/rsf_5yr_imputer.pkl
  output/model_5yr/rsf_5yr_features.pkl
  output/model_5yr/rsf_5yr_metrics.csv
  output/model_5yr/rsf_5yr_survival_curves.csv   (sample curves for frontend)
"""

import os
import time
import warnings
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sksurv.ensemble import RandomSurvivalForest
from sksurv.metrics import concordance_index_censored
from sksurv.util import Surv

warnings.filterwarnings("ignore")

BASE   = Path(__file__).resolve().parent.parent
INPUT  = BASE / "output" / "inspection_events" / "bridge_inspection_events_provisional.csv"
OUT    = BASE / "output" / "model_5yr"
OUT.mkdir(parents=True, exist_ok=True)

YEARS          = [2021, 2022, 2023, 2024, 2025]
N_ESTIMATORS   = int(os.environ.get("N_ESTIMATORS", "100"))
SAMPLE_SIZE    = int(os.environ.get("SAMPLE_SIZE",  "50000"))
START_TIME     = time.perf_counter()


def log(msg: str) -> None:
    print(f"[{time.perf_counter() - START_TIME:,.1f}s] {msg}", flush=True)


# ── coordinate decoder ──────────────────────────────────────────────────────
def decode_coordinate(value: object, degree_digits: int, west: bool = False) -> float:
    if pd.isna(value):
        return np.nan
    try:
        number  = int(abs(float(value)))
        raw     = str(number).zfill(degree_digits + 6)
        degrees = int(raw[:degree_digits])
        minutes = int(raw[degree_digits: degree_digits + 2])
        seconds = int(raw[degree_digits + 2: degree_digits + 4])
        hundredths = int(raw[degree_digits + 4: degree_digits + 6])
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


# ── feature engineering (identical to what the frontend will replicate) ─────
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)

    # Numerical
    X["BASELINE_AGE"] = df["BASELINE_AGE"]
    X["LOG_ADT"]      = np.log1p(df["ADT_029"].where(df["ADT_029"] >= 0))
    X["LATITUDE"]     = df["LATITUDE"]
    X["LONGITUDE"]    = df["LONGITUDE"]

    # One-hot encode structure kind & type
    cat = df[["STRUCTURE_KIND_043A", "STRUCTURE_TYPE_043B"]].astype("string").apply(
        lambda c: c.str.strip().replace("", pd.NA).fillna("UNKNOWN")
    )
    dummies = pd.get_dummies(cat, dtype=float)
    X = pd.concat([X, dummies], axis=1)
    return X.replace([np.inf, -np.inf], np.nan).dropna(axis=1, how="all")


# ── load & filter data ───────────────────────────────────────────────────────
log("Loading inspection-event data …")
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
    LPAD(TRIM(CAST(DATE_OF_INSPECT_090 AS VARCHAR)), 4, '0')   AS DATE_CODE,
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

records_total = con.execute("SELECT COUNT(*) FROM raw_events").fetchone()[0]
log(f"Total records in file: {records_total:,}")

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
records_selected = con.execute("SELECT COUNT(*) FROM selected").fetchone()[0]
log(f"Records after year filter: {records_selected:,}")

events_df = con.execute("""
SELECT
    BRIDGE_ID,
    INSPECTION_DATE                           AS INSPECTION_DATE,
    YEAR_BUILT                                AS YEAR_BUILT_027,
    ADT                                       AS ADT_029,
    RAW_LATITUDE                              AS LAT_016,
    RAW_LONGITUDE                             AS LONG_017,
    STRUCTURE_KIND                            AS STRUCTURE_KIND_043A,
    STRUCTURE_TYPE                            AS STRUCTURE_TYPE_043B,
    DECK,
    SUPERSTRUCTURE,
    SUBSTRUCTURE
FROM selected
WHERE STRUCTURE_TYPE <> '19'
  AND STRUCTURE_TYPE IS NOT NULL
  AND STRUCTURE_TYPE <> ''
""").df()
con.close()
log(f"Conventional bridge records: {len(events_df):,}")

# ── build survival dataset ───────────────────────────────────────────────────
log("Building survival dataset …")
df = events_df.copy()
df["INSPECTION_DATE"] = pd.to_datetime(df["INSPECTION_DATE"], errors="coerce")
df["YEAR_BUILT_027"]  = pd.to_numeric(df["YEAR_BUILT_027"], errors="coerce")
df["ADT_029"]         = pd.to_numeric(df["ADT_029"], errors="coerce")
df["DECK"]            = pd.to_numeric(df["DECK"], errors="coerce")
df["SUPERSTRUCTURE"]  = pd.to_numeric(df["SUPERSTRUCTURE"], errors="coerce")
df["SUBSTRUCTURE"]    = pd.to_numeric(df["SUBSTRUCTURE"], errors="coerce")

# Overall rating = worst of three components (NBI: 0-9, lower is worse)
df["OVERALL_RATING"] = df[["DECK", "SUPERSTRUCTURE", "SUBSTRUCTURE"]].min(axis=1)
df = df[df["OVERALL_RATING"].between(0, 9)].copy()

# Sort by bridge + date
df.sort_values(["BRIDGE_ID", "INSPECTION_DATE"], inplace=True)

# First and last observation per bridge
first = df.groupby("BRIDGE_ID").first().reset_index().copy()
last  = df.groupby("BRIDGE_ID").last().reset_index()[["BRIDGE_ID", "INSPECTION_DATE", "OVERALL_RATING"]].copy()
last.rename(columns={"INSPECTION_DATE": "LAST_DATE", "OVERALL_RATING": "LAST_RATING"}, inplace=True)

# First event (deterioration): rating drops to ≤ 4 from > 4
df["PREV_RATING"] = df.groupby("BRIDGE_ID")["OVERALL_RATING"].shift(1)
events = df[(df["PREV_RATING"] > 4) & (df["OVERALL_RATING"] <= 4)].copy()
first_event = events.groupby("BRIDGE_ID").first().reset_index()[["BRIDGE_ID", "INSPECTION_DATE"]].copy()
first_event.rename(columns={"INSPECTION_DATE": "EVENT_DATE"}, inplace=True)

# Merge
surv = first[first["OVERALL_RATING"] > 4].merge(last, on="BRIDGE_ID", how="left")
surv = surv.merge(first_event, on="BRIDGE_ID", how="left")
surv["EVENT"]        = surv["EVENT_DATE"].notna().astype(int)
surv["OUTCOME_DATE"] = surv["EVENT_DATE"].fillna(surv["LAST_DATE"])
surv["DURATION_DAYS"] = (surv["OUTCOME_DATE"] - surv["INSPECTION_DATE"]).dt.days
surv = surv[surv["DURATION_DAYS"] > 0].copy()

# Coordinate decoding
surv["LATITUDE"]  = surv["LAT_016"].apply(lambda v: decode_coordinate(v, 2))
surv["LONGITUDE"] = surv["LONG_017"].apply(lambda v: decode_coordinate(v, 3, west=True))
surv["LATITUDE"]  = surv["LATITUDE"].where(surv["LATITUDE"].between(17, 72))
surv["LONGITUDE"] = surv["LONGITUDE"].where(surv["LONGITUDE"].between(-180, -60))

# Baseline age
surv["BASELINE_AGE"] = surv["INSPECTION_DATE"].dt.year - surv["YEAR_BUILT_027"]
surv["BASELINE_AGE"] = surv["BASELINE_AGE"].where(surv["BASELINE_AGE"].between(0, 200))

log(f"Survival observations: {len(surv):,}  |  Events: {int(surv['EVENT'].sum()):,}")

# Save full survival dataset
surv.to_csv(OUT / "survival_5yr_full.csv", index=False)

# ── sample if needed ─────────────────────────────────────────────────────────
n_avail = len(surv)
if SAMPLE_SIZE < n_avail:
    surv, _ = train_test_split(
        surv, train_size=SAMPLE_SIZE, random_state=42, stratify=surv["EVENT"]
    )
    log(f"Sampled {SAMPLE_SIZE:,} rows (stratified by EVENT)")
else:
    log(f"Using all {n_avail:,} rows (< SAMPLE_SIZE={SAMPLE_SIZE:,})")

surv.to_csv(OUT / "survival_5yr_sample.csv", index=False)

# ── feature matrix ───────────────────────────────────────────────────────────
X = build_features(surv)
y = Surv.from_arrays(
    event=surv["EVENT"].to_numpy().astype(bool),
    time=surv["DURATION_DAYS"].to_numpy(),
)

X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, surv.index,
    test_size=0.20, random_state=42, stratify=surv["EVENT"]
)

imputer = SimpleImputer(strategy="median")
X_train_arr = imputer.fit_transform(X_train)
X_test_arr  = imputer.transform(X_test)
X_train = pd.DataFrame(X_train_arr, columns=X.columns, index=idx_train)
X_test  = pd.DataFrame(X_test_arr,  columns=X.columns, index=idx_test)

log(f"Train: {len(X_train):,}  |  Test: {len(X_test):,}")
log(f"Train events: {int(y_train['event'].sum()):,}  |  Test events: {int(y_test['event'].sum()):,}")

# ── train RSF ─────────────────────────────────────────────────────────────────
log(f"Training Random Survival Forest ({N_ESTIMATORS} trees) …")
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
rsf.fit(X_train, y_train)
log("Training complete.")

# ── evaluate ─────────────────────────────────────────────────────────────────
risk_scores = rsf.predict(X_test)
c_index = concordance_index_censored(y_test["event"], y_test["time"], risk_scores)[0]
log(f"Test C-index: {c_index:.4f}")

# ── save model artifacts ──────────────────────────────────────────────────────
joblib.dump(rsf,            OUT / "rsf_5yr_model.pkl")
joblib.dump(imputer,        OUT / "rsf_5yr_imputer.pkl")
joblib.dump(list(X.columns), OUT / "rsf_5yr_features.pkl")
log("Model artifacts saved.")

# ── generate sample survival curves for the frontend ─────────────────────────
log("Generating sample survival curves …")
unique_times = rsf.unique_times_
n_sample_curves = min(500, len(X_test))
sample_idx = np.random.default_rng(42).choice(len(X_test), n_sample_curves, replace=False)
survival_fns = rsf.predict_survival_function(X_test.iloc[sample_idx])

# Save at yearly checkpoints (1 to 20 years)
year_checkpoints = [365 * y for y in range(1, 21)]
curve_rows = []
for i, fn in enumerate(survival_fns):
    for days in year_checkpoints:
        idx_time = np.searchsorted(fn.x, days, side="right") - 1
        prob = float(fn.y[max(0, idx_time)]) if idx_time >= 0 else 1.0
        curve_rows.append({
            "SAMPLE_IDX": i,
            "YEARS_AHEAD": days // 365,
            "DAYS": days,
            "SURVIVAL_PROB": prob,
        })

pd.DataFrame(curve_rows).to_csv(OUT / "rsf_5yr_survival_curves.csv", index=False)

# ── save metrics ──────────────────────────────────────────────────────────────
metrics = pd.DataFrame({
    "METRIC": [
        "Training years",
        "Total survival observations",
        "Sample size used",
        "Events (deteriorated)",
        "Event rate (%)",
        "Training observations",
        "Testing observations",
        "N estimators",
        "Test C-index",
    ],
    "VALUE": [
        str(YEARS),
        n_avail,
        len(surv),
        int(surv["EVENT"].sum()),
        f"{100 * surv['EVENT'].mean():.2f}",
        len(X_train),
        len(X_test),
        N_ESTIMATORS,
        c_index,
    ],
})
metrics.to_csv(OUT / "rsf_5yr_metrics.csv", index=False)

log("All outputs saved.")
print("\n" + "=" * 60)
print(f"  Test C-index : {c_index:.4f}")
print(f"  Model        : {OUT / 'rsf_5yr_model.pkl'}")
print("=" * 60)

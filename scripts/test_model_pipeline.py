
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error

# =========================================================
# PROJECT ROOT AND IMPORTS
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.model_pipeline import (
    build_pipeline,
    get_features,
)

# =========================================================
# CONFIGURATION
# =========================================================

INPUT_PATH = (
    ROOT
    / "data"
    / "processed"
    / "temporal_split"
    / "development.csv"
)

EXPERIMENT = "A"

TRAIN_SIZE = 10000
VALIDATION_SIZE = 2000

MODELS = [
    "knn",
    "random_forest",
    "gradient_boosting",
]

# =========================================================
# START
# =========================================================

print("=" * 75)
print("TREMONLENS ML - PIPELINE VALIDATION")
print("=" * 75)

# =========================================================
# 1. LOAD DEVELOPMENT DATA
# =========================================================

print("\n[1] Loading development dataset...")

if not INPUT_PATH.exists():
    raise FileNotFoundError(
        f"Development dataset not found: {INPUT_PATH}"
    )

df = pd.read_csv(
    INPUT_PATH,
    low_memory=False,
)

required_columns = [
    "event_id",
    "event_time",
    "depth_km",
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

df["event_time"] = pd.to_datetime(
    df["event_time"],
    utc=True,
    errors="coerce",
)

if df["event_time"].isna().any():
    raise ValueError("Invalid event timestamps detected.")

df = df.sort_values(
    ["event_time", "event_id"],
    kind="mergesort",
).reset_index(drop=True)

if df["event_id"].duplicated().any():
    raise ValueError("Duplicate event IDs detected.")

print("Records:", len(df))
print(
    "Year range:",
    df["event_year"].min(),
    "-",
    df["event_year"].max(),
)

# =========================================================
# 2. SELECT EXPERIMENT FEATURES
# =========================================================

print("\n[2] Selecting experiment features...")

numeric_features, categorical_features = get_features(
    EXPERIMENT
)

features = numeric_features + categorical_features

required_features = features + ["depth_km"]

missing_features = [
    col for col in required_features
    if col not in df.columns
]

if missing_features:
    raise ValueError(
        f"Missing feature columns: {missing_features}"
    )

print("Experiment:", EXPERIMENT)
print("Numeric features:", numeric_features)
print("Categorical features:", categorical_features)
print("Total input features:", len(features))

# =========================================================
# 3. CREATE CHRONOLOGICAL SMOKE-TEST SPLIT
# =========================================================

print("\n[3] Preparing chronological smoke-test data...")

if len(df) < TRAIN_SIZE + VALIDATION_SIZE:
    raise ValueError(
        "Not enough records for the smoke test."
    )

train = df.iloc[:TRAIN_SIZE].copy()

validation = df.iloc[
    TRAIN_SIZE:TRAIN_SIZE + VALIDATION_SIZE
].copy()

if train["event_time"].max() >= validation["event_time"].min():
    raise ValueError(
        "Temporal leakage detected between training and validation."
    )

X_train = train[features]
y_train = train["depth_km"]

X_validation = validation[features]
y_validation = validation["depth_km"]

print("Training records:", len(train))
print("Validation records:", len(validation))

print(
    "Training period:",
    train["event_time"].min(),
    "to",
    train["event_time"].max(),
)

print(
    "Validation period:",
    validation["event_time"].min(),
    "to",
    validation["event_time"].max(),
)

# =========================================================
# 4. VALIDATE EACH MODEL
# =========================================================

print("\n[4] Testing candidate models...")

results = []

for model_name in MODELS:

    print("\n" + "-" * 75)
    print("MODEL:", model_name)
    print("-" * 75)

    # Build complete sklearn pipeline
    pipeline = build_pipeline(
        model_name=model_name,
        experiment=EXPERIMENT,
    )

    # Fit on training data only
    print("Fitting pipeline...")

    pipeline.fit(
        X_train,
        y_train,
    )

    # Predict later validation records
    print("Generating predictions...")

    predictions = pipeline.predict(
        X_validation
    )

    predictions = np.asarray(
        predictions,
        dtype=float,
    )

    # Validate predictions
    if len(predictions) != len(y_validation):
        raise ValueError(
            f"Prediction count mismatch for {model_name}."
        )

    if not np.isfinite(predictions).all():
        raise ValueError(
            f"Non-finite predictions from {model_name}."
        )

    actual = y_validation.to_numpy(dtype=float)

    if not np.isfinite(actual).all():
        raise ValueError(
            "Invalid target values in validation data."
        )

    # Metrics
    mae = mean_absolute_error(
        actual,
        predictions,
    )

    absolute_errors = np.abs(
        actual - predictions
    )

    median_ae = np.median(
        absolute_errors
    )

    within_20 = np.mean(
        absolute_errors <= 20
    ) * 100

    results.append({
        "model": model_name,
        "MAE_km": mae,
        "Median_AE_km": median_ae,
        "within_20km_pct": within_20,
    })

    print(f"MAE: {mae:.4f} km")
    print(f"Median AE: {median_ae:.4f} km")
    print(f"Within 20 km: {within_20:.2f}%")

    print("Pipeline validation: PASSED")

# =========================================================
# 5. DISPLAY RESULTS
# =========================================================

print("\n" + "=" * 75)
print("PIPELINE VALIDATION RESULTS")
print("=" * 75)

results_df = pd.DataFrame(results)

print(
    results_df.to_string(
        index=False,
        float_format=lambda value: f"{value:.4f}",
    )
)

# =========================================================
# 6. FINAL VALIDATION
# =========================================================

if len(results_df) != len(MODELS):
    raise RuntimeError(
        "Not all candidate models completed successfully."
    )

print("\n" + "=" * 75)
print("ALL PIPELINE SMOKE TESTS PASSED")
print("=" * 75)

print("Experiment:", EXPERIMENT)
print("Models tested:", len(MODELS))
print("Training records:", len(train))
print("Validation records:", len(validation))

print(
    "\nNote: These smoke-test scores are for technical "
    "validation only."
)

print(
    "They are not official cross-validation results "
    "or final test results."
)

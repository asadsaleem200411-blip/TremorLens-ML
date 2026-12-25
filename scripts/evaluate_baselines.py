
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import TimeSeriesSplit
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import mean_absolute_error, median_absolute_error


# =========================================================
# CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    ROOT / "data" / "processed" /
    "temporal_split" / "development.csv"
)

OUTPUT_DIR = (
    ROOT / "data" / "processed" /
    "baseline_evaluation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

N_SPLITS = 5
N_NEIGHBORS = 5
GRID_SIZE_DEGREES = 5

TARGET = "depth_km"

COORDINATES = ["latitude", "longitude"]

MODELS = [
    "Global Median",
    "Regional Median",
    "Geographic KNN",
]


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def calculate_metrics(actual, predicted):
    """Calculate regression evaluation metrics."""

    errors = np.abs(actual - predicted)

    return {
        "MAE_km": mean_absolute_error(actual, predicted),
        "Median_AE_km": median_absolute_error(actual, predicted),
        "within_20km_pct": np.mean(errors <= 20) * 100,
    }


def create_grid_cells(latitude, longitude):
    """
    Assign coordinates to 5-degree grid cells.

    Latitude cells begin at -90 degrees.
    Longitude cells begin at -180 degrees.
    """

    lat_cells = np.floor(
        (latitude + 90) / GRID_SIZE_DEGREES
    ).astype(int)

    lon_cells = np.floor(
        (longitude + 180) / GRID_SIZE_DEGREES
    ).astype(int)

    return list(zip(lat_cells, lon_cells))


def to_radians(latitude, longitude):
    """Convert latitude and longitude to radians."""

    return np.radians(
        np.column_stack([latitude, longitude])
    )


# =========================================================
# LOAD AND VALIDATE DATA
# =========================================================

print("=" * 75)
print("TREMONLENS ML - BASELINE MODEL EVALUATION")
print("=" * 75)

print("\n[1] Loading development dataset...")

df = pd.read_csv(INPUT_PATH, low_memory=False)

required_columns = [
    "event_id",
    "event_time",
    "event_year",
    TARGET,
    "latitude",
    "longitude",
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

for col in [TARGET, "latitude", "longitude"]:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce",
    )

if df[required_columns].isna().any().any():
    raise ValueError(
        "Missing values found in required baseline columns."
    )

if not np.isfinite(
    df[[TARGET, "latitude", "longitude"]].to_numpy()
).all():
    raise ValueError(
        "Infinite or invalid numerical values detected."
    )

if df["event_id"].duplicated().any():
    raise ValueError("Duplicate event IDs detected.")

if not df["event_time"].is_monotonic_increasing:
    raise ValueError(
        "Development data is not chronologically sorted."
    )

if not df["event_year"].between(2000, 2017).all():
    raise ValueError(
        "Development data contains years outside 2000–2017."
    )

print("Records:", len(df))
print("Year range:", df["event_year"].min(), "-", df["event_year"].max())
print("Target:", TARGET)
print("Missing target values:", df[TARGET].isna().sum())


# =========================================================
# PREPARE DATA
# =========================================================

y = df[TARGET].to_numpy(dtype=float)

latitude = df["latitude"].to_numpy(dtype=float)
longitude = df["longitude"].to_numpy(dtype=float)

if not np.all((-90 <= latitude) & (latitude <= 90)):
    raise ValueError("Invalid latitude values.")

if not np.all((-180 <= longitude) & (longitude <= 180)):
    raise ValueError("Invalid longitude values.")

coordinates = to_radians(latitude, longitude)

cv = TimeSeriesSplit(n_splits=N_SPLITS)

fold_metrics = []
prediction_records = []

print("\n[2] Starting chronological cross-validation...")

# =========================================================
# CROSS-VALIDATION
# =========================================================

for fold_number, (train_idx, val_idx) in enumerate(
    cv.split(df),
    start=1,
):

    print("\n" + "-" * 75)
    print(f"FOLD {fold_number}")
    print("-" * 75)

    # -----------------------------------------------------
    # TRAINING AND VALIDATION DATA
    # -----------------------------------------------------

    y_train = y[train_idx]
    y_val = y[val_idx]

    train_lat = latitude[train_idx]
    train_lon = longitude[train_idx]

    val_lat = latitude[val_idx]
    val_lon = longitude[val_idx]

    train_coords = coordinates[train_idx]
    val_coords = coordinates[val_idx]

    train_dates = df.iloc[train_idx]["event_time"]
    val_dates = df.iloc[val_idx]["event_time"]

    print("Training records:", len(train_idx))
    print("Validation records:", len(val_idx))

    print(
        "Training period:",
        train_dates.min(),
        "to",
        train_dates.max(),
    )

    print(
        "Validation period:",
        val_dates.min(),
        "to",
        val_dates.max(),
    )

    if train_dates.max() >= val_dates.min():
        raise ValueError(
            f"Temporal leakage in fold {fold_number}."
        )

    # -----------------------------------------------------
    # MODEL 1: GLOBAL MEDIAN
    # -----------------------------------------------------

    global_median = float(np.median(y_train))

    global_predictions = np.full(
        len(val_idx),
        global_median,
    )

    # -----------------------------------------------------
    # MODEL 2: REGIONAL MEDIAN
    # -----------------------------------------------------

    train_cells = create_grid_cells(
        train_lat,
        train_lon,
    )

    val_cells = create_grid_cells(
        val_lat,
        val_lon,
    )

    regional_data = pd.DataFrame({
        "cell": train_cells,
        "depth": y_train,
    })

    regional_medians = (
        regional_data
        .groupby("cell")["depth"]
        .median()
        .to_dict()
    )

    regional_predictions = np.array(
        [
            regional_medians.get(cell, global_median)
            for cell in val_cells
        ],
        dtype=float,
    )

    fallback_count = sum(
        cell not in regional_medians
        for cell in val_cells
    )

    # -----------------------------------------------------
    # MODEL 3: GEOGRAPHIC KNN
    # -----------------------------------------------------

    knn = NearestNeighbors(
        n_neighbors=N_NEIGHBORS,
        algorithm="ball_tree",
        metric="haversine",
    )

    knn.fit(train_coords)

    distances, neighbor_indices = knn.kneighbors(
        val_coords
    )

    knn_predictions = np.mean(
        y_train[neighbor_indices],
        axis=1,
    )

    # -----------------------------------------------------
    # COLLECT PREDICTIONS
    # -----------------------------------------------------

    predictions_by_model = {
        "Global Median": global_predictions,
        "Regional Median": regional_predictions,
        "Geographic KNN": knn_predictions,
    }

    fold_prediction_data = pd.DataFrame({
        "event_id": df.iloc[val_idx]["event_id"].to_numpy(),
        "event_time": df.iloc[val_idx]["event_time"].to_numpy(),
        "event_year": df.iloc[val_idx]["event_year"].to_numpy(),
        "fold": fold_number,
        "actual_depth_km": y_val,
    })

    # -----------------------------------------------------
    # EVALUATION
    # -----------------------------------------------------

    for model_name, predictions in predictions_by_model.items():

        metrics = calculate_metrics(
            y_val,
            predictions,
        )

        fold_metrics.append({
            "fold": fold_number,
            "model": model_name,
            "train_records": len(train_idx),
            "validation_records": len(val_idx),
            **metrics,
        })

        fold_prediction_data[
            f"{model_name.lower().replace(' ', '_')}_prediction_km"
        ] = predictions

        print(f"\n{model_name}")
        print(f"MAE: {metrics['MAE_km']:.4f} km")
        print(
            "Median AE:",
            f"{metrics['Median_AE_km']:.4f} km",
        )
        print(
            "Within 20 km:",
            f"{metrics['within_20km_pct']:.2f}%",
        )

    print(
        "\nRegional median fallback:",
        f"{fallback_count} / {len(val_idx)}",
    )

    prediction_records.append(fold_prediction_data)


# =========================================================
# AGGREGATE RESULTS
# =========================================================

print("\n" + "=" * 75)
print("AGGREGATING OUT-OF-FOLD RESULTS")
print("=" * 75)

fold_metrics_df = pd.DataFrame(fold_metrics)

predictions_df = pd.concat(
    prediction_records,
    ignore_index=True,
)

summary_records = []

for model_name in MODELS:

    prediction_column = (
        f"{model_name.lower().replace(' ', '_')}_prediction_km"
    )

    actual = predictions_df["actual_depth_km"].to_numpy()
    predicted = predictions_df[prediction_column].to_numpy()

    metrics = calculate_metrics(
        actual,
        predicted,
    )

    summary_records.append({
        "model": model_name,
        "out_of_fold_records": len(actual),
        **metrics,
    })

summary_df = pd.DataFrame(summary_records)

# =========================================================
# SAVE RESULTS
# =========================================================

print("\n[3] Saving evaluation results...")

fold_metrics_path = OUTPUT_DIR / "baseline_fold_metrics.csv"
summary_path = OUTPUT_DIR / "baseline_summary.csv"
predictions_path = OUTPUT_DIR / "baseline_oof_predictions.csv"

fold_metrics_df.to_csv(
    fold_metrics_path,
    index=False,
)

summary_df.to_csv(
    summary_path,
    index=False,
)

predictions_df.to_csv(
    predictions_path,
    index=False,
)

# =========================================================
# FINAL REPORT
# =========================================================

print("\n" + "=" * 75)
print("OVERALL BASELINE RESULTS")
print("=" * 75)

print(
    summary_df.to_string(
        index=False,
        float_format=lambda value: f"{value:.4f}",
    )
)

print("\nOut-of-fold validation records:", len(predictions_df))

print("\nSaved files:")
print(fold_metrics_path)
print(summary_path)
print(predictions_path)

print("\nBaseline evaluation completed successfully.")

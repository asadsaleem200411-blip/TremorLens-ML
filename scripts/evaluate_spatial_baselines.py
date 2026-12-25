
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    mean_absolute_error,
    median_absolute_error,
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT
    / "data"
    / "processed"
    / "temporal_split"
    / "development.csv"
)

OUTPUT_DIR = (
    ROOT
    / "reports"
    / "spatial_validation"
)

N_SPLITS = 5
GRID_SIZE = 5.0
N_NEIGHBORS = 5

TARGET = "depth_km"
LATITUDE = "latitude"
LONGITUDE = "longitude"


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def create_grid_cells(latitude, longitude):
    """Create standardized 5-degree geographic grid labels."""

    lat_cells = np.floor(
        (
            np.asarray(latitude, dtype=float) + 90.0
        ) / GRID_SIZE
    ).astype(int)

    lon_cells = np.floor(
        (
            np.asarray(longitude, dtype=float) + 180.0
        ) / GRID_SIZE
    ).astype(int)

    max_lat_bin = int(180 / GRID_SIZE) - 1
    max_lon_bin = int(360 / GRID_SIZE) - 1

    lat_cells = np.clip(
        lat_cells,
        0,
        max_lat_bin,
    )

    lon_cells = np.clip(
        lon_cells,
        0,
        max_lon_bin,
    )

    return np.array([
        f"{lat:02d}_{lon:02d}"
        for lat, lon in zip(lat_cells, lon_cells)
    ])


def to_radians(latitude, longitude):
    """Convert latitude and longitude to radians."""

    return np.radians(
        np.column_stack([
            latitude,
            longitude,
        ])
    )


def calculate_metrics(actual, predicted):
    """Calculate regression evaluation metrics."""

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if len(actual) != len(predicted):
        raise ValueError(
            "Actual and predicted arrays have different lengths."
        )

    if not np.isfinite(predicted).all():
        raise ValueError(
            "Non-finite predictions detected."
        )

    errors = np.abs(actual - predicted)

    return {
        "MAE_km": float(
            mean_absolute_error(actual, predicted)
        ),

        "Median_AE_km": float(
            median_absolute_error(actual, predicted)
        ),

        "within_20km_pct": float(
            np.mean(errors <= 20) * 100
        ),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    start_time = time.time()

    print("=" * 75)
    print("TREMORLENS ML - SPATIAL BASELINE EVALUATION")
    print("=" * 75)

    # --------------------------------------------------------
    # 1. LOAD DEVELOPMENT DATA
    # --------------------------------------------------------

    print("\n[1] Loading development dataset...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Development dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "event_id",
        "event_time",
        TARGET,
        LATITUDE,
        LONGITUDE,
    ]

    missing_columns = [
        col
        for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError(
            "Development dataset is empty."
        )

    if df[required_columns].isna().any().any():
        raise ValueError(
            "Missing values found in required columns."
        )

    numeric_values = df[
        [TARGET, LATITUDE, LONGITUDE]
    ].to_numpy(dtype=float)

    if not np.isfinite(numeric_values).all():
        raise ValueError(
            "Non-finite target or coordinate values found."
        )

    if not df["event_id"].is_unique:
        raise ValueError(
            "Duplicate event IDs found in development dataset."
        )

    if not df[LATITUDE].between(-90, 90).all():
        raise ValueError(
            "Latitude outside valid geographic range."
        )

    if not df[LONGITUDE].between(-180, 180).all():
        raise ValueError(
            "Longitude outside valid geographic range."
        )

    event_times = pd.to_datetime(
        df["event_time"],
        utc=True,
        errors="coerce",
    )

    if event_times.isna().any():
        raise ValueError(
            "Invalid event timestamps found."
        )

    years = event_times.dt.year

    print("Development records:", len(df))

    print(
        "Year range:",
        years.min(),
        "-",
        years.max(),
    )

    print("Final test dataset is NOT loaded.")

    y = df[TARGET].to_numpy(dtype=float)

    latitude = df[LATITUDE].to_numpy(dtype=float)
    longitude = df[LONGITUDE].to_numpy(dtype=float)

    event_ids = df["event_id"].to_numpy()

    # --------------------------------------------------------
    # 2. CREATE SPATIAL GROUPS
    # --------------------------------------------------------

    print("\n[2] Creating spatial grid groups...")

    groups = create_grid_cells(
        latitude,
        longitude,
    )

    unique_cells = np.unique(groups)

    print("Grid size:", GRID_SIZE, "degrees")

    print(
        "Occupied spatial cells:",
        len(unique_cells),
    )

    if len(unique_cells) < N_SPLITS:
        raise ValueError(
            "Not enough spatial cells for GroupKFold."
        )

    # --------------------------------------------------------
    # 3. PREPARE GEOGRAPHIC COORDINATES
    # --------------------------------------------------------

    coordinates_radians = to_radians(
        latitude,
        longitude,
    )

    # --------------------------------------------------------
    # 4. SPATIAL GROUP K-FOLD
    # --------------------------------------------------------

    print("\n[3] Starting spatial cross-validation...")

    splitter = GroupKFold(
        n_splits=N_SPLITS
    )

    fold_metrics = []
    prediction_records = []

    validation_assignment_count = np.zeros(
        len(df),
        dtype=int,
    )

    for fold_number, (train_idx, val_idx) in enumerate(
        splitter.split(
            np.zeros(len(df)),
            y,
            groups=groups,
        ),
        start=1,
    ):

        print("\n" + "-" * 70)
        print(f"FOLD {fold_number}")
        print("-" * 70)

        fold_start = time.time()

        y_train = y[train_idx]
        y_val = y[val_idx]

        train_cells = set(groups[train_idx])
        val_cells = set(groups[val_idx])

        overlap = train_cells.intersection(val_cells)

        if overlap:
            raise AssertionError(
                "Spatial leakage detected: "
                f"{len(overlap)} overlapping cells."
            )

        validation_assignment_count[val_idx] += 1

        print("Training records:", len(train_idx))
        print("Validation records:", len(val_idx))
        print("Training cells:", len(train_cells))
        print("Validation cells:", len(val_cells))
        print("Overlapping cells:", len(overlap))

        # ----------------------------------------------------
        # BASELINE 1: GLOBAL MEDIAN
        # ----------------------------------------------------

        global_median = float(
            np.median(y_train)
        )

        global_predictions = np.full(
            len(val_idx),
            global_median,
            dtype=float,
        )

        # ----------------------------------------------------
        # BASELINE 2: GEOGRAPHIC KNN
        # ----------------------------------------------------

        if len(train_idx) < N_NEIGHBORS:
            raise ValueError(
                "Not enough training records for geographic KNN."
            )

        train_coords = coordinates_radians[train_idx]
        val_coords = coordinates_radians[val_idx]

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

        if not np.isfinite(distances).all():
            raise ValueError(
                "Non-finite geographic neighbor distances found."
            )

        predictions_by_model = {
            "Global Median": global_predictions,
            "Geographic KNN": knn_predictions,
        }

        # ----------------------------------------------------
        # EVALUATE BASELINES
        # ----------------------------------------------------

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

                "train_cells": len(train_cells),

                "validation_cells": len(val_cells),

                **metrics,
            })

            print(f"\n{model_name}")

            print(
                f"MAE: {metrics['MAE_km']:.4f} km"
            )

            print(
                "Median AE:",
                f"{metrics['Median_AE_km']:.4f} km",
            )

            print(
                "Within 20 km:",
                f"{metrics['within_20km_pct']:.2f}%",
            )

            prediction_records.append(
                pd.DataFrame({

                    "event_id": event_ids[val_idx],

                    "fold": fold_number,

                    "model": model_name,

                    "actual_depth_km": y_val,

                    "predicted_depth_km": predictions,
                })
            )

        print(
            "\nFold duration:",
            f"{(time.time() - fold_start) / 60:.2f} minutes",
        )

    # --------------------------------------------------------
    # 5. AGGREGATE OOF PREDICTIONS
    # --------------------------------------------------------

    print("\n[4] Aggregating out-of-fold predictions...")

    if not np.all(validation_assignment_count == 1):
        raise AssertionError(
            "Every development event must receive "
            "exactly one validation assignment."
        )

    metrics_df = pd.DataFrame(
        fold_metrics
    )

    predictions_df = pd.concat(
        prediction_records,
        ignore_index=True,
    )

    summary_records = []

    for model_name in predictions_df["model"].unique():

        model_predictions = predictions_df[
            predictions_df["model"] == model_name
        ]

        metrics = calculate_metrics(
            model_predictions["actual_depth_km"],
            model_predictions["predicted_depth_km"],
        )

        summary_records.append({

            "model": model_name,

            "total_oof_predictions": len(model_predictions),

            **metrics,
        })

    summary_df = pd.DataFrame(
        summary_records
    )

    # --------------------------------------------------------
    # 6. VALIDATION CHECKS
    # --------------------------------------------------------

    print("\n[5] Running validation checks...")

    expected_predictions = len(df)

    expected_event_ids = set(event_ids)

    for model_name in predictions_df["model"].unique():

        model_rows = predictions_df[
            predictions_df["model"] == model_name
        ]

        unique_ids = model_rows["event_id"].nunique()

        if len(model_rows) != expected_predictions:
            raise AssertionError(
                f"{model_name}: incorrect OOF prediction count."
            )

        if unique_ids != expected_predictions:
            raise AssertionError(
                f"{model_name}: duplicate or missing event IDs."
            )

        if set(model_rows["event_id"]) != expected_event_ids:
            raise AssertionError(
                f"{model_name}: event IDs do not match development data."
            )

        if model_rows["predicted_depth_km"].isna().any():
            raise AssertionError(
                f"{model_name}: missing predictions found."
            )

        print(
            f"PASS: {model_name} - "
            f"{len(model_rows):,} predictions, "
            f"{unique_ids:,} unique events."
        )

    # --------------------------------------------------------
    # 7. SAVE RESULTS
    # --------------------------------------------------------

    print("\n[6] Saving results...")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics_file = (
        OUTPUT_DIR
        / "spatial_baseline_fold_metrics.csv"
    )

    predictions_file = (
        OUTPUT_DIR
        / "spatial_baseline_oof_predictions.csv"
    )

    summary_file = (
        OUTPUT_DIR
        / "spatial_baseline_summary.csv"
    )

    report_file = (
        OUTPUT_DIR
        / "spatial_baseline_report.json"
    )

    metrics_df.to_csv(
        metrics_file,
        index=False,
    )

    predictions_df.to_csv(
        predictions_file,
        index=False,
    )

    summary_df.to_csv(
        summary_file,
        index=False,
    )

    report = {

        "validation_type": "5-fold spatial GroupKFold",

        "input": str(
            INPUT_FILE.relative_to(ROOT)
        ),

        "development_records": len(df),

        "spatial_grid_size_degrees": GRID_SIZE,

        "occupied_spatial_cells": len(unique_cells),

        "n_splits": N_SPLITS,

        "models": summary_records,

        "global_median_method": (
            "Median depth calculated from training records "
            "within each fold."
        ),

        "geographic_knn_method": (
            "Arithmetic mean of the five geographically "
            "nearest training-event depths using Haversine distance."
        ),

        "knn_neighbors": N_NEIGHBORS,

        "knn_metric": "haversine",

        "final_test_accessed": False,

        "model_trained": False,

        "validation_assignments_exactly_once": True,

        "outputs": {

            "fold_metrics": str(
                metrics_file.relative_to(ROOT)
            ),

            "oof_predictions": str(
                predictions_file.relative_to(ROOT)
            ),

            "summary": str(
                summary_file.relative_to(ROOT)
            ),

            "report": str(
                report_file.relative_to(ROOT)
            ),
        },

        "duration_minutes": round(
            (time.time() - start_time) / 60,
            2,
        ),
    }

    with open(
        report_file,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # 8. FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("SPATIAL BASELINE EVALUATION SUMMARY")
    print("=" * 75)

    print(
        summary_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nSaved files:")

    print(metrics_file)
    print(predictions_file)
    print(summary_file)
    print(report_file)

    print(
        "\nTotal duration:",
        f"{(time.time() - start_time) / 60:.2f} minutes",
    )

    print("\nFinal test dataset was NOT accessed.")
    print("No machine-learning model was trained.")
    print("\nSPATIAL BASELINE EVALUATION COMPLETED.")


if __name__ == "__main__":
    main()

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    median_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.neighbors import NearestNeighbors


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

SPLIT_DIR = ROOT / "data" / "processed" / "temporal_split"
MANIFEST_PATH = SPLIT_DIR / "temporal_split_manifest.json"

MODEL_PATH = (
    ROOT / "experiments" / "experiment_A"
    / "models" / "random_forest_best.joblib"
)

OUTPUT_DIR = ROOT / "reports" / "final_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "depth_km"
GRID_SIZE_DEGREES = 5
N_NEIGHBORS = 5
DEEP_THRESHOLD_KM = 300.0

FEATURES = [
    "geo_x",
    "geo_y",
    "geo_z",
    "magnitude",
    "mag_type",
]


# ============================================================
# HELPERS
# ============================================================

def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    errors = predicted - actual
    absolute_errors = np.abs(errors)

    return {
        "records": int(len(actual)),
        "MAE_km": float(mean_absolute_error(actual, predicted)),
        "Median_AE_km": float(median_absolute_error(actual, predicted)),
        "RMSE_km": float(np.sqrt(mean_squared_error(actual, predicted))),
        "within_20km_pct": float(np.mean(absolute_errors <= 20) * 100),
        "mean_error_km": float(np.mean(errors)),
        "R2": float(r2_score(actual, predicted)),
    }


def create_grid_cells(latitude, longitude):
    lat_cells = np.floor(
        (latitude + 90) / GRID_SIZE_DEGREES
    ).astype(int)

    lon_cells = np.floor(
        (longitude + 180) / GRID_SIZE_DEGREES
    ).astype(int)

    return list(zip(lat_cells, lon_cells))


def to_radians(latitude, longitude):
    return np.radians(
        np.column_stack([latitude, longitude])
    )


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():

    evaluation_started = datetime.now(timezone.utc).isoformat()

    print("=" * 75)
    print("TREMONLENS ML - FINAL TEMPORAL TEST EVALUATION")
    print("=" * 75)

    # --------------------------------------------------------
    # 1. LOAD AND VERIFY SPLIT MANIFEST
    # --------------------------------------------------------

    print("\n[1] Reading temporal split manifest...")

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(MANIFEST_PATH)

    with open(MANIFEST_PATH, "r", encoding="utf-8") as file:
        split_manifest = json.load(file)

    if split_manifest.get("dataset_version") != "temporal_split_v1":
        raise ValueError("Unexpected temporal split version.")

    if split_manifest.get("leakage_checks", {}).get(
        "event_ids_overlap"
    ) is not False:
        raise ValueError("Manifest does not confirm zero event-ID overlap.")

    if split_manifest.get("leakage_checks", {}).get(
        "development_before_final_test"
    ) is not True:
        raise ValueError("Manifest does not confirm chronological separation.")

    development_path = ROOT / split_manifest["development_file"]
    final_test_path = ROOT / split_manifest["final_test_file"]

    expected_test_hash = split_manifest["final_test"]["sha256"]
    actual_test_hash = sha256_file(final_test_path)

    if actual_test_hash != expected_test_hash:
        raise ValueError("Final-test SHA256 does not match split manifest.")

    expected_dev_hash = split_manifest["development"]["sha256"]
    actual_dev_hash = sha256_file(development_path)

    if actual_dev_hash != expected_dev_hash:
        raise ValueError("Development SHA256 does not match split manifest.")

    print("Development hash verified.")
    print("Final-test hash verified.")
    print("Final-test records expected:", split_manifest["final_test"]["records"])

    # --------------------------------------------------------
    # 2. LOAD SAVED MODEL AND VERIFY ARTIFACT
    # --------------------------------------------------------

    print("\n[2] Loading saved Random Forest pipeline...")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    model_hash = sha256_file(MODEL_PATH)
    model = joblib.load(MODEL_PATH)

    if not hasattr(model, "feature_names_in_"):
        raise ValueError("Saved model does not expose feature names.")

    saved_features = list(model.feature_names_in_)

    if saved_features != FEATURES:
        raise ValueError(
            f"Unexpected model features: {saved_features}"
        )

    print("Model:", type(model).__name__)
    print("Features:", saved_features)
    print("Model SHA256:", model_hash)

    # --------------------------------------------------------
    # 3. LOAD DATA
    # --------------------------------------------------------

    print("\n[3] Loading development and final-test datasets...")

    development = pd.read_csv(
        development_path,
        low_memory=False,
    )

    test = pd.read_csv(
        final_test_path,
        low_memory=False,
    )

    if len(development) != split_manifest["development"]["records"]:
        raise ValueError("Development record count mismatch.")

    if len(test) != split_manifest["final_test"]["records"]:
        raise ValueError("Final-test record count mismatch.")

    required_columns = list(set(
        FEATURES
        + [
            TARGET,
            "event_id",
            "event_time",
            "event_year",
            "latitude",
            "longitude",
        ]
    ))

    for dataset_name, dataset in [
        ("development", development),
        ("final_test", test),
    ]:
        missing = [
            column for column in required_columns
            if column not in dataset.columns
        ]

        if missing:
            raise ValueError(
                f"{dataset_name} is missing columns: {missing}"
            )

        if dataset["event_id"].duplicated().any():
            raise ValueError(
                f"Duplicate event IDs in {dataset_name}."
            )

    if set(development["event_id"]).intersection(
        set(test["event_id"])
    ):
        raise ValueError("Development and final-test event IDs overlap.")

    development["event_time"] = pd.to_datetime(
        development["event_time"], utc=True, errors="coerce"
    )

    test["event_time"] = pd.to_datetime(
        test["event_time"], utc=True, errors="coerce"
    )

    if development["event_time"].isna().any() or test["event_time"].isna().any():
        raise ValueError("Invalid event timestamps found.")

    if development["event_time"].max() >= test["event_time"].min():
        raise ValueError("Development and final-test dates overlap.")

    if not test["event_year"].between(2018, 2026).all():
        raise ValueError("Unexpected years in final-test data.")

    y_train = pd.to_numeric(
        development[TARGET], errors="coerce"
    ).to_numpy(dtype=float)

    y_test = pd.to_numeric(
        test[TARGET], errors="coerce"
    ).to_numpy(dtype=float)

    if not np.isfinite(y_train).all() or not np.isfinite(y_test).all():
        raise ValueError("Invalid target values found.")

    train_lat = pd.to_numeric(
        development["latitude"], errors="coerce"
    ).to_numpy(dtype=float)

    train_lon = pd.to_numeric(
        development["longitude"], errors="coerce"
    ).to_numpy(dtype=float)

    test_lat = pd.to_numeric(
        test["latitude"], errors="coerce"
    ).to_numpy(dtype=float)

    test_lon = pd.to_numeric(
        test["longitude"], errors="coerce"
    ).to_numpy(dtype=float)

    for name, values, lower, upper in [
        ("development latitude", train_lat, -90, 90),
        ("development longitude", train_lon, -180, 180),
        ("test latitude", test_lat, -90, 90),
        ("test longitude", test_lon, -180, 180),
    ]:
        if not np.isfinite(values).all():
            raise ValueError(f"Invalid values in {name}.")
        if not np.all((values >= lower) & (values <= upper)):
            raise ValueError(f"Out-of-range values in {name}.")

    print("Development records:", len(development))
    print("Final-test records:", len(test))
    print("Final-test period:", test["event_time"].min(), "to", test["event_time"].max())

    # --------------------------------------------------------
    # 4. RANDOM FOREST PREDICTIONS
    # --------------------------------------------------------

    print("\n[4] Predicting final-test depths with saved Random Forest...")

    X_test = test[FEATURES].copy()

    rf_predictions = np.asarray(
        model.predict(X_test),
        dtype=float,
    )

    if len(rf_predictions) != len(test):
        raise ValueError("Random Forest prediction count mismatch.")

    if not np.isfinite(rf_predictions).all():
        raise ValueError("Random Forest produced invalid predictions.")

    # --------------------------------------------------------
    # 5. FIXED BASELINES - DEVELOPMENT DATA ONLY
    # --------------------------------------------------------

    print("\n[5] Building fixed baseline predictions...")

    global_median = float(np.median(y_train))

    global_predictions = np.full(
        len(test),
        global_median,
        dtype=float,
    )

    train_cells = create_grid_cells(train_lat, train_lon)
    test_cells = create_grid_cells(test_lat, test_lon)

    regional_data = pd.DataFrame({
        "cell": train_cells,
        "depth": y_train,
    })

    regional_medians = (
        regional_data.groupby("cell")["depth"].median().to_dict()
    )

    regional_predictions = np.array(
        [
            regional_medians.get(cell, global_median)
            for cell in test_cells
        ],
        dtype=float,
    )

    regional_fallback_count = sum(
        cell not in regional_medians for cell in test_cells
    )

    knn = NearestNeighbors(
        n_neighbors=N_NEIGHBORS,
        algorithm="ball_tree",
        metric="haversine",
    )

    train_coordinates = to_radians(train_lat, train_lon)
    test_coordinates = to_radians(test_lat, test_lon)

    knn.fit(train_coordinates)

    _, neighbor_indices = knn.kneighbors(test_coordinates)

    knn_predictions = np.mean(
        y_train[neighbor_indices],
        axis=1,
    )

    predictions_by_model = {
        "Experiment A Random Forest": rf_predictions,
        "Global Median": global_predictions,
        "Regional Median": regional_predictions,
        "Geographic KNN": knn_predictions,
    }

    # --------------------------------------------------------
    # 6. METRICS
    # --------------------------------------------------------

    print("\n[6] Calculating final-test metrics...")

    metric_records = []

    strata = {
        "all_events": np.ones(len(y_test), dtype=bool),
        "depth_le_300km": y_test <= DEEP_THRESHOLD_KM,
        "depth_gt_300km": y_test > DEEP_THRESHOLD_KM,
    }

    for model_name, predictions in predictions_by_model.items():

        for stratum_name, mask in strata.items():

            if not mask.any():
                continue

            metrics = calculate_metrics(
                y_test[mask],
                predictions[mask],
            )

            metric_records.append({
                "model": model_name,
                "depth_group": stratum_name,
                **metrics,
            })

    metrics_df = pd.DataFrame(metric_records)

    # --------------------------------------------------------
    # 7. SAVE PREDICTIONS
    # --------------------------------------------------------

    print("\n[7] Saving final-test predictions...")

    predictions_df = pd.DataFrame({
        "event_id": test["event_id"].to_numpy(),
        "event_time": test["event_time"].astype(str).to_numpy(),
        "event_year": test["event_year"].to_numpy(),
        "latitude": test["latitude"].to_numpy(),
        "longitude": test["longitude"].to_numpy(),
        "actual_depth_km": y_test,
        "random_forest_prediction_km": rf_predictions,
        "global_median_prediction_km": global_predictions,
        "regional_median_prediction_km": regional_predictions,
        "geographic_knn_prediction_km": knn_predictions,
    })

    metrics_path = OUTPUT_DIR / "final_test_metrics.csv"
    predictions_path = OUTPUT_DIR / "final_test_predictions.csv"
    evaluation_manifest_path = OUTPUT_DIR / "final_test_manifest.json"

    metrics_df.to_csv(metrics_path, index=False)
    predictions_df.to_csv(predictions_path, index=False)

    # --------------------------------------------------------
    # 8. SAVE EVALUATION MANIFEST
    # --------------------------------------------------------

    evaluation_manifest = {
        "evaluation": "final_temporal_test",
        "evaluation_started_utc": evaluation_started,
        "evaluation_completed_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_version": split_manifest["dataset_version"],
        "development_records": int(len(development)),
        "final_test_records": int(len(test)),
        "final_test_period": {
            "start": str(test["event_time"].min()),
            "end": str(test["event_time"].max()),
        },
        "development_sha256": actual_dev_hash,
        "final_test_sha256": actual_test_hash,
        "model": "Experiment A Random Forest",
        "model_path": str(MODEL_PATH.relative_to(ROOT)),
        "model_sha256": model_hash,
        "features": FEATURES,
        "model_parameters": {
            key: value
            for key, value in model.get_params().items()
            if key.startswith("model__")
        },
        "baselines": {
            "global_median_depth_km": global_median,
            "regional_grid_size_degrees": GRID_SIZE_DEGREES,
            "regional_fallback_records": int(regional_fallback_count),
            "geographic_knn_neighbors": N_NEIGHBORS,
            "geographic_knn_metric": "haversine",
        },
        "deep_event_threshold_km": DEEP_THRESHOLD_KM,
        "final_test_accessed": True,
        "model_fitting_on_final_test": False,
        "hyperparameter_tuning_on_final_test": False,
        "uncertainty_calibration_on_final_test": False,
        "metrics_file": str(metrics_path.relative_to(ROOT)),
        "predictions_file": str(predictions_path.relative_to(ROOT)),
    }

    with open(
        evaluation_manifest_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(evaluation_manifest, file, indent=4, default=str)

    # --------------------------------------------------------
    # 9. DISPLAY RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("FINAL TEMPORAL TEST RESULTS")
    print("=" * 75)

    print(
        metrics_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nSaved files:")
    print(metrics_path)
    print(predictions_path)
    print(evaluation_manifest_path)

    print("\nFinal test accessed: True")
    print("Model fitting on final test: False")
    print("Hyperparameter tuning on final test: False")
    print("\nFinal temporal test evaluation completed.")


if __name__ == "__main__":
    main()


from pathlib import Path
import sys
import json
import time
import hashlib

import numpy as np
import pandas as pd

from sklearn.neighbors import BallTree, NearestNeighbors
from sklearn.metrics import (
    mean_absolute_error,
    median_absolute_error,
)


# =========================================================
# PROJECT IMPORTS
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.model_pipeline import build_pipeline, get_features


# =========================================================
# CONFIGURATION
# =========================================================

DEVELOPMENT_FILE = (
    ROOT / "data" / "processed"
    / "temporal_split" / "development.csv"
)

RF_OOF_FILE = (
    ROOT / "reports" / "spatial_validation"
    / "experiment_A_random_forest_spatial_oof_predictions.csv"
)

BASELINE_OOF_FILE = (
    ROOT / "reports" / "spatial_validation"
    / "spatial_baseline_oof_predictions.csv"
)

# Separate directory preserves previous experiments.
OUTPUT_DIR = (
    ROOT / "reports" / "spatial_validation"
    / "buffered_validation_250km"
)

BUFFER_KM = 250.0
EARTH_RADIUS_KM = 6371.0088

N_SPLITS = 5
N_NEIGHBORS = 5

RANDOM_FOREST_PARAMS = {
    "model__n_estimators": 100,
    "model__max_depth": 20,
    "model__min_samples_split": 5,
    "model__min_samples_leaf": 4,
    "model__max_features": 0.7,
    "model__n_jobs": 1,
}

TARGET = "depth_km"
LATITUDE = "latitude"
LONGITUDE = "longitude"


# =========================================================
# UTILITY FUNCTIONS
# =========================================================

def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def normalize_event_ids(df, label):

    if "event_id" not in df.columns:

        raise ValueError(
            f"event_id column missing from {label}."
        )

    if df["event_id"].isna().any():

        raise ValueError(
            f"Missing event IDs found in {label}."
        )

    event_ids = (
        df["event_id"]
        .astype(str)
        .str.strip()
    )

    if event_ids.eq("").any():

        raise ValueError(
            f"Empty event IDs found in {label}."
        )

    if event_ids.duplicated().any():

        raise ValueError(
            f"Duplicate normalized event IDs found in {label}."
        )

    return event_ids


def validate_fold_values(values, label):

    numeric_values = pd.to_numeric(
        pd.Series(values),
        errors="coerce",
    )

    if numeric_values.isna().any():

        raise ValueError(
            f"Missing or non-numeric fold values in {label}."
        )

    array = numeric_values.to_numpy(dtype=float)

    if not np.isfinite(array).all():

        raise ValueError(
            f"Non-finite fold values in {label}."
        )

    if not np.equal(array, np.floor(array)).all():

        raise ValueError(
            f"Non-integer fold values in {label}."
        )

    folds = array.astype(int)

    if not set(np.unique(folds)).issubset(
        set(range(1, N_SPLITS + 1))
    ):

        raise ValueError(
            f"Unexpected fold numbers in {label}."
        )

    return folds


def to_radians(latitude, longitude):

    return np.radians(
        np.column_stack([
            latitude,
            longitude,
        ])
    )


def calculate_metrics(actual, predicted):

    errors = np.abs(
        np.asarray(actual) - np.asarray(predicted)
    )

    return {
        "mae_km": float(
            mean_absolute_error(
                actual,
                predicted,
            )
        ),

        "median_absolute_error_km": float(
            median_absolute_error(
                actual,
                predicted,
            )
        ),

        "within_20km_pct": float(
            np.mean(errors <= 20.0) * 100.0
        ),
    }


# =========================================================
# LOAD AND VERIFY FOLD ASSIGNMENTS
# =========================================================

def load_verified_folds(development):

    print("\n[1] Loading verified fold assignments...")

    if not RF_OOF_FILE.exists():

        raise FileNotFoundError(
            f"Random Forest OOF file not found: {RF_OOF_FILE}"
        )

    if not BASELINE_OOF_FILE.exists():

        raise FileNotFoundError(
            f"Baseline OOF file not found: {BASELINE_OOF_FILE}"
        )

    rf_oof = pd.read_csv(RF_OOF_FILE)

    baseline_oof = pd.read_csv(BASELINE_OOF_FILE)

    # Check required columns before accessing them.
    required_rf = {
        "event_id",
        "fold",
    }

    required_baseline = {
        "event_id",
        "fold",
        "model",
    }

    if not required_rf.issubset(rf_oof.columns):

        raise ValueError(
            "Required columns missing from Random Forest OOF file."
        )

    if not required_baseline.issubset(
        baseline_oof.columns
    ):

        raise ValueError(
            "Required columns missing from baseline OOF file."
        )

    # Normalize IDs and check duplicates.
    rf_oof["event_id"] = normalize_event_ids(
        rf_oof,
        "Random Forest OOF predictions",
    )

    baseline_oof["event_id"] = (
        baseline_oof["event_id"]
        .astype(str)
        .str.strip()
    )

    if baseline_oof["event_id"].eq("").any():

        raise ValueError(
            "Empty event IDs found in baseline OOF predictions."
        )

    # Baseline OOF contains three rows per event.
    # Use only Global Median rows for fold verification.
    global_baseline = baseline_oof[
        baseline_oof["model"] == "Global Median"
    ].copy()

    if global_baseline.empty:

        raise ValueError(
            "No Global Median records found in baseline OOF file."
        )

    global_baseline["event_id"] = normalize_event_ids(
        global_baseline,
        "Global Median OOF predictions",
    )

    development_ids = normalize_event_ids(
        development,
        "development dataset",
    )

    rf_ids = set(rf_oof["event_id"])

    baseline_ids = set(
        global_baseline["event_id"]
    )

    development_id_set = set(development_ids)

    if development_id_set != rf_ids:

        raise ValueError(
            "Development IDs do not match Random Forest OOF IDs."
        )

    if development_id_set != baseline_ids:

        raise ValueError(
            "Development IDs do not match baseline OOF IDs."
        )

    # Validate fold numbers.
    rf_folds_checked = validate_fold_values(
        rf_oof["fold"],
        "Random Forest OOF predictions",
    )

    baseline_folds_checked = validate_fold_values(
        global_baseline["fold"],
        "Global Median OOF predictions",
    )

    rf_oof["fold"] = rf_folds_checked

    global_baseline["fold"] = baseline_folds_checked

    # Create event-to-fold mappings.
    rf_fold_map = (
        rf_oof
        .set_index("event_id")["fold"]
    )

    baseline_fold_map = (
        global_baseline
        .set_index("event_id")["fold"]
    )

    rf_folds = (
        development_ids
        .map(rf_fold_map)
        .to_numpy()
    )

    baseline_folds = (
        development_ids
        .map(baseline_fold_map)
        .to_numpy()
    )

    if pd.isna(rf_folds).any():

        raise ValueError(
            "Missing Random Forest fold assignments."
        )

    if pd.isna(baseline_folds).any():

        raise ValueError(
            "Missing baseline fold assignments."
        )

    rf_folds = rf_folds.astype(int)

    baseline_folds = baseline_folds.astype(int)

    if not np.array_equal(
        rf_folds,
        baseline_folds,
    ):

        raise ValueError(
            "Baseline and Random Forest fold assignments differ."
        )

    expected_folds = set(
        range(1, N_SPLITS + 1)
    )

    if set(np.unique(rf_folds)) != expected_folds:

        raise ValueError(
            "Not all expected spatial folds are present."
        )

    print(
        "Development records:",
        f"{len(development):,}",
    )

    print(
        "Random Forest fold assignments:",
        len(rf_folds),
    )

    print(
        "Baseline fold assignments:",
        len(baseline_folds),
    )

    print("Matching assignments: Yes")
    print("Different assignments: 0")

    return rf_folds


# =========================================================
# GEOGRAPHIC BUFFER
# =========================================================

def apply_geographic_buffer(
    train_indices,
    validation_indices,
    coordinates_radians,
    buffer_km,
):
    """
    Exclude a training event when its nearest validation
    event is at or within the requested buffer distance.

    Distances use haversine BallTree.
    """

    validation_coordinates = coordinates_radians[
        validation_indices
    ]

    training_coordinates = coordinates_radians[
        train_indices
    ]

    validation_tree = BallTree(
        validation_coordinates,
        metric="haversine",
    )

    nearest_distances_radians, _ = (
        validation_tree.query(
            training_coordinates,
            k=1,
        )
    )

    nearest_distances_km = (
        nearest_distances_radians[:, 0]
        * EARTH_RADIUS_KM
    )

    # Keep training events strictly farther than the buffer.
    keep_mask = (
        nearest_distances_km > buffer_km
    )

    retained_indices = train_indices[
        keep_mask
    ]

    excluded_count = int(
        np.sum(~keep_mask)
    )

    retained_count = int(
        np.sum(keep_mask)
    )

    return (
        retained_indices,
        nearest_distances_km,
        keep_mask,
        excluded_count,
        retained_count,
    )


# =========================================================
# GEOGRAPHIC KNN
# =========================================================

def predict_geographic_knn(
    train_indices,
    validation_indices,
    coordinates_radians,
    target,
):
    """
    Predict depth using the arithmetic mean of the five
    nearest retained training events.
    """

    train_coordinates = coordinates_radians[
        train_indices
    ]

    validation_coordinates = coordinates_radians[
        validation_indices
    ]

    if len(train_indices) < N_NEIGHBORS:

        raise ValueError(
            "Insufficient retained records for KNN."
        )

    knn = NearestNeighbors(
        n_neighbors=N_NEIGHBORS,
        algorithm="ball_tree",
        metric="haversine",
    )

    knn.fit(train_coordinates)

    _, neighbor_indices = knn.kneighbors(
        validation_coordinates
    )

    predictions = np.mean(
        target[train_indices][neighbor_indices],
        axis=1,
    )

    return predictions


# =========================================================
# MAIN
# =========================================================

def main():

    overall_start = time.time()

    print("=" * 78)
    print("TREMORLENS ML - BUFFERED SPATIAL VALIDATION")
    print(f"Primary buffer: {BUFFER_KM:.0f} km")
    print("Models: Geographic KNN and Experiment A Random Forest")
    print("Development data only; final test is not accessed.")
    print("=" * 78)

    # -----------------------------------------------------
    # 1. LOAD DEVELOPMENT DATA
    # -----------------------------------------------------

    print("\n[1] Loading development dataset...")

    if not DEVELOPMENT_FILE.exists():

        raise FileNotFoundError(
            f"Development file not found: {DEVELOPMENT_FILE}"
        )

    df = pd.read_csv(DEVELOPMENT_FILE)

    required_columns = [
        "event_id",
        LATITUDE,
        LONGITUDE,
        TARGET,
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df["event_id"] = normalize_event_ids(
        df,
        "development dataset",
    )

    if df.empty:

        raise ValueError(
            "Development dataset is empty."
        )

    if df[required_columns].isna().any().any():

        raise ValueError(
            "Missing required values in development dataset."
        )

    latitude = df[LATITUDE].to_numpy(dtype=float)

    longitude = df[LONGITUDE].to_numpy(dtype=float)

    target = df[TARGET].to_numpy(dtype=float)

    numeric_values = np.column_stack([
        latitude,
        longitude,
        target,
    ])

    if not np.isfinite(numeric_values).all():

        raise ValueError(
            "Non-finite coordinates or target values found."
        )

    if not df[LATITUDE].between(-90, 90).all():

        raise ValueError(
            "Invalid latitude values found."
        )

    if not df[LONGITUDE].between(-180, 180).all():

        raise ValueError(
            "Invalid longitude values found."
        )

    print(
        "Development records:",
        f"{len(df):,}",
    )

    print(
        "Final test dataset is NOT loaded."
    )

    # -----------------------------------------------------
    # 2. LOAD VERIFIED FOLDS
    # -----------------------------------------------------

    fold_assignments = load_verified_folds(df)

    # -----------------------------------------------------
    # 3. PREPARE FEATURES AND COORDINATES
    # -----------------------------------------------------

    print("\n[2] Preparing model features...")

    numeric_features, categorical_features = (
        get_features("A")
    )

    feature_columns = (
        numeric_features + categorical_features
    )

    missing_features = (
        set(feature_columns) - set(df.columns)
    )

    if missing_features:

        raise ValueError(
            "Experiment A features missing: "
            f"{sorted(missing_features)}"
        )

    X = df[feature_columns].copy()

    coordinates_radians = to_radians(
        latitude,
        longitude,
    )

    print(
        "Experiment A feature count:",
        len(feature_columns),
    )

    print(
        "Random Forest parameters:",
        RANDOM_FOREST_PARAMS,
    )

    print(
        "KNN neighbors:",
        N_NEIGHBORS,
    )

    # -----------------------------------------------------
    # 4. INITIALIZE OUTPUT STORAGE
    # -----------------------------------------------------

    rf_oof = np.full(
        len(df),
        np.nan,
        dtype=float,
    )

    knn_oof = np.full(
        len(df),
        np.nan,
        dtype=float,
    )

    fold_metrics = []

    buffer_diagnostics = []

    # -----------------------------------------------------
    # 5. BUFFERED SPATIAL CROSS-VALIDATION
    # -----------------------------------------------------

    print("\n[3] Starting buffered spatial validation...")

    for fold_number in range(1, N_SPLITS + 1):

        print("\n" + "=" * 78)
        print(f"FOLD {fold_number}/{N_SPLITS}")
        print("=" * 78)

        fold_start = time.time()

        validation_indices = np.flatnonzero(
            fold_assignments == fold_number
        )

        train_indices = np.flatnonzero(
            fold_assignments != fold_number
        )

        if len(validation_indices) == 0:

            raise RuntimeError(
                f"Fold {fold_number} has no validation records."
            )

        if len(train_indices) == 0:

            raise RuntimeError(
                f"Fold {fold_number} has no training records."
            )

        # -------------------------------------------------
        # APPLY 250 KM BUFFER
        # -------------------------------------------------

        (
            retained_indices,
            nearest_distances_km,
            keep_mask,
            excluded_count,
            retained_count,
        ) = apply_geographic_buffer(
            train_indices,
            validation_indices,
            coordinates_radians,
            BUFFER_KM,
        )

        excluded_percentage = (
            excluded_count / len(train_indices) * 100.0
        )

        retained_percentage = (
            retained_count / len(train_indices) * 100.0
        )

        print(
            "Training records before buffer:",
            f"{len(train_indices):,}",
        )

        print(
            "Validation records:",
            f"{len(validation_indices):,}",
        )

        print(
            f"Buffer distance: {BUFFER_KM:.0f} km"
        )

        print(
            "Excluded training records:",
            f"{excluded_count:,}",
            f"({excluded_percentage:.2f}%)",
        )

        print(
            "Retained training records:",
            f"{retained_count:,}",
            f"({retained_percentage:.2f}%)",
        )

        if retained_count < N_NEIGHBORS:

            raise RuntimeError(
                "Too few training records remain after buffering."
            )

        buffer_diagnostics.append({

            "fold": fold_number,

            "training_before_buffer": len(train_indices),

            "validation_records": len(validation_indices),

            "excluded_training_records": excluded_count,

            "retained_training_records": retained_count,

            "excluded_percentage": excluded_percentage,

            "retained_percentage": retained_percentage,

            "minimum_nearest_validation_distance_km": float(
                nearest_distances_km.min()
            ),

            "maximum_nearest_validation_distance_km": float(
                nearest_distances_km.max()
            ),
        })

        # -------------------------------------------------
        # MODEL 1: GEOGRAPHIC KNN
        # -------------------------------------------------

        print("\nEvaluating Geographic KNN...")

        knn_predictions = predict_geographic_knn(
            retained_indices,
            validation_indices,
            coordinates_radians,
            target,
        )

        knn_oof[validation_indices] = knn_predictions

        knn_metrics = calculate_metrics(
            target[validation_indices],
            knn_predictions,
        )

        fold_metrics.append({

            "fold": fold_number,

            "model": "Geographic KNN",

            "buffer_km": BUFFER_KM,

            "training_before_buffer": len(train_indices),

            "training_after_buffer": retained_count,

            "excluded_training_records": excluded_count,

            "validation_records": len(validation_indices),

            **knn_metrics,
        })

        print(
            f"KNN MAE: {knn_metrics['mae_km']:.4f} km"
        )

        print(
            "KNN Median AE:",
            f"{knn_metrics['median_absolute_error_km']:.4f} km",
        )

        print(
            "KNN within 20 km:",
            f"{knn_metrics['within_20km_pct']:.2f}%",
        )

        # -------------------------------------------------
        # MODEL 2: RANDOM FOREST
        # -------------------------------------------------

        print("\nTraining/evaluating Random Forest...")

        pipeline = build_pipeline(
            "random_forest",
            "A",
        )

        pipeline.set_params(
            **RANDOM_FOREST_PARAMS
        )

        fit_start = time.time()

        pipeline.fit(
            X.iloc[retained_indices],
            target[retained_indices],
        )

        fit_seconds = time.time() - fit_start

        rf_predictions = pipeline.predict(
            X.iloc[validation_indices]
        )

        rf_oof[validation_indices] = rf_predictions

        rf_metrics = calculate_metrics(
            target[validation_indices],
            rf_predictions,
        )

        fold_metrics.append({

            "fold": fold_number,

            "model": "Random Forest",

            "buffer_km": BUFFER_KM,

            "training_before_buffer": len(train_indices),

            "training_after_buffer": retained_count,

            "excluded_training_records": excluded_count,

            "validation_records": len(validation_indices),

            **rf_metrics,

            "fit_seconds": fit_seconds,
        })

        print(
            f"RF fit time: {fit_seconds / 60:.2f} minutes"
        )

        print(
            f"RF MAE: {rf_metrics['mae_km']:.4f} km"
        )

        print(
            "RF Median AE:",
            f"{rf_metrics['median_absolute_error_km']:.4f} km",
        )

        print(
            "RF within 20 km:",
            f"{rf_metrics['within_20km_pct']:.2f}%",
        )

        print(
            "Fold duration:",
            f"{(time.time() - fold_start) / 60:.2f} minutes",
        )

        del pipeline

    # -----------------------------------------------------
    # 6. VALIDATE OOF PREDICTIONS
    # -----------------------------------------------------

    print("\n[4] Validating OOF predictions...")

    if np.isnan(knn_oof).any():

        raise RuntimeError(
            "Some KNN predictions are missing."
        )

    if np.isnan(rf_oof).any():

        raise RuntimeError(
            "Some Random Forest predictions are missing."
        )

    if not np.isfinite(knn_oof).all():

        raise RuntimeError(
            "Non-finite KNN predictions found."
        )

    if not np.isfinite(rf_oof).all():

        raise RuntimeError(
            "Non-finite Random Forest predictions found."
        )

    # -----------------------------------------------------
    # 7. OVERALL MODEL METRICS
    # -----------------------------------------------------

    knn_overall = calculate_metrics(
        target,
        knn_oof,
    )

    rf_overall = calculate_metrics(
        target,
        rf_oof,
    )

    summary_records = [

        {
            "buffer_km": BUFFER_KM,

            "model": "Geographic KNN",

            "total_oof_predictions": len(df),

            **knn_overall,
        },

        {
            "buffer_km": BUFFER_KM,

            "model": "Random Forest",

            "total_oof_predictions": len(df),

            **rf_overall,
        },
    ]

    # -----------------------------------------------------
    # 8. CREATE PREDICTION OUTPUT
    # -----------------------------------------------------

    prediction_df = pd.DataFrame({

        "event_id": df["event_id"],

        "fold": fold_assignments,

        "actual_depth_km": target,

        "knn_predicted_depth_km": knn_oof,

        "knn_absolute_error_km": np.abs(
            target - knn_oof
        ),

        "rf_predicted_depth_km": rf_oof,

        "rf_absolute_error_km": np.abs(
            target - rf_oof
        ),

        "buffer_km": BUFFER_KM,
    })

    # -----------------------------------------------------
    # 9. SAVE OUTPUTS
    # -----------------------------------------------------

    print("\n[5] Saving results...")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    fold_metrics_df = pd.DataFrame(fold_metrics)

    buffer_diagnostics_df = pd.DataFrame(
        buffer_diagnostics
    )

    summary_df = pd.DataFrame(summary_records)

    fold_metrics_file = (
        OUTPUT_DIR / "buffered_250km_fold_metrics.csv"
    )

    predictions_file = (
        OUTPUT_DIR / "buffered_250km_oof_predictions.csv"
    )

    diagnostics_file = (
        OUTPUT_DIR / "buffered_250km_retention_diagnostics.csv"
    )

    summary_file = (
        OUTPUT_DIR / "buffered_250km_summary.csv"
    )

    report_file = (
        OUTPUT_DIR / "buffered_250km_report.json"
    )

    fold_metrics_df.to_csv(
        fold_metrics_file,
        index=False,
    )

    prediction_df.to_csv(
        predictions_file,
        index=False,
    )

    buffer_diagnostics_df.to_csv(
        diagnostics_file,
        index=False,
    )

    summary_df.to_csv(
        summary_file,
        index=False,
    )

    report = {

        "experiment": "250 km buffered spatial validation",

        "buffer_km": BUFFER_KM,

        "earth_radius_km": EARTH_RADIUS_KM,

        "buffer_rule": (
            "Exclude a training event if its nearest "
            "validation event is at or within the buffer distance."
        ),

        "validation_method": (
            "Existing verified 5-fold spatial GroupKFold assignments."
        ),

        "development_records": len(df),

        "folds": N_SPLITS,

        "feature_experiment": "A",

        "feature_columns": feature_columns,

        "random_forest_parameters": RANDOM_FOREST_PARAMS,

        "knn_neighbors": N_NEIGHBORS,

        "knn_prediction_method": (
            "Arithmetic mean of the five nearest retained "
            "training-event depths using haversine distance."
        ),

        "random_forest_overall": rf_overall,

        "geographic_knn_overall": knn_overall,

        "buffer_retention_by_fold": buffer_diagnostics,

        "development_file_sha256": sha256_file(
            DEVELOPMENT_FILE
        ),

        "random_forest_oof_file_sha256": sha256_file(
            RF_OOF_FILE
        ),

        "baseline_oof_file_sha256": sha256_file(
            BASELINE_OOF_FILE
        ),

        "final_test_accessed": False,

        "models_retrained": True,

        "hyperparameter_tuning_performed": False,

        "outputs": {

            "fold_metrics": str(
                fold_metrics_file.relative_to(ROOT)
            ),

            "oof_predictions": str(
                predictions_file.relative_to(ROOT)
            ),

            "retention_diagnostics": str(
                diagnostics_file.relative_to(ROOT)
            ),

            "summary": str(
                summary_file.relative_to(ROOT)
            ),
        },

        "limitations": [

            "A 250 km buffer is an experimental sensitivity choice, "
            "not a universal scientific threshold.",

            "Whole spatial cells are held out using existing fold "
            "assignments; nearby training records are additionally "
            "excluded using the geographic buffer.",

            "The target is reported USGS depth, not independently "
            "verified true earthquake depth.",

            "The final temporal test dataset was not accessed.",

            "Buffered spatial validation measures spatial "
            "generalization and does not replace temporal validation.",

        ],

        "duration_minutes": round(
            (time.time() - overall_start) / 60,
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

    # -----------------------------------------------------
    # 10. FINAL SUMMARY
    # -----------------------------------------------------

    print("\n" + "=" * 78)
    print("250 KM BUFFERED SPATIAL VALIDATION SUMMARY")
    print("=" * 78)

    print(
        summary_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nBuffer retention by fold:")

    print(
        buffer_diagnostics_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.2f}",
        )
    )

    print("\nSaved files:")

    print(fold_metrics_file)
    print(predictions_file)
    print(diagnostics_file)
    print(summary_file)
    print(report_file)

    print(
        "\nTotal duration:",
        f"{(time.time() - overall_start) / 60:.2f} minutes",
    )

    print("\n250 KM BUFFERED SPATIAL VALIDATION COMPLETED.")
    print("Final test dataset was NOT accessed.")
    print("Models were retrained on buffered development folds only.")
    print("Hyperparameter tuning was NOT performed.")


if __name__ == "__main__":
    main()

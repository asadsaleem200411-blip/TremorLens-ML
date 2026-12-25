
from pathlib import Path
import sys
import json
import time
import hashlib

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold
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
CELL_SIZE_DEGREES = 5.0

RANDOM_FOREST_PARAMS = {
    "model__n_estimators": 100,
    "model__max_depth": 20,
    "model__min_samples_split": 5,
    "model__min_samples_leaf": 4,
    "model__max_features": 0.7,
    "model__n_jobs": 1,
}


# =========================================================
# VALIDATION HELPERS
# =========================================================

def validate_event_ids(df):
    """Normalize event IDs and check uniqueness."""

    if df["event_id"].isna().any():
        raise ValueError("Missing event IDs found.")

    event_ids = df["event_id"].astype(str).str.strip()

    if event_ids.eq("").any():
        raise ValueError("Empty event IDs found.")

    if event_ids.duplicated().any():
        raise ValueError(
            "Duplicate event IDs found after normalization."
        )

    return event_ids


def validate_finite_values(values, name):
    """Ensure numeric values are finite."""

    values = np.asarray(values, dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            f"Non-finite values found in {name}."
        )


# =========================================================
# SPATIAL GROUP CREATION
# =========================================================

def make_spatial_groups(df):
    """
    Create standardized 5-degree geographic cell labels.
    """

    lat_bin = np.floor(
        (
            df["latitude"].to_numpy(dtype=float) + 90.0
        ) / CELL_SIZE_DEGREES
    ).astype(int)

    lon_bin = np.floor(
        (
            df["longitude"].to_numpy(dtype=float) + 180.0
        ) / CELL_SIZE_DEGREES
    ).astype(int)

    lat_bin = np.clip(
        lat_bin,
        0,
        int(180 / CELL_SIZE_DEGREES) - 1,
    )

    lon_bin = np.clip(
        lon_bin,
        0,
        int(360 / CELL_SIZE_DEGREES) - 1,
    )

    return np.array([
        f"{lat:02d}_{lon:02d}"
        for lat, lon in zip(lat_bin, lon_bin)
    ])


# =========================================================
# SHA256
# =========================================================

def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


# =========================================================
# MAIN
# =========================================================

def main():

    print("=" * 78)
    print("TREMORLENS ML - SPATIAL VALIDATION")
    print("Experiment A - Random Forest")
    print("Development dataset only; final test is not accessed.")
    print("=" * 78)

    # -----------------------------------------------------
    # 1. LOAD DATA
    # -----------------------------------------------------

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Development dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    print(
        f"\nLoaded development records: {len(df):,}"
    )

    if df.empty:
        raise ValueError("Development dataset is empty.")

    required = {
        "event_id",
        "latitude",
        "longitude",
        "depth_km",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Required columns missing: {sorted(missing)}"
        )

    df["event_id"] = validate_event_ids(df)

    # -----------------------------------------------------
    # 2. FEATURE SELECTION
    # -----------------------------------------------------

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
            "Experiment A features missing from dataset: "
            f"{sorted(missing_features)}"
        )

    df["latitude"] = pd.to_numeric(
        df["latitude"],
        errors="coerce",
    )

    df["longitude"] = pd.to_numeric(
        df["longitude"],
        errors="coerce",
    )

    df["depth_km"] = pd.to_numeric(
        df["depth_km"],
        errors="coerce",
    )

    invalid_geo = (
        df["latitude"].isna()
        | df["longitude"].isna()
        | ~df["latitude"].between(-90, 90)
        | ~df["longitude"].between(-180, 180)
    )

    if invalid_geo.any():
        raise ValueError(
            f"Found {int(invalid_geo.sum())} rows "
            "with invalid coordinates."
        )

    if df["depth_km"].isna().any():
        raise ValueError(
            "Missing target values found."
        )

    validate_finite_values(
        df["latitude"],
        "latitude",
    )

    validate_finite_values(
        df["longitude"],
        "longitude",
    )

    validate_finite_values(
        df["depth_km"],
        "depth_km",
    )

    # -----------------------------------------------------
    # 3. CREATE STANDARDIZED SPATIAL GROUPS
    # -----------------------------------------------------

    groups = make_spatial_groups(df)

    n_groups = len(np.unique(groups))

    if n_groups < N_SPLITS:
        raise ValueError(
            f"Only {n_groups} occupied cells "
            f"for {N_SPLITS} folds."
        )

    X = df[feature_columns].copy()

    y = df["depth_km"].to_numpy(dtype=float)

    print(
        f"Occupied geographic cells: {n_groups:,}"
    )

    print(
        f"Experiment A numeric features: {numeric_features}"
    )

    print(
        f"Experiment A categorical features: "
        f"{categorical_features}"
    )

    print(
        f"Feature count: {len(feature_columns)}"
    )

    print(
        f"CV folds: {N_SPLITS}"
    )

    print(
        f"Random Forest parameters: {RANDOM_FOREST_PARAMS}"
    )

    print(
        "Standardized spatial group labels: "
        "zero-padded latitude_longitude"
    )

    # -----------------------------------------------------
    # 4. GROUP K-FOLD
    # -----------------------------------------------------

    splitter = GroupKFold(
        n_splits=N_SPLITS
    )

    oof_predictions = np.full(
        len(df),
        np.nan,
        dtype=float,
    )

    fold_metrics = []

    fold_assignment = np.full(
        len(df),
        -1,
        dtype=int,
    )

    for fold_no, (train_idx, val_idx) in enumerate(
        splitter.split(
            X,
            y,
            groups,
        ),
        start=1,
    ):

        train_groups = set(groups[train_idx])
        val_groups = set(groups[val_idx])

        overlap = train_groups.intersection(
            val_groups
        )

        if overlap:
            raise RuntimeError(
                f"Fold {fold_no} has "
                f"{len(overlap)} overlapping geographic cells."
            )

        print("\n" + "-" * 78)
        print(f"FOLD {fold_no}/{N_SPLITS}")
        print("-" * 78)

        print(
            f"Training rows: {len(train_idx):,}"
        )

        print(
            f"Validation rows: {len(val_idx):,}"
        )

        print(
            f"Training cells: {len(train_groups):,}"
        )

        print(
            f"Validation cells: {len(val_groups):,}"
        )

        print(
            f"Cell overlap: {len(overlap)}"
        )

        # -------------------------------------------------
        # BUILD AND TRAIN PIPELINE
        # -------------------------------------------------

        pipeline = build_pipeline(
            "random_forest",
            "A",
        )

        pipeline.set_params(
            **RANDOM_FOREST_PARAMS
        )

        start = time.time()

        pipeline.fit(
            X.iloc[train_idx],
            y[train_idx],
        )

        fit_seconds = time.time() - start

        # -------------------------------------------------
        # PREDICTIONS
        # -------------------------------------------------

        predictions = pipeline.predict(
            X.iloc[val_idx]
        )

        validate_finite_values(
            predictions,
            f"fold {fold_no} predictions",
        )

        oof_predictions[val_idx] = predictions
        fold_assignment[val_idx] = fold_no

        # -------------------------------------------------
        # METRICS
        # -------------------------------------------------

        errors = np.abs(
            y[val_idx] - predictions
        )

        mae = mean_absolute_error(
            y[val_idx],
            predictions,
        )

        medae = median_absolute_error(
            y[val_idx],
            predictions,
        )

        within_20 = float(
            np.mean(errors <= 20.0) * 100.0
        )

        fold_metrics.append({

            "fold": fold_no,

            "train_records": int(len(train_idx)),

            "validation_records": int(len(val_idx)),

            "train_cells": int(len(train_groups)),

            "validation_cells": int(len(val_groups)),

            "overlapping_cells": int(len(overlap)),

            "mae_km": float(mae),

            "median_absolute_error_km": float(medae),

            "within_20km_pct": within_20,

            "fit_seconds": float(fit_seconds),

            "validation_depth_min_km": float(
                np.min(y[val_idx])
            ),

            "validation_depth_median_km": float(
                np.median(y[val_idx])
            ),

            "validation_depth_max_km": float(
                np.max(y[val_idx])
            ),
        })

        print(
            f"Fit time: {fit_seconds / 60:.2f} minutes"
        )

        print(
            f"MAE: {mae:.4f} km"
        )

        print(
            f"Median absolute error: {medae:.4f} km"
        )

        print(
            f"Within 20 km: {within_20:.2f}%"
        )

        del pipeline

    # -----------------------------------------------------
    # 5. VALIDATE OOF PREDICTIONS
    # -----------------------------------------------------

    if not np.isfinite(oof_predictions).all():
        raise RuntimeError(
            "Missing or non-finite OOF predictions found."
        )

    if (fold_assignment < 1).any():
        raise RuntimeError(
            "Some records do not have a fold assignment."
        )

    if (fold_assignment > N_SPLITS).any():
        raise RuntimeError(
            "Invalid fold assignments found."
        )

    all_errors = np.abs(
        y - oof_predictions
    )

    overall = {

        "experiment": "A",

        "model": "random_forest",

        "validation_method": (
            "5-fold GroupKFold by 5-degree geographic cells"
        ),

        "development_records": int(len(df)),

        "occupied_spatial_cells": int(n_groups),

        "mae_km": float(
            mean_absolute_error(
                y,
                oof_predictions,
            )
        ),

        "median_absolute_error_km": float(
            median_absolute_error(
                y,
                oof_predictions,
            )
        ),

        "within_20km_pct": float(
            np.mean(all_errors <= 20.0) * 100.0
        ),

        "folds": N_SPLITS,

        "final_test_accessed": False,

        "models_retrained": True,

        "hyperparameter_tuning_performed": False,
    }

    # -----------------------------------------------------
    # 6. SAVE RESULTS
    # -----------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    fold_df = pd.DataFrame(fold_metrics)

    fold_df.to_csv(
        OUTPUT_DIR
        / "experiment_A_random_forest_spatial_fold_metrics.csv",
        index=False,
    )

    prediction_df = pd.DataFrame({

        "row_index": np.arange(len(df)),

        "event_id": df["event_id"].to_numpy(),

        "event_time": (
            df["event_time"]
            if "event_time" in df.columns
            else pd.NaT
        ),

        "latitude": df["latitude"],

        "longitude": df["longitude"],

        "spatial_cell": groups,

        "fold": fold_assignment,

        "actual_depth_km": y,

        "predicted_depth_km": oof_predictions,

        "absolute_error_km": all_errors,
    })

    prediction_df.to_csv(
        OUTPUT_DIR
        / "experiment_A_random_forest_spatial_oof_predictions.csv",
        index=False,
    )

    summary = {

        "overall": overall,

        "fold_metrics": fold_metrics,

        "model_parameters": RANDOM_FOREST_PARAMS,

        "feature_columns": feature_columns,

        "input_file": str(
            INPUT_FILE.relative_to(ROOT)
        ),

        "input_sha256": sha256_file(
            INPUT_FILE
        ),

        "spatial_grid_size_degrees": CELL_SIZE_DEGREES,

        "spatial_group_label_format": (
            "zero-padded latitude_longitude bins"
        ),

        "note": (
            "All predictions are out-of-fold predictions. "
            "Each fold's model and preprocessing pipeline were "
            "fitted only on that fold's training rows. "
            "Whole 5-degree cells were held out, but adjacent "
            "cells may be close. This is spatial-cell validation, "
            "not buffered spatial validation. "
            "The final test dataset was not accessed."
        ),
    }

    with open(
        OUTPUT_DIR
        / "experiment_A_random_forest_spatial_summary.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            summary,
            f,
            indent=2,
        )

    # -----------------------------------------------------
    # 7. FINAL SUMMARY
    # -----------------------------------------------------

    print("\n" + "=" * 78)
    print("SPATIAL VALIDATION COMPLETE")
    print("=" * 78)

    print(
        f"Overall MAE: {overall['mae_km']:.4f} km"
    )

    print(
        "Overall median absolute error: "
        f"{overall['median_absolute_error_km']:.4f} km"
    )

    print(
        f"Overall within 20 km: "
        f"{overall['within_20km_pct']:.2f}%"
    )

    print("\nFold comparison:")

    print(
        fold_df[
            [
                "fold",
                "validation_records",
                "mae_km",
                "median_absolute_error_km",
                "within_20km_pct",
                "fit_seconds",
            ]
        ].to_string(index=False)
    )

    print(
        f"\nOutputs saved to: {OUTPUT_DIR}"
    )

    print(
        "Final test data was not accessed."
    )


if __name__ == "__main__":
    main()

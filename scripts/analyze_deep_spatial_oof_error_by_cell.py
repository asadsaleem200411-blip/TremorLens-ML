
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree


# ============================================================
# TREMORLENS ML
# DEEP SPATIAL OOF ERROR BY GEOGRAPHIC CELL
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DEV_PATH = (
    ROOT / "data" / "processed"
    / "temporal_split" / "development.csv"
)

OOF_PATH = (
    ROOT / "reports" / "spatial_validation"
    / "experiment_A_random_forest_spatial_oof_predictions.csv"
)

OUTPUT_DIR = (
    ROOT / "reports" / "deep_spatial_oof_error_by_cell"
)

DEEP_THRESHOLD_KM = 300.0
SUPPORT_RADIUS_KM = 250.0
EARTH_RADIUS_KM = 6371.0088
QUERY_CHUNK_SIZE = 10000
CELL_SIZE_DEGREES = 5.0


# ============================================================
# 1. GENERAL FUNCTIONS
# ============================================================

def require_columns(df, columns, name):
    missing = [
        column for column in columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{name} is missing required columns: {missing}"
        )


def require_finite(df, columns, name):
    for column in columns:
        values = pd.to_numeric(
            df[column],
            errors="coerce",
        )

        invalid = (
            values.isna()
            | ~np.isfinite(values)
        )

        if invalid.any():
            raise ValueError(
                f"{name}: {column} contains "
                f"{int(invalid.sum()):,} invalid values."
            )



def make_spatial_cell(latitude, longitude):
    """
    Reproduce the original 5-degree geographic grid.

    latitude_bin  = floor(latitude / 5) + 18
    longitude_bin = floor(longitude / 5) + 36

    Boundary bins are clipped to valid grid ranges.
    """

    latitude = np.asarray(latitude, dtype=float)
    longitude = np.asarray(longitude, dtype=float)

    if not (
        np.isfinite(latitude).all()
        and np.isfinite(longitude).all()
    ):
        raise ValueError(
            "Cannot create spatial cells from invalid coordinates."
        )

    if (
        (latitude < -90).any()
        or (latitude > 90).any()
        or (longitude < -180).any()
        or (longitude > 180).any()
    ):
        raise ValueError(
            "Coordinates outside valid geographic ranges."
        )

    lat_bin = (
        np.floor(latitude / CELL_SIZE_DEGREES) + 18
    ).astype(int)

    lon_bin = (
        np.floor(longitude / CELL_SIZE_DEGREES) + 36
    ).astype(int)

    lat_bin = np.clip(lat_bin, 0, 35)
    lon_bin = np.clip(lon_bin, 0, 71)

    return np.array([
        f"{lat:02d}_{lon:02d}"
        for lat, lon in zip(lat_bin, lon_bin)
    ])



def to_radians(latitude, longitude):
    coordinates = np.column_stack([
        np.asarray(latitude, dtype=float),
        np.asarray(longitude, dtype=float),
    ])

    return np.radians(coordinates)


def summarize_errors(df, group_column):
    rows = []

    for group_value, group in df.groupby(
        group_column,
        dropna=False,
        observed=True,
    ):

        signed = (
            group["predicted_depth_km"]
            - group["actual_depth_km"]
        )

        rows.append({
            group_column: group_value,
            "records": len(group),
            "actual_median_km":
                group["actual_depth_km"].median(),
            "predicted_median_km":
                group["predicted_depth_km"].median(),
            "MAE_km":
                group["absolute_error_km"].mean(),
            "MedAE_km":
                group["absolute_error_km"].median(),
            "mean_signed_error_km": signed.mean(),
            "median_signed_error_km": signed.median(),
            "underprediction_pct":
                (signed < 0).mean() * 100,
            "nearest_training_event_median_km":
                group["nearest_training_event_km"].median(),
            "nearest_deep_training_median_km":
                group["nearest_deep_training_km"].median(),
            "deep_training_count_250km_median":
                group["deep_training_events_within_250km"].median(),
            "no_deep_support_250km_pct":
                (
                    group["deep_training_events_within_250km"] == 0
                ).mean() * 100,
        })

    return pd.DataFrame(rows)


def assign_distance_band(df):
    result = df.copy()

    result["nearest_deep_distance_band"] = pd.cut(
        result["nearest_deep_training_km"],
        bins=[
            0, 50, 100, 150, 250, 500, 1000, np.inf
        ],
        labels=[
            "0-50 km",
            "50-100 km",
            "100-150 km",
            "150-250 km",
            "250-500 km",
            "500-1000 km",
            ">1000 km",
        ],
        include_lowest=True,
    )

    return result


def save_csv(df, filename):
    path = OUTPUT_DIR / filename
    df.to_csv(path, index=False)

    print(f"Saved: {path.relative_to(ROOT)}")


# ============================================================
# 2. FOLD-SPECIFIC GEOGRAPHIC SUPPORT
# ============================================================

def calculate_fold_support(
    validation_events,
    training_events,
):
    result = validation_events.copy()

    result["nearest_training_event_km"] = np.nan
    result["nearest_deep_training_km"] = np.nan
    result["deep_training_events_within_250km"] = 0

    if training_events.empty:
        raise ValueError(
            "Training fold is empty."
        )

    train_coordinates = to_radians(
        training_events["latitude"],
        training_events["longitude"],
    )

    validation_coordinates = to_radians(
        result["latitude"],
        result["longitude"],
    )

    all_tree = BallTree(
        train_coordinates,
        metric="haversine",
    )

    deep_training = training_events[
        training_events["depth_km"] > DEEP_THRESHOLD_KM
    ].copy()

    deep_tree = None

    if not deep_training.empty:
        deep_coordinates = to_radians(
            deep_training["latitude"],
            deep_training["longitude"],
        )

        deep_tree = BallTree(
            deep_coordinates,
            metric="haversine",
        )

    query_count = len(result)

    nearest_all = np.full(query_count, np.nan)
    nearest_deep = np.full(query_count, np.nan)
    deep_count = np.zeros(query_count, dtype=int)

    radius_radians = (
        SUPPORT_RADIUS_KM / EARTH_RADIUS_KM
    )

    for start in range(
        0,
        query_count,
        QUERY_CHUNK_SIZE,
    ):

        end = min(
            start + QUERY_CHUNK_SIZE,
            query_count,
        )

        query_coordinates = (
            validation_coordinates[start:end]
        )

        distances, _ = all_tree.query(
            query_coordinates,
            k=1,
        )

        nearest_all[start:end] = (
            distances[:, 0] * EARTH_RADIUS_KM
        )

        if deep_tree is not None:

            deep_distances, _ = deep_tree.query(
                query_coordinates,
                k=1,
            )

            nearest_deep[start:end] = (
                deep_distances[:, 0] * EARTH_RADIUS_KM
            )

            counts = deep_tree.query_radius(
                query_coordinates,
                r=radius_radians,
                count_only=True,
            )

            deep_count[start:end] = counts

    result["nearest_training_event_km"] = nearest_all
    result["nearest_deep_training_km"] = nearest_deep

    result["deep_training_events_within_250km"] = (
        deep_count
    )

    return result


# ============================================================
# 3. MAIN
# ============================================================

def main():

    print("=" * 85)
    print("TREMORLENS ML - DEEP SPATIAL OOF ERROR BY CELL")
    print("=" * 85)

    print("Models trained: NO")
    print("Hyperparameter tuning: NO")
    print("Final test accessed: NO")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # [1] LOAD DATA
    # --------------------------------------------------------

    print("\n[1] Loading development data and OOF predictions...")

    if not DEV_PATH.exists():
        raise FileNotFoundError(DEV_PATH)

    if not OOF_PATH.exists():
        raise FileNotFoundError(OOF_PATH)

    dev = pd.read_csv(DEV_PATH)
    oof = pd.read_csv(OOF_PATH)

    print(f"Development records: {len(dev):,}")
    print(f"OOF records: {len(oof):,}")

    require_columns(
        dev,
        [
            "event_id",
            "latitude",
            "longitude",
            "depth_km",
        ],
        "Development dataset",
    )

    require_columns(
        oof,
        [
            "event_id",
            "latitude",
            "longitude",
            "spatial_cell",
            "fold",
            "actual_depth_km",
            "predicted_depth_km",
        ],
        "OOF predictions",
    )

    if dev["event_id"].isna().any():
        raise ValueError(
            "Development dataset contains missing event IDs."
        )

    if oof["event_id"].isna().any():
        raise ValueError(
            "OOF predictions contain missing event IDs."
        )

    if dev["event_id"].duplicated().any():
        raise ValueError(
            "Development dataset contains duplicate event IDs."
        )

    if oof["event_id"].duplicated().any():
        raise ValueError(
            "OOF predictions contain duplicate event IDs."
        )

    dev["event_id"] = dev["event_id"].astype(str)
    oof["event_id"] = oof["event_id"].astype(str)

    numeric_dev = [
        "latitude",
        "longitude",
        "depth_km",
    ]

    numeric_oof = [
        "latitude",
        "longitude",
        "actual_depth_km",
        "predicted_depth_km",
        "fold",
    ]

    for column in numeric_dev:
        dev[column] = pd.to_numeric(
            dev[column],
            errors="coerce",
        )

    for column in numeric_oof:
        oof[column] = pd.to_numeric(
            oof[column],
            errors="coerce",
        )

    require_finite(
        dev,
        numeric_dev,
        "Development dataset",
    )

    require_finite(
        oof,
        numeric_oof,
        "OOF predictions",
    )

    if (
        (dev["latitude"] < -90).any()
        or (dev["latitude"] > 90).any()
        or (dev["longitude"] < -180).any()
        or (dev["longitude"] > 180).any()
    ):
        raise ValueError(
            "Development coordinates are outside valid ranges."
        )

    if (
        (oof["latitude"] < -90).any()
        or (oof["latitude"] > 90).any()
        or (oof["longitude"] < -180).any()
        or (oof["longitude"] > 180).any()
    ):
        raise ValueError(
            "OOF coordinates are outside valid ranges."
        )

    if not np.equal(
        oof["fold"],
        np.floor(oof["fold"]),
    ).all():
        raise ValueError(
            "OOF fold values must be integers."
        )

    oof["fold"] = oof["fold"].astype(int)

    if (oof["fold"] <= 0).any():
        raise ValueError(
            "OOF fold labels must be positive."
        )

    if len(dev) != 121048:
        raise ValueError(
            f"Unexpected development row count: {len(dev):,}"
        )

    if len(oof) != len(dev):
        raise ValueError(
            "OOF row count does not match development row count."
        )

    # --------------------------------------------------------
    # [2] VERIFY EVENT ALIGNMENT
    # --------------------------------------------------------

    print("\n[2] Checking event alignment...")

    dev_ids = set(dev["event_id"])
    oof_ids = set(oof["event_id"])

    if dev_ids != oof_ids:
        raise ValueError(
            "Development and OOF event IDs do not match."
        )

    print("Event IDs match exactly.")

    # --------------------------------------------------------
    # [3] VALIDATE SPATIAL CELLS
    # --------------------------------------------------------

    print("\n[3] Validating geographic cell assignments...")

    if oof["spatial_cell"].isna().any():
        raise ValueError(
            "OOF spatial_cell contains missing values."
        )

    oof["spatial_cell"] = (
        oof["spatial_cell"].astype(str)
    )

    regenerated_cells = make_spatial_cell(
        oof["latitude"],
        oof["longitude"],
    )

    mismatch_count = int(
        (
            regenerated_cells
            != oof["spatial_cell"].to_numpy()
        ).sum()
    )

    if mismatch_count:
        raise ValueError(
            f"Spatial cell mismatch count: {mismatch_count}"
        )

    cell_fold_counts = (
        oof.groupby("spatial_cell")["fold"].nunique()
    )

    if (cell_fold_counts > 1).any():
        raise ValueError(
            "A geographic cell appears in multiple folds."
        )

    cell_to_fold = (
        oof[["spatial_cell", "fold"]]
        .drop_duplicates()
        .set_index("spatial_cell")["fold"]
        .to_dict()
    )

    print(f"Geographic cells: {len(cell_to_fold):,}")
    print(f"Cell mismatches: {mismatch_count:,}")
    print(f"Validation folds: {sorted(oof['fold'].unique())}")

    # --------------------------------------------------------
    # [4] MAP DEVELOPMENT CELLS TO FOLDS
    # --------------------------------------------------------

    print("\n[4] Mapping development records to folds...")

    dev["spatial_cell"] = make_spatial_cell(
        dev["latitude"],
        dev["longitude"],
    )

    dev["cell_fold"] = dev["spatial_cell"].map(
        cell_to_fold
    )

    if dev["cell_fold"].isna().any():
        raise ValueError(
            "Some development cells have no fold mapping."
        )

    dev["cell_fold"] = dev["cell_fold"].astype(int)

    if set(dev["spatial_cell"]) != set(oof["spatial_cell"]):
        raise ValueError(
            "Development and OOF geographic cells do not match."
        )

    # --------------------------------------------------------
    # [5] PREPARE DEEP OOF EVENTS
    # --------------------------------------------------------

    print("\n[5] Preparing deep OOF events...")

    if (
        not np.allclose(
            oof["actual_depth_km"],
            dev.set_index("event_id")
            .loc[oof["event_id"], "depth_km"]
            .to_numpy(),
        )
    ):
        raise ValueError(
            "OOF actual depths do not match development targets."
        )

    oof["signed_error_km"] = (
        oof["predicted_depth_km"]
        - oof["actual_depth_km"]
    )

    oof["absolute_error_km"] = (
        oof["signed_error_km"].abs()
    )

    deep_oof = oof[
        oof["actual_depth_km"] > DEEP_THRESHOLD_KM
    ].copy()

    print(f"Deep OOF events: {len(deep_oof):,}")

    if deep_oof.empty:
        raise ValueError(
            "No deep OOF events found."
        )

    # --------------------------------------------------------
    # [6] CALCULATE FOLD-SPECIFIC SUPPORT
    # --------------------------------------------------------

    print("\n[6] Calculating geographic training support...")

    support_results = []

    folds = sorted(oof["fold"].unique())

    for fold in folds:

        print(f"\nProcessing fold {fold}...")

        train_fold = dev[
            dev["cell_fold"] != fold
        ].copy()

        validation_fold = deep_oof[
            deep_oof["fold"] == fold
        ].copy()

        print(
            f"Training records: {len(train_fold):,}"
        )

        print(
            f"Deep training records: "
            f"{(train_fold['depth_km'] > DEEP_THRESHOLD_KM).sum():,}"
        )

        print(
            f"Deep validation records: {len(validation_fold):,}"
        )

        if validation_fold.empty:
            continue

        fold_result = calculate_fold_support(
            validation_fold,
            train_fold,
        )

        fold_result["training_fold_excluded"] = fold

        support_results.append(fold_result)

    if not support_results:
        raise ValueError(
            "No fold-specific support results generated."
        )

    deep_details = pd.concat(
        support_results,
        ignore_index=True,
    )

    if (
        deep_details["event_id"].duplicated().any()
        or set(deep_details["event_id"]) != set(deep_oof["event_id"])
    ):
        raise ValueError(
            "Fold-specific support results do not cover "
            "every deep OOF event exactly once."
        )

    # --------------------------------------------------------
    # [7] SAVE EVENT-LEVEL DETAILS
    # --------------------------------------------------------

    print("\n[7] Saving event-level support details...")

    save_csv(
        deep_details,
        "deep_event_support_details.csv",
    )

    # --------------------------------------------------------
    # [8] ERROR BY GEOGRAPHIC CELL
    # --------------------------------------------------------

    print("\n[8] Error by geographic cell...")

    error_by_cell = summarize_errors(
        deep_details,
        "spatial_cell",
    )

    error_by_cell = error_by_cell.sort_values(
        ["MAE_km", "records"],
        ascending=[False, False],
    )

    save_csv(
        error_by_cell,
        "error_by_geographic_cell.csv",
    )

    print(
        error_by_cell.head(20).to_string(index=False)
    )

    # --------------------------------------------------------
    # [9] ERROR BY ACTUAL DEPTH BAND
    # --------------------------------------------------------

    print("\n[9] Error by actual depth band...")

    deep_details["actual_depth_band"] = pd.cut(
        deep_details["actual_depth_km"],
        bins=[
            300, 400, 500, 550, 600, 650, 700, np.inf
        ],
        labels=[
            "300-400 km",
            "400-500 km",
            "500-550 km",
            "550-600 km",
            "600-650 km",
            "650-700 km",
            ">700 km",
        ],
    )

    error_by_depth = summarize_errors(
        deep_details,
        "actual_depth_band",
    )

    save_csv(
        error_by_depth,
        "error_by_actual_depth_band.csv",
    )

    print(error_by_depth.to_string(index=False))

    # --------------------------------------------------------
    # [10] ERROR BY NEAREST DEEP TRAINING DISTANCE
    # --------------------------------------------------------

    print("\n[10] Error by nearest deep training distance...")

    distance_details = assign_distance_band(
        deep_details
    )

    error_by_distance = summarize_errors(
        distance_details,
        "nearest_deep_distance_band",
    )

    save_csv(
        error_by_distance,
        "error_by_nearest_deep_training_distance.csv",
    )

    print(error_by_distance.to_string(index=False))

    # --------------------------------------------------------
    # [11] ERROR BY LOCAL DEEP SUPPORT
    # --------------------------------------------------------

    print("\n[11] Error by local deep support...")

    deep_details["local_deep_support"] = np.where(
        deep_details["deep_training_events_within_250km"] > 0,
        "Deep support available within 250 km",
        "No deep support within 250 km",
    )

    error_by_support = summarize_errors(
        deep_details,
        "local_deep_support",
    )

    save_csv(
        error_by_support,
        "error_by_local_deep_support.csv",
    )

    print(error_by_support.to_string(index=False))

    # --------------------------------------------------------
    # [12] ERROR BY LOCAL DEEP TRAINING COUNT
    # --------------------------------------------------------

    print("\n[12] Error by local deep training count...")

    deep_details["local_deep_count_band"] = pd.cut(
        deep_details["deep_training_events_within_250km"],
        bins=[
            -1, 0, 10, 50, 100, 250, 500, np.inf
        ],
        labels=[
            "0",
            "1-10",
            "11-50",
            "51-100",
            "101-250",
            "251-500",
            ">500",
        ],
    )

    error_by_count = summarize_errors(
        deep_details,
        "local_deep_count_band",
    )

    save_csv(
        error_by_count,
        "error_by_local_deep_training_count.csv",
    )

    print(error_by_count.to_string(index=False))

    # --------------------------------------------------------
    # [13] FOLD SUMMARY
    # --------------------------------------------------------

    print("\n[13] Creating fold summary...")

    fold_summary = (
        deep_details.groupby("fold")
        .agg(
            deep_validation_records=("event_id", "size"),
            actual_median_km=("actual_depth_km", "median"),
            predicted_median_km=("predicted_depth_km", "median"),
            MAE_km=("absolute_error_km", "mean"),
            mean_signed_error_km=("signed_error_km", "mean"),
            underprediction_pct=(
                "signed_error_km",
                lambda values: (values < 0).mean() * 100,
            ),
            nearest_deep_training_median_km=(
                "nearest_deep_training_km",
                "median",
            ),
            deep_training_count_250km_median=(
                "deep_training_events_within_250km",
                "median",
            ),
        )
        .reset_index()
    )

    save_csv(
        fold_summary,
        "deep_error_by_validation_fold.csv",
    )

    print(fold_summary.to_string(index=False))

    # --------------------------------------------------------
    # [14] MANIFEST
    # --------------------------------------------------------

    print("\n[14] Creating investigation manifest...")

    total_deep = len(deep_details)

    no_support = int(
        (
            deep_details["deep_training_events_within_250km"]
            == 0
        ).sum()
    )

    overall_summary = {
        "development_records": int(len(dev)),
        "spatial_oof_records": int(len(oof)),
        "validation_folds": [
            int(fold) for fold in folds
        ],
        "geographic_cells": int(len(cell_to_fold)),
        "deep_threshold_km": DEEP_THRESHOLD_KM,
        "deep_oof_records": int(total_deep),
        "deep_oof_MAE_km": float(
            deep_details["absolute_error_km"].mean()
        ),
        "deep_oof_median_absolute_error_km": float(
            deep_details["absolute_error_km"].median()
        ),
        "deep_oof_mean_signed_error_km": float(
            deep_details["signed_error_km"].mean()
        ),
        "deep_oof_underprediction_percentage": float(
            (deep_details["signed_error_km"] < 0).mean() * 100
        ),
        "support_radius_km": SUPPORT_RADIUS_KM,
        "events_without_local_deep_support": no_support,
        "percentage_without_local_deep_support": float(
            no_support / total_deep * 100
        ),
        "models_trained": False,
        "hyperparameter_tuning_performed": False,
        "final_test_accessed": False,
        "predictions_source": str(
            OOF_PATH.relative_to(ROOT)
        ),
        "development_source": str(
            DEV_PATH.relative_to(ROOT)
        ),
        "cell_definition": (
            "floor(latitude / 5) + 18; "
            "floor(longitude / 5) + 36"
        ),
        "fold_specific_training_support": True,
    }

    manifest_path = (
        OUTPUT_DIR / "investigation_manifest.json"
    )

    with open(
        manifest_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            overall_summary,
            file,
            indent=4,
        )

    print(f"Saved: {manifest_path.relative_to(ROOT)}")

    # --------------------------------------------------------
    # [15] FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 85)
    print("DEEP SPATIAL OOF INVESTIGATION COMPLETED")
    print("=" * 85)

    print(f"Development records: {len(dev):,}")
    print(f"Spatial OOF records: {len(oof):,}")
    print(f"Geographic cells: {len(cell_to_fold):,}")
    print(f"Deep OOF events: {total_deep:,}")

    print(
        f"Deep-event spatial OOF MAE: "
        f"{overall_summary['deep_oof_MAE_km']:.3f} km"
    )

    print(
        f"Deep-event underprediction: "
        f"{overall_summary['deep_oof_underprediction_percentage']:.2f}%"
    )

    print(
        f"No deep support within 250 km: "
        f"{no_support:,} "
        f"({overall_summary['percentage_without_local_deep_support']:.2f}%)"
    )

    print("\nModels trained: NO")
    print("Hyperparameter tuning: NO")
    print("Final test accessed: NO")
    print("Original data modified: NO")
    print("Existing OOF predictions modified: NO")

    print("=" * 85)


if __name__ == "__main__":
    main()

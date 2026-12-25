
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree


ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEV_FILE = (
    ROOT / "data/processed/temporal_split/development.csv"
)

OOF_FILE = (
    ROOT
    / "reports/spatial_validation/"
    / "experiment_A_random_forest_spatial_oof_predictions.csv"
)

OUTPUT_DIR = (
    ROOT / "reports/deep_spatial_generalization"
)

DEEP_THRESHOLD_KM = 300.0
MIN_CELL_RECORDS = 10

EARTH_RADIUS_KM = 6371.0088
RADII_KM = [100, 250, 500, 1000]


def require_file(path, label):
    if not path.exists():
        raise FileNotFoundError(
            f"{label} not found: {path}"
        )


def require_columns(df, columns, label):
    missing = [
        column
        for column in columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{label} is missing columns: {missing}"
        )


def find_prediction_column(df):
    candidates = [
        "predicted_depth_km",
        "predicted",
        "prediction",
        "y_pred",
        "predicted_depth",
        "prediction_km",
    ]

    for column in candidates:
        if column in df.columns:
            return column

    raise ValueError(
        "Prediction column not found. "
        f"Available columns: {list(df.columns)}"
    )


def validate_event_ids(dev, oof):
    if dev["event_id"].isna().any():
        raise ValueError(
            "Development data contains missing event IDs."
        )

    if oof["event_id"].isna().any():
        raise ValueError(
            "OOF predictions contain missing event IDs."
        )

    if dev["event_id"].duplicated().any():
        raise ValueError(
            "Duplicate development event IDs."
        )

    if oof["event_id"].duplicated().any():
        raise ValueError(
            "Duplicate OOF event IDs."
        )

    dev_ids = set(dev["event_id"])
    oof_ids = set(oof["event_id"])

    if dev_ids != oof_ids:
        missing_oof = len(dev_ids - oof_ids)
        extra_oof = len(oof_ids - dev_ids)

        raise ValueError(
            "Development and OOF event IDs do not match. "
            f"Missing OOF IDs: {missing_oof}; "
            f"Extra OOF IDs: {extra_oof}."
        )


def validate_numeric_data(df, columns):
    for column in columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

        values = df[column].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                f"{column} contains missing or non-finite values."
            )


def validate_spatial_cells(df):
    expected_lat_bin = (
        np.floor(df["latitude"] / 5).astype(int) + 18
    )

    expected_lon_bin = (
        np.floor(df["longitude"] / 5).astype(int) + 36
    )

    expected_lat_bin = expected_lat_bin.clip(0, 35)
    expected_lon_bin = expected_lon_bin.clip(0, 71)

    expected_cells = (
        expected_lat_bin.map(lambda x: f"{x:02d}")
        + "_"
        + expected_lon_bin.map(lambda x: f"{x:02d}")
    )

    actual_cells = df["spatial_cell"].astype(str)

    mismatches = (
        expected_cells.to_numpy()
        != actual_cells.to_numpy()
    )

    if mismatches.any():
        raise ValueError(
            "Spatial cell validation failed. "
            f"Mismatched records: {int(mismatches.sum())}"
        )


def haversine_coordinates(df):
    return np.radians(
        df[["latitude", "longitude"]].to_numpy(
            dtype=float
        )
    )


def calculate_metrics(frame):
    if frame.empty:
        raise ValueError(
            "Cannot calculate metrics for an empty dataset."
        )

    actual = frame["actual_depth_km"].to_numpy(
        dtype=float
    )

    predicted = frame["predicted_depth_km"].to_numpy(
        dtype=float
    )

    errors = np.abs(actual - predicted)
    signed = predicted - actual

    return {
        "records": len(frame),
        "actual_median_km": np.median(actual),
        "actual_mean_km": np.mean(actual),
        "actual_p90_km": np.percentile(actual, 90),
        "predicted_median_km": np.median(predicted),
        "predicted_mean_km": np.mean(predicted),
        "predicted_std_km": np.std(predicted),
        "actual_std_km": np.std(actual),
        "MAE_km": np.mean(errors),
        "MedAE_km": np.median(errors),
        "P90_absolute_error_km": np.percentile(
            errors, 90
        ),
        "within_20km_pct": np.mean(errors <= 20) * 100,
        "mean_signed_error_km": np.mean(signed),
        "prediction_actual_mean_gap_km": (
            np.mean(predicted) - np.mean(actual)
        ),
    }


def main():
    print("=" * 95)
    print("TREMORLENS ML - DEEP SPATIAL GENERALIZATION ANALYSIS")
    print("=" * 95)

    print("Existing spatial OOF predictions only.")
    print("No models will be trained.")
    print("No hyperparameter tuning.")
    print("Final test dataset will NOT be accessed.")

    # ----------------------------------------------------------
    # 1. Validate input files
    # ----------------------------------------------------------

    print("\n[1] Checking input files...")

    require_file(DEV_FILE, "Development dataset")
    require_file(OOF_FILE, "Spatial OOF predictions")

    dev = pd.read_csv(DEV_FILE)
    oof = pd.read_csv(OOF_FILE)

    if dev.empty or oof.empty:
        raise ValueError(
            "Development data or OOF predictions are empty."
        )

    require_columns(
        dev,
        [
            "event_id",
            "latitude",
            "longitude",
            "depth_km",
        ],
        "Development data",
    )

    require_columns(
        oof,
        [
            "event_id",
            "fold",
            "spatial_cell",
        ],
        "OOF predictions",
    )

    prediction_column = find_prediction_column(oof)

    validate_event_ids(dev, oof)

    print("Development records:", len(dev))
    print("OOF records:", len(oof))
    print("Prediction column:", prediction_column)
    print("Event IDs match exactly: YES")

    # ----------------------------------------------------------
    # 2. Merge and validate records
    # ----------------------------------------------------------

    print("\n[2] Merging and validating records...")

    data = dev.merge(
        oof[
            [
                "event_id",
                "fold",
                "spatial_cell",
                prediction_column,
            ]
        ],
        on="event_id",
        how="inner",
        validate="one_to_one",
    )

    if len(data) != len(dev) or len(data) != len(oof):
        raise ValueError(
            "Unexpected record count after merging."
        )

    data = data.rename(
        columns={
            prediction_column: "predicted_depth_km"
        }
    )

    validate_numeric_data(
        data,
        [
            "latitude",
            "longitude",
            "depth_km",
            "predicted_depth_km",
            "fold",
        ],
    )

    if (
        (data["latitude"] < -90)
        | (data["latitude"] > 90)
    ).any():
        raise ValueError(
            "Invalid latitude values."
        )

    if (
        (data["longitude"] < -180)
        | (data["longitude"] > 180)
    ).any():
        raise ValueError(
            "Invalid longitude values."
        )

    if (
        (data["fold"] < 1)
        | (data["fold"] % 1 != 0)
    ).any():
        raise ValueError(
            "Fold values must be positive whole numbers."
        )

    data["fold"] = data["fold"].astype(int)

    if data["fold"].nunique() < 2:
        raise ValueError(
            "At least two spatial folds are required."
        )

    if data["spatial_cell"].isna().any():
        raise ValueError(
            "Missing spatial cell values."
        )

    data["spatial_cell"] = (
        data["spatial_cell"].astype(str).str.strip()
    )

    if (data["spatial_cell"] == "").any():
        raise ValueError(
            "Empty spatial cell values."
        )

    validate_spatial_cells(data)

    data = data.rename(
        columns={
            "depth_km": "actual_depth_km"
        }
    )

    data["is_deep"] = (
        data["actual_depth_km"] > DEEP_THRESHOLD_KM
    )

    data["abs_error_km"] = (
        data["actual_depth_km"]
        - data["predicted_depth_km"]
    ).abs()

    data["signed_error_km"] = (
        data["predicted_depth_km"]
        - data["actual_depth_km"]
    )

    deep = data[data["is_deep"]].copy()

    if deep.empty:
        raise ValueError(
            "No deep events found above the configured threshold."
        )

    print("Merged records:", len(data))
    print("Deep events:", len(deep))
    print("Spatial folds:", sorted(data["fold"].unique()))
    print("Spatial cell validation: PASSED")

    # ----------------------------------------------------------
    # 3. Overall deep-event metrics
    # ----------------------------------------------------------

    print("\n[3] Overall deep-event performance...")

    overall = calculate_metrics(deep)

    print(pd.Series(overall).to_string())

    # ----------------------------------------------------------
    # 4. Per-cell performance
    # ----------------------------------------------------------

    print("\n[4] Calculating deep-event performance per cell...")

    cell_rows = []

    for (fold, cell), frame in deep.groupby(
        ["fold", "spatial_cell"],
        sort=False,
    ):
        row = {
            "fold": int(fold),
            "spatial_cell": cell,
            "latitude_median": frame["latitude"].median(),
            "longitude_median": frame["longitude"].median(),
            "latitude_min": frame["latitude"].min(),
            "latitude_max": frame["latitude"].max(),
            "longitude_min": frame["longitude"].min(),
            "longitude_max": frame["longitude"].max(),
        }

        row.update(calculate_metrics(frame))
        cell_rows.append(row)

    cell_df = pd.DataFrame(cell_rows)

    cell_df["minimum_sample_threshold_met"] = (
        cell_df["records"] >= MIN_CELL_RECORDS
    )

    eligible_cells = cell_df[
        cell_df["minimum_sample_threshold_met"]
    ].copy()

    eligible_cells = eligible_cells.sort_values(
        "MAE_km",
        ascending=False,
    )

    print("Deep-event cells:", len(cell_df))

    print(
        "Cells with at least",
        MIN_CELL_RECORDS,
        "deep events:",
        len(eligible_cells),
    )

    print("\nTop 20 cells by deep-event MAE:")

    display_columns = [
        "fold",
        "spatial_cell",
        "records",
        "actual_median_km",
        "predicted_median_km",
        "MAE_km",
        "mean_signed_error_km",
        "predicted_std_km",
        "actual_std_km",
    ]

    print(
        eligible_cells.head(20)[
            display_columns
        ].to_string(index=False)
    )

    print("\nBottom 20 cells by deep-event MAE:")

    print(
        eligible_cells.tail(20)[
            display_columns
        ]
        .sort_values("MAE_km")
        .to_string(index=False)
    )

    # ----------------------------------------------------------
    # 5. Fold-specific training support
    # ----------------------------------------------------------

    print("\n[5] Measuring geographic support from training data...")

    support_rows = []

    for fold in sorted(data["fold"].unique()):

        validation = deep[
            deep["fold"] == fold
        ].copy()

        training = data[
            data["fold"] != fold
        ].copy()

        training_deep = training[
            training["is_deep"]
        ].copy()

        if validation.empty:
            continue

        if training.empty or training_deep.empty:
            raise ValueError(
                f"No training or deep training records for fold {fold}."
            )

        validation_coords = haversine_coordinates(
            validation
        )

        training_coords = haversine_coordinates(
            training
        )

        deep_training_coords = haversine_coordinates(
            training_deep
        )

        all_tree = BallTree(
            training_coords,
            metric="haversine",
        )

        deep_tree = BallTree(
            deep_training_coords,
            metric="haversine",
        )

        nearest_all, _ = all_tree.query(
            validation_coords,
            k=1,
        )

        nearest_deep, _ = deep_tree.query(
            validation_coords,
            k=1,
        )

        nearest_all_km = (
            nearest_all[:, 0] * EARTH_RADIUS_KM
        )

        nearest_deep_km = (
            nearest_deep[:, 0] * EARTH_RADIUS_KM
        )

        support = validation[
            [
                "event_id",
                "spatial_cell",
                "actual_depth_km",
                "predicted_depth_km",
                "abs_error_km",
                "signed_error_km",
            ]
        ].copy()

        support["fold"] = fold

        support["nearest_any_training_km"] = (
            nearest_all_km
        )

        support["nearest_deep_training_km"] = (
            nearest_deep_km
        )

        for radius in RADII_KM:

            radius_radians = (
                radius / EARTH_RADIUS_KM
            )

            counts = deep_tree.query_radius(
                validation_coords,
                r=radius_radians,
                count_only=True,
            )

            support[
                f"deep_training_count_{radius}km"
            ] = counts

        support_rows.append(support)

        print(
            f"Fold {fold}: "
            f"deep validation={len(validation)}, "
            f"deep training={len(training_deep)}"
        )

    if not support_rows:
        raise ValueError(
            "No geographic support records were generated."
        )

    support_df = pd.concat(
        support_rows,
        ignore_index=True,
    )

    if (
        support_df["event_id"].duplicated().any()
        or len(support_df) != len(deep)
    ):
        raise ValueError(
            "Geographic support records do not match deep OOF events."
        )

    # ----------------------------------------------------------
    # 6. Summarize support by cell
    # ----------------------------------------------------------

    print("\n[6] Summarizing training support by deep-event cell...")

    support_summary_rows = []

    for (fold, cell), frame in support_df.groupby(
        ["fold", "spatial_cell"],
        sort=False,
    ):
        row = {
            "fold": int(fold),
            "spatial_cell": cell,
            "records": len(frame),
            "nearest_any_training_median_km": (
                frame["nearest_any_training_km"].median()
            ),
            "nearest_deep_training_median_km": (
                frame["nearest_deep_training_km"].median()
            ),
            "nearest_deep_training_p90_km": (
                frame["nearest_deep_training_km"].quantile(0.90)
            ),
        }

        for radius in RADII_KM:

            column = f"deep_training_count_{radius}km"

            row[
                f"events_with_deep_support_{radius}km"
            ] = int(
                (frame[column] > 0).sum()
            )

            row[
                f"events_without_deep_support_{radius}km"
            ] = int(
                (frame[column] == 0).sum()
            )

            row[
                f"median_deep_training_count_{radius}km"
            ] = frame[column].median()

        support_summary_rows.append(row)

    support_summary_df = pd.DataFrame(
        support_summary_rows
    )

    # ----------------------------------------------------------
    # 7. Combine performance and support
    # ----------------------------------------------------------

    print("\n[7] Combining error and geographic support...")

    combined = cell_df.merge(
        support_summary_df,
        on=["fold", "spatial_cell", "records"],
        how="left",
        validate="one_to_one",
    )

    if combined["nearest_deep_training_median_km"].isna().any():
        raise ValueError(
            "Some deep-event cells have no matching support summary."
        )

    combined_eligible = combined[
        combined["records"] >= MIN_CELL_RECORDS
    ].copy()

    # ----------------------------------------------------------
    # 8. Compare high-error and low-error cells
    # ----------------------------------------------------------

    print("\n[8] Comparing high-error and low-error cells...")

    if len(combined_eligible) >= 4:

        combined_eligible["error_group"] = pd.qcut(
            combined_eligible["MAE_km"].rank(
                method="first"
            ),
            q=4,
            labels=[
                "Lowest error quartile",
                "Lower-middle error quartile",
                "Upper-middle error quartile",
                "Highest error quartile",
            ],
        )

        comparison = (
            combined_eligible.groupby(
                "error_group",
                observed=False,
            )
            .agg(
                cells=("spatial_cell", "count"),
                deep_events=("records", "sum"),
                median_MAE_km=("MAE_km", "median"),
                median_actual_depth_km=(
                    "actual_median_km",
                    "median",
                ),
                median_predicted_depth_km=(
                    "predicted_median_km",
                    "median",
                ),
                median_nearest_deep_training_km=(
                    "nearest_deep_training_median_km",
                    "median",
                ),
                median_deep_support_100km=(
                    "events_with_deep_support_100km",
                    "median",
                ),
                median_deep_support_250km=(
                    "events_with_deep_support_250km",
                    "median",
                ),
                median_deep_support_500km=(
                    "events_with_deep_support_500km",
                    "median",
                ),
            )
            .reset_index()
        )

        print(comparison.to_string(index=False))

    else:
        comparison = pd.DataFrame()

        print(
            "Not enough eligible cells for quartile comparison."
        )

    # ----------------------------------------------------------
    # 9. Save outputs
    # ----------------------------------------------------------

    print("\n[9] Saving analysis outputs...")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    outputs = {
        "deep_cell_performance.csv": cell_df,
        "deep_cell_training_support.csv": support_summary_df,
        "deep_cell_performance_and_support.csv": combined,
        "deep_event_training_support_records.csv": support_df,
        "deep_cell_error_quartile_comparison.csv": comparison,
    }

    for filename, frame in outputs.items():

        frame.to_csv(
            OUTPUT_DIR / filename,
            index=False,
        )

    manifest = {
        "analysis": "Deep spatial generalization",
        "development_records": int(len(data)),
        "deep_event_records": int(len(deep)),
        "deep_threshold_km": DEEP_THRESHOLD_KM,
        "minimum_cell_sample_size": MIN_CELL_RECORDS,
        "radii_km": RADII_KM,
        "spatial_folds": [
            int(x)
            for x in sorted(data["fold"].unique())
        ],
        "prediction_column": prediction_column,
        "event_ids_match_exactly": True,
        "spatial_cell_validation_passed": True,
        "support_records_match_deep_events": True,
        "models_trained": False,
        "hyperparameter_tuning": False,
        "final_test_accessed": False,
        "original_datasets_modified": False,
        "new_output_reports_created": True,
        "outputs": list(outputs.keys()),
        "method_note": (
            "For each validation fold, geographic training support "
            "is measured using development records assigned to "
            "the other spatial folds. Distances use haversine "
            "geometry and Earth radius 6371.0088 km. Deep events "
            "are defined as actual catalogue depths above 300 km. "
            "Cell-level results with fewer than 10 deep events "
            "should not be used for strong comparisons. "
            "These are descriptive spatial OOF results, not "
            "final temporal test performance or causal evidence."
        ),
    }

    with open(
        OUTPUT_DIR / "investigation_manifest.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4,
        )

    print("\n" + "=" * 95)
    print("DEEP SPATIAL GENERALIZATION ANALYSIS COMPLETED")
    print("=" * 95)

    print("Output directory:", OUTPUT_DIR)
    print("Models trained: NO")
    print("Hyperparameter tuning: NO")
    print("Final test accessed: NO")
    print("Original datasets modified: NO")
    print("New output reports created: YES")


if __name__ == "__main__":
    main()

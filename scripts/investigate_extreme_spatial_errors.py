
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


# ============================================================
# TREMORLENS ML - EXTREME SPATIAL ERROR INVESTIGATION
# Existing unbuffered Random Forest OOF predictions only.
# Development dataset used for feature investigation.
# No model training and no final-test access.
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

PREDICTIONS_FILE = (
    ROOT / "reports/spatial_validation/"
    "experiment_A_random_forest_spatial_oof_predictions.csv"
)

DEVELOPMENT_FILE = (
    ROOT / "data/processed/temporal_split/development.csv"
)

OUTPUT_DIR = (
    ROOT / "reports/extreme_spatial_error_investigation"
)

TARGET_CELL = "14_00"
DEEP_DEPTH_THRESHOLD = 300
HIGH_ERROR_THRESHOLD = 100
TOP_N = 200
MIN_GROUP_SIZE = 30

REQUIRED_PREDICTION_COLUMNS = [
    "event_id",
    "fold",
    "actual_depth_km",
    "predicted_depth_km",
    "absolute_error_km",
    "spatial_cell",
]

REQUIRED_DEVELOPMENT_COLUMNS = [
    "event_id",
    "depth_km",
]


# ------------------------------------------------------------
# 1. Helper functions
# ------------------------------------------------------------

def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def require_columns(df, columns, label):
    missing = [
        column for column in columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{label} is missing required columns: {missing}"
        )


def metrics(group):

    valid = group[
        [
            "absolute_error_km",
            "signed_error_km",
        ]
    ].dropna()

    if valid.empty:
        return {
            "records": 0,
            "mae_km": np.nan,
            "median_ae_km": np.nan,
            "within_20km_pct": np.nan,
            "p90_error_km": np.nan,
            "maximum_error_km": np.nan,
            "mean_signed_error_km": np.nan,
        }

    errors = valid["absolute_error_km"]
    signed = valid["signed_error_km"]

    return {
        "records": len(valid),
        "mae_km": errors.mean(),
        "median_ae_km": errors.median(),
        "within_20km_pct": (errors <= 20).mean() * 100,
        "p90_error_km": errors.quantile(0.90),
        "maximum_error_km": errors.max(),
        "mean_signed_error_km": signed.mean(),
    }


def grouped_analysis(
    df,
    column,
    min_size=MIN_GROUP_SIZE,
):

    if column not in df.columns:
        return pd.DataFrame()

    rows = []

    for value, group in df.groupby(
        column,
        dropna=False,
    ):

        if len(group) < min_size:
            continue

        row = {"group": str(value)}
        row.update(metrics(group))
        rows.append(row)

    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(rows).sort_values(
        "mae_km",
        ascending=False,
    )


def print_section(title, df, rows=20):

    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)

    if df.empty:
        print("No results available.")
    else:
        print(
            df.head(rows)
            .round(4)
            .to_string(index=False)
        )


def numeric_summary(df, columns):

    available = [
        column for column in columns
        if column in df.columns
    ]

    if not available:
        return pd.DataFrame()

    return df[available].apply(
        pd.to_numeric,
        errors="coerce",
    ).describe().T


# ------------------------------------------------------------
# 2. Load source files
# ------------------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 80)
    print("TREMORLENS ML - EXTREME SPATIAL ERROR INVESTIGATION")
    print("=" * 80)

    print("\nNo models will be trained.")
    print("Only the development dataset will be used.")
    print("The final test dataset will NOT be accessed.")

    if not PREDICTIONS_FILE.exists():
        raise FileNotFoundError(PREDICTIONS_FILE)

    if not DEVELOPMENT_FILE.exists():
        raise FileNotFoundError(DEVELOPMENT_FILE)

    print("\n[1] Loading unbuffered Random Forest OOF predictions...")

    pred = pd.read_csv(PREDICTIONS_FILE)

    print("Prediction records:", len(pred))
    print("Prediction columns:", list(pred.columns))

    print("\n[2] Loading development dataset...")

    dev = pd.read_csv(DEVELOPMENT_FILE)

    print("Development records:", len(dev))
    print("Development columns:", len(dev.columns))

    require_columns(
        pred,
        REQUIRED_PREDICTION_COLUMNS,
        "Prediction file",
    )

    require_columns(
        dev,
        REQUIRED_DEVELOPMENT_COLUMNS,
        "Development file",
    )

    # --------------------------------------------------------
    # 3. Validate IDs and prediction records
    # --------------------------------------------------------

    print("\n[3] Validating event IDs and predictions...")

    if pred["event_id"].isna().any():
        raise ValueError("Prediction file contains missing event IDs.")

    if dev["event_id"].isna().any():
        raise ValueError("Development file contains missing event IDs.")

    if pred["event_id"].duplicated().any():
        raise ValueError("Duplicate event IDs in prediction file.")

    if dev["event_id"].duplicated().any():
        raise ValueError("Duplicate event IDs in development data.")

    pred["event_id"] = pred["event_id"].astype(str)
    dev["event_id"] = dev["event_id"].astype(str)

    if len(pred) != dev.shape[0] and len(pred) > dev.shape[0]:
        raise ValueError(
            "Prediction records exceed development records."
        )

    # Validate fold identifiers.
    pred["fold"] = pd.to_numeric(
        pred["fold"],
        errors="coerce",
    )

    if pred["fold"].isna().any():
        raise ValueError("Invalid fold values.")

    if not set(pred["fold"].unique()).issubset(
        {1, 2, 3, 4, 5}
    ):
        raise ValueError("Unexpected spatial fold identifiers.")

    # Convert prediction values to numeric.
    numeric_columns = [
        "actual_depth_km",
        "predicted_depth_km",
        "absolute_error_km",
    ]

    for column in numeric_columns:
        pred[column] = pd.to_numeric(
            pred[column],
            errors="coerce",
        )

    if pred[numeric_columns].isna().any().any():
        raise ValueError(
            "Prediction file contains invalid numeric values."
        )

    if not np.isfinite(
        pred[numeric_columns].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Prediction file contains non-finite values."
        )

    # --------------------------------------------------------
    # 4. Merge original development features
    # --------------------------------------------------------

    print("\n[4] Joining original development features...")

    # Keep prediction metadata from the OOF file.
    # Development metadata is added without duplicate columns.
    duplicate_metadata = [
        "event_time",
        "latitude",
        "longitude",
        "spatial_cell",
        "fold",
    ]

    drop_from_dev = [
        column for column in duplicate_metadata
        if column in dev.columns
    ]

    dev_features = dev.drop(
        columns=drop_from_dev,
    )

    merged = pred.merge(
        dev_features,
        on="event_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    unmatched = merged["_merge"] != "both"

    print("Prediction records:", len(pred))
    print(
        "Matched development records:",
        int((~unmatched).sum()),
    )
    print(
        "Unmatched prediction records:",
        int(unmatched.sum()),
    )

    if unmatched.any():
        raise ValueError(
            "Some prediction IDs were not found in development data."
        )

    merged.drop(
        columns=["_merge"],
        inplace=True,
    )

    # --------------------------------------------------------
    # 5. Validate actual depths and errors
    # --------------------------------------------------------

    merged["depth_km"] = pd.to_numeric(
        merged["depth_km"],
        errors="coerce",
    )

    if merged["depth_km"].isna().any():
        raise ValueError("Development target contains invalid depths.")

    if not np.isfinite(
        merged["depth_km"].to_numpy(dtype=float)
    ).all():
        raise ValueError("Development target contains non-finite values.")

    depth_difference = (
        merged["actual_depth_km"]
        - merged["depth_km"]
    ).abs()

    print(
        "Maximum actual-depth difference:",
        depth_difference.max(),
    )

    if not np.allclose(
        merged["actual_depth_km"],
        merged["depth_km"],
        rtol=0,
        atol=1e-8,
    ):
        raise ValueError(
            "Prediction actual depths do not match development data."
        )

    merged["absolute_error_km"] = (
        merged["predicted_depth_km"]
        - merged["actual_depth_km"]
    ).abs()

    merged["signed_error_km"] = (
        merged["predicted_depth_km"]
        - merged["actual_depth_km"]
    )

    supplied_error = pred["absolute_error_km"].to_numpy()

    recalculated_error = merged[
        "absolute_error_km"
    ].to_numpy()

    if not np.allclose(
        supplied_error,
        recalculated_error,
        rtol=0,
        atol=1e-8,
    ):
        raise ValueError(
            "Supplied absolute errors do not match recalculated errors."
        )

    if len(merged) != len(pred):
        raise ValueError("Unexpected row count after merge.")

    # --------------------------------------------------------
    # 6. Create investigation groups
    # --------------------------------------------------------

    merged["is_deep_earthquake"] = (
        merged["actual_depth_km"] > DEEP_DEPTH_THRESHOLD
    )

    merged["is_high_error"] = (
        merged["absolute_error_km"] > HIGH_ERROR_THRESHOLD
    )

    if "event_time" in merged.columns:

        merged["event_time"] = pd.to_datetime(
            merged["event_time"],
            errors="coerce",
            utc=True,
        )

        merged["event_year_analysis"] = (
            merged["event_time"].dt.year
        )

    if "event_year" in merged.columns:

        event_year = pd.to_numeric(
            merged["event_year"],
            errors="coerce",
        )

        if "event_year_analysis" in merged.columns:
            merged["event_year_analysis"] = (
                merged["event_year_analysis"].fillna(event_year)
            )
        else:
            merged["event_year_analysis"] = event_year

    if "magnitude" in merged.columns:

        merged["magnitude"] = pd.to_numeric(
            merged["magnitude"],
            errors="coerce",
        )

        merged["magnitude_range"] = pd.cut(
            merged["magnitude"],
            bins=[
                -np.inf, 3, 4, 5, 6, 7, 8, np.inf
            ],
            labels=[
                "<=3", "(3,4]", "(4,5]", "(5,6]",
                "(6,7]", "(7,8]", ">8",
            ],
        )

    # --------------------------------------------------------
    # 7. Overall deep earthquake analysis
    # --------------------------------------------------------

    print("\n[5] Investigating earthquakes deeper than 300 km...")

    deep = merged[
        merged["actual_depth_km"] > DEEP_DEPTH_THRESHOLD
    ].copy()

    not_deep = merged[
        merged["actual_depth_km"] <= DEEP_DEPTH_THRESHOLD
    ].copy()

    deep_comparison = []

    for label, group in [
        ("Depth <= 300 km", not_deep),
        ("Depth > 300 km", deep),
    ]:

        row = {"depth_group": label}
        row.update(metrics(group))
        deep_comparison.append(row)

    deep_comparison = pd.DataFrame(deep_comparison)

    print_section(
        "DEEP VS NON-DEEP EARTHQUAKES",
        deep_comparison,
    )

    deep.to_csv(
        OUTPUT_DIR / "all_deep_earthquake_predictions.csv",
        index=False,
    )

    # --------------------------------------------------------
    # 8. Deep earthquake analysis by fold
    # --------------------------------------------------------

    deep_fold_rows = []

    for fold, group in deep.groupby("fold"):

        row = {"fold": fold}
        row.update(metrics(group))
        deep_fold_rows.append(row)

    deep_fold = pd.DataFrame(deep_fold_rows)

    print_section(
        "DEEP EARTHQUAKES BY FOLD",
        deep_fold,
    )

    deep_fold.to_csv(
        OUTPUT_DIR / "deep_earthquake_by_fold.csv",
        index=False,
    )

    # --------------------------------------------------------
    # 9. Deep earthquake analysis by network
    # --------------------------------------------------------

    print("\n[6] Analysing deep earthquakes by network...")

    deep_network = grouped_analysis(
        deep,
        "net",
    )

    print_section(
        "DEEP EARTHQUAKE ERRORS BY NETWORK",
        deep_network,
    )

    deep_network.to_csv(
        OUTPUT_DIR / "deep_earthquake_by_network.csv",
        index=False,
    )

    # --------------------------------------------------------
    # 10. Deep earthquake analysis by magnitude type
    # --------------------------------------------------------

    deep_mag_type = grouped_analysis(
        deep,
        "mag_type",
    )

    print_section(
        "DEEP EARTHQUAKE ERRORS BY MAGNITUDE TYPE",
        deep_mag_type,
    )

    deep_mag_type.to_csv(
        OUTPUT_DIR / "deep_earthquake_by_mag_type.csv",
        index=False,
    )

    # --------------------------------------------------------
    # 11. Deep earthquake analysis by year
    # --------------------------------------------------------

    deep_year = grouped_analysis(
        deep,
        "event_year_analysis",
        min_size=10,
    )

    print_section(
        "DEEP EARTHQUAKE ERRORS BY YEAR",
        deep_year,
        rows=30,
    )

    deep_year.to_csv(
        OUTPUT_DIR / "deep_earthquake_by_year.csv",
        index=False,
    )

    # --------------------------------------------------------
    # 12. Deep earthquake quality-feature summaries
    # --------------------------------------------------------

    quality_columns = [
        "magnitude",
        "nst",
        "gap",
        "dmin",
        "rms_model",
        "horizontalError",
        "magError",
        "magNst",
        "depthError",
    ]

    print("\n[7] Comparing available quality features...")

    deep_quality = numeric_summary(
        deep,
        quality_columns,
    )

    other_quality = numeric_summary(
        not_deep,
        quality_columns,
    )

    deep_quality.to_csv(
        OUTPUT_DIR / "deep_earthquake_quality_summary.csv"
    )

    other_quality.to_csv(
        OUTPUT_DIR / "other_earthquake_quality_summary.csv"
    )

    print_section(
        "DEEP EARTHQUAKE QUALITY FEATURES",
        deep_quality.reset_index(names="feature"),
    )

    print_section(
        "OTHER EARTHQUAKE QUALITY FEATURES",
        other_quality.reset_index(names="feature"),
    )

    # --------------------------------------------------------
    # 13. Investigate geographic cell 14_00
    # --------------------------------------------------------

    print("\n[8] Investigating geographic cell", TARGET_CELL)

    cell = merged[
        merged["spatial_cell"].astype(str) == TARGET_CELL
    ].copy()

    other_cells = merged[
        merged["spatial_cell"].astype(str) != TARGET_CELL
    ].copy()

    cell_comparison = []

    for label, group in [
        ("Cell " + TARGET_CELL, cell),
        ("All other cells", other_cells),
    ]:

        row = {"geographic_group": label}
        row.update(metrics(group))
        cell_comparison.append(row)

    cell_comparison = pd.DataFrame(cell_comparison)

    print_section(
        "CELL 14_00 VS OTHER CELLS",
        cell_comparison,
    )

    cell.to_csv(
        OUTPUT_DIR / "cell_14_00_all_predictions.csv",
        index=False,
    )

    cell_depth = (
        cell["actual_depth_km"]
        .describe(
            percentiles=[
                0.1, 0.25, 0.5, 0.75,
                0.9, 0.95, 0.99,
            ]
        )
        .to_frame("value")
        .reset_index(names="statistic")
    )

    print_section(
        "CELL 14_00 ACTUAL DEPTH DISTRIBUTION",
        cell_depth,
    )

    cell_depth.to_csv(
        OUTPUT_DIR / "cell_14_00_depth_distribution.csv",
        index=False,
    )

    cell_network = grouped_analysis(
        cell,
        "net",
    )

    print_section(
        "CELL 14_00 ERRORS BY NETWORK",
        cell_network,
    )

    cell_network.to_csv(
        OUTPUT_DIR / "cell_14_00_by_network.csv",
        index=False,
    )

    cell_mag_type = grouped_analysis(
        cell,
        "mag_type",
    )

    print_section(
        "CELL 14_00 ERRORS BY MAGNITUDE TYPE",
        cell_mag_type,
    )

    cell_mag_type.to_csv(
        OUTPUT_DIR / "cell_14_00_by_mag_type.csv",
        index=False,
    )

    cell_year = grouped_analysis(
        cell,
        "event_year_analysis",
        min_size=10,
    )

    print_section(
        "CELL 14_00 ERRORS BY YEAR",
        cell_year,
        rows=30,
    )

    cell_year.to_csv(
        OUTPUT_DIR / "cell_14_00_by_year.csv",
        index=False,
    )

    cell_quality = numeric_summary(
        cell,
        quality_columns,
    )

    cell_quality.to_csv(
        OUTPUT_DIR / "cell_14_00_quality_summary.csv"
    )

    print_section(
        "CELL 14_00 QUALITY FEATURES",
        cell_quality.reset_index(names="feature"),
    )

    # --------------------------------------------------------
    # 14. High-error vs lower-error feature comparison
    # --------------------------------------------------------

    print("\n[9] Comparing high-error and lower-error records...")

    high_error = merged[
        merged["absolute_error_km"] > HIGH_ERROR_THRESHOLD
    ].copy()

    lower_error = merged[
        merged["absolute_error_km"] <= HIGH_ERROR_THRESHOLD
    ].copy()

    error_group_rows = []

    for label, group in [
        ("Absolute error <= 100 km", lower_error),
        ("Absolute error > 100 km", high_error),
    ]:

        row = {"error_group": label}
        row.update(metrics(group))

        row["deep_earthquake_count"] = int(
            group["is_deep_earthquake"].sum()
        )

        row["deep_earthquake_percentage"] = (
            group["is_deep_earthquake"].mean() * 100
            if len(group) else np.nan
        )

        error_group_rows.append(row)

    error_group_summary = pd.DataFrame(
        error_group_rows
    )

    print_section(
        "HIGH-ERROR VS LOWER-ERROR RECORDS",
        error_group_summary,
    )

    error_group_summary.to_csv(
        OUTPUT_DIR / "high_vs_lower_error_summary.csv",
        index=False,
    )

    feature_rows = []

    for feature in quality_columns:

        if feature not in merged.columns:
            continue

        for label, group in [
            ("Error <= 100 km", lower_error),
            ("Error > 100 km", high_error),
        ]:

            values = pd.to_numeric(
                group[feature],
                errors="coerce",
            )

            feature_rows.append({
                "error_group": label,
                "feature": feature,
                "records": int(values.notna().sum()),
                "missing_percentage": values.isna().mean() * 100,
                "median": values.median(),
                "mean": values.mean(),
                "p90": values.quantile(0.90),
                "maximum": values.max(),
            })

    feature_comparison = pd.DataFrame(
        feature_rows
    )

    feature_comparison.to_csv(
        OUTPUT_DIR / "features_by_error_group.csv",
        index=False,
    )

    print_section(
        "FEATURE COMPARISON BY ERROR GROUP",
        feature_comparison,
        rows=30,
    )

    # --------------------------------------------------------
    # 15. Top individual extreme errors
    # --------------------------------------------------------

    print("\n[10] Extracting largest individual errors...")

    top_errors = merged.nlargest(
        TOP_N,
        "absolute_error_km",
    ).copy()

    selected_columns = [
        "event_id",
        "event_time",
        "event_year_analysis",
        "latitude",
        "longitude",
        "spatial_cell",
        "fold",
        "actual_depth_km",
        "predicted_depth_km",
        "signed_error_km",
        "absolute_error_km",
        "magnitude",
        "mag_type",
        "net",
        "nst",
        "gap",
        "dmin",
        "rms",
        "rms_model",
        "depthError",
        "horizontalError",
        "magError",
        "magNst",
        "locationSource",
        "magSource",
    ]

    selected_columns = [
        column for column in selected_columns
        if column in top_errors.columns
    ]

    top_errors[selected_columns].to_csv(
        OUTPUT_DIR / "top_200_extreme_errors_with_features.csv",
        index=False,
    )

    print("\nTop 20 extreme prediction errors:")

    print(
        top_errors[selected_columns]
        .head(20)
        .to_string(index=False)
    )

    # --------------------------------------------------------
    # 16. Error distribution by magnitude
    # --------------------------------------------------------

    print("\n[11] Analysing errors by magnitude range...")

    magnitude_analysis = grouped_analysis(
        merged,
        "magnitude_range",
    )

    print_section(
        "ERRORS BY MAGNITUDE RANGE",
        magnitude_analysis,
    )

    magnitude_analysis.to_csv(
        OUTPUT_DIR / "errors_by_magnitude_range.csv",
        index=False,
    )

    # --------------------------------------------------------
    # 17. Save merged diagnostic data
    # --------------------------------------------------------

    print("\n[12] Saving investigation outputs...")

    merged.to_csv(
        OUTPUT_DIR / "unbuffered_rf_predictions_with_features.csv",
        index=False,
    )

    # --------------------------------------------------------
    # 18. Manifest
    # --------------------------------------------------------

    manifest = {
        "analysis": "Extreme spatial prediction error investigation",
        "prediction_source": str(
            PREDICTIONS_FILE.relative_to(ROOT)
        ),
        "development_source": str(
            DEVELOPMENT_FILE.relative_to(ROOT)
        ),
        "prediction_sha256": sha256_file(PREDICTIONS_FILE),
        "development_sha256": sha256_file(DEVELOPMENT_FILE),
        "prediction_records": int(len(pred)),
        "development_records": int(len(dev)),
        "matched_development_records": int(len(merged)),
        "unique_prediction_events": int(
            merged["event_id"].nunique()
        ),
        "folds": sorted(
            int(value) for value in merged["fold"].unique()
        ),
        "deep_depth_threshold_km": DEEP_DEPTH_THRESHOLD,
        "target_geographic_cell": TARGET_CELL,
        "high_error_threshold_km": HIGH_ERROR_THRESHOLD,
        "top_extreme_records": TOP_N,
        "final_test_accessed": False,
        "models_retrained": False,
        "source_datasets_modified": False,
        "output_directory": str(
            OUTPUT_DIR.relative_to(ROOT)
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

    # --------------------------------------------------------
    # 19. Completion
    # --------------------------------------------------------

    print("\n" + "=" * 80)
    print("EXTREME SPATIAL ERROR INVESTIGATION COMPLETED")
    print("=" * 80)

    print("Prediction records:", len(pred))
    print("Matched development records:", len(merged))
    print("Deep earthquakes:", len(deep))
    print("Cell 14_00 records:", len(cell))
    print("Errors above 100 km:", len(high_error))
    print("Final test accessed: NO")
    print("Models retrained: NO")
    print("Original datasets modified: NO")

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nInvestigation completed successfully.")


if __name__ == "__main__":
    main()

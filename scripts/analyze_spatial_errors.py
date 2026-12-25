
from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# TREMORLENS ML - SPATIAL ERROR ANALYSIS
#
# Uses existing out-of-fold prediction files only.
# Does not train or retrain models.
# Does not access the final temporal test dataset.
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILES = {
    "Unbuffered RF": (
        "reports/spatial_validation/"
        "experiment_A_random_forest_spatial_oof_predictions.csv"
    ),
    "Spatial Baselines": (
        "reports/spatial_validation/"
        "spatial_baseline_oof_predictions.csv"
    ),
    "100 km Buffer": (
        "reports/spatial_validation/buffered_validation/"
        "buffered_100km_oof_predictions.csv"
    ),
    "250 km Buffer": (
        "reports/spatial_validation/buffered_validation_250km/"
        "buffered_250km_oof_predictions.csv"
    ),
}

OUTPUT_DIR = ROOT / "reports" / "spatial_error_analysis"

CANDIDATE_DEPTHS = [0, 5, 10, 30, 33, 35]
DEPTH_TOLERANCE = 0.01
TOP_ERROR_COUNT = 100
ERROR_COMPARISON_TOLERANCE = 1e-6


# ============================================================
# 1. HELPER FUNCTIONS
# ============================================================

def calculate_metrics(df):
    """Calculate error metrics from validated predictions."""

    errors = df["absolute_error_km"]

    if len(errors) == 0:
        return {
            "records": 0,
            "mae_km": np.nan,
            "median_absolute_error_km": np.nan,
            "within_20km_pct": np.nan,
            "p90_error_km": np.nan,
            "p95_error_km": np.nan,
            "p99_error_km": np.nan,
            "maximum_error_km": np.nan,
            "mean_signed_error_km": np.nan,
        }

    return {
        "records": int(len(errors)),
        "mae_km": errors.mean(),
        "median_absolute_error_km": errors.median(),
        "within_20km_pct": (errors <= 20).mean() * 100,
        "p90_error_km": errors.quantile(0.90),
        "p95_error_km": errors.quantile(0.95),
        "p99_error_km": errors.quantile(0.99),
        "maximum_error_km": errors.max(),
        "mean_signed_error_km": df["signed_error_km"].mean(),
    }


def add_depth_ranges(df):
    """Group predictions according to actual earthquake depth."""

    conditions = [
        df["actual_depth_km"] < 0,

        np.isclose(
            df["actual_depth_km"],
            0,
            atol=DEPTH_TOLERANCE,
            rtol=0,
        ),

        (
            (df["actual_depth_km"] > DEPTH_TOLERANCE)
            & (df["actual_depth_km"] <= 10)
        ),

        (
            (df["actual_depth_km"] > 10)
            & (df["actual_depth_km"] <= 30)
        ),

        (
            (df["actual_depth_km"] > 30)
            & (df["actual_depth_km"] <= 70)
        ),

        (
            (df["actual_depth_km"] > 70)
            & (df["actual_depth_km"] <= 300)
        ),

        df["actual_depth_km"] > 300,
    ]

    labels = [
        "Negative (<0)",
        "Approximately 0",
        "(0, 10]",
        "(10, 30]",
        "(30, 70]",
        "(70, 300]",
        ">300",
    ]

    result = df.copy()

    result["depth_range"] = np.select(
        conditions,
        labels,
        default="Unclassified",
    )

    if (result["depth_range"] == "Unclassified").any():
        raise ValueError(
            "Some actual depths were not assigned to a depth range."
        )

    return result


def standardize_predictions(
    df,
    validation,
    model,
    actual_col,
    predicted_col,
    supplied_error_col=None,
):
    """Convert different prediction files into one common format."""

    required_columns = [
        "event_id",
        "fold",
        actual_col,
        predicted_col,
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{validation} / {model}: missing columns "
            f"{missing_columns}"
        )

    if df.empty:
        raise ValueError(
            f"{validation} / {model}: input has no records."
        )

    if df["event_id"].isna().any():
        raise ValueError(
            f"{validation} / {model}: missing event IDs found."
        )

    result = pd.DataFrame()

    result["event_id"] = df["event_id"].astype(str).str.strip()

    if (result["event_id"] == "").any():
        raise ValueError(
            f"{validation} / {model}: blank event IDs found."
        )

    result["validation"] = validation
    result["model"] = model

    fold_values = pd.to_numeric(
        df["fold"],
        errors="coerce",
    )

    if fold_values.isna().any():
        raise ValueError(
            f"{validation} / {model}: invalid fold values."
        )

    if not np.isfinite(fold_values.to_numpy(dtype=float)).all():
        raise ValueError(
            f"{validation} / {model}: non-finite fold values."
        )

    if not np.equal(
        fold_values,
        np.floor(fold_values),
    ).all():
        raise ValueError(
            f"{validation} / {model}: fold values must be integers."
        )

    result["fold"] = fold_values.astype(int)

    if (result["fold"] < 1).any():
        raise ValueError(
            f"{validation} / {model}: fold values must be positive."
        )

    result["actual_depth_km"] = pd.to_numeric(
        df[actual_col],
        errors="coerce",
    )

    result["predicted_depth_km"] = pd.to_numeric(
        df[predicted_col],
        errors="coerce",
    )

    numeric_values = result[
        ["actual_depth_km", "predicted_depth_km"]
    ].to_numpy(dtype=float)

    if not np.isfinite(numeric_values).all():
        raise ValueError(
            f"{validation} / {model}: missing or non-finite "
            "actual/predicted values."
        )

    result["signed_error_km"] = (
        result["predicted_depth_km"]
        - result["actual_depth_km"]
    )

    result["absolute_error_km"] = (
        result["signed_error_km"].abs()
    )

    # Spatial cell is optional for other validation files.
    if "spatial_cell" in df.columns:

        if df["spatial_cell"].isna().any():
            raise ValueError(
                f"{validation} / {model}: missing spatial_cell values."
            )

        result["spatial_cell"] = (
            df["spatial_cell"].astype(str).str.strip()
        )

        if (result["spatial_cell"] == "").any():
            raise ValueError(
                f"{validation} / {model}: blank spatial_cell values."
            )

    # Verify supplied absolute errors when available.
    if supplied_error_col is not None:

        if supplied_error_col not in df.columns:
            raise ValueError(
                f"{validation} / {model}: missing supplied error "
                f"column {supplied_error_col}."
            )

        supplied_errors = pd.to_numeric(
            df[supplied_error_col],
            errors="coerce",
        )

        supplied_values = supplied_errors.to_numpy(dtype=float)

        if not np.isfinite(supplied_values).all():
            raise ValueError(
                f"{validation} / {model}: supplied errors "
                "contain missing or non-finite values."
            )

        if (supplied_errors < 0).any():
            raise ValueError(
                f"{validation} / {model}: negative supplied "
                "absolute errors found."
            )

        supplied_error_difference = (
            result["absolute_error_km"] - supplied_errors
        ).abs()

        result["supplied_error_difference_km"] = (
            supplied_error_difference
        )

        if (
            supplied_error_difference
            > ERROR_COMPARISON_TOLERANCE
        ).any():
            raise ValueError(
                f"{validation} / {model}: supplied absolute errors "
                "do not match recalculated errors."
            )

    return result


def load_prediction_file(relative_path):
    """Load an existing prediction file with a clear error."""

    path = ROOT / relative_path

    if not path.exists():
        raise FileNotFoundError(
            f"Required prediction file not found: {path}"
        )

    print("\nLoading:", relative_path)

    return pd.read_csv(path)


# ============================================================
# 2. LOAD AND STANDARDIZE PREDICTIONS
# ============================================================

def main():

    print("=" * 75)
    print("TREMORLENS ML - SPATIAL ERROR ANALYSIS")
    print("=" * 75)

    print("\nNo model training will be performed.")
    print("Final temporal test data will NOT be accessed.")

    all_predictions = []
    input_file_records = []

    # --------------------------------------------------------
    # Unbuffered Random Forest
    # --------------------------------------------------------

    print("\n[1] Unbuffered Random Forest")

    relative_path = INPUT_FILES["Unbuffered RF"]
    df = load_prediction_file(relative_path)

    input_file_records.append({
        "name": "Unbuffered RF",
        "path": relative_path,
        "records": int(len(df)),
    })

    standardized = standardize_predictions(
        df,
        "Unbuffered",
        "Random Forest A",
        "actual_depth_km",
        "predicted_depth_km",
        "absolute_error_km",
    )

    if "spatial_cell" not in standardized.columns:
        raise ValueError(
            "Unbuffered RF spatial_cell column is missing."
        )

    all_predictions.append(standardized)

    # --------------------------------------------------------
    # Spatial Baselines
    # --------------------------------------------------------

    print("\n[2] Spatial Baselines")

    relative_path = INPUT_FILES["Spatial Baselines"]
    df = load_prediction_file(relative_path)

    input_file_records.append({
        "name": "Spatial Baselines",
        "path": relative_path,
        "records": int(len(df)),
    })

    required_baseline_columns = [
        "event_id",
        "fold",
        "model",
        "actual_depth_km",
        "predicted_depth_km",
    ]

    missing = [
        col for col in required_baseline_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Spatial baseline file missing columns: {missing}"
        )

    if df["model"].isna().any():
        raise ValueError(
            "Spatial baseline file contains missing model names."
        )

    baseline_models = sorted(
        df["model"].astype(str).unique()
    )

    for model in baseline_models:

        subset = df[
            df["model"].astype(str) == model
        ].copy()

        standardized = standardize_predictions(
            subset,
            "Unbuffered",
            model,
            "actual_depth_km",
            "predicted_depth_km",
        )

        all_predictions.append(standardized)

    # --------------------------------------------------------
    # 100 km Buffered Validation
    # --------------------------------------------------------

    print("\n[3] 100 km Buffered Validation")

    relative_path = INPUT_FILES["100 km Buffer"]
    df = load_prediction_file(relative_path)

    input_file_records.append({
        "name": "100 km Buffer",
        "path": relative_path,
        "records": int(len(df)),
    })

    all_predictions.append(
        standardize_predictions(
            df,
            "100 km Buffer",
            "Geographic KNN",
            "actual_depth_km",
            "knn_predicted_depth_km",
            "knn_absolute_error_km",
        )
    )

    all_predictions.append(
        standardize_predictions(
            df,
            "100 km Buffer",
            "Random Forest A",
            "actual_depth_km",
            "rf_predicted_depth_km",
            "rf_absolute_error_km",
        )
    )

    # --------------------------------------------------------
    # 250 km Buffered Validation
    # --------------------------------------------------------

    print("\n[4] 250 km Buffered Validation")

    relative_path = INPUT_FILES["250 km Buffer"]
    df = load_prediction_file(relative_path)

    input_file_records.append({
        "name": "250 km Buffer",
        "path": relative_path,
        "records": int(len(df)),
    })

    all_predictions.append(
        standardize_predictions(
            df,
            "250 km Buffer",
            "Geographic KNN",
            "actual_depth_km",
            "knn_predicted_depth_km",
            "knn_absolute_error_km",
        )
    )

    all_predictions.append(
        standardize_predictions(
            df,
            "250 km Buffer",
            "Random Forest A",
            "actual_depth_km",
            "rf_predicted_depth_km",
            "rf_absolute_error_km",
        )
    )

    # --------------------------------------------------------
    # Combine standardized predictions
    # --------------------------------------------------------

    predictions = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    # Validate required columns only.
    # Optional columns may legitimately contain NaN after concat.

    required_columns = [
        "event_id",
        "validation",
        "model",
        "fold",
        "actual_depth_km",
        "predicted_depth_km",
        "signed_error_km",
        "absolute_error_km",
    ]

    missing_columns = [
        col for col in required_columns
        if col not in predictions.columns
    ]

    if missing_columns:
        raise ValueError(
            "Required columns missing after standardization: "
            f"{missing_columns}"
        )

    missing_counts = predictions[required_columns].isna().sum()

    if missing_counts.any():
        raise ValueError(
            "Missing values found in required columns:\n"
            f"{missing_counts[missing_counts > 0]}"
        )

    numeric_columns = [
        "actual_depth_km",
        "predicted_depth_km",
        "signed_error_km",
        "absolute_error_km",
    ]

    numeric_values = predictions[
        numeric_columns
    ].to_numpy(dtype=float)

    if not np.isfinite(numeric_values).all():
        raise ValueError(
            "Non-finite numeric values found after standardization."
        )

    predictions = add_depth_ranges(predictions)

    print(
        "\nTotal standardized prediction rows:",
        len(predictions),
    )

    print(
        "Validation types:",
        sorted(predictions["validation"].unique()),
    )

    print(
        "Models:",
        sorted(predictions["model"].unique()),
    )

    print(
        "Optional spatial_cell values missing:",
        int(predictions["spatial_cell"].isna().sum())
        if "spatial_cell" in predictions.columns
        else 0,
    )

    print(
        "Optional supplied-error comparisons missing:",
        int(predictions["supplied_error_difference_km"].isna().sum())
        if "supplied_error_difference_km" in predictions.columns
        else 0,
    )

    # ========================================================
    # 3. INTEGRITY CHECKS
    # ========================================================

    print("\n[5] Running prediction integrity checks...")

    integrity_results = []

    for (validation, model), group in predictions.groupby(
        ["validation", "model"]
    ):

        duplicate_count = (
            group["event_id"].duplicated().sum()
        )

        supplied_differences = (
            group["supplied_error_difference_km"].dropna()
            if "supplied_error_difference_km" in group.columns
            else pd.Series(dtype=float)
        )

        row = {
            "validation": validation,
            "model": model,
            "records": len(group),
            "unique_event_ids": group["event_id"].nunique(),
            "duplicate_event_ids": int(duplicate_count),
            "negative_absolute_errors": int(
                (group["absolute_error_km"] < 0).sum()
            ),
            "missing_predictions": int(
                group["predicted_depth_km"].isna().sum()
            ),
            "non_finite_predictions": int(
                (~np.isfinite(
                    group["predicted_depth_km"]
                )).sum()
            ),
            "supplied_error_records_checked": int(
                len(supplied_differences)
            ),
            "maximum_supplied_error_difference_km": (
                float(supplied_differences.max())
                if not supplied_differences.empty
                else np.nan
            ),
        }

        integrity_results.append(row)

    integrity = pd.DataFrame(integrity_results)

    print(integrity.to_string(index=False))

    if (integrity["duplicate_event_ids"] > 0).any():
        raise ValueError(
            "Duplicate event IDs detected within a model."
        )

    if (integrity["negative_absolute_errors"] > 0).any():
        raise ValueError(
            "Invalid negative absolute errors detected."
        )

    if (integrity["missing_predictions"] > 0).any():
        raise ValueError(
            "Missing predictions detected."
        )

    if (integrity["non_finite_predictions"] > 0).any():
        raise ValueError(
            "Non-finite predictions detected."
        )

    # --------------------------------------------------------
    # Verify error calculations
    # --------------------------------------------------------

    expected_signed_error = (
        predictions["predicted_depth_km"]
        - predictions["actual_depth_km"]
    )

    signed_error_difference = (
        predictions["signed_error_km"]
        - expected_signed_error
    ).abs()

    if (
        signed_error_difference
        > ERROR_COMPARISON_TOLERANCE
    ).any():
        raise ValueError(
            "Signed error calculation consistency check failed."
        )

    expected_absolute_error = (
        expected_signed_error.abs()
    )

    absolute_error_difference = (
        predictions["absolute_error_km"]
        - expected_absolute_error
    ).abs()

    if (
        absolute_error_difference
        > ERROR_COMPARISON_TOLERANCE
    ).any():
        raise ValueError(
            "Absolute error calculation consistency check failed."
        )

    print("PASS: Signed and absolute error calculations verified.")

    # --------------------------------------------------------
    # Verify actual depth consistency for repeated events
    # --------------------------------------------------------

    print(
        "\nChecking actual-depth consistency across validation files..."
    )

    actual_depth_counts = (
        predictions.groupby("event_id")["actual_depth_km"]
        .nunique()
    )

    inconsistent_events = (
        actual_depth_counts[actual_depth_counts > 1]
    )

    if not inconsistent_events.empty:
        raise ValueError(
            "Actual depth differs for the same event across "
            f"prediction files. Affected events: "
            f"{len(inconsistent_events)}"
        )

    print(
        "PASS: Actual depths are consistent for repeated event IDs."
    )

    # ========================================================
    # 4. OVERALL ERROR METRICS
    # ========================================================

    print("\n[6] Calculating overall error metrics...")

    overall_rows = []

    for (validation, model), group in predictions.groupby(
        ["validation", "model"]
    ):

        row = {
            "validation": validation,
            "model": model,
        }

        row.update(calculate_metrics(group))
        overall_rows.append(row)

    overall = pd.DataFrame(overall_rows)

    overall = overall.sort_values(
        ["validation", "mae_km"]
    )

    print("\nOVERALL ERROR SUMMARY")
    print(overall.round(4).to_string(index=False))

    # ========================================================
    # 5. FOLD-LEVEL ERROR ANALYSIS
    # ========================================================

    print("\n[7] Calculating fold-level metrics...")

    fold_rows = []

    for (validation, model, fold), group in predictions.groupby(
        ["validation", "model", "fold"]
    ):

        row = {
            "validation": validation,
            "model": model,
            "fold": fold,
        }

        row.update(calculate_metrics(group))
        fold_rows.append(row)

    fold_summary = pd.DataFrame(fold_rows)

    print("\nFOLD ERROR SUMMARY")
    print(fold_summary.round(4).to_string(index=False))

    # ========================================================
    # 6. ERROR BY ACTUAL DEPTH RANGE
    # ========================================================

    print("\n[8] Analysing errors by actual depth range...")

    depth_rows = []

    for (validation, model, depth_range), group in predictions.groupby(
        ["validation", "model", "depth_range"],
        observed=True,
    ):

        row = {
            "validation": validation,
            "model": model,
            "depth_range": depth_range,
        }

        row.update(calculate_metrics(group))
        depth_rows.append(row)

    depth_summary = pd.DataFrame(depth_rows)

    print("\nDEPTH RANGE ERROR SUMMARY")
    print(depth_summary.round(4).to_string(index=False))

    # ========================================================
    # 7. CANDIDATE DEPTH ANALYSIS
    # ========================================================

    print("\n[9] Analysing candidate depths...")

    candidate_rows = []

    for depth in CANDIDATE_DEPTHS:

        subset = predictions[
            np.isclose(
                predictions["actual_depth_km"],
                depth,
                atol=DEPTH_TOLERANCE,
                rtol=0,
            )
        ]

        for (validation, model), group in subset.groupby(
            ["validation", "model"]
        ):

            row = {
                "candidate_depth_km": depth,
                "validation": validation,
                "model": model,
            }

            row.update(calculate_metrics(group))
            candidate_rows.append(row)

    candidate_summary = pd.DataFrame(candidate_rows)

    print("\nCANDIDATE DEPTH ERROR SUMMARY")

    if candidate_summary.empty:
        print("No candidate-depth records found.")
    else:
        print(candidate_summary.round(4).to_string(index=False))

    # ========================================================
    # 8. LARGEST PREDICTION ERRORS
    # ========================================================

    print("\n[10] Identifying largest prediction errors...")

    top_errors = (
        predictions.sort_values(
            "absolute_error_km",
            ascending=False,
        )
        .groupby(
            ["validation", "model"],
            group_keys=False,
        )
        .head(TOP_ERROR_COUNT)
    )

    top_columns = [
        "validation",
        "model",
        "event_id",
        "fold",
        "actual_depth_km",
        "predicted_depth_km",
        "signed_error_km",
        "absolute_error_km",
    ]

    if "spatial_cell" in top_errors.columns:
        top_columns.append("spatial_cell")

    top_errors = top_errors[top_columns].copy()

    print(
        "Largest errors identified for each validation/model group."
    )

    # ========================================================
    # 9. GEOGRAPHIC CELL ANALYSIS
    # ========================================================

    print("\n[11] Analysing geographic cells...")

    geographic = predictions[
        (predictions["validation"] == "Unbuffered")
        & (predictions["model"] == "Random Forest A")
    ].copy()

    if geographic.empty:
        raise ValueError(
            "No unbuffered Random Forest predictions available "
            "for geographic-cell analysis."
        )

    if "spatial_cell" not in geographic.columns:
        raise ValueError(
            "Spatial cell information is missing from unbuffered "
            "Random Forest predictions."
        )

    if geographic["spatial_cell"].isna().any():
        raise ValueError(
            "Missing spatial cell values in geographic analysis."
        )

    geo_rows = []

    for (cell, fold), group in geographic.groupby(
        ["spatial_cell", "fold"]
    ):

        row = {
            "spatial_cell": cell,
            "fold": fold,
        }

        row.update(calculate_metrics(group))
        geo_rows.append(row)

    geo_summary = pd.DataFrame(geo_rows)

    geo_summary = geo_summary.sort_values(
        ["mae_km", "records"],
        ascending=[False, False],
    )

    large_cells = geo_summary[
        geo_summary["records"] >= 30
    ]

    print(
        "\nWORST GEOGRAPHIC CELLS "
        "(minimum 30 validation records)"
    )

    print(
        large_cells.head(20).round(4).to_string(index=False)
    )

    # ========================================================
    # 10. SAVE OUTPUTS
    # ========================================================

    print("\n[12] Saving reports...")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_files = {
        "overall": "overall_error_summary.csv",
        "fold": "fold_error_summary.csv",
        "depth": "depth_range_error_summary.csv",
        "candidate": "candidate_depth_error_summary.csv",
        "top_errors": "top_100_prediction_errors.csv",
        "geographic": "geographic_cell_error_summary.csv",
        "integrity": "prediction_integrity_report.csv",
    }

    overall.to_csv(
        OUTPUT_DIR / output_files["overall"],
        index=False,
    )

    fold_summary.to_csv(
        OUTPUT_DIR / output_files["fold"],
        index=False,
    )

    depth_summary.to_csv(
        OUTPUT_DIR / output_files["depth"],
        index=False,
    )

    candidate_summary.to_csv(
        OUTPUT_DIR / output_files["candidate"],
        index=False,
    )

    top_errors.to_csv(
        OUTPUT_DIR / output_files["top_errors"],
        index=False,
    )

    geo_summary.to_csv(
        OUTPUT_DIR / output_files["geographic"],
        index=False,
    )

    integrity.to_csv(
        OUTPUT_DIR / output_files["integrity"],
        index=False,
    )

    # --------------------------------------------------------
    # Reproducibility manifest
    # --------------------------------------------------------

    manifest = {
        "analysis": "Spatial prediction error analysis",

        "prediction_rows_analyzed": int(len(predictions)),

        "final_test_accessed": False,

        "models_retrained": False,

        "input_files": input_file_records,

        "candidate_depths_km": CANDIDATE_DEPTHS,

        "depth_tolerance_km": DEPTH_TOLERANCE,

        "top_errors_per_model_validation": TOP_ERROR_COUNT,

        "error_comparison_tolerance": (
            ERROR_COMPARISON_TOLERANCE
        ),

        "validation_types": sorted(
            predictions["validation"].unique().tolist()
        ),

        "models": sorted(
            predictions["model"].unique().tolist()
        ),

        "actual_depth_consistency_check": "passed",

        "prediction_integrity_check": "passed",

        "signed_error_check": "passed",

        "absolute_error_check": "passed",

        "supplied_error_check": "passed",

        "output_directory": str(
            OUTPUT_DIR.relative_to(ROOT)
        ),

        "files": list(output_files.values()),
    }

    manifest_path = (
        OUTPUT_DIR / "spatial_error_analysis_manifest.json"
    )

    with open(
        manifest_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4,
        )

    # ========================================================
    # 11. FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 75)
    print("SPATIAL ERROR ANALYSIS COMPLETED")
    print("=" * 75)

    print(
        "Prediction rows analysed:",
        len(predictions),
    )

    print("Prediction integrity: PASSED")
    print("Actual-depth consistency: PASSED")
    print("Signed-error check: PASSED")
    print("Absolute-error check: PASSED")
    print("Supplied-error check: PASSED")
    print("Final test accessed: NO")
    print("Models retrained: NO")

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nGenerated reports:")

    for filename in output_files.values():
        print(" -", filename)

    print(" - spatial_error_analysis_manifest.json")

    print("\nSPATIAL ERROR ANALYSIS COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()

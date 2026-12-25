
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy import stats


# ============================================================
# TREMORLENS ML
# DEEP SPATIAL CELL RELIABILITY ANALYSIS
# ============================================================
# Descriptive diagnostic only.
#
# Uses existing spatial OOF diagnostic outputs.
# Does not train models, tune parameters, or access final test.
# Existing source data and reports are not modified.
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "reports" / "deep_spatial_oof_error_by_cell"
DETAILS_PATH = INPUT_DIR / "deep_event_support_details.csv"
CELL_SUMMARY_PATH = INPUT_DIR / "error_by_geographic_cell.csv"

OUTPUT_DIR = ROOT / "reports" / "deep_spatial_cell_reliability"

MIN_EVENTS_10 = 10
MIN_EVENTS_20 = 20
SUPPORT_RADIUS_KM = 250.0

HIGH_MAE_THRESHOLD_KM = 250.0
LOW_MAE_THRESHOLD_KM = 200.0
LIMITED_SUPPORT_MAX_MEDIAN_COUNT = 15.0
LIMITED_SUPPORT_MIN_NO_SUPPORT_PCT = 10.0

TOLERANCE = 1e-6


# ============================================================
# 1. VALIDATION HELPERS
# ============================================================

def require_columns(df, columns, name):
    missing = [col for col in columns if col not in df.columns]

    if missing:
        raise ValueError(
            f"{name} is missing required columns: {missing}"
        )


def convert_numeric(df, columns, name):
    """Convert required columns to numeric values."""
    for column in columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    return df


def require_finite(df, columns, name, allow_missing=None):
    """
    Require finite numeric values.

    Columns listed in allow_missing may contain NaN,
    but may not contain positive or negative infinity.
    """
    allow_missing = allow_missing or []

    for column in columns:
        values = df[column].to_numpy(dtype=float)

        if column in allow_missing:
            invalid = np.isinf(values)
        else:
            invalid = ~np.isfinite(values)

        if invalid.any():
            raise ValueError(
                f"{name}: column '{column}' contains "
                f"{int(invalid.sum())} invalid values."
            )


def compare_numeric(left, right, description):
    """Compare two numeric arrays while allowing matching NaN values."""
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)

    if not np.allclose(
        left,
        right,
        rtol=0.0,
        atol=TOLERANCE,
        equal_nan=True,
    ):
        raise ValueError(
            f"Validation failed: {description}."
        )


# ============================================================
# 2. LOAD AND VALIDATE INPUTS
# ============================================================

def load_and_validate_inputs():

    if not DETAILS_PATH.exists():
        raise FileNotFoundError(
            f"Missing required input: {DETAILS_PATH}"
        )

    if not CELL_SUMMARY_PATH.exists():
        raise FileNotFoundError(
            f"Missing required input: {CELL_SUMMARY_PATH}"
        )

    details = pd.read_csv(DETAILS_PATH)
    cell_summary = pd.read_csv(CELL_SUMMARY_PATH)

    require_columns(
        details,
        [
            "event_id",
            "spatial_cell",
            "fold",
            "actual_depth_km",
            "predicted_depth_km",
            "absolute_error_km",
            "signed_error_km",
            "nearest_training_event_km",
            "nearest_deep_training_km",
            "deep_training_events_within_250km",
        ],
        "deep_event_support_details.csv",
    )

    require_columns(
        cell_summary,
        [
            "spatial_cell",
            "records",
            "actual_median_km",
            "predicted_median_km",
            "MAE_km",
            "MedAE_km",
            "mean_signed_error_km",
            "median_signed_error_km",
            "underprediction_pct",
            "nearest_training_event_median_km",
            "nearest_deep_training_median_km",
            "deep_training_count_250km_median",
            "no_deep_support_250km_pct",
        ],
        "error_by_geographic_cell.csv",
    )

    if details.empty:
        raise ValueError("Deep OOF details file is empty.")

    if cell_summary.empty:
        raise ValueError("Geographic cell summary file is empty.")

    # --------------------------------------------------------
    # Event and cell identifiers
    # --------------------------------------------------------

    for df, name in [
        (details, "deep_event_support_details.csv"),
        (cell_summary, "error_by_geographic_cell.csv"),
    ]:
        if df["spatial_cell"].isna().any():
            raise ValueError(
                f"{name} contains missing spatial_cell values."
            )

        df["spatial_cell"] = df["spatial_cell"].astype(str)

        if (df["spatial_cell"].str.strip() == "").any():
            raise ValueError(
                f"{name} contains empty spatial_cell values."
            )

    if details["event_id"].isna().any():
        raise ValueError("Deep OOF details contain missing event IDs.")

    details["event_id"] = details["event_id"].astype(str)

    if (details["event_id"].str.strip() == "").any():
        raise ValueError("Deep OOF details contain empty event IDs.")

    if details["event_id"].duplicated().any():
        raise ValueError(
            "Deep OOF details contain duplicate event IDs."
        )

    if cell_summary["spatial_cell"].duplicated().any():
        raise ValueError(
            "Cell summary contains duplicate spatial cell IDs."
        )

    # --------------------------------------------------------
    # Numeric conversion
    # --------------------------------------------------------

    detail_numeric = [
        "fold",
        "actual_depth_km",
        "predicted_depth_km",
        "absolute_error_km",
        "signed_error_km",
        "nearest_training_event_km",
        "nearest_deep_training_km",
        "deep_training_events_within_250km",
    ]

    summary_numeric = [
        "records",
        "actual_median_km",
        "predicted_median_km",
        "MAE_km",
        "MedAE_km",
        "mean_signed_error_km",
        "median_signed_error_km",
        "underprediction_pct",
        "nearest_training_event_median_km",
        "nearest_deep_training_median_km",
        "deep_training_count_250km_median",
        "no_deep_support_250km_pct",
    ]

    details = convert_numeric(
        details,
        detail_numeric,
        "Deep OOF details",
    )

    cell_summary = convert_numeric(
        cell_summary,
        summary_numeric,
        "Cell summary",
    )

    require_finite(
        details,
        [
            "fold",
            "actual_depth_km",
            "predicted_depth_km",
            "absolute_error_km",
            "signed_error_km",
            "deep_training_events_within_250km",
        ],
        "Deep OOF details",
        allow_missing=[
            "nearest_training_event_km",
            "nearest_deep_training_km",
        ],
    )

    require_finite(
        cell_summary,
        [
            "records",
            "actual_median_km",
            "predicted_median_km",
            "MAE_km",
            "MedAE_km",
            "mean_signed_error_km",
            "median_signed_error_km",
            "underprediction_pct",
            "deep_training_count_250km_median",
            "no_deep_support_250km_pct",
        ],
        "Cell summary",
        allow_missing=[
            "nearest_training_event_median_km",
            "nearest_deep_training_median_km",
        ],
    )

    # --------------------------------------------------------
    # Fold validation
    # --------------------------------------------------------

    if not np.equal(
        details["fold"],
        np.floor(details["fold"]),
    ).all():
        raise ValueError(
            "Fold values must be whole numbers."
        )

    details["fold"] = details["fold"].astype(int)

    if (details["fold"] < 1).any():
        raise ValueError("Fold values must be positive.")

    if details["fold"].nunique() < 2:
        raise ValueError(
            "Expected multiple spatial validation folds."
        )

    folds_per_cell = (
        details.groupby("spatial_cell")["fold"].nunique()
    )

    if (folds_per_cell > 1).any():
        raise ValueError(
            "Some geographic cells appear in multiple folds."
        )

    # --------------------------------------------------------
    # Error calculation validation
    # --------------------------------------------------------

    expected_signed_error = (
        details["predicted_depth_km"]
        - details["actual_depth_km"]
    )

    expected_absolute_error = expected_signed_error.abs()

    compare_numeric(
        details["signed_error_km"],
        expected_signed_error,
        "signed error does not equal predicted minus actual",
    )

    compare_numeric(
        details["absolute_error_km"],
        expected_absolute_error,
        "absolute error does not equal absolute signed error",
    )

    if (details["absolute_error_km"] < 0).any():
        raise ValueError("Absolute errors cannot be negative.")

    if (
        details["deep_training_events_within_250km"] < 0
    ).any():
        raise ValueError(
            "Deep training support counts cannot be negative."
        )

    # --------------------------------------------------------
    # Percentage and count validation
    # --------------------------------------------------------

    for column in [
        "underprediction_pct",
        "no_deep_support_250km_pct",
    ]:
        if not cell_summary[column].between(0, 100).all():
            raise ValueError(
                f"{column} must be between 0 and 100."
            )

    if (cell_summary["records"] <= 0).any():
        raise ValueError(
            "Cell summary record counts must be positive."
        )

    if not np.equal(
        cell_summary["records"],
        np.floor(cell_summary["records"]),
    ).all():
        raise ValueError(
            "Cell summary record counts must be whole numbers."
        )

    if (
        cell_summary["deep_training_count_250km_median"] < 0
    ).any():
        raise ValueError(
            "Median deep training support counts cannot be negative."
        )

    # --------------------------------------------------------
    # Cell set and aggregate consistency
    # --------------------------------------------------------

    detail_cells = set(details["spatial_cell"])
    summary_cells = set(cell_summary["spatial_cell"])

    if detail_cells != summary_cells:
        raise ValueError(
            "Spatial cell IDs do not match between the two input files."
        )

    recomputed = (
        details.groupby("spatial_cell", as_index=False)
        .agg(
            records_check=("event_id", "size"),
            mae_check=("absolute_error_km", "mean"),
            medae_check=("absolute_error_km", "median"),
            mean_signed_check=("signed_error_km", "mean"),
            median_signed_check=("signed_error_km", "median"),
            underprediction_check=(
                "signed_error_km",
                lambda values: float(
                    (values < 0).mean() * 100.0
                ),
            ),
        )
    )

    merged = cell_summary.merge(
        recomputed,
        on="spatial_cell",
        how="inner",
        validate="one_to_one",
    )

    if not (
        merged["records"] == merged["records_check"]
    ).all():
        raise ValueError(
            "Record counts do not match between input files."
        )

    for source_column, check_column in [
        ("MAE_km", "mae_check"),
        ("MedAE_km", "medae_check"),
        ("mean_signed_error_km", "mean_signed_check"),
        ("median_signed_error_km", "median_signed_check"),
        ("underprediction_pct", "underprediction_check"),
    ]:
        compare_numeric(
            merged[source_column],
            merged[check_column],
            f"{source_column} does not match recomputed values",
        )

    print("Input validation passed.")
    print(f"Deep OOF events: {len(details):,}")
    print(f"Geographic cells: {len(cell_summary):,}")
    print(f"Spatial folds: {sorted(details['fold'].unique().tolist())}")

    return details, cell_summary


# ============================================================
# 3. RELIABILITY CLASSIFICATION
# ============================================================

def classify_reliability_pattern(row):

    mae = float(row["MAE_km"])
    median_count = float(
        row["deep_training_count_250km_median"]
    )
    no_support_pct = float(
        row["no_deep_support_250km_pct"]
    )

    limited_support = (
        median_count <= LIMITED_SUPPORT_MAX_MEDIAN_COUNT
        or no_support_pct > LIMITED_SUPPORT_MIN_NO_SUPPORT_PCT
    )

    absent_support = (
        median_count == 0
        or no_support_pct >= 50.0
    )

    if mae >= HIGH_MAE_THRESHOLD_KM:
        if absent_support:
            return "high_mae_no_nearby_deep_support"

        return "high_mae_with_nearby_deep_support"

    if mae < LOW_MAE_THRESHOLD_KM:
        if limited_support:
            return "low_mae_limited_support"

        return "low_mae_strong_support"

    return "moderate_mae"


# ============================================================
# 4. CELL-LEVEL TABLES AND RANKINGS
# ============================================================

def build_cell_reliability_table(cell_summary, details):

    cell_fold = (
        details.groupby("spatial_cell", as_index=False)["fold"]
        .first()
    )

    df = cell_summary.merge(
        cell_fold,
        on="spatial_cell",
        how="left",
        validate="one_to_one",
    )

    if df["fold"].isna().any():
        raise ValueError(
            "Some cells do not have an assigned fold."
        )

    df["fold"] = df["fold"].astype(int)

    df["meets_min10"] = df["records"] >= MIN_EVENTS_10
    df["meets_min20"] = df["records"] >= MIN_EVENTS_20

    df["strict_zero_deep_support_250km"] = (
        df["no_deep_support_250km_pct"] == 100.0
    )

    df["reliability_pattern"] = df.apply(
        classify_reliability_pattern,
        axis=1,
    )

    df = df.sort_values(
        by=["MAE_km", "records", "spatial_cell"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    df["mae_rank"] = np.arange(1, len(df) + 1)

    ordered_columns = [
        "mae_rank",
        "spatial_cell",
        "fold",
        "records",
        "meets_min10",
        "meets_min20",
        "actual_median_km",
        "predicted_median_km",
        "MAE_km",
        "MedAE_km",
        "mean_signed_error_km",
        "median_signed_error_km",
        "underprediction_pct",
        "nearest_training_event_median_km",
        "nearest_deep_training_median_km",
        "deep_training_count_250km_median",
        "no_deep_support_250km_pct",
        "strict_zero_deep_support_250km",
        "reliability_pattern",
    ]

    return df[ordered_columns]


def rank_subset(cell_table, min_records):

    subset = (
        cell_table.loc[
            cell_table["records"] >= min_records
        ]
        .sort_values(
            by=["MAE_km", "records", "spatial_cell"],
            ascending=[False, False, True],
        )
        .reset_index(drop=True)
        .copy()
    )

    subset["mae_rank"] = np.arange(1, len(subset) + 1)

    return subset


# ============================================================
# 5. FOLD-LEVEL ANALYSIS
# ============================================================

def build_cell_fold_table(details, cell_min10):

    grouped = (
        details.groupby(
            ["fold", "spatial_cell"],
            as_index=False,
        )
        .agg(
            records=("event_id", "size"),
            actual_median_km=("actual_depth_km", "median"),
            predicted_median_km=("predicted_depth_km", "median"),
            MAE_km=("absolute_error_km", "mean"),
            MedAE_km=("absolute_error_km", "median"),
            mean_signed_error_km=("signed_error_km", "mean"),
            underprediction_pct=(
                "signed_error_km",
                lambda values: float(
                    (values < 0).mean() * 100.0
                ),
            ),
            nearest_deep_training_median_km=(
                "nearest_deep_training_km",
                "median",
            ),
            deep_training_count_250km_median=(
                "deep_training_events_within_250km",
                "median",
            ),
            no_deep_support_250km_pct=(
                "deep_training_events_within_250km",
                lambda values: float(
                    (values == 0).mean() * 100.0
                ),
            ),
        )
    )

    sufficient = grouped.loc[
        grouped["records"] >= MIN_EVENTS_10
    ].copy()

    pattern_lookup = (
        cell_min10.set_index("spatial_cell")[
            "reliability_pattern"
        ].to_dict()
    )

    sufficient["reliability_pattern"] = (
        sufficient["spatial_cell"].map(pattern_lookup)
    )

    sufficient["meets_min20"] = (
        sufficient["records"] >= MIN_EVENTS_20
    )

    sufficient = sufficient.sort_values(
        by=["fold", "MAE_km", "records", "spatial_cell"],
        ascending=[True, False, False, True],
    ).reset_index(drop=True)

    sufficient["fold_mae_rank"] = (
        sufficient.groupby("fold").cumcount() + 1
    )

    ordered_columns = [
        "fold",
        "fold_mae_rank",
        "spatial_cell",
        "records",
        "meets_min20",
        "actual_median_km",
        "predicted_median_km",
        "MAE_km",
        "MedAE_km",
        "mean_signed_error_km",
        "underprediction_pct",
        "nearest_deep_training_median_km",
        "deep_training_count_250km_median",
        "no_deep_support_250km_pct",
        "reliability_pattern",
    ]

    return sufficient[ordered_columns]


def summarize_folds(details, cell_fold_df):

    summaries = []

    for fold in sorted(details["fold"].unique()):

        group = cell_fold_df.loc[
            cell_fold_df["fold"] == fold
        ]

        if group.empty:
            summaries.append({
                "fold": int(fold),
                "sufficient_cells_min10": 0,
                "total_events_in_min10_cells": 0,
                "cell_mae_median_km": np.nan,
                "cell_mae_min_km": np.nan,
                "cell_mae_max_km": np.nan,
                "event_weighted_mae_km": np.nan,
                "high_mae_no_nearby_deep_support_cells": 0,
                "high_mae_with_nearby_deep_support_cells": 0,
                "low_mae_limited_support_cells": 0,
                "low_mae_strong_support_cells": 0,
                "moderate_mae_cells": 0,
            })
            continue

        pattern_counts = (
            group["reliability_pattern"].value_counts().to_dict()
        )

        weighted_mae = np.average(
            group["MAE_km"],
            weights=group["records"],
        )

        summaries.append({
            "fold": int(fold),
            "sufficient_cells_min10": int(len(group)),
            "total_events_in_min10_cells": int(
                group["records"].sum()
            ),
            "cell_mae_median_km": float(
                group["MAE_km"].median()
            ),
            "cell_mae_min_km": float(
                group["MAE_km"].min()
            ),
            "cell_mae_max_km": float(
                group["MAE_km"].max()
            ),
            "event_weighted_mae_km": float(weighted_mae),
            "high_mae_no_nearby_deep_support_cells": int(
                pattern_counts.get(
                    "high_mae_no_nearby_deep_support", 0
                )
            ),
            "high_mae_with_nearby_deep_support_cells": int(
                pattern_counts.get(
                    "high_mae_with_nearby_deep_support", 0
                )
            ),
            "low_mae_limited_support_cells": int(
                pattern_counts.get("low_mae_limited_support", 0)
            ),
            "low_mae_strong_support_cells": int(
                pattern_counts.get("low_mae_strong_support", 0)
            ),
            "moderate_mae_cells": int(
                pattern_counts.get("moderate_mae", 0)
            ),
        })

    return summaries


# ============================================================
# 6. CORRELATION ANALYSIS
# ============================================================

def assess_correlation_appropriateness(
    subset_name,
    predictor_name,
    x,
    y,
):
    """
    Provide descriptive guidance.

    Skewness alone does not make Pearson's coefficient invalid.
    Linearity, outliers, sample size, ties, and spatial dependence
    must also be considered.
    """
    n = len(x)

    unique_x = int(pd.Series(x).nunique())
    unique_y = int(pd.Series(y).nunique())

    skew = (
        float(stats.skew(x, bias=False))
        if n >= 3 and unique_x > 2
        else np.nan
    )

    pct_at_100 = float(
        (x == 100.0).mean() * 100.0
    ) if n else np.nan

    pct_at_zero = float(
        (x == 0.0).mean() * 100.0
    ) if n else np.nan

    notes = [
        "Cell-level descriptive association only.",
        "Neighboring geographic cells may be spatially dependent.",
        "Correlation p-values should not be interpreted as "
        "confirmatory significance tests.",
    ]

    if n < 3:
        notes.append(
            "Very few valid cell pairs; correlation is unstable."
        )

    if unique_x < 2 or unique_y < 2:
        notes.append(
            "At least one variable is constant; correlation is undefined."
        )

    if predictor_name == "underprediction_pct":
        notes.append(
            f"{pct_at_100:.1f}% of cells are at the 100% ceiling; "
            "many tied values limit correlation interpretation."
        )

    if predictor_name == "deep_training_count_250km_median":
        notes.append(
            f"Support counts include {pct_at_zero:.1f}% zero values; "
            "inspect skewness and influential high-count cells."
        )

    if np.isfinite(skew) and abs(skew) >= 1.5:
        notes.append(
            f"Predictor is strongly skewed (skewness={skew:.2f}); "
            "inspect outliers and consider Spearman alongside Pearson."
        )

    pearson_ok = (
        n >= 3
        and unique_x > 1
        and unique_y > 1
    )

    spearman_ok = (
        n >= 3
        and unique_x > 1
        and unique_y > 1
    )

    return (
        pearson_ok,
        spearman_ok,
        skew,
        unique_x,
        "; ".join(notes),
    )


def compute_correlations(subsets):

    predictors = [
        "nearest_deep_training_median_km",
        "deep_training_count_250km_median",
        "underprediction_pct",
    ]

    rows = []

    for subset_name, df in subsets:

        for predictor in predictors:

            x_all = df[predictor].to_numpy(dtype=float)
            y_all = df["MAE_km"].to_numpy(dtype=float)

            valid = (
                np.isfinite(x_all)
                & np.isfinite(y_all)
            )

            x = x_all[valid]
            y = y_all[valid]

            n = len(x)

            pearson_r = np.nan
            pearson_p = np.nan
            spearman_rho = np.nan
            spearman_p = np.nan

            if (
                n >= 3
                and np.unique(x).size > 1
                and np.unique(y).size > 1
            ):
                pearson_result = stats.pearsonr(y, x)
                spearman_result = stats.spearmanr(y, x)

                pearson_r = float(pearson_result.statistic)
                pearson_p = float(pearson_result.pvalue)

                spearman_rho = float(spearman_result.statistic)
                spearman_p = float(spearman_result.pvalue)

            (
                pearson_ok,
                spearman_ok,
                x_skew,
                x_unique,
                note,
            ) = assess_correlation_appropriateness(
                subset_name,
                predictor,
                x,
                y,
            )

            rows.append({
                "subset": subset_name,
                "n_cells_available": int(len(df)),
                "n_valid_pairs": int(n),
                "target_metric": "MAE_km",
                "predictor_metric": predictor,
                "pearson_r": pearson_r,
                "pearson_p_value": pearson_p,
                "pearson_computable": bool(pearson_ok),
                "spearman_rho": spearman_rho,
                "spearman_p_value": spearman_p,
                "spearman_computable": bool(spearman_ok),
                "predictor_min": (
                    float(np.min(x)) if n else np.nan
                ),
                "predictor_median": (
                    float(np.median(x)) if n else np.nan
                ),
                "predictor_max": (
                    float(np.max(x)) if n else np.nan
                ),
                "predictor_skewness": x_skew,
                "predictor_unique_values": int(x_unique),
                "appropriateness_note": note,
            })

    return pd.DataFrame(rows)


# ============================================================
# 7. OUTPUT HELPERS
# ============================================================

def save_csv(df, filename):

    path = OUTPUT_DIR / filename

    df.to_csv(path, index=False)

    print(f"Saved: {path.relative_to(ROOT)}")

    return path


def safe_range_text(df, column):

    if df.empty:
        return "No cells meet this event-count threshold."

    return (
        f"{df[column].min():.1f} to "
        f"{df[column].max():.1f} km "
        f"(median: {df[column].median():.1f} km)"
    )


# ============================================================
# 8. SUMMARY REPORT
# ============================================================

def print_concise_summary(
    cell_all,
    cell_min10,
    cell_min20,
    fold_summaries,
    correlations,
):

    print("\n" + "=" * 88)
    print("DEEP SPATIAL CELL RELIABILITY SUMMARY")
    print("DESCRIPTIVE SPATIAL OOF ANALYSIS ONLY")
    print("=" * 88)

    print(f"Total cells: {len(cell_all)}")
    print(f"Cells >= 10 events: {len(cell_min10)}")
    print(f"Cells >= 20 events: {len(cell_min20)}")

    print(
        "\nMAE range for cells >= 10 events: "
        + safe_range_text(cell_min10, "MAE_km")
    )

    columns = [
        "mae_rank",
        "spatial_cell",
        "fold",
        "records",
        "MAE_km",
        "nearest_deep_training_median_km",
        "deep_training_count_250km_median",
        "no_deep_support_250km_pct",
    ]

    print("\nTop 5 Highest-MAE Cells (>= 10 events):")

    if cell_min10.empty:
        print("No cells meet the minimum 10-event threshold.")
    else:
        print(
            cell_min10.head(5)[columns].to_string(index=False)
        )

    print("\nTop 5 Highest-MAE Cells (>= 20 events):")

    if cell_min20.empty:
        print("No cells meet the minimum 20-event threshold.")
    else:
        print(
            cell_min20.head(5)[columns].to_string(index=False)
        )

    print("\nCell Reliability Patterns (>= 10 events):")

    if cell_min10.empty:
        print("No qualifying cells.")
    else:
        for pattern, group in cell_min10.groupby(
            "reliability_pattern"
        ):
            print(
                f"  - {pattern}: {len(group)} cells"
            )

    print("\nFold-Level Consistency:")

    fold_df = pd.DataFrame(fold_summaries)

    if fold_df.empty:
        print("No fold summaries available.")
    else:
        print(
            fold_df[
                [
                    "fold",
                    "sufficient_cells_min10",
                    "total_events_in_min10_cells",
                    "cell_mae_median_km",
                    "event_weighted_mae_km",
                ]
            ].to_string(index=False)
        )

    print("\nCorrelations with Cell MAE (min10_cells):")

    corr10 = correlations.loc[
        correlations["subset"] == "min10_cells"
    ]

    if corr10.empty:
        print("No correlation results.")
    else:
        for _, row in corr10.iterrows():
            print(
                f"  - {row['predictor_metric']}: "
                f"n={row['n_valid_pairs']}, "
                f"Pearson r={row['pearson_r']:.3f}, "
                f"Spearman rho={row['spearman_rho']:.3f}"
            )

    print("\nInterpretive Limitations:")

    print(
        "  - Cell-level sample sizes may be small."
    )
    print(
        "  - Neighboring 5x5 degree cells may share geographic "
        "and tectonic characteristics."
    )
    print(
        "  - Cell-level correlations can hide variation among "
        "individual earthquake events."
    )
    print(
        "  - Underprediction percentages may have ceiling clustering."
    )
    print(
        "  - Correlations are descriptive associations, not proof "
        "of causation."
    )
    print(
        "  - Spatial OOF results do not establish final temporal "
        "test performance."
    )

    print("=" * 88)


# ============================================================
# 9. MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 88)
    print("TREMORLENS ML - DEEP SPATIAL CELL RELIABILITY ANALYSIS")
    print("=" * 88)

    details, cell_summary = load_and_validate_inputs()

    print(
        f"\nLoaded {len(details):,} deep OOF events across "
        f"{len(cell_summary):,} geographic cells."
    )

    # Cell-level tables
    cell_all = build_cell_reliability_table(
        cell_summary,
        details,
    )

    cell_min10 = rank_subset(
        cell_all,
        MIN_EVENTS_10,
    )

    cell_min20 = rank_subset(
        cell_all,
        MIN_EVENTS_20,
    )

    # Fold-level analysis
    cell_fold_df = build_cell_fold_table(
        details,
        cell_min10,
    )

    fold_summaries = summarize_folds(
        details,
        cell_fold_df,
    )

    # Correlation analysis
    correlations = compute_correlations([
        ("min10_cells", cell_min10),
        ("min20_cells", cell_min20),
        ("all_cells", cell_all),
    ])

    # Save CSV outputs
    save_csv(
        cell_all,
        "cell_reliability_all.csv",
    )

    save_csv(
        cell_min10,
        "cell_reliability_min10.csv",
    )

    save_csv(
        cell_min20,
        "cell_reliability_min20.csv",
    )

    save_csv(
        cell_fold_df,
        "cell_fold_reliability.csv",
    )

    save_csv(
        correlations,
        "correlation_analysis.csv",
    )

    # Pattern breakdown
    pattern_breakdown = {}

    for pattern, group in cell_min10.groupby(
        "reliability_pattern"
    ):
        pattern_breakdown[pattern] = {
            "cell_count": int(len(group)),
            "cells": group["spatial_cell"].tolist(),
            "mae_min_km": float(group["MAE_km"].min()),
            "mae_max_km": float(group["MAE_km"].max()),
        }

    # Dynamic correlation limitations
    min10_underprediction = (
        cell_min10["underprediction_pct"]
        if not cell_min10.empty
        else pd.Series(dtype=float)
    )

    ceiling_cells = int(
        (min10_underprediction == 100.0).sum()
    )

    manifest = {
        "analysis_type": (
            "descriptive_spatial_oof_cell_reliability"
        ),
        "models_trained": False,
        "hyperparameter_tuning_performed": False,
        "final_test_accessed": False,
        "source_data_or_input_reports_modified": False,
        "new_output_reports_created": True,
        "spatial_cells_or_folds_regenerated": False,
        "inputs": {
            "deep_event_support_details": str(
                DETAILS_PATH.relative_to(ROOT)
            ),
            "error_by_geographic_cell": str(
                CELL_SUMMARY_PATH.relative_to(ROOT)
            ),
        },
        "thresholds": {
            "min_events_primary": MIN_EVENTS_10,
            "min_events_sensitivity": MIN_EVENTS_20,
            "support_radius_km": SUPPORT_RADIUS_KM,
            "high_mae_threshold_km": HIGH_MAE_THRESHOLD_KM,
            "low_mae_threshold_km": LOW_MAE_THRESHOLD_KM,
            "limited_support_max_median_count": (
                LIMITED_SUPPORT_MAX_MEDIAN_COUNT
            ),
            "limited_support_min_no_support_pct": (
                LIMITED_SUPPORT_MIN_NO_SUPPORT_PCT
            ),
        },
        "counts": {
            "total_deep_oof_events": int(len(details)),
            "total_cells": int(len(cell_all)),
            "cells_min10": int(len(cell_min10)),
            "cells_min20": int(len(cell_min20)),
            "cell_fold_groups_min10": int(len(cell_fold_df)),
            "min10_cells_with_100pct_underprediction": (
                ceiling_cells
            ),
        },
        "min10_pattern_breakdown": pattern_breakdown,
        "fold_consistency_summary": fold_summaries,
        "correlation_limitations": [
            (
                "Correlation results are descriptive cell-level "
                "associations."
            ),
            (
                "Small numbers of geographic cells can make "
                "correlations unstable."
            ),
            (
                "Neighboring 5x5 degree cells may be spatially "
                "dependent."
            ),
            (
                "Cell-level aggregation can hide within-cell "
                "variation."
            ),
            (
                "Ceiling clustering and tied values can limit "
                "correlation interpretation."
            ),
            (
                "Correlation p-values are not confirmatory "
                "significance tests under spatial dependence."
            ),
            (
                "No causal conclusion can be drawn from these "
                "descriptive associations."
            ),
        ],
        "outputs": {
            "cell_reliability_all": (
                "reports/deep_spatial_cell_reliability/"
                "cell_reliability_all.csv"
            ),
            "cell_reliability_min10": (
                "reports/deep_spatial_cell_reliability/"
                "cell_reliability_min10.csv"
            ),
            "cell_reliability_min20": (
                "reports/deep_spatial_cell_reliability/"
                "cell_reliability_min20.csv"
            ),
            "cell_fold_reliability": (
                "reports/deep_spatial_cell_reliability/"
                "cell_fold_reliability.csv"
            ),
            "correlation_analysis": (
                "reports/deep_spatial_cell_reliability/"
                "correlation_analysis.csv"
            ),
            "analysis_manifest": (
                "reports/deep_spatial_cell_reliability/"
                "analysis_manifest.json"
            ),
        },
    }

    manifest_path = OUTPUT_DIR / "analysis_manifest.json"

    with open(
        manifest_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            manifest,
            file,
            indent=4,
            allow_nan=True,
        )

    print(
        f"Saved: {manifest_path.relative_to(ROOT)}"
    )

    print_concise_summary(
        cell_all=cell_all,
        cell_min10=cell_min10,
        cell_min20=cell_min20,
        fold_summaries=fold_summaries,
        correlations=correlations,
    )

    print("\nFINAL CHECKS")
    print("-" * 50)
    print("Final test accessed: NO")
    print("Models trained: NO")
    print("Hyperparameter tuning: NO")
    print("Existing input reports modified: NO")
    print("New diagnostic outputs created: YES")
    print("Spatial cells or folds regenerated: NO")
    print("\nAnalysis completed successfully.")


if __name__ == "__main__":
    main()


"""
TremorLens ML - Paired Spatial OOF Model Comparison

Compares Experiment A Random Forest against Geographic KNN on the exact
same spatial out-of-fold events.

Uses development OOF predictions only.
Does NOT train/tune models and does NOT load the final temporal test set.

Run from project root:
    python scripts/compare_spatial_oof_models.py
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SPATIAL_DIR = ROOT / "reports" / "spatial_validation"

RF_PATH = (
    SPATIAL_DIR
    / "experiment_A_random_forest_spatial_oof_predictions.csv"
)
BASELINE_PATH = (
    SPATIAL_DIR
    / "spatial_baseline_oof_predictions.csv"
)

OUTPUT_DIR = ROOT / "reports" / "paired_spatial_model_comparison"

DEEP_THRESHOLD_KM = 300.0
MIN_CELL_EVENTS = 10

BOOTSTRAP_REPS = 2000
RANDOM_SEED = 42

KEYS = ["event_id", "fold"]


def require_columns(
    df: pd.DataFrame,
    columns: list[str],
    label: str,
) -> None:
    missing = sorted(set(columns) - set(df.columns))

    if missing:
        raise ValueError(
            f"{label} is missing required columns: {missing}"
        )


def sha256_file(path: Path) -> str:
    """Calculate the SHA-256 checksum of an input file."""
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def validate_prediction_data(
    df: pd.DataFrame,
    label: str,
    actual_column: str,
    predicted_column: str,
) -> None:
    """Validate event identifiers, folds, actual values and predictions."""

    if df["event_id"].isna().any():
        raise ValueError(f"{label} contains missing event IDs.")

    df["event_id"] = df["event_id"].astype(str).str.strip()

    if df["event_id"].eq("").any():
        raise ValueError(f"{label} contains empty event IDs.")

    fold_values = pd.to_numeric(df["fold"], errors="coerce")

    if fold_values.isna().any():
        raise ValueError(f"{label} contains invalid fold values.")

    if not np.isfinite(fold_values.to_numpy(dtype=float)).all():
        raise ValueError(f"{label} contains non-finite fold values.")

    if not np.equal(
        fold_values.to_numpy(dtype=float),
        np.floor(fold_values.to_numpy(dtype=float)),
    ).all():
        raise ValueError(f"{label} contains non-integer fold values.")

    df["fold"] = fold_values.astype(int)

    if (df["fold"] <= 0).any():
        raise ValueError(f"{label} contains non-positive fold IDs.")

    for column in [actual_column, predicted_column]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

        values = df[column].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                f"{label} contains missing or non-finite values "
                f"in '{column}'."
            )

    # Actual catalogue depths may be negative.
    # Predictions, however, must be non-negative.
    if (df[predicted_column] < 0).any():
        raise ValueError(
            f"{label} contains negative predicted depths."
        )


def metric_row(
    group: pd.DataFrame,
    label: str,
) -> dict:
    """Calculate paired metrics on an identical event subset."""

    n = len(group)

    if n == 0:
        raise ValueError(
            f"Cannot calculate metrics for empty group: {label}"
        )

    rf_error = group["rf_absolute_error_km"].to_numpy(
        dtype=float
    )

    knn_error = group["knn_absolute_error_km"].to_numpy(
        dtype=float
    )

    rf_signed = (
        group["rf_predicted_depth_km"].to_numpy(dtype=float)
        - group["actual_depth_km"].to_numpy(dtype=float)
    )

    knn_signed = (
        group["knn_predicted_depth_km"].to_numpy(dtype=float)
        - group["actual_depth_km"].to_numpy(dtype=float)
    )

    return {
        "group": label,
        "n_events": int(n),

        "rf_mae_km": float(np.mean(rf_error)),
        "knn_mae_km": float(np.mean(knn_error)),

        "mae_difference_rf_minus_knn_km": float(
            np.mean(rf_error - knn_error)
        ),

        "rf_medae_km": float(np.median(rf_error)),
        "knn_medae_km": float(np.median(knn_error)),

        "rf_p90_absolute_error_km": float(
            np.quantile(rf_error, 0.90)
        ),
        "knn_p90_absolute_error_km": float(
            np.quantile(knn_error, 0.90)
        ),

        "rf_p95_absolute_error_km": float(
            np.quantile(rf_error, 0.95)
        ),
        "knn_p95_absolute_error_km": float(
            np.quantile(knn_error, 0.95)
        ),

        "rf_within_20km_pct": float(
            np.mean(rf_error <= 20.0) * 100.0
        ),
        "knn_within_20km_pct": float(
            np.mean(knn_error <= 20.0) * 100.0
        ),

        "rf_mean_signed_error_km": float(
            np.mean(rf_signed)
        ),
        "knn_mean_signed_error_km": float(
            np.mean(knn_signed)
        ),

        "rf_better_events": int(
            np.sum(rf_error < knn_error)
        ),
        "knn_better_events": int(
            np.sum(knn_error < rf_error)
        ),
        "tied_events": int(
            np.sum(
                np.isclose(
                    rf_error,
                    knn_error,
                    atol=1e-12,
                )
            )
        ),
    }


def bootstrap_mae_difference(
    group: pd.DataFrame,
    rng: np.random.Generator,
) -> dict:
    """
    Paired event-level bootstrap CI for mean(RF error - KNN error).

    This is an exploratory event-level interval. It does not account
    for spatial dependence between nearby earthquake events.
    """

    differences = (
        group["rf_absolute_error_km"].to_numpy(dtype=float)
        - group["knn_absolute_error_km"].to_numpy(dtype=float)
    )

    if len(differences) == 0:
        return {
            "paired_mae_difference_bootstrap_95ci_low_km": None,
            "paired_mae_difference_bootstrap_95ci_high_km": None,
        }

    estimates = np.empty(
        BOOTSTRAP_REPS,
        dtype=float,
    )

    n = len(differences)

    for i in range(BOOTSTRAP_REPS):
        sample_idx = rng.integers(
            0,
            n,
            size=n,
        )

        estimates[i] = np.mean(
            differences[sample_idx]
        )

    low, high = np.quantile(
        estimates,
        [0.025, 0.975],
    )

    return {
        "paired_mae_difference_bootstrap_95ci_low_km": float(
            low
        ),
        "paired_mae_difference_bootstrap_95ci_high_km": float(
            high
        ),
    }


def main() -> None:
    print("=" * 88)
    print("TREMORLENS ML - PAIRED SPATIAL OOF MODEL COMPARISON")
    print("=" * 88)

    print("Development spatial OOF predictions only.")
    print(
        "No model training, no hyperparameter tuning, "
        "no final-test access.\n"
    )

    if not RF_PATH.exists():
        raise FileNotFoundError(
            f"Random Forest prediction file not found: {RF_PATH}"
        )

    if not BASELINE_PATH.exists():
        raise FileNotFoundError(
            f"Spatial baseline prediction file not found: {BASELINE_PATH}"
        )

    print("[1] Loading existing prediction files...")

    rf = pd.read_csv(RF_PATH)
    baseline = pd.read_csv(BASELINE_PATH)

    require_columns(
        rf,
        KEYS + [
            "spatial_cell",
            "actual_depth_km",
            "predicted_depth_km",
            "absolute_error_km",
        ],
        "Random Forest OOF file",
    )

    require_columns(
        baseline,
        KEYS + [
            "model",
            "actual_depth_km",
            "predicted_depth_km",
        ],
        "Spatial baseline OOF file",
    )

    # Select only the Geographic KNN baseline.
    knn = baseline.loc[
        baseline["model"].eq("Geographic KNN")
    ].copy()

    if knn.empty:
        raise ValueError(
            "No rows found for model='Geographic KNN'."
        )

    print(f"Random Forest rows: {len(rf):,}")
    print(f"Geographic KNN rows: {len(knn):,}")

    print("\n[2] Validating input prediction data...")

    validate_prediction_data(
        rf,
        "Random Forest OOF file",
        "actual_depth_km",
        "predicted_depth_km",
    )

    validate_prediction_data(
        knn,
        "Geographic KNN OOF file",
        "actual_depth_km",
        "predicted_depth_km",
    )

    if rf.duplicated(KEYS).any():
        raise ValueError(
            "Random Forest file contains duplicate event_id/fold rows."
        )

    if knn.duplicated(KEYS).any():
        raise ValueError(
            "Geographic KNN contains duplicate event_id/fold rows."
        )

    if rf["spatial_cell"].isna().any():
        raise ValueError(
            "Random Forest file contains missing spatial_cell values."
        )

    rf["spatial_cell"] = (
        rf["spatial_cell"].astype(str).str.strip()
    )

    if rf["spatial_cell"].eq("").any():
        raise ValueError(
            "Random Forest file contains empty spatial_cell values."
        )

    # Validate the stored RF error column.
    rf["absolute_error_km"] = pd.to_numeric(
        rf["absolute_error_km"],
        errors="coerce",
    )

    rf_source_errors = rf[
        "absolute_error_km"
    ].to_numpy(dtype=float)

    if not np.isfinite(rf_source_errors).all():
        raise ValueError(
            "Random Forest source absolute errors contain "
            "missing or non-finite values."
        )

    if (rf["absolute_error_km"] < 0).any():
        raise ValueError(
            "Random Forest source absolute errors contain negative values."
        )

    print("Input numeric checks passed.")
    print("Fold identifiers validated.")
    print("Spatial cell values validated.")

    print("\n[3] Performing strict one-to-one event/fold pairing...")

    rf = rf.rename(
        columns={
            "actual_depth_km": "rf_actual_depth_km",
            "predicted_depth_km": "rf_predicted_depth_km",
            "absolute_error_km": "rf_source_absolute_error_km",
        }
    )

    knn = knn.rename(
        columns={
            "actual_depth_km": "knn_actual_depth_km",
            "predicted_depth_km": "knn_predicted_depth_km",
        }
    )

    paired = rf.merge(
        knn[
            KEYS + [
                "knn_actual_depth_km",
                "knn_predicted_depth_km",
            ]
        ],
        on=KEYS,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    unmatched = paired["_merge"].ne("both")
    unmatched_count = int(unmatched.sum())

    if unmatched_count:
        counts = (
            paired.loc[unmatched, "_merge"]
            .value_counts()
            .to_dict()
        )

        raise ValueError(
            "Prediction files do not contain identical event/fold keys. "
            f"Unmatched rows={unmatched_count}; details={counts}"
        )

    paired = paired.drop(columns="_merge")

    # Confirm that both models use the same actual target.
    actual_match = np.isclose(
        paired["rf_actual_depth_km"].to_numpy(dtype=float),
        paired["knn_actual_depth_km"].to_numpy(dtype=float),
        rtol=0.0,
        atol=1e-9,
        equal_nan=False,
    )

    if not actual_match.all():
        raise ValueError(
            "Actual target depths disagree for "
            f"{int((~actual_match).sum())} paired rows."
        )

    paired["actual_depth_km"] = (
        paired["rf_actual_depth_km"].astype(float)
    )

    paired["rf_absolute_error_km"] = (
        paired["rf_predicted_depth_km"]
        - paired["actual_depth_km"]
    ).abs()

    paired["knn_absolute_error_km"] = (
        paired["knn_predicted_depth_km"]
        - paired["actual_depth_km"]
    ).abs()

    paired["rf_minus_knn_absolute_error_km"] = (
        paired["rf_absolute_error_km"]
        - paired["knn_absolute_error_km"]
    )

    # Check the supplied RF error against the recomputed error.
    source_error_match = np.isclose(
        paired["rf_absolute_error_km"].to_numpy(dtype=float),
        paired["rf_source_absolute_error_km"].to_numpy(dtype=float),
        rtol=1e-7,
        atol=1e-7,
    )

    if not source_error_match.all():
        raise ValueError(
            "RF stored absolute_error_km disagrees with recomputed "
            f"values for {int((~source_error_match).sum())} rows."
        )

    if not np.isfinite(
        paired["rf_minus_knn_absolute_error_km"].to_numpy(
            dtype=float
        )
    ).all():
        raise ValueError(
            "Non-finite paired error differences detected."
        )

    # Group actual depths into descriptive bands.
    paired["depth_group"] = pd.cut(
        paired["actual_depth_km"],
        bins=[
            -np.inf, 0, 50, 100, 200, 300,
            400, 500, 550, 600, 650, 700, np.inf,
        ],
        labels=[
            "<=0",
            "(0,50]",
            "(50,100]",
            "(100,200]",
            "(200,300]",
            "(300,400]",
            "(400,500]",
            "(500,550]",
            "(550,600]",
            "(600,650]",
            "(650,700]",
            ">700",
        ],
        right=True,
        include_lowest=True,
    )

    paired["is_deep_event"] = (
        paired["actual_depth_km"] > DEEP_THRESHOLD_KM
    )

    folds = sorted(
        int(value)
        for value in paired["fold"].unique()
    )

    print(f"Paired events: {len(paired):,}")
    print(f"Unmatched rows: {unmatched_count}")
    print(
        "Actual-depth mismatches: "
        f"{int((~actual_match).sum())}"
    )
    print(
        "Spatial cells represented: "
        f"{paired['spatial_cell'].nunique():,}"
    )
    print(f"Folds represented: {folds}")
    print(
        f"Deep events (> {DEEP_THRESHOLD_KM:.0f} km): "
        f"{int(paired['is_deep_event'].sum()):,}"
    )

    print("\n[4] Calculating paired metrics...")

    all_events = paired
    deep_events = paired.loc[
        paired["is_deep_event"]
    ]
    non_deep_events = paired.loc[
        ~paired["is_deep_event"]
    ]

    groups = [
        ("All spatial OOF events", all_events),
        (
            f"Deep events > {DEEP_THRESHOLD_KM:.0f} km",
            deep_events,
        ),
        (
            f"Events <= {DEEP_THRESHOLD_KM:.0f} km",
            non_deep_events,
        ),
    ]

    rng = np.random.default_rng(RANDOM_SEED)

    overall_rows = []

    for label, group in groups:
        row = metric_row(group, label)

        # Calculate a separate interval for each event subset.
        row.update(
            bootstrap_mae_difference(group, rng)
        )

        overall_rows.append(row)

    overall = pd.DataFrame(overall_rows)

    by_fold = pd.DataFrame(
        [
            metric_row(group, f"Fold {fold}")
            for fold, group in paired.groupby(
                "fold",
                sort=True,
            )
        ]
    )

    by_depth = pd.DataFrame(
        [
            metric_row(group, str(depth_group))
            for depth_group, group in paired.groupby(
                "depth_group",
                observed=True,
                sort=False,
            )
        ]
    )

    by_cell_all = pd.DataFrame(
        [
            {
                "spatial_cell": cell,
                **metric_row(group, f"Cell {cell}"),
            }
            for cell, group in paired.groupby(
                "spatial_cell",
                sort=True,
            )
        ]
    )

    by_cell_all = by_cell_all.rename(
        columns={"group": "cell_label"}
    )

    by_cell_min = by_cell_all.loc[
        by_cell_all["n_events"] >= MIN_CELL_EVENTS
    ].copy()

    by_cell_min = by_cell_min.sort_values(
        "mae_difference_rf_minus_knn_km",
        ascending=True,
    )

    # Summarize model wins across cells with sufficient total events.
    if len(by_cell_min):
        cell_win_summary = {
            "minimum_total_events_per_cell": MIN_CELL_EVENTS,
            "eligible_cells": int(len(by_cell_min)),

            "cells_rf_lower_mae": int(
                (
                    by_cell_min[
                        "mae_difference_rf_minus_knn_km"
                    ] < 0
                ).sum()
            ),

            "cells_knn_lower_mae": int(
                (
                    by_cell_min[
                        "mae_difference_rf_minus_knn_km"
                    ] > 0
                ).sum()
            ),

            "cells_tied_mae": int(
                np.isclose(
                    by_cell_min[
                        "mae_difference_rf_minus_knn_km"
                    ],
                    0.0,
                    atol=1e-12,
                ).sum()
            ),

            "median_cell_mae_difference_rf_minus_knn_km": float(
                by_cell_min[
                    "mae_difference_rf_minus_knn_km"
                ].median()
            ),
        }

    else:
        cell_win_summary = {
            "minimum_total_events_per_cell": MIN_CELL_EVENTS,
            "eligible_cells": 0,
            "cells_rf_lower_mae": 0,
            "cells_knn_lower_mae": 0,
            "cells_tied_mae": 0,
            "median_cell_mae_difference_rf_minus_knn_km": None,
        }

    print("\n[5] Saving reports...")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    paired_columns = [
        "row_index",
        "event_id",
        "event_time",
        "latitude",
        "longitude",
        "spatial_cell",
        "fold",
        "actual_depth_km",
        "rf_predicted_depth_km",
        "knn_predicted_depth_km",
        "rf_absolute_error_km",
        "knn_absolute_error_km",
        "rf_minus_knn_absolute_error_km",
        "depth_group",
        "is_deep_event",
    ]

    available_columns = [
        column
        for column in paired_columns
        if column in paired.columns
    ]

    paired[available_columns].to_csv(
        OUTPUT_DIR / "paired_event_predictions.csv",
        index=False,
    )

    overall.to_csv(
        OUTPUT_DIR / "overall_comparison.csv",
        index=False,
    )

    by_fold.to_csv(
        OUTPUT_DIR / "comparison_by_fold.csv",
        index=False,
    )

    by_depth.to_csv(
        OUTPUT_DIR / "comparison_by_actual_depth_band.csv",
        index=False,
    )

    by_cell_all.to_csv(
        OUTPUT_DIR / "comparison_by_spatial_cell_all.csv",
        index=False,
    )

    by_cell_min.to_csv(
        OUTPUT_DIR
        / f"comparison_by_spatial_cell_min{MIN_CELL_EVENTS}.csv",
        index=False,
    )

    # Save checksums so the exact input files can be identified later.
    rf_sha256 = sha256_file(RF_PATH)
    baseline_sha256 = sha256_file(BASELINE_PATH)

    manifest = {
        "analysis": (
            "Paired spatial out-of-fold comparison: "
            "Experiment A Random Forest vs Geographic KNN"
        ),

        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "random_forest_input": str(
            RF_PATH.relative_to(ROOT)
        ),

        "baseline_input": str(
            BASELINE_PATH.relative_to(ROOT)
        ),

        "input_sha256": {
            "random_forest": rf_sha256,
            "geographic_knn_baseline": baseline_sha256,
        },

        "selected_baseline_model": "Geographic KNN",
        "join_keys": KEYS,
        "join_validation": "one_to_one",

        "paired_event_count": int(len(paired)),
        "unmatched_rows": unmatched_count,
        "actual_depth_mismatches": int(
            (~actual_match).sum()
        ),

        "spatial_cell_count": int(
            paired["spatial_cell"].nunique()
        ),

        "folds": folds,

        "deep_threshold_km_exclusive": DEEP_THRESHOLD_KM,
        "deep_event_count": int(
            paired["is_deep_event"].sum()
        ),

        "minimum_total_cell_events_for_cell_summary": (
            MIN_CELL_EVENTS
        ),

        "bootstrap_repetitions": BOOTSTRAP_REPS,
        "bootstrap_seed": RANDOM_SEED,

        "bootstrap_method": "paired_event_level_percentile_bootstrap",
        "bootstrap_spatial_dependence_accounted_for": False,

        "final_test_accessed": False,
        "models_retrained": False,
        "hyperparameters_tuned": False,

        "cell_win_summary_min10": cell_win_summary,

        "interpretation_note": (
            "Negative MAE difference means Random Forest has lower "
            "absolute error; positive means Geographic KNN has lower "
            "absolute error. Cell-level summaries are descriptive and "
            "depend on cell sample size. Bootstrap intervals are "
            "exploratory event-level intervals and do not account for "
            "spatial dependence between nearby events. They should not "
            "be interpreted as definitive spatially independent "
            "confidence intervals."
        ),
    }

    with (
        OUTPUT_DIR / "comparison_manifest.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(
            manifest,
            file,
            indent=2,
        )

    print("\n" + "=" * 88)
    print("OVERALL COMPARISON")
    print("=" * 88)

    display_columns = [
        "group",
        "n_events",
        "rf_mae_km",
        "knn_mae_km",
        "mae_difference_rf_minus_knn_km",
        "rf_medae_km",
        "knn_medae_km",
        "rf_within_20km_pct",
        "knn_within_20km_pct",
        "rf_better_events",
        "knn_better_events",
        "tied_events",
    ]

    print(
        overall[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )

    print(
        "\nPAIRED EVENT-LEVEL BOOTSTRAP 95% CI "
        "(RF - KNN)"
    )

    ci_columns = [
        "group",
        "paired_mae_difference_bootstrap_95ci_low_km",
        "paired_mae_difference_bootstrap_95ci_high_km",
    ]

    print(
        overall[ci_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )

    print(
        "\nNote: Bootstrap intervals are exploratory and "
        "do not account for spatial dependence."
    )

    print(
        "\nCELL WIN SUMMARY "
        "(cells with at least 10 total events)"
    )

    print(
        json.dumps(
            cell_win_summary,
            indent=2,
        )
    )

    print(f"\nSaved outputs to: {OUTPUT_DIR}")

    print("Final test accessed: False")
    print("Models retrained: False")
    print("Hyperparameters tuned: False")
    print("\nCompleted successfully.")


if __name__ == "__main__":
    main()

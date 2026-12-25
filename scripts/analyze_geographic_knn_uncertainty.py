
from pathlib import Path
import json
import math
import hashlib
from datetime import datetime, timezone

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT
    / "reports"
    / "spatial_validation"
    / "spatial_baseline_oof_predictions.csv"
)

OUTPUT_DIR = (
    ROOT
    / "reports"
    / "geographic_knn_uncertainty"
)

MODEL = "Geographic KNN"

COVERAGES = [0.80, 0.90, 0.95]

DEEP_THRESHOLD = 300.0

BANDS = [
    ("0-50 km", 0, 50),
    ("50-100 km", 50, 100),
    ("100-200 km", 100, 200),
    ("200-300 km", 200, 300),
    ("300-400 km", 300, 400),
    ("400-500 km", 400, 500),
    ("500-550 km", 500, 550),
    ("550-600 km", 550, 600),
    ("600-650 km", 600, 650),
    ("650-700 km", 650, 700),
    (">700 km", 700, np.inf),
]


def finite_sample_quantile(errors, coverage):
    errors = np.asarray(errors, dtype=float)

    if len(errors) == 0:
        raise ValueError(
            "Cannot calculate a quantile from empty residuals."
        )

    if not np.isfinite(errors).all():
        raise ValueError(
            "Residuals contain non-finite values."
        )

    if not 0 < coverage < 1:
        raise ValueError(
            "Coverage must be between 0 and 1."
        )

    rank = min(
        max(
            int(math.ceil((len(errors) + 1) * coverage)),
            1,
        ),
        len(errors),
    )

    return float(
        np.partition(errors, rank - 1)[rank - 1]
    )


def interval_metrics(actual, predicted, q):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if len(actual) != len(predicted):
        raise ValueError(
            "Actual and predicted arrays have different lengths."
        )

    if len(actual) == 0:
        return {
            "n": 0,
            "empirical_coverage_pct": np.nan,
            "mean_interval_width_km": float(2 * q),
            "mean_absolute_error_km": np.nan,
            "median_absolute_error_km": np.nan,
            "mean_signed_error_km": np.nan,
        }

    if (
        not np.isfinite(actual).all()
        or not np.isfinite(predicted).all()
    ):
        raise ValueError(
            "Actual or predicted values contain non-finite values."
        )

    covered = (
        (actual >= predicted - q)
        & (actual <= predicted + q)
    )

    return {
        "n": int(len(actual)),
        "empirical_coverage_pct": float(
            covered.mean() * 100
        ),
        "mean_interval_width_km": float(2 * q),
        "mean_absolute_error_km": float(
            np.mean(np.abs(actual - predicted))
        ),
        "median_absolute_error_km": float(
            np.median(np.abs(actual - predicted))
        ),
        "mean_signed_error_km": float(
            np.mean(predicted - actual)
        ),
    }


def depth_band(depth):
    for label, low, high in BANDS:
        if low <= depth < high:
            return label

    return "Outside defined bands"


def validate_input(df):
    required = [
        "event_id",
        "fold",
        "model",
        "actual_depth_km",
        "predicted_depth_km",
    ]

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    selected = df.loc[
        df["model"] == MODEL,
        required,
    ].copy()

    if selected.empty:
        raise ValueError(
            f"No rows found for model: {MODEL}"
        )

    if selected["event_id"].isna().any():
        raise ValueError(
            "Missing event IDs."
        )

    if not selected["event_id"].is_unique:
        raise ValueError(
            "Duplicate event IDs in Geographic KNN OOF rows."
        )

    for column in [
        "fold",
        "actual_depth_km",
        "predicted_depth_km",
    ]:
        selected[column] = pd.to_numeric(
            selected[column],
            errors="coerce",
        )

        values = selected[column].to_numpy(
            dtype=float
        )

        if not np.isfinite(values).all():
            raise ValueError(
                f"Missing or non-finite values in {column}."
            )

    if (
        (selected["fold"] < 1)
        | (selected["fold"] % 1 != 0)
    ).any():
        raise ValueError(
            "Fold values must be positive whole numbers."
        )

    selected["fold"] = selected["fold"].astype(int)

    if selected["fold"].nunique() < 2:
        raise ValueError(
            "At least two spatial folds are required."
        )

    # Negative actual catalogue depths are preserved.
    # The source catalogue contains some negative values.
    # They must not be silently removed or altered.

    if (selected["predicted_depth_km"] < 0).any():
        raise ValueError(
            "Negative predicted depth values found."
        )

    return selected


def main():
    print("=" * 82)
    print("TREMORLENS ML - GEOGRAPHIC KNN UNCERTAINTY DIAGNOSTICS")
    print("=" * 82)

    print(
        "Existing spatial OOF predictions only; "
        "no training, tuning, or final-test access."
    )

    # ----------------------------------------------------------
    # 1. Load and validate input
    # ----------------------------------------------------------

    print("\n[1] Loading and validating OOF predictions...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    input_hash = hashlib.sha256(
        INPUT_FILE.read_bytes()
    ).hexdigest()

    raw = pd.read_csv(INPUT_FILE)

    df = validate_input(raw)

    df["absolute_error_km"] = np.abs(
        df["actual_depth_km"]
        - df["predicted_depth_km"]
    )

    df["signed_error_km"] = (
        df["predicted_depth_km"]
        - df["actual_depth_km"]
    )

    df["actual_depth_band"] = (
        df["actual_depth_km"].apply(depth_band)
    )

    folds = sorted(
        df["fold"].unique().tolist()
    )

    print("OOF rows:", len(df))
    print("Unique IDs:", df["event_id"].nunique())
    print("Folds:", folds)

    print(
        "Negative actual depth records:",
        int((df["actual_depth_km"] < 0).sum()),
    )

    print(
        "Deep events (>300 km):",
        int(
            (
                df["actual_depth_km"] > DEEP_THRESHOLD
            ).sum()
        ),
    )

    # ----------------------------------------------------------
    # 2. Pooled residual quantiles
    # ----------------------------------------------------------

    print("\n[2] Calculating pooled residual quantiles...")

    errors = df["absolute_error_km"].to_numpy()

    pooled_q_rows = []
    pooled_overall_rows = []

    for coverage in COVERAGES:

        q = finite_sample_quantile(
            errors,
            coverage,
        )

        metrics = interval_metrics(
            df["actual_depth_km"],
            df["predicted_depth_km"],
            q,
        )

        pooled_q_rows.append({
            "nominal_coverage_pct": coverage * 100,
            "calibration_n": len(errors),
            "interval_half_width_km": q,
            "interval_width_km": 2 * q,
            "interpretation": (
                "Descriptive only: same OOF records "
                "calibrate and assess."
            ),
        })

        pooled_overall_rows.append({
            "nominal_coverage_pct": coverage * 100,
            "interval_half_width_km": q,
            **metrics,
        })

        print(
            f"Pooled {coverage:.0%}: "
            f"+/-{q:.2f} km; "
            f"empirical coverage "
            f"{metrics['empirical_coverage_pct']:.2f}%"
        )

    # ----------------------------------------------------------
    # 3. Pooled interval coverage by depth band
    # ----------------------------------------------------------

    print(
        "\n[3] Calculating pooled coverage by depth band..."
    )

    pooled_band_rows = []

    for band, group in df.groupby(
        "actual_depth_band",
        sort=False,
    ):

        for coverage in COVERAGES:

            q = finite_sample_quantile(
                errors,
                coverage,
            )

            pooled_band_rows.append({
                "actual_depth_band": band,
                "nominal_coverage_pct": coverage * 100,
                "calibration_n": len(errors),
                "interval_half_width_km": q,
                **interval_metrics(
                    group["actual_depth_km"],
                    group["predicted_depth_km"],
                    q,
                ),
                "interpretation": (
                    "Pooled calibration residuals; "
                    "descriptive subgroup assessment only."
                ),
            })

    # ----------------------------------------------------------
    # 4. Cross-fold calibration
    # ----------------------------------------------------------

    print("\n[4] Performing cross-fold calibration diagnostics...")

    cross_rows = []
    cross_band_rows = []

    for held_fold in folds:

        cal = df.loc[
            df["fold"] != held_fold
        ]

        test = df.loc[
            df["fold"] == held_fold
        ]

        if cal.empty or test.empty:
            raise ValueError(
                f"Empty calibration or assessment data for fold {held_fold}."
            )

        for coverage in COVERAGES:

            q = finite_sample_quantile(
                cal["absolute_error_km"],
                coverage,
            )

            cross_rows.append({
                "assessed_fold": held_fold,
                "calibration_folds": ",".join(
                    map(
                        str,
                        [
                            fold
                            for fold in folds
                            if fold != held_fold
                        ],
                    )
                ),
                "nominal_coverage_pct": coverage * 100,
                "calibration_n": len(cal),
                "assessment_n": len(test),
                "interval_half_width_km": q,
                **interval_metrics(
                    test["actual_depth_km"],
                    test["predicted_depth_km"],
                    q,
                ),
            })

            for band, group in test.groupby(
                "actual_depth_band",
                sort=False,
            ):

                cross_band_rows.append({
                    "assessed_fold": held_fold,
                    "actual_depth_band": band,
                    "nominal_coverage_pct": coverage * 100,
                    "calibration_n": len(cal),
                    "assessment_n": len(group),
                    "interval_half_width_km": q,
                    **interval_metrics(
                        group["actual_depth_km"],
                        group["predicted_depth_km"],
                        q,
                    ),
                })

        print(
            f"Assessed fold {held_fold}: "
            f"n={len(test)}, calibration n={len(cal)}"
        )

    # ----------------------------------------------------------
    # 5. Residual distribution by depth band
    # ----------------------------------------------------------

    print("\n[5] Summarizing residual distribution...")

    residual_by_band = (
        df.groupby(
            "actual_depth_band",
            sort=False,
        )
        .agg(
            n=("absolute_error_km", "size"),
            mae_km=("absolute_error_km", "mean"),
            median_absolute_error_km=(
                "absolute_error_km",
                "median",
            ),
            p80_absolute_error_km=(
                "absolute_error_km",
                lambda x: x.quantile(0.80),
            ),
            p90_absolute_error_km=(
                "absolute_error_km",
                lambda x: x.quantile(0.90),
            ),
            p95_absolute_error_km=(
                "absolute_error_km",
                lambda x: x.quantile(0.95),
            ),
            mean_signed_error_km=(
                "signed_error_km",
                "mean",
            ),
            underprediction_pct=(
                "signed_error_km",
                lambda x: (x < 0).mean() * 100,
            ),
        )
        .reset_index()
    )

    # ----------------------------------------------------------
    # 6. All events versus deep events
    # ----------------------------------------------------------

    print("\n[6] Comparing all events and deep events...")

    subsets = [
        ("All events", df),
        (
            "Non-deep (<=300 km)",
            df.loc[
                df["actual_depth_km"] <= DEEP_THRESHOLD
            ],
        ),
        (
            "Deep (>300 km)",
            df.loc[
                df["actual_depth_km"] > DEEP_THRESHOLD
            ],
        ),
    ]

    deep_rows = []

    for label, subset in subsets:

        if subset.empty:
            deep_rows.append({
                "subset": label,
                "n": 0,
                "mae_km": np.nan,
                "median_absolute_error_km": np.nan,
                "p80_absolute_error_km": np.nan,
                "p90_absolute_error_km": np.nan,
                "p95_absolute_error_km": np.nan,
                "underprediction_pct": np.nan,
            })

            continue

        deep_rows.append({
            "subset": label,
            "n": len(subset),
            "mae_km": subset["absolute_error_km"].mean(),
            "median_absolute_error_km": (
                subset["absolute_error_km"].median()
            ),
            "p80_absolute_error_km": (
                subset["absolute_error_km"].quantile(0.80)
            ),
            "p90_absolute_error_km": (
                subset["absolute_error_km"].quantile(0.90)
            ),
            "p95_absolute_error_km": (
                subset["absolute_error_km"].quantile(0.95)
            ),
            "underprediction_pct": (
                (subset["signed_error_km"] < 0).mean()
                * 100
            ),
        })

    # ----------------------------------------------------------
    # 7. Save reports
    # ----------------------------------------------------------

    print("\n[7] Saving reports...")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    outputs = {
        "pooled_residual_quantiles.csv": pd.DataFrame(
            pooled_q_rows
        ),
        "pooled_interval_coverage_overall.csv": pd.DataFrame(
            pooled_overall_rows
        ),
        "pooled_interval_coverage_by_depth_band.csv": pd.DataFrame(
            pooled_band_rows
        ),
        "cross_fold_calibration_overall.csv": pd.DataFrame(
            cross_rows
        ),
        "cross_fold_calibration_by_depth_band.csv": pd.DataFrame(
            cross_band_rows
        ),
        "residual_distribution_by_depth_band.csv": (
            residual_by_band
        ),
        "residual_summary_all_vs_deep.csv": pd.DataFrame(
            deep_rows
        ),
    }

    for filename, frame in outputs.items():

        frame.to_csv(
            OUTPUT_DIR / filename,
            index=False,
        )

        print(
            "Saved:",
            (OUTPUT_DIR / filename).relative_to(ROOT),
            "| rows:",
            len(frame),
        )

    # ----------------------------------------------------------
    # 8. Manifest
    # ----------------------------------------------------------

    manifest = {
        "analysis": "Geographic KNN uncertainty diagnostics",
        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "input_file": str(
            INPUT_FILE.relative_to(ROOT)
        ),
        "input_sha256": input_hash,
        "model": MODEL,
        "rows": len(df),
        "unique_event_ids": int(
            df["event_id"].nunique()
        ),
        "folds": folds,
        "nominal_coverages": COVERAGES,
        "deep_threshold_km": DEEP_THRESHOLD,
        "negative_actual_depth_records_preserved": int(
            (df["actual_depth_km"] < 0).sum()
        ),
        "interval": "[prediction - q, prediction + q]",
        "quantile": (
            "Finite-sample order statistic at rank "
            "ceil((n_calibration + 1) * coverage), "
            "capped at n_calibration."
        ),
        "pooled_warning": (
            "Descriptive only: the same OOF residuals "
            "calibrate and assess pooled intervals."
        ),
        "depth_band_warning": (
            "Depth bands are assessment subgroups. "
            "Their intervals use pooled calibration "
            "residuals, not band-specific calibration."
        ),
        "cross_fold_warning": (
            "The assessed fold is excluded from its own "
            "calibration. This remains an empirical diagnostic, "
            "not a guaranteed conformal coverage result. "
            "Spatial dependence and non-exchangeability may "
            "invalidate standard coverage guarantees."
        ),
        "final_test_accessed": False,
        "model_training_performed": False,
        "hyperparameter_tuning_performed": False,
        "original_input_modified": False,
        "new_output_reports_created": True,
        "outputs": list(outputs.keys()),
    }

    manifest_path = (
        OUTPUT_DIR / "uncertainty_manifest.json"
    )

    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print(
        "Saved:",
        manifest_path.relative_to(ROOT),
    )

    print("\n" + "=" * 82)
    print("GEOGRAPHIC KNN UNCERTAINTY ANALYSIS COMPLETED")
    print("=" * 82)

    print("Model trained: NO")
    print("Hyperparameter tuning: NO")
    print("Final test accessed: NO")
    print("Original input modified: NO")
    print("New output reports created: YES")

    print(
        "\nImportant: Empirical interval coverage "
        "is not a guaranteed conformal coverage result."
    )


if __name__ == "__main__":
    main()

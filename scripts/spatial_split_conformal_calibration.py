
"""
TremorLens ML - Spatially Held-Out Split-Conformal-Style Calibration

Development-period records only (2000-2017).

5-degree geographic cells are assigned exclusively to train,
calibration, or assessment partitions.

This is an empirical spatial holdout experiment. It does not establish
guaranteed conformal coverage because geographic groups may not be
exchangeable and the experiment uses one fixed random partition.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors


ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = (
    ROOT / "data" / "processed" / "temporal_split" / "development.csv"
)
OUTPUT_DIR = ROOT / "reports" / "spatial_split_conformal"

RANDOM_STATE = 42
GRID_DEGREES = 5.0
N_NEIGHBORS = 5
ALPHAS = (0.20, 0.10, 0.05)


def sha256_file(path: Path) -> str:
    """Calculate the SHA-256 hash of an input file."""
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def first_existing(columns, candidates, description):
    for candidate in candidates:
        if candidate in columns:
            return candidate

    raise ValueError(
        f"Could not identify {description} column. "
        f"Tried {candidates}. Available columns: {list(columns)}"
    )


def finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
    """
    Calculate the finite-sample split-conformal order statistic.

    If the required order statistic exceeds the calibration sample,
    the mathematically correct interval width is infinite.
    """
    scores = np.asarray(scores, dtype=float)
    scores = scores[np.isfinite(scores)]

    if len(scores) == 0:
        raise ValueError("Calibration residual array is empty.")

    rank = int(math.ceil((len(scores) + 1) * (1.0 - alpha)))

    if rank > len(scores):
        return float("inf")

    return float(np.partition(scores, rank - 1)[rank - 1])


def metrics(actual, predicted, lower, upper):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)

    error = predicted - actual

    return {
        "n": int(len(actual)),
        "mae_km": float(np.mean(np.abs(error))),
        "median_absolute_error_km": float(np.median(np.abs(error))),
        "mean_signed_error_pred_minus_actual_km": float(np.mean(error)),
        "within_20km_pct": float(np.mean(np.abs(error) <= 20.0) * 100.0),
        "coverage_pct": float(
            np.mean((actual >= lower) & (actual <= upper)) * 100.0
        ),
        "mean_interval_width_km": float(np.mean(upper - lower)),
    }


def depth_band(value):
    if value < 50:
        return "0-<50"
    if value < 100:
        return "50-<100"
    if value < 200:
        return "100-<200"
    if value < 300:
        return "200-<300"
    if value < 400:
        return "300-<400"
    if value < 500:
        return "400-<500"
    if value < 550:
        return "500-<550"
    if value < 600:
        return "550-<600"
    if value < 650:
        return "600-<650"
    if value < 700:
        return "650-<700"

    return "700+"


def validate_development_years(year):
    """Ensure the development file contains only valid 2000-2017 years."""
    values = pd.to_numeric(year, errors="coerce").to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            "Development data contains missing or invalid event years."
        )

    if not np.equal(values, np.floor(values)).all():
        raise ValueError("Development data contains non-integer event years.")

    if not np.all((values >= 2000) & (values <= 2017)):
        raise ValueError(
            "Development file contains years outside 2000-2017. "
            "Check the temporal split before continuing."
        )

    return values.astype(int)


def validate_split_indices(train_idx, calibration_idx, assessment_idx, n_rows):
    """Ensure every development record belongs to exactly one partition."""
    all_indices = np.concatenate(
        [train_idx, calibration_idx, assessment_idx]
    )

    if len(all_indices) != n_rows:
        raise ValueError(
            "Split integrity failed: partition row counts do not "
            "equal the number of development records."
        )

    if len(np.unique(all_indices)) != n_rows:
        raise ValueError(
            "Split integrity failed: overlapping or repeated row indices."
        )

    if not np.array_equal(np.sort(all_indices), np.arange(n_rows)):
        raise ValueError(
            "Split integrity failed: some development rows are missing."
        )

    for name, indices in [
        ("train", train_idx),
        ("calibration", calibration_idx),
        ("assessment", assessment_idx),
    ]:
        if len(indices) == 0:
            raise ValueError(f"The {name} partition is empty.")


def validate_finite_predictions(name, values):
    values = np.asarray(values, dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains non-finite values.")


def main():
    print("=" * 78)
    print("TREMORLENS ML - SPATIALLY HELD-OUT UNCERTAINTY CALIBRATION")
    print("=" * 78)

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Development input file not found:\n{INPUT_PATH}"
        )

    print(f"\n[1] Loading development-only dataset:\n{INPUT_PATH}")

    input_hash = sha256_file(INPUT_PATH)
    df = pd.read_csv(INPUT_PATH, low_memory=False)

    input_rows = len(df)

    print(f"Loaded rows: {input_rows:,}")
    print(f"Columns: {len(df.columns)}")
    print(f"SHA-256: {input_hash}")

    if input_rows == 0:
        raise ValueError("Development input file is empty.")

    lat_col = first_existing(
        df.columns, ["latitude", "lat"], "latitude"
    )
    lon_col = first_existing(
        df.columns, ["longitude", "lon", "lng"], "longitude"
    )
    target_col = first_existing(
        df.columns, ["depth_km", "depth"], "depth target"
    )
    id_col = first_existing(
        df.columns, ["event_id", "usgs_event_id", "id"],
        "event identifier"
    )

    if "event_year" in df.columns:
        year = pd.to_numeric(df["event_year"], errors="coerce")
        year_source = "event_year"
    else:
        time_col = first_existing(
            df.columns,
            ["time", "event_time", "datetime", "origin_time", "date"],
            "event timestamp/year",
        )
        parsed_time = pd.to_datetime(
            df[time_col], errors="coerce", utc=True
        )
        year = parsed_time.dt.year
        year_source = time_col

    print("\nDetected columns:")
    print(f"  ID:        {id_col}")
    print(f"  Latitude:  {lat_col}")
    print(f"  Longitude: {lon_col}")
    print(f"  Target:    {target_col}")
    print(f"  Year:      {year_source}")

    # The development file itself must contain only 2000-2017.
    validated_years = validate_development_years(year)

    df = df.copy()
    df["_year"] = validated_years

    for col in [lat_col, lon_col, target_col]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Event IDs must be present and nonblank.
    event_ids = df[id_col].astype("string").str.strip()

    if event_ids.isna().any() or event_ids.eq("").any():
        raise ValueError(
            "Development data contains missing or blank event IDs."
        )

    df[id_col] = event_ids

    if df[id_col].duplicated().any():
        duplicates = int(df[id_col].duplicated().sum())
        raise ValueError(
            f"Duplicate event IDs found in development data: {duplicates}"
        )

    print("\n[2] Checking coordinates and target values...")

    before = len(df)

    valid_rows = (
        df[lat_col].notna()
        & df[lon_col].notna()
        & df[target_col].notna()
        & np.isfinite(df[lat_col])
        & np.isfinite(df[lon_col])
        & np.isfinite(df[target_col])
        & df[lat_col].between(-90, 90)
        & df[lon_col].between(-180, 180)
    )

    dev = df.loc[valid_rows].copy()

    excluded_rows = before - len(dev)

    print(f"Development-period rows: {before:,}")
    print(f"Usable rows:             {len(dev):,}")
    print(f"Excluded rows:           {excluded_rows:,}")

    if len(dev) == 0:
        raise ValueError("No usable development records remain.")

    # Group by 5-degree cells.
    lat_bin = np.floor(
        dev[lat_col].to_numpy() / GRID_DEGREES
    ).astype(int)

    lon_bin = np.floor(
        dev[lon_col].to_numpy() / GRID_DEGREES
    ).astype(int)

    dev["_spatial_group"] = (
        pd.Series(lat_bin, index=dev.index).astype(str)
        + "_"
        + pd.Series(lon_bin, index=dev.index).astype(str)
    )

    groups = dev["_spatial_group"].to_numpy()
    unique_groups = np.unique(groups)

    print(f"Occupied 5-degree cells: {len(unique_groups):,}")

    if len(unique_groups) < 10:
        raise ValueError(
            f"Only {len(unique_groups)} occupied spatial groups; "
            "not enough for a meaningful three-way grouped split."
        )

    print("\n[3] Creating group-exclusive 60/20/20 split...")

    # Reserve 20% of geographic groups for assessment.
    outer = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=RANDOM_STATE,
    )

    train_cal_idx, assessment_idx = next(
        outer.split(dev, groups=groups)
    )

    # Reserve 25% of the remaining groups for calibration.
    inner = GroupShuffleSplit(
        n_splits=1,
        test_size=0.25,
        random_state=RANDOM_STATE + 1,
    )

    remaining_groups = groups[train_cal_idx]

    train_rel_idx, calibration_rel_idx = next(
        inner.split(
            dev.iloc[train_cal_idx],
            groups=remaining_groups,
        )
    )

    train_idx = train_cal_idx[train_rel_idx]
    calibration_idx = train_cal_idx[calibration_rel_idx]

    validate_split_indices(
        train_idx,
        calibration_idx,
        assessment_idx,
        len(dev),
    )

    train = dev.iloc[train_idx].copy()
    calibration = dev.iloc[calibration_idx].copy()
    assessment = dev.iloc[assessment_idx].copy()

    train_groups = set(train["_spatial_group"])
    calibration_groups = set(calibration["_spatial_group"])
    assessment_groups = set(assessment["_spatial_group"])

    if not train_groups.isdisjoint(calibration_groups):
        raise ValueError("Train and calibration spatial groups overlap.")

    if not train_groups.isdisjoint(assessment_groups):
        raise ValueError("Train and assessment spatial groups overlap.")

    if not calibration_groups.isdisjoint(assessment_groups):
        raise ValueError("Calibration and assessment spatial groups overlap.")

    split_rows = []

    for name, part in [
        ("train", train),
        ("calibration", calibration),
        ("assessment", assessment),
    ]:
        split_rows.append({
            "split": name,
            "rows": int(len(part)),
            "occupied_5deg_cells": int(
                part["_spatial_group"].nunique()
            ),
            "year_min": int(part["_year"].min()),
            "year_max": int(part["_year"].max()),
        })

    split_summary = pd.DataFrame(split_rows)
    print(split_summary.to_string(index=False))

    print("\n[4] Fitting Geographic KNN on training groups only...")

    train_coords = np.radians(
        train[[lat_col, lon_col]].to_numpy(dtype=float)
    )
    calibration_coords = np.radians(
        calibration[[lat_col, lon_col]].to_numpy(dtype=float)
    )
    assessment_coords = np.radians(
        assessment[[lat_col, lon_col]].to_numpy(dtype=float)
    )

    y_train = train[target_col].to_numpy(dtype=float)

    if len(train) < N_NEIGHBORS:
        raise ValueError(
            f"Training set has fewer than {N_NEIGHBORS} records."
        )

    knn = NearestNeighbors(
        n_neighbors=N_NEIGHBORS,
        algorithm="ball_tree",
        metric="haversine",
    )

    knn.fit(train_coords)

    cal_dist_rad, cal_indices = knn.kneighbors(calibration_coords)
    assessment_dist_rad, assessment_indices = knn.kneighbors(
        assessment_coords
    )

    cal_pred = y_train[cal_indices].mean(axis=1)
    assessment_pred = y_train[assessment_indices].mean(axis=1)

    earth_radius_km = 6371.0088

    cal_mean_neighbor_km = (
        cal_dist_rad.mean(axis=1) * earth_radius_km
    )
    assessment_mean_neighbor_km = (
        assessment_dist_rad.mean(axis=1) * earth_radius_km
    )

    cal_actual = calibration[target_col].to_numpy(dtype=float)
    assessment_actual = assessment[target_col].to_numpy(dtype=float)

    validate_finite_predictions("Calibration predictions", cal_pred)
    validate_finite_predictions("Assessment predictions", assessment_pred)
    validate_finite_predictions(
        "Calibration neighbour distances", cal_mean_neighbor_km
    )
    validate_finite_predictions(
        "Assessment neighbour distances", assessment_mean_neighbor_km
    )

    calibration_abs_residuals = np.abs(cal_pred - cal_actual)

    validate_finite_predictions(
        "Calibration absolute residuals",
        calibration_abs_residuals,
    )

    print(f"Training records:     {len(train):,}")
    print(f"Calibration records:  {len(calibration):,}")
    print(f"Assessment records:   {len(assessment):,}")
    print(
        "Calibration MAE:      "
        f"{np.mean(calibration_abs_residuals):.3f} km"
    )
    print(
        "Assessment point MAE: "
        f"{np.mean(np.abs(assessment_pred - assessment_actual)):.3f} km"
    )

    print("\n[5] Deriving interval widths from calibration only...")

    interval_rows = []

    prediction_output = pd.DataFrame({
        "event_id": assessment[id_col].astype(str).to_numpy(),
        "actual_depth_km": assessment_actual,
        "predicted_depth_km": assessment_pred,
        "mean_5_neighbor_distance_km": assessment_mean_neighbor_km,
        "actual_depth_band_diagnostic_only": [
            depth_band(value) for value in assessment_actual
        ],
        "predicted_depth_band": [
            depth_band(value) for value in assessment_pred
        ],
    })

    overall_rows = []

    for alpha in ALPHAS:
        level = int(round((1.0 - alpha) * 100))

        q = finite_sample_quantile(
            calibration_abs_residuals,
            alpha,
        )

        lower = assessment_pred - q
        upper = assessment_pred + q

        validate_finite_predictions(
            f"{level}% lower interval bounds", lower
        )
        validate_finite_predictions(
            f"{level}% upper interval bounds", upper
        )

        if np.any(lower > upper):
            raise ValueError(
                f"Invalid lower/upper interval bounds for {level}%."
            )

        result = metrics(
            assessment_actual,
            assessment_pred,
            lower,
            upper,
        )

        result.update({
            "nominal_level_pct": level,
            "alpha": alpha,
            "calibration_n": int(len(calibration_abs_residuals)),
            "calibration_half_width_km": q,
        })

        overall_rows.append(result)

        prediction_output[f"lower_{level}_km"] = lower
        prediction_output[f"upper_{level}_km"] = upper

        interval_rows.append({
            "nominal_level_pct": level,
            "alpha": alpha,
            "calibration_n": int(len(calibration_abs_residuals)),
            "half_width_km": q,
            "interval_width_km": 2.0 * q,
        })

        print(
            f"{level}% interval: +/-{q:.2f} km | "
            f"assessment coverage={result['coverage_pct']:.2f}% | "
            f"mean width={result['mean_interval_width_km']:.2f} km"
        )

    overall_df = pd.DataFrame(overall_rows)
    interval_df = pd.DataFrame(interval_rows)

    # Post-hoc diagnostic slices.
    by_actual_rows = []
    by_predicted_rows = []

    for level in [80, 90, 95]:
        lower_col = f"lower_{level}_km"
        upper_col = f"upper_{level}_km"

        for band, part in prediction_output.groupby(
            "actual_depth_band_diagnostic_only",
            dropna=False,
        ):
            covered = (
                (part["actual_depth_km"] >= part[lower_col])
                & (part["actual_depth_km"] <= part[upper_col])
            )

            by_actual_rows.append({
                "nominal_level_pct": level,
                "actual_depth_band_diagnostic_only": band,
                "n": int(len(part)),
                "coverage_pct": float(covered.mean() * 100.0),
            })

        for band, part in prediction_output.groupby(
            "predicted_depth_band"
        ):
            covered = (
                (part["actual_depth_km"] >= part[lower_col])
                & (part["actual_depth_km"] <= part[upper_col])
            )

            by_predicted_rows.append({
                "nominal_level_pct": level,
                "predicted_depth_band": band,
                "n": int(len(part)),
                "coverage_pct": float(covered.mean() * 100.0),
            })

    # Neighbour-distance support quartiles.
    distance_values = prediction_output[
        "mean_5_neighbor_distance_km"
    ]

    quartile_codes = pd.qcut(
        distance_values,
        q=4,
        labels=False,
        duplicates="drop",
    )

    if quartile_codes.notna().any():
        number_of_quartiles = int(quartile_codes.nunique())

        quartile_names = [
            "Q1_closer",
            "Q2",
            "Q3",
            "Q4_farther",
        ][:number_of_quartiles]

        quartile_map = {
            code: quartile_names[code]
            for code in range(number_of_quartiles)
        }

        prediction_output["neighbor_distance_quartile"] = (
            quartile_codes.map(quartile_map).astype("string")
        )
    else:
        prediction_output["neighbor_distance_quartile"] = "Q1_all_same"

    support_rows = []

    for level in [80, 90, 95]:
        lower_col = f"lower_{level}_km"
        upper_col = f"upper_{level}_km"

        for quartile, part in prediction_output.groupby(
            "neighbor_distance_quartile",
            dropna=False,
        ):
            if len(part) == 0:
                continue

            covered = (
                (part["actual_depth_km"] >= part[lower_col])
                & (part["actual_depth_km"] <= part[upper_col])
            )

            support_rows.append({
                "nominal_level_pct": level,
                "neighbor_distance_quartile": str(quartile),
                "n": int(len(part)),
                "mean_neighbor_distance_km": float(
                    part["mean_5_neighbor_distance_km"].mean()
                ),
                "mae_km": float(
                    np.mean(
                        np.abs(
                            part["predicted_depth_km"]
                            - part["actual_depth_km"]
                        )
                    )
                ),
                "coverage_pct": float(covered.mean() * 100.0),
            })

    print("\n[6] Saving reports...")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    split_summary.to_csv(
        OUTPUT_DIR / "split_summary.csv",
        index=False,
    )
    interval_df.to_csv(
        OUTPUT_DIR / "calibration_interval_widths.csv",
        index=False,
    )
    overall_df.to_csv(
        OUTPUT_DIR / "assessment_overall_metrics.csv",
        index=False,
    )
    prediction_output.to_csv(
        OUTPUT_DIR / "assessment_predictions_with_intervals.csv",
        index=False,
    )
    pd.DataFrame(by_actual_rows).to_csv(
        OUTPUT_DIR / "coverage_by_actual_depth_band_diagnostic.csv",
        index=False,
    )
    pd.DataFrame(by_predicted_rows).to_csv(
        OUTPUT_DIR / "coverage_by_predicted_depth_band.csv",
        index=False,
    )
    pd.DataFrame(support_rows).to_csv(
        OUTPUT_DIR / "coverage_by_neighbor_support.csv",
        index=False,
    )

    manifest = {
        "experiment": "spatially_held_out_split_conformal_style_calibration",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_file": str(INPUT_PATH.relative_to(ROOT)),
        "input_sha256": input_hash,
        "input_rows": int(input_rows),
        "usable_development_rows": int(len(dev)),
        "excluded_rows": int(excluded_rows),
        "year_column": year_source,
        "output_directory": str(OUTPUT_DIR.relative_to(ROOT)),
        "development_period": [2000, 2017],
        "final_test_accessed": False,
        "input_scope": "development_only_temporal_split",
        "model": "Geographic KNN",
        "neighbors": N_NEIGHBORS,
        "distance_metric": "haversine",
        "neighbor_aggregation": "unweighted_mean",
        "spatial_grouping": {
            "method": "floor latitude/longitude into 5-degree grid cells",
            "grid_degrees": GRID_DEGREES,
            "group_exclusive_across_splits": True,
        },
        "split_method": "two-stage GroupShuffleSplit",
        "random_states": [RANDOM_STATE, RANDOM_STATE + 1],
        "nominal_train_calibration_assessment_target_proportions": [
            0.60, 0.20, 0.20
        ],
        "actual_split": split_rows,
        "split_integrity": {
            "all_usable_rows_assigned_once": True,
            "overlapping_row_indices": False,
            "overlapping_spatial_groups": False,
        },
        "calibration_score": "absolute residual",
        "quantile_method": (
            "finite-sample order statistic ceil((n+1)*(1-alpha))"
        ),
        "interval_form": "prediction +/- calibration quantile",
        "coverage_claim": (
            "Empirical spatial holdout assessment only; no guaranteed "
            "marginal or conditional coverage is claimed because spatial "
            "group exchangeability is not established."
        ),
        "important_note": (
            "Actual-depth-band coverage is post-hoc diagnostic only; "
            "actual depth is unavailable at prediction time."
        ),
    }

    with open(
        OUTPUT_DIR / "experiment_manifest.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(manifest, file, indent=2)

    print(f"\nReports saved to:\n{OUTPUT_DIR}")

    print("\nKey output files:")
    for filename in [
        "split_summary.csv",
        "calibration_interval_widths.csv",
        "assessment_overall_metrics.csv",
        "assessment_predictions_with_intervals.csv",
        "coverage_by_actual_depth_band_diagnostic.csv",
        "coverage_by_predicted_depth_band.csv",
        "coverage_by_neighbor_support.csv",
        "experiment_manifest.json",
    ]:
        print(f"  - {filename}")

    print("\nIMPORTANT:")
    print(
        "These results come from one spatially held-out split. "
        "They are not guaranteed conformal coverage."
    )
    print("The final temporal test set (2018-2026) was not used.")


if __name__ == "__main__":
    main()

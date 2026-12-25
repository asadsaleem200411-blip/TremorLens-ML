"""
TremorLens ML — Geographic KNN Individual Neighbour Diagnostics
-----------------------------------------------------------------
Reproduces the exact development-only spatial split and five-neighbour
Geographic KNN predictions used by adaptive_neighbor_uncertainty.py.

Before analysing neighbour behaviour, it verifies the reproduced assessment
event IDs, predictions, and mean neighbour distances against:
reports/adaptive_neighbor_uncertainty/assessment_predictions_global_and_adaptive.csv

No model tuning is performed. The final temporal test period (2018–2026)
is not loaded or used.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors


ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "data" / "processed" / "model_dataset" / "model_dataset.csv"
REFERENCE_PATH = (
    ROOT / "reports" / "adaptive_neighbor_uncertainty"
    / "assessment_predictions_global_and_adaptive.csv"
)
OUTPUT_DIR = ROOT / "reports" / "geographic_knn_neighbor_diagnostics"

RANDOM_STATE = 42
GRID_DEGREES = 5.0
N_NEIGHBORS = 5
EARTH_RADIUS_KM = 6371.0088
PREDICTION_ATOL_KM = 1e-8
DISTANCE_ATOL_KM = 1e-8


def pick_col(columns, candidates, label):
    for name in candidates:
        if name in columns:
            return name
    raise ValueError(
        f"Cannot find {label}. Tried {candidates}. "
        f"Available columns: {list(columns)}"
    )


def safe_corr(x, y, method="spearman"):
    pair = pd.DataFrame({"x": x, "y": y}).replace(
        [np.inf, -np.inf], np.nan
    ).dropna()
    if len(pair) < 3 or pair["x"].nunique() < 2 or pair["y"].nunique() < 2:
        return float("nan")
    return float(pair["x"].corr(pair["y"], method=method))


def main():
    print("=" * 82)
    print("TREMORLENS ML — GEOGRAPHIC KNN INDIVIDUAL NEIGHBOUR DIAGNOSTICS")
    print("=" * 82)

    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Model dataset not found: {INPUT_PATH}")
    if not REFERENCE_PATH.exists():
        raise FileNotFoundError(f"Reference predictions not found: {REFERENCE_PATH}")

    # Read the same source used by the original adaptive experiment.
    df = pd.read_csv(INPUT_PATH, low_memory=False)

    lat_col = pick_col(df.columns, ["latitude", "lat"], "latitude")
    lon_col = pick_col(df.columns, ["longitude", "lon", "lng"], "longitude")
    target_col = pick_col(df.columns, ["depth_km", "depth"], "depth")
    id_col = pick_col(df.columns, ["event_id", "usgs_event_id", "id"], "event ID")

    if "event_year" in df.columns:
        years = pd.to_numeric(df["event_year"], errors="coerce")
    else:
        time_col = pick_col(
            df.columns,
            ["time", "event_time", "datetime", "origin_time", "date"],
            "event year/timestamp",
        )
        years = pd.to_datetime(df[time_col], errors="coerce", utc=True).dt.year

    df["_year"] = years
    for col in [lat_col, lon_col, target_col]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Strictly restrict the experiment to the development period.
    dev = df.loc[df["_year"].between(2000, 2017)].copy()
    dev = dev.dropna(subset=[id_col, lat_col, lon_col, target_col])
    valid = (
        np.isfinite(dev[lat_col])
        & np.isfinite(dev[lon_col])
        & np.isfinite(dev[target_col])
        & dev[lat_col].between(-90, 90)
        & dev[lon_col].between(-180, 180)
    )
    dev = dev.loc[valid].copy()

    if dev[id_col].duplicated().any():
        raise ValueError("Duplicate event IDs in development dataset.")

    lat_bin = np.floor(dev[lat_col].to_numpy() / GRID_DEGREES).astype(int)
    lon_bin = np.floor(dev[lon_col].to_numpy() / GRID_DEGREES).astype(int)
    dev["_group"] = (
        pd.Series(lat_bin, index=dev.index).astype(str)
        + "_"
        + pd.Series(lon_bin, index=dev.index).astype(str)
    )
    groups = dev["_group"].to_numpy()

    # Exact same two-stage GroupShuffleSplit procedure as the source script.
    outer = GroupShuffleSplit(
        n_splits=1, test_size=0.20, random_state=RANDOM_STATE
    )
    train_cal_idx, assessment_idx = next(outer.split(dev, groups=groups))

    inner = GroupShuffleSplit(
        n_splits=1, test_size=0.25, random_state=RANDOM_STATE + 1
    )
    train_rel_idx, calibration_rel_idx = next(
        inner.split(dev.iloc[train_cal_idx], groups=groups[train_cal_idx])
    )

    train_idx = train_cal_idx[train_rel_idx]
    calibration_idx = train_cal_idx[calibration_rel_idx]

    train = dev.iloc[train_idx].copy()
    calibration = dev.iloc[calibration_idx].copy()
    assessment = dev.iloc[assessment_idx].copy()

    train_groups = set(train["_group"])
    calibration_groups = set(calibration["_group"])
    assessment_groups = set(assessment["_group"])
    if not (
        train_groups.isdisjoint(calibration_groups)
        and train_groups.isdisjoint(assessment_groups)
        and calibration_groups.isdisjoint(assessment_groups)
    ):
        raise AssertionError("Spatial group leakage detected.")

    print(f"Development rows: {len(dev):,}")
    print(
        f"Training: {len(train):,} rows / "
        f"{train['_group'].nunique():,} cells"
    )
    print(
        f"Calibration: {len(calibration):,} rows / "
        f"{calibration['_group'].nunique():,} cells"
    )
    print(
        f"Assessment: {len(assessment):,} rows / "
        f"{assessment['_group'].nunique():,} cells"
    )
    print("Spatial train/calibration/assessment groups are mutually exclusive.")

    train_coords = np.radians(
        train[[lat_col, lon_col]].to_numpy(dtype=float)
    )
    assessment_coords = np.radians(
        assessment[[lat_col, lon_col]].to_numpy(dtype=float)
    )
    y_train = train[target_col].to_numpy(dtype=float)
    y_assessment = assessment[target_col].to_numpy(dtype=float)

    knn = NearestNeighbors(
        n_neighbors=N_NEIGHBORS,
        algorithm="ball_tree",
        metric="haversine",
    ).fit(train_coords)

    distances_rad, indices = knn.kneighbors(assessment_coords)
    distances_km = distances_rad * EARTH_RADIUS_KM
    neighbour_depths = y_train[indices]
    reproduced_prediction = neighbour_depths.mean(axis=1)
    mean_distance = distances_km.mean(axis=1)

    # Construct the diagnostic event-level table.
    result = pd.DataFrame(
        {
            "event_id": assessment[id_col].astype(str).to_numpy(),
            "actual_depth_km": y_assessment,
            "reproduced_predicted_depth_km": reproduced_prediction,
            "mean_5_neighbor_distance_km": mean_distance,
            "nearest_neighbor_distance_km": distances_km[:, 0],
            "fifth_neighbor_distance_km": distances_km[:, -1],
            "neighbor_depth_min_km": neighbour_depths.min(axis=1),
            "neighbor_depth_max_km": neighbour_depths.max(axis=1),
            "neighbor_depth_mean_km": neighbour_depths.mean(axis=1),
            "neighbor_depth_median_km": np.median(neighbour_depths, axis=1),
            "neighbor_depth_std_km": neighbour_depths.std(axis=1, ddof=0),
            "neighbor_depth_range_km": (
                neighbour_depths.max(axis=1) - neighbour_depths.min(axis=1)
            ),
        }
    )

    # Include each neighbour's identity, target depth, coordinates and distance.
    train_ids = train[id_col].astype(str).to_numpy()
    train_lat = train[lat_col].to_numpy(dtype=float)
    train_lon = train[lon_col].to_numpy(dtype=float)

    for j in range(N_NEIGHBORS):
        result[f"neighbor_{j+1}_event_id"] = train_ids[indices[:, j]]
        result[f"neighbor_{j+1}_depth_km"] = neighbour_depths[:, j]
        result[f"neighbor_{j+1}_distance_km"] = distances_km[:, j]
        result[f"neighbor_{j+1}_latitude"] = train_lat[indices[:, j]]
        result[f"neighbor_{j+1}_longitude"] = train_lon[indices[:, j]]

    result["prediction_error_km"] = (
        result["reproduced_predicted_depth_km"] - result["actual_depth_km"]
    )
    result["absolute_error_km"] = result["prediction_error_km"].abs()
    result["actual_outside_neighbor_depth_range"] = (
        (result["actual_depth_km"] < result["neighbor_depth_min_km"])
        | (result["actual_depth_km"] > result["neighbor_depth_max_km"])
    )
    result["actual_below_neighbor_min"] = (
        result["actual_depth_km"] < result["neighbor_depth_min_km"]
    )
    result["actual_above_neighbor_max"] = (
        result["actual_depth_km"] > result["neighbor_depth_max_km"]
    )

    # Verify against the existing assessment predictions before proceeding.
    reference = pd.read_csv(REFERENCE_PATH, low_memory=False)
    required_reference = {
        "event_id",
        "predicted_depth_km",
        "mean_5_neighbor_distance_km",
        "actual_depth_km",
        "support_bin",
    }
    missing = required_reference.difference(reference.columns)
    if missing:
        raise ValueError(
            f"Reference prediction file is missing columns: {sorted(missing)}"
        )

    result["event_id"] = result["event_id"].astype(str)
    reference["event_id"] = reference["event_id"].astype(str)

    if reference["event_id"].duplicated().any():
        raise ValueError("Duplicate event IDs in reference assessment CSV.")

    verification = result[
        [
            "event_id",
            "actual_depth_km",
            "reproduced_predicted_depth_km",
            "mean_5_neighbor_distance_km",
        ]
    ].merge(
        reference[
            [
                "event_id",
                "actual_depth_km",
                "predicted_depth_km",
                "mean_5_neighbor_distance_km",
                "support_bin",
            ]
        ],
        on="event_id",
        how="outer",
        indicator=True,
        validate="one_to_one",
        suffixes=("_reproduced", "_reference"),
    )

    unmatched = int((verification["_merge"] != "both").sum())
    if unmatched:
        raise AssertionError(
            f"Reproduction verification failed: {unmatched} event IDs do not match."
        )

    prediction_diff = (
        verification["reproduced_predicted_depth_km"]
        - verification["predicted_depth_km"]
    ).abs()
    distance_diff = (
        verification["mean_5_neighbor_distance_km_reproduced"]
        - verification["mean_5_neighbor_distance_km_reference"]
    ).abs()
    actual_diff = (
        verification["actual_depth_km_reproduced"]
        - verification["actual_depth_km_reference"]
    ).abs()

    prediction_match = bool(
        np.allclose(
            verification["reproduced_predicted_depth_km"],
            verification["predicted_depth_km"],
            rtol=0.0,
            atol=PREDICTION_ATOL_KM,
        )
    )
    distance_match = bool(
        np.allclose(
            verification["mean_5_neighbor_distance_km_reproduced"],
            verification["mean_5_neighbor_distance_km_reference"],
            rtol=0.0,
            atol=DISTANCE_ATOL_KM,
        )
    )
    actual_match = bool(np.allclose(actual_diff, 0.0, rtol=0.0, atol=1e-10))

    if not (prediction_match and distance_match and actual_match):
        raise AssertionError(
            "Reproduction verification FAILED. "
            f"Max prediction difference={prediction_diff.max():.12g} km; "
            f"max distance difference={distance_diff.max():.12g} km; "
            f"max actual-depth difference={actual_diff.max():.12g} km. "
            "No diagnostic reports were written."
        )

    # Attach the original support-bin assignment after successful verification.
    result = result.merge(
        reference[["event_id", "support_bin"]],
        on="event_id",
        how="left",
        validate="one_to_one",
    )

    # Overall summary.
    n = len(result)
    overall = pd.DataFrame(
        [
            {
                "assessment_n": n,
                "mae_km": result["absolute_error_km"].mean(),
                "median_absolute_error_km": result["absolute_error_km"].median(),
                "mean_signed_error_km": result["prediction_error_km"].mean(),
                "median_signed_error_km": result["prediction_error_km"].median(),
                "outside_neighbor_depth_range_n": int(
                    result["actual_outside_neighbor_depth_range"].sum()
                ),
                "outside_neighbor_depth_range_pct": (
                    result["actual_outside_neighbor_depth_range"].mean() * 100
                ),
                "mean_neighbor_depth_range_km": result[
                    "neighbor_depth_range_km"
                ].mean(),
                "median_neighbor_depth_range_km": result[
                    "neighbor_depth_range_km"
                ].median(),
                "spearman_abs_error_vs_depth_range": safe_corr(
                    result["absolute_error_km"],
                    result["neighbor_depth_range_km"],
                ),
                "spearman_abs_error_vs_mean_neighbor_distance": safe_corr(
                    result["absolute_error_km"],
                    result["mean_5_neighbor_distance_km"],
                ),
                "spearman_abs_error_vs_neighbor_depth_std": safe_corr(
                    result["absolute_error_km"],
                    result["neighbor_depth_std_km"],
                ),
            }
        ]
    )

    # Summaries by the already-defined support bins from the adaptive experiment.
    support_rows = []
    for support_bin, group in result.groupby("support_bin", sort=True):
        support_rows.append(
            {
                "support_bin": support_bin,
                "n": len(group),
                "mean_5_neighbor_distance_km": group[
                    "mean_5_neighbor_distance_km"
                ].mean(),
                "mae_km": group["absolute_error_km"].mean(),
                "median_absolute_error_km": group["absolute_error_km"].median(),
                "mean_signed_error_km": group["prediction_error_km"].mean(),
                "mean_neighbor_depth_range_km": group[
                    "neighbor_depth_range_km"
                ].mean(),
                "median_neighbor_depth_range_km": group[
                    "neighbor_depth_range_km"
                ].median(),
                "mean_neighbor_depth_std_km": group[
                    "neighbor_depth_std_km"
                ].mean(),
                "outside_neighbor_depth_range_n": int(
                    group["actual_outside_neighbor_depth_range"].sum()
                ),
                "outside_neighbor_depth_range_pct": (
                    group["actual_outside_neighbor_depth_range"].mean() * 100
                ),
                "actual_below_neighbor_min_pct": (
                    group["actual_below_neighbor_min"].mean() * 100
                ),
                "actual_above_neighbor_max_pct": (
                    group["actual_above_neighbor_max"].mean() * 100
                ),
            }
        )
    support_summary = pd.DataFrame(support_rows)

    # Post-hoc diagnostic bins for neighbour-depth range; not model features.
    result["neighbor_depth_range_quartile"] = pd.qcut(
        result["neighbor_depth_range_km"].rank(method="first"),
        q=4,
        labels=["Q1_narrowest", "Q2", "Q3", "Q4_widest"],
    )
    range_rows = []
    for bin_name, group in result.groupby(
        "neighbor_depth_range_quartile", observed=False, sort=True
    ):
        if len(group) == 0:
            continue
        range_rows.append(
            {
                "neighbor_depth_range_quartile": str(bin_name),
                "n": len(group),
                "mean_neighbor_depth_range_km": group[
                    "neighbor_depth_range_km"
                ].mean(),
                "mean_neighbor_depth_std_km": group[
                    "neighbor_depth_std_km"
                ].mean(),
                "mae_km": group["absolute_error_km"].mean(),
                "median_absolute_error_km": group["absolute_error_km"].median(),
                "mean_signed_error_km": group["prediction_error_km"].mean(),
                "mean_5_neighbor_distance_km": group[
                    "mean_5_neighbor_distance_km"
                ].mean(),
                "outside_neighbor_depth_range_pct": (
                    group["actual_outside_neighbor_depth_range"].mean() * 100
                ),
            }
        )
    range_summary = pd.DataFrame(range_rows)

    # A compact verification record.
    verification_summary = {
        "verified": True,
        "reference_file": str(REFERENCE_PATH.relative_to(ROOT)),
        "reproduced_assessment_rows": int(len(result)),
        "reference_assessment_rows": int(len(reference)),
        "unmatched_event_ids": unmatched,
        "event_ids_match": True,
        "actual_depths_match": actual_match,
        "predictions_match": prediction_match,
        "mean_neighbor_distances_match": distance_match,
        "max_absolute_prediction_difference_km": float(prediction_diff.max()),
        "max_absolute_mean_distance_difference_km": float(distance_diff.max()),
        "max_absolute_actual_depth_difference_km": float(actual_diff.max()),
        "prediction_tolerance_km": PREDICTION_ATOL_KM,
        "distance_tolerance_km": DISTANCE_ATOL_KM,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(
        OUTPUT_DIR / "assessment_individual_neighbor_diagnostics.csv",
        index=False,
    )
    overall.to_csv(OUTPUT_DIR / "neighbor_diagnostics_overall.csv", index=False)
    support_summary.to_csv(
        OUTPUT_DIR / "neighbor_diagnostics_by_support_bin.csv", index=False
    )
    range_summary.to_csv(
        OUTPUT_DIR / "neighbor_diagnostics_by_depth_range_quartile.csv",
        index=False,
    )
    with open(
        OUTPUT_DIR / "reproduction_verification.json", "w", encoding="utf-8"
    ) as f:
        json.dump(verification_summary, f, indent=2)

    manifest = {
        "experiment": "geographic_knn_individual_neighbor_diagnostics",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_file": str(INPUT_PATH.relative_to(ROOT)),
        "reference_predictions_file": str(REFERENCE_PATH.relative_to(ROOT)),
        "development_years_only": [2000, 2017],
        "final_temporal_test_accessed": False,
        "model": "Geographic KNN",
        "neighbors": N_NEIGHBORS,
        "distance_metric": "haversine",
        "earth_radius_km": EARTH_RADIUS_KM,
        "prediction": "unweighted arithmetic mean of five training-neighbour depths",
        "spatial_grouping": "floor(latitude/5) + '_' + floor(longitude/5)",
        "split": "same two-stage GroupShuffleSplit as adaptive_neighbor_uncertainty.py",
        "random_states": [RANDOM_STATE, RANDOM_STATE + 1],
        "verification": verification_summary,
        "depth_range_quartiles": (
            "Post-hoc assessment-only diagnostic groups; not prediction features."
        ),
        "limitations": [
            "Neighbour-depth range is descriptive and is not a calibrated uncertainty interval.",
            "The five neighbours are training catalogue events, not independently verified true depths.",
            "Association between neighbour diagnostics and error does not establish causation.",
            "Results apply to this one spatial assessment split only.",
        ],
    }
    with open(OUTPUT_DIR / "experiment_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("\nREPRODUCTION VERIFICATION")
    print("-" * 82)
    print(f"Event IDs match:                  {verification_summary['event_ids_match']}")
    print(f"Actual depths match:              {actual_match}")
    print(f"Predictions match:                {prediction_match}")
    print(f"Mean neighbour distances match:   {distance_match}")
    print(
        "Maximum prediction difference:  "
        f"{verification_summary['max_absolute_prediction_difference_km']:.12g} km"
    )
    print(
        "Maximum distance difference:    "
        f"{verification_summary['max_absolute_mean_distance_difference_km']:.12g} km"
    )

    print("\nOVERALL NEIGHBOUR DIAGNOSTICS")
    print("-" * 82)
    print(overall.to_string(index=False))

    print("\nBY EXISTING NEIGHBOUR-SUPPORT QUARTILE")
    print("-" * 82)
    print(support_summary.to_string(index=False))

    print("\nBY NEIGHBOUR-DEPTH-RANGE QUARTILE")
    print("-" * 82)
    print(range_summary.to_string(index=False))

    print(f"\nSaved reports to: {OUTPUT_DIR}")
    print("  - assessment_individual_neighbor_diagnostics.csv")
    print("  - neighbor_diagnostics_overall.csv")
    print("  - neighbor_diagnostics_by_support_bin.csv")
    print("  - neighbor_diagnostics_by_depth_range_quartile.csv")
    print("  - reproduction_verification.json")
    print("  - experiment_manifest.json")
    print("\nNo model tuning was performed.")
    print("No final test data (2018–2026) was used.")


if __name__ == "__main__":
    main()

"""
TremorLens ML — Adaptive Uncertainty by Geographic Neighbour Support
---------------------------------------------------------------------
Reproduces the exact fixed spatial train/calibration/assessment split used by
spatial_split_conformal_calibration.py (same seed and grouping procedure).

Fits Geographic KNN on training groups only. Calibration residuals are
stratified into quartiles using mean distance to the five nearest training
events. Assessment records are assigned to those same bins using only their
prediction-time neighbour distances.

This is an exploratory adaptive split-calibration experiment, not a
guaranteed conditional conformal coverage method.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors


ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "data" / "processed" / "model_dataset" / "model_dataset.csv"
OUTPUT_DIR = ROOT / "reports" / "adaptive_neighbor_uncertainty"
RANDOM_STATE = 42
GRID_DEGREES = 5.0
N_NEIGHBORS = 5
LEVELS = (80, 90, 95)


def pick_col(columns, candidates, label):
    for name in candidates:
        if name in columns:
            return name
    raise ValueError(
        f"Cannot find {label}. Tried {candidates}. "
        f"Available columns: {list(columns)}"
    )


def finite_sample_quantile(scores, alpha):
    scores = np.asarray(scores, dtype=float)
    scores = scores[np.isfinite(scores)]
    if not len(scores):
        raise ValueError("Empty calibration bin encountered.")
    rank = int(math.ceil((len(scores) + 1) * (1.0 - alpha)))
    rank = min(max(rank, 1), len(scores))
    return float(np.partition(scores, rank - 1)[rank - 1])


def main():
    print("=" * 78)
    print("TREMONLENS ML — ADAPTIVE UNCERTAINTY BY NEIGHBOUR SUPPORT")
    print("=" * 78)

    df = pd.read_csv(INPUT_PATH, low_memory=False)
    lat_col = pick_col(df.columns, ["latitude", "lat"], "latitude")
    lon_col = pick_col(df.columns, ["longitude", "lon", "lng"], "longitude")
    target_col = pick_col(df.columns, ["depth_km", "depth"], "depth")
    id_col = pick_col(df.columns, ["event_id", "usgs_event_id", "id"], "event ID")

    if "event_year" in df.columns:
        years = pd.to_numeric(df["event_year"], errors="coerce")
    else:
        time_col = pick_col(
            df.columns, ["time", "event_time", "datetime", "origin_time", "date"],
            "event year/timestamp"
        )
        years = pd.to_datetime(df[time_col], errors="coerce", utc=True).dt.year

    df["_year"] = years
    for col in [lat_col, lon_col, target_col]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    dev = df.loc[df["_year"].between(2000, 2017)].copy()
    dev = dev.dropna(subset=[id_col, lat_col, lon_col, target_col])
    valid = (
        np.isfinite(dev[lat_col]) & np.isfinite(dev[lon_col])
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
        pd.Series(lat_bin, index=dev.index).astype(str) + "_"
        + pd.Series(lon_bin, index=dev.index).astype(str)
    )
    groups = dev["_group"].to_numpy()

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

    train = dev.iloc[train_idx]
    calibration = dev.iloc[calibration_idx]
    assessment = dev.iloc[assessment_idx]

    g_train = set(train["_group"])
    g_cal = set(calibration["_group"])
    g_assess = set(assessment["_group"])
    assert g_train.isdisjoint(g_cal)
    assert g_train.isdisjoint(g_assess)
    assert g_cal.isdisjoint(g_assess)

    print(f"Training: {len(train):,} rows / {train['_group'].nunique():,} cells")
    print(f"Calibration: {len(calibration):,} rows / {calibration['_group'].nunique():,} cells")
    print(f"Assessment: {len(assessment):,} rows / {assessment['_group'].nunique():,} cells")
    print("Split seeds and method match the previous spatial holdout experiment.")

    train_coords = np.radians(train[[lat_col, lon_col]].to_numpy(dtype=float))
    cal_coords = np.radians(calibration[[lat_col, lon_col]].to_numpy(dtype=float))
    assess_coords = np.radians(assessment[[lat_col, lon_col]].to_numpy(dtype=float))
    y_train = train[target_col].to_numpy(dtype=float)
    y_cal = calibration[target_col].to_numpy(dtype=float)
    y_assess = assessment[target_col].to_numpy(dtype=float)

    knn = NearestNeighbors(
        n_neighbors=N_NEIGHBORS, algorithm="ball_tree", metric="haversine"
    ).fit(train_coords)

    cal_dist, cal_idx = knn.kneighbors(cal_coords)
    assess_dist, assess_idx = knn.kneighbors(assess_coords)
    radius = 6371.0088
    cal_support = cal_dist.mean(axis=1) * radius
    assess_support = assess_dist.mean(axis=1) * radius
    cal_pred = y_train[cal_idx].mean(axis=1)
    assess_pred = y_train[assess_idx].mean(axis=1)
    cal_abs_error = np.abs(cal_pred - y_cal)

    # Bin boundaries are learned from calibration support values only.
    cut_points = np.quantile(cal_support, [0.25, 0.50, 0.75])
    cal_bins = np.searchsorted(cut_points, cal_support, side="right")
    assess_bins = np.searchsorted(cut_points, assess_support, side="right")

    print("\nCalibration support cut points (km):")
    for i, value in enumerate(cut_points, start=1):
        print(f"  Q{i} boundary: {value:.3f} km")

    output = pd.DataFrame({
        "event_id": assessment[id_col].astype(str).to_numpy(),
        "actual_depth_km": y_assess,
        "predicted_depth_km": assess_pred,
        "mean_5_neighbor_distance_km": assess_support,
        "support_bin": [f"Q{b+1}" for b in assess_bins],
    })

    rows = []
    overall_rows = []
    for level in LEVELS:
        alpha = 1.0 - level / 100.0
        global_q = finite_sample_quantile(cal_abs_error, alpha)
        global_lower = assess_pred - global_q
        global_upper = assess_pred + global_q
        global_covered = (
            (y_assess >= global_lower) & (y_assess <= global_upper)
        )

        adaptive_lower = np.empty(len(assessment), dtype=float)
        adaptive_upper = np.empty(len(assessment), dtype=float)
        adaptive_q_by_bin = {}

        for bin_id in range(4):
            cal_mask = cal_bins == bin_id
            assess_mask = assess_bins == bin_id
            if not cal_mask.any():
                raise ValueError(f"No calibration records in Q{bin_id+1}.")
            q = finite_sample_quantile(cal_abs_error[cal_mask], alpha)
            adaptive_q_by_bin[bin_id] = q
            adaptive_lower[assess_mask] = assess_pred[assess_mask] - q
            adaptive_upper[assess_mask] = assess_pred[assess_mask] + q

            n_assess = int(assess_mask.sum())
            if n_assess:
                covered = (
                    (y_assess[assess_mask] >= adaptive_lower[assess_mask])
                    & (y_assess[assess_mask] <= adaptive_upper[assess_mask])
                )
                coverage = float(covered.mean() * 100.0)
                mean_abs_error = float(
                    np.mean(np.abs(assess_pred[assess_mask] - y_assess[assess_mask]))
                )
                mean_width = float(2.0 * q)
            else:
                coverage = float("nan")
                mean_abs_error = float("nan")
                mean_width = float("nan")

            rows.append({
                "nominal_level_pct": level,
                "support_bin": f"Q{bin_id+1}",
                "calibration_n": int(cal_mask.sum()),
                "assessment_n": n_assess,
                "calibration_mean_neighbor_distance_km": float(
                    cal_support[cal_mask].mean()
                ),
                "assessment_mean_neighbor_distance_km": (
                    float(assess_support[assess_mask].mean())
                    if n_assess else float("nan")
                ),
                "adaptive_half_width_km": q,
                "assessment_coverage_pct": coverage,
                "assessment_mae_km": mean_abs_error,
                "adaptive_interval_width_km": mean_width,
            })

        adaptive_covered = (
            (y_assess >= adaptive_lower) & (y_assess <= adaptive_upper)
        )
        adaptive_width = adaptive_upper - adaptive_lower
        overall_rows.append({
            "nominal_level_pct": level,
            "global_half_width_km": global_q,
            "global_assessment_coverage_pct": float(global_covered.mean() * 100),
            "global_mean_interval_width_km": float(2 * global_q),
            "adaptive_assessment_coverage_pct": float(adaptive_covered.mean() * 100),
            "adaptive_mean_interval_width_km": float(adaptive_width.mean()),
            "adaptive_minus_global_coverage_percentage_points": float(
                (adaptive_covered.mean() - global_covered.mean()) * 100
            ),
            "adaptive_minus_global_mean_width_km": float(
                adaptive_width.mean() - 2 * global_q
            ),
        })

        output[f"global_lower_{level}_km"] = global_lower
        output[f"global_upper_{level}_km"] = global_upper
        output[f"adaptive_lower_{level}_km"] = adaptive_lower
        output[f"adaptive_upper_{level}_km"] = adaptive_upper

        print(
            f"\n{level}%: global ±{global_q:.2f} km, "
            f"coverage {global_covered.mean()*100:.2f}% | "
            f"adaptive coverage {adaptive_covered.mean()*100:.2f}%, "
            f"mean adaptive width {adaptive_width.mean():.2f} km"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(
        OUTPUT_DIR / "adaptive_coverage_by_neighbor_quartile.csv", index=False
    )
    pd.DataFrame(overall_rows).to_csv(
        OUTPUT_DIR / "adaptive_vs_global_overall.csv", index=False
    )
    output.to_csv(
        OUTPUT_DIR / "assessment_predictions_global_and_adaptive.csv", index=False
    )

    manifest = {
        "experiment": "adaptive_uncertainty_stratified_by_neighbor_distance",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_file": str(INPUT_PATH.relative_to(ROOT)),
        "development_years_only": [2000, 2017],
        "final_temporal_test_accessed": False,
        "model": "Geographic KNN",
        "neighbors": N_NEIGHBORS,
        "split": "same 5-degree GroupShuffleSplit partition as previous experiment",
        "random_states": [RANDOM_STATE, RANDOM_STATE + 1],
        "calibration_bins": "four quartiles of mean distance to five nearest training events",
        "bin_boundaries_km": [float(x) for x in cut_points],
        "binning_features_available_at_prediction_time": True,
        "quantile": "finite-sample order statistic ceil((n+1)*(1-alpha))",
        "coverage_claim": (
            "Exploratory adaptive spatial holdout assessment only; no guaranteed "
            "conditional or marginal coverage is claimed."
        ),
    }
    with open(OUTPUT_DIR / "experiment_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nSaved reports to: {OUTPUT_DIR}")
    print("  - adaptive_coverage_by_neighbor_quartile.csv")
    print("  - adaptive_vs_global_overall.csv")
    print("  - assessment_predictions_global_and_adaptive.csv")
    print("  - experiment_manifest.json")
    print("\nNo final test data (2018–2026) was used.")


if __name__ == "__main__":
    main()

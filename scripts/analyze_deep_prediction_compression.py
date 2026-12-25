"""
TremorLens ML: Deep Prediction Compression Analysis

Uses development data and existing Experiment A spatial OOF predictions only.
No model training, tuning, or final-test access occurs.

Outputs:
  reports/deep_prediction_compression/
    compression_by_depth_band.csv
    compression_by_support_group.csv
    compression_by_fold.csv
    compression_manifest.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree


ROOT = Path(__file__).resolve().parents[1]
DEV_PATH = ROOT / "data/processed/temporal_split/development.csv"
OOF_PATH = ROOT / "reports/spatial_validation/experiment_A_random_forest_spatial_oof_predictions.csv"
DETAILS_PATH = ROOT / "reports/deep_spatial_oof_error_by_cell/deep_event_support_details.csv"
OUTPUT_DIR = ROOT / "reports/deep_prediction_compression"

CELL_SIZE_DEGREES = 5.0
DEEP_THRESHOLD_KM = 300.0
LOCAL_RADIUS_KM = 250.0
EARTH_RADIUS_KM = 6371.0088
SIMILAR_DEPTH_TOLERANCE_KM = 50.0
NEAREST_DEEP_K = 10
DEPTH_BINS = [300, 400, 500, 550, 600, 650, 700, np.inf]
DEPTH_LABELS = [
    "300-400 km", "400-500 km", "500-550 km",
    "550-600 km", "600-650 km", "650-700 km", ">700 km"
]


def make_spatial_cell(df: pd.DataFrame) -> np.ndarray:
    """Reproduce run_spatial_validation.py's original 5-degree grid exactly."""
    lat_bin = np.floor(
        (df["latitude"].to_numpy(dtype=float) + 90.0) / CELL_SIZE_DEGREES
    ).astype(int)
    lon_bin = np.floor(
        (df["longitude"].to_numpy(dtype=float) + 180.0) / CELL_SIZE_DEGREES
    ).astype(int)

    lat_bin = np.clip(lat_bin, 0, int(180 / CELL_SIZE_DEGREES) - 1)
    lon_bin = np.clip(lon_bin, 0, int(360 / CELL_SIZE_DEGREES) - 1)

    return np.char.add(
        np.char.add(np.char.zfill(lat_bin.astype(str), 2), "_"),
        np.char.zfill(lon_bin.astype(str), 2),
    )


def metrics(frame: pd.DataFrame) -> dict:
    actual = frame["actual_depth_km"].to_numpy(dtype=float)
    predicted = frame["predicted_depth_km"].to_numpy(dtype=float)
    signed = predicted - actual
    absolute = np.abs(signed)
    return {
        "records": int(len(frame)),
        "actual_median_km": float(np.median(actual)),
        "predicted_median_km": float(np.median(predicted)),
        "prediction_bias_km": float(np.mean(signed)),
        "MAE_km": float(np.mean(absolute)),
        "MedAE_km": float(np.median(absolute)),
        "underprediction_pct": float(np.mean(signed < 0) * 100.0),
    }


def summarize_groups(events: pd.DataFrame, group_col: str) -> pd.DataFrame:
    rows = []
    for group, part in events.groupby(group_col, dropna=False, sort=True):
        row = {group_col: group}
        row.update(metrics(part))
        for col in [
            "nearest_deep_training_km",
            "local_all_training_median_depth_km",
            "local_deep_training_median_depth_km",
            "nearest10_deep_training_median_depth_km",
            "local_deep_training_count_250km",
            "actual_minus_local_deep_median_km",
        ]:
            if col in part:
                row[f"{col}_median"] = (
                    float(part[col].median()) if part[col].notna().any() else None
                )
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    print("=" * 88)
    print("TREMORLENS ML - DEEP PREDICTION COMPRESSION ANALYSIS")
    print("=" * 88)
    print("No models will be trained.")
    print("No hyperparameter tuning will be performed.")
    print("Final test data will NOT be accessed.")
    print("Only development data and existing spatial OOF predictions will be used.")
    print("=" * 88)

    for path in [DEV_PATH, OOF_PATH, DETAILS_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Required input file not found: {path}")

    dev = pd.read_csv(DEV_PATH)
    oof = pd.read_csv(OOF_PATH)
    details = pd.read_csv(DETAILS_PATH)

    print(f"\nDevelopment records: {len(dev):,}")
    print(f"Spatial OOF records: {len(oof):,}")
    print(f"Deep support-detail records: {len(details):,}")

    required_dev = {"event_id", "latitude", "longitude", "depth_km"}
    required_oof = {
        "event_id", "latitude", "longitude", "spatial_cell", "fold",
        "actual_depth_km", "predicted_depth_km",
    }
    required_details = {"event_id", "fold"}
    if not required_dev.issubset(dev.columns):
        raise ValueError(f"Development data missing columns: {sorted(required_dev - set(dev.columns))}")
    if not required_oof.issubset(oof.columns):
        raise ValueError(f"Spatial OOF data missing columns: {sorted(required_oof - set(oof.columns))}")
    if not required_details.issubset(details.columns):
        raise ValueError(f"Deep details missing columns: {sorted(required_details - set(details.columns))}")

    if dev["event_id"].duplicated().any():
        raise ValueError("Development event_id values are not unique.")
    if oof["event_id"].duplicated().any():
        raise ValueError("Spatial OOF event_id values are not unique.")

    # Recreate the original geographic cell IDs for all development rows.
    dev = dev.copy()
    dev["spatial_cell_recreated"] = make_spatial_cell(dev)

    # Verify every OOF cell against the original grid and development coordinates.
    oof_check = oof[["event_id", "latitude", "longitude", "spatial_cell", "fold"]].merge(
        dev[["event_id", "latitude", "longitude", "spatial_cell_recreated"]],
        on="event_id", how="left", validate="one_to_one",
        suffixes=("_oof", "_dev"), indicator=True,
    )
    if (oof_check["_merge"] != "both").any():
        raise ValueError("Some OOF events cannot be matched uniquely to development data.")
    if not np.allclose(oof_check["latitude_oof"], oof_check["latitude_dev"], equal_nan=True):
        raise ValueError("OOF and development latitude values do not match.")
    if not np.allclose(oof_check["longitude_oof"], oof_check["longitude_dev"], equal_nan=True):
        raise ValueError("OOF and development longitude values do not match.")
    cell_mismatch = (
        oof_check["spatial_cell"].astype(str)
        != oof_check["spatial_cell_recreated"].astype(str)
    )
    if cell_mismatch.any():
        raise ValueError(f"{int(cell_mismatch.sum())} OOF cell IDs fail strict grid validation.")

    # Map each geographic cell to exactly one spatial validation fold.
    cell_fold_counts = oof.groupby("spatial_cell")["fold"].nunique()
    if (cell_fold_counts != 1).any():
        raise ValueError("A geographic cell appears in more than one validation fold.")
    cell_to_fold = oof.groupby("spatial_cell")["fold"].first().to_dict()
    dev["fold"] = dev["spatial_cell_recreated"].map(cell_to_fold)
    if dev["fold"].isna().any():
        raise ValueError(f"{int(dev['fold'].isna().sum())} development rows have no OOF fold mapping.")

    # Attach original OOF predictions to the corresponding development events.
    merged = oof[[
        "event_id", "fold", "actual_depth_km", "predicted_depth_km",
        "absolute_error_km", "spatial_cell",
    ]].merge(
        dev[["event_id", "latitude", "longitude", "depth_km", "spatial_cell_recreated"]],
        on="event_id", how="left", validate="one_to_one",
    )
    if merged["depth_km"].isna().any():
        raise ValueError("Some OOF events have missing development target depths.")
    target_mismatch = ~np.isclose(
        merged["actual_depth_km"].to_numpy(float),
        merged["depth_km"].to_numpy(float),
        equal_nan=True,
    )
    if target_mismatch.any():
        raise ValueError(f"{int(target_mismatch.sum())} OOF actual depths differ from development targets.")

    deep_oof = merged.loc[merged["actual_depth_km"] > DEEP_THRESHOLD_KM].copy()
    if len(deep_oof) != len(details):
        raise ValueError(
            f"Deep-event count mismatch: OOF has {len(deep_oof)}, support details has {len(details)}."
        )
    print(f"Strict geographic cell validation: PASS (0 mismatches)")
    print(f"Deep OOF events: {len(deep_oof):,}")

    # Retrospective support calculations use only the training portion for each
    # spatial fold. Coordinates are used for distance; depth is used only to
    # describe the training-depth distribution.
    support_rows = []
    folds = sorted(int(x) for x in oof["fold"].dropna().unique())

    for fold in folds:
        val = deep_oof.loc[deep_oof["fold"] == fold].copy()
        train = dev.loc[dev["fold"] != fold].copy()
        train = train.dropna(subset=["latitude", "longitude", "depth_km"])
        train_deep = train.loc[train["depth_km"] > DEEP_THRESHOLD_KM].copy()

        if train.empty:
            raise ValueError(f"No training records available for fold {fold}.")

        train_rad = np.radians(train[["latitude", "longitude"]].to_numpy(float))
        tree_all = BallTree(train_rad, metric="haversine")
        tree_deep = None
        deep_rad = None
        if not train_deep.empty:
            deep_rad = np.radians(train_deep[["latitude", "longitude"]].to_numpy(float))
            tree_deep = BallTree(deep_rad, metric="haversine")

        print(
            f"Fold {fold}: {len(val):,} deep validation events; "
            f"{len(train):,} training events; {len(train_deep):,} deep training events"
        )

        val_rad = np.radians(val[["latitude", "longitude"]].to_numpy(float))
        all_dist_rad, all_idx = tree_all.query_radius(
            val_rad, r=LOCAL_RADIUS_KM / EARTH_RADIUS_KM,
            return_distance=True, sort_results=True,
        )

        if tree_deep is not None:
            deep_nearest_dist, deep_nearest_idx = tree_deep.query(
                val_rad, k=1, return_distance=True,
            )
            k = min(NEAREST_DEEP_K, len(train_deep))
            deep10_dist, deep10_idx = tree_deep.query(
                val_rad, k=k, return_distance=True,
            )
        else:
            deep_nearest_dist = np.full((len(val), 1), np.nan)
            deep_nearest_idx = np.full((len(val), 1), -1, dtype=int)
            deep10_dist = np.empty((len(val), 0))
            deep10_idx = np.empty((len(val), 0), dtype=int)

        for pos, (_, event) in enumerate(val.iterrows()):
            local_all_idx = all_idx[pos]
            local_all_depths = train.iloc[local_all_idx]["depth_km"].to_numpy(float)
            local_deep_idx = np.array([], dtype=int)
            if tree_deep is not None:
                local_deep_idx = tree_deep.query_radius(
                    val_rad[pos:pos + 1],
                    r=LOCAL_RADIUS_KM / EARTH_RADIUS_KM,
                    return_distance=False,
                )[0]

            local_deep_depths = (
                train_deep.iloc[local_deep_idx]["depth_km"].to_numpy(float)
                if len(local_deep_idx) else np.array([], dtype=float)
            )

            if len(deep10_idx[pos]):
                nearest10_depths = train_deep.iloc[deep10_idx[pos]]["depth_km"].to_numpy(float)
                nearest10_median = float(np.median(nearest10_depths))
            else:
                nearest10_median = np.nan

            if len(local_deep_depths):
                local_deep_median = float(np.median(local_deep_depths))
                actual_minus_local = float(event["actual_depth_km"] - local_deep_median)
                similar = abs(actual_minus_local) <= SIMILAR_DEPTH_TOLERANCE_KM
                support_group = (
                    "Nearby deep support; similar local depth"
                    if similar else
                    "Nearby deep support; different local depth"
                )
            else:
                local_deep_median = np.nan
                actual_minus_local = np.nan
                support_group = "No deep support within 250 km"

            nearest_deep_km = (
                float(deep_nearest_dist[pos, 0] * EARTH_RADIUS_KM)
                if tree_deep is not None else np.nan
            )

            support_rows.append({
                "event_id": event["event_id"],
                "fold": int(fold),
                "spatial_cell": event["spatial_cell"],
                "actual_depth_km": float(event["actual_depth_km"]),
                "predicted_depth_km": float(event["predicted_depth_km"]),
                "latitude": float(event["latitude"]),
                "longitude": float(event["longitude"]),
                "nearest_deep_training_km": nearest_deep_km,
                "local_training_event_count_250km": int(len(local_all_idx)),
                "local_deep_training_count_250km": int(len(local_deep_idx)),
                "local_all_training_median_depth_km": (
                    float(np.median(local_all_depths)) if len(local_all_depths) else np.nan
                ),
                "local_deep_training_median_depth_km": local_deep_median,
                "nearest10_deep_training_median_depth_km": nearest10_median,
                "actual_minus_local_deep_median_km": actual_minus_local,
                "support_group": support_group,
            })

    events = pd.DataFrame(support_rows)
    if len(events) != len(deep_oof):
        raise ValueError("Support calculation did not produce exactly one row per deep OOF event.")

    # A depth-band analysis. Actual validation depth is used only to form
    # retrospective diagnostic bands, never as a predictor.
    events["actual_depth_band"] = pd.cut(
        events["actual_depth_km"],
        bins=DEPTH_BINS,
        labels=DEPTH_LABELS,
        right=True,
        include_lowest=False,
    )
    band_rows = []
    for band, part in events.groupby("actual_depth_band", observed=False):
        if len(part):
            row = {"actual_depth_band": str(band)}
            row.update(metrics(part))
            band_rows.append(row)
    by_band = pd.DataFrame(band_rows)

    by_support = summarize_groups(events, "support_group")

    fold_rows = []
    for (fold, band), part in events.groupby(["fold", "actual_depth_band"], observed=False):
        if len(part):
            row = {"fold": int(fold), "actual_depth_band": str(band)}
            row.update(metrics(part))
            row["no_deep_support_250km_pct"] = float(
                (part["local_deep_training_count_250km"] == 0).mean() * 100.0
            )
            row["nearest_deep_training_median_km"] = (
                float(part["nearest_deep_training_km"].median())
                if part["nearest_deep_training_km"].notna().any() else None
            )
            fold_rows.append(row)
    by_fold = pd.DataFrame(fold_rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "compression_by_depth_band.csv": by_band,
        "compression_by_support_group.csv": by_support,
        "compression_by_fold.csv": by_fold,
    }
    for filename, frame in outputs.items():
        path = OUTPUT_DIR / filename
        frame.to_csv(path, index=False)
        print(f"Saved: {path.relative_to(ROOT)}")

    manifest = {
        "analysis": "Deep prediction compression analysis",
        "deep_threshold_km": DEEP_THRESHOLD_KM,
        "local_support_radius_km": LOCAL_RADIUS_KM,
        "similar_depth_tolerance_km": SIMILAR_DEPTH_TOLERANCE_KM,
        "nearest_deep_training_k": NEAREST_DEEP_K,
        "earth_radius_km": EARTH_RADIUS_KM,
        "development_records": int(len(dev)),
        "spatial_oof_records": int(len(oof)),
        "deep_oof_events": int(len(events)),
        "validation_folds": folds,
        "strict_cell_validation_mismatches": 0,
        "final_test_accessed": False,
        "models_trained": False,
        "hyperparameter_tuning_performed": False,
        "original_data_modified": False,
        "existing_oof_predictions_modified": False,
        "method_notes": [
            "Training support is recomputed fold-by-fold, excluding all cells assigned to that validation fold.",
            "Distances use haversine distance on latitude/longitude with the stated Earth radius.",
            "Local depth medians describe training records only.",
            "Actual validation depth is used retrospectively for depth bands and local-depth similarity grouping; it is never a model input.",
            "Similar local depth is defined as absolute difference between actual validation depth and local deep-training median <= 50 km.",
            "Nearest-10 median uses the nearest available deep training records, up to ten.",
            "Associations are descriptive and do not establish causation.",
        ],
        "inputs": [
            str(DEV_PATH.relative_to(ROOT)),
            str(OOF_PATH.relative_to(ROOT)),
            str(DETAILS_PATH.relative_to(ROOT)),
        ],
        "outputs": [name for name in outputs] + ["compression_manifest.json"],
    }
    manifest_path = OUTPUT_DIR / "compression_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved: {manifest_path.relative_to(ROOT)}")

    print("\n" + "=" * 88)
    print("DEEP PREDICTION COMPRESSION SUMMARY")
    print("=" * 88)
    print(f"Deep OOF events: {len(events):,}")
    print(f"Overall deep-event MAE: {np.mean(np.abs(events['predicted_depth_km'] - events['actual_depth_km'])):.3f} km")
    print(f"Overall underprediction: {(events['predicted_depth_km'] < events['actual_depth_km']).mean() * 100:.2f}%")
    print("\nBy actual depth band:")
    if not by_band.empty:
        print(by_band.to_string(index=False))
    print("\nBy support group:")
    if not by_support.empty:
        print(by_support.to_string(index=False))
    print("\nBy fold and depth band:")
    if not by_fold.empty:
        print(by_fold.to_string(index=False))
    print("\nLimitations:")
    print("- Actual validation depth is used only for retrospective diagnostics, not model inputs.")
    print("- The local-depth similarity threshold is descriptive, not a validated scientific boundary.")
    print("- Local support comparisons may be confounded by region, depth distribution, and event density.")
    print("- These results do not establish causation.")
    print("\nModels trained: NO")
    print("Hyperparameter tuning: NO")
    print("Final test accessed: NO")
    print("Original data modified: NO")
    print("Existing OOF predictions modified: NO")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 88)


if __name__ == "__main__":
    main()

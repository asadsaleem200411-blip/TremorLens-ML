"""
TremorLens ML: Random Forest Prediction Range and Compression Diagnostics

Read-only diagnostic of existing Experiment A spatial OOF predictions.
No model training, tuning, or final-test access.
Negative depths are retained because they exist in the source dataset.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEV_PATH = ROOT / "data/processed/temporal_split/development.csv"
OOF_PATH = ROOT / "reports/spatial_validation/experiment_A_random_forest_spatial_oof_predictions.csv"
OUTPUT_DIR = ROOT / "reports/deep_prediction_range_diagnostics"

DEEP_THRESHOLD_KM = 300.0
DEPTH_BINS = [
    -np.inf, 0, 50, 100, 200, 300, 400, 500, 550, 600, 650, 700, np.inf
]
DEPTH_LABELS = [
    "<=0", "0-50", "50-100", "100-200", "200-300", "300-400",
    "400-500", "500-550", "550-600", "600-650", "650-700", ">700"
]
QUANTILES = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]


def distribution_summary(frame: pd.DataFrame, group_name: str, group_value) -> dict:
    actual = frame["actual_depth_km"].to_numpy(dtype=float)
    pred = frame["predicted_depth_km"].to_numpy(dtype=float)
    error = pred - actual
    abs_error = np.abs(error)
    positive_actual = actual > 0
    valid_ratios = pred[positive_actual] / actual[positive_actual]

    row = {
        "group": group_name,
        "group_value": group_value,
        "records": int(len(frame)),
        "actual_min_km": float(np.min(actual)),
        "actual_max_km": float(np.max(actual)),
        "predicted_min_km": float(np.min(pred)),
        "predicted_max_km": float(np.max(pred)),
        "actual_mean_km": float(np.mean(actual)),
        "predicted_mean_km": float(np.mean(pred)),
        "actual_median_km": float(np.median(actual)),
        "predicted_median_km": float(np.median(pred)),
        "mean_signed_error_pred_minus_actual_km": float(np.mean(error)),
        "MAE_km": float(np.mean(abs_error)),
        "MedAE_km": float(np.median(abs_error)),
        "underprediction_pct": float(np.mean(error < 0) * 100),
        "overprediction_pct": float(np.mean(error > 0) * 100),
        "within_20km_pct": float(np.mean(abs_error <= 20) * 100),
        "within_50km_pct": float(np.mean(abs_error <= 50) * 100),
        "positive_actual_ratio_records": int(positive_actual.sum()),
        "median_prediction_actual_ratio_positive_actual_only": (
            float(np.median(valid_ratios)) if len(valid_ratios) else np.nan
        ),
        "mean_prediction_actual_ratio_positive_actual_only": (
            float(np.mean(valid_ratios)) if len(valid_ratios) else np.nan
        ),
        "predictions_at_or_below_200km_pct": float(np.mean(pred <= 200) * 100),
        "predictions_at_or_below_300km_pct": float(np.mean(pred <= 300) * 100),
        "predictions_at_or_below_400km_pct": float(np.mean(pred <= 400) * 100),
    }
    for q in QUANTILES:
        suffix = f"q{int(q * 100):02d}"
        row[f"actual_{suffix}_km"] = float(np.quantile(actual, q))
        row[f"predicted_{suffix}_km"] = float(np.quantile(pred, q))
    return row


def recreate_spatial_cell(latitude: pd.Series, longitude: pd.Series) -> np.ndarray:
    """Exactly reproduce the validated 5-degree cell convention."""
    lat_bin = np.floor((latitude.to_numpy(float) + 90.0) / 5.0).astype(int)
    lon_bin = np.floor((longitude.to_numpy(float) + 180.0) / 5.0).astype(int)
    lat_bin = np.clip(lat_bin, 0, 35)
    lon_bin = np.clip(lon_bin, 0, 71)
    return (
        pd.Series(lat_bin).astype(str).str.zfill(2)
        + "_" + pd.Series(lon_bin).astype(str).str.zfill(2)
    ).to_numpy()


def main() -> None:
    print("=" * 88)
    print("TREMORLENS ML - RANDOM FOREST PREDICTION RANGE DIAGNOSTICS")
    print("=" * 88)
    print("Existing spatial OOF predictions only.")
    print("No models will be trained; no tuning; final test will NOT be accessed.")
    print("Negative actual depths will be retained, not discarded.")

    for path in [DEV_PATH, OOF_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Required input file not found: {path}")

    dev = pd.read_csv(DEV_PATH)
    oof = pd.read_csv(OOF_PATH)

    required_dev = {"event_id", "depth_km", "latitude", "longitude"}
    required_oof = {
        "event_id", "fold", "actual_depth_km", "predicted_depth_km",
        "spatial_cell",
    }
    if not required_dev.issubset(dev.columns):
        raise ValueError(f"Development file missing: {sorted(required_dev - set(dev.columns))}")
    if not required_oof.issubset(oof.columns):
        raise ValueError(f"OOF file missing: {sorted(required_oof - set(oof.columns))}")
    if dev["event_id"].duplicated().any() or oof["event_id"].duplicated().any():
        raise ValueError("Duplicate event_id values found; refusing ambiguous joins.")

    data = oof.merge(
        dev[["event_id", "depth_km"]],
        on="event_id",
        how="left",
        validate="one_to_one",
    )
    if data["depth_km"].isna().any():
        raise ValueError("Some OOF records did not match a development target.")
    if not np.allclose(
        data["actual_depth_km"].to_numpy(float),
        data["depth_km"].to_numpy(float),
        equal_nan=True,
    ):
        raise ValueError("OOF actual depths do not match development target depths.")

    for col in ["actual_depth_km", "predicted_depth_km"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    if data[["actual_depth_km", "predicted_depth_km"]].isna().any().any():
        raise ValueError("Missing or non-numeric actual/predicted depths found.")

    # Negative depths are retained: they are present in the original dataset.
    negative_actual_count = int((data["actual_depth_km"] < 0).sum())
    zero_actual_count = int((data["actual_depth_km"] == 0).sum())

    # Validate the OOF geographic cells against the same formula used by
    # run_spatial_validation.py.
    dev_cells = dev[["event_id", "latitude", "longitude"]].copy()
    dev_cells["spatial_cell_recreated"] = recreate_spatial_cell(
        dev_cells["latitude"], dev_cells["longitude"]
    )
    cell_check = oof[["event_id", "spatial_cell"]].merge(
        dev_cells[["event_id", "spatial_cell_recreated"]],
        on="event_id", how="left", validate="one_to_one",
    )
    if cell_check["spatial_cell_recreated"].isna().any():
        raise ValueError("Some OOF events could not be mapped to development coordinates.")
    mismatches = (
        cell_check["spatial_cell"].astype(str)
        != cell_check["spatial_cell_recreated"].astype(str)
    )
    if mismatches.any():
        raise ValueError(f"Spatial-cell validation failed for {int(mismatches.sum())} events.")

    # Build the fold assignment for every development row from the exact cell
    # mapping represented in the spatial OOF predictions.
    cell_fold_counts = oof.groupby("spatial_cell")["fold"].nunique()
    if (cell_fold_counts != 1).any():
        raise ValueError("A spatial cell maps to more than one validation fold.")
    cell_to_fold = oof.groupby("spatial_cell")["fold"].first().to_dict()
    dev_cells["fold"] = dev_cells["spatial_cell_recreated"].map(cell_to_fold)
    if dev_cells["fold"].isna().any():
        raise ValueError(
            f"{int(dev_cells['fold'].isna().sum())} development rows have no spatial OOF fold."
        )

    data["actual_depth_band"] = pd.cut(
        data["actual_depth_km"],
        bins=DEPTH_BINS,
        labels=DEPTH_LABELS,
        right=True,
        include_lowest=True,
    )
    data["prediction_actual_ratio"] = np.nan
    positive_mask = data["actual_depth_km"] > 0
    data.loc[positive_mask, "prediction_actual_ratio"] = (
        data.loc[positive_mask, "predicted_depth_km"]
        / data.loc[positive_mask, "actual_depth_km"]
    )
    data["signed_error_pred_minus_actual_km"] = (
        data["predicted_depth_km"] - data["actual_depth_km"]
    )
    data["absolute_error_km"] = data["signed_error_pred_minus_actual_km"].abs()
    data["is_deep"] = data["actual_depth_km"] > DEEP_THRESHOLD_KM

    print(f"\nDevelopment records: {len(dev):,}")
    print(f"Spatial OOF records: {len(oof):,}")
    print(f"Matched OOF records: {len(data):,}")
    print(f"Negative actual depths retained: {negative_actual_count:,}")
    print(f"Zero actual depths retained: {zero_actual_count:,}")
    print(f"Deep OOF records (>300 km): {int(data['is_deep'].sum()):,}")
    print("Strict spatial-cell validation: PASS (0 mismatches)")

    # A) Overall and deep-only distribution summaries.
    distribution_rows = [
        distribution_summary(data, "population", "all OOF events"),
        distribution_summary(data.loc[data["is_deep"]], "population", "deep OOF events >300 km"),
        distribution_summary(data.loc[~data["is_deep"]], "population", "events <=300 km"),
    ]

    # B) Actual-depth-band distributions.
    band_rows = []
    for band, part in data.groupby("actual_depth_band", observed=False):
        if len(part):
            band_rows.append(distribution_summary(part, "actual_depth_band", str(band)))
    by_band = pd.DataFrame(band_rows)

    # C) Fold distributions overall and deep-only.
    fold_rows = []
    for fold, part in data.groupby("fold", sort=True):
        fold_rows.append(distribution_summary(part, "fold_all", int(fold)))
        deep_part = part.loc[part["is_deep"]]
        if len(deep_part):
            fold_rows.append(distribution_summary(deep_part, "fold_deep", int(fold)))
    by_fold = pd.DataFrame(fold_rows)

    # D) Predicted-depth range counts, separately for deep and non-deep targets.
    pred_edges = [
        -np.inf, 0, 50, 100, 150, 200, 250, 300, 350, 400,
        500, 600, 700, np.inf
    ]
    pred_labels = [
        "<=0", "0-50", "50-100", "100-150", "150-200", "200-250",
        "250-300", "300-350", "350-400", "400-500", "500-600",
        "600-700", ">700"
    ]
    data["predicted_depth_range"] = pd.cut(
        data["predicted_depth_km"], bins=pred_edges, labels=pred_labels,
        right=True, include_lowest=True,
    )
    pred_range_rows = []
    for (is_deep, pred_range), part in data.groupby(
        ["is_deep", "predicted_depth_range"], observed=False
    ):
        population_n = int((data["is_deep"] == is_deep).sum())
        pred_range_rows.append({
            "population": "deep >300 km" if is_deep else "actual <=300 km",
            "predicted_depth_range_km": str(pred_range),
            "records": int(len(part)),
            "percentage_within_population": (
                float(len(part) / population_n * 100) if population_n else 0.0
            ),
            "actual_depth_median_km": (
                float(part["actual_depth_km"].median()) if len(part) else np.nan
            ),
        })
    prediction_ranges = pd.DataFrame(pred_range_rows)

    # E) Deep-event geographic-cell summary, retaining cells with >=10 events.
    deep = data.loc[data["is_deep"]].copy()
    cell_rows = []
    for cell, part in deep.groupby("spatial_cell", sort=True):
        if len(part) < 10:
            continue
        row = distribution_summary(part, "spatial_cell", str(cell))
        row["fold"] = int(part["fold"].iloc[0])
        cell_rows.append(row)
    by_cell = pd.DataFrame(cell_rows)
    if not by_cell.empty:
        by_cell = by_cell.sort_values(["MAE_km", "records"], ascending=[False, False])

    # F) Fold-specific training target range. For each validation fold, the
    # training pool is all development rows assigned to the other folds.
    target_range_rows = []
    dev_with_fold = dev[["event_id", "depth_km"]].merge(
        dev_cells[["event_id", "fold"]],
        on="event_id", how="left", validate="one_to_one",
    )
    if dev_with_fold["fold"].isna().any():
        raise ValueError("Fold assignment missing for development rows.")

    for fold in sorted(int(x) for x in data["fold"].dropna().unique()):
        train = dev_with_fold.loc[
            dev_with_fold["fold"] != fold, "depth_km"
        ].dropna().to_numpy(float)
        val = data.loc[data["fold"] == fold, "actual_depth_km"].to_numpy(float)
        pred = data.loc[data["fold"] == fold, "predicted_depth_km"].to_numpy(float)
        train_max = float(np.max(train))
        train_q99 = float(np.quantile(train, 0.99))
        target_range_rows.append({
            "fold": fold,
            "training_target_records": int(len(train)),
            "training_target_min_km": float(np.min(train)),
            "training_target_max_km": train_max,
            "training_target_median_km": float(np.median(train)),
            "training_target_q95_km": float(np.quantile(train, 0.95)),
            "training_target_q99_km": train_q99,
            "validation_actual_max_km": float(np.max(val)),
            "validation_actual_above_training_max_count": int(np.sum(val > train_max)),
            "validation_actual_above_training_q99_count": int(np.sum(val > train_q99)),
            "validation_prediction_max_km": float(np.max(pred)),
            "validation_prediction_above_training_max_count": int(np.sum(pred > train_max)),
        })
    target_ranges = pd.DataFrame(target_range_rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "prediction_distribution_overall.csv": pd.DataFrame(distribution_rows),
        "prediction_distribution_by_actual_depth_band.csv": by_band,
        "prediction_distribution_by_fold.csv": by_fold,
        "predicted_depth_range_counts.csv": prediction_ranges,
        "deep_prediction_distribution_by_cell_min10.csv": by_cell,
        "training_target_range_by_fold.csv": target_ranges,
    }
    for filename, frame in outputs.items():
        out = OUTPUT_DIR / filename
        frame.to_csv(out, index=False)
        print(f"Saved: {out.relative_to(ROOT)}")

    manifest = {
        "analysis": "Random Forest prediction range and deep prediction compression diagnostics",
        "development_records": int(len(dev)),
        "spatial_oof_records": int(len(oof)),
        "deep_oof_records": int(data["is_deep"].sum()),
        "negative_actual_depths_retained": negative_actual_count,
        "zero_actual_depths_retained": zero_actual_count,
        "deep_threshold_km": DEEP_THRESHOLD_KM,
        "validation_folds": [int(x) for x in sorted(data["fold"].dropna().unique())],
        "strict_spatial_cell_mismatches": 0,
        "models_trained": False,
        "hyperparameter_tuning_performed": False,
        "final_test_accessed": False,
        "original_data_modified": False,
        "existing_oof_predictions_modified": False,
        "notes": [
            "All results use existing spatial out-of-fold predictions.",
            "Negative and zero target depths are retained.",
            "Prediction/actual ratios are calculated only where actual depth is positive.",
            "Training target range is reconstructed by excluding the corresponding held-out spatial fold.",
            "For a standard RandomForestRegressor, predictions are averages of training target values in tree leaves and therefore should lie within the training target range.",
            "This is a range-level diagnostic, not a direct inspection of individual tree leaves.",
            "Descriptive associations do not establish causation.",
        ],
        "outputs": list(outputs.keys()) + ["diagnostic_manifest.json"],
    }
    (OUTPUT_DIR / "diagnostic_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    print("\n" + "=" * 88)
    print("OVERALL DISTRIBUTION")
    print("=" * 88)
    print(outputs["prediction_distribution_overall.csv"].to_string(index=False))
    print("\nDISTRIBUTION BY ACTUAL DEPTH BAND")
    print(by_band[[
        "group_value", "records", "actual_median_km", "predicted_median_km",
        "predicted_min_km", "predicted_max_km",
        "median_prediction_actual_ratio_positive_actual_only",
        "MAE_km", "underprediction_pct"
    ]].to_string(index=False))
    print("\nFOLD TARGET RANGE CHECK")
    print(target_ranges.to_string(index=False))
    print("\nCompleted. No model training, tuning, or final-test access.")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 88)


if __name__ == "__main__":
    main()

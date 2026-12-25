
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree


ROOT = Path(__file__).resolve().parents[1]

DEV_FILE = ROOT / "data/processed/temporal_split/development.csv"

OOF_FILE = (
    ROOT / "reports/spatial_validation/"
    "experiment_A_random_forest_spatial_oof_predictions.csv"
)

OUTPUT_DIR = ROOT / "reports/deep_error_depth_vs_coverage"

EARTH_RADIUS_KM = 6371.0088
DEEP_THRESHOLD_KM = 300.0
LOCAL_RADIUS_KM = 250.0


def coordinates(df):
    return np.radians(
        df[["latitude", "longitude"]].to_numpy(dtype=float)
    )


def prediction_column(df):
    for name in [
        "predicted_depth_km",
        "prediction",
        "y_pred",
        "predicted_depth",
        "prediction_km",
    ]:
        if name in df.columns:
            return name

    raise ValueError("Prediction column not found.")


def summarize(frame, group_columns):
    rows = []

    for keys, group in frame.groupby(
        group_columns, observed=True
    ):
        if not isinstance(keys, tuple):
            keys = (keys,)

        row = dict(zip(group_columns, keys))

        errors = group["abs_error_km"]
        signed = group["signed_error_km"]

        row.update({
            "records": len(group),
            "actual_median_km": group["actual_depth_km"].median(),
            "predicted_median_km": group["predicted_depth_km"].median(),
            "MAE_km": errors.mean(),
            "MedAE_km": errors.median(),
            "mean_signed_error_km": signed.mean(),
            "nearest_deep_training_median_km": (
                group["nearest_deep_training_km"].median()
            ),
            "local_deep_training_count_median": (
                group["local_deep_training_count"].median()
            ),
            "local_training_depth_median_km": (
                group["local_training_depth_median_km"].median()
            ),
            "target_minus_local_depth_median_km": (
                group["target_minus_local_depth_median_km"].median()
            ),
        })

        rows.append(row)

    return pd.DataFrame(rows)


def main():
    print("=" * 90)
    print("TREMORLENS ML - DEEP ERROR: DEPTH VS GEOGRAPHIC COVERAGE")
    print("=" * 90)
    print("Existing spatial OOF predictions only.")
    print("No models trained. No tuning. Final test not accessed.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------
    # 1. Load and validate
    # ------------------------------------------------------
    print("\n[1] Loading development and OOF data...")

    dev = pd.read_csv(DEV_FILE)
    oof = pd.read_csv(OOF_FILE)

    required_dev = [
        "event_id", "latitude", "longitude", "depth_km"
    ]
    required_oof = ["event_id", "fold", "spatial_cell"]

    for col in required_dev:
        if col not in dev.columns:
            raise ValueError(f"Missing development column: {col}")

    for col in required_oof:
        if col not in oof.columns:
            raise ValueError(f"Missing OOF column: {col}")

    pred_col = prediction_column(oof)

    if dev["event_id"].duplicated().any():
        raise ValueError("Duplicate development event IDs.")

    if oof["event_id"].duplicated().any():
        raise ValueError("Duplicate OOF event IDs.")

    data = dev.merge(
        oof[
            ["event_id", "fold", "spatial_cell", pred_col]
        ],
        on="event_id",
        how="inner",
        validate="one_to_one",
    )

    if len(data) != len(dev) or len(data) != len(oof):
        raise ValueError("Development and OOF records do not match.")

    data = data.rename(
        columns={pred_col: "predicted_depth_km"}
    )

    data["actual_depth_km"] = pd.to_numeric(
        data["depth_km"], errors="coerce"
    )
    data["predicted_depth_km"] = pd.to_numeric(
        data["predicted_depth_km"], errors="coerce"
    )

    data["fold"] = data["fold"].astype(int)

    if data[
        ["latitude", "longitude", "actual_depth_km",
         "predicted_depth_km"]
    ].isna().any().any():
        raise ValueError("Missing values in required numeric fields.")

    data["is_deep"] = (
        data["actual_depth_km"] > DEEP_THRESHOLD_KM
    )

    deep = data[data["is_deep"]].copy()

    deep["abs_error_km"] = (
        deep["actual_depth_km"]
        - deep["predicted_depth_km"]
    ).abs()

    deep["signed_error_km"] = (
        deep["predicted_depth_km"]
        - deep["actual_depth_km"]
    )

    print("Development:", len(data))
    print("Deep validation records:", len(deep))

    # ------------------------------------------------------
    # 2. Reconstruct fold-specific local training support
    # ------------------------------------------------------
    print("\n[2] Measuring nearby deep training examples...")

    support_frames = []

    for fold in sorted(data["fold"].unique()):
        validation = deep[deep["fold"] == fold].copy()

        training = data[data["fold"] != fold].copy()
        training_deep = training[
            training["is_deep"]
        ].copy()

        if training_deep.empty:
            raise ValueError(
                f"No deep training events in fold {fold}."
            )

        tree = BallTree(
            coordinates(training_deep),
            metric="haversine",
        )

        validation_coords = coordinates(validation)

        nearest_distances, nearest_indices = tree.query(
            validation_coords,
            k=1,
        )

        nearest_depths = training_deep[
            "actual_depth_km"
        ].to_numpy()[nearest_indices[:, 0]]

        radius_radians = LOCAL_RADIUS_KM / EARTH_RADIUS_KM

        local_indices = tree.query_radius(
            validation_coords,
            r=radius_radians,
        )

        local_counts = []
        local_medians = []
        local_p10 = []
        local_p90 = []

        training_depths = training_deep[
            "actual_depth_km"
        ].to_numpy()

        for indices in local_indices:
            values = training_depths[indices]

            local_counts.append(len(values))

            if len(values):
                local_medians.append(np.median(values))
                local_p10.append(np.percentile(values, 10))
                local_p90.append(np.percentile(values, 90))
            else:
                local_medians.append(np.nan)
                local_p10.append(np.nan)
                local_p90.append(np.nan)

        validation["nearest_deep_training_km"] = (
            nearest_distances[:, 0] * EARTH_RADIUS_KM
        )

        validation["nearest_deep_training_depth_km"] = (
            nearest_depths
        )

        validation["local_deep_training_count"] = (
            local_counts
        )

        validation["local_training_depth_median_km"] = (
            local_medians
        )

        validation["local_training_depth_p10_km"] = (
            local_p10
        )

        validation["local_training_depth_p90_km"] = (
            local_p90
        )

        validation["target_minus_local_depth_median_km"] = (
            validation["actual_depth_km"]
            - validation["local_training_depth_median_km"]
        )

        validation["target_minus_nearest_depth_km"] = (
            validation["actual_depth_km"]
            - validation["nearest_deep_training_depth_km"]
        )

        support_frames.append(validation)

        print(
            f"Fold {fold}: validation={len(validation)}, "
            f"deep training={len(training_deep)}"
        )

    result = pd.concat(
        support_frames,
        ignore_index=True,
    )

    # ------------------------------------------------------
    # 3. Create depth and distance bands
    # ------------------------------------------------------
    print("\n[3] Creating depth and coverage groups...")

    result["actual_depth_band"] = pd.cut(
        result["actual_depth_km"],
        bins=[300, 400, 500, 550, 600, 650, 700, np.inf],
        labels=[
            "300-400",
            "400-500",
            "500-550",
            "550-600",
            "600-650",
            "650-700",
            ">700",
        ],
        include_lowest=False,
    )

    result["nearest_distance_band"] = pd.cut(
        result["nearest_deep_training_km"],
        bins=[0, 50, 100, 150, 250, 500, 1000, np.inf],
        labels=[
            "0-50",
            "50-100",
            "100-150",
            "150-250",
            "250-500",
            "500-1000",
            ">1000",
        ],
        include_lowest=True,
    )

    result["local_support_group"] = np.where(
        result["local_deep_training_count"] == 0,
        "No deep training within 250 km",
        "At least one deep training event within 250 km",
    )

    # ------------------------------------------------------
    # 4. Error by actual depth
    # ------------------------------------------------------
    print("\n[4] Error by actual depth band...")

    depth_summary = summarize(
        result,
        ["actual_depth_band"],
    )

    print(depth_summary.to_string(index=False))

    # ------------------------------------------------------
    # 5. Error by nearest deep training distance
    # ------------------------------------------------------
    print("\n[5] Error by nearest deep training distance...")

    distance_summary = summarize(
        result,
        ["nearest_distance_band"],
    )

    print(distance_summary.to_string(index=False))

    # ------------------------------------------------------
    # 6. Depth x distance cross-tabulation
    # ------------------------------------------------------
    print("\n[6] Actual depth x nearest-training-distance...")

    cross_summary = summarize(
        result,
        ["actual_depth_band", "nearest_distance_band"],
    )

    print(
        cross_summary.sort_values(
            ["actual_depth_band", "nearest_distance_band"]
        ).to_string(index=False)
    )

    # ------------------------------------------------------
    # 7. Compare local training depth compatibility
    # ------------------------------------------------------
    print("\n[7] Error by local training depth support...")

    support_summary = summarize(
        result,
        ["local_support_group"],
    )

    print(support_summary.to_string(index=False))

    # ------------------------------------------------------
    # 8. Compare target vs nearby training depth
    # ------------------------------------------------------
    print("\n[8] Local training depth mismatch...")

    supported = result[
        result["local_deep_training_count"] > 0
    ].copy()

    supported["local_depth_difference_band"] = pd.cut(
        supported["target_minus_local_depth_median_km"],
        bins=[
            -np.inf, -200, -100, -50, 0,
            50, 100, 200, np.inf,
        ],
        labels=[
            "<-200",
            "-200 to -100",
            "-100 to -50",
            "-50 to 0",
            "0 to 50",
            "50 to 100",
            "100 to 200",
            ">200",
        ],
    )

    local_depth_summary = summarize(
        supported,
        ["local_depth_difference_band"],
    )

    print(local_depth_summary.to_string(index=False))

    # ------------------------------------------------------
    # 9. Save
    # ------------------------------------------------------
    print("\n[9] Saving results...")

    outputs = {
        "deep_event_support_details.csv": result,
        "error_by_actual_depth.csv": depth_summary,
        "error_by_nearest_training_distance.csv": distance_summary,
        "depth_distance_cross_analysis.csv": cross_summary,
        "error_by_local_support_availability.csv": support_summary,
        "error_by_local_depth_mismatch.csv": local_depth_summary,
    }

    for filename, frame in outputs.items():
        frame.to_csv(
            OUTPUT_DIR / filename,
            index=False,
        )

    manifest = {
        "analysis": "Deep earthquake error versus depth and coverage",
        "development_records": int(len(data)),
        "deep_event_records": int(len(result)),
        "deep_threshold_km": DEEP_THRESHOLD_KM,
        "local_radius_km": LOCAL_RADIUS_KM,
        "earth_radius_km": EARTH_RADIUS_KM,
        "models_trained": False,
        "hyperparameter_tuning": False,
        "final_test_accessed": False,
        "original_data_modified": False,
        "outputs": list(outputs.keys()),
        "method_note": (
            "Local support uses only deep training events from other "
            "spatial folds. Comparisons are descriptive and do not "
            "establish causation."
        ),
    }

    with open(
        OUTPUT_DIR / "investigation_manifest.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(manifest, f, indent=4)

    print("\n" + "=" * 90)
    print("ANALYSIS COMPLETED")
    print("=" * 90)
    print("Output:", OUTPUT_DIR)
    print("Models trained: NO")
    print("Final test accessed: NO")
    print("Original data modified: NO")


if __name__ == "__main__":
    main()

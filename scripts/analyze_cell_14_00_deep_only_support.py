
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree


ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEV_FILE = ROOT / "data/processed/temporal_split/development.csv"
OOF_FILE = (
    ROOT / "reports/spatial_validation/"
    "experiment_A_random_forest_spatial_oof_predictions.csv"
)
OUTPUT_DIR = ROOT / "reports/cell_14_00_deep_only_support"

TARGET_CELL = "14_00"
TARGET_FOLD = 2
DEEP_THRESHOLD_KM = 300.0
EARTH_RADIUS_KM = 6371.0088

RADII_KM = [100, 250, 500, 1000]
NEIGHBOR_COUNTS = [5, 10]


def require_columns(df, columns, name):
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{name} missing columns: {missing}")


def find_prediction_column(df):
    candidates = [
        "predicted_depth_km",
        "prediction",
        "y_pred",
        "predicted_depth",
        "prediction_km",
    ]
    for column in candidates:
        if column in df.columns:
            return column

    raise ValueError(
        "Prediction column not found. "
        f"Available columns: {list(df.columns)}"
    )


def metrics(group):
    errors = group["abs_error_km"].to_numpy(dtype=float)
    signed = group["signed_error_km"].to_numpy(dtype=float)

    return {
        "records": len(group),
        "MAE_km": float(np.mean(errors)),
        "MedAE_km": float(np.median(errors)),
        "within_20km_pct": float(np.mean(errors <= 20) * 100),
        "P90_error_km": float(np.percentile(errors, 90)),
        "mean_signed_error_km": float(np.mean(signed)),
        "median_actual_depth_km": float(
            group["actual_depth_km"].median()
        ),
        "median_predicted_depth_km": float(
            group["predicted_depth_km"].median()
        ),
    }


def grouped_metrics(df, group_columns):
    rows = []

    for keys, group in df.groupby(
        group_columns, dropna=False, sort=True
    ):
        if not isinstance(keys, tuple):
            keys = (keys,)

        row = dict(zip(group_columns, keys))
        row.update(metrics(group))
        rows.append(row)

    return pd.DataFrame(rows)


def main():
    print("=" * 90)
    print("TREMORLENS ML - CELL 14_00 DEEP-ONLY SUPPORT ANALYSIS")
    print("=" * 90)
    print("Only deep target earthquakes are analyzed.")
    print("No models will be trained.")
    print("Final test dataset will NOT be accessed.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------------
    # 1. Load development data and existing OOF predictions
    # --------------------------------------------------------------
    print("\n[1] Loading development data and RF OOF predictions...")

    dev = pd.read_csv(DEV_FILE)
    oof = pd.read_csv(OOF_FILE)

    require_columns(
        dev,
        ["event_id", "latitude", "longitude", "depth_km"],
        "Development data",
    )
    require_columns(
        oof,
        ["event_id", "fold", "spatial_cell"],
        "OOF predictions",
    )

    prediction_column = find_prediction_column(oof)

    if dev["event_id"].duplicated().any():
        raise ValueError("Duplicate event IDs in development data.")

    if oof["event_id"].duplicated().any():
        raise ValueError("Duplicate event IDs in OOF predictions.")

    data = dev.merge(
        oof[
            [
                "event_id",
                "fold",
                "spatial_cell",
                prediction_column,
            ]
        ],
        on="event_id",
        how="inner",
        validate="one_to_one",
    )

    if len(data) != len(dev) or len(data) != len(oof):
        raise ValueError("Development and OOF IDs do not match.")

    data = data.rename(
        columns={prediction_column: "predicted_depth_km"}
    )

    for column in [
        "latitude",
        "longitude",
        "depth_km",
        "predicted_depth_km",
    ]:
        data[column] = pd.to_numeric(
            data[column], errors="coerce"
        )

    if data[
        [
            "latitude",
            "longitude",
            "depth_km",
            "predicted_depth_km",
        ]
    ].isna().any().any():
        raise ValueError("Missing coordinates or depth values.")

    data["actual_depth_km"] = data["depth_km"]
    data["abs_error_km"] = (
        data["actual_depth_km"]
        - data["predicted_depth_km"]
    ).abs()
    data["signed_error_km"] = (
        data["predicted_depth_km"]
        - data["actual_depth_km"]
    )

    # --------------------------------------------------------------
    # 2. Reconstruct target and fold training data
    # --------------------------------------------------------------
    print("\n[2] Selecting cell 14_00 and fold 2...")

    target_all = data[
        (data["spatial_cell"] == TARGET_CELL)
        & (data["fold"] == TARGET_FOLD)
    ].copy()

    training = data[data["fold"] != TARGET_FOLD].copy()

    target = target_all[
        target_all["actual_depth_km"] > DEEP_THRESHOLD_KM
    ].copy()

    deep_training = training[
        training["actual_depth_km"] > DEEP_THRESHOLD_KM
    ].copy()

    if target.empty or deep_training.empty:
        raise ValueError("Deep target or deep training data is empty.")

    print("All target cell records:", len(target_all))
    print("Deep target records:", len(target))
    print("Deep training records:", len(deep_training))
    print("Training records overall:", len(training))

    # --------------------------------------------------------------
    # 3. Build nearest-neighbor indexes
    # --------------------------------------------------------------
    print("\n[3] Building geographic indexes...")

    coord_cols = ["latitude", "longitude"]

    target_coords = np.radians(
        target[coord_cols].to_numpy(dtype=float)
    )
    training_coords = np.radians(
        training[coord_cols].to_numpy(dtype=float)
    )
    deep_training_coords = np.radians(
        deep_training[coord_cols].to_numpy(dtype=float)
    )

    training_tree = BallTree(
        training_coords,
        metric="haversine",
    )
    deep_tree = BallTree(
        deep_training_coords,
        metric="haversine",
    )

    training_depths = training[
        "actual_depth_km"
    ].to_numpy(dtype=float)

    training_is_deep = (
        training["actual_depth_km"].to_numpy(dtype=float)
        > DEEP_THRESHOLD_KM
    )

    deep_training_depths = deep_training[
        "actual_depth_km"
    ].to_numpy(dtype=float)

    # --------------------------------------------------------------
    # 4. Nearest 10 overall training events
    # --------------------------------------------------------------
    print("\n[4] Calculating nearest 5 and 10 training events...")

    distances_rad, indices = training_tree.query(
        target_coords,
        k=10,
        return_distance=True,
    )

    distances_km = distances_rad * EARTH_RADIUS_KM

    nearest_deep_rad, nearest_deep_indices = deep_tree.query(
        target_coords,
        k=1,
        return_distance=True,
    )

    nearest_deep_km = (
        nearest_deep_rad[:, 0] * EARTH_RADIUS_KM
    )
    nearest_deep_depth = deep_training_depths[
        nearest_deep_indices[:, 0]
    ]

    per_event = pd.DataFrame({
        "event_id": target["event_id"].to_numpy(),
        "actual_depth_km": target["actual_depth_km"].to_numpy(),
        "predicted_depth_km": target["predicted_depth_km"].to_numpy(),
        "abs_error_km": target["abs_error_km"].to_numpy(),
        "signed_error_km": target["signed_error_km"].to_numpy(),
        "nearest_training_km": distances_km[:, 0],
        "nearest_deep_training_km": nearest_deep_km,
        "nearest_deep_training_depth_km": nearest_deep_depth,
        "nearest_deep_depth_difference_km": (
            nearest_deep_depth
            - target["actual_depth_km"].to_numpy()
        ),
    })

    for i in range(10):
        neighbor_depth = training_depths[indices[:, i]]
        neighbor_deep = training_is_deep[indices[:, i]]

        per_event[f"neighbor_{i + 1}_distance_km"] = (
            distances_km[:, i]
        )
        per_event[f"neighbor_{i + 1}_depth_km"] = (
            neighbor_depth
        )
        per_event[f"neighbor_{i + 1}_is_deep"] = (
            neighbor_deep
        )

    for k in NEIGHBOR_COUNTS:
        selected_depths = training_depths[indices[:, :k]]
        selected_deep = training_is_deep[indices[:, :k]]

        per_event[f"nearest_{k}_median_depth_km"] = (
            np.median(selected_depths, axis=1)
        )
        per_event[f"nearest_{k}_deep_count"] = (
            selected_deep.sum(axis=1)
        )
        per_event[f"nearest_{k}_deep_percentage"] = (
            selected_deep.mean(axis=1) * 100
        )
        per_event[f"nearest_{k}_depth_difference_km"] = (
            np.median(selected_depths, axis=1)
            - per_event["actual_depth_km"].to_numpy()
        )

    # --------------------------------------------------------------
    # 5. Deep-training availability at different radii
    # --------------------------------------------------------------
    print("\n[5] Calculating deep-training availability by radius...")

    radius_rows = []

    for radius_km in RADII_KM:
        radius_rad = radius_km / EARTH_RADIUS_KM

        deep_indices = deep_tree.query_radius(
            target_coords,
            r=radius_rad,
        )
        all_indices = training_tree.query_radius(
            target_coords,
            r=radius_rad,
        )

        deep_counts = np.array(
            [len(x) for x in deep_indices]
        )
        all_counts = np.array(
            [len(x) for x in all_indices]
        )

        per_event[
            f"deep_training_count_within_{radius_km}km"
        ] = deep_counts

        per_event[
            f"all_training_count_within_{radius_km}km"
        ] = all_counts

        per_event[
            f"has_deep_training_within_{radius_km}km"
        ] = deep_counts > 0

        radius_rows.append({
            "radius_km": radius_km,
            "deep_target_records": len(target),
            "with_deep_training": int(
                np.sum(deep_counts > 0)
            ),
            "without_deep_training": int(
                np.sum(deep_counts == 0)
            ),
            "median_deep_training_count": float(
                np.median(deep_counts)
            ),
            "median_all_training_count": float(
                np.median(all_counts)
            ),
        })

    radius_summary = pd.DataFrame(radius_rows)

    # --------------------------------------------------------------
    # 6. Compare errors by deep-training availability
    # --------------------------------------------------------------
    print("\n[6] Comparing errors among deep target events...")

    radius_error_rows = []

    for radius_km in RADII_KM:
        column = f"has_deep_training_within_{radius_km}km"

        for available, group in per_event.groupby(column):
            row = {
                "radius_km": radius_km,
                "deep_training_available": bool(available),
            }
            row.update(metrics(group))
            radius_error_rows.append(row)

    radius_error_summary = pd.DataFrame(radius_error_rows)

    # --------------------------------------------------------------
    # 7. Compare nearest 5 and 10 support
    # --------------------------------------------------------------
    print("\n[7] Comparing nearest-neighbor depth composition...")

    neighbor_error_rows = []

    for k in NEIGHBOR_COUNTS:
        column = f"nearest_{k}_deep_count"

        categories = [
            ("No deep neighbors", lambda x: x == 0),
            ("Some deep neighbors", lambda x: (x >= 1) & (x < k)),
            ("All neighbors deep", lambda x: x == k),
            ("At least half deep", lambda x: x >= k / 2),
        ]

        for label, condition in categories:
            mask = condition(per_event[column])

            group = per_event[mask]

            if group.empty:
                continue

            row = {
                "neighbor_count": k,
                "support_group": label,
            }
            row.update(metrics(group))
            neighbor_error_rows.append(row)

    neighbor_error_summary = pd.DataFrame(
        neighbor_error_rows
    )

    # --------------------------------------------------------------
    # 8. Compare nearest deep-event distance and depth similarity
    # --------------------------------------------------------------
    print("\n[8] Comparing nearest deep-event distance bands...")

    distance_bins = [
        0, 100, 150, 200, 250, 300, 400, 500, np.inf
    ]

    distance_labels = [
        "0-100 km",
        "100-150 km",
        "150-200 km",
        "200-250 km",
        "250-300 km",
        "300-400 km",
        "400-500 km",
        ">500 km",
    ]

    per_event["nearest_deep_distance_band"] = pd.cut(
        per_event["nearest_deep_training_km"],
        bins=distance_bins,
        labels=distance_labels,
        include_lowest=True,
        right=True,
    )

    distance_error_summary = grouped_metrics(
        per_event,
        ["nearest_deep_distance_band"],
    )

    # Depth difference between each target and its nearest deep training event.
    depth_difference_bins = [
        -np.inf, -200, -100, -50, 0, 50, 100, 200, np.inf
    ]

    depth_difference_labels = [
        "< -200 km",
        "-200 to -100 km",
        "-100 to -50 km",
        "-50 to 0 km",
        "0 to 50 km",
        "50 to 100 km",
        "100 to 200 km",
        "> 200 km",
    ]

    per_event["nearest_deep_depth_difference_band"] = pd.cut(
        per_event["nearest_deep_depth_difference_km"],
        bins=depth_difference_bins,
        labels=depth_difference_labels,
        include_lowest=True,
    )

    depth_difference_summary = grouped_metrics(
        per_event,
        ["nearest_deep_depth_difference_band"],
    )

    # --------------------------------------------------------------
    # 9. Save outputs
    # --------------------------------------------------------------
    print("\n[9] Saving results...")

    outputs = {
        "deep_target_per_event_support.csv": per_event,
        "deep_target_radius_support.csv": radius_summary,
        "deep_target_error_by_radius_support.csv": radius_error_summary,
        "deep_target_error_by_nearest_neighbors.csv": neighbor_error_summary,
        "deep_target_error_by_nearest_deep_distance.csv": distance_error_summary,
        "deep_target_error_by_nearest_deep_depth_difference.csv": (
            depth_difference_summary
        ),
    }

    for filename, frame in outputs.items():
        frame.to_csv(
            OUTPUT_DIR / filename,
            index=False,
        )

    manifest = {
        "analysis": "Cell 14_00 deep-target-only neighbor support",
        "target_cell": TARGET_CELL,
        "target_fold": TARGET_FOLD,
        "target_records": int(len(target)),
        "training_records": int(len(training)),
        "deep_training_records": int(len(deep_training)),
        "deep_threshold_km": DEEP_THRESHOLD_KM,
        "radii_km": RADII_KM,
        "nearest_neighbor_counts": NEIGHBOR_COUNTS,
        "models_trained": False,
        "final_test_accessed": False,
        "original_datasets_modified": False,
        "outputs": list(outputs.keys()),
        "interpretation_warning": (
            "All groups contain deep target events, but support groups "
            "may still differ in location and depth distribution. "
            "Associations do not establish causation."
        ),
    }

    with open(
        OUTPUT_DIR / "investigation_manifest.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(manifest, file, indent=4)

    # --------------------------------------------------------------
    # 10. Print key results
    # --------------------------------------------------------------
    print("\n" + "=" * 90)
    print("DEEP TARGET-ONLY INVESTIGATION RESULTS")
    print("=" * 90)

    print("\n[RESULT A] Deep training availability:")
    print(radius_summary.to_string(index=False))

    print("\n[RESULT B] RF error by deep training availability:")
    print(radius_error_summary.to_string(index=False))

    print("\n[RESULT C] RF error by nearest 5/10 neighbors:")
    print(neighbor_error_summary.to_string(index=False))

    print("\n[RESULT D] RF error by nearest deep-event distance:")
    print(distance_error_summary.to_string(index=False))

    print("\n[RESULT E] RF error by nearest deep-event depth difference:")
    print(depth_difference_summary.to_string(index=False))

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nDeep target events only:", len(target))
    print("Models retrained: NO")
    print("Final test accessed: NO")
    print("Original datasets modified: NO")


if __name__ == "__main__":
    main()

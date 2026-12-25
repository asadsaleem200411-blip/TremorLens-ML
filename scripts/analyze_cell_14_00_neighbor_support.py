
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree


ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEVELOPMENT_FILE = (
    ROOT / "data/processed/temporal_split/development.csv"
)

OOF_FILE = (
    ROOT
    / "reports/spatial_validation/"
    / "experiment_A_random_forest_spatial_oof_predictions.csv"
)

OUTPUT_DIR = ROOT / "reports/cell_14_00_neighbor_support"

TARGET_CELL = "14_00"
TARGET_FOLD = 2
EARTH_RADIUS_KM = 6371.0088
DEEP_THRESHOLD_KM = 300.0
RADII_KM = [100, 250, 500, 1000]
NEIGHBOR_COUNTS = [5, 10]


def require_columns(df, columns, label):
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(
            f"{label} is missing columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )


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
        "Could not identify the RF prediction column.\n"
        f"Available columns: {list(df.columns)}"
    )


def calculate_metrics(group):
    errors = group["abs_error_km"].to_numpy(dtype=float)
    signed = group["signed_error_km"].to_numpy(dtype=float)

    return {
        "records": len(group),
        "MAE_km": np.mean(errors),
        "MedAE_km": np.median(errors),
        "within_20km_pct": np.mean(errors <= 20) * 100,
        "P90_error_km": np.percentile(errors, 90),
        "mean_signed_error_km": np.mean(signed),
        "deep_target_pct": (
            group["actual_depth_km"].gt(DEEP_THRESHOLD_KM).mean()
            * 100
        ),
    }


def summarize_by_group(df, group_columns):
    rows = []

    for keys, group in df.groupby(
        group_columns, dropna=False, sort=True
    ):
        if not isinstance(keys, tuple):
            keys = (keys,)

        row = dict(zip(group_columns, keys))
        row.update(calculate_metrics(group))
        rows.append(row)

    return pd.DataFrame(rows)


def main():
    print("=" * 90)
    print("TREMORLENS ML - CELL 14_00 NEIGHBOR SUPPORT ANALYSIS")
    print("=" * 90)
    print("No models will be trained.")
    print("Only development data and existing RF OOF predictions will be used.")
    print("Final test dataset will NOT be accessed.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load development data and existing RF OOF predictions
    # ------------------------------------------------------------------
    print("\n[1] Loading development data and OOF predictions...")

    dev = pd.read_csv(DEVELOPMENT_FILE)
    oof = pd.read_csv(OOF_FILE)

    require_columns(
        dev,
        ["event_id", "latitude", "longitude", "depth_km"],
        "Development data",
    )
    require_columns(
        oof,
        ["event_id", "fold", "spatial_cell"],
        "RF OOF predictions",
    )

    prediction_column = find_prediction_column(oof)

    print("Development records:", len(dev))
    print("OOF records:", len(oof))
    print("Prediction column:", prediction_column)

    # ------------------------------------------------------------------
    # 2. Validate and merge
    # ------------------------------------------------------------------
    print("\n[2] Validating event IDs and merging...")

    if dev["event_id"].duplicated().any():
        raise ValueError("Duplicate event IDs in development data.")

    if oof["event_id"].duplicated().any():
        raise ValueError("Duplicate event IDs in OOF predictions.")

    merged = dev.merge(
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

    if len(merged) != len(dev) or len(merged) != len(oof):
        raise ValueError(
            "Development and OOF records do not match one-to-one."
        )

    merged = merged.rename(
        columns={prediction_column: "predicted_depth_km"}
    )

    merged["actual_depth_km"] = pd.to_numeric(
        merged["depth_km"], errors="coerce"
    )
    merged["predicted_depth_km"] = pd.to_numeric(
        merged["predicted_depth_km"], errors="coerce"
    )

    if merged[
        ["actual_depth_km", "predicted_depth_km"]
    ].isna().any().any():
        raise ValueError("Missing actual or predicted depths.")

    merged["abs_error_km"] = (
        merged["actual_depth_km"]
        - merged["predicted_depth_km"]
    ).abs()

    merged["signed_error_km"] = (
        merged["predicted_depth_km"]
        - merged["actual_depth_km"]
    )

    merged["is_deep"] = (
        merged["actual_depth_km"] > DEEP_THRESHOLD_KM
    )

    # ------------------------------------------------------------------
    # 3. Reconstruct target cell and its training data
    # ------------------------------------------------------------------
    print("\n[3] Selecting target cell and fold training data...")

    target = merged[
        (merged["spatial_cell"] == TARGET_CELL)
        & (merged["fold"] == TARGET_FOLD)
    ].copy()

    training = merged[
        merged["fold"] != TARGET_FOLD
    ].copy()

    if target.empty or training.empty:
        raise ValueError("Target or training dataset is empty.")

    print("Target cell:", TARGET_CELL)
    print("Target fold:", TARGET_FOLD)
    print("Target records:", len(target))
    print("Training records:", len(training))
    print(
        "Deep target records:",
        int(target["is_deep"].sum()),
    )
    print(
        "Deep training records:",
        int(training["is_deep"].sum()),
    )

    # ------------------------------------------------------------------
    # 4. Build geographic nearest-neighbor trees
    # ------------------------------------------------------------------
    print("\n[4] Building geographic neighbor indexes...")

    coordinate_columns = ["latitude", "longitude"]

    for name, frame in [
        ("Target", target),
        ("Training", training),
    ]:
        frame[coordinate_columns] = frame[
            coordinate_columns
        ].apply(pd.to_numeric, errors="coerce")

        if frame[coordinate_columns].isna().any().any():
            raise ValueError(f"{name} contains missing coordinates.")

    training_coords_rad = np.radians(
        training[coordinate_columns].to_numpy(dtype=float)
    )

    target_coords_rad = np.radians(
        target[coordinate_columns].to_numpy(dtype=float)
    )

    training_tree = BallTree(
        training_coords_rad,
        metric="haversine",
    )

    deep_training = training[
        training["is_deep"]
    ].copy()

    if deep_training.empty:
        raise ValueError("No deep training events available.")

    deep_coords_rad = np.radians(
        deep_training[coordinate_columns].to_numpy(dtype=float)
    )

    deep_tree = BallTree(
        deep_coords_rad,
        metric="haversine",
    )

    # Query the 10 nearest training events for every target.
    distances_rad, neighbor_indices = training_tree.query(
        target_coords_rad,
        k=10,
        return_distance=True,
    )

    distances_km = distances_rad * EARTH_RADIUS_KM

    nearest_deep_distances_rad, _ = deep_tree.query(
        target_coords_rad,
        k=1,
        return_distance=True,
    )

    nearest_deep_km = (
        nearest_deep_distances_rad[:, 0] * EARTH_RADIUS_KM
    )

    # ------------------------------------------------------------------
    # 5. Per-event nearest-neighbor depth support
    # ------------------------------------------------------------------
    print("\n[5] Calculating nearest 5 and 10 neighbor support...")

    training_depths = training[
        "actual_depth_km"
    ].to_numpy(dtype=float)

    training_is_deep = training[
        "is_deep"
    ].to_numpy(dtype=bool)

    per_event = pd.DataFrame({
        "event_id": target["event_id"].to_numpy(),
        "actual_depth_km": target["actual_depth_km"].to_numpy(),
        "predicted_depth_km": target["predicted_depth_km"].to_numpy(),
        "abs_error_km": target["abs_error_km"].to_numpy(),
        "signed_error_km": target["signed_error_km"].to_numpy(),
        "is_deep_target": target["is_deep"].to_numpy(),
        "nearest_training_km": distances_km[:, 0],
        "nearest_deep_training_km": nearest_deep_km,
    })

    for i in range(10):
        per_event[f"neighbor_{i + 1}_distance_km"] = (
            distances_km[:, i]
        )
        per_event[f"neighbor_{i + 1}_depth_km"] = (
            training_depths[neighbor_indices[:, i]]
        )
        per_event[f"neighbor_{i + 1}_is_deep"] = (
            training_is_deep[neighbor_indices[:, i]]
        )

    for k in NEIGHBOR_COUNTS:
        depth_matrix = training_depths[
            neighbor_indices[:, :k]
        ]
        deep_matrix = training_is_deep[
            neighbor_indices[:, :k]
        ]

        per_event[f"nearest_{k}_median_depth_km"] = np.median(
            depth_matrix, axis=1
        )
        per_event[f"nearest_{k}_mean_depth_km"] = np.mean(
            depth_matrix, axis=1
        )
        per_event[f"nearest_{k}_deep_count"] = np.sum(
            deep_matrix, axis=1
        )
        per_event[f"nearest_{k}_deep_percentage"] = (
            np.mean(deep_matrix, axis=1) * 100
        )

    # ------------------------------------------------------------------
    # 6. Count nearby training and deep training events
    # ------------------------------------------------------------------
    print("\n[6] Calculating local support at each geographic radius...")

    radius_rows = []

    for radius_km in RADII_KM:
        radius_rad = radius_km / EARTH_RADIUS_KM

        local_indices = training_tree.query_radius(
            target_coords_rad,
            r=radius_rad,
        )

        deep_local_indices = deep_tree.query_radius(
            target_coords_rad,
            r=radius_rad,
        )

        local_counts = np.array(
            [len(indices) for indices in local_indices]
        )
        deep_counts = np.array(
            [len(indices) for indices in deep_local_indices]
        )

        deep_percentages = np.divide(
            deep_counts,
            local_counts,
            out=np.zeros(len(local_counts), dtype=float),
            where=local_counts > 0,
        ) * 100

        per_event[f"training_count_within_{radius_km}km"] = (
            local_counts
        )
        per_event[f"deep_training_count_within_{radius_km}km"] = (
            deep_counts
        )
        per_event[f"deep_training_pct_within_{radius_km}km"] = (
            deep_percentages
        )

        per_event[f"has_deep_training_within_{radius_km}km"] = (
            deep_counts > 0
        )

        radius_rows.append({
            "radius_km": radius_km,
            "target_events": len(target),
            "events_with_local_training": int(
                np.sum(local_counts > 0)
            ),
            "events_with_deep_training": int(
                np.sum(deep_counts > 0)
            ),
            "events_without_deep_training": int(
                np.sum(deep_counts == 0)
            ),
            "median_training_count": float(
                np.median(local_counts)
            ),
            "median_deep_training_count": float(
                np.median(deep_counts)
            ),
            "median_deep_training_percentage": float(
                np.median(deep_percentages)
            ),
        })

    radius_summary = pd.DataFrame(radius_rows)

    # ------------------------------------------------------------------
    # 7. Compare RF errors by local deep-example availability
    # ------------------------------------------------------------------
    print("\n[7] Comparing RF errors by local support...")

    support_rows = []

    for radius_km in RADII_KM:
        support_column = (
            f"has_deep_training_within_{radius_km}km"
        )

        groups = per_event.groupby(
            support_column,
            dropna=False,
        )

        for has_support, group in groups:
            row = {
                "radius_km": radius_km,
                "deep_training_available": bool(has_support),
            }
            row.update(calculate_metrics(group))
            support_rows.append(row)

    support_error_summary = pd.DataFrame(support_rows)

    # Compare target events with different proportions of deep events
    # among their nearest 5 and nearest 10 training observations.
    nearest_rows = []

    for k in NEIGHBOR_COUNTS:
        count_column = f"nearest_{k}_deep_count"

        for label, mask in [
            ("No deep neighbors", per_event[count_column] == 0),
            ("At least one deep neighbor", per_event[count_column] >= 1),
            ("At least half are deep", per_event[count_column] >= (k / 2)),
        ]:
            group = per_event[mask]

            if group.empty:
                continue

            row = {
                "neighbor_count": k,
                "support_group": label,
            }
            row.update(calculate_metrics(group))
            nearest_rows.append(row)

    nearest_error_summary = pd.DataFrame(nearest_rows)

    # Separate shallow and deep target events as well.
    target_depth_rows = []

    for label, mask in [
        ("Deep targets", per_event["is_deep_target"]),
        ("Non-deep targets", ~per_event["is_deep_target"]),
    ]:
        group = per_event[mask]

        row = {"target_group": label}
        row.update(calculate_metrics(group))

        row["median_nearest_training_km"] = (
            group["nearest_training_km"].median()
        )
        row["median_nearest_deep_training_km"] = (
            group["nearest_deep_training_km"].median()
        )
        row["median_nearest_5_depth_km"] = (
            group["nearest_5_median_depth_km"].median()
        )
        row["median_nearest_10_depth_km"] = (
            group["nearest_10_median_depth_km"].median()
        )

        target_depth_rows.append(row)

    target_depth_summary = pd.DataFrame(target_depth_rows)

    # ------------------------------------------------------------------
    # 8. Summarize nearest-neighbor depth distributions
    # ------------------------------------------------------------------
    print("\n[8] Summarizing nearest-neighbor depth distributions...")

    neighbor_depth_rows = []

    for k in NEIGHBOR_COUNTS:
        column = f"nearest_{k}_median_depth_km"

        for label, mask in [
            ("All target events", np.ones(len(per_event), dtype=bool)),
            ("Deep target events", per_event["is_deep_target"]),
            ("Non-deep target events", ~per_event["is_deep_target"]),
        ]:
            values = per_event.loc[mask, column]

            neighbor_depth_rows.append({
                "neighbor_count": k,
                "target_group": label,
                "records": len(values),
                "median_neighbor_depth_km": values.median(),
                "mean_neighbor_depth_km": values.mean(),
                "p10_neighbor_depth_km": values.quantile(0.10),
                "p90_neighbor_depth_km": values.quantile(0.90),
            })

    neighbor_depth_summary = pd.DataFrame(neighbor_depth_rows)

    # ------------------------------------------------------------------
    # 9. Save results
    # ------------------------------------------------------------------
    print("\n[9] Saving investigation outputs...")

    outputs = {
        "per_event_neighbor_support.csv": per_event,
        "local_radius_support.csv": radius_summary,
        "rf_error_by_deep_support.csv": support_error_summary,
        "rf_error_by_nearest_neighbors.csv": nearest_error_summary,
        "rf_error_by_target_depth_group.csv": target_depth_summary,
        "nearest_neighbor_depth_summary.csv": neighbor_depth_summary,
    }

    for filename, dataframe in outputs.items():
        dataframe.to_csv(
            OUTPUT_DIR / filename,
            index=False,
        )

    manifest = {
        "analysis": "Cell 14_00 nearest-neighbor support investigation",
        "target_cell": TARGET_CELL,
        "target_fold": TARGET_FOLD,
        "target_records": int(len(target)),
        "training_records": int(len(training)),
        "deep_threshold_km": DEEP_THRESHOLD_KM,
        "neighbor_counts": NEIGHBOR_COUNTS,
        "radii_km": RADII_KM,
        "prediction_column": "predicted_depth_km",
        "source_prediction_column": prediction_column,
        "models_trained": False,
        "final_test_accessed": False,
        "original_datasets_modified": False,
        "interpretation_warning": (
            "Associations between local support and errors do not "
            "establish causation."
        ),
        "outputs": list(outputs.keys()),
    }

    with open(
        OUTPUT_DIR / "investigation_manifest.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(manifest, file, indent=4)

    print("\n" + "=" * 90)
    print("INVESTIGATION COMPLETED")
    print("=" * 90)

    print("\nLocal support summary:")
    print(radius_summary.to_string(index=False))

    print("\nRF error by deep-training availability:")
    print(support_error_summary.to_string(index=False))

    print("\nRF error by nearest-neighbor support:")
    print(nearest_error_summary.to_string(index=False))

    print("\nRF error by target depth group:")
    print(target_depth_summary.to_string(index=False))

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nFinal test accessed: NO")
    print("Models retrained: NO")
    print("Original datasets modified: NO")


if __name__ == "__main__":
    main()


from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree


ROOT = Path(__file__).resolve().parents[1]

DEV_FILE = ROOT / "data/processed/temporal_split/development.csv"
OOF_FILE = (
    ROOT
    / "reports/spatial_validation/"
    / "experiment_A_random_forest_spatial_oof_predictions.csv"
)

OUTPUT_DIR = ROOT / "reports/cell_14_00_local_coverage"

TARGET_CELL = "14_00"
TARGET_FOLD = 2

EARTH_RADIUS_KM = 6371.0088
DISTANCE_THRESHOLDS_KM = [100, 250, 500, 1000]


def section(title):
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)


def depth_summary(df, label):
    depth = pd.to_numeric(df["depth_km"], errors="coerce")
    depth = depth.dropna()

    if len(depth) == 0:
        return {
            "group": label,
            "records": 0,
        }

    return {
        "group": label,
        "records": len(depth),
        "deep_records": int((depth > 300).sum()),
        "deep_percentage": round((depth > 300).mean() * 100, 3),
        "mean_depth_km": round(depth.mean(), 3),
        "median_depth_km": round(depth.median(), 3),
        "p10_depth_km": round(depth.quantile(0.10), 3),
        "p25_depth_km": round(depth.quantile(0.25), 3),
        "p75_depth_km": round(depth.quantile(0.75), 3),
        "p90_depth_km": round(depth.quantile(0.90), 3),
        "maximum_depth_km": round(depth.max(), 3),
    }


def main():
    print("=" * 90)
    print("TREMORLENS ML - CELL 14_00 LOCAL GEOGRAPHIC COVERAGE")
    print("=" * 90)
    print("No models will be trained.")
    print("Only development data and existing OOF predictions will be used.")
    print("Final test dataset will NOT be accessed.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------
    # 1. Load development dataset and existing OOF predictions
    # ---------------------------------------------------------

    section("[1] Loading development data and OOF predictions")

    dev = pd.read_csv(DEV_FILE)
    oof = pd.read_csv(OOF_FILE)

    print("Development records:", len(dev))
    print("OOF prediction records:", len(oof))

    required_dev = {
        "event_id", "latitude", "longitude", "depth_km"
    }
    required_oof = {
        "event_id", "fold", "spatial_cell",
        "actual_depth_km", "predicted_depth_km"
    }

    if not required_dev.issubset(dev.columns):
        raise ValueError(
            f"Missing development columns: {required_dev - set(dev.columns)}"
        )

    if not required_oof.issubset(oof.columns):
        raise ValueError(
            f"Missing OOF columns: {required_oof - set(oof.columns)}"
        )

    if dev["event_id"].duplicated().any():
        raise ValueError("Duplicate event IDs in development dataset.")

    if oof["event_id"].duplicated().any():
        raise ValueError("Duplicate event IDs in OOF predictions.")

    # ---------------------------------------------------------
    # 2. Attach fold assignments to development data
    # ---------------------------------------------------------

    section("[2] Validating event IDs and fold assignments")

    fold_map = oof[["event_id", "fold", "spatial_cell"]].copy()

    data = dev.merge(
        fold_map,
        on="event_id",
        how="left",
        validate="one_to_one",
        indicator=True
    )

    unmatched = int((data["_merge"] != "both").sum())

    print("Matched records:", len(data) - unmatched)
    print("Unmatched records:", unmatched)

    if unmatched:
        raise ValueError("Some development events have no OOF fold assignment.")

    data = data.drop(columns=["_merge"])

    data["latitude"] = pd.to_numeric(data["latitude"], errors="coerce")
    data["longitude"] = pd.to_numeric(data["longitude"], errors="coerce")
    data["depth_km"] = pd.to_numeric(data["depth_km"], errors="coerce")

    # ---------------------------------------------------------
    # 3. Select held-out cell and reconstruct training data
    # ---------------------------------------------------------

    section("[3] Selecting cell 14_00 and reconstructing fold 2")

    target = data[
        (data["spatial_cell"].astype(str) == TARGET_CELL)
        & (data["fold"] == TARGET_FOLD)
    ].copy()

    training = data[data["fold"] != TARGET_FOLD].copy()

    print("Target cell:", TARGET_CELL)
    print("Target fold:", TARGET_FOLD)
    print("Held-out cell records:", len(target))
    print("Fold 2 training records:", len(training))

    if target.empty:
        raise ValueError("No target records found for cell 14_00.")

    if not (target["fold"] == TARGET_FOLD).all():
        raise ValueError("Unexpected target fold.")

    if set(target["event_id"]) & set(training["event_id"]):
        raise ValueError("Data leakage: target events found in training.")

    target = target.dropna(
        subset=["latitude", "longitude", "depth_km"]
    ).copy()

    training = training.dropna(
        subset=["latitude", "longitude", "depth_km"]
    ).copy()

    # ---------------------------------------------------------
    # 4. Geographic location of target cell
    # ---------------------------------------------------------

    section("[4] Geographic location of cell 14_00")

    location_summary = {
        "cell": TARGET_CELL,
        "fold": TARGET_FOLD,
        "records": len(target),
        "latitude_min": float(target["latitude"].min()),
        "latitude_max": float(target["latitude"].max()),
        "latitude_median": float(target["latitude"].median()),
        "longitude_min": float(target["longitude"].min()),
        "longitude_max": float(target["longitude"].max()),
        "longitude_median": float(target["longitude"].median()),
    }

    for key, value in location_summary.items():
        print(f"{key}: {value}")

    # ---------------------------------------------------------
    # 5. Overall target and training depth distributions
    # ---------------------------------------------------------

    section("[5] Target cell versus fold 2 training distribution")

    distribution_rows = [
        depth_summary(target, "Cell 14_00 validation"),
        depth_summary(training, "All fold 2 training"),
        depth_summary(
            training[training["depth_km"] > 300],
            "Fold 2 training: deep only"
        ),
        depth_summary(
            target[target["depth_km"] > 300],
            "Cell 14_00 validation: deep only"
        ),
    ]

    distribution_df = pd.DataFrame(distribution_rows)
    print(distribution_df.to_string(index=False))

    # ---------------------------------------------------------
    # 6. Build geographic BallTree
    # ---------------------------------------------------------

    section("[6] Building geographic nearest-neighbor index")

    train_coords = np.radians(
        training[["latitude", "longitude"]].to_numpy()
    )

    target_coords = np.radians(
        target[["latitude", "longitude"]].to_numpy()
    )

    tree_all = BallTree(train_coords, metric="haversine")

    deep_training = training[
        training["depth_km"] > 300
    ].copy()

    tree_deep = BallTree(
        np.radians(
            deep_training[["latitude", "longitude"]].to_numpy()
        ),
        metric="haversine"
    )

    print("Training events indexed:", len(training))
    print("Deep training events indexed:", len(deep_training))
    print("Target events:", len(target))

    # ---------------------------------------------------------
    # 7. Nearest training event distances for each target
    # ---------------------------------------------------------

    section("[7] Calculating nearest training-event distances")

    nearest_all_dist, nearest_all_idx = tree_all.query(
        target_coords,
        k=1
    )

    nearest_deep_dist, nearest_deep_idx = tree_deep.query(
        target_coords,
        k=1
    )

    target_analysis = target[
        ["event_id", "latitude", "longitude", "depth_km"]
    ].copy()

    target_analysis["nearest_training_km"] = (
        nearest_all_dist[:, 0] * EARTH_RADIUS_KM
    )

    target_analysis["nearest_training_depth_km"] = (
        training.iloc[nearest_all_idx[:, 0]]["depth_km"].to_numpy()
    )

    target_analysis["nearest_deep_training_km"] = (
        nearest_deep_dist[:, 0] * EARTH_RADIUS_KM
    )

    target_analysis["nearest_deep_training_depth_km"] = (
        deep_training.iloc[nearest_deep_idx[:, 0]]["depth_km"].to_numpy()
    )

    target_analysis["is_deep"] = target_analysis["depth_km"] > 300

    nearest_summary = []

    for group_name, group in [
        ("All target events", target_analysis),
        ("Deep target events", target_analysis[target_analysis["is_deep"]]),
        ("Non-deep target events", target_analysis[~target_analysis["is_deep"]]),
    ]:
        for distance_column in [
            "nearest_training_km",
            "nearest_deep_training_km"
        ]:
            values = group[distance_column]

            nearest_summary.append({
                "group": group_name,
                "distance_type": distance_column,
                "records": len(values),
                "median_distance_km": values.median(),
                "p90_distance_km": values.quantile(0.90),
                "maximum_distance_km": values.max(),
            })

    nearest_summary_df = pd.DataFrame(nearest_summary)
    print(nearest_summary_df.round(3).to_string(index=False))

    # ---------------------------------------------------------
    # 8. Local training coverage at several radii
    # ---------------------------------------------------------

    section("[8] Local training coverage at different radii")

    radius_results = []
    local_event_results = []

    for radius_km in DISTANCE_THRESHOLDS_KM:

        radius_radians = radius_km / EARTH_RADIUS_KM

        neighborhoods = tree_all.query_radius(
            target_coords,
            r=radius_radians
        )

        per_target_counts = []
        per_target_deep_counts = []
        per_target_deep_percentages = []

        pooled_indices = set()

        for i, indices in enumerate(neighborhoods):

            pooled_indices.update(indices.tolist())

            local = training.iloc[indices]

            count = len(local)
            deep_count = int((local["depth_km"] > 300).sum())

            deep_percentage = (
                deep_count / count * 100 if count else np.nan
            )

            per_target_counts.append(count)
            per_target_deep_counts.append(deep_count)
            per_target_deep_percentages.append(deep_percentage)

            local_event_results.append({
                "target_event_id": target.iloc[i]["event_id"],
                "target_depth_km": target.iloc[i]["depth_km"],
                "radius_km": radius_km,
                "local_training_count": count,
                "local_deep_training_count": deep_count,
                "local_deep_percentage": deep_percentage,
            })

        pooled = training.iloc[sorted(pooled_indices)]

        radius_results.append({
            "radius_km": radius_km,
            "target_events": len(target),
            "pooled_unique_training_events": len(pooled),
            "pooled_deep_training_events": int(
                (pooled["depth_km"] > 300).sum()
            ),
            "pooled_deep_percentage": (
                float((pooled["depth_km"] > 300).mean() * 100)
                if len(pooled) else np.nan
            ),
            "median_local_training_count": float(
                np.median(per_target_counts)
            ),
            "median_local_deep_count": float(
                np.median(per_target_deep_counts)
            ),
            "median_local_deep_percentage": float(
                np.nanmedian(per_target_deep_percentages)
            ),
            "target_events_with_zero_local_training": int(
                np.sum(np.array(per_target_counts) == 0)
            ),
        })

    radius_df = pd.DataFrame(radius_results)

    print(radius_df.round(3).to_string(index=False))

    # ---------------------------------------------------------
    # 9. Compare nearby training depths with target depths
    # ---------------------------------------------------------

    section("[9] Comparing local training depth distributions")

    local_distribution_rows = []

    for radius_km in DISTANCE_THRESHOLDS_KM:

        radius_radians = radius_km / EARTH_RADIUS_KM

        neighborhoods = tree_all.query_radius(
            target_coords,
            r=radius_radians
        )

        pooled_indices = set()

        for indices in neighborhoods:
            pooled_indices.update(indices.tolist())

        local_training = training.iloc[sorted(pooled_indices)]

        local_distribution_rows.append(
            depth_summary(
                local_training,
                f"Training within {radius_km} km"
            )
        )

    local_distribution_rows.append(
        depth_summary(target, "Cell 14_00 validation")
    )

    local_distribution_df = pd.DataFrame(local_distribution_rows)

    print(local_distribution_df.round(3).to_string(index=False))

    # ---------------------------------------------------------
    # 10. Compare deep and non-deep training events locally
    # ---------------------------------------------------------

    section("[10] Local training depth-group counts")

    local_group_rows = []

    for radius_km in DISTANCE_THRESHOLDS_KM:

        radius_radians = radius_km / EARTH_RADIUS_KM

        neighborhoods = tree_all.query_radius(
            target_coords,
            r=radius_radians
        )

        pooled_indices = set()

        for indices in neighborhoods:
            pooled_indices.update(indices.tolist())

        local = training.iloc[sorted(pooled_indices)]

        for group_name, subset in [
            ("Deep", local[local["depth_km"] > 300]),
            ("Non-deep", local[local["depth_km"] <= 300]),
        ]:
            local_group_rows.append({
                "radius_km": radius_km,
                "depth_group": group_name,
                "records": len(subset),
                "median_depth_km": (
                    subset["depth_km"].median()
                    if len(subset) else np.nan
                ),
                "mean_depth_km": (
                    subset["depth_km"].mean()
                    if len(subset) else np.nan
                ),
            })

    local_groups_df = pd.DataFrame(local_group_rows)
    print(local_groups_df.round(3).to_string(index=False))

    # ---------------------------------------------------------
    # 11. Save results
    # ---------------------------------------------------------

    section("[11] Saving investigation outputs")

    target_analysis.to_csv(
        OUTPUT_DIR / "target_event_nearest_training.csv",
        index=False
    )

    nearest_summary_df.to_csv(
        OUTPUT_DIR / "nearest_training_distance_summary.csv",
        index=False
    )

    radius_df.to_csv(
        OUTPUT_DIR / "local_training_coverage_by_radius.csv",
        index=False
    )

    local_distribution_df.to_csv(
        OUTPUT_DIR / "local_depth_distributions.csv",
        index=False
    )

    local_groups_df.to_csv(
        OUTPUT_DIR / "local_training_depth_groups.csv",
        index=False
    )

    pd.DataFrame(local_event_results).to_csv(
        OUTPUT_DIR / "per_target_local_coverage.csv",
        index=False
    )

    manifest = {
        "target_cell": TARGET_CELL,
        "target_fold": TARGET_FOLD,
        "target_records": int(len(target)),
        "training_records": int(len(training)),
        "deep_target_records": int(
            (target["depth_km"] > 300).sum()
        ),
        "distance_thresholds_km": DISTANCE_THRESHOLDS_KM,
        "final_test_accessed": False,
        "models_trained": False,
        "original_data_modified": False,
        "method": (
            "Haversine BallTree; training events reconstructed "
            "from existing spatial OOF fold assignments."
        ),
    }

    with open(
        OUTPUT_DIR / "investigation_manifest.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(manifest, file, indent=4)

    print("Target records:", len(target))
    print("Training records:", len(training))
    print("Final test accessed: NO")
    print("Models retrained: NO")
    print("Original datasets modified: NO")
    print("\nOutput directory:")
    print(OUTPUT_DIR)
    print("\nInvestigation completed successfully.")


if __name__ == "__main__":
    main()

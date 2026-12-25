
from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.neighbors import BallTree

# ============================================================
# TREMORLENS ML
# DEEP EARTHQUAKE TRAINING-COVERAGE INVESTIGATION
#
# Existing spatial OOF predictions + development dataset.
# No model retraining.
# No final-test access.
# No source-data modification.
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

PREDICTIONS_FILE = (
    ROOT / "reports/spatial_validation/"
    "experiment_A_random_forest_spatial_oof_predictions.csv"
)

DEVELOPMENT_FILE = (
    ROOT / "data/processed/temporal_split/development.csv"
)

OUTPUT_DIR = (
    ROOT / "reports/deep_training_coverage"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEEP_THRESHOLD_KM = 300.0
EARTH_RADIUS_KM = 6371.0088

DISTANCE_THRESHOLDS_KM = [100, 250, 500, 1000]
TARGET_CELL = "14_00"

# ------------------------------------------------------------
# 1. Helper functions
# ------------------------------------------------------------

def error_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    valid = np.isfinite(actual) & np.isfinite(predicted)

    actual = actual[valid]
    predicted = predicted[valid]

    if len(actual) == 0:
        return {
            "records": 0,
            "actual_median_km": np.nan,
            "predicted_median_km": np.nan,
            "mae_km": np.nan,
            "median_ae_km": np.nan,
            "within_20km_pct": np.nan,
            "mean_signed_error_km": np.nan,
        }

    signed = predicted - actual
    absolute = np.abs(signed)

    return {
        "records": len(actual),
        "actual_median_km": np.median(actual),
        "predicted_median_km": np.median(predicted),
        "mae_km": np.mean(absolute),
        "median_ae_km": np.median(absolute),
        "within_20km_pct": np.mean(absolute <= 20) * 100,
        "mean_signed_error_km": np.mean(signed),
    }


def describe_depth(group, label):
    depths = pd.to_numeric(
        group["actual_depth_km"], errors="coerce"
    ).dropna()

    return {
        "group": label,
        "records": len(depths),
        "deep_records": int((depths > DEEP_THRESHOLD_KM).sum()),
        "deep_percentage": (
            (depths > DEEP_THRESHOLD_KM).mean() * 100
            if len(depths) else np.nan
        ),
        "mean_depth_km": depths.mean(),
        "median_depth_km": depths.median(),
        "p90_depth_km": depths.quantile(0.90),
        "maximum_depth_km": depths.max(),
    }


def print_table(title, df, rows=30):
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)

    if df.empty:
        print("No results.")
    else:
        print(df.head(rows).round(4).to_string(index=False))


def coordinates_to_radians(df):
    coords = df[["latitude", "longitude"]].apply(
        pd.to_numeric, errors="coerce"
    )

    valid = (
        coords["latitude"].between(-90, 90)
        & coords["longitude"].between(-180, 180)
    )

    return np.radians(coords.loc[valid].to_numpy()), valid


def nearest_distance_km(query_df, reference_df):
    """
    For each query event, calculate distance to its nearest
    reference event using haversine BallTree.
    """

    result = np.full(len(query_df), np.nan)

    query_coords, query_valid = coordinates_to_radians(query_df)
    ref_coords, ref_valid = coordinates_to_radians(reference_df)

    if len(query_coords) == 0 or len(ref_coords) == 0:
        return result

    tree = BallTree(ref_coords, metric="haversine")

    distances, _ = tree.query(query_coords, k=1)

    valid_positions = np.flatnonzero(query_valid.to_numpy())

    result[valid_positions] = (
        distances[:, 0] * EARTH_RADIUS_KM
    )

    return result


def add_depth_statistics(row, group):
    depths = pd.to_numeric(
        group["actual_depth_km"], errors="coerce"
    )

    row["validation_records"] = len(group)
    row["validation_deep_records"] = int(
        (depths > DEEP_THRESHOLD_KM).sum()
    )
    row["validation_deep_percentage"] = (
        (depths > DEEP_THRESHOLD_KM).mean() * 100
    )

    return row


# ------------------------------------------------------------
# 2. Load datasets
# ------------------------------------------------------------

print("=" * 90)
print("TREMORLENS ML - DEEP EARTHQUAKE TRAINING COVERAGE")
print("=" * 90)

print("\nNo models will be trained.")
print("Only development data and existing spatial predictions.")
print("Final test dataset will NOT be accessed.")

if not PREDICTIONS_FILE.exists():
    raise FileNotFoundError(PREDICTIONS_FILE)

if not DEVELOPMENT_FILE.exists():
    raise FileNotFoundError(DEVELOPMENT_FILE)

print("\n[1] Loading development data...")

dev = pd.read_csv(DEVELOPMENT_FILE)

print("Development records:", len(dev))

print("\n[2] Loading existing spatial RF predictions...")

pred = pd.read_csv(PREDICTIONS_FILE)

print("OOF prediction records:", len(pred))

required_pred = [
    "event_id",
    "fold",
    "spatial_cell",
    "actual_depth_km",
    "predicted_depth_km",
    "latitude",
    "longitude",
]

for col in required_pred:
    if col not in pred.columns:
        raise ValueError(f"Missing prediction column: {col}")

if "event_id" not in dev.columns:
    raise ValueError("Development data has no event_id.")

if "depth_km" not in dev.columns:
    raise ValueError("Development data has no depth_km.")

if dev["event_id"].duplicated().any():
    raise ValueError("Duplicate development event IDs.")

if pred["event_id"].duplicated().any():
    raise ValueError("Duplicate prediction event IDs.")

# ------------------------------------------------------------
# 3. Validate and join
# ------------------------------------------------------------

print("\n[3] Validating event IDs...")

fold_map = pred[
    ["event_id", "fold", "spatial_cell"]
].copy()

data = dev.merge(
    fold_map,
    on="event_id",
    how="left",
    validate="one_to_one",
    indicator=True,
)

unmatched = data["_merge"] != "both"

print("Matched records:", int((~unmatched).sum()))
print("Unmatched development records:", int(unmatched.sum()))

if unmatched.any():
    raise ValueError(
        "Some development records do not have spatial fold assignments."
    )

data.drop(columns=["_merge"], inplace=True)

# Join the prediction columns separately.
prediction_columns = [
    "event_id",
    "actual_depth_km",
    "predicted_depth_km",
]

data = data.merge(
    pred[prediction_columns],
    on="event_id",
    how="left",
    validate="one_to_one",
)

data["actual_depth_km"] = pd.to_numeric(
    data["actual_depth_km"], errors="coerce"
)

data["predicted_depth_km"] = pd.to_numeric(
    data["predicted_depth_km"], errors="coerce"
)

data["depth_km"] = pd.to_numeric(
    data["depth_km"], errors="coerce"
)

if not np.allclose(
    data["actual_depth_km"],
    data["depth_km"],
    rtol=0,
    atol=1e-8,
    equal_nan=True,
):
    raise ValueError("Prediction target does not match development depth.")

data["absolute_error_km"] = (
    data["predicted_depth_km"] - data["actual_depth_km"]
).abs()

data["signed_error_km"] = (
    data["predicted_depth_km"] - data["actual_depth_km"]
)

data["is_deep"] = (
    data["actual_depth_km"] > DEEP_THRESHOLD_KM
)

print("Validation checks passed.")
print("Total development records:", len(data))

# ------------------------------------------------------------
# 4. Overall depth distribution
# ------------------------------------------------------------

print("\n[4] Overall deep earthquake distribution...")

overall_depth = pd.DataFrame([
    describe_depth(data, "All development records"),
    describe_depth(
        data[data["is_deep"]],
        "Deep earthquakes only",
    ),
])

print_table(
    "OVERALL DEPTH DISTRIBUTION",
    overall_depth,
)

overall_depth.to_csv(
    OUTPUT_DIR / "overall_depth_distribution.csv",
    index=False,
)

# ------------------------------------------------------------
# 5. Error contribution from deep earthquakes
# ------------------------------------------------------------

print("\n[5] Calculating contribution to total absolute error...")

total_absolute_error = data["absolute_error_km"].sum()

contribution_rows = []

for label, group in [
    ("Depth <= 300 km", data[~data["is_deep"]]),
    ("Depth > 300 km", data[data["is_deep"]]),
]:
    absolute_sum = group["absolute_error_km"].sum()

    contribution_rows.append({
        "depth_group": label,
        "records": len(group),
        "record_percentage": len(group) / len(data) * 100,
        "total_absolute_error_km": absolute_sum,
        "total_error_contribution_percentage": (
            absolute_sum / total_absolute_error * 100
            if total_absolute_error else np.nan
        ),
        "mae_km": group["absolute_error_km"].mean(),
    })

contribution = pd.DataFrame(contribution_rows)

print_table(
    "CONTRIBUTION TO TOTAL ABSOLUTE PREDICTION ERROR",
    contribution,
)

contribution.to_csv(
    OUTPUT_DIR / "deep_error_contribution.csv",
    index=False,
)

# ------------------------------------------------------------
# 6. Fold-level train/validation depth distribution
# ------------------------------------------------------------

print("\n[6] Reconstructing training and validation data per fold...")

fold_rows = []
fold_depth_rows = []

folds = sorted(data["fold"].dropna().unique())

for fold in folds:

    validation = data[data["fold"] == fold].copy()
    training = data[data["fold"] != fold].copy()

    train_deep = training[
        training["actual_depth_km"] > DEEP_THRESHOLD_KM
    ]

    val_deep = validation[
        validation["actual_depth_km"] > DEEP_THRESHOLD_KM
    ]

    row = {
        "fold": int(fold),
        "training_records": len(training),
        "validation_records": len(validation),
        "training_deep_records": len(train_deep),
        "training_deep_percentage": (
            len(train_deep) / len(training) * 100
        ),
        "validation_deep_records": len(val_deep),
        "validation_deep_percentage": (
            len(val_deep) / len(validation) * 100
        ),
        "training_deep_median_depth_km": (
            train_deep["actual_depth_km"].median()
        ),
        "validation_deep_median_depth_km": (
            val_deep["actual_depth_km"].median()
        ),
    }

    row.update({
        "deep_validation_mae_km": (
            val_deep["absolute_error_km"].mean()
        ),
        "deep_validation_median_ae_km": (
            val_deep["absolute_error_km"].median()
        ),
    })

    fold_rows.append(row)

    for label, group in [
        ("Training", training),
        ("Validation", validation),
    ]:
        stats = describe_depth(
            group,
            f"Fold {fold} {label}",
        )
        stats["fold"] = int(fold)
        fold_depth_rows.append(stats)

fold_summary = pd.DataFrame(fold_rows)
fold_depth = pd.DataFrame(fold_depth_rows)

print_table(
    "TRAINING VS VALIDATION DEEP-EARTHQUAKE COVERAGE BY FOLD",
    fold_summary,
)

print_table(
    "TRAINING AND VALIDATION DEPTH DISTRIBUTIONS",
    fold_depth,
)

fold_summary.to_csv(
    OUTPUT_DIR / "fold_training_coverage.csv",
    index=False,
)

fold_depth.to_csv(
    OUTPUT_DIR / "fold_depth_distributions.csv",
    index=False,
)

# ------------------------------------------------------------
# 7. Compare actual and predicted depths by fold
# ------------------------------------------------------------

print("\n[7] Comparing actual and predicted depth distributions...")

prediction_distribution_rows = []

for fold, group in data.groupby("fold"):

    for label, subset in [
        ("All validation events", group),
        ("Deep validation events", group[group["is_deep"]]),
        ("Non-deep validation events", group[~group["is_deep"]]),
    ]:

        if subset.empty:
            continue

        actual = subset["actual_depth_km"]
        predicted = subset["predicted_depth_km"]

        prediction_distribution_rows.append({
            "fold": int(fold),
            "group": label,
            "records": len(subset),
            "actual_mean_km": actual.mean(),
            "actual_median_km": actual.median(),
            "predicted_mean_km": predicted.mean(),
            "predicted_median_km": predicted.median(),
            "mae_km": subset["absolute_error_km"].mean(),
            "mean_signed_error_km": subset["signed_error_km"].mean(),
        })

prediction_distribution = pd.DataFrame(
    prediction_distribution_rows
)

print_table(
    "ACTUAL VS PREDICTED DEPTH DISTRIBUTIONS BY FOLD",
    prediction_distribution,
    rows=30,
)

prediction_distribution.to_csv(
    OUTPUT_DIR / "actual_vs_predicted_by_fold.csv",
    index=False,
)

# ------------------------------------------------------------
# 8. Nearest deep training-event distance
# ------------------------------------------------------------

print("\n[8] Calculating nearest training-event distances...")
print("This may take a little time.")

distance_rows = []
distance_event_parts = []

for fold in folds:

    validation = data[data["fold"] == fold].copy()
    training = data[data["fold"] != fold].copy()

    training_deep = training[
        training["actual_depth_km"] > DEEP_THRESHOLD_KM
    ].copy()

    validation_deep = validation[
        validation["actual_depth_km"] > DEEP_THRESHOLD_KM
    ].copy()

    print(
        f"Fold {fold}: "
        f"validation deep={len(validation_deep)}, "
        f"training deep={len(training_deep)}"
    )

    if validation_deep.empty:
        continue

    # Nearest event of any depth.
    validation_deep["nearest_training_event_km"] = (
        nearest_distance_km(validation_deep, training)
    )

    # Nearest deep training event.
    validation_deep["nearest_training_deep_km"] = (
        nearest_distance_km(validation_deep, training_deep)
    )

    for threshold in DISTANCE_THRESHOLDS_KM:

        count = (
            validation_deep["nearest_training_deep_km"]
            <= threshold
        ).sum()

        distance_rows.append({
            "fold": int(fold),
            "distance_threshold_km": threshold,
            "deep_validation_records": len(validation_deep),
            "validation_deep_with_training_deep_within_threshold": int(count),
            "percentage_with_training_deep_within_threshold": (
                count / len(validation_deep) * 100
            ),
        })

    distance_event_parts.append(
        validation_deep[
            [
                "event_id",
                "fold",
                "spatial_cell",
                "latitude",
                "longitude",
                "actual_depth_km",
                "predicted_depth_km",
                "absolute_error_km",
                "nearest_training_event_km",
                "nearest_training_deep_km",
            ]
        ].copy()
    )

distance_summary = pd.DataFrame(distance_rows)

print_table(
    "NEAREST DEEP TRAINING-EVENT COVERAGE",
    distance_summary,
    rows=50,
)

distance_summary.to_csv(
    OUTPUT_DIR / "deep_training_distance_coverage.csv",
    index=False,
)

if distance_event_parts:
    distance_events = pd.concat(
        distance_event_parts,
        ignore_index=True,
    )
else:
    distance_events = pd.DataFrame()

distance_events.to_csv(
    OUTPUT_DIR / "deep_validation_nearest_training_events.csv",
    index=False,
)

# ------------------------------------------------------------
# 9. Detailed cell 14_00 investigation
# ------------------------------------------------------------

print("\n[9] Investigating cell", TARGET_CELL)

cell = data[
    data["spatial_cell"].astype(str) == TARGET_CELL
].copy()

other_cells = data[
    data["spatial_cell"].astype(str) != TARGET_CELL
].copy()

cell_rows = []

for label, group in [
    ("Cell 14_00", cell),
    ("Other cells", other_cells),
]:
    deep_group = group[
        group["actual_depth_km"] > DEEP_THRESHOLD_KM
    ]

    row = {
        "group": label,
        "records": len(group),
        "deep_records": len(deep_group),
        "deep_percentage": (
            len(deep_group) / len(group) * 100
            if len(group) else np.nan
        ),
        "deep_median_depth_km": (
            deep_group["actual_depth_km"].median()
        ),
        "deep_mae_km": (
            deep_group["absolute_error_km"].mean()
        ),
        "non_deep_mae_km": (
            group.loc[
                group["actual_depth_km"] <= DEEP_THRESHOLD_KM,
                "absolute_error_km",
            ].mean()
        ),
        "overall_mae_km": (
            group["absolute_error_km"].mean()
        ),
    }

    cell_rows.append(row)

cell_comparison = pd.DataFrame(cell_rows)

print_table(
    "CELL 14_00 DEEP-EARTHQUAKE COMPARISON",
    cell_comparison,
)

cell_comparison.to_csv(
    OUTPUT_DIR / "cell_14_00_deep_comparison.csv",
    index=False,
)

# Cell 14_00 by fold.
cell_fold_rows = []

for fold, group in cell.groupby("fold"):

    deep_group = group[
        group["actual_depth_km"] > DEEP_THRESHOLD_KM
    ]

    non_deep_group = group[
        group["actual_depth_km"] <= DEEP_THRESHOLD_KM
    ]

    cell_fold_rows.append({
        "fold": int(fold),
        "records": len(group),
        "deep_records": len(deep_group),
        "deep_percentage": (
            len(deep_group) / len(group) * 100
            if len(group) else np.nan
        ),
        "deep_mae_km": (
            deep_group["absolute_error_km"].mean()
        ),
        "non_deep_mae_km": (
            non_deep_group["absolute_error_km"].mean()
        ),
        "deep_median_actual_depth_km": (
            deep_group["actual_depth_km"].median()
        ),
        "deep_median_predicted_depth_km": (
            deep_group["predicted_depth_km"].median()
        ),
    })

cell_fold = pd.DataFrame(cell_fold_rows)

print_table(
    "CELL 14_00 BY FOLD",
    cell_fold,
)

cell_fold.to_csv(
    OUTPUT_DIR / "cell_14_00_by_fold.csv",
    index=False,
)

# ------------------------------------------------------------
# 10. Cell 14_00 nearest training deep-event coverage
# ------------------------------------------------------------

print("\n[10] Checking training coverage for cell 14_00...")

cell_distance_rows = []

for fold in folds:

    validation = cell[
        cell["fold"] == fold
    ].copy()

    training = data[
        data["fold"] != fold
    ].copy()

    training_deep = training[
        training["actual_depth_km"] > DEEP_THRESHOLD_KM
    ].copy()

    validation_deep = validation[
        validation["actual_depth_km"] > DEEP_THRESHOLD_KM
    ].copy()

    if validation_deep.empty:
        continue

    distances = nearest_distance_km(
        validation_deep,
        training_deep,
    )

    cell_distance_rows.append({
        "fold": int(fold),
        "cell_deep_validation_records": len(validation_deep),
        "training_deep_records": len(training_deep),
        "nearest_training_deep_median_km": np.nanmedian(distances),
        "nearest_training_deep_p90_km": np.nanquantile(
            distances, 0.90
        ),
        "within_100km_pct": (
            np.mean(distances <= 100) * 100
        ),
        "within_250km_pct": (
            np.mean(distances <= 250) * 100
        ),
        "within_500km_pct": (
            np.mean(distances <= 500) * 100
        ),
        "within_1000km_pct": (
            np.mean(distances <= 1000) * 100
        ),
    })

cell_distance = pd.DataFrame(cell_distance_rows)

print_table(
    "CELL 14_00 NEAREST DEEP TRAINING COVERAGE",
    cell_distance,
)

cell_distance.to_csv(
    OUTPUT_DIR / "cell_14_00_training_coverage.csv",
    index=False,
)

# ------------------------------------------------------------
# 11. Save all deep-event fold records
# ------------------------------------------------------------

print("\n[11] Saving deep-event diagnostic records...")

data[data["is_deep"]].to_csv(
    OUTPUT_DIR / "all_deep_event_fold_records.csv",
    index=False,
)

# ------------------------------------------------------------
# 12. Manifest
# ------------------------------------------------------------

manifest = {
    "analysis": "Deep earthquake training coverage",
    "development_records": int(len(data)),
    "prediction_records": int(len(pred)),
    "deep_depth_threshold_km": DEEP_THRESHOLD_KM,
    "deep_event_records": int(data["is_deep"].sum()),
    "spatial_folds": [int(x) for x in folds],
    "distance_thresholds_km": DISTANCE_THRESHOLDS_KM,
    "target_cell": TARGET_CELL,
    "final_test_accessed": False,
    "models_retrained": False,
    "source_data_modified": False,
    "method": (
        "Reconstruct each spatial fold's training set by excluding "
        "that fold's validation events; calculate nearest deep "
        "training-event distances using haversine BallTree."
    ),
    "output_directory": str(
        OUTPUT_DIR.relative_to(ROOT)
    ),
}

with open(
    OUTPUT_DIR / "investigation_manifest.json",
    "w",
    encoding="utf-8",
) as file:
    json.dump(manifest, file, indent=4)

# ------------------------------------------------------------
# 13. Completion
# ------------------------------------------------------------

print("\n" + "=" * 90)
print("DEEP TRAINING-COVERAGE INVESTIGATION COMPLETED")
print("=" * 90)

print("Development records:", len(data))
print("Deep earthquakes:", int(data["is_deep"].sum()))
print("Spatial folds:", len(folds))
print("Target cell:", TARGET_CELL)
print("Final test accessed: NO")
print("Models retrained: NO")
print("Original datasets modified: NO")

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nInvestigation completed successfully.")

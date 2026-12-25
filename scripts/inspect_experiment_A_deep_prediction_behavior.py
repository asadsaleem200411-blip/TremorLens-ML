
from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEV_FILE = ROOT / "data/processed/temporal_split/development.csv"

OOF_FILE = (
    ROOT
    / "reports/spatial_validation/"
    / "experiment_A_random_forest_spatial_oof_predictions.csv"
)

MODEL_FILE = (
    ROOT
    / "experiments/experiment_A/models/"
    / "random_forest_best.joblib"
)

OUTPUT_DIR = ROOT / "reports/experiment_A_deep_prediction_behavior"

TARGET_CELL = "14_00"
TARGET_FOLD = 2
DEEP_THRESHOLD_KM = 300.0

NUMERIC_FEATURES = [
    "geo_x",
    "geo_y",
    "geo_z",
    "magnitude",
]

CATEGORICAL_FEATURES = ["mag_type"]


def require_columns(df, columns, label):
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(
            f"{label} is missing columns: {missing}"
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
        "Prediction column not found. "
        f"Available columns: {list(df.columns)}"
    )


def distribution_summary(df, label):
    actual = df["actual_depth_km"].to_numpy(dtype=float)
    predicted = df["predicted_depth_km"].to_numpy(dtype=float)
    errors = df["abs_error_km"].to_numpy(dtype=float)
    signed = df["signed_error_km"].to_numpy(dtype=float)

    return {
        "group": label,
        "records": len(df),
        "actual_mean_km": np.mean(actual),
        "actual_median_km": np.median(actual),
        "actual_p10_km": np.percentile(actual, 10),
        "actual_p90_km": np.percentile(actual, 90),
        "predicted_mean_km": np.mean(predicted),
        "predicted_median_km": np.median(predicted),
        "predicted_p10_km": np.percentile(predicted, 10),
        "predicted_p90_km": np.percentile(predicted, 90),
        "MAE_km": np.mean(errors),
        "MedAE_km": np.median(errors),
        "within_20km_pct": np.mean(errors <= 20) * 100,
        "mean_signed_error_km": np.mean(signed),
        "mean_prediction_minus_actual_km": (
            np.mean(predicted) - np.mean(actual)
        ),
    }


def feature_distribution(df, feature, label):
    values = pd.to_numeric(
        df[feature], errors="coerce"
    ).dropna()

    if values.empty:
        return {
            "group": label,
            "feature": feature,
            "records": 0,
        }

    return {
        "group": label,
        "feature": feature,
        "records": len(values),
        "mean": values.mean(),
        "median": values.median(),
        "std": values.std(),
        "p10": values.quantile(0.10),
        "p90": values.quantile(0.90),
        "minimum": values.min(),
        "maximum": values.max(),
    }


def get_feature_importances(pipeline):
    if "preprocessor" not in pipeline.named_steps:
        raise ValueError(
            "Saved pipeline does not contain a preprocessor step."
        )

    if "model" not in pipeline.named_steps:
        raise ValueError(
            "Saved pipeline does not contain a model step."
        )

    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    if not hasattr(model, "feature_importances_"):
        raise ValueError(
            "The saved estimator does not expose feature_importances_."
        )

    feature_names = preprocessor.get_feature_names_out()
    importances = model.feature_importances_

    if len(feature_names) != len(importances):
        raise ValueError(
            "Feature-name count does not match importance count."
        )

    result = pd.DataFrame({
        "transformed_feature": feature_names,
        "importance": importances,
    })

    result = result.sort_values(
        "importance", ascending=False
    ).reset_index(drop=True)

    # Aggregate one-hot encoded categories back to their original
    # feature group, e.g. categorical__mag_type_x -> mag_type.
    def original_feature(name):
        name = str(name)

        for prefix in [
            "numeric__",
            "categorical__",
            "num__",
            "cat__",
        ]:
            if name.startswith(prefix):
                name = name[len(prefix):]
                break

        if name.startswith("remainder__"):
            name = name[len("remainder__"):]

        return name.split("_", 1)[0] if name.startswith(
            "mag_type_"
        ) else name

    result["original_feature"] = result[
        "transformed_feature"
    ].apply(original_feature)

    aggregated = (
        result.groupby("original_feature", as_index=False)
        ["importance"]
        .sum()
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    return result, aggregated


def main():
    print("=" * 90)
    print("TREMORLENS ML - EXPERIMENT A DEEP PREDICTION BEHAVIOR")
    print("=" * 90)
    print("No models will be trained.")
    print("No hyperparameter tuning will be performed.")
    print("Final test dataset will NOT be accessed.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------------
    # 1. Load development data and existing OOF predictions
    # --------------------------------------------------------------
    print("\n[1] Loading development data and OOF predictions...")

    dev = pd.read_csv(DEV_FILE)
    oof = pd.read_csv(OOF_FILE)

    require_columns(
        dev,
        [
            "event_id",
            "latitude",
            "longitude",
            "depth_km",
            "magnitude",
            "mag_type",
            "geo_x",
            "geo_y",
            "geo_z",
        ],
        "Development data",
    )

    require_columns(
        oof,
        ["event_id", "fold", "spatial_cell"],
        "OOF predictions",
    )

    prediction_column = find_prediction_column(oof)

    print("Development records:", len(dev))
    print("OOF records:", len(oof))
    print("Prediction column:", prediction_column)

    if dev["event_id"].duplicated().any():
        raise ValueError("Duplicate development event IDs.")

    if oof["event_id"].duplicated().any():
        raise ValueError("Duplicate OOF event IDs.")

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

    data["actual_depth_km"] = pd.to_numeric(
        data["depth_km"], errors="coerce"
    )
    data["predicted_depth_km"] = pd.to_numeric(
        data["predicted_depth_km"], errors="coerce"
    )

    if data[
        ["actual_depth_km", "predicted_depth_km"]
    ].isna().any().any():
        raise ValueError("Missing actual or predicted depth values.")

    data["abs_error_km"] = (
        data["actual_depth_km"]
        - data["predicted_depth_km"]
    ).abs()

    data["signed_error_km"] = (
        data["predicted_depth_km"]
        - data["actual_depth_km"]
    )

    data["is_deep"] = (
        data["actual_depth_km"] > DEEP_THRESHOLD_KM
    )

    # --------------------------------------------------------------
    # 2. Define comparison groups
    # --------------------------------------------------------------
    print("\n[2] Defining comparison groups...")

    target_deep = data[
        (data["spatial_cell"] == TARGET_CELL)
        & (data["fold"] == TARGET_FOLD)
        & data["is_deep"]
    ].copy()

    other_deep = data[
        data["is_deep"]
        & (data["spatial_cell"] != TARGET_CELL)
    ].copy()

    all_deep = data[data["is_deep"]].copy()
    all_non_deep = data[~data["is_deep"]].copy()

    if target_deep.empty:
        raise ValueError("No deep target events found.")

    print("All development:", len(data))
    print("All deep events:", len(all_deep))
    print("All non-deep events:", len(all_non_deep))
    print("Cell 14_00 deep events:", len(target_deep))
    print("Other-cell deep events:", len(other_deep))

    # --------------------------------------------------------------
    # 3. Actual versus predicted distributions
    # --------------------------------------------------------------
    print("\n[3] Comparing actual and predicted depth distributions...")

    groups = [
        ("All development", data),
        ("All deep events", all_deep),
        ("All non-deep events", all_non_deep),
        ("Cell 14_00 deep events", target_deep),
        ("Other-cell deep events", other_deep),
    ]

    distribution_rows = [
        distribution_summary(frame, label)
        for label, frame in groups
    ]

    distribution_df = pd.DataFrame(distribution_rows)

    print(distribution_df.to_string(index=False))

    # --------------------------------------------------------------
    # 4. Inspect saved Experiment A Random Forest
    # --------------------------------------------------------------
    print("\n[4] Loading existing Experiment A Random Forest...")

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Saved model not found: {MODEL_FILE}"
        )

    pipeline = joblib.load(MODEL_FILE)

    if "model" not in pipeline.named_steps:
        raise ValueError("Unexpected saved pipeline structure.")

    model = pipeline.named_steps["model"]

    print("Model file:", MODEL_FILE)
    print("Estimator:", type(model).__name__)

    if hasattr(model, "n_estimators"):
        print("Number of trees:", model.n_estimators)

    # --------------------------------------------------------------
    # 5. Extract feature importance
    # --------------------------------------------------------------
    print("\n[5] Extracting Random Forest feature importance...")

    detailed_importance, aggregated_importance = (
        get_feature_importances(pipeline)
    )

    print("\nTop 20 transformed features:")
    print(
        detailed_importance.head(20).to_string(index=False)
    )

    print("\nAggregated feature importance:")
    print(
        aggregated_importance.to_string(index=False)
    )

    # --------------------------------------------------------------
    # 6. Compare geographic and magnitude feature distributions
    # --------------------------------------------------------------
    print("\n[6] Comparing input feature distributions...")

    feature_rows = []

    for label, frame in [
        ("Cell 14_00 deep", target_deep),
        ("Other deep events", other_deep),
    ]:
        for feature in NUMERIC_FEATURES:
            feature_rows.append(
                feature_distribution(frame, feature, label)
            )

    feature_distribution_df = pd.DataFrame(feature_rows)

    print(feature_distribution_df.to_string(index=False))

    # --------------------------------------------------------------
    # 7. Compare magnitude type composition
    # --------------------------------------------------------------
    print("\n[7] Comparing magnitude type composition...")

    magnitude_type_rows = []

    for label, frame in [
        ("Cell 14_00 deep", target_deep),
        ("Other deep events", other_deep),
    ]:
        counts = (
            frame["mag_type"]
            .fillna("MISSING")
            .astype(str)
            .value_counts()
        )

        for mag_type, count in counts.items():
            magnitude_type_rows.append({
                "group": label,
                "mag_type": mag_type,
                "records": int(count),
                "percentage": float(
                    count / len(frame) * 100
                ),
            })

    magnitude_type_df = pd.DataFrame(magnitude_type_rows)

    print(
        magnitude_type_df
        .sort_values(
            ["group", "records"],
            ascending=[True, False],
        )
        .groupby("group")
        .head(15)
        .to_string(index=False)
    )

    # --------------------------------------------------------------
    # 8. Compare target-cell error by actual depth bands
    # --------------------------------------------------------------
    print("\n[8] Comparing cell 14_00 errors by actual depth...")

    depth_bins = [
        300, 400, 500, 550, 600, 650, 700, np.inf
    ]

    depth_labels = [
        "(300,400]",
        "(400,500]",
        "(500,550]",
        "(550,600]",
        "(600,650]",
        "(650,700]",
        ">700",
    ]

    target_deep["actual_depth_band"] = pd.cut(
        target_deep["actual_depth_km"],
        bins=depth_bins,
        labels=depth_labels,
        include_lowest=False,
    )

    depth_band_rows = []

    for band, frame in target_deep.groupby(
        "actual_depth_band",
        observed=False,
    ):
        if frame.empty:
            continue

        row = {"actual_depth_band": str(band)}
        row.update(distribution_summary(frame, str(band)))
        depth_band_rows.append(row)

    depth_band_df = pd.DataFrame(depth_band_rows)

    print(depth_band_df.to_string(index=False))

    # --------------------------------------------------------------
    # 9. Save outputs
    # --------------------------------------------------------------
    print("\n[9] Saving investigation outputs...")

    outputs = {
        "actual_vs_predicted_distributions.csv": distribution_df,
        "transformed_feature_importance.csv": detailed_importance,
        "aggregated_feature_importance.csv": aggregated_importance,
        "feature_distributions_deep_events.csv": (
            feature_distribution_df
        ),
        "magnitude_type_comparison.csv": magnitude_type_df,
        "cell_14_00_deep_error_by_depth_band.csv": depth_band_df,
    }

    for filename, frame in outputs.items():
        frame.to_csv(
            OUTPUT_DIR / filename,
            index=False,
        )

    manifest = {
        "analysis": "Experiment A deep prediction behavior",
        "target_cell": TARGET_CELL,
        "target_fold": TARGET_FOLD,
        "deep_threshold_km": DEEP_THRESHOLD_KM,
        "development_records": int(len(data)),
        "target_deep_records": int(len(target_deep)),
        "other_deep_records": int(len(other_deep)),
        "saved_model": str(MODEL_FILE.relative_to(ROOT)),
        "prediction_source": str(OOF_FILE.relative_to(ROOT)),
        "model_retrained": False,
        "hyperparameter_tuning": False,
        "final_test_accessed": False,
        "original_datasets_modified": False,
        "outputs": list(outputs.keys()),
        "interpretation_warning": (
            "Random Forest impurity importance is descriptive, "
            "not causal. OOF predictions are used for performance "
            "comparisons. The saved model importance describes the "
            "final Experiment A fitted estimator, not each spatial fold."
        ),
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
    print("Output directory:", OUTPUT_DIR)
    print("Model retrained: NO")
    print("Final test accessed: NO")
    print("Original datasets modified: NO")


if __name__ == "__main__":
    main()

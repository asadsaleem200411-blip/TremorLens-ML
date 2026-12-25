
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "model_dataset" / "model_dataset.csv"

OUTPUT_DIR = ROOT / "reports" / "experiment_A_tree_inspection"

# Leave as None for automatic discovery.
# If automatic discovery finds multiple suitable models,
# put the exact model path here.
MODEL_PATH = "experiments/experiment_A/models/random_forest_best.joblib"

TARGET = "depth_km"

DEEP_THRESHOLD = 300.0
RANDOM_STATE = 42
SAMPLE_SIZE = 20000


# ============================================================
# HELPERS
# ============================================================

def discover_model():
    if MODEL_PATH is not None:
        path = Path(MODEL_PATH)
        if not path.is_absolute():
            path = ROOT / path

        if not path.exists():
            raise FileNotFoundError(f"Configured model not found: {path}")

        return path

    search_dirs = [
        ROOT / "artifacts",
        ROOT / "models",
    ]

    candidates = []

    for folder in search_dirs:
        if folder.exists():
            for pattern in ("*.joblib", "*.pkl", "*.pickle"):
                candidates.extend(folder.rglob(pattern))

    # Prefer filenames that identify both Experiment A and Random Forest.
    preferred = [
        p for p in candidates
        if "experiment_a" in p.name.lower()
        and "random_forest" in p.name.lower()
    ]

    if preferred:
        candidates = preferred

    candidates = sorted(set(candidates))

    if not candidates:
        raise FileNotFoundError(
            "No .joblib, .pkl or .pickle model file was found "
            "under artifacts/ or models/."
        )

    valid_models = []

    print("\nSearching saved model files...")

    for path in candidates:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                obj = joblib.load(path)

            if not isinstance(obj, Pipeline):
                continue

            if "model" not in obj.named_steps:
                continue

            estimator = obj.named_steps["model"]

            if isinstance(estimator, RandomForestRegressor):
                valid_models.append(path)

        except Exception as exc:
            print(f"Skipped {path.name}: {type(exc).__name__}")

    if len(valid_models) == 1:
        return valid_models[0]

    if len(valid_models) > 1:
        print("\nMultiple Random Forest pipelines found:")
        for path in valid_models:
            print(" -", path.relative_to(ROOT))

        raise RuntimeError(
            "Multiple suitable models found. Set MODEL_PATH "
            "at the top of this script to the intended Experiment A model."
        )

    raise RuntimeError(
        "No saved sklearn Pipeline containing a RandomForestRegressor "
        "was found. Check the saved model artifact."
    )


def depth_band(series):
    bins = [-np.inf, 0, 10, 30, 70, 100, 300, 400, 500, 600, 700, np.inf]
    labels = [
        "<=0", "(0,10]", "(10,30]", "(30,70]", "(70,100]",
        "(100,300]", "(300,400]", "(400,500]", "(500,600]",
        "(600,700]", ">700"
    ]

    return pd.cut(
        series,
        bins=bins,
        labels=labels,
        include_lowest=True
    )


def save_csv(df, filename):
    path = OUTPUT_DIR / filename
    df.to_csv(path, index=False)
    print(f"Saved: {path.relative_to(ROOT)}")


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 90)
    print("TREMORLENS ML - EXPERIMENT A RANDOM FOREST TREE INSPECTION")
    print("=" * 90)

    print("No models will be trained.")
    print("No hyperparameter tuning will be performed.")
    print("Final test dataset will NOT be accessed.")
    print("This is a descriptive inspection of an existing saved model.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # 1. Load development data
    # --------------------------------------------------------

    print("\n[1] Loading development data...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    df = pd.read_csv(DATA_PATH)

    if TARGET not in df.columns:
        raise ValueError(f"Target column missing: {TARGET}")

    print(f"Dataset records: {len(df):,}")
    print(f"Dataset columns: {len(df.columns)}")

    # Use the development period only.
    if "event_year" in df.columns:
        df = df[df["event_year"] < 2018].copy()

    df = df.sort_values("event_time").reset_index(drop=True)

    print(f"Development records: {len(df):,}")
    print(
        f"Year range: {df['event_year'].min()} - "
        f"{df['event_year'].max()}"
    )

    # --------------------------------------------------------
    # 2. Load saved Experiment A Random Forest
    # --------------------------------------------------------

    print("\n[2] Loading saved Random Forest pipeline...")

    model_path = discover_model()

    print(f"Model file: {model_path.relative_to(ROOT)}")

    pipeline = joblib.load(model_path)

    if not isinstance(pipeline, Pipeline):
        raise TypeError("Saved artifact is not an sklearn Pipeline.")

    if "preprocessor" not in pipeline.named_steps:
        raise ValueError("Pipeline has no 'preprocessor' step.")

    if "model" not in pipeline.named_steps:
        raise ValueError("Pipeline has no 'model' step.")

    rf = pipeline.named_steps["model"]

    if not isinstance(rf, RandomForestRegressor):
        raise TypeError("Pipeline model is not RandomForestRegressor.")

    print(f"Trees in forest: {len(rf.estimators_)}")
    print(f"Random Forest parameters: {rf.get_params()}")

    # --------------------------------------------------------
    # 3. Check training-depth representation
    # --------------------------------------------------------

    print("\n[3] Development target-depth representation...")

    y = pd.to_numeric(df[TARGET], errors="coerce")
    deep_mask = y > DEEP_THRESHOLD

    print(f"Total development events: {len(df):,}")
    print(f"Deep events (>300 km): {deep_mask.sum():,}")
    print(f"Deep-event percentage: {deep_mask.mean() * 100:.3f}%")
    print(f"Median depth: {y.median():.2f} km")
    print(f"Deep-event median: {y[deep_mask].median():.2f} km")
    print(f"Deep-event maximum: {y[deep_mask].max():.2f} km")

    band_summary = (
        pd.DataFrame({
            "depth_band": depth_band(y).astype(str),
            "depth_km": y
        })
        .groupby("depth_band", observed=False)
        .agg(
            records=("depth_km", "size"),
            median_depth_km=("depth_km", "median"),
            mean_depth_km=("depth_km", "mean")
        )
        .reset_index()
    )

    band_summary["percentage"] = (
        band_summary["records"] / len(df) * 100
    )

    print("\nTraining depth distribution:")
    print(band_summary.to_string(index=False))
    save_csv(band_summary, "development_depth_distribution.csv")

    # --------------------------------------------------------
    # 4. Geographic training support
    # --------------------------------------------------------

    print("\n[4] Geographic training-depth support...")

    required_geo = ["latitude", "longitude"]

    for col in required_geo:
        if col not in df.columns:
            raise ValueError(f"Missing geographic column: {col}")

    geo = df[["latitude", "longitude", TARGET]].copy()

    geo["latitude"] = pd.to_numeric(geo["latitude"], errors="coerce")
    geo["longitude"] = pd.to_numeric(geo["longitude"], errors="coerce")
    geo[TARGET] = pd.to_numeric(geo[TARGET], errors="coerce")

    geo = geo.dropna(subset=required_geo + [TARGET]).copy()

    geo["lat_cell"] = np.floor(geo["latitude"] / 5).astype(int)
    geo["lon_cell"] = np.floor(geo["longitude"] / 5).astype(int)
    geo["cell_id"] = (
        geo["lat_cell"].astype(str).str.zfill(2)
        + "_"
        + geo["lon_cell"].astype(str).str.zfill(2)
    )

    geo["is_deep"] = geo[TARGET] > DEEP_THRESHOLD

    cell_summary = (
        geo.groupby("cell_id")
        .agg(
            total_events=(TARGET, "size"),
            deep_events=("is_deep", "sum"),
            median_depth_km=(TARGET, "median"),
            median_deep_depth_km=(
                TARGET,
                lambda x: x[x > DEEP_THRESHOLD].median()
            )
        )
        .reset_index()
    )

    cell_summary["deep_percentage"] = (
        cell_summary["deep_events"]
        / cell_summary["total_events"] * 100
    )

    cell_summary = cell_summary.sort_values(
        ["deep_events", "total_events"],
        ascending=False
    )

    print(f"Occupied 5-degree cells: {len(cell_summary):,}")
    print(f"Cells containing deep events: {(cell_summary['deep_events'] > 0).sum():,}")

    print("\nTop 15 cells by deep training-event count:")
    print(
        cell_summary.head(15).to_string(index=False)
    )

    save_csv(cell_summary, "geographic_training_depth_support.csv")

    # --------------------------------------------------------
    # 5. Prepare features for the saved pipeline
    # --------------------------------------------------------

    print("\n[5] Preparing Experiment A features...")

    if hasattr(pipeline, "feature_names_in_"):
        feature_cols = list(pipeline.feature_names_in_)
    else:
        feature_cols = [
            "geo_x", "geo_y", "geo_z", "magnitude", "mag_type"
        ]

    missing = [c for c in feature_cols if c not in df.columns]

    if missing:
        raise ValueError(f"Required model features missing: {missing}")

    X = df[feature_cols].copy()

    print("Features:", feature_cols)

    # Transform only. No fitting or training.
    X_transformed = pipeline.named_steps["preprocessor"].transform(X)

    print(f"Transformed shape: {X_transformed.shape}")

    # --------------------------------------------------------
    # 6. Inspect individual tree leaf values
    # --------------------------------------------------------

    print("\n[6] Inspecting individual tree leaf values...")

    tree_rows = []

    for tree_index, tree_model in enumerate(rf.estimators_):
        tree = tree_model.tree_

        leaf_mask = tree.children_left == tree.children_right
        leaf_values = tree.value[leaf_mask, 0, 0]

        tree_rows.append({
            "tree_index": tree_index,
            "total_nodes": tree.node_count,
            "leaf_count": int(leaf_mask.sum()),
            "minimum_leaf_prediction_km": float(np.min(leaf_values)),
            "median_leaf_prediction_km": float(np.median(leaf_values)),
            "p90_leaf_prediction_km": float(np.percentile(leaf_values, 90)),
            "maximum_leaf_prediction_km": float(np.max(leaf_values)),
            "leaves_above_300_km": int(np.sum(leaf_values > 300)),
            "leaves_above_400_km": int(np.sum(leaf_values > 400)),
            "leaves_above_500_km": int(np.sum(leaf_values > 500)),
            "leaves_above_600_km": int(np.sum(leaf_values > 600)),
            "leaves_above_700_km": int(np.sum(leaf_values > 700)),
        })

    tree_leaf_df = pd.DataFrame(tree_rows)

    print(tree_leaf_df.describe().round(3).to_string())
    save_csv(tree_leaf_df, "individual_tree_leaf_value_summary.csv")

    # --------------------------------------------------------
    # 7. Individual tree predictions on development features
    # --------------------------------------------------------

    print("\n[7] Inspecting tree predictions on development features...")
    print(
        "WARNING: The saved pipeline was fitted on all development data. "
        "These are in-sample descriptive predictions, NOT OOF validation."
    )

    rng = np.random.default_rng(RANDOM_STATE)

    if len(df) > SAMPLE_SIZE:
        sample_indices = np.sort(
            rng.choice(len(df), size=SAMPLE_SIZE, replace=False)
        )
    else:
        sample_indices = np.arange(len(df))

    X_sample = X_transformed[sample_indices]
    y_sample = y.iloc[sample_indices].to_numpy()

    tree_prediction_rows = []

    prediction_sum = np.zeros(len(sample_indices), dtype=float)
    prediction_counts = {
        300: np.zeros(len(sample_indices), dtype=np.int16),
        400: np.zeros(len(sample_indices), dtype=np.int16),
        500: np.zeros(len(sample_indices), dtype=np.int16),
        600: np.zeros(len(sample_indices), dtype=np.int16),
    }

    for tree_index, tree_model in enumerate(rf.estimators_):
        pred = tree_model.predict(X_sample)
        prediction_sum += pred

        for threshold in prediction_counts:
            prediction_counts[threshold] += pred > threshold

        tree_prediction_rows.append({
            "tree_index": tree_index,
            "prediction_min_km": float(np.min(pred)),
            "prediction_p10_km": float(np.percentile(pred, 10)),
            "prediction_median_km": float(np.median(pred)),
            "prediction_p90_km": float(np.percentile(pred, 90)),
            "prediction_max_km": float(np.max(pred)),
            "predictions_above_300_km": int(np.sum(pred > 300)),
            "predictions_above_400_km": int(np.sum(pred > 400)),
            "predictions_above_500_km": int(np.sum(pred > 500)),
            "predictions_above_600_km": int(np.sum(pred > 600)),
        })

    tree_prediction_df = pd.DataFrame(tree_prediction_rows)

    print("\nIndividual tree prediction ranges:")
    print(tree_prediction_df.describe().round(3).to_string())

    save_csv(
        tree_prediction_df,
        "individual_tree_prediction_summary.csv"
    )

    # --------------------------------------------------------
    # 8. Forest prediction distribution on the sample
    # --------------------------------------------------------

    print("\n[8] Forest prediction behaviour...")

    mean_prediction = prediction_sum / len(rf.estimators_)

    sample_summary = pd.DataFrame({
        "actual_depth_km": y_sample,
        "forest_mean_prediction_km": mean_prediction,
        "tree_predictions_above_300_pct": (
            prediction_counts[300] / len(rf.estimators_) * 100
        ),
        "tree_predictions_above_400_pct": (
            prediction_counts[400] / len(rf.estimators_) * 100
        ),
        "tree_predictions_above_500_pct": (
            prediction_counts[500] / len(rf.estimators_) * 100
        ),
        "tree_predictions_above_600_pct": (
            prediction_counts[600] / len(rf.estimators_) * 100
        ),
    })

    sample_summary["actual_depth_band"] = (
        depth_band(sample_summary["actual_depth_km"]).astype(str)
    )

    sample_summary["absolute_error_km"] = np.abs(
        sample_summary["actual_depth_km"]
        - sample_summary["forest_mean_prediction_km"]
    )

    grouped = (
        sample_summary.groupby("actual_depth_band")
        .agg(
            records=("actual_depth_km", "size"),
            actual_median_km=("actual_depth_km", "median"),
            forest_prediction_median_km=(
                "forest_mean_prediction_km", "median"
            ),
            forest_prediction_mean_km=(
                "forest_mean_prediction_km", "mean"
            ),
            MAE_km=("absolute_error_km", "mean"),
            median_tree_vote_above_300_pct=(
                "tree_predictions_above_300_pct", "median"
            ),
            median_tree_vote_above_400_pct=(
                "tree_predictions_above_400_pct", "median"
            ),
            median_tree_vote_above_500_pct=(
                "tree_predictions_above_500_pct", "median"
            ),
            median_tree_vote_above_600_pct=(
                "tree_predictions_above_600_pct", "median"
            )
        )
        .reset_index()
    )

    print("\nIn-sample sample behaviour by actual depth band:")
    print(grouped.to_string(index=False))

    save_csv(grouped, "forest_sample_behavior_by_actual_depth.csv")

    # --------------------------------------------------------
    # 9. Deep sample-specific tree behaviour
    # --------------------------------------------------------

    deep_sample = sample_summary[
        sample_summary["actual_depth_km"] > DEEP_THRESHOLD
    ].copy()

    print("\n[9] Deep-event tree prediction behaviour...")

    if len(deep_sample):
        print(f"Deep sample records: {len(deep_sample):,}")
        print(
            f"Actual median: {deep_sample['actual_depth_km'].median():.2f} km"
        )
        print(
            "Forest prediction median: "
            f"{deep_sample['forest_mean_prediction_km'].median():.2f} km"
        )
        print(
            f"Mean absolute error: {deep_sample['absolute_error_km'].mean():.2f} km"
        )

        print("\nDeep sample tree-vote distribution:")
        for col in [
            "tree_predictions_above_300_pct",
            "tree_predictions_above_400_pct",
            "tree_predictions_above_500_pct",
            "tree_predictions_above_600_pct",
        ]:
            print(
                f"{col}: median={deep_sample[col].median():.2f}%, "
                f"mean={deep_sample[col].mean():.2f}%"
            )

        save_csv(deep_sample, "deep_sample_tree_behavior.csv")
    else:
        print("No deep events were selected in the sample.")

    # --------------------------------------------------------
    # 10. Save manifest
    # --------------------------------------------------------

    manifest = {
        "script": "inspect_experiment_A_random_forest_trees.py",
        "model_path": str(model_path),
        "dataset_path": str(DATA_PATH),
        "development_records": int(len(df)),
        "deep_records": int(deep_mask.sum()),
        "deep_percentage": float(deep_mask.mean() * 100),
        "number_of_trees": int(len(rf.estimators_)),
        "sample_size": int(len(sample_indices)),
        "sample_random_state": RANDOM_STATE,
        "features": feature_cols,
        "models_trained": False,
        "hyperparameter_tuning": False,
        "final_test_accessed": False,
        "predictions_are_in_sample": True,
        "interpretation": (
            "Tree and leaf inspection is descriptive. Predictions on "
            "development rows are in-sample because the saved pipeline "
            "was fitted on the complete development dataset."
        )
    }

    with open(
        OUTPUT_DIR / "inspection_manifest.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(manifest, f, indent=4)

    print("\n" + "=" * 90)
    print("INSPECTION COMPLETED")
    print("=" * 90)
    print(f"Output: {OUTPUT_DIR}")
    print("Models trained: NO")
    print("Hyperparameter tuning: NO")
    print("Final test accessed: NO")
    print("Original data modified: NO")
    print("Predictions on development sample: IN-SAMPLE")
    print("=" * 90)


if __name__ == "__main__":
    main()

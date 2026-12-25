from pathlib import Path
import sys
import json
import time
import warnings

import numpy as np
import pandas as pd

from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.exceptions import ConvergenceWarning
from sklearn import config_context


# ============================================================
# PROJECT PATHS AND PIPELINE IMPORT
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.model_pipeline import build_pipeline, get_features


# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================

EXPERIMENT = "ABCD"

DATA_PATH = (
    ROOT
    / "data"
    / "processed"
    / "temporal_split"
    / "development.csv"
)

OUTPUT_DIR = ROOT / "experiments" / "experiment_ABCD"
MODEL_DIR = OUTPUT_DIR / "models"

N_SPLITS = 5
N_ITER = 5
RANDOM_STATE = 42
WORKING_MEMORY_MB = 128

# Run one model at a time. Change this list for each run:
# ["random_forest"], ["gradient_boosting"], ["knn"]
MODELS_TO_RUN = ["knn"]


# ============================================================
# HYPERPARAMETER SEARCH SPACES
# Keep these identical to A, AB and ABC for comparison.
# ============================================================

PARAMETER_SPACES = {
    "knn": {
        "model__n_neighbors": [5, 10, 15, 20, 30, 40],
        "model__weights": ["uniform", "distance"],
        "model__p": [1, 2],
        "model__leaf_size": [20, 30, 40, 50],
    },

    "random_forest": {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [10, 20, 30, None],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": ["sqrt", 0.7, 1.0],
    },

    "gradient_boosting": {
        "model__n_estimators": [100, 200, 300],
        "model__learning_rate": [0.01, 0.03, 0.05, 0.07, 0.1],
        "model__max_depth": [2, 3, 4, 5],
        "model__min_samples_leaf": [5, 9, 15],
        "model__subsample": [0.7, 0.85, 1.0],
        "model__loss": ["squared_error", "huber"],
    },
}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def print_header(message):
    print("\n" + "=" * 75)
    print(message)
    print("=" * 75)


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, default=str)


def validate_dataset(df, numeric_features, categorical_features):
    required_columns = (
        numeric_features
        + categorical_features
        + ["depth_km", "event_time", "event_id"]
    )

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    if df["depth_km"].isna().any():
        raise ValueError("Target depth_km contains missing values.")

    if df["event_id"].duplicated().any():
        raise ValueError("Duplicate event IDs found in development data.")

    df["event_time"] = pd.to_datetime(
        df["event_time"],
        utc=True,
        errors="coerce"
    )

    if df["event_time"].isna().any():
        raise ValueError("Invalid event_time values found.")

    if not df["event_time"].is_monotonic_increasing:
        raise ValueError("Development data is not chronologically sorted.")


def build_experiment_summary(output_dir, manifest):
    """
    Rebuild the summary from every model CV-results file already saved.
    This prevents separate model runs from overwriting earlier results.
    """
    rows = []

    for model_name in ["random_forest", "gradient_boosting", "knn"]:
        results_path = output_dir / f"{model_name}_cv_results.csv"

        if not results_path.exists():
            continue

        results = pd.read_csv(results_path)

        if results.empty or "mean_test_score" not in results.columns:
            continue

        # sklearn uses negative MAE: the largest score is the lowest MAE.
        best_index = results["mean_test_score"].idxmax()
        best_row = results.loc[best_index]

        model_info = manifest.get("models", {}).get(model_name, {})

        cv_fold_count = sum(
            column.startswith("split") and column.endswith("_test_score")
            for column in results.columns
        )

        rows.append({
            "experiment": EXPERIMENT,
            "model": model_name,
            "best_cv_MAE_km": -float(best_row["mean_test_score"]),
            "search_iterations": len(results),
            "cv_folds": cv_fold_count,
            "best_parameters": json.dumps(best_row["params"], default=str),
            "duration_minutes": model_info.get("duration_minutes", np.nan),
        })

    summary = pd.DataFrame(rows)

    if not summary.empty:
        summary = summary.sort_values(
            "best_cv_MAE_km",
            ascending=True
        ).reset_index(drop=True)

    return summary


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():
    start_time = time.time()

    print_header(
        "TREMONLENS ML - EXPERIMENT ABCD HYPERPARAMETER TUNING"
    )

    # --------------------------------------------------------
    # 1. LOAD DEVELOPMENT DATA
    # --------------------------------------------------------

    print("\n[1] Loading development dataset...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Development dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    print(f"Records: {len(df)}")

    df["event_time"] = pd.to_datetime(
        df["event_time"],
        utc=True,
        errors="coerce"
    )

    print(
        f"Years: {df['event_time'].dt.year.min()} - "
        f"{df['event_time'].dt.year.max()}"
    )

    # --------------------------------------------------------
    # 2. SELECT EXPERIMENT ABCD FEATURES
    # --------------------------------------------------------

    print("\n[2] Selecting Experiment ABCD features...")

    numeric_features, categorical_features = get_features(EXPERIMENT)
    features = numeric_features + categorical_features

    print(f"Numeric features: {numeric_features}")
    print(f"Categorical features: {categorical_features}")
    print(f"Total features: {len(features)}")

    validate_dataset(df, numeric_features, categorical_features)

    X = df[features].copy()
    y = df["depth_km"].copy()

    print(f"Feature matrix shape: {X.shape}")
    print(f"Target shape: {y.shape}")

    # --------------------------------------------------------
    # 3. CHRONOLOGICAL CROSS-VALIDATION
    # --------------------------------------------------------

    print("\n[3] Preparing chronological cross-validation...")

    cv = TimeSeriesSplit(n_splits=N_SPLITS)
    cv_splits = list(cv.split(X))

    for fold_number, (train_idx, validation_idx) in enumerate(
        cv_splits,
        start=1
    ):
        print(
            f"Fold {fold_number}: "
            f"Training={len(train_idx)}, "
            f"Validation={len(validation_idx)}"
        )

        if train_idx.max() >= validation_idx.min():
            raise ValueError(
                f"Chronological leakage detected in fold {fold_number}."
            )

    # --------------------------------------------------------
    # 4. CREATE OUTPUT DIRECTORIES AND LOAD EXISTING MANIFEST
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    manifest_path = OUTPUT_DIR / "experiment_ABCD_manifest.json"

    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as file:
            experiment_manifest = json.load(file)
    else:
        experiment_manifest = {
            "experiment": EXPERIMENT,
            "dataset": str(DATA_PATH),
            "dataset_records": len(df),
            "feature_count": len(features),
            "numeric_features": numeric_features,
            "categorical_features": categorical_features,
            "cv_method": "TimeSeriesSplit",
            "cv_folds": N_SPLITS,
            "search_method": "RandomizedSearchCV",
            "search_iterations": N_ITER,
            "scoring": "neg_mean_absolute_error",
            "random_state": RANDOM_STATE,
            "final_test_used": False,
            "models": {},
        }

    # --------------------------------------------------------
    # 5. RUN RANDOMIZED SEARCH
    # --------------------------------------------------------

    for model_name in MODELS_TO_RUN:

        print_header(f"EXPERIMENT ABCD - {model_name.upper()}")

        if model_name not in PARAMETER_SPACES:
            raise ValueError(f"Unknown model: {model_name}")

        model_start = time.time()

        print(f"\nStarting {model_name}...")

        pipeline = build_pipeline(
            experiment=EXPERIMENT,
            model_name=model_name
        )

        # Avoid nested parallelism during search.
        if model_name in ["knn", "random_forest"]:
            pipeline.set_params(model__n_jobs=1)

        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=PARAMETER_SPACES[model_name],
            n_iter=N_ITER,
            scoring="neg_mean_absolute_error",
            cv=cv_splits,
            random_state=RANDOM_STATE,
            n_jobs=1,
            pre_dispatch=1,
            verbose=2,
            refit=True,
            return_train_score=True,
            error_score="raise"
        )

        print("\nRunning RandomizedSearchCV...")

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=ConvergenceWarning
            )

            with config_context(working_memory=WORKING_MEMORY_MB):
                search.fit(X, y)

        # ----------------------------------------------------
        # 6. SAVE BEST MODEL
        # ----------------------------------------------------

        best_model = search.best_estimator_

        model_path = MODEL_DIR / f"{model_name}_best.joblib"

        import joblib
        joblib.dump(best_model, model_path)

        # ----------------------------------------------------
        # 7. SAVE THIS MODEL'S CV RESULTS
        # ----------------------------------------------------

        cv_results = pd.DataFrame(search.cv_results_)
        cv_results["model"] = model_name
        cv_results["experiment"] = EXPERIMENT

        results_path = OUTPUT_DIR / f"{model_name}_cv_results.csv"
        cv_results.to_csv(results_path, index=False)

        best_cv_mae = -search.best_score_
        model_duration = time.time() - model_start

        print("\nBEST RESULTS")
        print("-" * 60)
        print(f"Model: {model_name}")
        print(f"Best CV MAE: {best_cv_mae:.4f} km")
        print(f"Best parameters: {search.best_params_}")
        print(f"Model saved: {model_path}")
        print(f"CV results saved: {results_path}")
        print(f"Duration: {model_duration / 60:.2f} minutes")

        # Update, rather than replace, the manifest's model entries.
        experiment_manifest.setdefault("models", {})
        experiment_manifest["models"][model_name] = {
            "best_cv_MAE_km": best_cv_mae,
            "best_parameters": search.best_params_,
            "search_iterations": N_ITER,
            "cv_folds": N_SPLITS,
            "model_path": str(model_path),
            "cv_results_path": str(results_path),
            "duration_minutes": model_duration / 60,
        }

        experiment_manifest["completed_models"] = list(
            experiment_manifest["models"].keys()
        )

        save_json(experiment_manifest, manifest_path)

    # --------------------------------------------------------
    # 8. REBUILD SUMMARY USING ALL AVAILABLE MODEL RESULTS
    # --------------------------------------------------------

    print_header("SAVING EXPERIMENT ABCD RESULTS")

    summary = build_experiment_summary(OUTPUT_DIR, experiment_manifest)

    if not summary.empty:
        summary_path = OUTPUT_DIR / "experiment_ABCD_summary.csv"
        summary.to_csv(summary_path, index=False)

        # Combine all available model-level CV results.
        combined_results = []

        for model_name in ["random_forest", "gradient_boosting", "knn"]:
            result_path = OUTPUT_DIR / f"{model_name}_cv_results.csv"

            if result_path.exists():
                combined_results.append(pd.read_csv(result_path))

        if combined_results:
            combined = pd.concat(combined_results, ignore_index=True)

            combined_path = OUTPUT_DIR / "experiment_ABCD_all_cv_results.csv"
            combined.to_csv(combined_path, index=False)

        experiment_manifest["summary_path"] = str(summary_path)
        experiment_manifest["combined_cv_results_path"] = str(
            OUTPUT_DIR / "experiment_ABCD_all_cv_results.csv"
        )

        save_json(experiment_manifest, manifest_path)

        print("\nEXPERIMENT SUMMARY")
        print(summary.to_string(index=False))
        print(f"\nSummary saved: {summary_path}")
        print(f"Manifest saved: {manifest_path}")
    else:
        print("No model CV result files are available yet.")

    # --------------------------------------------------------
    # 9. FINAL STATUS
    # --------------------------------------------------------

    total_duration = time.time() - start_time

    print_header("EXPERIMENT ABCD RUN COMPLETED")

    print(f"Experiment: {EXPERIMENT}")
    print(f"Models executed in this run: {MODELS_TO_RUN}")
    print(f"Total duration: {total_duration / 60:.2f} minutes")
    print(f"Output directory: {OUTPUT_DIR}")

    print("\nIMPORTANT:")
    print("- Only development data was used.")
    print("- Final test data was not loaded or evaluated.")
    print("- All preprocessing is fitted inside the sklearn Pipeline.")
    print("- Hyperparameter tuning used chronological cross-validation.")
    print("- Summary aggregates model results saved by previous runs.")


if __name__ == "__main__":
    main()

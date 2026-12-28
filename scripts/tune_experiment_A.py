
from pathlib import Path
import sys
import json
import time
import hashlib
import ast

import joblib
import numpy as np
import pandas as pd

from scipy.stats import randint, uniform

from sklearn import config_context
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV

# =========================================================
# PROJECT ROOT
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.model_pipeline import build_pipeline, get_features


# =========================================================
# CONFIGURATION
# =========================================================

INPUT_PATH = (
    ROOT / "data" / "processed"
    / "temporal_split" / "development.csv"
)

OUTPUT_DIR = ROOT / "experiments" / "experiment_A"
MODEL_DIR = OUTPUT_DIR / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

EXPERIMENT = "A"

N_SPLITS = 5
N_ITER = 5
RANDOM_STATE = 42

SCORING = "neg_mean_absolute_error"

WORKING_MEMORY_MB = 128

# Run Gradient Boosting only in this execution.
# Previously saved KNN and Random Forest results remain in the summary.
MODELS_TO_RUN = [
    "gradient_boosting",
]

# All models expected in Experiment A.
ALL_MODELS = [
    "knn",
    "random_forest",
    "gradient_boosting",
]


# =========================================================
# HYPERPARAMETER SEARCH SPACES
# =========================================================

PARAMETER_SPACES = {

    "knn": {
        "model__n_neighbors": [5, 10, 15, 25, 40],
        "model__weights": ["uniform", "distance"],
        "model__p": [1, 2],
        "model__leaf_size": [20, 30, 40, 50],
    },

    # Reduced search space for computational efficiency.
    "random_forest": {
        "model__n_estimators": [100, 150],
        "model__max_depth": [10, 20],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [2, 4, 7],
        "model__max_features": ["sqrt", 0.7],
    },

    "gradient_boosting": {
        "model__n_estimators": randint(100, 301),
        "model__learning_rate": uniform(0.02, 0.13),
        "model__max_depth": randint(2, 5),
        "model__min_samples_leaf": randint(2, 11),
        "model__subsample": uniform(0.7, 0.3),
        "model__loss": ["huber", "absolute_error"],
    },
}


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def get_saved_model_summary(model_name):

    """
    Read an existing model's CV results.
    This allows previously completed models to remain
    in the combined experiment summary.
    """

    results_path = (
        OUTPUT_DIR / f"{model_name}_cv_results.csv"
    )

    model_path = (
        MODEL_DIR / f"{model_name}_best.joblib"
    )

    if not results_path.exists():
        return None

    results = pd.read_csv(results_path)

    if results.empty:
        return None

    best_row = results.loc[
        results["mean_MAE_km"].idxmin()
    ]

    params_value = best_row["params"]

    if isinstance(params_value, str):
        try:
            best_params = ast.literal_eval(params_value)
        except (ValueError, SyntaxError):
            best_params = params_value
    else:
        best_params = params_value

    model_hash = (
        sha256_file(model_path)
        if model_path.exists()
        else None
    )

    return {
        "model": model_name,
        "experiment": EXPERIMENT,
        "best_cv_MAE_km": float(
            best_row["mean_MAE_km"]
        ),
        "best_parameters": json.dumps(
            best_params,
            default=str,
        ),
        "search_iterations": len(results),
        "cv_folds": N_SPLITS,
        "model_file": (
            str(model_path.relative_to(ROOT))
            if model_path.exists()
            else None
        ),
        "model_sha256": model_hash,
    }


# =========================================================
# MAIN FUNCTION
# =========================================================

def main():

    print("=" * 75)
    print("TREMONLENS ML - EXPERIMENT A HYPERPARAMETER TUNING")
    print("=" * 75)

    # -----------------------------------------------------
    # 1. LOAD DEVELOPMENT DATA
    # -----------------------------------------------------

    print("\n[1] Loading development dataset...")

    if not INPUT_PATH.exists():
        raise FileNotFoundError(INPUT_PATH)

    df = pd.read_csv(
        INPUT_PATH,
        low_memory=False,
    )

    df["event_time"] = pd.to_datetime(
        df["event_time"],
        utc=True,
        errors="coerce",
    )

    if df["event_time"].isna().any():
        raise ValueError(
            "Invalid event timestamps detected."
        )

    df = df.sort_values(
        ["event_time", "event_id"],
        kind="mergesort",
    ).reset_index(drop=True)

    if df["event_id"].duplicated().any():
        raise ValueError(
            "Duplicate event IDs detected."
        )

    if not df["event_year"].between(2000, 2017).all():
        raise ValueError(
            "Unexpected years in development dataset."
        )

    print("Records:", len(df))
    print(
        "Years:",
        df["event_year"].min(),
        "-",
        df["event_year"].max(),
    )

    # -----------------------------------------------------
    # 2. SELECT EXPERIMENT A FEATURES
    # -----------------------------------------------------

    print("\n[2] Selecting Experiment A features...")

    numeric_features, categorical_features = get_features(
        EXPERIMENT
    )

    features = numeric_features + categorical_features

    required_columns = features + ["depth_km"]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    X = df[features].copy()

    y = pd.to_numeric(
        df["depth_km"],
        errors="coerce",
    )

    if y.isna().any():
        raise ValueError(
            "Missing target values detected."
        )

    if not np.isfinite(y.to_numpy(dtype=float)).all():
        raise ValueError(
            "Invalid target values detected."
        )

    print("Numeric features:", numeric_features)
    print("Categorical features:", categorical_features)
    print("Total features:", len(features))

    # -----------------------------------------------------
    # 3. CHRONOLOGICAL CROSS-VALIDATION
    # -----------------------------------------------------

    print("\n[3] Configuring chronological cross-validation...")

    cv = TimeSeriesSplit(
        n_splits=N_SPLITS
    )

    print("Method: TimeSeriesSplit")
    print("Folds:", N_SPLITS)
    print("Shuffle: False")
    print("Scoring:", SCORING)
    print("Working memory:", WORKING_MEMORY_MB, "MB")
    print("Search workers: 1")

    # -----------------------------------------------------
    # 4. RUN SELECTED MODELS
    # -----------------------------------------------------

    print("\n[4] Starting model search...")

    for model_name in MODELS_TO_RUN:

        print("\n" + "=" * 75)
        print("MODEL:", model_name.upper())
        print("=" * 75)

        if model_name not in PARAMETER_SPACES:
            raise ValueError(
                f"Unknown model: {model_name}"
            )

        pipeline = build_pipeline(
            model_name=model_name,
            experiment=EXPERIMENT,
        )

        # Avoid nested parallel processing.
        if model_name in ["knn", "random_forest"]:
            pipeline.set_params(
                model__n_jobs=1
            )

        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=PARAMETER_SPACES[model_name],
            n_iter=N_ITER,
            scoring=SCORING,
            cv=cv,
            refit=True,
            random_state=RANDOM_STATE,
            n_jobs=1,
            pre_dispatch=1,
            verbose=2,
            return_train_score=False,
            error_score="raise",
        )

        start_time = time.time()

        with config_context(
            working_memory=WORKING_MEMORY_MB
        ):
            search.fit(X, y)

        elapsed = time.time() - start_time

        # -------------------------------------------------
        # 5. DISPLAY BEST RESULT
        # -------------------------------------------------

        print("\nBEST PARAMETERS:")
        print(search.best_params_)

        print(
            "\nBest CV MAE:",
            f"{-search.best_score_:.4f} km",
        )

        print(
            "Search duration:",
            f"{elapsed / 60:.2f} minutes",
        )

        # -------------------------------------------------
        # 6. SAVE BEST MODEL
        # -------------------------------------------------

        model_path = (
            MODEL_DIR / f"{model_name}_best.joblib"
        )

        joblib.dump(
            search.best_estimator_,
            model_path,
        )

        print("Saved model:", model_path)

        # -------------------------------------------------
        # 7. SAVE CV RESULTS
        # -------------------------------------------------

        cv_results = pd.DataFrame(
            search.cv_results_
        )

        cv_results.insert(
            0,
            "model",
            model_name,
        )

        cv_results["mean_MAE_km"] = (
            -cv_results["mean_test_score"]
        )

        cv_results["std_MAE_km"] = (
            cv_results["std_test_score"]
        )

        cv_results = cv_results.sort_values(
            "mean_MAE_km"
        )

        cv_results_path = (
            OUTPUT_DIR / f"{model_name}_cv_results.csv"
        )

        cv_results.to_csv(
            cv_results_path,
            index=False,
        )

        print("Saved CV results:", cv_results_path)

    # -----------------------------------------------------
    # 8. REBUILD COMBINED EXPERIMENT SUMMARY
    # -----------------------------------------------------

    print("\n[5] Combining available model results...")

    summary_results = []
    available_cv_results = []

    for model_name in ALL_MODELS:

        model_summary = get_saved_model_summary(
            model_name
        )

        if model_summary is not None:
            summary_results.append(model_summary)

        results_path = (
            OUTPUT_DIR / f"{model_name}_cv_results.csv"
        )

        if results_path.exists():

            model_results = pd.read_csv(
                results_path
            )

            available_cv_results.append(
                model_results
            )

    if not summary_results:
        raise RuntimeError(
            "No completed model results were found."
        )

    summary_df = pd.DataFrame(
        summary_results
    )

    summary_df = summary_df.sort_values(
        "best_cv_MAE_km"
    )

    summary_path = (
        OUTPUT_DIR / "experiment_A_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False,
    )

    # Combined CV results.
    if available_cv_results:

        combined_cv = pd.concat(
            available_cv_results,
            ignore_index=True,
        )

        combined_cv_path = (
            OUTPUT_DIR / "experiment_A_all_cv_results.csv"
        )

        combined_cv.to_csv(
            combined_cv_path,
            index=False,
        )

    # -----------------------------------------------------
    # 9. SAVE EXPERIMENT MANIFEST
    # -----------------------------------------------------

    manifest = {

        "experiment": EXPERIMENT,

        "dataset": str(
            INPUT_PATH.relative_to(ROOT)
        ),

        "records": int(len(df)),

        "development_period": "2000-2017",

        "features": features,

        "numeric_features": numeric_features,

        "categorical_features": categorical_features,

        "target": "depth_km",

        "validation": "TimeSeriesSplit",

        "n_splits": N_SPLITS,

        "search_method": "RandomizedSearchCV",

        "iterations_per_model": N_ITER,

        "scoring": SCORING,

        "random_state": RANDOM_STATE,

        "working_memory_mb": WORKING_MEMORY_MB,

        "search_n_jobs": 1,

        "models_run_this_execution": MODELS_TO_RUN,

        "completed_models": [
            result["model"]
            for result in summary_results
        ],

        "final_test_used": False,

        "best_model": str(
            summary_df.iloc[0]["model"]
        ),

        "best_cv_MAE_km": float(
            summary_df.iloc[0]["best_cv_MAE_km"]
        ),

    }

    manifest_path = (
        OUTPUT_DIR / "experiment_A_manifest.json"
    )

    with open(
        manifest_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4,
        )

    # -----------------------------------------------------
    # 10. DISPLAY FINAL SUMMARY
    # -----------------------------------------------------

    print("\n" + "=" * 75)
    print("EXPERIMENT A - CURRENT RESULTS")
    print("=" * 75)

    print(
        summary_df[
            [
                "model",
                "best_cv_MAE_km",
                "search_iterations",
                "cv_folds",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nCurrent best model:", manifest["best_model"])

    print(
        "Current best CV MAE:",
        f"{manifest['best_cv_MAE_km']:.4f} km",
    )

    print("\nSaved files:")
    print(summary_path)
    print(manifest_path)

    print(
        "\nExperiment A search execution completed."
    )

    print(
        "\nReminder: Results are development CV results, "
        "not final test results."
    )


# =========================================================
# ENTRY POINT
# =========================================================

if __name__ == "__main__":
    main()

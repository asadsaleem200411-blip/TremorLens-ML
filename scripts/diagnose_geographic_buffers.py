
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.neighbors import BallTree


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DEVELOPMENT_FILE = (
    ROOT / "data/processed/temporal_split/development.csv"
)

BASELINE_PREDICTIONS = (
    ROOT / "reports/spatial_validation/"
    "spatial_baseline_oof_predictions.csv"
)

RF_PREDICTIONS = (
    ROOT / "reports/spatial_validation/"
    "experiment_A_random_forest_spatial_oof_predictions.csv"
)

OUTPUT_DIR = (
    ROOT / "reports/spatial_validation/"
    "geographic_buffer_diagnostic"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

BUFFER_DISTANCES_KM = [100, 250, 500]

EARTH_RADIUS_KM = 6371.0088

EXPECTED_FOLDS = 5

BASELINE_MODEL = "Global Median"


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def print_section(title):

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def load_csv(path, description):

    if not path.exists():
        raise FileNotFoundError(
            f"{description} not found:\n{path}"
        )

    print(f"Loading {description}...")

    df = pd.read_csv(path)

    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")

    return df


def validate_columns(df, required, description):

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{description} is missing columns: {missing}"
        )


def validate_fold_labels(df, description):

    actual_folds = set(df["fold"].unique())

    if len(actual_folds) != EXPECTED_FOLDS:
        raise ValueError(
            f"{description} must contain exactly "
            f"{EXPECTED_FOLDS} folds. "
            f"Found {sorted(actual_folds)}."
        )


# ============================================================
# STEP 1: LOAD DEVELOPMENT DATA
# ============================================================

def load_development_data():

    print_section("[1] LOADING DEVELOPMENT DATA")

    df = load_csv(
        DEVELOPMENT_FILE,
        "Development dataset"
    )

    required = [
        "event_id",
        "latitude",
        "longitude"
    ]

    validate_columns(
        df,
        required,
        "Development dataset"
    )

    if df.empty:
        raise ValueError(
            "Development dataset is empty."
        )

    if df["event_id"].isna().any():
        raise ValueError(
            "Development dataset contains missing event IDs."
        )

    df["event_id"] = df["event_id"].astype(str)

    df["latitude"] = pd.to_numeric(
        df["latitude"],
        errors="coerce"
    )

    df["longitude"] = pd.to_numeric(
        df["longitude"],
        errors="coerce"
    )

    if df["event_id"].duplicated().any():
        raise ValueError(
            "Development dataset contains duplicate event IDs."
        )

    invalid_coordinates = (
        df["latitude"].isna()
        | df["longitude"].isna()
        | ~df["latitude"].between(-90, 90)
        | ~df["longitude"].between(-180, 180)
    )

    if invalid_coordinates.any():
        raise ValueError(
            f"Invalid coordinates found: "
            f"{invalid_coordinates.sum():,}"
        )

    print(f"Development records: {len(df):,}")
    print("Final test dataset is NOT loaded.")

    return df


# ============================================================
# STEP 2: LOAD BASELINE AND RF FOLD ASSIGNMENTS
# ============================================================

def load_fold_assignments():

    print_section("[2] LOADING EXISTING FOLD ASSIGNMENTS")

    baseline = load_csv(
        BASELINE_PREDICTIONS,
        "Spatial baseline OOF predictions"
    )

    rf = load_csv(
        RF_PREDICTIONS,
        "Spatial Random Forest OOF predictions"
    )

    validate_columns(
        baseline,
        ["event_id", "fold", "model"],
        "Baseline predictions"
    )

    validate_columns(
        rf,
        ["event_id", "fold"],
        "Random Forest predictions"
    )

    # Select only the Global Median baseline.
    baseline = baseline[
        baseline["model"] == BASELINE_MODEL
    ].copy()

    if baseline.empty:
        raise ValueError(
            f"No baseline rows found for model: {BASELINE_MODEL}"
        )

    if baseline["event_id"].isna().any():
        raise ValueError(
            "Baseline predictions contain missing event IDs."
        )

    if rf["event_id"].isna().any():
        raise ValueError(
            "Random Forest predictions contain missing event IDs."
        )

    baseline["event_id"] = (
        baseline["event_id"].astype(str)
    )

    rf["event_id"] = rf["event_id"].astype(str)

    baseline["fold"] = pd.to_numeric(
        baseline["fold"],
        errors="raise"
    )

    rf["fold"] = pd.to_numeric(
        rf["fold"],
        errors="raise"
    )

    if not baseline["fold"].mod(1).eq(0).all():
        raise ValueError(
            "Baseline fold assignments must be integers."
        )

    if not rf["fold"].mod(1).eq(0).all():
        raise ValueError(
            "Random Forest fold assignments must be integers."
        )

    baseline["fold"] = baseline["fold"].astype(int)
    rf["fold"] = rf["fold"].astype(int)

    if baseline["event_id"].duplicated().any():
        raise ValueError(
            "Duplicate event IDs in selected baseline predictions."
        )

    if rf["event_id"].duplicated().any():
        raise ValueError(
            "Duplicate event IDs in RF predictions."
        )

    # Accept any five distinct fold labels.
    # For example, 0-4 or 1-5.
    validate_fold_labels(
        baseline,
        "Baseline predictions"
    )

    validate_fold_labels(
        rf,
        "Random Forest predictions"
    )

    print(
        f"\nGlobal Median baseline rows: "
        f"{len(baseline):,}"
    )

    print(
        f"Random Forest prediction rows: "
        f"{len(rf):,}"
    )

    print(
        "Baseline fold labels:",
        sorted(baseline["fold"].unique())
    )

    print(
        "RF fold labels:",
        sorted(rf["fold"].unique())
    )

    return baseline, rf


# ============================================================
# STEP 3: COMPARE FOLD ASSIGNMENTS
# ============================================================

def compare_fold_assignments(
    development,
    baseline,
    rf
):

    print_section("[3] COMPARING FOLD ASSIGNMENTS")

    development_ids = set(development["event_id"])

    baseline_ids = set(baseline["event_id"])
    rf_ids = set(rf["event_id"])

    if baseline_ids != development_ids:
        raise ValueError(
            "Baseline event IDs do not exactly match "
            "development data."
        )

    if rf_ids != development_ids:
        raise ValueError(
            "Random Forest event IDs do not exactly "
            "match development data."
        )

    comparison = development[
        ["event_id"]
    ].merge(
        baseline[["event_id", "fold"]].rename(
            columns={"fold": "fold_baseline"}
        ),
        on="event_id",
        how="left",
        validate="one_to_one"
    ).merge(
        rf[["event_id", "fold"]].rename(
            columns={"fold": "fold_rf"}
        ),
        on="event_id",
        how="left",
        validate="one_to_one"
    )

    if comparison[
        ["fold_baseline", "fold_rf"]
    ].isna().any().any():

        raise ValueError(
            "Some development events are missing fold assignments."
        )

    comparison["fold_baseline"] = (
        comparison["fold_baseline"].astype(int)
    )

    comparison["fold_rf"] = (
        comparison["fold_rf"].astype(int)
    )

    print(
        f"Development events: {len(development):,}"
    )

    print(
        f"Events compared: {len(comparison):,}"
    )

    exact_matches = (
        comparison["fold_baseline"]
        == comparison["fold_rf"]
    ).sum()

    differences = len(comparison) - exact_matches

    print(
        f"Matching fold numbers: {exact_matches:,}"
    )

    print(
        f"Different fold numbers: {differences:,}"
    )

    # --------------------------------------------------------
    # Cross-tabulation
    # --------------------------------------------------------

    print_section(
        "[4] FOLD ASSIGNMENT CROSS-TABULATION"
    )

    cross_tab = pd.crosstab(
        comparison["fold_baseline"],
        comparison["fold_rf"]
    )

    print(cross_tab)

    cross_tab.to_csv(
        OUTPUT_DIR / "fold_assignment_cross_tab.csv"
    )

    # --------------------------------------------------------
    # Determine whether this is only a permutation.
    # --------------------------------------------------------

    baseline_to_rf = {}

    permutation_possible = True

    for baseline_fold in sorted(
        comparison["fold_baseline"].unique()
    ):

        subset = comparison[
            comparison["fold_baseline"] == baseline_fold
        ]

        rf_counts = subset["fold_rf"].value_counts()

        dominant_rf_fold = int(
            rf_counts.index[0]
        )

        dominant_count = int(
            rf_counts.iloc[0]
        )

        if dominant_count != len(subset):
            permutation_possible = False

        baseline_to_rf[int(baseline_fold)] = (
            dominant_rf_fold
        )

    # Every baseline fold must map to a different RF fold.
    if len(set(baseline_to_rf.values())) != EXPECTED_FOLDS:
        permutation_possible = False

    print_section(
        "[5] FOLD MAPPING ANALYSIS"
    )

    print("Baseline fold -> RF fold mapping:")

    for baseline_fold, rf_fold in sorted(
        baseline_to_rf.items()
    ):

        print(
            f"Baseline fold {baseline_fold} "
            f"-> RF fold {rf_fold}"
        )

    if permutation_possible:

        print(
            "\nRESULT: The assignments are equivalent."
        )

        print(
            "Only the fold numbering differs."
        )

    else:

        print(
            "\nRESULT: The assignments are genuinely different."
        )

        print(
            "Some baseline folds contain events "
            "from multiple RF folds."
        )

    comparison.to_csv(
        OUTPUT_DIR / "fold_assignment_comparison.csv",
        index=False
    )

    mapping_report = {

        "development_records": int(len(development)),

        "matching_fold_numbers": int(exact_matches),

        "different_fold_numbers": int(differences),

        "permutation_possible": bool(permutation_possible),

        "baseline_to_rf_mapping": {
            str(k): int(v)
            for k, v in baseline_to_rf.items()
        },

        "cross_tabulation": {
            str(index): {
                str(column): int(value)
                for column, value in row.items()
            }
            for index, row in cross_tab.iterrows()
        }
    }

    with open(
        OUTPUT_DIR / "fold_assignment_report.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            mapping_report,
            f,
            indent=4
        )

    return comparison, permutation_possible


# ============================================================
# STEP 4: CALCULATE GEOGRAPHIC BUFFERS
# ============================================================

def calculate_geographic_buffers(
    development,
    comparison
):

    print_section(
        "[6] GEOGRAPHIC BUFFER CALCULATION"
    )

    # RF fold assignments are the common reference.
    df = development.merge(
        comparison[["event_id", "fold_rf"]],
        on="event_id",
        how="inner",
        validate="one_to_one"
    )

    if len(df) != len(development):
        raise ValueError(
            "Some development records were lost during fold merging."
        )

    df = df.rename(
        columns={"fold_rf": "fold"}
    )

    df["fold"] = df["fold"].astype(int)

    # BallTree haversine metric requires radians.
    coordinates_radians = np.radians(
        df[["latitude", "longitude"]].to_numpy()
    )

    fold_results = []

    for fold in sorted(df["fold"].unique()):

        print_section(
            f"FOLD {fold}"
        )

        validation_mask = (
            df["fold"] == fold
        ).to_numpy()

        training_mask = ~validation_mask

        validation_indices = np.flatnonzero(
            validation_mask
        )

        training_indices = np.flatnonzero(
            training_mask
        )

        if (
            len(validation_indices) == 0
            or len(training_indices) == 0
        ):
            raise ValueError(
                f"Fold {fold} has an empty training "
                "or validation set."
            )

        validation_coordinates = (
            coordinates_radians[validation_indices]
        )

        training_coordinates = (
            coordinates_radians[training_indices]
        )

        print(
            f"Training records before buffer: "
            f"{len(training_indices):,}"
        )

        print(
            f"Validation records: "
            f"{len(validation_indices):,}"
        )

        # Build tree using validation coordinates.
        tree = BallTree(
            validation_coordinates,
            metric="haversine"
        )

        # Find nearest validation event for each training event.
        nearest_radians, _ = tree.query(
            training_coordinates,
            k=1
        )

        nearest_distance_km = (
            nearest_radians[:, 0]
            * EARTH_RADIUS_KM
        )

        for buffer_km in BUFFER_DISTANCES_KM:

            excluded_mask = (
                nearest_distance_km <= buffer_km
            )

            excluded_count = int(
                excluded_mask.sum()
            )

            retained_count = (
                len(training_indices) - excluded_count
            )

            excluded_percentage = (
                excluded_count
                / len(training_indices)
                * 100
            )

            retained_percentage = (
                retained_count
                / len(training_indices)
                * 100
            )

            fold_results.append({

                "fold": int(fold),

                "buffer_km": int(buffer_km),

                "training_before_buffer": int(
                    len(training_indices)
                ),

                "validation_records": int(
                    len(validation_indices)
                ),

                "excluded_training_records": excluded_count,

                "retained_training_records": retained_count,

                "excluded_percentage": excluded_percentage,

                "retained_percentage": retained_percentage
            })

            print(
                f"\nBuffer: {buffer_km} km"
            )

            print(
                f"Excluded: {excluded_count:,} "
                f"({excluded_percentage:.2f}%)"
            )

            print(
                f"Retained: {retained_count:,} "
                f"({retained_percentage:.2f}%)"
            )

    return pd.DataFrame(fold_results)


# ============================================================
# STEP 5: SUMMARIZE BUFFER RESULTS
# ============================================================

def summarize_buffers(fold_results):

    print_section(
        "[7] GEOGRAPHIC BUFFER SUMMARY"
    )

    summary_rows = []

    for buffer_km in BUFFER_DISTANCES_KM:

        subset = fold_results[
            fold_results["buffer_km"] == buffer_km
        ]

        total_training = int(
            subset["training_before_buffer"].sum()
        )

        total_excluded = int(
            subset["excluded_training_records"].sum()
        )

        total_retained = int(
            subset["retained_training_records"].sum()
        )

        if total_training == 0:
            raise ValueError(
                f"No training records found for {buffer_km} km."
            )

        excluded_percentage = (
            total_excluded / total_training * 100
        )

        retained_percentage = (
            total_retained / total_training * 100
        )

        summary_rows.append({

            "buffer_km": int(buffer_km),

            "total_training_before_buffer": total_training,

            "total_excluded": total_excluded,

            "total_retained": total_retained,

            "excluded_percentage": excluded_percentage,

            "retained_percentage": retained_percentage
        })

    summary = pd.DataFrame(summary_rows)

    print(
        summary.to_string(index=False)
    )

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    print_section(
        "TREMORLENS ML - GEOGRAPHIC BUFFER DIAGNOSTIC"
    )

    development = load_development_data()

    baseline, rf = load_fold_assignments()

    comparison, permutation_possible = (
        compare_fold_assignments(
            development,
            baseline,
            rf
        )
    )

    # Stop if the partitions are not equivalent.
    if not permutation_possible:

        print_section(
            "STOPPING: FOLD ASSIGNMENTS ARE NOT EQUIVALENT"
        )

        print(
            "Geographic buffer calculations were NOT performed."
        )

        print(
            "The fold comparison files have been saved."
        )

        print(
            "Investigate the original fold-generation methods "
            "before continuing."
        )

        print(
            f"\nDiagnostic files saved in:\n{OUTPUT_DIR}"
        )

        return

    fold_results = calculate_geographic_buffers(
        development,
        comparison
    )

    summary = summarize_buffers(
        fold_results
    )

    # --------------------------------------------------------
    # Save CSV outputs.
    # --------------------------------------------------------

    fold_results.to_csv(
        OUTPUT_DIR / "geographic_buffer_fold_diagnostics.csv",
        index=False
    )

    summary.to_csv(
        OUTPUT_DIR / "geographic_buffer_summary.csv",
        index=False
    )

    # --------------------------------------------------------
    # Save JSON report.
    # --------------------------------------------------------

    report = {

        "development_records": int(
            len(development)
        ),

        "folds": EXPECTED_FOLDS,

        "baseline_fold_labels": sorted(
            baseline["fold"].unique().tolist()
        ),

        "rf_fold_labels": sorted(
            rf["fold"].unique().tolist()
        ),

        "buffer_distances_km": BUFFER_DISTANCES_KM,

        "earth_radius_km": EARTH_RADIUS_KM,

        "fold_assignment_equivalent": True,

        "fold_reference": "Random Forest OOF assignments",

        "final_test_accessed": False,

        "buffer_definition": (
            "A training event is excluded when its nearest "
            "validation event is at or within the specified "
            "great-circle distance."
        ),

        "results": summary.to_dict(
            orient="records"
        ),

        "limitations": [

            "This is a buffer-size diagnostic, not model evaluation.",

            "No model was fitted during this diagnostic.",

            "The nearest-validation-event definition is used.",

            "The diagnostic does not establish tectonic-region independence.",

            "No final test records were accessed."
        ]
    }

    with open(
        OUTPUT_DIR / "geographic_buffer_report.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            report,
            f,
            indent=4
        )

    # --------------------------------------------------------
    # Completion.
    # --------------------------------------------------------

    print_section(
        "DIAGNOSTIC COMPLETED"
    )

    print(
        "Fold assignments were equivalent."
    )

    print(
        "Geographic buffer calculations completed."
    )

    print(
        f"\nOutput directory:\n{OUTPUT_DIR}"
    )

    print(
        "\nFinal test dataset was NOT loaded."
    )

    print(
        "No model was trained."
    )


if __name__ == "__main__":

    main()

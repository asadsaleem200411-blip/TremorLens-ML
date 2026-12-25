
from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

INPUT_FILE = (
    ROOT
    / "data"
    / "processed"
    / "temporal_split"
    / "development.csv"
)

OUTPUT_DIR = (
    ROOT
    / "reports"
    / "spatial_validation"
)


# ============================================================
# CONFIGURATION
# ============================================================

N_SPLITS = 5

CELL_SIZE_DEGREES = 5.0


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 78)
    print("TREMORLENS ML - SPATIAL FOLD DIAGNOSTIC")
    print("Diagnostics only: no model training and no final-test access.")
    print("=" * 78)

    # --------------------------------------------------------
    # STEP 1: LOAD DEVELOPMENT DATA
    # --------------------------------------------------------

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Development dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    print(f"\nLoaded: {INPUT_FILE}")
    print(
        f"Rows: {len(df):,} | "
        f"Columns: {len(df.columns)}"
    )

    if df.empty:
        raise ValueError(
            "Development dataset is empty."
        )

    required = {
        "event_id",
        "latitude",
        "longitude",
        "depth_km"
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Required columns missing: {sorted(missing)}"
        )

    # --------------------------------------------------------
    # STEP 2: VALIDATE DATA
    # --------------------------------------------------------

    if df["event_id"].isna().any():
        raise ValueError(
            "Missing event IDs found."
        )

    df["event_id"] = df["event_id"].astype(str)

    if df["event_id"].duplicated().any():
        raise ValueError(
            "Duplicate event IDs found in development data."
        )

    for col in [
        "latitude",
        "longitude",
        "depth_km"
    ]:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    invalid_geo = (
        df["latitude"].isna()
        | df["longitude"].isna()
        | ~df["latitude"].between(-90, 90)
        | ~df["longitude"].between(-180, 180)
    )

    if invalid_geo.any():
        raise ValueError(
            f"{int(invalid_geo.sum())} rows have missing "
            "or invalid coordinates."
        )

    if df["depth_km"].isna().any():
        raise ValueError(
            "Missing target depth values found."
        )

    print(
        f"\nDevelopment records: {len(df):,}"
    )

    print(
        "Final test dataset is NOT loaded."
    )

    # --------------------------------------------------------
    # STEP 3: CREATE 5° x 5° GEOGRAPHIC GRID CELLS
    # --------------------------------------------------------

    lat_bin = np.floor(
        (
            df["latitude"].to_numpy() + 90.0
        ) / CELL_SIZE_DEGREES
    ).astype(int)

    lon_bin = np.floor(
        (
            df["longitude"].to_numpy() + 180.0
        ) / CELL_SIZE_DEGREES
    ).astype(int)

    max_lat_bin = (
        int(180 / CELL_SIZE_DEGREES) - 1
    )

    max_lon_bin = (
        int(360 / CELL_SIZE_DEGREES) - 1
    )

    lat_bin = np.clip(
        lat_bin,
        0,
        max_lat_bin
    )

    lon_bin = np.clip(
        lon_bin,
        0,
        max_lon_bin
    )

    df["spatial_cell"] = (
        pd.Series(
            lat_bin,
            index=df.index
        ).astype(str).str.zfill(2)
        + "_"
        + pd.Series(
            lon_bin,
            index=df.index
        ).astype(str).str.zfill(2)
    )

    groups = df["spatial_cell"].to_numpy()

    n_groups = df["spatial_cell"].nunique()

    print(
        f"\nGrid cell size: "
        f"{CELL_SIZE_DEGREES:.1f}° x "
        f"{CELL_SIZE_DEGREES:.1f}°"
    )

    print(
        f"Occupied geographic cells: {n_groups:,}"
    )

    print(
        f"Target depth range: "
        f"{df['depth_km'].min():.3f} to "
        f"{df['depth_km'].max():.3f} km"
    )

    if n_groups < N_SPLITS:
        raise ValueError(
            f"Only {n_groups} occupied cells. "
            f"Cannot create {N_SPLITS} folds."
        )

    # --------------------------------------------------------
    # STEP 4: GEOGRAPHIC CELL STATISTICS
    # --------------------------------------------------------

    cell_counts = (
        df.groupby(
            "spatial_cell",
            as_index=False
        )
        .agg(
            records=("depth_km", "size"),
            latitude_min=("latitude", "min"),
            latitude_max=("latitude", "max"),
            longitude_min=("longitude", "min"),
            longitude_max=("longitude", "max"),
        )
        .sort_values(
            "records",
            ascending=False
        )
    )

    # --------------------------------------------------------
    # STEP 5: GROUP K-FOLD
    # --------------------------------------------------------

    splitter = GroupKFold(
        n_splits=N_SPLITS
    )

    fold_rows = []
    assignment_rows = []

    all_indices = np.arange(len(df))

    validation_assignment_count = np.zeros(
        len(df),
        dtype=int
    )

    print("\n" + "-" * 78)
    print("FOLD DISTRIBUTION")
    print("-" * 78)

    for fold_no, (train_idx, val_idx) in enumerate(
        splitter.split(
            all_indices,
            df["depth_km"].to_numpy(),
            groups
        ),
        start=1
    ):

        train_groups = set(
            groups[train_idx]
        )

        val_groups = set(
            groups[val_idx]
        )

        overlap = train_groups.intersection(
            val_groups
        )

        train_depth = (
            df.iloc[train_idx]["depth_km"]
        )

        val_depth = (
            df.iloc[val_idx]["depth_km"]
        )

        validation_assignment_count[val_idx] += 1

        row = {

            "fold": fold_no,

            "train_records": len(train_idx),

            "validation_records": len(val_idx),

            "train_cells": len(train_groups),

            "validation_cells": len(val_groups),

            "overlapping_cells": len(overlap),

            "train_depth_min_km": float(
                train_depth.min()
            ),

            "train_depth_median_km": float(
                train_depth.median()
            ),

            "train_depth_max_km": float(
                train_depth.max()
            ),

            "validation_depth_min_km": float(
                val_depth.min()
            ),

            "validation_depth_median_km": float(
                val_depth.median()
            ),

            "validation_depth_max_km": float(
                val_depth.max()
            )
        }

        fold_rows.append(row)

        print(
            f"Fold {fold_no}: "
            f"train={len(train_idx):,} rows / "
            f"{len(train_groups):,} cells | "
            f"validation={len(val_idx):,} rows / "
            f"{len(val_groups):,} cells | "
            f"overlap={len(overlap)}"
        )

        print(
            "         Validation depth "
            "min/median/max = "
            f"{val_depth.min():.2f} / "
            f"{val_depth.median():.2f} / "
            f"{val_depth.max():.2f} km"
        )

        for cell in sorted(val_groups):

            assignment_rows.append({

                "fold": fold_no,

                "spatial_cell": cell
            })

    fold_df = pd.DataFrame(
        fold_rows
    )

    assignment_df = pd.DataFrame(
        assignment_rows
    )

    # --------------------------------------------------------
    # STEP 6: VALIDATION CHECKS
    # --------------------------------------------------------

    assignment_counts = (
        assignment_df["spatial_cell"].value_counts()
    )

    cells_assigned_once = bool(
        (assignment_counts == 1).all()
        and len(assignment_counts) == n_groups
    )

    no_cell_overlap = bool(
        (fold_df["overlapping_cells"] == 0).all()
    )

    all_rows_assigned_once = bool(
        (validation_assignment_count == 1).all()
    )

    all_rows_accounted = bool(
        fold_df["validation_records"].sum() == len(df)
    )

    # --------------------------------------------------------
    # STEP 7: SAVE OUTPUTS
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    fold_df.to_csv(
        OUTPUT_DIR / "spatial_fold_diagnostics.csv",
        index=False
    )

    assignment_df.to_csv(
        OUTPUT_DIR / "spatial_cell_fold_assignments.csv",
        index=False
    )

    cell_counts.to_csv(
        OUTPUT_DIR / "spatial_cell_record_counts.csv",
        index=False
    )

    report = {

        "dataset": str(
            INPUT_FILE.relative_to(ROOT)
        ),

        "rows": int(len(df)),

        "occupied_spatial_cells": int(n_groups),

        "cell_size_degrees": CELL_SIZE_DEGREES,

        "n_splits": N_SPLITS,

        "folds": fold_rows,

        "final_test_accessed": False,

        "model_trained": False,

        "checks": {

            "each_cell_assigned_to_one_validation_fold":
                cells_assigned_once,

            "no_train_validation_cell_overlap":
                no_cell_overlap,

            "all_rows_assigned_to_validation_exactly_once":
                all_rows_assigned_once,

            "all_development_rows_accounted_for":
                all_rows_accounted
        },

        "note": (
            "GroupKFold holds out complete grid cells. "
            "It does not guarantee a geographic buffer between "
            "held-out cells and training cells. Adjacent cells "
            "may still be geographically close."
        )
    }

    with open(
        OUTPUT_DIR / "spatial_fold_diagnostic_report.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            report,
            f,
            indent=2
        )

    # --------------------------------------------------------
    # STEP 8: PRINT FINAL RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 78)
    print("DIAGNOSTIC CHECKS")
    print("=" * 78)

    print(
        "Each cell assigned to exactly one validation fold: "
        f"{'PASS' if cells_assigned_once else 'FAIL'}"
    )

    print(
        "No train/validation cell overlap: "
        f"{'PASS' if no_cell_overlap else 'FAIL'}"
    )

    print(
        "Every development row assigned exactly once: "
        f"{'PASS' if all_rows_assigned_once else 'FAIL'}"
    )

    print(
        "All development rows accounted for: "
        f"{'PASS' if all_rows_accounted else 'FAIL'}"
    )

    print("\nLargest geographic cells by record count:")

    print(
        cell_counts.head(10).to_string(index=False)
    )

    print(
        f"\nOutputs saved to: {OUTPUT_DIR}"
    )

    print("No model was trained.")
    print("Final test data was NOT accessed.")

    if not (
        cells_assigned_once
        and no_cell_overlap
        and all_rows_assigned_once
        and all_rows_accounted
    ):

        raise RuntimeError(
            "One or more spatial fold diagnostic checks failed."
        )


if __name__ == "__main__":

    main()

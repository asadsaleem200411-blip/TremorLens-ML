
from pathlib import Path
import json
import hashlib

import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    ROOT / "data" / "processed" /
    "model_dataset" / "model_dataset.csv"
)

OUTPUT_DIR = (
    ROOT / "data" / "processed" /
    "temporal_split"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVELOPMENT_PATH = OUTPUT_DIR / "development.csv"
FINAL_TEST_PATH = OUTPUT_DIR / "final_test.csv"
MANIFEST_PATH = OUTPUT_DIR / "temporal_split_manifest.json"

DEVELOPMENT_END_YEAR = 2017
FINAL_TEST_START_YEAR = 2018
N_SPLITS = 5

print("=" * 75)
print("TREMONLENS ML - TEMPORAL DATASET SPLITTING")
print("=" * 75)

# ---------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------

print("\n[1] Loading model dataset...")

df = pd.read_csv(INPUT_PATH, low_memory=False)

print("Original records:", len(df))

required = [
    "event_id",
    "event_time",
    "event_year",
    "depth_km",
]

missing = [col for col in required if col not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

if df["event_id"].duplicated().any():
    raise ValueError("Duplicate event IDs detected.")

df["event_time"] = pd.to_datetime(
    df["event_time"],
    utc=True,
    errors="coerce",
)

if df["event_time"].isna().any():
    raise ValueError("Invalid event timestamps detected.")

if df["event_year"].isna().any():
    raise ValueError("Missing event years detected.")

if not (
    df["event_year"].astype(int)
    == df["event_time"].dt.year
).all():
    raise ValueError(
        "event_year does not match event_time."
    )

# ---------------------------------------------------------
# 2. SORT CHRONOLOGICALLY
# ---------------------------------------------------------

print("\n[2] Sorting events chronologically...")

df = df.sort_values(
    ["event_time", "event_id"],
    kind="mergesort",
).reset_index(drop=True)

if not df["event_time"].is_monotonic_increasing:
    raise ValueError("Chronological sorting failed.")

# ---------------------------------------------------------
# 3. CREATE DEVELOPMENT AND FINAL TEST SETS
# ---------------------------------------------------------

print("\n[3] Creating temporal split...")

development = df[
    df["event_year"] <= DEVELOPMENT_END_YEAR
].copy()

final_test = df[
    df["event_year"] >= FINAL_TEST_START_YEAR
].copy()

if development.empty or final_test.empty:
    raise ValueError("One of the temporal datasets is empty.")

if (
    development["event_year"].max()
    >= final_test["event_year"].min()
):
    raise ValueError("Temporal leakage between datasets.")

if (
    development["event_time"].max()
    >= final_test["event_time"].min()
):
    raise ValueError("Event-time overlap between datasets.")

if len(development) + len(final_test) != len(df):
    raise ValueError("Some records were not assigned to a split.")

# ---------------------------------------------------------
# 4. SAVE DEVELOPMENT AND FINAL TEST DATASETS
# ---------------------------------------------------------

print("\n[4] Saving temporal datasets...")

development.to_csv(
    DEVELOPMENT_PATH,
    index=False,
)

final_test.to_csv(
    FINAL_TEST_PATH,
    index=False,
)

# ---------------------------------------------------------
# 5. CREATE CHRONOLOGICAL CROSS-VALIDATION FOLDS
# ---------------------------------------------------------

print("\n[5] Creating TimeSeriesSplit folds...")

development = development.reset_index(drop=True)

tscv = TimeSeriesSplit(n_splits=N_SPLITS)

fold_details = []

for fold_number, (train_indices, val_indices) in enumerate(
    tscv.split(development),
    start=1,
):

    train_fold = development.iloc[train_indices]
    val_fold = development.iloc[val_indices]

    train_start = train_fold["event_time"].min()
    train_end = train_fold["event_time"].max()

    val_start = val_fold["event_time"].min()
    val_end = val_fold["event_time"].max()

    if train_end >= val_start:
        raise ValueError(
            f"Temporal leakage detected in fold {fold_number}"
        )

    fold_details.append({
        "fold": fold_number,
        "train_records": len(train_fold),
        "validation_records": len(val_fold),
        "train_start": str(train_start),
        "train_end": str(train_end),
        "validation_start": str(val_start),
        "validation_end": str(val_end),
        "train_start_year": int(
            train_fold["event_year"].min()
        ),
        "train_end_year": int(
            train_fold["event_year"].max()
        ),
        "validation_start_year": int(
            val_fold["event_year"].min()
        ),
        "validation_end_year": int(
            val_fold["event_year"].max()
        ),
    })

    print(f"\nFOLD {fold_number}")
    print("Training records:", len(train_fold))
    print("Validation records:", len(val_fold))
    print("Training period:", train_start, "to", train_end)
    print("Validation period:", val_start, "to", val_end)

# ---------------------------------------------------------
# 6. VALIDATE FINAL TEST SET
# ---------------------------------------------------------

print("\n[6] Validating final test isolation...")

assert (
    development["event_id"].isin(final_test["event_id"]).sum()
    == 0
)

assert (
    set(development["event_id"]).isdisjoint(
        set(final_test["event_id"])
    )
)

assert development["event_year"].max() == DEVELOPMENT_END_YEAR
assert final_test["event_year"].min() == FINAL_TEST_START_YEAR

assert (
    development["event_time"].max()
    < final_test["event_time"].min()
)

# ---------------------------------------------------------
# 7. CREATE MANIFEST
# ---------------------------------------------------------

print("\n[7] Creating split manifest...")

def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

manifest = {
    "dataset_version": "temporal_split_v1",
    "source_dataset": str(INPUT_PATH.relative_to(ROOT)),
    "development_file": str(DEVELOPMENT_PATH.relative_to(ROOT)),
    "final_test_file": str(FINAL_TEST_PATH.relative_to(ROOT)),
    "total_records": int(len(df)),
    "development": {
        "records": int(len(development)),
        "start_year": int(development["event_year"].min()),
        "end_year": int(development["event_year"].max()),
        "start_time": str(development["event_time"].min()),
        "end_time": str(development["event_time"].max()),
        "sha256": file_sha256(DEVELOPMENT_PATH),
    },
    "final_test": {
        "records": int(len(final_test)),
        "start_year": int(final_test["event_year"].min()),
        "end_year": int(final_test["event_year"].max()),
        "start_time": str(final_test["event_time"].min()),
        "end_time": str(final_test["event_time"].max()),
        "sha256": file_sha256(FINAL_TEST_PATH),
    },
    "cross_validation": {
        "method": "sklearn.model_selection.TimeSeriesSplit",
        "n_splits": N_SPLITS,
        "shuffle": False,
        "folds": fold_details,
    },
    "leakage_checks": {
        "event_ids_overlap": False,
        "development_before_final_test": True,
        "chronological_folds": True,
        "all_records_assigned": True,
    },
    "notes": [
        "Development data is used for training and model selection.",
        "Final test data is held out until final evaluation.",
        "Cross-validation uses chronological expanding windows.",
        "No random shuffling is performed.",
        "Preprocessing and imputation must be fitted inside each training fold.",
    ],
}

with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=4)

# ---------------------------------------------------------
# 8. FINAL SUMMARY
# ---------------------------------------------------------

print("\n" + "=" * 75)
print("TEMPORAL SPLITTING COMPLETED")
print("=" * 75)

print("Total records:", len(df))

print("\nDEVELOPMENT DATA")
print("Records:", len(development))
print(
    "Years:",
    development["event_year"].min(),
    "-",
    development["event_year"].max(),
)

print("\nFINAL TEST DATA")
print("Records:", len(final_test))
print(
    "Years:",
    final_test["event_year"].min(),
    "-",
    final_test["event_year"].max(),
)

print("\nCross-validation folds:", len(fold_details))

print("\nSaved files:")
print(DEVELOPMENT_PATH)
print(FINAL_TEST_PATH)
print(MANIFEST_PATH)

print("\nAll temporal validation checks passed.")

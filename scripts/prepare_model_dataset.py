
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = ROOT / "data" / "processed" / "usgs_with_quality.csv"

OUTPUT_DIR = ROOT / "data" / "processed" / "model_dataset"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "model_dataset.csv"
MANIFEST_PATH = OUTPUT_DIR / "feature_manifest.json"

print("=" * 75)
print("TREMONLENS ML - MODEL DATASET PREPARATION")
print("=" * 75)

# ---------------------------------------------------------
# 1. LOAD SOURCE DATA
# ---------------------------------------------------------

print("\n[1] Loading processed USGS dataset...")

df = pd.read_csv(INPUT_PATH, low_memory=False)

print("Original shape:", df.shape)

required_columns = [
    "event_id",
    "event_time",
    "latitude",
    "longitude",
    "depth_km",
    "magnitude",
    "mag_type",
    "net",
    "nst",
    "gap",
    "dmin",
    "rms",
    "depthError",
    "horizontalError",
    "magError",
    "magNst",
    "locationSource",
    "magSource",
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Required columns missing: {missing_columns}"
    )

# ---------------------------------------------------------
# 2. BASIC DATA VALIDATION
# ---------------------------------------------------------

print("\n[2] Validating source records...")

if df["event_id"].isna().any():
    raise ValueError("Missing event IDs found.")

if df["event_id"].duplicated().any():
    raise ValueError("Duplicate event IDs found.")

if df["depth_km"].isna().any():
    raise ValueError("Missing target depths found.")

if df["latitude"].isna().any() or df["longitude"].isna().any():
    raise ValueError("Missing geographic coordinates found.")

original_rows = len(df)

# ---------------------------------------------------------
# 3. CREATE EVENT YEAR
# ---------------------------------------------------------

print("\n[3] Creating event_year...")

df["event_time"] = pd.to_datetime(
    df["event_time"],
    utc=True,
    errors="coerce",
)

if df["event_time"].isna().any():
    raise ValueError("Invalid event timestamps found.")

df["event_year"] = df["event_time"].dt.year

# ---------------------------------------------------------
# 4. CREATE 3D GEOGRAPHIC FEATURES
# ---------------------------------------------------------

print("\n[4] Creating 3D geographic coordinates...")

latitude = np.radians(
    pd.to_numeric(df["latitude"], errors="raise")
)

longitude = np.radians(
    pd.to_numeric(df["longitude"], errors="raise")
)

if not df["latitude"].between(-90, 90).all():
    raise ValueError("Invalid latitude values found.")

if not df["longitude"].between(-180, 180).all():
    raise ValueError("Invalid longitude values found.")

df["geo_x"] = np.cos(latitude) * np.cos(longitude)
df["geo_y"] = np.cos(latitude) * np.sin(longitude)
df["geo_z"] = np.sin(latitude)

# ---------------------------------------------------------
# 5. CREATE CLEANED RMS FEATURE
# ---------------------------------------------------------

print("\n[5] Creating modelling RMS feature...")

df["rms_model"] = pd.to_numeric(
    df["rms"],
    errors="coerce",
)

negative_rms_count = int(
    (df["rms_model"] < 0).sum()
)

# The two -1 source values are retained in rms.
# Only the derived modelling feature treats them as missing.
df.loc[
    df["rms_model"] == -1,
    "rms_model"
] = np.nan

print("Negative RMS values in source:", negative_rms_count)
print(
    "Missing values in rms_model:",
    int(df["rms_model"].isna().sum())
)

# ---------------------------------------------------------
# 6. DEFINE TARGET AND FEATURE GROUPS
# ---------------------------------------------------------

target = "depth_km"

feature_groups = {
    "experiment_A_geography_magnitude": [
        "geo_x",
        "geo_y",
        "geo_z",
        "magnitude",
        "mag_type",
    ],

    "experiment_B_network_quality": [
        "nst",
        "gap",
        "dmin",
        "rms_model",
    ],

    "experiment_C_source_quality": [
        "horizontalError",
        "magError",
        "magNst",
        "locationSource",
        "magSource",
    ],

    "experiment_D_reporting_context": [
        "net",
        "event_year",
    ],
}

# Combined feature groups for later controlled experiments.
feature_groups["experiment_AB"] = (
    feature_groups["experiment_A_geography_magnitude"]
    + feature_groups["experiment_B_network_quality"]
)

feature_groups["experiment_ABC"] = (
    feature_groups["experiment_AB"]
    + feature_groups["experiment_C_source_quality"]
)

feature_groups["experiment_ABCD"] = (
    feature_groups["experiment_ABC"]
    + feature_groups["experiment_D_reporting_context"]
)

# Features retained in the source dataset but not included
# in the initial candidate feature groups.
preserved_not_initially_selected = [
    "latitude",
    "longitude",
    "rms",
    "depthError",
    "felt",
    "cdi",
    "mmi",
    "alert",
    "status",
    "tsunami",
    "sig",
    "place",
    "code",
    "ingested_at",
]

# ---------------------------------------------------------
# 7. VALIDATE FEATURE DEFINITIONS
# ---------------------------------------------------------

print("\n[6] Validating feature groups...")

for group_name, features in feature_groups.items():

    missing = [
        col for col in features
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{group_name} has missing columns: {missing}"
        )

    if target in features:
        raise ValueError(
            f"Target leakage detected in {group_name}"
        )

    if "event_id" in features:
        raise ValueError(
            f"Event ID must not be a model feature: {group_name}"
        )

    print(
        f"{group_name}: {len(features)} features"
    )

# ---------------------------------------------------------
# 8. SAVE MODEL DATASET
# ---------------------------------------------------------

print("\n[7] Saving prepared dataset...")

df.to_csv(
    OUTPUT_PATH,
    index=False,
)

# ---------------------------------------------------------
# 9. GENERATE MANIFEST
# ---------------------------------------------------------

print("\n[8] Generating feature manifest...")

sha256 = hashlib.sha256(
    OUTPUT_PATH.read_bytes()
).hexdigest()

manifest = {
    "dataset_name": "TremorLens ML Primary USGS Model Dataset",
    "dataset_version": "model_dataset_v1",
    "source": "USGS records from Project 1 Neon export, merged with quality fields",
    "input_file": str(
        INPUT_PATH.relative_to(ROOT)
    ),
    "output_file": str(
        OUTPUT_PATH.relative_to(ROOT)
    ),
    "target": target,
    "rows": int(len(df)),
    "columns": int(len(df.columns)),
    "unique_event_ids": int(df["event_id"].nunique()),
    "year_min": int(df["event_year"].min()),
    "year_max": int(df["event_year"].max()),
    "target_missing": int(df[target].isna().sum()),
    "negative_target_count": int((df[target] < 0).sum()),
    "zero_target_count": int((df[target] == 0).sum()),
    "original_rms_negative_count": negative_rms_count,
    "rms_model_missing": int(df["rms_model"].isna().sum()),
    "feature_groups": feature_groups,
    "preserved_not_initially_selected": (
        preserved_not_initially_selected
    ),
    "geographic_transformation": (
        "Latitude/longitude converted to 3D unit-sphere "
        "coordinates using geo_x, geo_y, geo_z."
    ),
    "preprocessing_notes": [
        "Original columns are preserved.",
        "Original RMS values are not modified.",
        "rms_model replaces source RMS value -1 with missing.",
        "No rows are removed.",
        "No target depth values are modified.",
        "Missing predictor values are retained for Pipeline imputation.",
        "depthError is excluded from initial feature groups "
        "to avoid using target uncertainty as a predictor.",
        "Feature groups are experimental candidates, not final selections.",
    ],
    "sha256": sha256,
}

with open(
    MANIFEST_PATH,
    "w",
    encoding="utf-8",
) as f:
    json.dump(
        manifest,
        f,
        indent=4,
    )

# ---------------------------------------------------------
# 10. FINAL VALIDATION
# ---------------------------------------------------------

print("\n[9] Final validation...")

saved = pd.read_csv(
    OUTPUT_PATH,
    low_memory=False,
)

assert len(saved) == original_rows
assert saved["event_id"].nunique() == original_rows
assert saved["depth_km"].notna().all()

assert saved["geo_x"].notna().all()
assert saved["geo_y"].notna().all()
assert saved["geo_z"].notna().all()

geo_norm = np.sqrt(
    saved["geo_x"] ** 2
    + saved["geo_y"] ** 2
    + saved["geo_z"] ** 2
)

assert np.allclose(geo_norm, 1.0, atol=1e-10)

assert (
    saved.loc[
        saved["rms"] == -1,
        "rms_model"
    ].isna().all()
)

print("\n" + "=" * 75)
print("MODEL DATASET PREPARATION COMPLETED")
print("=" * 75)

print("Rows:", len(saved))
print("Columns:", len(saved.columns))
print("Unique event IDs:", saved["event_id"].nunique())
print(
    "Year range:",
    saved["event_year"].min(),
    "-",
    saved["event_year"].max(),
)

print("Target missing:", saved[target].isna().sum())
print("Negative target:", (saved[target] < 0).sum())
print("Zero target:", (saved[target] == 0).sum())

print("\nFeature groups:")
for name, features in feature_groups.items():
    print(f"{name}: {len(features)}")

print("\nOutput files:")
print(OUTPUT_PATH)
print(MANIFEST_PATH)

print("\nSHA256:", sha256)

print("\nAll validations passed.")

import pandas as pd
from pathlib import Path

# --------------------------------------------------
# 1. Paths and settings
# --------------------------------------------------

INPUT_FILE = Path("data/processed/usgs_with_quality.csv")
OUTPUT_DIR = Path("data/processed/candidate_depth_analysis")

CANDIDATE_DEPTHS = [0, 5, 10, 30, 33, 35]

QUALITY_FEATURES = [
    "depthError",
    "horizontalError",
    "nst",
    "gap",
    "dmin",
    "rms"
]

# --------------------------------------------------
# 2. Load data
# --------------------------------------------------

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Dataset not found: {INPUT_FILE}")

df = pd.read_csv(INPUT_FILE)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("TRE​​MORLENS ML - CANDIDATE DEPTH QUALITY ANALYSIS")
print("=" * 65)

print("Total records:", len(df))
print("Total columns:", len(df.columns))

# --------------------------------------------------
# 3. Prepare numeric columns
# --------------------------------------------------

df["depth_km"] = pd.to_numeric(
    df["depth_km"], errors="coerce"
)

for feature in QUALITY_FEATURES:
    if feature in df.columns:
        df[feature] = pd.to_numeric(
            df[feature], errors="coerce"
        )

# --------------------------------------------------
# 4. Create depth groups
# --------------------------------------------------

df["depth_group"] = df["depth_km"].apply(
    lambda x: f"exact_{int(x)}_km"
    if pd.notna(x) and x in CANDIDATE_DEPTHS
    else "other_depths"
)

# Also create one combined candidate group
df["candidate_status"] = df["depth_km"].isin(
    CANDIDATE_DEPTHS
).map({
    True: "candidate_depths",
    False: "other_depths"
})

# --------------------------------------------------
# 5. Record counts
# --------------------------------------------------

print("\nCANDIDATE DEPTH RECORD COUNTS")
print("-" * 65)

counts = (
    df["depth_group"]
    .value_counts()
    .rename_axis("depth_group")
    .reset_index(name="records")
)

counts["percentage"] = (
    counts["records"] / len(df) * 100
).round(3)

print(counts.to_string(index=False))

counts.to_csv(
    OUTPUT_DIR / "depth_group_counts.csv",
    index=False
)

# --------------------------------------------------
# 6. Quality metrics by depth group
# --------------------------------------------------

available_features = [
    feature for feature in QUALITY_FEATURES
    if feature in df.columns
]

summary_rows = []

for group, group_df in df.groupby("depth_group"):

    row = {
        "depth_group": group,
        "records": len(group_df)
    }

    for feature in available_features:

        values = group_df[feature]

        row[f"{feature}_available"] = values.notna().sum()

        row[f"{feature}_missing_pct"] = round(
            values.isna().mean() * 100, 2
        )

        row[f"{feature}_mean"] = round(
            values.mean(), 4
        ) if values.notna().any() else None

        row[f"{feature}_median"] = round(
            values.median(), 4
        ) if values.notna().any() else None

    summary_rows.append(row)

summary = pd.DataFrame(summary_rows)

print("\nQUALITY METRICS BY DEPTH GROUP")
print("-" * 65)

print(summary.to_string(index=False))

summary.to_csv(
    OUTPUT_DIR / "quality_summary_by_depth.csv",
    index=False
)

# --------------------------------------------------
# 7. Combined candidate depths vs other depths
# --------------------------------------------------

comparison_rows = []

for group, group_df in df.groupby("candidate_status"):

    row = {
        "group": group,
        "records": len(group_df),
        "percentage": round(
            len(group_df) / len(df) * 100, 3
        )
    }

    for feature in available_features:

        values = group_df[feature]

        row[f"{feature}_available"] = values.notna().sum()

        row[f"{feature}_missing_pct"] = round(
            values.isna().mean() * 100, 2
        )

        row[f"{feature}_mean"] = round(
            values.mean(), 4
        ) if values.notna().any() else None

        row[f"{feature}_median"] = round(
            values.median(), 4
        ) if values.notna().any() else None

    comparison_rows.append(row)

comparison = pd.DataFrame(comparison_rows)

print("\nALL CANDIDATE DEPTHS VS OTHER DEPTHS")
print("-" * 65)

print(comparison.to_string(index=False))

comparison.to_csv(
    OUTPUT_DIR / "candidate_vs_other_quality.csv",
    index=False
)

# --------------------------------------------------
# 8. Save individual candidate-depth records
# --------------------------------------------------

candidate_records = df[
    df["depth_km"].isin(CANDIDATE_DEPTHS)
].copy()

candidate_records.to_csv(
    OUTPUT_DIR / "candidate_depth_records.csv",
    index=False
)

# --------------------------------------------------
# 9. Final report
# --------------------------------------------------

print("\n" + "=" * 65)
print("ANALYSIS COMPLETED")
print("=" * 65)

print("Output folder:", OUTPUT_DIR)

print("\nGenerated files:")
for file in sorted(OUTPUT_DIR.glob("*.csv")):
    print("-", file.name)

print("\nNo records were deleted or modified in the source dataset.")

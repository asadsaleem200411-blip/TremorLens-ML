
import pandas as pd
from pathlib import Path

INPUT = Path(
    "data/processed/catalogue_matching/matched_events.csv"
)

OUTPUT_DIR = Path(
    "data/processed/catalogue_matching/depth_analysis"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)

candidate_depths = [0, 5, 10, 30, 33, 35]

df["usgs_depth_km"] = pd.to_numeric(
    df["usgs_depth_km"], errors="coerce"
)
df["emsc_depth_km"] = pd.to_numeric(
    df["emsc_depth_km"], errors="coerce"
)

df = df.dropna(
    subset=["usgs_depth_km", "emsc_depth_km"]
).copy()

# Calculate depth agreement before creating filtered copies
df["absolute_difference"] = (
    df["usgs_depth_km"] - df["emsc_depth_km"]
).abs()

df["depth_agreement"] = (
    df["absolute_difference"] <= 0.01
)

# --------------------------------------------------
# 1. USGS candidate depth -> EMSC reported depths
# --------------------------------------------------

print("=" * 65)
print("CANDIDATE DEPTH CROSS-CATALOGUE INVESTIGATION")
print("=" * 65)

usgs_candidate = df[
    df["usgs_depth_km"].isin(candidate_depths)
].copy()

print("\nUSGS CANDIDATE DEPTH COUNTS")
print(
    usgs_candidate["usgs_depth_km"]
    .value_counts()
    .sort_index()
)

print("\nEMSC DEPTH DISTRIBUTION FOR EACH USGS CANDIDATE")

usgs_to_emsc = (
    usgs_candidate
    .groupby(["usgs_depth_km", "emsc_depth_km"])
    .size()
    .reset_index(name="records")
)

for depth in candidate_depths:
    subset = usgs_to_emsc[
        usgs_to_emsc["usgs_depth_km"] == depth
    ].sort_values("records", ascending=False)

    print(f"\nUSGS DEPTH = {depth} km")
    print(subset.head(15).to_string(index=False))

usgs_to_emsc.to_csv(
    OUTPUT_DIR / "usgs_candidate_to_emsc_depths.csv",
    index=False
)

# --------------------------------------------------
# 2. EMSC candidate depth -> USGS reported depths
# --------------------------------------------------

emsc_candidate = df[
    df["emsc_depth_km"].isin(candidate_depths)
].copy()

emsc_to_usgs = (
    emsc_candidate
    .groupby(["emsc_depth_km", "usgs_depth_km"])
    .size()
    .reset_index(name="records")
)

print("\n\nEMSC CANDIDATE DEPTH COUNTS")
print(
    emsc_candidate["emsc_depth_km"]
    .value_counts()
    .sort_index()
)

for depth in candidate_depths:
    subset = emsc_to_usgs[
        emsc_to_usgs["emsc_depth_km"] == depth
    ].sort_values("records", ascending=False)

    print(f"\nEMSC DEPTH = {depth} km")
    print(subset.head(15).to_string(index=False))

emsc_to_usgs.to_csv(
    OUTPUT_DIR / "emsc_candidate_to_usgs_depths.csv",
    index=False
)

# --------------------------------------------------
# 3. Agreement and disagreement for each USGS depth
# --------------------------------------------------

df["absolute_difference"] = (
    df["usgs_depth_km"] - df["emsc_depth_km"]
).abs()

df["depth_agreement"] = (
    df["absolute_difference"] <= 0.01
)

summary = (
    usgs_candidate
    .groupby("usgs_depth_km")
    .agg(
        matched_events=("emsc_depth_km", "size"),
        identical_depths=("depth_agreement", "sum"),
        median_absolute_difference=(
            "absolute_difference", "median"
        ),
        mean_absolute_difference=(
            "absolute_difference", "mean"
        )
    )
    .reset_index()
)

summary["agreement_percentage"] = (
    summary["identical_depths"]
    / summary["matched_events"] * 100
).round(2)

summary["different_depths"] = (
    summary["matched_events"]
    - summary["identical_depths"]
)

print("\n\nUSGS CANDIDATE DEPTH AGREEMENT SUMMARY")
print(summary.round(3).to_string(index=False))

summary.to_csv(
    OUTPUT_DIR / "candidate_depth_agreement_summary.csv",
    index=False
)

print("\nAnalysis files saved in:", OUTPUT_DIR)


import pandas as pd
import numpy as np
from pathlib import Path

INPUT = Path("data/processed/catalogue_matching/matched_events.csv")
OUTPUT_DIR = Path("data/processed/catalogue_matching/depth_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)

# Keep records with valid depths in both catalogues
df["usgs_depth_km"] = pd.to_numeric(df["usgs_depth_km"], errors="coerce")
df["emsc_depth_km"] = pd.to_numeric(df["emsc_depth_km"], errors="coerce")

valid = df.dropna(subset=["usgs_depth_km", "emsc_depth_km"]).copy()

valid["depth_difference"] = (
    valid["usgs_depth_km"] - valid["emsc_depth_km"]
)
valid["absolute_depth_difference"] = (
    valid["depth_difference"].abs()
)

valid["same_depth"] = np.isclose(
    valid["usgs_depth_km"],
    valid["emsc_depth_km"],
    atol=0.01
)

candidate_depths = [0, 5, 10, 30, 33, 35]

valid["usgs_candidate"] = valid["usgs_depth_km"].isin(candidate_depths)
valid["emsc_candidate"] = valid["emsc_depth_km"].isin(candidate_depths)

print("=" * 65)
print("USGS - EMSC MATCHED DEPTH ANALYSIS")
print("=" * 65)

print("\nRECORD COUNTS")
print("Matched pairs:", len(df))
print("Valid depth pairs:", len(valid))
print("Missing depth in either catalogue:", len(df) - len(valid))

print("\nDEPTH AGREEMENT")
print("Identical depths (tolerance 0.01 km):", valid["same_depth"].sum())
print("Different depths:", (~valid["same_depth"]).sum())
print(
    "Agreement percentage:",
    round(valid["same_depth"].mean() * 100, 2)
)

print("\nABSOLUTE DEPTH DIFFERENCE")
print(valid["absolute_depth_difference"].describe().round(3))

print("\nDEPTH DIFFERENCE BY CATALOGUE")
print(
    "Mean signed difference (USGS - EMSC):",
    round(valid["depth_difference"].mean(), 3), "km"
)
print(
    "Median signed difference:",
    round(valid["depth_difference"].median(), 3), "km"
)

print("\nCANDIDATE DEPTH COMPARISON")
print("USGS candidate-depth records:", valid["usgs_candidate"].sum())
print("EMSC candidate-depth records:", valid["emsc_candidate"].sum())

print("\nCANDIDATE / NON-CANDIDATE CROSS-TAB")
print(
    pd.crosstab(
        valid["usgs_candidate"],
        valid["emsc_candidate"],
        rownames=["USGS candidate"],
        colnames=["EMSC candidate"]
    )
)

print("\nMOST COMMON USGS-EMSC DEPTH PAIRS")
pair_counts = (
    valid.groupby(["usgs_depth_km", "emsc_depth_km"])
    .size()
    .reset_index(name="records")
    .sort_values("records", ascending=False)
)

print(pair_counts.head(20).to_string(index=False))

# Save detailed results
valid.to_csv(
    OUTPUT_DIR / "matched_depth_comparison.csv",
    index=False
)

pair_counts.to_csv(
    OUTPUT_DIR / "depth_pair_counts.csv",
    index=False
)

summary = pd.DataFrame([{
    "matched_pairs": len(df),
    "valid_depth_pairs": len(valid),
    "identical_depths": int(valid["same_depth"].sum()),
    "different_depths": int((~valid["same_depth"]).sum()),
    "agreement_percentage": round(valid["same_depth"].mean() * 100, 2),
    "mean_absolute_difference_km": round(
        valid["absolute_depth_difference"].mean(), 3
    ),
    "median_absolute_difference_km": round(
        valid["absolute_depth_difference"].median(), 3
    )
}])

summary.to_csv(OUTPUT_DIR / "depth_agreement_summary.csv", index=False)

print("\nSaved analysis files in:", OUTPUT_DIR)

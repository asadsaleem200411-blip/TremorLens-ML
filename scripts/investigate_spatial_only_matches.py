
from pathlib import Path
import pandas as pd

# ============================================================
# TREMORLENS ML - SPATIAL-ONLY MATCH INVESTIGATION
# Compare old and new USGS-EMSC event pairs.
# Depth is used only for comparison, never for match selection.
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

BASE = ROOT / "data" / "processed" / "catalogue_matching"

OLD_FILE = BASE / "matched_events.csv"

NEW_FILE = (
    BASE / "spatial_matching"
    / "mutual_spatial_matches.csv"
)

CANDIDATES_FILE = (
    BASE / "spatial_matching"
    / "all_spatial_candidate_pairs.csv"
)

OUTPUT_FILE = (
    BASE / "spatial_matching"
    / "spatial_only_matches_review.csv"
)

# ------------------------------------------------------------
# 1. Load source files
# ------------------------------------------------------------

print("=" * 75)
print("SPATIAL-ONLY MATCH VALIDATION")
print("=" * 75)

print("Diagnostic analysis only.")
print("No model training will be performed.")
print("Final temporal test will NOT be accessed.")

for path in [OLD_FILE, NEW_FILE, CANDIDATES_FILE]:
    if not path.exists():
        raise FileNotFoundError(path)

old = pd.read_csv(OLD_FILE)
new = pd.read_csv(NEW_FILE)
candidates = pd.read_csv(CANDIDATES_FILE)

print("\nOld matched records:", len(old))
print("New spatial matches:", len(new))
print("Candidate pairs:", len(candidates))

# ------------------------------------------------------------
# 2. Validate required columns
# ------------------------------------------------------------

pair_columns = ["usgs_event_id", "emsc_event_id"]

required_new = pair_columns + [
    "time_difference_seconds",
    "geographic_distance_km",
    "magnitude_difference",
    "usgs_depth_km",
    "emsc_depth_km",
]

for name, df, required in [
    ("Old matches", old, pair_columns),
    ("New matches", new, required_new),
    ("Candidates", candidates, pair_columns),
]:
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(
            f"{name} is missing columns: {missing}"
        )

# ------------------------------------------------------------
# 3. Normalize event IDs
# ------------------------------------------------------------

for df in [old, new, candidates]:
    if df[pair_columns].isna().any().any():
        raise ValueError("Missing event IDs found.")

    for column in pair_columns:
        df[column] = df[column].astype(str).str.strip()

# Check duplicate pairs
if old.duplicated(pair_columns).any():
    raise ValueError("Duplicate pairs found in old matches.")

if new.duplicated(pair_columns).any():
    raise ValueError("Duplicate pairs found in new matches.")

# ------------------------------------------------------------
# 4. Identify new-only matched pairs
# ------------------------------------------------------------

old_pairs = set(
    zip(old["usgs_event_id"], old["emsc_event_id"])
)

new_pairs = set(
    zip(new["usgs_event_id"], new["emsc_event_id"])
)

new_only = new_pairs - old_pairs

pair_keys = list(
    zip(new["usgs_event_id"], new["emsc_event_id"])
)

review = new.loc[
    pd.Series(pair_keys, index=new.index).isin(new_only)
].copy()

print("\nNew spatial-only matches:", len(review))

# ------------------------------------------------------------
# 5. Count competing candidates
# ------------------------------------------------------------

usgs_counts = candidates.groupby(
    "usgs_event_id"
).size()

emsc_counts = candidates.groupby(
    "emsc_event_id"
).size()

review["usgs_candidate_count"] = (
    review["usgs_event_id"].map(usgs_counts).fillna(0).astype(int)
)

review["emsc_candidate_count"] = (
    review["emsc_event_id"].map(emsc_counts).fillna(0).astype(int)
)

review["usgs_has_multiple_candidates"] = (
    review["usgs_candidate_count"] > 1
)

review["emsc_has_multiple_candidates"] = (
    review["emsc_candidate_count"] > 1
)

# ------------------------------------------------------------
# 6. Compare earthquake depths
# ------------------------------------------------------------

for column in [
    "time_difference_seconds",
    "geographic_distance_km",
    "magnitude_difference",
    "usgs_depth_km",
    "emsc_depth_km",
]:
    review[column] = pd.to_numeric(
        review[column], errors="coerce"
    )

review["absolute_depth_difference"] = (
    review["usgs_depth_km"] - review["emsc_depth_km"]
).abs()

# ------------------------------------------------------------
# 7. Matching quality summary
# ------------------------------------------------------------

print("\nMATCH QUALITY SUMMARY")

metrics = [
    "time_difference_seconds",
    "geographic_distance_km",
    "magnitude_difference",
    "absolute_depth_difference",
]

if review.empty:
    print("No new-only matches found.")
else:
    print(
        review[metrics]
        .describe()
        .round(3)
        .to_string()
    )

# ------------------------------------------------------------
# 8. Candidate ambiguity
# ------------------------------------------------------------

print("\nCANDIDATE AMBIGUITY")

print(
    "USGS events with multiple candidates:",
    int(review["usgs_has_multiple_candidates"].sum())
)

print(
    "EMSC events with multiple candidates:",
    int(review["emsc_has_multiple_candidates"].sum())
)

# ------------------------------------------------------------
# 9. Depth agreement
# ------------------------------------------------------------

print("\nDEPTH AGREEMENT")

valid_depths = review["absolute_depth_difference"].dropna()

print(
    "Identical depths (difference <= 0.01 km):",
    int((valid_depths <= 0.01).sum())
)

print(
    "Different depths (difference > 0.01 km):",
    int((valid_depths > 0.01).sum())
)

print(
    "Missing depth comparisons:",
    int(review["absolute_depth_difference"].isna().sum())
)

# ------------------------------------------------------------
# 10. Display selected new-only matches
# ------------------------------------------------------------

print("\nTOP 15 NEW-ONLY MATCHES")

display_columns = [
    "usgs_event_id",
    "emsc_event_id",
    "time_difference_seconds",
    "geographic_distance_km",
    "magnitude_difference",
    "usgs_depth_km",
    "emsc_depth_km",
    "absolute_depth_difference",
    "usgs_candidate_count",
    "emsc_candidate_count",
]

if not review.empty:
    print(
        review[display_columns]
        .sort_values("geographic_distance_km")
        .head(15)
        .to_string(index=False)
    )

# ------------------------------------------------------------
# 11. Save review
# ------------------------------------------------------------

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

review.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nSaved:", OUTPUT_FILE)

# ------------------------------------------------------------
# 12. Completion
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("SPATIAL-ONLY MATCH INVESTIGATION COMPLETED")
print("=" * 75)

print("New-only matches:", len(review))
print("Final temporal test accessed: NO")
print("Models trained: NO")
print("Original datasets modified: NO")

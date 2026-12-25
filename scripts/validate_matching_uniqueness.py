
import pandas as pd
from pathlib import Path

BASE = Path("data/processed/catalogue_matching")
RAW = Path("data/raw")

MATCHED_FILE = BASE / "matched_events.csv"
CANDIDATE_FILE = BASE / "candidate_pairs_for_review.csv"
NON_MUTUAL_FILE = BASE / "non_mutual_candidates.csv"

USGS_FILE = RAW / "usgs_events.csv"
EMSC_FILE = RAW / "emsc_events.csv"

OUTPUT = BASE / "validation"
OUTPUT.mkdir(parents=True, exist_ok=True)


def check_duplicates(df, column):
    if column not in df.columns:
        print(f"{column}: column not found")
        return 0

    count = int(df[column].duplicated().sum())
    print(f"Duplicate {column}: {count}")

    return count


print("=" * 70)
print("USGS - EMSC MATCHING UNIQUENESS VALIDATION")
print("=" * 70)

# --------------------------------------------------
# 1. Load datasets
# --------------------------------------------------

matched = pd.read_csv(MATCHED_FILE)
usgs = pd.read_csv(USGS_FILE, usecols=["event_id"])
emsc = pd.read_csv(EMSC_FILE, usecols=["event_id"])

print("\nDATASET SIZES")
print("Confirmed matched pairs:", len(matched))
print("Original USGS events:", len(usgs))
print("Original EMSC events:", len(emsc))

# --------------------------------------------------
# 2. Check required columns
# --------------------------------------------------

required = [
    "usgs_event_id",
    "emsc_event_id",
    "usgs_index",
    "emsc_index",
    "is_mutual_nearest"
]

missing_columns = [
    col for col in required
    if col not in matched.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# --------------------------------------------------
# 3. Check duplicate event IDs and indexes
# --------------------------------------------------

print("\n" + "=" * 70)
print("DUPLICATE CHECKS")
print("=" * 70)

duplicate_counts = {}

for col in [
    "usgs_event_id",
    "emsc_event_id",
    "usgs_index",
    "emsc_index"
]:
    duplicate_counts[col] = check_duplicates(matched, col)

# Check duplicate event pairs
pair_duplicates = matched.duplicated(
    subset=["usgs_event_id", "emsc_event_id"]
).sum()

print("Duplicate USGS-EMSC pairs:", int(pair_duplicates))

# Save duplicate records for investigation
for col in ["usgs_event_id", "emsc_event_id"]:
    duplicates = matched[
        matched[col].duplicated(keep=False)
    ].sort_values(col)

    if not duplicates.empty:
        duplicates.to_csv(
            OUTPUT / f"duplicate_{col}.csv",
            index=False
        )

# --------------------------------------------------
# 4. Verify mutual-nearest status
# --------------------------------------------------

print("\n" + "=" * 70)
print("MUTUAL-NEAREST VALIDATION")
print("=" * 70)

mutual = (
    matched["is_mutual_nearest"]
    .astype(str)
    .str.lower()
    .isin(["true", "1"])
)

print("Mutual-nearest records:", int(mutual.sum()))
print("Non-mutual records in matched file:", int((~mutual).sum()))

# --------------------------------------------------
# 5. Check source catalogue membership
# --------------------------------------------------

print("\n" + "=" * 70)
print("SOURCE CATALOGUE MEMBERSHIP")
print("=" * 70)

usgs_ids = set(usgs["event_id"].dropna())
emsc_ids = set(emsc["event_id"].dropna())

usgs_missing = ~matched["usgs_event_id"].isin(usgs_ids)
emsc_missing = ~matched["emsc_event_id"].isin(emsc_ids)

print("Matched USGS IDs absent from raw USGS:", int(usgs_missing.sum()))
print("Matched EMSC IDs absent from raw EMSC:", int(emsc_missing.sum()))

if usgs_missing.any():
    matched.loc[usgs_missing].to_csv(
        OUTPUT / "missing_usgs_source_ids.csv",
        index=False
    )

if emsc_missing.any():
    matched.loc[emsc_missing].to_csv(
        OUTPUT / "missing_emsc_source_ids.csv",
        index=False
    )

# --------------------------------------------------
# 6. Matching difference statistics
# --------------------------------------------------

print("\n" + "=" * 70)
print("MATCHING DIFFERENCE CHECK")
print("=" * 70)

for col in [
    "time_difference_seconds",
    "latitude_difference",
    "longitude_difference",
    "magnitude_difference"
]:
    if col in matched.columns:
        matched[col] = pd.to_numeric(
            matched[col], errors="coerce"
        )

        print(f"\n{col}")
        print(matched[col].describe().round(4))

# --------------------------------------------------
# 7. Inspect review files
# --------------------------------------------------

print("\n" + "=" * 70)
print("REVIEW FILE COUNTS")
print("=" * 70)

for path in [CANDIDATE_FILE, NON_MUTUAL_FILE]:
    if path.exists():
        review = pd.read_csv(path)
        print(f"{path.name}: {len(review)} records")

        if {
            "usgs_event_id", "emsc_event_id"
        }.issubset(review.columns):
            print(
                "  Duplicate pairs:",
                int(review.duplicated(
                    subset=["usgs_event_id", "emsc_event_id"]
                ).sum())
            )
    else:
        print(f"{path.name}: file not found")

# --------------------------------------------------
# 8. Save validation summary
# --------------------------------------------------

summary = pd.DataFrame([{
    "matched_pairs": len(matched),
    "duplicate_usgs_ids": duplicate_counts["usgs_event_id"],
    "duplicate_emsc_ids": duplicate_counts["emsc_event_id"],
    "duplicate_usgs_indexes": duplicate_counts["usgs_index"],
    "duplicate_emsc_indexes": duplicate_counts["emsc_index"],
    "duplicate_pairs": int(pair_duplicates),
    "mutual_nearest_records": int(mutual.sum()),
    "non_mutual_records": int((~mutual).sum()),
    "missing_usgs_source_ids": int(usgs_missing.sum()),
    "missing_emsc_source_ids": int(emsc_missing.sum())
}])

summary.to_csv(
    OUTPUT / "uniqueness_validation_summary.csv",
    index=False
)

print("\n" + "=" * 70)
print("VALIDATION SUMMARY SAVED")
print("=" * 70)
print(summary.to_string(index=False))

print("\nOutput folder:", OUTPUT)
print("\nUniqueness validation completed.")

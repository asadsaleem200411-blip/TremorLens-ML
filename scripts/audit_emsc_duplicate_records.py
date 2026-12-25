
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

path = ROOT / "data" / "raw" / "emsc_events.csv"
output_dir = ROOT / "data" / "processed" / "catalogue_matching"

# Create output directory if it does not exist
output_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(path)

# Fields used to identify records with identical event metadata
signature = [
    "event_time",
    "latitude",
    "longitude",
    "depth_km",
    "magnitude",
    "mag_type",
    "place",
    "auth",
    "source_catalog",
    "last_update",
]

# Find records with identical selected metadata
duplicate_mask = df.duplicated(subset=signature, keep=False)
duplicates = df[duplicate_mask].copy()

print("=" * 75)
print("EMSC EXACT-METADATA DUPLICATE AUDIT")
print("=" * 75)

print("Total EMSC records:", len(df))
print("Records belonging to duplicate groups:", len(duplicates))

if duplicates.empty:
    print("No exact metadata duplicates found.")

else:
    groups = (
        duplicates.groupby(signature, dropna=False)
        .agg(
            record_count=("event_id", "size"),
            event_ids=("event_id", lambda x: ", ".join(x.astype(str)))
        )
        .reset_index()
        .sort_values("record_count", ascending=False)
    )

    print("Duplicate groups:", len(groups))
    print("\nTop 20 duplicate groups:")
    print(groups.head(20).to_string(index=False))

    duplicates.to_csv(
        output_dir / "emsc_exact_duplicates.csv",
        index=False
    )

    groups.to_csv(
        output_dir / "emsc_duplicate_groups.csv",
        index=False
    )

    print("\nSaved duplicate audit files:")
    print("emsc_exact_duplicates.csv")
    print("emsc_duplicate_groups.csv")


# Check repeated event timestamps separately
time_counts = df["event_time"].value_counts()

print("\n" + "=" * 75)
print("REPEATED EVENT TIMESTAMPS")
print("=" * 75)

print(
    "Distinct timestamps with multiple records:",
    (time_counts > 1).sum()
)

print(
    "Records at repeated timestamps:",
    time_counts[time_counts > 1].sum()
)

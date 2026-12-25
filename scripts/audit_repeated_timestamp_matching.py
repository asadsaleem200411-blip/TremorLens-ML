
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

raw_path = ROOT / "data" / "raw" / "emsc_events.csv"

matching_dir = (
    ROOT / "data" / "processed" / "catalogue_matching" / "spatial_matching"
)

candidate_path = matching_dir / "all_spatial_candidate_pairs.csv"
matched_path = matching_dir / "mutual_spatial_matches.csv"

output_dir = ROOT / "data" / "processed" / "catalogue_matching"
output_dir.mkdir(parents=True, exist_ok=True)

# Load datasets
raw = pd.read_csv(raw_path)
candidates = pd.read_csv(candidate_path)
matched = pd.read_csv(matched_path)

# Convert timestamps to UTC
raw["event_time"] = pd.to_datetime(
    raw["event_time"], utc=True
)

# Identify repeated timestamps
counts = raw["event_time"].value_counts()
repeated_times = counts[counts > 1].index

repeated = raw[
    raw["event_time"].isin(repeated_times)
].copy()

# Identify EMSC records in matching datasets
candidate_ids = set(candidates["emsc_event_id"].astype(str))
matched_ids = set(matched["emsc_event_id"].astype(str))

repeated["in_spatial_candidates"] = (
    repeated["event_id"].astype(str).isin(candidate_ids)
)

repeated["in_mutual_matches"] = (
    repeated["event_id"].astype(str).isin(matched_ids)
)

# Check matching consistency
missing_candidate_ids = matched_ids - candidate_ids

print("=" * 75)
print("REPEATED TIMESTAMP MATCHING AUDIT")
print("=" * 75)

print("Distinct repeated timestamps:", len(repeated_times))
print("Repeated timestamp records:", len(repeated))

print(
    "In spatial candidate dataset:",
    repeated["in_spatial_candidates"].sum()
)

print(
    "In mutual spatial matches:",
    repeated["in_mutual_matches"].sum()
)

print(
    "Mutual match IDs absent from candidates:",
    len(missing_candidate_ids)
)

print("\nDETAILS")

print(
    repeated[
        [
            "event_id",
            "event_time",
            "latitude",
            "longitude",
            "depth_km",
            "magnitude",
            "auth",
            "in_spatial_candidates",
            "in_mutual_matches",
        ]
    ]
    .sort_values(["event_time", "event_id"])
    .to_string(index=False)
)

# Save audit results
output = output_dir / "repeated_timestamp_matching_audit.csv"

repeated.to_csv(output, index=False)

print("\nSaved:", output)
print("\nAudit completed.")

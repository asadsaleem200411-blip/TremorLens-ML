
import pandas as pd

old = pd.read_csv(
    "data/processed/catalogue_matching/matched_events.csv"
)

pairs = pd.read_csv(
    "data/processed/catalogue_matching/spatial_matching/all_spatial_candidate_pairs.csv"
)

new = pd.read_csv(
    "data/processed/catalogue_matching/spatial_matching/mutual_spatial_matches.csv"
)

old_set = set(zip(
    old["usgs_event_id"].astype(str),
    old["emsc_event_id"].astype(str)
))

new_set = set(zip(
    new["usgs_event_id"].astype(str),
    new["emsc_event_id"].astype(str)
))

old_only = old_set - new_set

print("ORIGINAL-ONLY PAIRS AND THEIR SPATIAL ALTERNATIVES")
print("=" * 90)

print("Original-only pairs:", len(old_only))
print("Spatial candidate rows:", len(pairs))

columns = [
    "usgs_event_id",
    "emsc_event_id",
    "time_difference_seconds",
    "geographic_distance_km",
    "magnitude_difference"
]

columns = [c for c in columns if c in pairs.columns]

for uid, eid in sorted(old_only):

    print("\n" + "-" * 90)
    print(f"Original pair: {uid} <-> {eid}")

    candidates = pairs[
        (pairs["usgs_event_id"].astype(str) == uid) |
        (pairs["emsc_event_id"].astype(str) == eid)
    ]

    if candidates.empty:
        print("No spatial candidate found.")
    else:
        print(
            candidates[columns]
            .sort_values("time_difference_seconds")
            .to_string(index=False)
        )

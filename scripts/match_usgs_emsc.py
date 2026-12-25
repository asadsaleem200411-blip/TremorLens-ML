
import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

USGS_FILE = Path("data/raw/usgs_events.csv")
EMSC_FILE = Path("data/raw/emsc_events.csv")

OUTPUT_DIR = Path("data/processed/catalogue_matching")

TIME_TOLERANCE = "60s"
LAT_TOLERANCE = 0.10
LON_TOLERANCE = 0.10

# ============================================================
# 1. LOAD DATA
# ============================================================

print("=" * 70)
print("USGS - EMSC MUTUAL NEAREST EVENT MATCHING")
print("=" * 70)

columns = [
    "event_id",
    "event_time",
    "latitude",
    "longitude",
    "magnitude",
    "depth_km"
]

usgs = pd.read_csv(USGS_FILE, usecols=columns)
emsc = pd.read_csv(EMSC_FILE, usecols=columns)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("\nUSGS records:", len(usgs))
print("EMSC records:", len(emsc))

# ============================================================
# 2. PREPARE DATA
# ============================================================

def prepare(df, prefix):

    df = df.copy().reset_index(drop=True)

    df["event_time"] = pd.to_datetime(
        df["event_time"],
        utc=True,
        errors="coerce"
    )

    for col in ["latitude", "longitude", "magnitude"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df[f"{prefix}_index"] = df.index

    df = df.rename(columns={
        "event_id": f"{prefix}_event_id",
        "event_time": f"{prefix}_time",
        "latitude": f"{prefix}_lat",
        "longitude": f"{prefix}_lon",
        "magnitude": f"{prefix}_mag",
        "depth_km": f"{prefix}_depth_km"
    })

    valid = (
        df[f"{prefix}_time"].notna()
        & df[f"{prefix}_lat"].between(-90, 90)
        & df[f"{prefix}_lon"].between(-180, 180)
    )

    return df, df.loc[valid].copy()

usgs_all, usgs_valid = prepare(usgs, "usgs")
emsc_all, emsc_valid = prepare(emsc, "emsc")

print("\nVALID RECORDS")
print("USGS:", len(usgs_valid))
print("EMSC:", len(emsc_valid))

# ============================================================
# 3. USGS -> NEAREST EMSC
# ============================================================

forward = pd.merge_asof(
    usgs_valid.sort_values("usgs_time"),
    emsc_valid.sort_values("emsc_time"),
    left_on="usgs_time",
    right_on="emsc_time",
    tolerance=pd.Timedelta(TIME_TOLERANCE),
    direction="nearest"
)

# ============================================================
# 4. EMSC -> NEAREST USGS
# ============================================================

reverse = pd.merge_asof(
    emsc_valid.sort_values("emsc_time"),
    usgs_valid.sort_values("usgs_time"),
    left_on="emsc_time",
    right_on="usgs_time",
    tolerance=pd.Timedelta(TIME_TOLERANCE),
    direction="nearest"
)

# Each EMSC record's nearest USGS record.
reverse_map = reverse.set_index(
    "emsc_index"
)["usgs_index"]

forward["reverse_nearest_usgs_index"] = (
    forward["emsc_index"].map(reverse_map)
)

# ============================================================
# 5. CALCULATE DIFFERENCES
# ============================================================

forward["time_difference_seconds"] = (
    forward["usgs_time"] - forward["emsc_time"]
).dt.total_seconds().abs()

forward["latitude_difference"] = (
    forward["usgs_lat"] - forward["emsc_lat"]
).abs()

forward["longitude_difference"] = np.abs(
    (
        forward["usgs_lon"] - forward["emsc_lon"] + 180
    ) % 360 - 180
)

forward["magnitude_difference"] = (
    forward["usgs_mag"] - forward["emsc_mag"]
).abs()

# ============================================================
# 6. FILTER SPATIAL CANDIDATES
# ============================================================

has_time_candidate = forward["emsc_index"].notna()

spatial_match = (
    (forward["latitude_difference"] <= LAT_TOLERANCE)
    & (forward["longitude_difference"] <= LON_TOLERANCE)
)

candidates = forward.loc[
    has_time_candidate & spatial_match
].copy()

# ============================================================
# 7. MUTUAL NEAREST MATCHES
# ============================================================

candidates["is_mutual_nearest"] = (
    candidates["usgs_index"]
    == candidates["reverse_nearest_usgs_index"]
)

matched = candidates.loc[
    candidates["is_mutual_nearest"]
].copy()

review = candidates.loc[
    ~candidates["is_mutual_nearest"]
].copy()

# ============================================================
# 8. UNMATCHED RECORDS
# ============================================================

matched_usgs = set(matched["usgs_index"].astype(int))
matched_emsc = set(matched["emsc_index"].astype(int))

candidate_usgs = set(candidates["usgs_index"].astype(int))
candidate_emsc = set(candidates["emsc_index"].astype(int))

unmatched_usgs = usgs_all.loc[
    ~usgs_all["usgs_index"].isin(candidate_usgs)
].copy()

unmatched_emsc = emsc_all.loc[
    ~emsc_all["emsc_index"].isin(candidate_emsc)
].copy()

# ============================================================
# 9. SAVE OUTPUTS
# ============================================================

matched.to_csv(
    OUTPUT_DIR / "matched_events.csv",
    index=False
)

candidates.to_csv(
    OUTPUT_DIR / "candidate_pairs_for_review.csv",
    index=False
)

review.to_csv(
    OUTPUT_DIR / "non_mutual_candidates.csv",
    index=False
)

unmatched_usgs.to_csv(
    OUTPUT_DIR / "unmatched_usgs_events.csv",
    index=False
)

unmatched_emsc.to_csv(
    OUTPUT_DIR / "unmatched_emsc_events.csv",
    index=False
)

# ============================================================
# 10. SUMMARY
# ============================================================

summary = pd.DataFrame([
    {
        "catalogue": "USGS",
        "total": len(usgs_all),
        "valid": len(usgs_valid),
        "confirmed_matches": len(matched_usgs),
        "potential_candidates": len(candidate_usgs),
        "unmatched": len(unmatched_usgs)
    },
    {
        "catalogue": "EMSC",
        "total": len(emsc_all),
        "valid": len(emsc_valid),
        "confirmed_matches": len(matched_emsc),
        "potential_candidates": len(candidate_emsc),
        "unmatched": len(unmatched_emsc)
    }
])

summary.to_csv(
    OUTPUT_DIR / "matching_summary.csv",
    index=False
)

print("\n" + "=" * 70)
print("MATCHING RESULTS")
print("=" * 70)

print(summary.to_string(index=False))

print("\nPAIR STATISTICS")
print("-" * 70)
print("Potential spatial candidates:", len(candidates))
print("Mutual nearest matches:", len(matched))
print("Non-mutual candidates for review:", len(review))

if len(matched):

    print("\nMATCH QUALITY")
    print("-" * 70)

    print(
        "Median time difference:",
        round(matched["time_difference_seconds"].median(), 3),
        "seconds"
    )

    print(
        "Median latitude difference:",
        round(matched["latitude_difference"].median(), 5)
    )

    print(
        "Median longitude difference:",
        round(matched["longitude_difference"].median(), 5)
    )

    print(
        "Median magnitude difference:",
        round(matched["magnitude_difference"].median(), 3)
    )

print("\nOUTPUT:", OUTPUT_DIR)
print("\nSource datasets were not modified.")
print("=" * 70)

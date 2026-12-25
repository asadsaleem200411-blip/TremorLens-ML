
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = Path(
    "data/processed/catalogue_matching/non_mutual_candidates.csv"
)

OUTPUT_DIR = Path(
    "data/processed/catalogue_matching/validation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EARTH_RADIUS_KM = 6371.0088


# ============================================================
# HAVERSINE DISTANCE
# ============================================================

def haversine_distance(lat1, lon1, lat2, lon2):
    """Calculate great-circle distance between two coordinates."""

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1

    a = (
        np.sin(delta_lat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2)
        * np.sin(delta_lon / 2) ** 2
    )

    a = np.clip(a, 0, 1)

    return (
        2 * EARTH_RADIUS_KM
        * np.arcsin(np.sqrt(a))
    )


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("NON-MUTUAL CANDIDATE ANALYSIS")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)

print("\nINPUT DATA")
print("Candidate pairs:", len(df))


# ============================================================
# CALCULATE ADDITIONAL METRICS
# ============================================================

df["geographic_distance_km"] = haversine_distance(
    df["usgs_lat"],
    df["usgs_lon"],
    df["emsc_lat"],
    df["emsc_lon"]
)

df["reverse_index_difference"] = (
    df["reverse_nearest_usgs_index"] - df["usgs_index"]
).abs()

df["depth_difference_km"] = (
    df["usgs_depth_km"] - df["emsc_depth_km"]
).abs()

df["depths_identical"] = (
    df["depth_difference_km"] <= 0.01
)

df["magnitudes_identical"] = (
    df["magnitude_difference"] <= 0.01
)


# ============================================================
# BASIC STATISTICS
# ============================================================

print("\n" + "=" * 70)
print("TIME DIFFERENCE")
print("=" * 70)

print(
    df["time_difference_seconds"].describe().round(3)
)

print("\n" + "=" * 70)
print("GEOGRAPHIC DISTANCE")
print("=" * 70)

print(
    df["geographic_distance_km"].describe().round(3)
)

print("\n" + "=" * 70)
print("MAGNITUDE DIFFERENCE")
print("=" * 70)

print(
    df["magnitude_difference"].describe().round(3)
)

print("\n" + "=" * 70)
print("DEPTH DIFFERENCE")
print("=" * 70)

print(
    df["depth_difference_km"].describe().round(3)
)


# ============================================================
# MUTUAL-NEAREST COMPETITION
# ============================================================

print("\n" + "=" * 70)
print("REVERSE NEAREST INDEX ANALYSIS")
print("=" * 70)

print(
    "Same USGS index:",
    (df["reverse_index_difference"] == 0).sum()
)

print(
    "Index difference of 1:",
    (df["reverse_index_difference"] == 1).sum()
)

print(
    "Index difference greater than 1:",
    (df["reverse_index_difference"] > 1).sum()
)

print("\nIndex difference distribution:")

print(
    df["reverse_index_difference"]
    .value_counts()
    .sort_index()
    .to_string()
)


# ============================================================
# TOLERANCE ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("CANDIDATE TOLERANCE ANALYSIS")
print("=" * 70)

for time_limit in [5, 10, 30, 60]:
    count = (
        df["time_difference_seconds"] <= time_limit
    ).sum()

    print(
        f"Time <= {time_limit:2} seconds: "
        f"{count:4} ({count / len(df) * 100:.2f}%)"
    )

print()

for distance_limit in [2, 5, 10, 15]:
    count = (
        df["geographic_distance_km"] <= distance_limit
    ).sum()

    print(
        f"Distance <= {distance_limit:2} km: "
        f"{count:4} ({count / len(df) * 100:.2f}%)"
    )

print("\nCombined conditions:")

for time_limit in [5, 10, 30, 60]:
    for distance_limit in [5, 10, 15]:

        mask = (
            (df["time_difference_seconds"] <= time_limit)
            & (df["geographic_distance_km"] <= distance_limit)
        )

        count = mask.sum()

        print(
            f"Time <= {time_limit:2}s AND "
            f"distance <= {distance_limit:2}km: "
            f"{count:4} ({count / len(df) * 100:.2f}%)"
        )


# ============================================================
# DEPTH AGREEMENT
# ============================================================

print("\n" + "=" * 70)
print("DEPTH AGREEMENT")
print("=" * 70)

print(
    "Identical depths (within 0.01 km):",
    df["depths_identical"].sum()
)

print(
    "Different depths:",
    (~df["depths_identical"]).sum()
)

print(
    "Depth agreement percentage:",
    round(df["depths_identical"].mean() * 100, 2),
    "%"
)


# ============================================================
# CANDIDATE REVIEW CATEGORIES
# ============================================================

df["review_category"] = "Other candidates"

df.loc[
    (df["time_difference_seconds"] <= 10)
    & (df["geographic_distance_km"] <= 5),
    "review_category"
] = "Close time and location"

df.loc[
    (df["time_difference_seconds"] <= 10)
    & (df["geographic_distance_km"] > 5),
    "review_category"
] = "Close time, farther location"

df.loc[
    (df["time_difference_seconds"] > 10)
    & (df["geographic_distance_km"] <= 5),
    "review_category"
] = "Farther time, close location"


print("\n" + "=" * 70)
print("REVIEW CATEGORY SUMMARY")
print("=" * 70)

print(
    df["review_category"]
    .value_counts()
    .to_string()
)


# ============================================================
# SAVE OUTPUTS
# ============================================================

output_file = OUTPUT_DIR / "non_mutual_candidates_analyzed.csv"

df.to_csv(output_file, index=False)

summary = pd.DataFrame({
    "metric": [
        "total_candidates",
        "median_time_difference_seconds",
        "median_geographic_distance_km",
        "median_magnitude_difference",
        "median_depth_difference_km",
        "identical_depth_pairs",
        "same_reverse_nearest_index",
        "index_difference_one",
        "index_difference_greater_than_one"
    ],
    "value": [
        len(df),
        df["time_difference_seconds"].median(),
        df["geographic_distance_km"].median(),
        df["magnitude_difference"].median(),
        df["depth_difference_km"].median(),
        df["depths_identical"].sum(),
        (df["reverse_index_difference"] == 0).sum(),
        (df["reverse_index_difference"] == 1).sum(),
        (df["reverse_index_difference"] > 1).sum()
    ]
})

summary.to_csv(
    OUTPUT_DIR / "non_mutual_candidate_summary.csv",
    index=False
)

category_summary = (
    df.groupby("review_category")
    .agg(
        candidate_count=("usgs_event_id", "count"),
        median_time_seconds=("time_difference_seconds", "median"),
        median_distance_km=("geographic_distance_km", "median"),
        median_magnitude_difference=("magnitude_difference", "median"),
        median_depth_difference_km=("depth_difference_km", "median")
    )
    .reset_index()
)

category_summary.to_csv(
    OUTPUT_DIR / "non_mutual_candidate_categories.csv",
    index=False
)


print("\n" + "=" * 70)
print("ANALYSIS SAVED")
print("=" * 70)

print("Analyzed candidates:", output_file)
print("Summary:", OUTPUT_DIR / "non_mutual_candidate_summary.csv")
print("Categories:", OUTPUT_DIR / "non_mutual_candidate_categories.csv")

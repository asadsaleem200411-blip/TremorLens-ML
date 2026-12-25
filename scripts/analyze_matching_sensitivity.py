
import pandas as pd
import numpy as np
from pathlib import Path

INPUT = Path(
    "data/processed/catalogue_matching/matched_events.csv"
)

OUTPUT_DIR = Path(
    "data/processed/catalogue_matching/validation"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)

# Convert relevant columns to numeric
numeric_columns = [
    "time_difference_seconds",
    "usgs_lat",
    "usgs_lon",
    "emsc_lat",
    "emsc_lon",
    "magnitude_difference"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(
    subset=[
        "time_difference_seconds",
        "usgs_lat",
        "usgs_lon",
        "emsc_lat",
        "emsc_lon"
    ]
).copy()

# --------------------------------------------------
# Calculate Haversine geographic distance
# --------------------------------------------------

def haversine_km(lat1, lon1, lat2, lon2):
    earth_radius_km = 6371.0088

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1

    a = (
        np.sin(delta_lat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(delta_lon / 2) ** 2
    )

    a = np.clip(a, 0, 1)

    return (
        2
        * earth_radius_km
        * np.arcsin(np.sqrt(a))
    )


df["geographic_distance_km"] = haversine_km(
    df["usgs_lat"].to_numpy(),
    df["usgs_lon"].to_numpy(),
    df["emsc_lat"].to_numpy(),
    df["emsc_lon"].to_numpy()
)

# --------------------------------------------------
# Overall matching quality distribution
# --------------------------------------------------

print("=" * 70)
print("MATCHING TOLERANCE SENSITIVITY ANALYSIS")
print("=" * 70)

print("\nBASE DATASET")
print("Valid matched pairs:", len(df))

print("\nTIME DIFFERENCE (SECONDS)")
print(df["time_difference_seconds"].describe().round(3))

print("\nGEOGRAPHIC DISTANCE (KM)")
print(df["geographic_distance_km"].describe().round(3))

# --------------------------------------------------
# Single-dimension sensitivity
# --------------------------------------------------

time_limits = [1, 5, 10, 30, 60]
distance_limits = [2, 5, 10, 15]

print("\n" + "=" * 70)
print("TIME-ONLY SENSITIVITY")
print("=" * 70)

time_results = []

for limit in time_limits:
    count = int(
        (df["time_difference_seconds"] <= limit).sum()
    )

    percentage = count / len(df) * 100

    time_results.append({
        "time_limit_seconds": limit,
        "matched_pairs": count,
        "percentage_of_base": round(percentage, 2)
    })

    print(
        f"Time <= {limit:>2} seconds: "
        f"{count:>6} pairs ({percentage:.2f}%)"
    )

print("\n" + "=" * 70)
print("DISTANCE-ONLY SENSITIVITY")
print("=" * 70)

distance_results = []

for limit in distance_limits:
    count = int(
        (df["geographic_distance_km"] <= limit).sum()
    )

    percentage = count / len(df) * 100

    distance_results.append({
        "distance_limit_km": limit,
        "matched_pairs": count,
        "percentage_of_base": round(percentage, 2)
    })

    print(
        f"Distance <= {limit:>2} km: "
        f"{count:>6} pairs ({percentage:.2f}%)"
    )

# --------------------------------------------------
# Combined sensitivity grid
# --------------------------------------------------

print("\n" + "=" * 70)
print("COMBINED TIME + DISTANCE SENSITIVITY")
print("=" * 70)

combined_results = []

for time_limit in time_limits:
    for distance_limit in distance_limits:

        mask = (
            (df["time_difference_seconds"] <= time_limit)
            & (df["geographic_distance_km"] <= distance_limit)
        )

        count = int(mask.sum())
        percentage = count / len(df) * 100

        combined_results.append({
            "time_limit_seconds": time_limit,
            "distance_limit_km": distance_limit,
            "matched_pairs": count,
            "percentage_of_base": round(percentage, 2)
        })

        print(
            f"Time <= {time_limit:>2}s AND "
            f"distance <= {distance_limit:>2}km: "
            f"{count:>6} ({percentage:.2f}%)"
        )

# --------------------------------------------------
# Save outputs
# --------------------------------------------------

pd.DataFrame(time_results).to_csv(
    OUTPUT_DIR / "time_sensitivity.csv",
    index=False
)

pd.DataFrame(distance_results).to_csv(
    OUTPUT_DIR / "distance_sensitivity.csv",
    index=False
)

pd.DataFrame(combined_results).to_csv(
    OUTPUT_DIR / "combined_sensitivity.csv",
    index=False
)

df.to_csv(
    OUTPUT_DIR / "matched_pairs_with_geographic_distance.csv",
    index=False
)

print("\n" + "=" * 70)
print("SENSITIVITY ANALYSIS SAVED")
print("=" * 70)

print("Output folder:", OUTPUT_DIR)

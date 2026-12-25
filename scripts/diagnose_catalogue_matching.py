
import pandas as pd
import numpy as np
from pathlib import Path

USGS_FILE = Path("data/raw/usgs_events.csv")
EMSC_FILE = Path("data/raw/emsc_events.csv")

OUTPUT_DIR = Path("data/processed/catalogue_matching")

print("=" * 70)
print("USGS - EMSC MATCHING DIAGNOSTIC")
print("=" * 70)

# 1. Load only required columns
usgs = pd.read_csv(
    USGS_FILE,
    usecols=[
        "event_id", "event_time",
        "latitude", "longitude", "magnitude"
    ]
)

emsc = pd.read_csv(
    EMSC_FILE,
    usecols=[
        "event_id", "event_time",
        "latitude", "longitude", "magnitude"
    ]
)

# 2. Standardize fields
for df in [usgs, emsc]:
    df["event_time"] = pd.to_datetime(
        df["event_time"], utc=True, errors="coerce"
    )

    for col in ["latitude", "longitude", "magnitude"]:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

usgs = usgs.dropna(
    subset=["event_time", "latitude", "longitude"]
).copy()

emsc = emsc.dropna(
    subset=["event_time", "latitude", "longitude"]
).copy()

# 3. Rename fields for comparison
usgs = usgs.rename(columns={
    "event_id": "usgs_event_id",
    "event_time": "usgs_time",
    "latitude": "usgs_lat",
    "longitude": "usgs_lon",
    "magnitude": "usgs_mag"
})

emsc = emsc.rename(columns={
    "event_id": "emsc_event_id",
    "event_time": "emsc_time",
    "latitude": "emsc_lat",
    "longitude": "emsc_lon",
    "magnitude": "emsc_mag"
})

# 4. Find nearest EMSC event by time only.
# This is a diagnostic, NOT confirmed event matching.
usgs = usgs.sort_values("usgs_time")
emsc = emsc.sort_values("emsc_time")

nearest = pd.merge_asof(
    usgs,
    emsc,
    left_on="usgs_time",
    right_on="emsc_time",
    direction="nearest",
    tolerance=pd.Timedelta(hours=1)
)

# 5. Calculate differences
nearest["time_diff_seconds"] = (
    nearest["usgs_time"] - nearest["emsc_time"]
).dt.total_seconds().abs()

nearest["latitude_diff"] = (
    nearest["usgs_lat"] - nearest["emsc_lat"]
).abs()

nearest["longitude_diff"] = np.abs(
    (
        nearest["usgs_lon"] - nearest["emsc_lon"] + 180
    ) % 360 - 180
)

nearest["magnitude_diff"] = (
    nearest["usgs_mag"] - nearest["emsc_mag"]
).abs()

# 6. Print nearest-time statistics
print("\nNEAREST-TIME PAIR STATISTICS")
print("-" * 70)

valid = nearest.dropna(subset=["time_diff_seconds"])

print("USGS records with an EMSC event within 1 hour:", len(valid))
print("No event within 1 hour:", len(nearest) - len(valid))

if len(valid) > 0:

    print("\nTime difference distribution (seconds):")
    print(
        valid["time_diff_seconds"].describe(
            percentiles=[0.25, 0.50, 0.75, 0.90, 0.95]
        ).round(3)
    )

    print("\nNearest-time pairs within time windows:")

    for seconds in [60, 300, 600, 1800, 3600]:
        subset = valid[
            valid["time_diff_seconds"] <= seconds
        ]

        print(
            f"{seconds:>5} seconds:",
            len(subset)
        )

    # 7. Check spatial similarity among nearest-time pairs
    print("\nTIME + LOCATION COMPARISON")
    print("-" * 70)

    for seconds in [60, 300, 600, 1800, 3600]:

        subset = valid[
            valid["time_diff_seconds"] <= seconds
        ]

        spatial = subset[
            (subset["latitude_diff"] <= 0.10)
            & (subset["longitude_diff"] <= 0.10)
        ]

        print(
            f"Within {seconds:>5} sec AND 0.10 degrees:",
            len(spatial)
        )

    print("\nMedian differences among nearest-time pairs:")
    print(
        valid[
            [
                "time_diff_seconds",
                "latitude_diff",
                "longitude_diff",
                "magnitude_diff"
            ]
        ].median().round(5)
    )

    # 8. Save diagnostic sample
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    valid.sort_values(
        "time_diff_seconds"
    ).head(1000).to_csv(
        OUTPUT_DIR / "nearest_time_diagnostic_sample.csv",
        index=False
    )

    print(
        "\nSaved nearest_time_diagnostic_sample.csv"
    )

else:
    print("No nearest-time pairs found within one hour.")

print("\nDiagnostic only: no events have been confirmed as matches.")
print("=" * 70)

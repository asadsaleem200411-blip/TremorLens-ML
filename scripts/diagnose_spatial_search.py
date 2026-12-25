
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

USGS_FILE = ROOT / "data" / "raw" / "usgs_events.csv"
EMSC_FILE = ROOT / "data" / "raw" / "emsc_events.csv"


# ============================================================
# MATCHING PARAMETERS
# ============================================================

TIME_TOLERANCE_SECONDS = 60

LAT_TOLERANCE = 0.10
LON_TOLERANCE = 0.10

SAMPLE_SIZE = 10


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 65)
print("TREMORLENS ML - SPATIALLY CONSTRAINED SEARCH DIAGNOSTIC")
print("=" * 65)

if not USGS_FILE.exists():
    raise FileNotFoundError(
        f"USGS catalogue not found: {USGS_FILE}"
    )

if not EMSC_FILE.exists():
    raise FileNotFoundError(
        f"EMSC catalogue not found: {EMSC_FILE}"
    )

print("\nLoading catalogues...")

usgs = pd.read_csv(USGS_FILE)
emsc = pd.read_csv(EMSC_FILE)

print("USGS records loaded:", len(usgs))
print("EMSC records loaded:", len(emsc))


# ============================================================
# REQUIRED COLUMN VALIDATION
# ============================================================

required_columns = {
    "event_id",
    "event_time",
    "latitude",
    "longitude"
}

for name, df in [
    ("USGS", usgs),
    ("EMSC", emsc)
]:

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"{name} catalogue is missing columns: "
            f"{sorted(missing)}"
        )

    if df["event_id"].isna().any():
        raise ValueError(
            f"{name} catalogue contains missing event IDs."
        )


# ============================================================
# DATA PREPARATION
# ============================================================

print("\nPreparing catalogue data...")

for df in [usgs, emsc]:

    df["event_time"] = pd.to_datetime(
        df["event_time"],
        utc=True,
        errors="coerce"
    )

    for col in ["latitude", "longitude"]:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )


# ============================================================
# INVALID RECORD VALIDATION
# ============================================================

def validate_coordinates(df, catalogue_name):

    invalid_geo = (
        df["latitude"].isna()
        | df["longitude"].isna()
        | ~df["latitude"].between(-90, 90)
        | ~df["longitude"].between(-180, 180)
    )

    invalid_time = df["event_time"].isna()

    invalid = invalid_geo | invalid_time

    print(
        f"\n{catalogue_name} invalid records:"
    )

    print(
        "Invalid timestamps:",
        int(invalid_time.sum())
    )

    print(
        "Invalid coordinates:",
        int(invalid_geo.sum())
    )

    print(
        "Total invalid records:",
        int(invalid.sum())
    )

    return df.loc[~invalid].copy()


usgs = validate_coordinates(
    usgs,
    "USGS"
)

emsc = validate_coordinates(
    emsc,
    "EMSC"
)


# ============================================================
# SORT USGS TIMESTAMPS
# ============================================================

usgs = (
    usgs.sort_values("event_time")
    .reset_index(drop=True)
)

emsc = (
    emsc.reset_index(drop=True)
)


# ============================================================
# TIMESTAMP CONVERSION
# Explicit nanosecond resolution
# ============================================================

usgs_time_ns = (
    usgs["event_time"]
    .dt.as_unit("ns")
    .astype("int64")
    .to_numpy()
)

emsc_time_ns = (
    emsc["event_time"]
    .dt.as_unit("ns")
    .astype("int64")
    .to_numpy()
)

tolerance_ns = (
    TIME_TOLERANCE_SECONDS
    * 1_000_000_000
)


# ============================================================
# SEARCH INITIALIZATION
# ============================================================

time_candidates_total = 0

spatial_candidates_total = 0

events_with_time_candidates = 0

events_with_spatial_candidates = 0

sample_results = []

spatial_candidate_counts = []


# ============================================================
# SPATIALLY CONSTRAINED SEARCH
# ============================================================

print("\nSearching time-window candidates...")

for i, row in emsc.iterrows():

    timestamp = emsc_time_ns[i]

    left = np.searchsorted(
        usgs_time_ns,
        timestamp - tolerance_ns,
        side="left"
    )

    right = np.searchsorted(
        usgs_time_ns,
        timestamp + tolerance_ns,
        side="right"
    )

    positions = np.arange(
        left,
        right
    )

    if len(positions) == 0:
        continue

    events_with_time_candidates += 1

    time_candidates_total += len(positions)

    possible = usgs.iloc[positions]

    # --------------------------------------------------------
    # LATITUDE DIFFERENCE
    # --------------------------------------------------------

    lat_diff = np.abs(
        possible["latitude"].to_numpy()
        - row["latitude"]
    )

    # --------------------------------------------------------
    # DATELINE-AWARE LONGITUDE DIFFERENCE
    # --------------------------------------------------------

    lon_diff = np.abs(
        (
            possible["longitude"].to_numpy()
            - row["longitude"]
            + 180
        ) % 360 - 180
    )

    # --------------------------------------------------------
    # SPATIAL FILTERING
    # --------------------------------------------------------

    mask = (
        (lat_diff <= LAT_TOLERANCE)
        & (lon_diff <= LON_TOLERANCE)
    )

    valid = possible.loc[mask]

    candidate_count = len(valid)

    spatial_candidates_total += candidate_count

    spatial_candidate_counts.append(
        candidate_count
    )

    if candidate_count > 0:

        events_with_spatial_candidates += 1

    # --------------------------------------------------------
    # SAVE FIRST 10 DIAGNOSTIC EXAMPLES
    # --------------------------------------------------------

    if len(sample_results) < SAMPLE_SIZE:

        sample_results.append({

            "emsc_event_id": row["event_id"],

            "time_candidates": len(positions),

            "spatial_candidates": candidate_count,

            "minimum_lat_difference": float(
                lat_diff.min()
            ),

            "minimum_lon_difference": float(
                lon_diff.min()
            )
        })


# ============================================================
# CATALOGUE AND SEARCH RESULTS
# ============================================================

print("\n" + "=" * 65)
print("SPATIAL SEARCH DIAGNOSTIC RESULTS")
print("=" * 65)

print("\nCATALOGUE COUNTS")

print(
    "Valid USGS records:",
    len(usgs)
)

print(
    "Valid EMSC records:",
    len(emsc)
)

print(
    "USGS timestamps sorted:",
    pd.Series(
        usgs_time_ns
    ).is_monotonic_increasing
)


# ============================================================
# TIME-WINDOW RESULTS
# ============================================================

print("\nTIME-WINDOW RESULTS")

print(
    "Time tolerance:",
    TIME_TOLERANCE_SECONDS,
    "seconds"
)

print(
    "Events with time candidates:",
    events_with_time_candidates
)

print(
    "Total time-window candidate pairs:",
    time_candidates_total
)


# ============================================================
# SPATIAL RESULTS
# ============================================================

print("\nSPATIAL RESULTS")

print(
    "Latitude tolerance:",
    LAT_TOLERANCE,
    "degrees"
)

print(
    "Longitude tolerance:",
    LON_TOLERANCE,
    "degrees"
)

print(
    "Events with spatial candidates:",
    events_with_spatial_candidates
)

print(
    "Total spatial candidate pairs:",
    spatial_candidates_total
)


# ============================================================
# SAMPLE RESULTS
# ============================================================

print("\nFIRST 10 DIAGNOSTIC EXAMPLES")

if sample_results:

    sample_df = pd.DataFrame(
        sample_results
    )

    print(
        sample_df.to_string(
            index=False
        )
    )

else:

    print(
        "No diagnostic candidates found."
    )


# ============================================================
# CANDIDATE MULTIPLICITY ANALYSIS
# ============================================================

print("\n" + "=" * 65)
print("CANDIDATE MULTIPLICITY ANALYSIS")
print("=" * 65)

counts = np.array(
    spatial_candidate_counts,
    dtype=int
)

print(
    "EMSC events with time candidates:",
    len(counts)
)

print(
    "EMSC events with zero spatial candidates:",
    int(np.sum(counts == 0))
)

print(
    "EMSC events with one spatial candidate:",
    int(np.sum(counts == 1))
)

print(
    "EMSC events with multiple spatial candidates:",
    int(np.sum(counts > 1))
)

print(
    "EMSC events with spatial candidates:",
    events_with_spatial_candidates
)

print(
    "Maximum spatial candidates for one EMSC event:",
    int(counts.max()) if len(counts) else 0
)

print(
    "Sum of candidate counts:",
    int(counts.sum())
)


# ============================================================
# FINAL CHECKS
# ============================================================

print("\n" + "=" * 65)
print("FINAL DIAGNOSTIC CHECKS")
print("=" * 65)

print(
    "USGS timestamps sorted:",
    pd.Series(
        usgs_time_ns
    ).is_monotonic_increasing
)

print(
    "Spatial candidate count consistent:",
    int(counts.sum()) == spatial_candidates_total
)

print(
    "Spatial candidate events consistent:",
    int(np.sum(counts > 0)) == events_with_spatial_candidates
)

print(
    "Final test dataset accessed: False"
)

print(
    "Model trained: False"
)

print("\nDIAGNOSTIC COMPLETED")
print("=" * 65)

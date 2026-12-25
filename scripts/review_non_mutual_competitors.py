
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. PROJECT PATHS AND SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

USGS_FILE = ROOT / "data" / "raw" / "usgs_events.csv"

REVIEW_FILE = (
    ROOT
    / "data"
    / "processed"
    / "catalogue_matching"
    / "non_mutual_candidates.csv"
)

OUTPUT_DIR = (
    ROOT
    / "data"
    / "processed"
    / "catalogue_matching"
    / "validation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TIME_TOLERANCE_SECONDS = 60

LAT_TOLERANCE = 0.10
LON_TOLERANCE = 0.10

EARTH_RADIUS_KM = 6371.0088


# ============================================================
# 2. HAVERSINE DISTANCE
# ============================================================

def haversine_km(lat1, lon1, lat2, lon2):

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)

    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    a = np.clip(a, 0, 1)

    return (
        2
        * EARTH_RADIUS_KM
        * np.arcsin(np.sqrt(a))
    )


# ============================================================
# 3. COMPARE ONE USGS CANDIDATE AGAINST ONE EMSC EVENT
# ============================================================

def calculate_candidate(usgs, emsc, label):

    usgs_time = pd.to_datetime(
        usgs["event_time"],
        utc=True,
        errors="coerce"
    )

    emsc_time = pd.to_datetime(
        emsc["event_time"],
        utc=True,
        errors="coerce"
    )

    time_difference = abs(
        (usgs_time - emsc_time).total_seconds()
    )

    usgs_lat = float(usgs["latitude"])
    usgs_lon = float(usgs["longitude"])

    emsc_lat = float(emsc["latitude"])
    emsc_lon = float(emsc["longitude"])

    latitude_difference = abs(
        usgs_lat - emsc_lat
    )

    longitude_difference = abs(
        (
            usgs_lon - emsc_lon + 180
        ) % 360 - 180
    )

    geographic_distance = haversine_km(
        usgs_lat,
        usgs_lon,
        emsc_lat,
        emsc_lon
    )

    # Magnitude difference

    usgs_mag = usgs["magnitude"]
    emsc_mag = emsc["magnitude"]

    if pd.notna(usgs_mag) and pd.notna(emsc_mag):

        magnitude_difference = abs(
            float(usgs_mag) - float(emsc_mag)
        )

    else:
        magnitude_difference = np.nan

    # Depth difference

    usgs_depth = usgs["depth_km"]
    emsc_depth = emsc["depth_km"]

    if pd.notna(usgs_depth) and pd.notna(emsc_depth):

        depth_difference = abs(
            float(usgs_depth) - float(emsc_depth)
        )

    else:
        depth_difference = np.nan

    return {

        f"{label}_usgs_event_id": usgs["event_id"],

        f"{label}_usgs_index": int(
            usgs["usgs_index"]
        ),

        f"{label}_time_difference_seconds": time_difference,

        f"{label}_latitude_difference": latitude_difference,

        f"{label}_longitude_difference": longitude_difference,

        f"{label}_distance_km": geographic_distance,

        f"{label}_magnitude_difference": magnitude_difference,

        f"{label}_depth_difference_km": depth_difference,

        f"{label}_within_time_tolerance": (
            time_difference <= TIME_TOLERANCE_SECONDS
        ),

        f"{label}_within_spatial_tolerance": (
            latitude_difference <= LAT_TOLERANCE
            and longitude_difference <= LON_TOLERANCE
        )
    }


# ============================================================
# 4. COMPARE FORWARD AND REVERSE CANDIDATES
# ============================================================

def compare_candidate(row, competitor):

    forward_usgs = {

        "event_id": row["usgs_event_id"],

        "usgs_index": row["usgs_index"],

        "event_time": row["usgs_time"],

        "latitude": row["usgs_lat"],

        "longitude": row["usgs_lon"],

        "magnitude": row["usgs_mag"],

        "depth_km": row["usgs_depth_km"]
    }

    reverse_usgs = {

        "event_id": competitor["event_id"],

        "usgs_index": int(
            row["reverse_nearest_usgs_index"]
        ),

        "event_time": competitor["event_time"],

        "latitude": competitor["latitude"],

        "longitude": competitor["longitude"],

        "magnitude": competitor["magnitude"],

        "depth_km": competitor["depth_km"]
    }

    emsc = {

        "event_time": row["emsc_time"],

        "latitude": row["emsc_lat"],

        "longitude": row["emsc_lon"],

        "magnitude": row["emsc_mag"],

        "depth_km": row["emsc_depth_km"]
    }

    forward_result = calculate_candidate(
        forward_usgs,
        emsc,
        "forward"
    )

    reverse_result = calculate_candidate(
        reverse_usgs,
        emsc,
        "reverse"
    )

    result = {

        "emsc_event_id": row["emsc_event_id"],

        "emsc_index": int(row["emsc_index"]),

        "reverse_nearest_usgs_index": int(
            row["reverse_nearest_usgs_index"]
        )
    }

    result.update(forward_result)
    result.update(reverse_result)

    # Same USGS event?

    result["same_usgs_event"] = (
        forward_usgs["event_id"]
        == reverse_usgs["event_id"]
    )

    # Which candidate is closer in time?

    forward_time = result[
        "forward_time_difference_seconds"
    ]

    reverse_time = result[
        "reverse_time_difference_seconds"
    ]

    if forward_time < reverse_time:

        result["closer_in_time"] = "forward"

    elif reverse_time < forward_time:

        result["closer_in_time"] = "reverse"

    else:

        result["closer_in_time"] = "equal"

    # Which candidate is closer geographically?

    forward_distance = result[
        "forward_distance_km"
    ]

    reverse_distance = result[
        "reverse_distance_km"
    ]

    if forward_distance < reverse_distance:

        result["closer_in_space"] = "forward"

    elif reverse_distance < forward_distance:

        result["closer_in_space"] = "reverse"

    else:

        result["closer_in_space"] = "equal"

    return result


# ============================================================
# 5. MAIN FUNCTION
# ============================================================

def main():

    print("=" * 65)
    print("NON-MUTUAL COMPETING MATCH REVIEW")
    print("=" * 65)

    # Load USGS data

    usgs = pd.read_csv(USGS_FILE)

    # Load non-mutual candidates

    review = pd.read_csv(REVIEW_FILE)

    print("\nINPUT DATA")

    print("USGS records:", len(usgs))

    print("Non-mutual candidates:", len(review))

    # Convert data types

    usgs["event_time"] = pd.to_datetime(
        usgs["event_time"],
        utc=True,
        errors="coerce"
    )

    for col in [
        "latitude",
        "longitude",
        "magnitude",
        "depth_km"
    ]:

        usgs[col] = pd.to_numeric(
            usgs[col],
            errors="coerce"
        )

    # Preserve original CSV row positions

    usgs = usgs.reset_index(drop=True)

    usgs["usgs_index"] = usgs.index

    # Validate required columns

    required_review_columns = [

        "usgs_event_id",
        "usgs_time",
        "usgs_lat",
        "usgs_lon",
        "usgs_mag",
        "usgs_depth_km",
        "usgs_index",

        "emsc_event_id",
        "emsc_time",
        "emsc_lat",
        "emsc_lon",
        "emsc_mag",
        "emsc_depth_km",
        "emsc_index",

        "reverse_nearest_usgs_index"
    ]

    missing_columns = [
        col
        for col in required_review_columns
        if col not in review.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing columns in review file: {missing_columns}"
        )

    # Process candidates

    results = []

    skipped = 0

    print("\nPROCESSING CANDIDATES...")

    for _, row in review.iterrows():

        reverse_index = row[
            "reverse_nearest_usgs_index"
        ]

        if pd.isna(reverse_index):

            skipped += 1
            continue

        reverse_index = int(reverse_index)

        if not 0 <= reverse_index < len(usgs):

            raise IndexError(
                f"Invalid USGS index: {reverse_index}"
            )

        # Retrieve competing USGS record

        competitor = usgs.iloc[
            reverse_index
        ]

        result = compare_candidate(
            row,
            competitor
        )

        results.append(result)

    output = pd.DataFrame(results)

    # ========================================================
    # 6. SAVE RESULTS
    # ========================================================

    output_file = (
        OUTPUT_DIR
        / "non_mutual_competing_match_review.csv"
    )

    output.to_csv(
        output_file,
        index=False
    )

    # ========================================================
    # 7. SUMMARY
    # ========================================================

    print("\n" + "=" * 65)
    print("REVIEW SUMMARY")
    print("=" * 65)

    print("Total review candidates:", len(review))

    print("Successfully reviewed:", len(output))

    print("Skipped:", skipped)

    print("\nSame USGS event:")

    print(
        output["same_usgs_event"].value_counts()
    )

    print("\nCloser in time:")

    print(
        output["closer_in_time"].value_counts()
    )

    print("\nCloser in geographic distance:")

    print(
        output["closer_in_space"].value_counts()
    )

    print("\nForward candidate within spatial tolerance:")

    print(
        output["forward_within_spatial_tolerance"]
        .value_counts()
    )

    print("\nReverse candidate within spatial tolerance:")

    print(
        output["reverse_within_spatial_tolerance"]
        .value_counts()
    )

    print("\nSample results:")

    print(
        output.head(10).to_string(index=False)
    )

    print("\nOUTPUT FILE")

    print(output_file)

    print("\nReview completed.")


# ============================================================
# 8. EXECUTION
# ============================================================

if __name__ == "__main__":

    main()


from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

USGS_FILE = ROOT / "data/raw/usgs_events.csv"
EMSC_FILE = ROOT / "data/raw/emsc_events.csv"

OUTPUT_DIR = (
    ROOT
    / "data/processed/catalogue_matching/spatial_matching"
)


# ============================================================
# MATCHING PARAMETERS
# ============================================================

TIME_TOLERANCE_SECONDS = 60

LAT_TOLERANCE = 0.10
LON_TOLERANCE = 0.10

EARTH_RADIUS_KM = 6371.0088

REQUIRED_COLUMNS = [
    "event_id",
    "event_time",
    "latitude",
    "longitude",
    "depth_km",
    "magnitude",
]


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def calculate_sha256(file_path):
    """Calculate the SHA-256 hash of a file."""

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def validate_input_file(file_path, catalogue_name):
    """Check that the input file exists and has required columns."""

    if not file_path.exists():
        raise FileNotFoundError(
            f"{catalogue_name} file not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{catalogue_name} is missing columns: "
            f"{missing_columns}"
        )

    if df["event_id"].isna().any():
        raise ValueError(
            f"{catalogue_name} contains missing event IDs."
        )

    event_ids = df["event_id"].astype(str).str.strip()

    if event_ids.eq("").any():
        raise ValueError(
            f"{catalogue_name} contains blank event IDs."
        )

    if event_ids.duplicated().any():
        raise ValueError(
            f"{catalogue_name} contains duplicate event IDs."
        )

    return df


def prepare_catalogue(df):
    """
    Convert required fields and retain records with valid
    timestamps and geographic coordinates.
    """

    df = df.copy()

    df["event_time"] = pd.to_datetime(
        df["event_time"],
        utc=True,
        errors="coerce",
    )

    for column in [
        "latitude",
        "longitude",
        "depth_km",
        "magnitude",
    ]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    original_count = len(df)

    valid_coordinates = (
        np.isfinite(df["latitude"])
        & np.isfinite(df["longitude"])
        & df["latitude"].between(-90, 90)
        & df["longitude"].between(-180, 180)
    )

    valid_records = (
        df["event_time"].notna()
        & valid_coordinates
    )

    prepared = df.loc[valid_records].copy()

    invalid_count = original_count - len(prepared)

    return prepared, invalid_count


def haversine_distance(lat1, lon1, lat2, lon2):
    """Calculate great-circle distance in kilometres."""

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)

    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    delta_lat = lat2 - lat1

    # Explicitly wrap longitude difference across the dateline.
    delta_lon = (
        (lon2 - lon1 + np.pi) % (2 * np.pi)
    ) - np.pi

    a = (
        np.sin(delta_lat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(delta_lon / 2) ** 2
    )

    a = np.clip(a, 0, 1)

    return (
        2
        * EARTH_RADIUS_KM
        * np.arcsin(np.sqrt(a))
    )


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 70)
    print("SPATIALLY CONSTRAINED USGS - EMSC MATCHING")
    print("=" * 70)

    # --------------------------------------------------------
    # LOAD AND VALIDATE INPUTS
    # --------------------------------------------------------

    print("\nLoading catalogues...")

    usgs_raw = validate_input_file(
        USGS_FILE,
        "USGS",
    )

    emsc_raw = validate_input_file(
        EMSC_FILE,
        "EMSC",
    )

    usgs_hash = calculate_sha256(USGS_FILE)
    emsc_hash = calculate_sha256(EMSC_FILE)

    original_usgs_count = len(usgs_raw)
    original_emsc_count = len(emsc_raw)

    print("\nOriginal catalogue counts")
    print("USGS:", original_usgs_count)
    print("EMSC:", original_emsc_count)

    # Preserve original row positions.
    usgs_raw["usgs_index"] = np.arange(len(usgs_raw))
    emsc_raw["emsc_index"] = np.arange(len(emsc_raw))

    # --------------------------------------------------------
    # DATA PREPARATION
    # --------------------------------------------------------

    usgs, invalid_usgs_count = prepare_catalogue(
        usgs_raw
    )

    emsc, invalid_emsc_count = prepare_catalogue(
        emsc_raw
    )

    usgs = (
        usgs.sort_values("event_time")
        .reset_index(drop=True)
    )

    emsc = emsc.reset_index(drop=True)

    print("\nValid catalogue records")
    print("USGS:", len(usgs))
    print("EMSC:", len(emsc))

    print("\nExcluded invalid records")
    print("USGS:", invalid_usgs_count)
    print("EMSC:", invalid_emsc_count)

    # --------------------------------------------------------
    # TIMESTAMP CONVERSION
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # GENERATE SPATIAL CANDIDATE PAIRS
    # --------------------------------------------------------

    print("\nSearching candidate pairs...")

    candidate_records = []

    events_with_time_candidates = 0
    events_with_spatial_candidates = 0
    total_time_candidates = 0

    for i, row in emsc.iterrows():

        timestamp = emsc_time_ns[i]

        left = np.searchsorted(
            usgs_time_ns,
            timestamp - tolerance_ns,
            side="left",
        )

        right = np.searchsorted(
            usgs_time_ns,
            timestamp + tolerance_ns,
            side="right",
        )

        positions = np.arange(left, right)

        if len(positions) == 0:
            continue

        events_with_time_candidates += 1
        total_time_candidates += len(positions)

        possible = usgs.iloc[positions]

        lat_diff = np.abs(
            possible["latitude"].to_numpy()
            - row["latitude"]
        )

        lon_diff = np.abs(
            (
                possible["longitude"].to_numpy()
                - row["longitude"]
                + 180
            ) % 360 - 180
        )

        spatial_mask = (
            (lat_diff <= LAT_TOLERANCE)
            & (lon_diff <= LON_TOLERANCE)
        )

        valid = possible.loc[spatial_mask]

        if valid.empty:
            continue

        events_with_spatial_candidates += 1

        selected_lat_diff = lat_diff[spatial_mask]
        selected_lon_diff = lon_diff[spatial_mask]

        geographic_distances = haversine_distance(
            np.full(len(valid), row["latitude"]),
            np.full(len(valid), row["longitude"]),
            valid["latitude"].to_numpy(),
            valid["longitude"].to_numpy(),
        )

        time_differences = np.abs(
            (
                valid["event_time"]
                .dt.as_unit("ns")
                .astype("int64")
                .to_numpy()
                - timestamp
            )
        ) / 1_000_000_000

        if pd.notna(row["magnitude"]):

            magnitude_differences = np.abs(
                valid["magnitude"].to_numpy(dtype=float)
                - float(row["magnitude"])
            )

        else:

            magnitude_differences = np.full(
                len(valid),
                np.nan,
            )

        for j, (_, usgs_row) in enumerate(
            valid.iterrows()
        ):

            candidate_records.append({

                "usgs_event_id": usgs_row["event_id"],
                "emsc_event_id": row["event_id"],

                "usgs_index": int(
                    usgs_row["usgs_index"]
                ),

                "emsc_index": int(
                    row["emsc_index"]
                ),

                "usgs_time": usgs_row["event_time"],
                "emsc_time": row["event_time"],

                "usgs_lat": usgs_row["latitude"],
                "usgs_lon": usgs_row["longitude"],

                "emsc_lat": row["latitude"],
                "emsc_lon": row["longitude"],

                "usgs_depth_km": usgs_row["depth_km"],
                "emsc_depth_km": row["depth_km"],

                "usgs_magnitude": usgs_row["magnitude"],
                "emsc_magnitude": row["magnitude"],

                "time_difference_seconds": float(
                    time_differences[j]
                ),

                "latitude_difference": float(
                    selected_lat_diff[j]
                ),

                "longitude_difference": float(
                    selected_lon_diff[j]
                ),

                "geographic_distance_km": float(
                    geographic_distances[j]
                ),

                "magnitude_difference": float(
                    magnitude_differences[j]
                ),

            })

    # --------------------------------------------------------
    # CREATE CANDIDATE DATAFRAME
    # --------------------------------------------------------

    candidate_columns = [
        "usgs_event_id",
        "emsc_event_id",
        "usgs_index",
        "emsc_index",
        "usgs_time",
        "emsc_time",
        "usgs_lat",
        "usgs_lon",
        "emsc_lat",
        "emsc_lon",
        "usgs_depth_km",
        "emsc_depth_km",
        "usgs_magnitude",
        "emsc_magnitude",
        "time_difference_seconds",
        "latitude_difference",
        "longitude_difference",
        "geographic_distance_km",
        "magnitude_difference",
    ]

    candidates = pd.DataFrame(
        candidate_records,
        columns=candidate_columns,
    )

    print("\nCandidate generation completed.")
    print(
        "Time-window candidate pairs:",
        total_time_candidates,
    )
    print(
        "Spatial candidate pairs:",
        len(candidates),
    )
    print(
        "EMSC events with spatial candidates:",
        events_with_spatial_candidates,
    )

    # --------------------------------------------------------
    # SELECT MUTUAL-BEST CANDIDATES
    # --------------------------------------------------------

    if not candidates.empty:

        # Ranking priority:
        # 1. Smallest absolute time difference
        # 2. Smallest geographic distance
        # 3. Smallest magnitude difference
        #
        # These rules select candidate pairs.
        # They do not prove earthquake identity.

        ranked = candidates.sort_values(
            by=[
                "time_difference_seconds",
                "geographic_distance_km",
                "magnitude_difference",
                "emsc_index",
                "usgs_index",
            ],
            na_position="last",
        )

        best_for_emsc = (
            ranked
            .drop_duplicates(
                subset=["emsc_index"],
                keep="first",
            )
            [["emsc_index", "usgs_index"]]
            .rename(
                columns={
                    "usgs_index": "best_usgs_for_emsc"
                }
            )
        )

        best_for_usgs = (
            ranked
            .drop_duplicates(
                subset=["usgs_index"],
                keep="first",
            )
            [["usgs_index", "emsc_index"]]
            .rename(
                columns={
                    "emsc_index": "best_emsc_for_usgs"
                }
            )
        )

        candidates = candidates.merge(
            best_for_emsc,
            on="emsc_index",
            how="left",
            validate="many_to_one",
        )

        candidates = candidates.merge(
            best_for_usgs,
            on="usgs_index",
            how="left",
            validate="many_to_one",
        )

        candidates["is_best_for_emsc"] = (
            candidates["usgs_index"]
            == candidates["best_usgs_for_emsc"]
        )

        candidates["is_best_for_usgs"] = (
            candidates["emsc_index"]
            == candidates["best_emsc_for_usgs"]
        )

        candidates["is_mutual_nearest"] = (
            candidates["is_best_for_emsc"]
            & candidates["is_best_for_usgs"]
        )

    else:

        candidates["best_usgs_for_emsc"] = pd.Series(
            dtype="float64"
        )

        candidates["best_emsc_for_usgs"] = pd.Series(
            dtype="float64"
        )

        candidates["is_best_for_emsc"] = pd.Series(
            dtype="bool"
        )

        candidates["is_best_for_usgs"] = pd.Series(
            dtype="bool"
        )

        candidates["is_mutual_nearest"] = pd.Series(
            dtype="bool"
        )

    # --------------------------------------------------------
    # SEPARATE OUTPUT DATAFRAMES
    # --------------------------------------------------------

    mutual_matches = candidates.loc[
        candidates["is_mutual_nearest"]
    ].copy()

    non_mutual_candidates = candidates.loc[
        ~candidates["is_mutual_nearest"]
    ].copy()

    matched_emsc_indices = set(
        candidates["emsc_index"].unique()
    )

    matched_usgs_indices = set(
        candidates["usgs_index"].unique()
    )

    unmatched_emsc = emsc.loc[
        ~emsc["emsc_index"].isin(
            matched_emsc_indices
        )
    ].copy()

    unmatched_usgs = usgs.loc[
        ~usgs["usgs_index"].isin(
            matched_usgs_indices
        )
    ].copy()

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    duplicate_usgs = int(
        mutual_matches["usgs_index"].duplicated().sum()
    )

    duplicate_emsc = int(
        mutual_matches["emsc_index"].duplicated().sum()
    )

    duplicate_pairs = int(
        mutual_matches.duplicated(
            subset=["usgs_index", "emsc_index"]
        ).sum()
    )

    if duplicate_usgs != 0:
        raise AssertionError(
            "Mutual matches contain duplicate USGS indices."
        )

    if duplicate_emsc != 0:
        raise AssertionError(
            "Mutual matches contain duplicate EMSC indices."
        )

    if duplicate_pairs != 0:
        raise AssertionError(
            "Mutual matches contain duplicate pairs."
        )

    if len(mutual_matches) + len(non_mutual_candidates) != len(candidates):
        raise AssertionError(
            "Candidate partition validation failed."
        )

    if len(mutual_matches) > min(len(usgs), len(emsc)):
        raise AssertionError(
            "Mutual match count exceeds catalogue size."
        )

    # --------------------------------------------------------
    # SAVE OUTPUT FILES
    # --------------------------------------------------------

    output_files = {
        "candidates": (
            "all_spatial_candidate_pairs.csv",
            candidates,
        ),
        "mutual_matches": (
            "mutual_spatial_matches.csv",
            mutual_matches,
        ),
        "non_mutual_candidates": (
            "non_mutual_spatial_candidates.csv",
            non_mutual_candidates,
        ),
        "unmatched_emsc": (
            "unmatched_emsc_events.csv",
            unmatched_emsc,
        ),
        "unmatched_usgs": (
            "unmatched_usgs_events.csv",
            unmatched_usgs,
        ),
    }

    for filename, dataframe in output_files.values():

        dataframe.to_csv(
            OUTPUT_DIR / filename,
            index=False,
        )

    # --------------------------------------------------------
    # MATCHING SUMMARY
    # --------------------------------------------------------

    summary = pd.DataFrame({

        "metric": [

            "USGS original records",
            "EMSC original records",

            "USGS valid records",
            "EMSC valid records",

            "USGS invalid records excluded",
            "EMSC invalid records excluded",

            "Events with time candidates",
            "Time-window candidate pairs",

            "Events with spatial candidates",
            "Spatial candidate pairs",

            "Mutual spatial matches",
            "Non-mutual spatial candidates",

            "Unmatched USGS events",
            "Unmatched EMSC events",

            "Duplicate USGS indices in mutual matches",
            "Duplicate EMSC indices in mutual matches",
            "Duplicate pairs in mutual matches",

        ],

        "value": [

            original_usgs_count,
            original_emsc_count,

            len(usgs),
            len(emsc),

            invalid_usgs_count,
            invalid_emsc_count,

            events_with_time_candidates,
            total_time_candidates,

            events_with_spatial_candidates,
            len(candidates),

            len(mutual_matches),
            len(non_mutual_candidates),

            len(unmatched_usgs),
            len(unmatched_emsc),

            duplicate_usgs,
            duplicate_emsc,
            duplicate_pairs,

        ],

    })

    summary.to_csv(
        OUTPUT_DIR / "spatial_matching_summary.csv",
        index=False,
    )

    # --------------------------------------------------------
    # JSON MANIFEST
    # --------------------------------------------------------

    manifest = {

        "script": "spatially_constrained_matching.py",

        "method": (
            "Time-window and coordinate-screened candidate "
            "generation followed by mutual-best selection."
        ),

        "parameters": {
            "time_tolerance_seconds": TIME_TOLERANCE_SECONDS,
            "latitude_tolerance_degrees": LAT_TOLERANCE,
            "longitude_tolerance_degrees": LON_TOLERANCE,
            "earth_radius_km": EARTH_RADIUS_KM,
            "ranking_priority": [
                "time_difference_seconds",
                "geographic_distance_km",
                "magnitude_difference",
            ],
        },

        "input_files": {
            "usgs": {
                "path": str(USGS_FILE.relative_to(ROOT)),
                "records": original_usgs_count,
                "sha256": usgs_hash,
            },
            "emsc": {
                "path": str(EMSC_FILE.relative_to(ROOT)),
                "records": original_emsc_count,
                "sha256": emsc_hash,
            },
        },

        "record_counts": {
            "usgs_valid": len(usgs),
            "emsc_valid": len(emsc),
            "usgs_invalid_excluded": invalid_usgs_count,
            "emsc_invalid_excluded": invalid_emsc_count,
            "time_candidate_pairs": total_time_candidates,
            "spatial_candidate_pairs": len(candidates),
            "mutual_spatial_matches": len(mutual_matches),
            "non_mutual_candidates": len(non_mutual_candidates),
            "unmatched_usgs": len(unmatched_usgs),
            "unmatched_emsc": len(unmatched_emsc),
        },

        "validation": {
            "event_ids_unique": True,
            "mutual_usgs_indices_unique": duplicate_usgs == 0,
            "mutual_emsc_indices_unique": duplicate_emsc == 0,
            "mutual_pairs_unique": duplicate_pairs == 0,
            "candidate_partition_valid": (
                len(mutual_matches)
                + len(non_mutual_candidates)
                == len(candidates)
            ),
            "final_test_accessed": False,
            "model_training_performed": False,
            "model_tuning_performed": False,
        },

        "interpretation": (
            "Mutual-best pairs are candidate catalogue matches, "
            "not independently confirmed earthquake identities. "
            "The 0.10-degree coordinate thresholds are screening "
            "limits, not fixed kilometre distances. EMSC is not "
            "treated as ground truth."
        ),

    }

    manifest_path = (
        OUTPUT_DIR / "spatial_matching_manifest.json"
    )

    with open(
        manifest_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("SPATIAL MATCHING RESULTS")
    print("=" * 70)

    print("\nCATALOGUE COUNTS")
    print("USGS valid:", len(usgs))
    print("EMSC valid:", len(emsc))

    print("\nCANDIDATE RESULTS")
    print(
        "Time-window candidate pairs:",
        total_time_candidates,
    )
    print(
        "Spatial candidate pairs:",
        len(candidates),
    )
    print(
        "Events with spatial candidates:",
        events_with_spatial_candidates,
    )

    print("\nMATCHING RESULTS")
    print("Mutual spatial matches:", len(mutual_matches))
    print(
        "Non-mutual spatial candidates:",
        len(non_mutual_candidates),
    )
    print("Unmatched USGS:", len(unmatched_usgs))
    print("Unmatched EMSC:", len(unmatched_emsc))

    print("\nUNIQUENESS VALIDATION")
    print("Duplicate USGS indices:", duplicate_usgs)
    print("Duplicate EMSC indices:", duplicate_emsc)
    print("Duplicate pairs:", duplicate_pairs)

    print("\nOUTPUT FILES")

    for filename, _ in output_files.values():
        print(filename)

    print("spatial_matching_summary.csv")
    print("spatial_matching_manifest.json")

    print("\n" + "=" * 70)
    print("SPATIAL MATCHING COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()

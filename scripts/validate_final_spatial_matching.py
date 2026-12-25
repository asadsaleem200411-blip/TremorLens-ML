
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data"

USGS_FILE = DATA_ROOT / "raw/usgs_events.csv"
EMSC_FILE = DATA_ROOT / "raw/emsc_events.csv"

MATCH_DIR = (
    DATA_ROOT / "processed/catalogue_matching/"
    "spatial_matching"
)

MATCH_FILE = MATCH_DIR / "mutual_spatial_matches.csv"
CANDIDATE_FILE = MATCH_DIR / "all_spatial_candidate_pairs.csv"
NON_MUTUAL_FILE = MATCH_DIR / "non_mutual_spatial_candidates.csv"

OUTPUT_FILE = MATCH_DIR / "final_validation_report.csv"
MANIFEST_FILE = MATCH_DIR / "final_validation_manifest.json"

EXPECTED_USGS_ROWS = 187980
EXPECTED_EMSC_ROWS = 123633
EXPECTED_MATCHES = 71393
EXPECTED_CANDIDATES = 71677
EXPECTED_NON_MUTUAL = 284

TIME_TOLERANCE_SECONDS = 60
COORDINATE_TOLERANCE_DEGREES = 0.10
FLOAT_TOLERANCE = 1e-9


# ============================================================
# VALIDATION HELPERS
# ============================================================

results = []


def record(condition, label):
    status = bool(condition)

    results.append({
        "validation": label,
        "passed": status,
    })

    print(f"[{'PASS' if status else 'FAIL'}] {label}")

    return status


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def prepare_catalogue(path, prefix):

    df = pd.read_csv(
        path,
        usecols=[
            "event_id",
            "event_time",
            "latitude",
            "longitude",
        ]
    )

    df["event_id"] = df["event_id"].astype("string").str.strip()

    df["event_time"] = pd.to_datetime(
        df["event_time"],
        utc=True,
        errors="coerce"
    )

    df["latitude"] = pd.to_numeric(
        df["latitude"],
        errors="coerce"
    )

    df["longitude"] = pd.to_numeric(
        df["longitude"],
        errors="coerce"
    )

    return df.rename(columns={
        "event_id": f"{prefix}_event_id",
        "event_time": f"{prefix}_time",
        "latitude": f"{prefix}_lat",
        "longitude": f"{prefix}_lon",
    })


def prepare_pair_ids(pairs):

    pairs = pairs.copy()

    for column in ["usgs_event_id", "emsc_event_id"]:

        pairs[column] = (
            pairs[column]
            .astype("string")
            .str.strip()
        )

    return pairs


def validate_pair_thresholds(pairs, label, usgs, emsc):

    check_df = prepare_pair_ids(
        pairs[["usgs_event_id", "emsc_event_id"]]
    )

    check_df = check_df.merge(
        usgs,
        on="usgs_event_id",
        how="left",
        validate="many_to_one"
    )

    check_df = check_df.merge(
        emsc,
        on="emsc_event_id",
        how="left",
        validate="many_to_one"
    )

    check_df["time_difference_seconds"] = (
        check_df["usgs_time"] - check_df["emsc_time"]
    ).abs().dt.total_seconds()

    check_df["latitude_difference"] = (
        check_df["usgs_lat"] - check_df["emsc_lat"]
    ).abs()

    raw_lon_difference = (
        check_df["usgs_lon"] - check_df["emsc_lon"]
    ).abs()

    check_df["longitude_difference"] = np.minimum(
        raw_lon_difference,
        360 - raw_lon_difference
    )

    # Original metadata must exist and be valid.
    valid = (
        check_df["usgs_time"].notna()
        & check_df["emsc_time"].notna()
        & check_df["usgs_lat"].notna()
        & check_df["emsc_lat"].notna()
        & check_df["usgs_lon"].notna()
        & check_df["emsc_lon"].notna()
        & check_df["usgs_lat"].between(-90, 90)
        & check_df["emsc_lat"].between(-90, 90)
        & check_df["usgs_lon"].between(-180, 180)
        & check_df["emsc_lon"].between(-180, 180)
    )

    time_ok = (
        check_df["time_difference_seconds"]
        <= TIME_TOLERANCE_SECONDS
    )

    latitude_ok = (
        check_df["latitude_difference"]
        <= COORDINATE_TOLERANCE_DEGREES + FLOAT_TOLERANCE
    )

    longitude_ok = (
        check_df["longitude_difference"]
        <= COORDINATE_TOLERANCE_DEGREES + FLOAT_TOLERANCE
    )

    all_ok = valid & time_ok & latitude_ok & longitude_ok

    print("\n" + "=" * 75)
    print(label)
    print("=" * 75)

    print("Pairs checked:", len(check_df))
    print("Invalid raw metadata:", int((~valid).sum()))
    print("Time threshold failures:", int((~time_ok).sum()))
    print("Latitude threshold failures:", int((~latitude_ok).sum()))
    print("Longitude threshold failures:", int((~longitude_ok).sum()))
    print("Pairs satisfying all thresholds:", int(all_ok.sum()))

    return check_df, all_ok


# ============================================================
# MAIN VALIDATION
# ============================================================

def main():

    print("=" * 75)
    print("FINAL SPATIAL MATCHING VALIDATION")
    print("=" * 75)

    required_files = [
        USGS_FILE,
        EMSC_FILE,
        MATCH_FILE,
        CANDIDATE_FILE,
        NON_MUTUAL_FILE,
    ]

    missing_files = [
        str(path)
        for path in required_files
        if not path.exists()
    ]

    if missing_files:
        raise FileNotFoundError(
            "Required files are missing:\n"
            + "\n".join(missing_files)
        )

    # --------------------------------------------------------
    # 1. Load datasets
    # --------------------------------------------------------

    usgs = prepare_catalogue(USGS_FILE, "usgs")
    emsc = prepare_catalogue(EMSC_FILE, "emsc")

    matches = prepare_pair_ids(pd.read_csv(MATCH_FILE))
    candidates = prepare_pair_ids(pd.read_csv(CANDIDATE_FILE))
    non_mutual = prepare_pair_ids(pd.read_csv(NON_MUTUAL_FILE))

    required_pair_columns = {
        "usgs_event_id",
        "emsc_event_id",
    }

    for label, frame in [
        ("matches", matches),
        ("candidates", candidates),
        ("non_mutual", non_mutual),
    ]:
        if not required_pair_columns.issubset(frame.columns):
            raise ValueError(
                f"{label} is missing required pair ID columns."
            )

    print("\nDATASET COUNTS")
    print("USGS raw records:", len(usgs))
    print("EMSC raw records:", len(emsc))
    print("Spatial candidate pairs:", len(candidates))
    print("Mutual spatial matches:", len(matches))
    print("Non-mutual candidate rows:", len(non_mutual))

    # --------------------------------------------------------
    # 2. Basic count validation
    # --------------------------------------------------------

    print("\n1. BASIC COUNT VALIDATION")

    record(len(usgs) == EXPECTED_USGS_ROWS, "USGS raw record count")
    record(len(emsc) == EXPECTED_EMSC_ROWS, "EMSC raw record count")
    record(len(matches) == EXPECTED_MATCHES, "Expected mutual match count")
    record(len(candidates) == EXPECTED_CANDIDATES, "Expected candidate pair count")
    record(len(non_mutual) == EXPECTED_NON_MUTUAL, "Expected non-mutual candidate count")

    record(
        len(candidates) == len(matches) + len(non_mutual),
        "Candidate count = mutual + non-mutual"
    )

    # --------------------------------------------------------
    # 3. Raw catalogue integrity
    # --------------------------------------------------------

    print("\n2. RAW CATALOGUE INTEGRITY")

    record(
        usgs["usgs_event_id"].notna().all()
        and usgs["usgs_event_id"].ne("").all(),
        "USGS IDs are not blank"
    )

    record(
        emsc["emsc_event_id"].notna().all()
        and emsc["emsc_event_id"].ne("").all(),
        "EMSC IDs are not blank"
    )

    record(
        not usgs["usgs_event_id"].duplicated().any(),
        "USGS raw IDs are unique"
    )

    record(
        not emsc["emsc_event_id"].duplicated().any(),
        "EMSC raw IDs are unique"
    )

    # --------------------------------------------------------
    # 4. Pair ID integrity and uniqueness
    # --------------------------------------------------------

    print("\n3. PAIR ID INTEGRITY")

    for label, frame in [
        ("matches", matches),
        ("candidates", candidates),
        ("non-mutual", non_mutual),
    ]:
        record(
            frame["usgs_event_id"].notna().all()
            and frame["usgs_event_id"].ne("").all()
            and frame["emsc_event_id"].notna().all()
            and frame["emsc_event_id"].ne("").all(),
            f"No blank IDs in {label}"
        )

    record(
        not matches["usgs_event_id"].duplicated().any(),
        "No duplicate USGS IDs in matches"
    )

    record(
        not matches["emsc_event_id"].duplicated().any(),
        "No duplicate EMSC IDs in matches"
    )

    record(
        not matches.duplicated(
            subset=["usgs_event_id", "emsc_event_id"]
        ).any(),
        "No duplicate matched pairs"
    )

    record(
        not candidates.duplicated(
            subset=["usgs_event_id", "emsc_event_id"]
        ).any(),
        "No duplicate candidate pairs"
    )

    # --------------------------------------------------------
    # 5. Raw catalogue membership
    # --------------------------------------------------------

    print("\n4. RAW CATALOGUE MEMBERSHIP")

    usgs_ids = set(usgs["usgs_event_id"].dropna())
    emsc_ids = set(emsc["emsc_event_id"].dropna())

    matched_usgs_ids = set(matches["usgs_event_id"].dropna())
    matched_emsc_ids = set(matches["emsc_event_id"].dropna())

    record(
        matched_usgs_ids.issubset(usgs_ids),
        "All matched USGS IDs exist in raw catalogue"
    )

    record(
        matched_emsc_ids.issubset(emsc_ids),
        "All matched EMSC IDs exist in raw catalogue"
    )

    # --------------------------------------------------------
    # 6. Candidate membership and partition
    # --------------------------------------------------------

    print("\n5. CANDIDATE MEMBERSHIP")

    candidate_pairs = set(zip(
        candidates["usgs_event_id"],
        candidates["emsc_event_id"]
    ))

    matched_pairs = set(zip(
        matches["usgs_event_id"],
        matches["emsc_event_id"]
    ))

    non_mutual_pairs = set(zip(
        non_mutual["usgs_event_id"],
        non_mutual["emsc_event_id"]
    ))

    record(
        matched_pairs.issubset(candidate_pairs),
        "Every mutual match exists in candidate pairs"
    )

    record(
        non_mutual_pairs.issubset(candidate_pairs),
        "Every non-mutual pair exists in candidate pairs"
    )

    record(
        matched_pairs.isdisjoint(non_mutual_pairs),
        "Mutual and non-mutual pairs do not overlap"
    )

    record(
        candidate_pairs == matched_pairs.union(non_mutual_pairs),
        "Candidate pairs fully partition into mutual and non-mutual"
    )

    # --------------------------------------------------------
    # 7. Time and geographic thresholds
    # --------------------------------------------------------

    print("\n6. TIME AND GEOGRAPHIC THRESHOLD VALIDATION")

    candidate_check, candidate_ok = validate_pair_thresholds(
        candidates,
        "ALL CANDIDATE PAIRS",
        usgs,
        emsc
    )

    match_check, match_ok = validate_pair_thresholds(
        matches,
        "SELECTED MUTUAL MATCHES",
        usgs,
        emsc
    )

    record(
        candidate_ok.all(),
        "All candidates satisfy raw time and coordinate thresholds"
    )

    record(
        match_ok.all(),
        "All selected matches satisfy raw time and coordinate thresholds"
    )

    # --------------------------------------------------------
    # 8. Final report
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("FINAL VALIDATION SUMMARY")
    print("=" * 75)

    report = pd.DataFrame(results)

    print(report.to_string(index=False))

    passed = int(report["passed"].sum())
    failed = int((~report["passed"]).sum())

    print("\nPassed:", passed)
    print("Failed:", failed)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    report.to_csv(OUTPUT_FILE, index=False)

    input_hashes = {
        str(path.relative_to(PROJECT_ROOT)): sha256_file(path)
        for path in required_files
    }

    manifest = {
        "script": "validate_final_spatial_matching.py",
        "validation_type": "independent_raw_catalogue_threshold_and_integrity_checks",
        "parameters": {
            "time_tolerance_seconds": TIME_TOLERANCE_SECONDS,
            "coordinate_tolerance_degrees": COORDINATE_TOLERANCE_DEGREES,
            "floating_point_tolerance": FLOAT_TOLERANCE,
        },
        "counts": {
            "usgs_raw_records": len(usgs),
            "emsc_raw_records": len(emsc),
            "candidate_pairs": len(candidates),
            "mutual_matches": len(matches),
            "non_mutual_candidates": len(non_mutual),
        },
        "validation_summary": {
            "total_checks": len(report),
            "passed": passed,
            "failed": failed,
            "all_passed": failed == 0,
        },
        "input_sha256": input_hashes,
        "output": str(OUTPUT_FILE.relative_to(PROJECT_ROOT)),
        "final_test_accessed": False,
        "model_training_performed": False,
        "interpretation": (
            "Checks catalogue membership, uniqueness, candidate partition, "
            "and raw time/coordinate thresholds. Matching does not prove "
            "that paired records represent the same physical earthquake. "
            "EMSC is an independent catalogue, not ground truth."
        ),
    }

    with open(MANIFEST_FILE, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4)

    print("\nValidation report saved to:", OUTPUT_FILE)
    print("Validation manifest saved to:", MANIFEST_FILE)

    if failed == 0:
        print("\nALL VALIDATION CHECKS PASSED.")
        return 0

    print("\nVALIDATION NEEDS REVIEW. Do not freeze the dataset yet.")
    return 1


if __name__ == "__main__":
    sys.exit(main())

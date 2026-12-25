
from pathlib import Path
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone

import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

BASE = PROJECT_ROOT / "data/processed/catalogue_matching"

SOURCE = BASE / "spatial_matching"
DESTINATION = BASE / "final_v2"

FILES = [
    "mutual_spatial_matches.csv",
    "all_spatial_candidate_pairs.csv",
    "non_mutual_spatial_candidates.csv",
    "unmatched_usgs_events.csv",
    "unmatched_emsc_events.csv",
    "spatial_matching_summary.csv",
    "final_validation_report.csv",
    "final_validation_manifest.json",
    "spatial_only_matches_review.csv",
    "non_mutual_competing_match_review.csv",
    "repeated_timestamp_matching_audit.csv",
]

REQUIRED_FILES = FILES.copy()

# Two review files are stored outside SOURCE.
SOURCE_OVERRIDES = {
    "non_mutual_competing_match_review.csv":
        BASE / "validation" / "non_mutual_competing_match_review.csv",

    "repeated_timestamp_matching_audit.csv":
        BASE / "repeated_timestamp_matching_audit.csv",
}

EXPECTED_USGS = 187980
EXPECTED_EMSC = 123633
EXPECTED_MATCHES = 71393
EXPECTED_CANDIDATES = 71677
EXPECTED_NON_MUTUAL = 284

EXPECTED_VALIDATION_CHECKS = 25


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def load_json(path):

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def get_source_path(filename):

    return SOURCE_OVERRIDES.get(
        filename,
        SOURCE / filename
    )


# ============================================================
# VALIDATION CHECKS
# ============================================================

def verify_validation_report():

    report_path = SOURCE / "final_validation_report.csv"

    validation_manifest_path = (
        SOURCE / "final_validation_manifest.json"
    )

    report = pd.read_csv(report_path)

    required_columns = {"validation", "passed"}

    if not required_columns.issubset(report.columns):
        raise ValueError(
            "Validation report is missing required columns."
        )

    if len(report) != EXPECTED_VALIDATION_CHECKS:
        raise ValueError(
            f"Expected {EXPECTED_VALIDATION_CHECKS} checks, "
            f"found {len(report)}."
        )

    if report["validation"].isna().any():
        raise ValueError(
            "Validation report contains blank check names."
        )

    if report["validation"].duplicated().any():
        raise ValueError(
            "Validation report contains duplicate check names."
        )

    passed_values = (
        report["passed"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    if not passed_values.eq("true").all():
        raise ValueError(
            "Validation report contains failed or invalid checks."
        )

    validation_manifest = load_json(
        validation_manifest_path
    )

    summary = validation_manifest.get(
        "validation_summary",
        {}
    )

    if summary.get("total_checks") != EXPECTED_VALIDATION_CHECKS:
        raise ValueError(
            "Unexpected validation check count in manifest."
        )

    if summary.get("passed") != EXPECTED_VALIDATION_CHECKS:
        raise ValueError(
            "Manifest does not record 25 passed checks."
        )

    if summary.get("failed") != 0:
        raise ValueError(
            "Manifest records validation failures."
        )

    if summary.get("all_passed") is not True:
        raise ValueError(
            "Manifest does not confirm all checks passed."
        )

    if validation_manifest.get("final_test_accessed") is not False:
        raise ValueError(
            "Manifest does not confirm final_test_accessed=False."
        )

    if validation_manifest.get("model_training_performed") is not False:
        raise ValueError(
            "Manifest does not confirm no model training."
        )

    print("[PASS] Validation report: 25/25 checks")
    print("[PASS] Validation manifest integrity fields")

    return validation_manifest


def verify_original_input_hashes(validation_manifest):

    expected_hashes = validation_manifest.get(
        "input_sha256",
        {}
    )

    # Normalize Windows and forward-slash paths.
    normalized_hashes = {
        key.replace("\\", "/"): value
        for key, value in expected_hashes.items()
    }

    source_files = {
        "data/raw/usgs_events.csv":
            PROJECT_ROOT / "data/raw/usgs_events.csv",

        "data/raw/emsc_events.csv":
            PROJECT_ROOT / "data/raw/emsc_events.csv",

        "data/processed/catalogue_matching/spatial_matching/mutual_spatial_matches.csv":
            SOURCE / "mutual_spatial_matches.csv",

        "data/processed/catalogue_matching/spatial_matching/all_spatial_candidate_pairs.csv":
            SOURCE / "all_spatial_candidate_pairs.csv",

        "data/processed/catalogue_matching/spatial_matching/non_mutual_spatial_candidates.csv":
            SOURCE / "non_mutual_spatial_candidates.csv",
    }

    for relative_path, file_path in source_files.items():

        if not file_path.is_file():
            raise FileNotFoundError(
                f"Hash verification input missing: {file_path}"
            )

        expected_hash = normalized_hashes.get(relative_path)

        if not expected_hash:
            raise ValueError(
                f"Validation manifest has no hash for {relative_path}"
            )

        actual_hash = sha256_file(file_path)

        if actual_hash != expected_hash:
            raise ValueError(
                f"Source hash mismatch: {relative_path}"
            )

        print("[PASS] Original input hash:", relative_path)


def verify_matching_counts(matches, candidates, non_mutual):

    counts = {
        "usgs_raw": EXPECTED_USGS,
        "emsc_raw": EXPECTED_EMSC,
        "spatial_candidates": len(candidates),
        "mutual_matches": len(matches),
        "non_mutual_candidates": len(non_mutual),
    }

    if len(matches) != EXPECTED_MATCHES:
        raise ValueError("Unexpected mutual match count.")

    if len(candidates) != EXPECTED_CANDIDATES:
        raise ValueError("Unexpected candidate count.")

    if len(non_mutual) != EXPECTED_NON_MUTUAL:
        raise ValueError("Unexpected non-mutual count.")

    print("[PASS] USGS records:", EXPECTED_USGS)
    print("[PASS] EMSC records:", EXPECTED_EMSC)
    print("[PASS] Mutual matches:", len(matches))
    print("[PASS] Candidate pairs:", len(candidates))
    print("[PASS] Non-mutual candidates:", len(non_mutual))

    return counts


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("FREEZING SPATIAL MATCHING DATASET")
    print("Dataset version: final_v2")
    print("=" * 75)

    # --------------------------------------------------------
    # 1. Verify all source files
    # --------------------------------------------------------

    print("\n1. SOURCE FILE CHECK")

    missing_files = [
        filename
        for filename in REQUIRED_FILES
        if not get_source_path(filename).is_file()
    ]

    if missing_files:
        raise FileNotFoundError(
            f"Required source files missing: {missing_files}"
        )

    for filename in REQUIRED_FILES:
        print("[FOUND]", filename)

    # --------------------------------------------------------
    # 2. Protect existing frozen snapshot
    # --------------------------------------------------------

    if DESTINATION.exists():

        existing_items = list(DESTINATION.iterdir())

        if existing_items:
            raise FileExistsError(
                f"Destination already exists and is not empty: "
                f"{DESTINATION}\n"
                "No files were overwritten. Inspect the folder first."
            )

    # --------------------------------------------------------
    # 3. Validate report and manifest
    # --------------------------------------------------------

    print("\n2. VALIDATION REPORT CHECK")

    validation_manifest = verify_validation_report()

    # --------------------------------------------------------
    # 4. Verify original input hashes
    # --------------------------------------------------------

    print("\n3. ORIGINAL INPUT HASH CHECK")

    verify_original_input_hashes(validation_manifest)

    # --------------------------------------------------------
    # 5. Verify matching counts
    # --------------------------------------------------------

    print("\n4. MATCHING COUNT CHECK")

    matches = pd.read_csv(
        SOURCE / "mutual_spatial_matches.csv"
    )

    candidates = pd.read_csv(
        SOURCE / "all_spatial_candidate_pairs.csv"
    )

    non_mutual = pd.read_csv(
        SOURCE / "non_mutual_spatial_candidates.csv"
    )

    counts = verify_matching_counts(
        matches,
        candidates,
        non_mutual
    )

    # --------------------------------------------------------
    # 6. Create destination and copy files
    # --------------------------------------------------------

    print("\n5. COPYING VALIDATED FILES")

    DESTINATION.mkdir(
        parents=True,
        exist_ok=True
    )

    copied_files = {}

    for filename in FILES:

        source_path = get_source_path(filename)
        destination_path = DESTINATION / filename

        shutil.copy2(
            source_path,
            destination_path
        )

        source_hash = sha256_file(source_path)
        destination_hash = sha256_file(destination_path)

        if source_hash != destination_hash:
            raise ValueError(
                f"Copied file hash mismatch: {filename}"
            )

        copied_files[filename] = {
            "sha256": destination_hash,
            "size_bytes": destination_path.stat().st_size,
        }

        print("[COPIED AND VERIFIED]", filename)

    # --------------------------------------------------------
    # 7. Verify copied files
    # --------------------------------------------------------

    print("\n6. COPIED DATASET VERIFICATION")

    if len(copied_files) != len(FILES):
        raise ValueError(
            "Not all 11 files were copied."
        )

    for filename in FILES:

        destination_path = DESTINATION / filename

        if not destination_path.is_file():
            raise FileNotFoundError(
                f"Copied file missing: {filename}"
            )

        if sha256_file(destination_path) != copied_files[filename]["sha256"]:
            raise ValueError(
                f"Final SHA-256 verification failed: {filename}"
            )

    copied_validation = pd.read_csv(
        DESTINATION / "final_validation_report.csv"
    )

    copied_passed = (
        copied_validation["passed"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    if len(copied_validation) != EXPECTED_VALIDATION_CHECKS:
        raise ValueError(
            "Copied validation report has an unexpected row count."
        )

    if not copied_passed.eq("true").all():
        raise ValueError(
            "Copied validation report contains failures."
        )

    copied_matches = pd.read_csv(
        DESTINATION / "mutual_spatial_matches.csv"
    )

    copied_candidates = pd.read_csv(
        DESTINATION / "all_spatial_candidate_pairs.csv"
    )

    copied_non_mutual = pd.read_csv(
        DESTINATION / "non_mutual_spatial_candidates.csv"
    )

    if len(copied_matches) != EXPECTED_MATCHES:
        raise ValueError("Copied mutual match count mismatch.")

    if len(copied_candidates) != EXPECTED_CANDIDATES:
        raise ValueError("Copied candidate count mismatch.")

    if len(copied_non_mutual) != EXPECTED_NON_MUTUAL:
        raise ValueError("Copied non-mutual count mismatch.")

    print("[PASS] All 11 files copied")
    print("[PASS] All copied SHA-256 hashes")
    print("[PASS] Copied matching counts")
    print("[PASS] Copied validation report")

    # --------------------------------------------------------
    # 8. Create final_v2 manifest
    # --------------------------------------------------------

    manifest = {
        "dataset_version": "final_v2",

        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "source": "Project 1 USGS and EMSC catalogues",

        "matching_method": (
            "Spatially constrained mutual-best matching"
        ),

        "parameters": {
            "time_tolerance_seconds": 60,
            "latitude_tolerance_degrees": 0.10,
            "longitude_tolerance_degrees": 0.10,

            "selection_priority": [
                "minimum absolute time difference",
                "minimum geographic distance",
                "minimum magnitude difference",
                "stable indices as tie-breakers",
            ],
        },

        "depth_used_for_matching": False,

        "counts": counts,

        "validation": {
            "checks_passed": EXPECTED_VALIDATION_CHECKS,
            "checks_failed": 0,
            "status": "PASS",
            "validation_manifest": "final_validation_manifest.json",
        },

        "files": copied_files,

        "final_test_accessed": False,
        "model_training_performed": False,

        "limitations": [
            "Mutual-best matches are provisional cross-catalogue associations, not ground truth.",
            "Matching criteria do not prove that every pair represents the same physical earthquake.",
            "Non-mutual candidates remain separate for review.",
            "Exact duplicate EMSC records are preserved.",
            "EMSC is not treated as ground truth.",
        ],
    }

    manifest_path = DESTINATION / "manifest.json"

    with open(
        manifest_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4,
            ensure_ascii=False
        )

    # --------------------------------------------------------
    # 9. Verify snapshot manifest
    # --------------------------------------------------------

    saved_manifest = load_json(manifest_path)

    if saved_manifest.get("dataset_version") != "final_v2":
        raise ValueError(
            "Snapshot manifest has an incorrect dataset version."
        )

    if saved_manifest.get("final_test_accessed") is not False:
        raise ValueError(
            "Snapshot manifest has an incorrect final-test status."
        )

    if saved_manifest.get("model_training_performed") is not False:
        raise ValueError(
            "Snapshot manifest has an incorrect model-training status."
        )

    if len(saved_manifest.get("files", {})) != 11:
        raise ValueError(
            "Snapshot manifest does not list all 11 files."
        )

    # --------------------------------------------------------
    # 10. Final summary
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("DATASET SNAPSHOT CREATED")
    print("=" * 75)

    print("Location:", DESTINATION)
    print("Dataset version: final_v2")
    print("USGS records:", EXPECTED_USGS)
    print("EMSC records:", EXPECTED_EMSC)
    print("Mutual matches:", len(copied_matches))
    print("Candidate pairs:", len(copied_candidates))
    print("Non-mutual candidates:", len(copied_non_mutual))
    print("Validation checks:", EXPECTED_VALIDATION_CHECKS)
    print("Validation failures:", 0)
    print("Verified data files:", len(copied_files))
    print("Manifest:", manifest_path)

    print("\nSNAPSHOT VERIFICATION: PASSED")

    return 0


if __name__ == "__main__":

    try:
        sys.exit(main())

    except Exception as error:

        print("\nSNAPSHOT CREATION FAILED")
        print("Reason:", error)

        sys.exit(1)

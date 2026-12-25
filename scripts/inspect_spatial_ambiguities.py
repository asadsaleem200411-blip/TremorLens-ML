
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

BASE = ROOT / "data" / "processed" / "catalogue_matching" / "spatial_matching"

REVIEW_FILE = BASE / "spatial_only_matches_review.csv"
CANDIDATES_FILE = BASE / "all_spatial_candidate_pairs.csv"


def main():

    print("=" * 75)
    print("SPATIAL MATCH AMBIGUITY REVIEW")
    print("=" * 75)

    # --------------------------------------------------------
    # Load files
    # --------------------------------------------------------

    if not REVIEW_FILE.exists():
        raise FileNotFoundError(REVIEW_FILE)

    if not CANDIDATES_FILE.exists():
        raise FileNotFoundError(CANDIDATES_FILE)

    review = pd.read_csv(REVIEW_FILE)
    candidates = pd.read_csv(CANDIDATES_FILE)

    print("Review rows:", len(review))
    print("Candidate pairs:", len(candidates))

    # --------------------------------------------------------
    # Validate required columns
    # --------------------------------------------------------

    review_required = [
        "usgs_event_id",
        "emsc_event_id",
        "usgs_candidate_count",
    ]

    candidate_required = [
        "usgs_event_id",
        "emsc_event_id",
        "time_difference_seconds",
        "geographic_distance_km",
        "magnitude_difference",
    ]

    missing_review = [
        col for col in review_required
        if col not in review.columns
    ]

    missing_candidates = [
        col for col in candidate_required
        if col not in candidates.columns
    ]

    if missing_review:
        raise ValueError(
            f"Missing review columns: {missing_review}"
        )

    if missing_candidates:
        raise ValueError(
            f"Missing candidate columns: {missing_candidates}"
        )

    if review["usgs_event_id"].isna().any():
        raise ValueError("Review contains missing USGS IDs.")

    if candidates["usgs_event_id"].isna().any():
        raise ValueError("Candidates contain missing USGS IDs.")

    if review["usgs_event_id"].duplicated().any():
        raise ValueError(
            "Review contains duplicate USGS event IDs."
        )

    # --------------------------------------------------------
    # Validate candidate counts
    # --------------------------------------------------------

    review["usgs_candidate_count"] = pd.to_numeric(
        review["usgs_candidate_count"],
        errors="coerce",
    )

    if (
        review["usgs_candidate_count"].isna().any()
        or (review["usgs_candidate_count"] < 1).any()
    ):
        raise ValueError("Invalid USGS candidate counts.")

    # Convert IDs consistently for comparison.
    review["usgs_event_id"] = (
        review["usgs_event_id"].astype(str)
    )

    candidates["usgs_event_id"] = (
        candidates["usgs_event_id"].astype(str)
    )

    # --------------------------------------------------------
    # Identify ambiguous USGS events
    # --------------------------------------------------------

    ambiguous = review.loc[
        review["usgs_candidate_count"] > 1
    ].copy()

    ambiguous_ids = ambiguous["usgs_event_id"].tolist()

    print("\nAmbiguous USGS events:", len(ambiguous_ids))

    # --------------------------------------------------------
    # Inspect each ambiguous event
    # --------------------------------------------------------

    sort_columns = [
        "time_difference_seconds",
        "geographic_distance_km",
        "magnitude_difference",
    ]

    for usgs_id in ambiguous_ids:

        print("\n" + "=" * 75)
        print("USGS EVENT:", usgs_id)
        print("=" * 75)

        options = candidates.loc[
            candidates["usgs_event_id"] == usgs_id
        ].copy()

        if options.empty:
            raise ValueError(
                f"No candidate pairs found for {usgs_id}"
            )

        for col in sort_columns:
            options[col] = pd.to_numeric(
                options[col],
                errors="coerce",
            )

        options = options.sort_values(
            sort_columns,
            na_position="last",
        )

        print("Candidate pairs found:", len(options))

        expected_count = int(
            ambiguous.loc[
                ambiguous["usgs_event_id"] == usgs_id,
                "usgs_candidate_count",
            ].iloc[0]
        )

        if len(options) != expected_count:
            raise ValueError(
                f"Candidate count mismatch for {usgs_id}: "
                f"review={expected_count}, "
                f"candidate file={len(options)}"
            )

        columns = [
            "usgs_event_id",
            "emsc_event_id",
            "time_difference_seconds",
            "geographic_distance_km",
            "magnitude_difference",
        ]

        # Depth is displayed only for scientific comparison.
        optional_depths = [
            "usgs_depth_km",
            "emsc_depth_km",
        ]

        columns += [
            col for col in optional_depths
            if col in options.columns
        ]

        print(options[columns].to_string(index=False))

        selected_id = ambiguous.loc[
            ambiguous["usgs_event_id"] == usgs_id,
            "emsc_event_id",
        ].iloc[0]

        if pd.isna(selected_id):
            print("\nSelected EMSC event: None")
        else:
            print("\nSelected EMSC event:", selected_id)

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("AMBIGUITY INSPECTION COMPLETED")
    print("=" * 75)

    print("Total review records:", len(review))
    print("Ambiguous USGS events:", len(ambiguous_ids))
    print("Final test accessed: False")
    print("Model training performed: False")


if __name__ == "__main__":
    main()

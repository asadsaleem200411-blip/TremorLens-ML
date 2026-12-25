
import pandas as pd
import numpy as np

base = "data/processed/catalogue_matching/spatial_matching"

usgs = pd.read_csv("data/raw/usgs_events.csv")
emsc = pd.read_csv("data/raw/emsc_events.csv")

candidates = pd.read_csv(
    f"{base}/all_spatial_candidate_pairs.csv"
)

matches = pd.read_csv(
    f"{base}/mutual_spatial_matches.csv"
)

def prepare(df, prefix):
    df = df[[
        "event_id",
        "longitude",
        "latitude",
    ]].copy()

    df["event_id"] = df["event_id"].astype(str)

    df["longitude"] = pd.to_numeric(
        df["longitude"], errors="coerce"
    )

    df["latitude"] = pd.to_numeric(
        df["latitude"], errors="coerce"
    )

    return df.rename(columns={
        "event_id": f"{prefix}_event_id",
        "longitude": f"{prefix}_lon",
        "latitude": f"{prefix}_lat",
    })


usgs = prepare(usgs, "usgs")
emsc = prepare(emsc, "emsc")


def inspect(pairs, label):

    df = pairs[[
        "usgs_event_id",
        "emsc_event_id"
    ]].copy()

    df["usgs_event_id"] = df["usgs_event_id"].astype(str)
    df["emsc_event_id"] = df["emsc_event_id"].astype(str)

    df = df.merge(
        usgs, on="usgs_event_id", how="left"
    )

    df = df.merge(
        emsc, on="emsc_event_id", how="left"
    )

    raw_diff = (
        df["usgs_lon"] - df["emsc_lon"]
    ).abs()

    df["raw_longitude_difference"] = raw_diff

    df["wrapped_difference"] = np.minimum(
        raw_diff,
        360 - raw_diff
    )

    df["usgs_longitude_out_of_range"] = (
        (df["usgs_lon"] < -180)
        | (df["usgs_lon"] > 180)
    )

    df["emsc_longitude_out_of_range"] = (
        (df["emsc_lon"] < -180)
        | (df["emsc_lon"] > 180)
    )

    failures = df[
        df["wrapped_difference"] > 0.10
    ].copy()

    print("\n" + "=" * 75)
    print(label)
    print("=" * 75)

    print("Failed pairs:", len(failures))

    print(
        failures[[
            "usgs_event_id",
            "emsc_event_id",
            "usgs_lon",
            "emsc_lon",
            "raw_longitude_difference",
            "wrapped_difference",
            "usgs_longitude_out_of_range",
            "emsc_longitude_out_of_range",
        ]].to_string(index=False)
    )

    return failures


candidate_failures = inspect(
    candidates, "CANDIDATE FAILURES"
)

match_failures = inspect(
    matches, "SELECTED MATCH FAILURES"
)

print("\nLONGITUDE RANGES")
print("USGS:", usgs["usgs_lon"].min(), "to", usgs["usgs_lon"].max())
print("EMSC:", emsc["emsc_lon"].min(), "to", emsc["emsc_lon"].max())

print("\nInspection completed.")

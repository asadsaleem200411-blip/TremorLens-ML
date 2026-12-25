
import pandas as pd

df = pd.read_csv("data/raw/emsc_events.csv")

df["event_time"] = pd.to_datetime(
    df["event_time"], utc=True, errors="coerce"
)

counts = df["event_time"].value_counts()
repeated_times = counts[counts > 1].index

repeated = df[df["event_time"].isin(repeated_times)].copy()

columns = [
    "event_time",
    "event_id",
    "latitude",
    "longitude",
    "depth_km",
    "magnitude",
    "mag_type",
    "place",
    "auth",
    "source_catalog",
]

repeated = repeated[columns].sort_values(
    ["event_time", "event_id"]
)

print("=" * 80)
print("EMSC REPEATED TIMESTAMP INVESTIGATION")
print("=" * 80)

print("Repeated timestamps:", len(repeated_times))
print("Total records:", len(repeated))

for timestamp, group in repeated.groupby("event_time"):
    print("\n" + "-" * 80)
    print("Timestamp:", timestamp)
    print("Records:", len(group))
    print(group.drop(columns="event_time").to_string(index=False))

output = (
    "data/processed/catalogue_matching/"
    "emsc_repeated_timestamp_records.csv"
)

repeated.to_csv(output, index=False)

print("\nSaved:", output)

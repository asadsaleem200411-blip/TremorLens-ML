
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "data" / "processed" / "usgs_with_quality.csv"

df = pd.read_csv(PATH, low_memory=False)

columns = [
    "depth_km",
    "rms",
    "depthError",
    "horizontalError",
    "magError",
    "magNst",
    "nst",
    "dmin",
    "gap",
    "felt",
    "cdi",
    "mmi",
]

print("=" * 75)
print("NUMERICAL ANOMALY AUDIT")
print("=" * 75)

for col in columns:
    s = pd.to_numeric(df[col], errors="coerce")

    print(f"\n{'-' * 65}")
    print(f"FEATURE: {col}")

    print("Missing:", s.isna().sum())
    print("Negative:", (s < 0).sum())
    print("Zero:", (s == 0).sum())

    print("\nMost common values:")
    print(s.value_counts(dropna=False).head(12).to_string())

    print("\nSmallest values:")
    print(s.nsmallest(10).to_list())

    print("\nLargest values:")
    print(s.nlargest(10).to_list())

print("\n" + "=" * 75)
print("RECORDS WITH NEGATIVE DEPTH")
print("=" * 75)

negative_depths = df[df["depth_km"] < 0]

cols = [
    "event_id",
    "event_time",
    "latitude",
    "longitude",
    "depth_km",
    "magnitude",
    "mag_type",
    "net",
    "nst",
    "gap",
    "dmin",
    "rms",
    "depthError",
]

print(negative_depths[cols].to_string(index=False))

print("\nAudit completed.")

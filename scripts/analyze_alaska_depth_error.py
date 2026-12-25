
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

PATH = ROOT / "data" / "processed" / "usgs_with_quality.csv"
df = pd.read_csv(PATH, low_memory=False)

ak = df[df["net"] == "ak"].copy()

print("=" * 75)
print("ALASKA DEPTH ERROR DISTRIBUTION")
print("=" * 75)

print("\nDepthError categories:")

conditions = [
    ak["depthError"].isna(),
    ak["depthError"] < 0,
    ak["depthError"] == 0,
    (ak["depthError"] > 0) & (ak["depthError"] <= 10),
    (ak["depthError"] > 10) & (ak["depthError"] <= 100),
    ak["depthError"] > 100,
]

labels = [
    "Missing",
    "Negative",
    "Zero",
    "Positive <= 10",
    "10 to 100",
    "Above 100",
]

for label, condition in zip(labels, conditions):
    print(f"{label:20s}: {condition.sum():5d}")

print("\nTop 25 largest depthError records:")

columns = [
    "event_id",
    "event_time",
    "latitude",
    "longitude",
    "depth_km",
    "magnitude",
    "depthError",
    "rms",
]

print(
    ak.nlargest(25, "depthError")[columns]
    .to_string(index=False)
)

print("\nDepthError statistics by year:")

ak["event_year"] = pd.to_datetime(
    ak["event_time"], utc=True
).dt.year

year_summary = ak.groupby("event_year").agg(
    events=("event_id", "count"),
    median_depthError=("depthError", "median"),
    maximum_depthError=("depthError", "max"),
    above_100=("depthError", lambda x: (x > 100).sum()),
)

print(year_summary.to_string())

print("\nAnalysis completed.")

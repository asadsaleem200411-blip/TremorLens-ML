
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "usgs_with_quality.csv"

df = pd.read_csv(DATA_PATH, low_memory=False)

df["event_time"] = pd.to_datetime(df["event_time"], utc=True)
df["event_year"] = df["event_time"].dt.year

print("=" * 75)
print("ML FEATURE INSPECTION")
print("=" * 75)

print("\nDATASET")
print("Shape:", df.shape)
print("Year range:", df["event_year"].min(), "to", df["event_year"].max())

print("\nEVENT COUNTS BY YEAR")
print(df.groupby("event_year").size().to_string())

categorical_features = [
    "mag_type",
    "net",
    "locationSource",
    "magSource",
    "status",
    "alert",
]

print("\nCATEGORICAL FEATURE ANALYSIS")

for column in categorical_features:
    print(f"\n{column}")
    print("Unique values:", df[column].nunique(dropna=True))
    print("Missing:", df[column].isna().sum())
    print(df[column].value_counts(dropna=False).head(15).to_string())

numeric_features = [
    "latitude",
    "longitude",
    "depth_km",
    "magnitude",
    "felt",
    "cdi",
    "mmi",
    "tsunami",
    "sig",
    "nst",
    "dmin",
    "rms",
    "gap",
    "depthError",
    "horizontalError",
    "magError",
    "magNst",
]

print("\nNUMERIC FEATURE SUMMARY")
print(
    df[numeric_features]
    .describe(
        percentiles=[
            0.01, 0.05, 0.25, 0.50,
            0.75, 0.95, 0.99
        ]
    )
    .T
    .to_string()
)

print("\nTARGET CHECKS")
print("Minimum depth:", df["depth_km"].min())
print("Maximum depth:", df["depth_km"].max())
print("Negative depths:", (df["depth_km"] < 0).sum())
print("Zero depths:", (df["depth_km"] == 0).sum())

print("\nFEATURE AVAILABILITY")
for column in numeric_features:
    if column != "depth_km":
        available = df[column].notna().sum()
        percentage = df[column].notna().mean() * 100

        print(
            f"{column:20s} "
            f"{available:8,d} available "
            f"({percentage:6.2f}%)"
        )

print("\nINSPECTION COMPLETED")


from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "data" / "processed" / "usgs_with_quality.csv"

df = pd.read_csv(PATH, low_memory=False)

print("=" * 75)
print("NETWORK QUALITY ANOMALY ANALYSIS")
print("=" * 75)

# Network-level quality statistics.
summary = df.groupby("net").agg(
    total_events=("event_id", "count"),
    rms_missing=("rms", lambda x: x.isna().sum()),
    rms_negative=("rms", lambda x: (x < 0).sum()),
    rms_over_10=("rms", lambda x: (x > 10).sum()),
    depthError_missing=("depthError", lambda x: x.isna().sum()),
    depthError_negative=("depthError", lambda x: (x < 0).sum()),
    depthError_over_100=("depthError", lambda x: (x > 100).sum()),
    depthError_median=("depthError", "median"),
    depthError_max=("depthError", "max"),
)

summary["rms_negative_pct"] = (
    summary["rms_negative"] / summary["total_events"] * 100
)

summary["depthError_over_100_pct"] = (
    summary["depthError_over_100"] / summary["total_events"] * 100
)

summary = summary.sort_values("total_events", ascending=False)

print("\nNETWORK SUMMARY")
print(summary.to_string())

# Detailed Alaska records.
ak = df[df["net"] == "ak"]

print("\n" + "=" * 75)
print("ALASKA NETWORK")
print("=" * 75)

print("Total events:", len(ak))

print("\nRMS distribution:")
print(ak["rms"].describe().to_string())

print("\nDepth error distribution:")
print(
    ak["depthError"]
    .describe(percentiles=[0.5, 0.9, 0.95, 0.99])
    .to_string()
)

print("\nMost common depthError values:")
print(ak["depthError"].value_counts(dropna=False).head(15).to_string())

print("\nRecords with negative RMS:")
print(
    ak.loc[ak["rms"] < 0, [
        "event_id", "event_time", "depth_km",
        "magnitude", "rms", "depthError"
    ]].to_string(index=False)
)

print("\nRecords with RMS above 10:")
print(
    df.loc[df["rms"] > 10, [
        "event_id", "event_time", "net",
        "depth_km", "magnitude", "rms", "depthError"
    ]].to_string(index=False)
)

# Save summary.
out = ROOT / "data" / "processed" / "numeric_anomaly_audit"
out.mkdir(parents=True, exist_ok=True)

summary.to_csv(out / "network_quality_anomaly_summary.csv")

print("\nSaved network summary.")

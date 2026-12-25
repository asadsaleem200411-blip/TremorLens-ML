
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

PROCESSED_PATH = ROOT / "data" / "processed" / "usgs_with_quality.csv"
USGS_PATH = ROOT / "data" / "raw" / "usgs_events.csv"
QUALITY_PATH = ROOT / "data" / "raw" / "usgs_quality_fields.csv"

processed = pd.read_csv(PROCESSED_PATH, low_memory=False)
usgs = pd.read_csv(USGS_PATH, low_memory=False)
quality = pd.read_csv(QUALITY_PATH, low_memory=False)

print("=" * 75)
print("EXTREME RECORD SOURCE VERIFICATION")
print("=" * 75)

print("\nSOURCE FILE COLUMNS")
print("USGS:", usgs.columns.tolist())
print("QUALITY:", quality.columns.tolist())

# Select suspicious records.
conditions = (
    (processed["rms"] < 0)
    | (processed["rms"] > 10)
    | (processed["depthError"] < 0)
    | (processed["depthError"] > 100)
)

suspects = processed.loc[conditions].copy()

# Compare with original USGS export.
usgs_columns = [
    "event_id",
    "depth_km",
    "magnitude",
    "rms",
    "nst",
    "gap",
    "dmin",
]

usgs_comparison = suspects[["event_id"]].merge(
    usgs[usgs_columns],
    on="event_id",
    how="left",
    suffixes=("_processed", "_source"),
    validate="one_to_one",
)

# Compare with original quality export.
quality_comparison = suspects[["event_id"]].merge(
    quality,
    on="event_id",
    how="left",
    suffixes=("_processed", "_source"),
    validate="one_to_one",
)

print("\n" + "=" * 75)
print("SUSPICIOUS RECORDS: PROCESSED VS ORIGINAL USGS")
print("=" * 75)

print(usgs_comparison.to_string(index=False))

print("\n" + "=" * 75)
print("SUSPICIOUS RECORDS: ORIGINAL QUALITY EXPORT")
print("=" * 75)

print(quality_comparison.to_string(index=False))

# Verify source agreement for RMS.
rms_check = suspects[["event_id", "rms"]].merge(
    usgs[["event_id", "rms"]],
    on="event_id",
    how="left",
    suffixes=("_processed", "_source"),
    validate="one_to_one",
)

rms_equal = (
    rms_check["rms_processed"].eq(rms_check["rms_source"])
    | (
        rms_check["rms_processed"].isna()
        & rms_check["rms_source"].isna()
    )
)

print("\n" + "=" * 75)
print("SOURCE CONSISTENCY")
print("=" * 75)

print("Suspicious records:", len(suspects))
print("RMS values matching original export:", int(rms_equal.sum()))
print("RMS values differing:", int((~rms_equal).sum()))

# Save detailed comparisons for reproducibility.
output_dir = ROOT / "data" / "processed" / "numeric_anomaly_audit"
output_dir.mkdir(parents=True, exist_ok=True)

usgs_comparison.to_csv(
    output_dir / "extreme_usgs_source_comparison.csv",
    index=False,
)

quality_comparison.to_csv(
    output_dir / "extreme_quality_source_comparison.csv",
    index=False,
)

print("\nSaved source comparison files to:")
print(output_dir)

print("\nInspection completed.")

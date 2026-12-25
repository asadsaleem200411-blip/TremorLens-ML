
import pandas as pd

# Load original datasets
usgs = pd.read_csv("data/raw/usgs_events.csv")
quality = pd.read_csv("data/raw/usgs_quality_fields.csv")

print("USGS records:", len(usgs))
print("Quality records:", len(quality))

# Merge using event_id
merged = usgs.merge(
    quality,
    on="event_id",
    how="left",
    validate="one_to_one",
    indicator=True
)

# Verify matching
print("\nMERGE AUDIT")
print("Total merged records:", len(merged))
print("Matched records:", (merged["_merge"] == "both").sum())
print("Unmatched records:", (merged["_merge"] == "left_only").sum())

# Show unmatched event IDs
print("\nUnmatched events:")
print(
    merged.loc[
        merged["_merge"] == "left_only",
        ["event_id", "depth_km"]
    ].to_string(index=False)
)

# Remove only the temporary merge indicator
merged = merged.drop(columns=["_merge"])

# Save processed dataset
output_path = "data/processed/usgs_with_quality.csv"
merged.to_csv(output_path, index=False)

print("\nSaved:", output_path)
print("Final shape:", merged.shape)

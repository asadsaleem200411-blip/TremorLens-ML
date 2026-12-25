import pandas as pd

file = "data/processed/catalogue_matching/matched_events.csv"

df = pd.read_csv(file, nrows=5)

print("=" * 60)
print("MATCHED EVENTS CSV CHECK")
print("=" * 60)

print("\nShape (first 5 rows):", df.shape)

print("\nAvailable columns:")
for col in df.columns:
    print("-", col)

print("\nDepth columns:")
depth_columns = [
    col for col in df.columns
    if "depth" in col.lower()
]

print(depth_columns)

print("\nSample depth values:")
if depth_columns:
    print(df[depth_columns].to_string(index=False))
else:
    print("No depth columns found!")
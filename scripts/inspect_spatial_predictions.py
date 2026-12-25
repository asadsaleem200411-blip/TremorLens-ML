
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

FILES = [
    "reports/spatial_validation/experiment_A_random_forest_spatial_oof_predictions.csv",
    "reports/spatial_validation/spatial_baseline_oof_predictions.csv",
    "reports/spatial_validation/buffered_validation/buffered_100km_oof_predictions.csv",
    "reports/spatial_validation/buffered_validation_250km/buffered_250km_oof_predictions.csv",
]


def main():

    print("=" * 75)
    print("TREMORLENS ML - SPATIAL PREDICTION FILE INSPECTION")
    print("=" * 75)

    found = 0
    missing = 0

    for relative_file in FILES:

        path = ROOT / relative_file

        print("\n" + "=" * 75)
        print(relative_file)
        print("=" * 75)

        if not path.exists():
            print("FILE NOT FOUND")
            missing += 1
            continue

        try:
            df = pd.read_csv(path, nrows=5)

        except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
            print("FILE READ ERROR:", exc)
            continue

        found += 1

        if df.empty:
            print("WARNING: File contains no data rows.")
            continue

        print("Columns:", list(df.columns))
        print("\nFirst three records:")
        print(df.head(3).to_string(index=False))

    print("\n" + "=" * 75)
    print("INSPECTION SUMMARY")
    print("=" * 75)

    print("Files found:", found)
    print("Files missing:", missing)
    print("Final temporal test accessed: False")
    print("Model training performed: False")


if __name__ == "__main__":
    main()

"""Print the data checks used to validate the Day 1 input."""

from pathlib import Path

import pandas as pd

from fraud_detection.data import (
    REQUIRED_COLUMNS,
    TARGET_COLUMN,
    TIME_COLUMN,
    chronological_split,
    load_transactions,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "creditcard.csv"


def main() -> None:
    frame = load_transactions(DATA_PATH)
    train, validation, test = chronological_split(frame)
    partitions = {"train": train, "validation": validation, "test": test}
    signatures = {
        name: set(pd.util.hash_pandas_object(part[REQUIRED_COLUMNS], index=False))
        for name, part in partitions.items()
    }

    print(f"Rows: {len(frame):,}")
    print(f"Columns: {len(frame.columns)}")
    print(f"Fraud cases: {int(frame[TARGET_COLUMN].sum()):,}")
    print(f"Fraud rate: {frame[TARGET_COLUMN].mean():.4%}")
    print(f"Missing cells: {int(frame.isna().sum().sum()):,}")
    print(f"Duplicate rows: {int(frame.duplicated().sum()):,}")
    print(f"Time already ordered: {frame[TIME_COLUMN].is_monotonic_increasing}")
    print(
        "Exact duplicate rows crossing partitions: "
        f"train/validation={len(signatures['train'] & signatures['validation'])}, "
        f"validation/test={len(signatures['validation'] & signatures['test'])}, "
        f"train/test={len(signatures['train'] & signatures['test'])}"
    )
    print("\nChronological partitions:")
    for name, part in (("train", train), ("validation", validation), ("test", test)):
        print(
            f"  {name:10s} rows={len(part):>7,}  "
            f"frauds={int(part[TARGET_COLUMN].sum()):>4,}  "
            f"rate={part[TARGET_COLUMN].mean():.4%}  "
            f"time={part[TIME_COLUMN].min():.0f}..{part[TIME_COLUMN].max():.0f}"
        )


if __name__ == "__main__":
    main()

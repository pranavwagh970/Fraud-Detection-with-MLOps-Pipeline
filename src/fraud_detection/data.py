"""Dataset loading and chronological splitting helpers."""

from pathlib import Path

import pandas as pd

TARGET_COLUMN = "Class"
TIME_COLUMN = "Time"
PCA_COLUMNS = [f"V{i}" for i in range(1, 29)]
FEATURE_COLUMNS = [TIME_COLUMN, *PCA_COLUMNS, "Amount"]
REQUIRED_COLUMNS = [*FEATURE_COLUMNS, TARGET_COLUMN]


def load_transactions(path: str | Path) -> pd.DataFrame:
    """Load the raw CSV and validate the expected ULB feature schema."""
    frame = pd.read_csv(path)
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    frame = frame.loc[:, REQUIRED_COLUMNS].copy()
    frame[TARGET_COLUMN] = pd.to_numeric(frame[TARGET_COLUMN], errors="raise").astype("int8")
    return frame


def chronological_split(
    frame: pd.DataFrame,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Sort by elapsed transaction time and return train, validation, and test."""
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("train_fraction + validation_fraction must be less than 1")
    if frame.empty:
        raise ValueError("Cannot split an empty dataset")

    ordered = frame.sort_values(TIME_COLUMN, kind="stable").reset_index(drop=True)
    time_group_starts = ordered.groupby(TIME_COLUMN, sort=False).head(1).index.to_numpy()
    boundaries = time_group_starts[1:]

    train_target = int(len(ordered) * train_fraction)
    train_candidates = boundaries
    if len(train_candidates) == 0:
        raise ValueError("Not enough distinct timestamps to create chronological partitions")
    train_end = int(train_candidates[(abs(train_candidates - train_target)).argmin()])

    validation_target = int(len(ordered) * (train_fraction + validation_fraction))
    validation_candidates = boundaries[boundaries > train_end]
    if len(validation_candidates) == 0:
        raise ValueError("Not enough distinct timestamps to create three partitions")
    validation_end = int(
        validation_candidates[(abs(validation_candidates - validation_target)).argmin()]
    )

    train = ordered.iloc[:train_end].copy()
    validation = ordered.iloc[train_end:validation_end].copy()
    test = ordered.iloc[validation_end:].copy()
    if not (
        train[TIME_COLUMN].max() < validation[TIME_COLUMN].min()
        and validation[TIME_COLUMN].max() < test[TIME_COLUMN].min()
    ):
        raise RuntimeError("Chronological partitions must not share timestamp values")
    return train, validation, test

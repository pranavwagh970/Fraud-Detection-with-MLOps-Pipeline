"""Fetch the public ULB credit-card fraud data from OpenML."""

from pathlib import Path

from sklearn.datasets import fetch_openml

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
DATA_PATH = DATA_DIR / "creditcard.csv"
CACHE_DIR = ROOT / "data" / "cache"
OPENML_DATA_ID = 43627


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    if DATA_PATH.exists():
        print(f"Dataset already exists: {DATA_PATH}")
        print("Delete it manually only if you want to fetch a fresh copy.")
        return

    print(f"Fetching OpenML dataset {OPENML_DATA_ID}; this may take a few minutes.")
    dataset = fetch_openml(
        data_id=OPENML_DATA_ID,
        as_frame=True,
        target_column=None,
        data_home=CACHE_DIR,
        parser="auto",
    )
    frame = dataset.frame
    if frame is None:
        raise RuntimeError("OpenML did not return a DataFrame.")
    if "Class" not in frame.columns:
        raise RuntimeError(f"Expected target column 'Class'; got {list(frame.columns)}")

    frame.to_csv(DATA_PATH, index=False)
    print(f"Saved {len(frame):,} rows and {len(frame.columns)} columns to {DATA_PATH}")


if __name__ == "__main__":
    main()

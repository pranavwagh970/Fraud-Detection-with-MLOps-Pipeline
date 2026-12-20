"""Report feature drift for supplied CSVs or run the local demonstration."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_detection.data import FEATURE_COLUMNS, PCA_COLUMNS, chronological_split, load_transactions

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_SIZE = 3000
MONITORED_COLUMNS = [column for column in FEATURE_COLUMNS if column != "Time"]


def read_batch(path: Path) -> pd.DataFrame:
    """Read the monitored features from a CSV without requiring labels."""
    frame = pd.read_csv(path, usecols=MONITORED_COLUMNS)[MONITORED_COLUMNS]
    frame = frame.apply(pd.to_numeric, errors="raise")
    if len(frame) < 2 or not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError(f"{path} must contain at least two rows of finite numeric features.")
    return frame


def demo_batches() -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict]:
    from fraud_detection.scoring import FraudScorer

    frame = load_transactions(ROOT / "data" / "raw" / "creditcard.csv")
    train, _, _ = chronological_split(frame)
    if len(train) < 2 * SAMPLE_SIZE:
        raise ValueError("Training data is too small for two disjoint samples.")
    indices = np.random.default_rng(42).choice(len(train), 2 * SAMPLE_SIZE, replace=False)
    reference = train.iloc[indices[:SAMPLE_SIZE]][MONITORED_COLUMNS].reset_index(drop=True)
    normal = train.iloc[indices[SAMPLE_SIZE:]][MONITORED_COLUMNS].reset_index(drop=True)

    scorer = FraudScorer.load(ROOT / "artifacts" / "serving")
    names = list(scorer.preprocessing.get_feature_names_out())
    importance = dict(zip(names, scorer.model.feature_importances_, strict=True))
    shifted_pca = sorted(PCA_COLUMNS, key=lambda name: importance[name], reverse=True)[:4]
    shifted = normal.copy()
    shifted["Amount"] = shifted["Amount"] * 3 + 100
    for name in shifted_pca:
        shifted[name] += 4 * reference[name].std()

    return reference, {"normal": normal, "shifted": shifted}, {
        "reference_source": "chronological training partition, disjoint samples, seed 42",
        "model_version": scorer.metadata["model_version"],
        "shifted_features": ["Amount", *shifted_pca],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, help="Reference CSV with V1–V28 and Amount")
    parser.add_argument("--current", type=Path, help="Incoming batch CSV with V1–V28 and Amount")
    parser.add_argument("--output-dir", type=Path, help="Directory for local reports")
    parser.add_argument("--drift-share", type=float, default=0.10, help="Fraction of features required for dataset drift")
    args = parser.parse_args()
    if bool(args.reference) != bool(args.current):
        parser.error("Supply both --reference and --current, or neither for the demo.")
    if not 0 < args.drift_share <= 1:
        parser.error("--drift-share must be greater than 0 and at most 1.")

    os.environ["DO_NOT_TRACK"] = "1"
    from evidently import Report
    from evidently.presets import DataDriftPreset

    if args.reference:
        reference = read_batch(args.reference)
        batches = {"current": read_batch(args.current)}
        context = {"reference_source": "user-provided CSV"}
        output = args.output_dir or ROOT / "reports" / "incoming"
    else:
        reference, batches, context = demo_batches()
        output = args.output_dir or ROOT / "reports"
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "reference_rows": len(reference),
        **context,
        "dataset_drift_share_threshold": args.drift_share,
        "batches": {},
    }
    for label, batch in batches.items():
        report = Report([DataDriftPreset(columns=MONITORED_COLUMNS, drift_share=args.drift_share)], include_tests=True)
        snapshot = report.run(current_data=batch, reference_data=reference)
        snapshot.save_html(str(output / f"drift-{label}.html"))
        snapshot.save_json(str(output / f"drift-{label}.json"))
        prefix = "Value Drift for column "
        statuses = {
            test.name.removeprefix(prefix): test.status.value
            for test in snapshot.tests_results
            if test.name.startswith(prefix)
        }
        if set(statuses) != set(MONITORED_COLUMNS) or any(
            status not in ("SUCCESS", "FAIL") for status in statuses.values()
        ):
            raise RuntimeError("Evidently did not return a valid drift test for every feature.")
        drifted = sorted(name for name, status in statuses.items() if status == "FAIL")
        summary["batches"][label] = {
            "rows": len(batch),
            "drifted_features": drifted,
            "drifted_count": len(drifted),
            "feature_count": len(MONITORED_COLUMNS),
            "dataset_drift": len(drifted) / len(MONITORED_COLUMNS) >= args.drift_share,
        }
        print(f"{label}: {len(drifted)}/{len(MONITORED_COLUMNS)} features drifted", flush=True)
    (output / "drift-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Reports written to {output}")


if __name__ == "__main__":
    main()

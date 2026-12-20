"""Evaluate the frozen candidate once on the chronological test partition."""

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from sklearn.metrics import average_precision_score, confusion_matrix

from fraud_detection.data import FEATURE_COLUMNS, TARGET_COLUMN, chronological_split, load_transactions
from fraud_detection.scoring import FraudScorer

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "final-evaluation.json"
DATASET = ROOT / "data" / "raw" / "creditcard.csv"


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    if REPORT.exists():
        raise FileExistsError(f"Final report already exists at {REPORT}. Preserve it to avoid repeated holdout use.")
    os.environ["MLFLOW_ENABLE_TELEMETRY"] = "false"
    import mlflow
    from mlflow.tracking import MlflowClient

    scorer = FraudScorer.load(ROOT / "artifacts" / "serving")
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    run = MlflowClient().get_run(scorer.metadata["source_run_id"])
    dataset_hash = file_digest(DATASET)
    if run.data.tags.get("dataset_sha256") != dataset_hash:
        raise ValueError("Dataset differs from the one used to train the candidate.")
    threshold = float(scorer.metadata["threshold"])
    if abs(run.data.metrics["val_threshold"] - threshold) > 1e-12:
        raise ValueError("Serving threshold differs from the recorded validation threshold.")

    _, _, test = chronological_split(load_transactions(DATASET))
    features = scorer.preprocessing.transform(test[FEATURE_COLUMNS])
    scores = scorer.model.predict_proba(features)[:, 1]
    labels = test[TARGET_COLUMN].to_numpy()
    predictions = (scores >= threshold).astype(int)
    tn, fp, fn, tp = (int(value) for value in confusion_matrix(labels, predictions, labels=[0, 1]).ravel())
    result = {
        "evaluated_at_utc": datetime.now(UTC).isoformat(),
        "dataset_sha256": dataset_hash,
        "model_name": scorer.metadata["model_name"],
        "model_version": scorer.metadata["model_version"],
        "source_run_id": scorer.metadata["source_run_id"],
        "threshold_source": "validation partition",
        "threshold": threshold,
        "test_rows": len(test),
        "fraud_cases": int(labels.sum()),
        "average_precision": float(average_precision_score(labels, scores)),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "review_count": tp + fp,
        "review_rate": (tp + fp) / len(test),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
    }
    REPORT.parent.mkdir(exist_ok=True)
    with REPORT.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

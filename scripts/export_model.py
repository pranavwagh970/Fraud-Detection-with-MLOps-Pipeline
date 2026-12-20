"""Export the registered candidate into a standalone XGBoost serving bundle."""

import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("MLFLOW_ENABLE_TELEMETRY", "false")

import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from xgboost import XGBClassifier

from fraud_detection.data import FEATURE_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE_PATH = ROOT / "artifacts" / "candidate.json"
OUTPUT_DIR = ROOT / "artifacts" / "serving"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    candidate = json.loads(CANDIDATE_PATH.read_text(encoding="utf-8"))
    if candidate["feature_columns"] != FEATURE_COLUMNS:
        raise ValueError("Candidate feature order does not match the project schema.")
    threshold = float(candidate["threshold"])
    if not 0 <= threshold <= 1:
        raise ValueError("Candidate threshold must be between 0 and 1.")

    tracking_uri = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    client = MlflowClient()
    model_name = candidate["registered_model"]
    model_version = candidate["registered_version"]
    registered = client.get_model_version(model_name, model_version)
    source_run = registered.tags.get("source_run_id") or registered.run_id
    if source_run != candidate["run_id"]:
        raise ValueError("Registered model does not match the candidate run.")

    model_uri = f"models:/{model_name}/{model_version}"
    pipeline = mlflow.sklearn.load_model(model_uri)
    preprocessor = pipeline.named_steps["preprocessing"]
    estimator = pipeline.named_steps["model"]
    if not isinstance(estimator, XGBClassifier):
        raise TypeError("The current serving bundle requires an XGBoost candidate.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    preprocessing_path = OUTPUT_DIR / "preprocessing.joblib"
    model_path = OUTPUT_DIR / "model.ubj"
    joblib.dump(preprocessor, preprocessing_path, compress=3)
    estimator.save_model(model_path)
    metadata = {
        "model_name": model_name,
        "model_version": str(model_version),
        "source_run_id": candidate["run_id"],
        "config_name": candidate["config_name"],
        "threshold": threshold,
        "feature_columns": FEATURE_COLUMNS,
        "files_sha256": {
            "preprocessing.joblib": sha256(preprocessing_path),
            "model.ubj": sha256(model_path),
        },
        "package_versions": {
            package: version(package)
            for package in ("numpy", "pandas", "scikit-learn", "joblib", "xgboost")
        },
    }
    (OUTPUT_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Exported {model_name} version {model_version} to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

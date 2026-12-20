"""Run and register the Day 2 experiments using local MLflow storage."""

import argparse
import hashlib
import json
import os
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

os.environ.setdefault("MLFLOW_ENABLE_TELEMETRY", "false")

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from threadpoolctl import threadpool_limits

from fraud_detection import data, evaluation, training
from fraud_detection.data import FEATURE_COLUMNS, TARGET_COLUMN, chronological_split, load_transactions
from fraud_detection.evaluation import validation_metrics
from fraud_detection.training import build_pipeline, experiment_configs

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "creditcard.csv"
OUTPUT_DIR = ROOT / "artifacts"
MODEL_NAME = "fraud-triage"
PACKAGES = (
    "mlflow",
    "numpy",
    "pandas",
    "scikit-learn",
    "imbalanced-learn",
    "xgboost",
    "scipy",
    "joblib",
    "cloudpickle",
)


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def code_digest() -> str:
    digest = hashlib.sha256()
    for path in (Path(__file__), Path(data.__file__), Path(evaluation.__file__), Path(training.__file__)):
        digest.update(path.read_bytes())
    digest.update(json.dumps({package: version(package) for package in PACKAGES}, sort_keys=True).encode())
    return digest.hexdigest()


def configure_mlflow(experiment_name: str) -> tuple[MlflowClient, str]:
    tracking_uri = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
    artifact_dir = ROOT / "mlruns"
    artifact_dir.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    client = MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        experiment_id = client.create_experiment(experiment_name, artifact_location=artifact_dir.as_uri())
    else:
        experiment_id = experiment.experiment_id
    mlflow.set_experiment(experiment_id=experiment_id)
    return client, experiment_id


def finished_runs(client: MlflowClient, experiment_id: str) -> dict:
    runs = client.search_runs([experiment_id], max_results=1000, order_by=["attributes.start_time DESC"])
    result = {}
    for run in runs:
        name = run.data.tags.get("config_name")
        if run.info.status == "FINISHED" and name and run.data.tags.get("model_uri"):
            result.setdefault(name, run)
    return result


def train_run(config, train, validation, positive_weight, review_fraction, dataset_hash, code_hash):
    model = build_pipeline(config, positive_weight)
    parameters = {
        **asdict(config),
        "seed": training.RANDOM_SEED,
        "positive_weight": positive_weight if config.class_weight and config.family == "xgboost" else 1.0,
        "review_fraction": review_fraction,
        "train_rows": len(train),
        "validation_rows": len(validation),
        "xgb_estimators": 120 if config.family == "xgboost" else 0,
    }
    with mlflow.start_run(run_name=config.name):
        mlflow.set_tags({"config_name": config.name, "dataset_sha256": dataset_hash, "code_sha256": code_hash})
        mlflow.log_params(parameters)
        started = perf_counter()
        with threadpool_limits(limits=4):
            model.fit(train[FEATURE_COLUMNS], train[TARGET_COLUMN])
            scores = model.predict_proba(validation[FEATURE_COLUMNS])[:, 1]
        fit_seconds = perf_counter() - started
        metrics, tradeoffs = validation_metrics(validation[TARGET_COLUMN], scores, review_fraction)
        mlflow.log_metrics({f"val_{key}": float(value) for key, value in metrics.items()})
        mlflow.log_metric("fit_and_score_seconds", fit_seconds)
        mlflow.log_dict({"review_points": tradeoffs}, "validation/review_points.json")

        example = pd.DataFrame([{column: 0.0 for column in FEATURE_COLUMNS}], columns=FEATURE_COLUMNS)
        model_info = mlflow.sklearn.log_model(
            model,
            name="pipeline",
            serialization_format="cloudpickle",
            input_example=example,
            signature=infer_signature(example, model.predict_proba(example)),
            pip_requirements=[f"{package}=={version(package)}" for package in PACKAGES],
            pyfunc_predict_fn="predict_proba",
        )
        mlflow.set_tag("model_uri", model_info.model_uri)
        print(
            f"  AP={metrics['average_precision']:.4f}  "
            f"precision={metrics['precision']:.3f}  recall={metrics['recall']:.3f}  "
            f"FP={metrics['false_positives']}  FN={metrics['false_negatives']}  "
            f"time={fit_seconds:.1f}s",
            flush=True,
        )


def save_selection(client: MlflowClient, runs: dict, experiment_name: str, review_fraction: float) -> None:
    if not runs:
        raise RuntimeError("No completed runs are available for selection.")

    ordered = sorted(
        runs.values(),
        key=lambda run: (
            -run.data.metrics["val_average_precision"],
            run.data.metrics["val_false_positives"],
            run.data.tags["config_name"],
        ),
    )
    winner = ordered[0]
    run_id = winner.info.run_id
    model_uri = winner.data.tags["model_uri"]
    existing = next(
        (
            item
            for item in client.search_model_versions(f"name = '{MODEL_NAME}'")
            if item.run_id == run_id or item.tags.get("source_run_id") == run_id
        ),
        None,
    )
    if existing is None:
        existing = mlflow.register_model(model_uri, MODEL_NAME)
        client.set_model_version_tag(MODEL_NAME, existing.version, "source_run_id", run_id)
    client.set_registered_model_alias(MODEL_NAME, "candidate", existing.version)

    OUTPUT_DIR.mkdir(exist_ok=True)
    rows = [
        {
            "config_name": run.data.tags["config_name"],
            "run_id": run.info.run_id,
            **{key: value for key, value in run.data.metrics.items()},
        }
        for run in ordered
    ]
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "validation_summary.csv", index=False)
    candidate = {
        "experiment_name": experiment_name,
        "run_id": run_id,
        "config_name": winner.data.tags["config_name"],
        "model_uri": model_uri,
        "registered_model": MODEL_NAME,
        "registered_version": str(existing.version),
        "review_fraction": review_fraction,
        "threshold": winner.data.metrics["val_threshold"],
        "feature_columns": FEATURE_COLUMNS,
        "validation_metrics": {key: value for key, value in winner.data.metrics.items()},
    }
    (OUTPUT_DIR / "candidate.json").write_text(json.dumps(candidate, indent=2), encoding="utf-8")
    print(f"Selected {candidate['config_name']} with AP={winner.data.metrics['val_average_precision']:.4f}.")
    print(f"Registered {MODEL_NAME} version {existing.version} with alias candidate.")
    print(f"Summary and candidate metadata saved in {OUTPUT_DIR}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-fraction", type=float, default=0.005, help="Maximum fraction of validation rows to review")
    args = parser.parse_args()
    if not 0 < args.review_fraction < 1:
        parser.error("--review-fraction must be between 0 and 1")
    if not DATA_PATH.is_file():
        parser.error(f"Dataset not found at {DATA_PATH}")

    dataset_hash = file_digest(DATA_PATH)
    code_hash = code_digest()
    experiment_name = f"fraud-day2-{dataset_hash[:10]}-{code_hash[:8]}-r{args.review_fraction:g}"
    client, experiment_id = configure_mlflow(experiment_name)
    previous = finished_runs(client, experiment_id)

    frame = load_transactions(DATA_PATH)
    train, validation, _test = chronological_split(frame)
    del frame, _test
    fraud_count = int(train[TARGET_COLUMN].sum())
    if not fraud_count or fraud_count == len(train) or validation[TARGET_COLUMN].nunique() < 2:
        raise RuntimeError("Training and validation must both contain both classes.")
    positive_weight = (len(train) - fraud_count) / fraud_count
    configs = experiment_configs()
    print(
        f"Experiment {experiment_name}. {len(configs)} configurations, "
        f"{len(train):,} training rows, {len(validation):,} validation rows.",
        flush=True,
    )
    for index, config in enumerate(configs, 1):
        if config.name in previous:
            print(f"[{index}/{len(configs)}] {config.name} already completed.", flush=True)
            continue
        print(f"[{index}/{len(configs)}] Training {config.name}", flush=True)
        train_run(config, train, validation, positive_weight, args.review_fraction, dataset_hash, code_hash)

    completed = finished_runs(client, experiment_id)
    if not all(config.name in completed for config in configs):
        raise RuntimeError("Some configurations have not completed. Run the command again to resume.")
    save_selection(client, {config.name: completed[config.name] for config in configs}, experiment_name, args.review_fraction)


if __name__ == "__main__":
    main()

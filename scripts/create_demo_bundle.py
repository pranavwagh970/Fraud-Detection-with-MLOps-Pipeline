"""Create a small synthetic model bundle for tests and CI image builds only."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import RobustScaler, StandardScaler
from xgboost import XGBClassifier

from fraud_detection.data import FEATURE_COLUMNS, PCA_COLUMNS, TIME_COLUMN


def create_demo_bundle(output_dir: Path) -> None:
    generator = np.random.default_rng(42)
    frame = pd.DataFrame(generator.normal(size=(256, len(PCA_COLUMNS))), columns=PCA_COLUMNS)
    frame[TIME_COLUMN] = generator.uniform(0, 10_000, len(frame))
    frame["Amount"] = generator.lognormal(3, 1, len(frame))
    frame = frame[FEATURE_COLUMNS]
    labels = (frame["V1"] + frame["V2"] > 1).astype(int)
    preprocessing = ColumnTransformer(
        [
            ("time_amount", RobustScaler(), [TIME_COLUMN, "Amount"]),
            ("pca_components", StandardScaler(), PCA_COLUMNS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    features = preprocessing.fit_transform(frame)
    model = XGBClassifier(
        n_estimators=4, max_depth=2, tree_method="hist", n_jobs=1, random_state=42
    ).fit(features, labels)

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessing, output_dir / "preprocessing.joblib", compress=3)
    model.save_model(output_dir / "model.ubj")
    metadata = {
        "model_name": "synthetic-ci-only",
        "model_version": "synthetic",
        "source_run_id": "synthetic",
        "config_name": "synthetic_ci",
        "threshold": 0.5,
        "feature_columns": FEATURE_COLUMNS,
        "files_sha256": {
            name: hashlib.sha256((output_dir / name).read_bytes()).hexdigest()
            for name in ("preprocessing.joblib", "model.ubj")
        },
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    destination = Path(__file__).resolve().parents[1] / "artifacts" / "ci-serving"
    create_demo_bundle(destination)
    print(f"Created synthetic CI bundle at {destination}")

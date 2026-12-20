"""Load the exported model and score transactions without MLflow."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
from xgboost import XGBClassifier

from fraud_detection.data import FEATURE_COLUMNS


@dataclass
class FraudScorer:
    preprocessing: object
    model: XGBClassifier
    metadata: dict

    @classmethod
    def load(cls, bundle_dir: str | Path) -> "FraudScorer":
        directory = Path(bundle_dir)
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        if metadata["feature_columns"] != FEATURE_COLUMNS:
            raise ValueError("Bundle feature order does not match the API schema.")
        if not 0 <= float(metadata["threshold"]) <= 1:
            raise ValueError("Bundle threshold must be between 0 and 1.")
        for name in ("preprocessing.joblib", "model.ubj"):
            actual = hashlib.sha256((directory / name).read_bytes()).hexdigest()
            if actual != metadata["files_sha256"][name]:
                raise ValueError(f"Bundle file checksum does not match for {name}.")
        preprocessing = joblib.load(directory / "preprocessing.joblib")
        model = XGBClassifier(n_jobs=1)
        model.load_model(directory / "model.ubj")
        model.set_params(n_jobs=1)
        return cls(preprocessing=preprocessing, model=model, metadata=metadata)

    def score(self, transaction: dict[str, float]) -> dict:
        frame = pd.DataFrame([transaction], columns=self.metadata["feature_columns"])
        features = self.preprocessing.transform(frame)
        risk_score = float(self.model.predict_proba(features)[0, 1])
        threshold = float(self.metadata["threshold"])
        return {
            "risk_score": risk_score,
            "action": "review" if risk_score >= threshold else "approve",
            "threshold": threshold,
            "model_version": self.metadata["model_version"],
        }

"""Exercise the local pipeline and API with synthetic data only."""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fraud_detection.api import app
from fraud_detection.data import FEATURE_COLUMNS, chronological_split
from fraud_detection.evaluation import review_point
from scripts.create_demo_bundle import create_demo_bundle
from scripts.demo_request import make_transaction
from scripts.monitor_drift import MONITORED_COLUMNS, read_batch


def test_chronological_split_keeps_timestamps_together():
    frame = pd.DataFrame({"Time": [4, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]})
    train, validation, test = chronological_split(frame, 0.6, 0.2)
    assert train["Time"].max() < validation["Time"].min()
    assert validation["Time"].max() < test["Time"].min()
    assert len(train) + len(validation) + len(test) == len(frame)


def test_review_point_keeps_tied_scores_together():
    result = review_point([1, 0, 1, 0], [0.9, 0.9, 0.8, 0.1], 0.25)
    assert result["review_count"] == 0
    assert result["false_negatives"] == 2


def test_monitoring_batch_requires_finite_features(tmp_path):
    path = tmp_path / "batch.csv"
    frame = pd.DataFrame([{column: 1.0 for column in MONITORED_COLUMNS}] * 2)
    frame.to_csv(path, index=False)
    assert list(read_batch(path).columns) == MONITORED_COLUMNS
    frame.loc[0, "V1"] = float("inf")
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="finite"):
        read_batch(path)


@pytest.fixture(scope="module")
def synthetic_bundle(tmp_path_factory):
    directory = tmp_path_factory.mktemp("synthetic-bundle")
    create_demo_bundle(directory)
    return directory


def test_api_with_synthetic_bundle(synthetic_bundle, monkeypatch):
    monkeypatch.setenv("FRAUD_MODEL_DIR", str(synthetic_bundle))
    with TestClient(app) as client:
        assert client.get("/health").json()["model_version"] == "synthetic"
        transaction = make_transaction()
        assert list(transaction) == FEATURE_COLUMNS
        response = client.post("/predict", json=transaction)
        assert response.status_code == 200
        prediction = response.json()
        assert 0 <= prediction["risk_score"] <= 1
        assert prediction["action"] == (
            "review" if prediction["risk_score"] >= prediction["threshold"] else "approve"
        )
        del transaction["V1"]
        assert client.post("/predict", json=transaction).status_code == 422

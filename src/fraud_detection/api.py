"""FastAPI application for the exported fraud model."""

import os
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field, create_model

from fraud_detection.data import FEATURE_COLUMNS
from fraud_detection.scoring import FraudScorer

Transaction = create_model(
    "Transaction",
    __config__=ConfigDict(extra="forbid", allow_inf_nan=False),
    **{
        name: (float, Field(..., ge=0) if name in ("Time", "Amount") else ...)
        for name in FEATURE_COLUMNS
    },
)


class Prediction(BaseModel):
    risk_score: float
    action: Literal["approve", "review"]
    threshold: float
    model_version: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    bundle_dir = os.environ.get("FRAUD_MODEL_DIR", "artifacts/serving")
    app.state.scorer = FraudScorer.load(bundle_dir)
    yield


app = FastAPI(title="Fraud Triage API", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health(request: Request) -> dict[str, str]:
    metadata = request.app.state.scorer.metadata
    return {
        "status": "ok",
        "model_name": metadata["model_name"],
        "model_version": metadata["model_version"],
    }


@app.post("/predict", response_model=Prediction)
def predict(transaction: Transaction, request: Request) -> dict:
    return request.app.state.scorer.score(transaction.model_dump())

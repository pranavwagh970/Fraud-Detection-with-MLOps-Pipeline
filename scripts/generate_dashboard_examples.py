"""Generate reproducible synthetic examples for the dashboard using the exported model."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_detection.data import FEATURE_COLUMNS, PCA_COLUMNS
from fraud_detection.scoring import FraudScorer

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    scorer = FraudScorer.load(ROOT / "artifacts" / "serving")
    random = np.random.default_rng(71)
    count = 4000
    frame = pd.DataFrame(random.normal(size=(count, 28)), columns=PCA_COLUMNS)
    frame["Time"] = random.uniform(1000, 100_000, count)
    frame["Amount"] = random.lognormal(3, 1.1, count)
    frame = frame[FEATURE_COLUMNS].round(4)
    scores = scorer.model.predict_proba(scorer.preprocessing.transform(frame))[:, 1]
    threshold = float(scorer.metadata["threshold"])
    below = np.flatnonzero(scores < threshold)
    above = np.flatnonzero(scores >= threshold)
    if not len(below) or not len(above):
        raise RuntimeError("Synthetic sample did not cover both model actions.")
    chosen = {
        "routine": int(below[np.argmin(abs(scores[below] - 0.001))]),
        "review": int(above[np.argmin(abs(scores[above] - 0.15))]),
    }
    examples = {name: frame.iloc[index].to_dict() for name, index in chosen.items()}
    destination = ROOT / "frontend" / "src" / "examples.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(examples, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote synthetic examples to {destination}")


if __name__ == "__main__":
    main()

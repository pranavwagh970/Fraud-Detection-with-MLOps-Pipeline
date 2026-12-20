"""Fit a first validation-only logistic-regression baseline."""

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from fraud_detection.data import (
    FEATURE_COLUMNS,
    PCA_COLUMNS,
    TARGET_COLUMN,
    TIME_COLUMN,
    chronological_split,
    load_transactions,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "creditcard.csv"
THRESHOLD = 0.50


def main() -> None:
    frame = load_transactions(DATA_PATH)
    train, validation, _test = chronological_split(frame)

    preprocessing = ColumnTransformer(
        transformers=[
            ("time_amount", RobustScaler(), [TIME_COLUMN, "Amount"]),
            ("pca_components", StandardScaler(), PCA_COLUMNS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    model = make_pipeline(
        preprocessing,
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
    )
    model.fit(train[FEATURE_COLUMNS], train[TARGET_COLUMN])

    probabilities = model.predict_proba(validation[FEATURE_COLUMNS])[:, 1]
    predictions = (probabilities >= THRESHOLD).astype("int8")
    tn, fp, fn, tp = confusion_matrix(validation[TARGET_COLUMN], predictions, labels=[0, 1]).ravel()

    print("Validation-only baseline; final test data was not evaluated.")
    print(f"Average precision (AP): {average_precision_score(validation[TARGET_COLUMN], probabilities):.6f}")
    print(f"Threshold: {THRESHOLD:.2f}")
    print(f"Precision: {precision_score(validation[TARGET_COLUMN], predictions, zero_division=0):.4f}")
    print(f"Recall: {recall_score(validation[TARGET_COLUMN], predictions, zero_division=0):.4f}")
    print(f"Validation confusion counts: TN={tn:,}, FP={fp:,}, FN={fn:,}, TP={tp:,}")


if __name__ == "__main__":
    main()

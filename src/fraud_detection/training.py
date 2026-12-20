"""Reproducible model configurations for the Day 2 experiment."""

import os
from dataclasses import dataclass

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler, StandardScaler
from xgboost import XGBClassifier

from fraud_detection.data import PCA_COLUMNS, TIME_COLUMN

RANDOM_SEED = 42


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    family: str
    class_weight: bool = False
    c: float = 1.0
    depth: int = 3
    learning_rate: float = 0.1
    smote_ratio: float = 0.0


def experiment_configs() -> list[ExperimentConfig]:
    configs = [ExperimentConfig("lr_unweighted", "logistic")]
    configs.extend(
        ExperimentConfig(f"lr_balanced_c{c:g}", "logistic", class_weight=True, c=c)
        for c in (0.1, 1.0, 10.0)
    )
    configs.extend(
        ExperimentConfig(f"xgb_d{depth}_{weight}", "xgboost", class_weight=weight == "balanced", depth=depth)
        for depth in (3, 5, 7)
        for weight in ("unweighted", "balanced")
    )
    configs.extend(
        ExperimentConfig(
            f"xgb_smote_d{depth}_lr{rate:g}_r{ratio:g}",
            "xgboost",
            depth=depth,
            learning_rate=rate,
            smote_ratio=ratio,
        )
        for depth in (3, 5)
        for rate in (0.05, 0.1)
        for ratio in (0.05, 0.1)
    )
    return configs


def build_pipeline(config: ExperimentConfig, positive_weight: float) -> Pipeline:
    preprocessing = ColumnTransformer(
        transformers=[
            ("time_amount", RobustScaler(), [TIME_COLUMN, "Amount"]),
            ("pca_components", StandardScaler(), PCA_COLUMNS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    sampler = (
        SMOTE(sampling_strategy=config.smote_ratio, random_state=RANDOM_SEED, k_neighbors=5)
        if config.smote_ratio
        else "passthrough"
    )
    if config.family == "logistic":
        estimator = LogisticRegression(
            C=config.c,
            class_weight="balanced" if config.class_weight else None,
            max_iter=1000,
            random_state=RANDOM_SEED,
        )
    elif config.family == "xgboost":
        estimator = XGBClassifier(
            n_estimators=120,
            max_depth=config.depth,
            learning_rate=config.learning_rate,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=positive_weight if config.class_weight else 1.0,
            tree_method="hist",
            eval_metric="logloss",
            n_jobs=min(4, os.cpu_count() or 1),
            random_state=RANDOM_SEED,
        )
    else:
        raise ValueError(f"Unknown model family {config.family}")
    return Pipeline([("preprocessing", preprocessing), ("sampling", sampler), ("model", estimator)])

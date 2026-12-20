"""Validation metrics and review threshold selection."""

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix


def review_point(y_true, scores, review_fraction: float) -> dict[str, float | int]:
    """Maximize frauds caught within a review budget, keeping score ties together."""
    if not 0 < review_fraction < 1:
        raise ValueError("review_fraction must be between 0 and 1")
    labels = np.asarray(y_true, dtype=np.int8)
    scores = np.asarray(scores, dtype=float)
    if len(labels) != len(scores) or not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Expected matching, nonempty labels and finite scores")

    budget = int(len(scores) * review_fraction)
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    cumulative_frauds = np.cumsum(labels[order])
    group_ends = np.r_[np.flatnonzero(sorted_scores[:-1] != sorted_scores[1:]), len(scores) - 1]
    eligible = group_ends[group_ends + 1 <= budget]

    # A threshold just above the highest score sends no transactions for review.
    threshold = float(np.nextafter(sorted_scores[0], np.inf))
    if len(eligible) and cumulative_frauds[eligible].max() > 0:
        # The first maximum uses the fewest reviews among equally good choices.
        best_end = eligible[int(np.argmax(cumulative_frauds[eligible]))]
        threshold = float(sorted_scores[best_end])

    predictions = (scores >= threshold).astype(np.int8)
    tn, fp, fn, tp = (int(value) for value in confusion_matrix(labels, predictions, labels=[0, 1]).ravel())
    return {
        "threshold": threshold,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "review_rate": (tp + fp) / len(labels),
        "review_count": tp + fp,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
    }


def validation_metrics(y_true, scores, review_fraction: float) -> tuple[dict, list[dict]]:
    """Return the primary validation metrics and a range of review capacities."""
    point = review_point(y_true, scores, review_fraction)
    capacities = sorted({0.001, 0.002, review_fraction, 0.01})
    tradeoffs = [
        {"capacity": capacity, **review_point(y_true, scores, capacity)}
        for capacity in capacities
    ]
    metrics = {"average_precision": float(average_precision_score(y_true, scores)), **point}
    return metrics, tradeoffs

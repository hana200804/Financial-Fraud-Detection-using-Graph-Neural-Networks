import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def _validate_inputs(y_true, score) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(y_true)
    scores = np.asarray(score, dtype=np.float64)
    if labels.ndim != 1 or scores.ndim != 1:
        raise ValueError("Labels and scores must be one-dimensional")
    if labels.size != scores.size:
        raise ValueError("Labels and scores must have the same length")
    if not np.isfinite(scores).all():
        raise ValueError("Scores must be finite")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Expected binary labels 0 or 1")
    if np.unique(labels).size != 2:
        raise ValueError("Labels must contain both classes")
    return labels, scores


def compute_metrics(
    y_true, score, threshold: float, max_fpr: float, top_k: int
) -> dict[str, float]:
    labels, scores = _validate_inputs(y_true, score)
    if not isinstance(top_k, (int, np.integer)) or not 1 <= top_k <= scores.size:
        raise ValueError("top_k must be an integer between 1 and the number of samples")
    if not 0 <= max_fpr <= 1:
        raise ValueError("max_fpr must be between 0 and 1")

    predicted = scores >= threshold
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    cutoff_index = scores.size - top_k
    cutoff = np.partition(scores, cutoff_index)[cutoff_index]
    above = scores > cutoff
    tied = scores == cutoff
    expected_hits = labels[above].sum() + (top_k - above.sum()) * labels[tied].mean()

    return {
        "average_precision": float(average_precision_score(labels, scores)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "recall_at_fpr": float(tpr[fpr <= max_fpr].max()),
        "precision_at_k": float(expected_hits / top_k),
    }

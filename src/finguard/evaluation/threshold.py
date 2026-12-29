import numpy as np

from finguard.evaluation.metrics import _validate_inputs


def best_f1_threshold(y_true, score) -> float:
    labels, scores = _validate_inputs(y_true, score)
    order = np.argsort(scores)[::-1]
    ranked_scores = scores[order]
    ends = np.flatnonzero(np.r_[ranked_scores[:-1] != ranked_scores[1:], True])
    true_positives = labels[order].cumsum()[ends]
    f1 = 2 * true_positives / (labels.sum() + ends + 1)

    # Only include complete tie groups. The first maximum uses the highest threshold.
    return float(ranked_scores[ends[f1.argmax()]])

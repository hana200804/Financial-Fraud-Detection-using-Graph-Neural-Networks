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
    group = f1.argmax()
    lowest = ranked_scores[ends[group]]
    if group + 1 == ends.size:
        return float(lowest)
    # Halfway to the next score, so rounding on another machine cannot flip a prediction.
    below = ranked_scores[ends[group + 1]]
    middle = (lowest + below) / 2
    return float(middle if middle > below else lowest)

import numpy as np
import pytest
from sklearn.metrics import f1_score

from finguard.evaluation.metrics import compute_metrics
from finguard.evaluation.threshold import best_f1_threshold


def test_compute_metrics_matches_hand_calculation():
    metrics = compute_metrics([1, 0, 1, 0, 0], [0.9, 0.8, 0.7, 0.6, 0.1], 0.8, 1 / 3, 3)

    # AP averages precision at both positives. Five of six positive-negative pairs rank correctly.
    # The threshold flags one true and one false positive. Top three include both positives.
    assert metrics == pytest.approx(
        {
            "average_precision": (1 + 2 / 3) / 2,
            "f1": 0.5,
            "precision": 0.5,
            "recall": 0.5,
            "roc_auc": 5 / 6,
            "recall_at_fpr": 1.0,
            "precision_at_k": 2 / 3,
        }
    )
    assert all(type(value) is float for value in metrics.values())


def test_recall_at_fpr_includes_observed_points_on_the_boundary():
    labels = [0, 1, 0, 1, 0, 1]
    scores = [0.9, 0.9, 0.8, 0.8, 0.7, 0.7]
    assert compute_metrics(labels, scores, 0.8, 2 / 3, 1)["recall_at_fpr"] == pytest.approx(2 / 3)
    assert compute_metrics(labels, scores, 0.8, 0.01, 1)["recall_at_fpr"] == 0.0


def test_precision_at_k_averages_cutoff_ties_independent_of_row_order():
    labels = np.array([1, 1, 1, 0, 0])
    scores = np.array([0.9, 0.8, 0.8, 0.8, 0.1])
    permuted = [3, 4, 0, 2, 1]
    # One definite positive plus a 2/3 chance of another from the tied group.
    for order in [list(range(5)), permuted]:
        metrics = compute_metrics(labels[order], scores[order], 0.8, 0.01, 2)
        assert metrics["precision_at_k"] == pytest.approx((1 + 2 / 3) / 2)


def test_threshold_and_metrics_compare_float32_scores_as_float64():
    labels = [1, 0]
    scores = np.array([0.7, 0.2], dtype=np.float32)
    assert type(best_f1_threshold(labels, scores)) is float
    threshold = float(scores[0])
    assert compute_metrics(labels, scores, threshold, 0.01, 1)["f1"] == 1.0
    above = np.nextafter(threshold, np.inf)
    assert compute_metrics(labels, scores, above, 0.01, 1)["f1"] == 0.0


def test_best_f1_threshold_chooses_highest_threshold_in_a_tie():
    assert best_f1_threshold([1, 0, 0, 1], [0.9, 0.8, 0.7, 0.6]) == pytest.approx(0.85)


def test_best_f1_threshold_matches_exhaustive_search_with_tied_scores():
    rng = np.random.default_rng(42)
    for _ in range(30):
        labels = np.r_[0, 1, rng.integers(0, 2, size=28)]
        scores = rng.integers(0, 7, size=len(labels)) / 8
        expected = max((f1_score(labels, scores >= value), value) for value in set(scores))[1]
        threshold = best_f1_threshold(labels, scores)
        np.testing.assert_array_equal(scores >= threshold, scores >= expected)


def test_best_f1_threshold_survives_rounding_differences_between_machines():
    scores = np.array([0.9, 0.8, 0.3, 0.1])
    threshold = best_f1_threshold([1, 1, 0, 0], scores)
    for noise in (-1e-7, 1e-7):
        np.testing.assert_array_equal(scores + noise >= threshold, [True, True, False, False])


def test_best_f1_threshold_keeps_the_group_when_no_float_lies_between():
    high, low = np.nextafter(0.5, 1), 0.5
    assert best_f1_threshold([1, 0], [high, low]) == high


@pytest.mark.parametrize(
    ("labels", "scores", "message"),
    [
        ([0, 1], [0.2], "same length"),
        ([0, 1], [0.2, np.nan], "finite"),
        ([0, 1], [0.2, np.inf], "finite"),
        ([0, 1, -1], [0.2, 0.8, 0.5], "binary labels"),
        ([0, 2], [0.2, 0.8], "binary labels"),
        ([0, 0], [0.2, 0.8], "both classes"),
        ([1, 1], [0.2, 0.8], "both classes"),
        ([], [], "both classes"),
        ([[0, 1]], [[0.2, 0.8]], "one-dimensional"),
    ],
)
def test_metrics_and_threshold_reject_invalid_inputs(labels, scores, message):
    with pytest.raises(ValueError, match=message):
        compute_metrics(labels, scores, 0.5, 0.01, 1)
    with pytest.raises(ValueError, match=message):
        best_f1_threshold(labels, scores)


@pytest.mark.parametrize("top_k", [0, 3])
def test_compute_metrics_checks_top_k_bounds(top_k):
    with pytest.raises(ValueError, match="top_k"):
        compute_metrics([0, 1], [0.2, 0.8], 0.5, 0.01, top_k)

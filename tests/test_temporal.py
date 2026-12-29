from __future__ import annotations

import numpy as np
import pytest

from finguard.evaluation.temporal import metrics_by_step


def test_metrics_by_step_matches_hand_calculation_and_sorts_unsorted_input() -> None:
    # Step 30 (unsorted input):
    #   scores = [0.9, 0.7, 0.5, 0.2], y = [1, 0, 1, 0], threshold = 0.5
    #   preds = [1, 1, 1, 0] -> TP=2, FP=1, FN=0
    #   precision = 2/3, recall = 2/2 = 1.0, f1 = 2*(2/3)*1 / (5/3) = 4/5 = 0.8
    #   AP: ranked y = [1, 0, 1, 0] -> precisions at positives = [1/1, 2/3] -> mean = 5/6
    # Step 32:
    #   scores = [0.8, 0.4, 0.1], y = [1, 1, 0], threshold = 0.5
    #   preds = [1, 0, 0] -> TP=1, FP=0, FN=1
    #   precision = 1.0, recall = 0.5, f1 = 2/3
    #   AP: ranked y = [1, 1, 0] -> precisions at positives = [1/1, 2/2] -> mean = 1.0
    time_step = [32, 30, 32, 30, 30, 32, 30]
    y_true = [0, 1, 1, 0, 1, 1, 0]
    score = [0.1, 0.9, 0.8, 0.7, 0.5, 0.4, 0.2]

    df = metrics_by_step(time_step, y_true, score, threshold=0.5)

    assert df.columns.tolist() == [
        "time_step",
        "n",
        "illicit",
        "precision",
        "recall",
        "f1",
        "average_precision",
    ]
    assert df["time_step"].tolist() == [30, 32]

    row30 = df.iloc[0]
    assert row30["n"] == 4
    assert row30["illicit"] == 2
    assert row30["precision"] == pytest.approx(2 / 3)
    assert row30["recall"] == pytest.approx(1.0)
    assert row30["f1"] == pytest.approx(0.8)
    assert row30["average_precision"] == pytest.approx(5 / 6)

    row32 = df.iloc[1]
    assert row32["n"] == 3
    assert row32["illicit"] == 2
    assert row32["precision"] == pytest.approx(1.0)
    assert row32["recall"] == pytest.approx(0.5)
    assert row32["f1"] == pytest.approx(2 / 3)
    assert row32["average_precision"] == pytest.approx(1.0)


def test_metrics_by_step_returns_nan_when_step_has_no_illicit() -> None:
    time_step = [31, 31, 30, 30]
    y_true = [0, 0, 1, 0]
    score = [0.9, 0.1, 0.8, 0.2]

    df = metrics_by_step(time_step, y_true, score, threshold=0.5)

    assert df["time_step"].tolist() == [30, 31]
    row31 = df.iloc[1]
    assert row31["n"] == 2
    assert row31["illicit"] == 0
    for col in ("precision", "recall", "f1", "average_precision"):
        assert np.isnan(row31[col])


def test_metrics_by_step_zero_division_and_invalid_inputs() -> None:
    # No predicted positives at threshold=0.95 -> precision=0, recall=0, f1=0.
    df = metrics_by_step([30, 30], [1, 0], [0.6, 0.2], threshold=0.95)
    assert df.loc[0, "precision"] == 0.0
    assert df.loc[0, "recall"] == 0.0
    assert df.loc[0, "f1"] == 0.0
    assert df.loc[0, "average_precision"] == pytest.approx(1.0)

    with pytest.raises(ValueError):
        metrics_by_step([30, 30], [1, -1], [0.5, 0.2], threshold=0.5)

    with pytest.raises(ValueError):
        metrics_by_step([30], [1, 0], [0.5, 0.2], threshold=0.5)

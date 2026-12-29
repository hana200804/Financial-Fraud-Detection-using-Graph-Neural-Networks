from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, f1_score

from finguard.evaluation.uncertainty import _stratified_weights, paired_bootstrap


def _make_scores_frame() -> pd.DataFrame:
    # 3 test time steps (35, 36, 37), 20 transactions per step (60 total, 50% illicit), 2 seeds.
    rng = np.random.default_rng(123)
    rows = []
    tx_ids = np.arange(1, 61, dtype=np.int64)
    steps = np.repeat([35, 36, 37], 20)
    labels = np.tile([1, 0], 30)

    for seed in (42, 123):
        # Perfect model: illicit=0.9, licit=0.1 (with ties to verify tied-score AP).
        perf_scores = np.where(labels == 1, 0.9, 0.1)
        # Noisy near-random model.
        rand_scores = rng.uniform(0.0, 1.0, size=60)
        for run_name, scores in (
            ("perfect", perf_scores),
            ("perfect_copy", perf_scores),
            ("random", rand_scores),
        ):
            for tx_id, step, lbl, sc in zip(tx_ids, steps, labels, scores):
                rows.append(
                    {
                        "run": run_name,
                        "seed": seed,
                        "tx_id": int(tx_id),
                        "time_step": int(step),
                        "label": int(lbl),
                        "score": float(sc),
                        "threshold": 0.5,
                    }
                )
    return pd.DataFrame(rows)


def test_paired_bootstrap_identical_models_give_exact_zero() -> None:
    frame = _make_scores_frame()

    res = paired_bootstrap(frame, "perfect", "perfect_copy", samples=50, seed=42)

    assert res.columns.tolist() == ["metric", "difference", "low", "high"]
    assert res["metric"].tolist() == ["average_precision", "f1"]
    for col in ("difference", "low", "high"):
        assert (res[col] == 0.0).all()


def test_paired_bootstrap_perfect_beats_random_and_is_deterministic() -> None:
    frame = _make_scores_frame()

    res1 = paired_bootstrap(frame, "perfect", "random", samples=200, seed=42)
    res2 = paired_bootstrap(frame, "perfect", "random", samples=200, seed=42)
    pd.testing.assert_frame_equal(res1, res2)

    # Entire 95% CI must lie strictly above 0 for both AP and F1.
    for _, row in res1.iterrows():
        assert row["low"] > 0.0
        assert row["low"] <= row["difference"] <= row["high"]

    # Point estimate matches direct sklearn average over seeds.
    ap_diffs, f1_diffs = [], []
    for seed in (42, 123):
        a = frame[(frame["run"] == "perfect") & (frame["seed"] == seed)].sort_values("tx_id")
        b = frame[(frame["run"] == "random") & (frame["seed"] == seed)].sort_values("tx_id")
        ap_diffs.append(
            average_precision_score(a["label"], a["score"])
            - average_precision_score(b["label"], b["score"])
        )
        f1_diffs.append(
            f1_score(a["label"], a["score"] >= a["threshold"])
            - f1_score(b["label"], b["score"] >= b["threshold"])
        )
    assert res1.loc[0, "difference"] == pytest.approx(np.mean(ap_diffs), abs=1e-12)
    assert res1.loc[1, "difference"] == pytest.approx(np.mean(f1_diffs), abs=1e-12)


def test_stratified_weights_preserve_per_step_transaction_counts() -> None:
    steps = np.array([35, 35, 35, 36, 36, 36, 36, 36, 37, 37])
    step_groups = [np.flatnonzero(steps == s) for s in np.unique(steps)]
    rng = np.random.default_rng(99)

    for _ in range(50):
        weights = _stratified_weights(step_groups, steps.size, rng)
        assert weights.sum() == steps.size
        for grp in step_groups:
            assert weights[grp].sum() == grp.size


def test_paired_bootstrap_raises_when_sample_has_no_illicit() -> None:
    # Single illicit transaction among 30 total makes a zero-illicit bootstrap draw nearly certain.
    rows = []
    labels = [1] + [0] * 29
    for run_name in ("a", "b"):
        for tx_id, lbl in enumerate(labels, start=1):
            rows.append(
                {
                    "run": run_name,
                    "seed": 42,
                    "tx_id": tx_id,
                    "time_step": 35,
                    "label": lbl,
                    "score": 0.8 if lbl == 1 else 0.2,
                    "threshold": 0.5,
                }
            )
    frame = pd.DataFrame(rows)

    with pytest.raises(ValueError, match="no illicit"):
        paired_bootstrap(frame, "a", "b", samples=50, seed=0)

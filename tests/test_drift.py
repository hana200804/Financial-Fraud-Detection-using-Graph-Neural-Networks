from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finguard.evaluation.drift import psi_by_step


def test_psi_matches_identical_shifted_and_constant_features() -> None:
    base = np.linspace(0.0, 10.0, 100)
    nodes = pd.DataFrame(
        {
            "tx_id": np.arange(300, dtype=np.int64),
            "time_step": [1] * 100 + [2] * 100 + [35] * 100,
            "split": ["train"] * 100 + ["val"] * 100 + ["test"] * 100,
            "same": np.concatenate([base, base, base]),
            "shifted": np.concatenate([base, base, base + 100.0]),
            "const": np.full(300, 3.14),
        }
    )

    df = psi_by_step(nodes, ["same", "shifted", "const"], bins=10)
    assert df.columns.tolist() == ["feature", "time_step", "psi"]

    def get_psi(feat: str, step: int) -> float:
        return float(df.loc[(df["feature"] == feat) & (df["time_step"] == step), "psi"].iloc[0])

    # Identical distribution -> PSI near 0.
    assert get_psi("same", 1) == pytest.approx(0.0, abs=1e-12)
    assert get_psi("same", 2) == pytest.approx(0.0, abs=1e-12)
    assert get_psi("same", 35) == pytest.approx(0.0, abs=1e-12)

    # Shifted entirely to one tail -> very large PSI.
    assert get_psi("shifted", 2) == pytest.approx(0.0, abs=1e-12)
    assert get_psi("shifted", 35) > 2.0

    # Constant feature collapses to a single interval -> PSI exactly 0.
    for step in (1, 2, 35):
        assert get_psi("const", step) == 0.0


def test_psi_bin_edges_do_not_depend_on_test_data() -> None:
    rng = np.random.default_rng(7)
    train_vals = rng.normal(0.0, 1.0, size=200)
    val_vals = rng.normal(0.3, 1.1, size=100)
    test_a = rng.normal(0.0, 1.0, size=100)
    test_b = rng.normal(50.0, 5.0, size=100)

    def make_nodes(test_vals: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "tx_id": np.arange(400, dtype=np.int64),
                "time_step": [1] * 200 + [30] * 100 + [35] * 100,
                "split": ["train"] * 200 + ["val"] * 100 + ["test"] * 100,
                "f1": np.concatenate([train_vals, val_vals, test_vals]),
            }
        )

    psi_a = psi_by_step(make_nodes(test_a), ["f1"], bins=10)
    psi_b = psi_by_step(make_nodes(test_b), ["f1"], bins=10)

    # Changing test data must leave train and val PSI identical (edges come strictly from train).
    non_test_a = psi_a[psi_a["time_step"] < 35].reset_index(drop=True)
    non_test_b = psi_b[psi_b["time_step"] < 35].reset_index(drop=True)
    pd.testing.assert_frame_equal(non_test_a, non_test_b)


def test_psi_works_without_split_column_using_train_steps_1_to_29() -> None:
    base = np.linspace(0.0, 1.0, 50)
    nodes = pd.DataFrame(
        {
            "tx_id": np.arange(100, dtype=np.int64),
            "time_step": [10] * 50 + [40] * 50,
            "f1": np.concatenate([base, base + 20.0]),
        }
    )

    df = psi_by_step(nodes, ["f1"], bins=5)
    psi_train = float(df.loc[df["time_step"] == 10, "psi"].iloc[0])
    psi_test = float(df.loc[df["time_step"] == 40, "psi"].iloc[0])
    assert psi_train == pytest.approx(0.0, abs=1e-12)
    assert psi_test > 2.0

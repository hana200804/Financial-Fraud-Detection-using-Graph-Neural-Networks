"""Compare two review queues by the number of different laundering attempts they reach."""

import numpy as np
import pandas as pd


def attempt_hits(attempt: pd.Series, reviewed: np.ndarray) -> pd.Series:
    """Whether each attempt has at least one reviewed transaction. NONE is not an attempt."""
    named = ~attempt.isin(["", "NONE"])
    return pd.Series(reviewed, index=attempt.index)[named].groupby(attempt[named]).any()


def compare_queues(
    hits_a: pd.DataFrame, hits_b: pd.DataFrame, none_a: float, none_b: float, samples: int, seed: int
) -> dict:
    """Difference in attempts reached (a - b), its 95% CI, and the verdict of the locked protocol.

    hits_* hold one row per attempt and one column per seed. none_* are mean counts over seeds of
    reviewed laundering transactions outside every attempt.
    """
    if not hits_a.index.equals(hits_b.index) or not hits_a.columns.equals(hits_b.columns):
        raise ValueError("Both queues need the same attempts and the same seeds")
    total_a, total_b = hits_a.mean(axis=1).sum(), hits_b.mean(axis=1).sum()
    gap = (hits_a.mean(axis=1) - hits_b.mean(axis=1)).to_numpy()
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, gap.size, size=(samples, gap.size))
    low, high = np.quantile(gap[draws].sum(axis=1), [0.025, 0.975])
    relative = (total_a - total_b) / total_b if total_b else (np.inf if total_a else 0.0)
    return {
        "attempts_a": total_a, "attempts_b": total_b, "difference": total_a - total_b,
        "low": low, "high": high, "relative": relative, "none_a": none_a, "none_b": none_b,
        "better": bool(relative >= 0.05 and low > 0 and none_a >= 0.95 * none_b),
    }

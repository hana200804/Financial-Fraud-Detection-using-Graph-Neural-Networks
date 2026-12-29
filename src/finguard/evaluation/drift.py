from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

# Smoothing constant added to bin proportions to avoid log(0) in PSI.
PSI_EPS = 1e-6


def psi_by_step(
    nodes: pd.DataFrame, columns: Sequence[str], bins: int = 10
) -> pd.DataFrame:
    """Compute per-feature, per-time-step Population Stability Index against train (1-29)."""
    if bins < 1:
        raise ValueError("bins must be at least 1")

    if "split" in nodes.columns:
        train_mask = nodes["split"].eq("train").to_numpy()
    else:
        train_mask = nodes["time_step"].between(1, 29).to_numpy()

    if not train_mask.any():
        raise ValueError("nodes must contain at least one train row")

    steps = nodes["time_step"].to_numpy(dtype=np.int64, copy=False)
    unique_steps = np.unique(steps)
    step_indices = {int(step): np.flatnonzero(steps == step) for step in unique_steps}

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    rows: list[dict[str, object]] = []

    for col in columns:
        values = nodes[col].to_numpy(dtype=np.float64, copy=False)
        train_vals = values[train_mask]
        edges = np.unique(np.quantile(train_vals, quantiles))
        if edges.size >= 2:
            edges = edges.copy()
            edges[0] = -np.inf
            edges[-1] = np.inf

        # Fewer than 3 edges means at most one open interval (-inf, +inf) -> no measurable drift.
        if edges.size < 3:
            for step_int in step_indices:
                rows.append({"feature": col, "time_step": step_int, "psi": 0.0})
            continue

        train_counts, _ = np.histogram(train_vals, bins=edges)
        p = train_counts / float(train_vals.size) + PSI_EPS

        for step_int, idx in step_indices.items():
            step_vals = values[idx]
            step_counts, _ = np.histogram(step_vals, bins=edges)
            q = step_counts / float(step_vals.size) + PSI_EPS
            psi = float(np.sum((q - p) * np.log(q / p)))
            rows.append({"feature": col, "time_step": step_int, "psi": psi})

    return pd.DataFrame(rows, columns=["feature", "time_step", "psi"])

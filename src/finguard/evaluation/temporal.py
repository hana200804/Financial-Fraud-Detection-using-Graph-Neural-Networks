from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

COLUMNS = [
    "time_step",
    "n",
    "illicit",
    "precision",
    "recall",
    "f1",
    "average_precision",
]


def metrics_by_step(
    time_step,
    y_true,
    score,
    threshold: float,
) -> pd.DataFrame:
    """Compute per-time-step classification metrics ordered by ascending time_step."""
    steps = np.asarray(time_step, dtype=np.int64)
    labels = np.asarray(y_true, dtype=np.int64)
    # Cast to float64 so float32 model outputs compare consistently against saved thresholds.
    scores = np.asarray(score, dtype=np.float64)

    if not (steps.ndim == labels.ndim == scores.ndim == 1):
        raise ValueError("time_step, y_true, and score must be 1D")
    if not (len(steps) == len(labels) == len(scores)):
        raise ValueError("time_step, y_true, and score must have the same length")
    if not np.all(np.isfinite(scores)):
        raise ValueError("score must contain only finite values")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("y_true must contain only binary labels 0 and 1")

    thr = float(threshold)
    rows = []
    for step in np.unique(steps):
        mask = steps == step
        y_step = labels[mask]
        s_step = scores[mask]
        n = int(mask.sum())
        n_illicit = int(y_step.sum())

        if n_illicit == 0:
            # Leave metrics undefined instead of 0 so steps without illicit cases do not look like failures.
            rows.append(
                {
                    "time_step": int(step),
                    "n": n,
                    "illicit": 0,
                    "precision": float("nan"),
                    "recall": float("nan"),
                    "f1": float("nan"),
                    "average_precision": float("nan"),
                }
            )
            continue

        preds = (s_step >= thr).astype(np.int64)
        rows.append(
            {
                "time_step": int(step),
                "n": n,
                "illicit": n_illicit,
                "precision": float(precision_score(y_step, preds, zero_division=0)),
                "recall": float(recall_score(y_step, preds, zero_division=0)),
                "f1": float(f1_score(y_step, preds, zero_division=0)),
                "average_precision": float(average_precision_score(y_step, s_step)),
            }
        )

    return pd.DataFrame(rows, columns=COLUMNS)

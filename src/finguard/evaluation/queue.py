"""Daily review queues: which transactions fit the budget and what opening them shows."""

import numpy as np
import pandas as pd

BASE_COLUMNS = ["period", "k", "reviewed", "illicit", "licit", "unknown", "illicit_total"]
ATTEMPT_COLUMNS = ["attempts", "attempts_total", "none", "none_total"]


def _sorted_queue(period, tx_id, score) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Row order by period, falling score, and tx_id, with the bounds of each period."""
    periods, tx_ids, scores = np.asarray(period), np.asarray(tx_id), np.asarray(score, dtype=np.float64)
    if periods.ndim != 1 or not periods.shape == tx_ids.shape == scores.shape:
        raise ValueError("period, tx_id, and score must be 1D with the same length")
    if not np.isfinite(scores).all():
        raise ValueError("score must contain only finite values")
    if pd.MultiIndex.from_arrays([periods, tx_ids]).has_duplicates:
        raise ValueError("Duplicate tx_id within the same period")
    order = np.lexsort((tx_ids, -scores, periods))
    ranked = periods[order]
    starts = np.flatnonzero(np.r_[True, ranked[1:] != ranked[:-1]]) if len(ranked) else np.empty(0, int)
    return scores, order, starts, np.append(starts[1:], len(ranked))[: len(starts)]


def review_rank(period, tx_id, score) -> np.ndarray:
    """1-based rank within each period: score descending, smaller tx_id breaks ties."""
    _, order, starts, ends = _sorted_queue(period, tx_id, score)
    ranks = np.empty(len(order), dtype=np.int64)
    ranks[order] = np.arange(1, len(order) + 1) - np.repeat(starts, ends - starts)
    return ranks


def queue_counts(period, tx_id, label, score, ks, threshold=None, attempt=None) -> pd.DataFrame:
    """One row per period and budget k, with what the opened transactions turn out to be."""
    ks = list(ks)
    if not ks:
        raise ValueError("ks must not be empty")
    if any(isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k <= 0 for k in ks):
        raise ValueError(f"Each k must be a positive integer, got {ks}")
    if len(set(ks)) != len(ks):
        raise ValueError("ks must not contain duplicate values")
    if threshold is not None and not np.isfinite(threshold):
        raise ValueError("threshold must be finite")

    scores, order, starts, ends = _sorted_queue(period, tx_id, score)
    labels = np.asarray(label)
    if labels.shape != scores.shape:
        raise ValueError("label must have the same length as period")
    if labels.size and (labels.dtype.kind not in "iu" or not np.isin(labels, (-1, 0, 1)).all()):
        raise ValueError("label must contain only -1, 0, or 1")
    if attempt is not None:
        attempts = np.asarray(attempt, dtype=object)
        if attempts.shape != scores.shape:
            raise ValueError("attempt must have the same length as period")
        if attempts.size and pd.api.types.infer_dtype(attempts, skipna=False) != "string":
            raise ValueError("attempt must contain only strings")

    periods, rows = np.asarray(period), []
    for start, end in zip(starts, ends):
        queue = order[start:end]
        opened = queue if threshold is None else queue[scores[queue] >= threshold]
        for k in sorted(ks):
            top = opened[:k]
            row = {
                "period": periods[queue[0]],
                "k": k,
                "reviewed": len(top),
                "illicit": np.count_nonzero(labels[top] == 1),
                "licit": np.count_nonzero(labels[top] == 0),
                "unknown": np.count_nonzero(labels[top] == -1),
                "illicit_total": np.count_nonzero(labels[queue] == 1),
            }
            if attempt is not None:
                row |= {
                    "attempts": len(set(attempts[top]) - {"", "NONE"}),
                    "attempts_total": len(set(attempts[queue]) - {"", "NONE"}),
                    "none": np.count_nonzero(attempts[top] == "NONE"),
                    "none_total": np.count_nonzero(attempts[queue] == "NONE"),
                }
            rows.append(row)
    return pd.DataFrame(rows, columns=BASE_COLUMNS + (ATTEMPT_COLUMNS if attempt is not None else []))

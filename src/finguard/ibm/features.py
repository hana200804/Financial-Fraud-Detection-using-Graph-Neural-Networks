"""Transaction-level and windowed graph features for the IBM AML dataset."""

from __future__ import annotations

import numpy as np
import pandas as pd

from finguard.ibm.columns import CURRENCIES, GRAPH_FEATURES, PAYMENT_FORMATS, TX_FEATURES

_CURRENCY_INDEX = {name: idx for idx, name in enumerate(CURRENCIES)}
_FORMAT_INDEX = {name: idx for idx, name in enumerate(PAYMENT_FORMATS)}


def _encode_category(series: pd.Series, mapping: dict[str, int], label: str) -> np.ndarray:
    codes = series.map(mapping)
    if codes.isna().any():
        unknown = series.loc[codes.isna()].unique().tolist()
        raise ValueError(f"Unknown {label} values: {unknown}")
    return codes.to_numpy(dtype=np.int64)


def _log_paid(tx: pd.DataFrame) -> np.ndarray:
    amount_paid = tx["amount_paid"].to_numpy(dtype=np.float64)
    if not np.isfinite(amount_paid).all() or (amount_paid < 0).any():
        raise ValueError("amount_paid must be finite and non-negative")
    return np.log1p(amount_paid)


def fit_amounts(tx: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Mean and std of log amounts in the train rows, per currency and overall under the key ""."""
    train_mask = tx["split"].eq("train").to_numpy()
    if not train_mask.any():
        raise ValueError("Cannot standardize amount_paid without train rows")
    train_log = _log_paid(tx)[train_mask]
    grouped = pd.Series(train_log).groupby(tx.loc[train_mask, "payment_currency"].to_numpy(), sort=False)
    stats = {"": (float(train_log.mean()), float(train_log.std(ddof=0)))}
    for currency, mean, std in zip(grouped.mean().index, grouped.mean(), grouped.std(ddof=0)):
        # Without spread inside the currency, the overall train stats apply.
        if std > 0:
            stats[currency] = (float(mean), float(std))
    return stats


def _compute_amount_z(tx: pd.DataFrame, stats: dict[str, tuple[float, float]]) -> np.ndarray:
    known = tx["payment_currency"].where(tx["payment_currency"].isin(stats), "")
    mean = known.map({key: value[0] for key, value in stats.items()}).to_numpy(dtype=np.float64)
    std = known.map({key: value[1] for key, value in stats.items()}).to_numpy(dtype=np.float64)
    return ((_log_paid(tx) - mean) / np.where(std == 0.0, 1.0, std)).astype(np.float32)


def transaction_features(
    tx: pd.DataFrame, amounts: dict[str, tuple[float, float]] | None = None
) -> pd.DataFrame:
    """Compute the 42 transaction-level float32 features defined in columns.TX_FEATURES.

    amounts comes from fit_amounts. Without it, the train rows of tx are used.
    """
    n = len(tx)
    out = np.zeros((n, len(TX_FEATURES)), dtype=np.float32)
    out[:, 0] = _compute_amount_z(tx, fit_amounts(tx) if amounts is None else amounts)

    ts = pd.to_datetime(tx["timestamp"])
    out[:, 1] = (
        (ts.dt.hour.to_numpy(dtype=np.float64) * 3600.0
         + ts.dt.minute.to_numpy(dtype=np.float64) * 60.0
         + ts.dt.second.to_numpy(dtype=np.float64))
        / 86400.0
    ).astype(np.float32)

    out[:, 2] = (tx["from_bank"].to_numpy() == tx["to_bank"].to_numpy()).astype(np.float32)
    out[:, 3] = (tx["src"].to_numpy() == tx["dst"].to_numpy()).astype(np.float32)
    out[:, 4] = (
        tx["payment_currency"].to_numpy() == tx["receiving_currency"].to_numpy()
    ).astype(np.float32)

    rows = np.arange(n, dtype=np.int64)
    paid_offset = 5
    recv_offset = paid_offset + len(CURRENCIES)
    fmt_offset = recv_offset + len(CURRENCIES)

    paid_codes = _encode_category(tx["payment_currency"], _CURRENCY_INDEX, "payment_currency")
    recv_codes = _encode_category(
        tx["receiving_currency"], _CURRENCY_INDEX, "receiving_currency"
    )
    fmt_codes = _encode_category(tx["payment_format"], _FORMAT_INDEX, "payment_format")

    out[rows, paid_offset + paid_codes] = 1.0
    out[rows, recv_offset + recv_codes] = 1.0
    out[rows, fmt_offset + fmt_codes] = 1.0

    return pd.DataFrame(out, index=tx.index, columns=TX_FEATURES)


def _lookup_pair_counts(
    uniq_keys: np.ndarray, pair_counts: np.ndarray, query_keys: np.ndarray
) -> np.ndarray:
    if len(uniq_keys) == 0 or len(query_keys) == 0:
        return np.zeros(len(query_keys), dtype=np.int64)
    pos = np.searchsorted(uniq_keys, query_keys)
    valid = pos < len(uniq_keys)
    matched = np.zeros(len(query_keys), dtype=bool)
    matched[valid] = uniq_keys[pos[valid]] == query_keys[valid]
    result = np.zeros(len(query_keys), dtype=np.int64)
    result[matched] = pair_counts[pos[matched]]
    return result


def graph_features(
    tx: pd.DataFrame, amount_z: pd.Series | np.ndarray, window_days: int
) -> pd.DataFrame:
    """Compute the 16 windowed account-graph float32 features defined in columns.GRAPH_FEATURES."""
    if window_days < 1:
        raise ValueError(f"window_days must be >= 1, got {window_days}")

    n = len(tx)
    if isinstance(amount_z, pd.Series):
        if not amount_z.index.equals(tx.index):
            raise ValueError("amount_z index must match tx index")
        amt = amount_z.to_numpy(dtype=np.float64)
    else:
        amt = np.asarray(amount_z, dtype=np.float64)
        if amt.ndim != 1 or len(amt) != n:
            raise ValueError("amount_z must be a 1D array with the same length as tx")

    src = tx["src"].to_numpy(dtype=np.int64)
    dst = tx["dst"].to_numpy(dtype=np.int64)
    if (src < 0).any() or (dst < 0).any():
        raise ValueError("src and dst must be non-negative integers")

    n_nodes = int(max(src.max(), dst.max())) + 1
    stride = np.uint64(n_nodes)
    time_steps = tx["time_step"].to_numpy(dtype=np.int64)
    non_self = src != dst

    # Group row positions by day once so each window only touches relevant days.
    order = np.argsort(time_steps, kind="mergesort")
    sorted_days = time_steps[order]
    unique_days, starts, counts = np.unique(sorted_days, return_index=True, return_counts=True)
    day_all_idx = {
        int(day): order[start : start + count]
        for day, start, count in zip(unique_days, starts, counts, strict=True)
    }
    day_nonself_idx = {
        day: idx[non_self[idx]] for day, idx in day_all_idx.items()
    }

    out = np.zeros((n, len(GRAPH_FEATURES)), dtype=np.float32)

    for day in unique_days:
        day_int = int(day)
        q_idx = day_all_idx[day_int]
        q_src = src[q_idx]
        q_dst = dst[q_idx]

        window_parts = [
            day_nonself_idx[d]
            for d in range(day_int - window_days + 1, day_int + 1)
            if d in day_nonself_idx and len(day_nonself_idx[d]) > 0
        ]
        if not window_parts:
            continue

        w_idx = window_parts[0] if len(window_parts) == 1 else np.concatenate(window_parts)
        w_src = src[w_idx]
        w_dst = dst[w_idx]
        w_amt = amt[w_idx]

        out_tx = np.bincount(w_src, minlength=n_nodes)
        in_tx = np.bincount(w_dst, minlength=n_nodes)

        t_idx = day_nonself_idx[day_int]
        out_today = np.bincount(src[t_idx], minlength=n_nodes)
        in_today = np.bincount(dst[t_idx], minlength=n_nodes)

        # Pack directed edges into uint64 keys once to get both pair counts and partner degrees.
        w_keys = w_src.astype(np.uint64) * stride + w_dst.astype(np.uint64)
        uniq_keys, pair_counts = np.unique(w_keys, return_counts=True)
        uniq_u = (uniq_keys // stride).astype(np.int64)
        uniq_v = (uniq_keys % stride).astype(np.int64)
        out_partners = np.bincount(uniq_u, minlength=n_nodes)
        in_partners = np.bincount(uniq_v, minlength=n_nodes)

        q_fwd = q_src.astype(np.uint64) * stride + q_dst.astype(np.uint64)
        q_rev = q_dst.astype(np.uint64) * stride + q_src.astype(np.uint64)
        pair_tx = _lookup_pair_counts(uniq_keys, pair_counts, q_fwd)
        pair_back_tx = _lookup_pair_counts(uniq_keys, pair_counts, q_rev)

        # Two-pass centered variance avoids cancellation error for large windows.
        out_sum = np.bincount(w_src, weights=w_amt, minlength=n_nodes)
        out_mean = np.divide(
            out_sum, out_tx, out=np.zeros(n_nodes, dtype=np.float64), where=out_tx > 0
        )
        out_var = np.divide(
            np.bincount(w_src, weights=(w_amt - out_mean[w_src]) ** 2, minlength=n_nodes),
            out_tx,
            out=np.zeros(n_nodes, dtype=np.float64),
            where=out_tx > 0,
        )
        out_std = np.sqrt(out_var)

        in_sum = np.bincount(w_dst, weights=w_amt, minlength=n_nodes)
        in_mean = np.divide(
            in_sum, in_tx, out=np.zeros(n_nodes, dtype=np.float64), where=in_tx > 0
        )
        in_var = np.divide(
            np.bincount(w_dst, weights=(w_amt - in_mean[w_dst]) ** 2, minlength=n_nodes),
            in_tx,
            out=np.zeros(n_nodes, dtype=np.float64),
            where=in_tx > 0,
        )
        in_std = np.sqrt(in_var)

        out[q_idx, 0] = out_tx[q_src]
        out[q_idx, 1] = in_tx[q_src]
        out[q_idx, 2] = out_tx[q_dst]
        out[q_idx, 3] = in_tx[q_dst]
        out[q_idx, 4] = out_partners[q_src]
        out[q_idx, 5] = in_partners[q_src]
        out[q_idx, 6] = out_partners[q_dst]
        out[q_idx, 7] = in_partners[q_dst]
        out[q_idx, 8] = pair_tx
        out[q_idx, 9] = pair_back_tx
        out[q_idx, 10] = out_today[q_src]
        out[q_idx, 11] = in_today[q_dst]
        out[q_idx, 12] = out_mean[q_src]
        out[q_idx, 13] = out_std[q_src]
        out[q_idx, 14] = in_mean[q_dst]
        out[q_idx, 15] = in_std[q_dst]

    return pd.DataFrame(out, index=tx.index, columns=GRAPH_FEATURES)

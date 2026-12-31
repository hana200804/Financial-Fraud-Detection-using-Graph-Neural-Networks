"""Windowed history features for IBM transaction replay."""

from __future__ import annotations

import numpy as np
import pandas as pd

from finguard.ibm.columns import GRAPH_FEATURES

_WINDOW_NAMES = ("1h", "24h", "72h")
_WINDOW_FEATURES = [name for name in GRAPH_FEATURES if not name.endswith("_today")]
_RECENCY_FEATURES = ("minutes_since_src_out", "minutes_since_dst_in", "minutes_since_pair")
HISTORY_FEATURES: list[str] = [
    f"{name}_{window}" for window in _WINDOW_NAMES for name in _WINDOW_FEATURES
] + list(_RECENCY_FEATURES)


def _add_counts(features, keys, query, windows, name, stride, recency=None):
    right = np.searchsorted(keys, query)
    longest = max(windows.values())
    for suffix, width in windows.items():
        left = np.searchsorted(keys, query - width)
        features[f"{name}_{suffix}"][:] = right - left
        if recency is not None and width == longest:
            found = right > left
            latest = keys[right[found] - 1]
            features[recency][found] = (query[found] - latest) % stride


def _group_prefix(values, starts, sizes):
    """Compute independent float64 prefixes, batching accounts of similar sizes."""
    prefix = np.empty_like(values)
    max_bits = (int(sizes.max()) - 1).bit_length()
    for bit in range(max_bits + 1):
        width = 1 << bit
        selected = (sizes > width // 2) & (sizes <= width)
        batch_starts = starts[selected]
        batch_sizes = sizes[selected]
        offsets = np.arange(width)
        # Pad to at most twice the account size and bound the scratch arrays.
        batch_accounts = max(1, 262_144 // width)
        for i in range(0, len(batch_starts), batch_accounts):
            block = slice(i, i + batch_accounts)
            stop = batch_sizes[block, None]
            valid = offsets < stop
            positions = batch_starts[block, None] + np.minimum(offsets, stop - 1)
            sums = np.cumsum(values[positions], axis=1)
            prefix[positions[valid]] = sums[valid]
    return prefix


def _add_moments(features, keys, amounts, query, windows, name, stride, recency):
    # A stable amount ordering within each account/minute makes roundoff reproducible.
    order = np.lexsort((amounts, keys))
    sorted_keys = keys[order]
    values = amounts[order]
    accounts = sorted_keys // stride
    is_first = np.r_[True, accounts[1:] != accounts[:-1]]
    starts = np.flatnonzero(is_first)
    sizes = np.diff(starts, append=len(values))
    anchors = np.repeat(values[starts], sizes)
    centered = values - anchors
    totals = _group_prefix(centered, starts, sizes)
    squares = _group_prefix(centered ** 2, starts, sizes)
    del order, accounts, centered
    changes = np.r_[True, values[1:] != values[:-1]]
    last_change = np.maximum.accumulate(np.where(changes, np.arange(len(values)), 0))

    right = np.searchsorted(sorted_keys, query)
    longest = max(windows.values())
    for suffix, width in windows.items():
        left = np.searchsorted(sorted_keys, query - width)
        count = right - left
        features[f"{name}_tx_{suffix}"][:] = count
        found = count > 0
        first = left[found]
        last = right[found] - 1
        n = count[found]
        before = ~is_first[first]

        total = totals[last]
        square = squares[last]
        total[before] -= totals[first[before] - 1]
        square[before] -= squares[first[before] - 1]
        mean = total / n
        variance = np.maximum(square / n - mean ** 2, 0)
        mean += anchors[last]

        constant = last_change[last] <= first
        mean[constant] = values[last[constant]]
        variance[constant] = 0
        features[f"{name}_amount_mean_{suffix}"][found] = mean
        features[f"{name}_amount_std_{suffix}"][found] = np.sqrt(variance)
        if width == longest:
            features[recency][found] = (query[found] - sorted_keys[last]) % stride

    return sorted_keys


def _add_partners(features, starts, durations, src_query, dst_query, direction, windows):
    sorted_starts = np.sort(starts)
    src_started = np.searchsorted(sorted_starts, src_query)
    dst_started = np.searchsorted(sorted_starts, dst_query)
    for suffix, width in windows.items():
        # An occurrence at s counts for s < q <= min(s + width, next occurrence).
        ends = starts + np.minimum(durations, width)
        ends.sort()
        features[f"src_{direction}_partners_{suffix}"][:] = (
            src_started - np.searchsorted(ends, src_query)
        )
        features[f"dst_{direction}_partners_{suffix}"][:] = (
            dst_started - np.searchsorted(ends, dst_query)
        )


def history_features(
    minute: np.ndarray, src: np.ndarray, dst: np.ndarray, amount_z: np.ndarray,
    query_minute: np.ndarray, windows: dict[str, int],
) -> pd.DataFrame:
    """Return 45 float32 history features in input row order for [q - W, q)."""
    windows = {name: int(windows[name]) for name in _WINDOW_NAMES}
    if min(windows.values()) < 1:
        raise ValueError("History windows must be positive")
    longest = max(windows.values())
    minute = np.asarray(minute, dtype=np.int64)
    query_minute = np.asarray(query_minute, dtype=np.int64)
    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    amount_z = np.asarray(amount_z)
    if any(col.shape != (len(minute),) for col in (minute, src, dst, amount_z, query_minute)):
        raise ValueError("Replay inputs must be 1D arrays with the same length")

    features = {name: np.zeros(len(minute), dtype=np.float32) for name in HISTORY_FEATURES}
    for name in _RECENCY_FEATURES:
        features[name].fill(longest)

    non_self = src != dst
    if not non_self.any():
        return pd.DataFrame(features, copy=False)

    codes, ids = pd.factorize(np.concatenate((src, dst)))
    src, dst = np.split(codes.astype(np.int64, copy=False), 2)
    n_accounts = len(ids)
    del ids, codes

    # Pack (group, time) into integers so one search handles all groups and queries.
    origin = min(int(minute.min()), int(query_minute.min()) - longest)
    stride = max(int(minute.max()) + longest, int(query_minute.max())) - origin + 1
    if n_accounts ** 2 * stride - 1 > np.iinfo(np.int64).max:
        raise OverflowError("Account pairs and minute range exceed int64 replay keys")

    observed_src = src[non_self]
    observed_dst = dst[non_self]
    observed_time = minute[non_self] - origin
    amounts = amount_z[non_self].astype(np.float64, copy=False)
    amounts[amounts == 0] = 0.0
    query_time = query_minute - origin
    src_query = src * stride + query_time
    dst_query = dst * stride + query_time

    pair_keys = (observed_src * n_accounts + observed_dst) * stride + observed_time
    pair_keys.sort()
    _add_counts(
        features, pair_keys, (src * n_accounts + dst) * stride + query_time,
        windows, "pair_tx", stride, "minutes_since_pair",
    )
    _add_counts(
        features, pair_keys, (dst * n_accounts + src) * stride + query_time,
        windows, "pair_back_tx", stride,
    )
    unique = pair_keys[np.r_[True, pair_keys[1:] != pair_keys[:-1]]]
    del pair_keys
    pairs, event_time = np.divmod(unique, stride)
    del unique
    durations = np.full(len(pairs), longest, dtype=np.int64)
    durations[:-1] = np.where(pairs[1:] == pairs[:-1], np.diff(event_time), longest)
    _add_partners(
        features, (pairs // n_accounts) * stride + event_time,
        durations, src_query, dst_query, "out", windows,
    )
    _add_partners(
        features, (pairs % n_accounts) * stride + event_time,
        durations, src_query, dst_query, "in", windows,
    )
    del pairs, event_time, durations

    out_keys = _add_moments(
        features, observed_src * stride + observed_time, amounts,
        src_query, windows, "src_out", stride, "minutes_since_src_out",
    )
    _add_counts(features, out_keys, dst_query, windows, "dst_out_tx", stride)
    del out_keys
    in_keys = _add_moments(
        features, observed_dst * stride + observed_time, amounts,
        dst_query, windows, "dst_in", stride, "minutes_since_dst_in",
    )
    _add_counts(features, in_keys, src_query, windows, "src_in_tx", stride)
    return pd.DataFrame(features, copy=False)

"""Point-in-time lifetime and account-owner features for the IBM replay."""

from __future__ import annotations

import numpy as np
import pandas as pd

from finguard.ibm.columns import PAYMENT_FORMATS
from finguard.replay.history import _group_prefix

LIFETIME_FEATURES = (
    "amount_rel",
    "src_out_n", "src_in_n", "dst_out_n", "dst_in_n",
    "src_out_sum", "src_in_sum", "dst_out_sum", "dst_in_sum",
    "src_net", "src_self_n", "src_self_sum", "dst_self_n",
    "pair_n", "pair_same_n", "src_same_n",
    "src_out_ach_n", "dst_in_ach_n",
    "since_src_out", "since_src_in", "ratio_last_out", "ratio_last_in",
)
OWNER_KINDS = ("Corporation", "Country", "Direct", "Individual", "Partnership", "Sole Proprietorship")
OWNER_FEATURES = (
    "from_kind", "to_kind", "from_owner_accounts", "to_owner_accounts", "same_owner",
    "owner_out_n", "owner_in_n",
)
_INT64_MAX = np.iinfo(np.int64).max
_ACH = PAYMENT_FORMATS.index("ACH")


def _integers(values):
    values = np.asarray(values)
    if values.dtype.kind == "u" and values.size and int(values.max()) > _INT64_MAX:
        raise OverflowError("Values exceed int64 replay keys")
    return values.astype(np.int64, copy=False)


def _time_keys(minute):
    if not len(minute):
        return minute, 1
    origin = int(minute.min())
    stride = int(minute.max()) - origin + 1
    if stride > _INT64_MAX:
        raise OverflowError("Minute range exceeds int64 replay keys")
    return minute - origin, stride


def _bases(group, stride):
    if group.size and int(group.max()) * stride + stride - 1 > _INT64_MAX:
        raise OverflowError("Groups and minute range exceed int64 replay keys")
    return group * stride


def _group_codes(*columns):
    """Give each observed tuple a dense ID without multiplying cardinalities."""
    order = np.lexsort(columns[::-1])
    changes = np.zeros(len(order), dtype=bool)
    for column in columns:
        sorted_column = column[order]
        changes[1:] |= sorted_column[1:] != sorted_column[:-1]
    codes = np.empty(len(order), dtype=np.int64)
    codes[order] = np.cumsum(changes, dtype=np.int64)
    return codes


def _before(keys, base, time):
    """Find the positions bounding this group's strictly earlier events."""
    return np.searchsorted(keys, base), np.searchsorted(keys, base + time)


def _counts(keys, base, time):
    left, right = _before(keys, base, time)
    return right - left


def _observe_counts(base, time, observed):
    keys = base[observed] + time[observed]
    keys.sort()
    return _counts(keys, base, time)


def _prefix(keys, amounts, stride):
    # Sorted keys put each group's events together. Reset the prefix at group boundaries.
    groups = keys // stride
    starts = np.flatnonzero(np.r_[True, groups[1:] != groups[:-1]])
    return _group_prefix(amounts, starts, np.diff(starts, append=len(keys)))


def _add_direction(features, observed, base, src_base, dst_base, time, tx_id, relative,
                   stride, direction, src_sums):
    keys = base[observed] + time[observed]
    # Among events at the latest eligible minute, the largest tx_id is last.
    order = np.lexsort((tx_id[observed], keys))
    keys = keys[order]
    amounts = relative[observed][order]
    del order
    prefix = _prefix(keys, amounts, stride)

    for endpoint, query in (("src", src_base), ("dst", dst_base)):
        left, right = _before(keys, query, time)
        count = right - left
        features[f"{endpoint}_{direction}_n"][:] = count
        found = count > 0
        last = right[found] - 1
        sums = prefix[last]
        features[f"{endpoint}_{direction}_sum"][found] = sums
        if endpoint == "src":
            # Subtract before rounding the two sums to float32.
            if direction == "out":
                src_sums[found] = sums
            else:
                src_sums *= -1
                src_sums[found] += sums

            features[f"since_src_{direction}"][found] = time[found] - keys[last] % stride
            previous = amounts[last]
            ratios = np.full(len(last), -1.0)
            np.divide(relative[found], previous, out=ratios, where=previous != 0)
            features[f"ratio_last_{direction}"][found] = ratios


def lifetime_features(minute, tx_id, src, dst, amount_paid, amount_rel, payment_format):
    """Return float32 features in input row order. Payment formats use PAYMENT_FORMATS codes."""
    minute, tx_id, src, dst = map(_integers, (minute, tx_id, src, dst))
    amount_paid = np.asarray(amount_paid, dtype=np.float64)
    relative = np.asarray(amount_rel, dtype=np.float64)
    payment_format = np.asarray(payment_format)
    n = len(minute)
    if any(col.shape != (n,) for col in (minute, tx_id, src, dst, amount_paid, relative, payment_format)):
        raise ValueError("Lifetime inputs must be 1D arrays with the same length")
    if (src < 0).any() or (dst < 0).any():
        raise ValueError("Account IDs must be non-negative")
    if not np.isfinite(amount_paid).all() or not np.isfinite(relative).all():
        raise ValueError("Lifetime amounts must be finite")

    features = {name: np.zeros(n, dtype=np.float32) for name in LIFETIME_FEATURES}
    features["amount_rel"][:] = relative
    for direction in ("out", "in"):
        features[f"since_src_{direction}"].fill(14_400)
        features[f"ratio_last_{direction}"].fill(-1)

    time, stride = _time_keys(minute)
    src_base, dst_base = _bases(src, stride), _bases(dst, stride)
    transfers = src != dst
    if transfers.any():
        src_sums = np.zeros(n, dtype=np.float64)
        _add_direction(features, transfers, src_base, src_base, dst_base, time,
                       tx_id, relative, stride, "out", src_sums)
        _add_direction(features, transfers, dst_base, src_base, dst_base, time,
                       tx_id, relative, stride, "in", src_sums)
        features["src_net"][:] = src_sums
        del src_sums

        ach = transfers & (payment_format == _ACH)
        features["src_out_ach_n"][:] = _observe_counts(src_base, time, ach)
        features["dst_in_ach_n"][:] = _observe_counts(dst_base, time, ach)
        for name, columns in (
            ("pair_n", (src, dst)),
            ("pair_same_n", (src, dst, amount_paid, payment_format)),
            ("src_same_n", (src, amount_paid)),
        ):
            base = _bases(_group_codes(*columns), stride)
            features[name][:] = _observe_counts(base, time, transfers)
            del base

    internal = ~transfers
    if internal.any():
        keys = src_base[internal] + time[internal]
        order = np.lexsort((tx_id[internal], keys))
        keys = keys[order]
        prefix = _prefix(keys, relative[internal][order], stride)
        left, right = _before(keys, src_base, time)
        count = right - left
        found = count > 0
        features["src_self_n"][:] = count
        features["src_self_sum"][found] = prefix[right[found] - 1]
        features["dst_self_n"][:] = _counts(keys, dst_base, time)

    return pd.DataFrame(features, copy=False)


def owner_features(minute, src, dst, account_owner, account_kind):
    """Return float32 features using owner and kind arrays indexed by account ID."""
    minute, src, dst = map(_integers, (minute, src, dst))
    account_owner = _integers(account_owner)
    account_kind = np.asarray(account_kind)
    n = len(minute)
    if any(col.shape != (n,) for col in (minute, src, dst)):
        raise ValueError("Owner inputs must be 1D arrays with the same length")
    if account_owner.ndim != 1 or account_kind.shape != account_owner.shape:
        raise ValueError("Owner and kind must have one value per account")
    n_accounts = len(account_owner)
    if n and (min(src.min(), dst.min()) < 0 or max(src.max(), dst.max()) >= n_accounts):
        raise ValueError("Missing owner attributes for an account ID")
    if not np.isin(account_kind, np.arange(len(OWNER_KINDS))).all():
        raise ValueError("Unknown owner kind code")

    time, stride = _time_keys(minute)
    owner, _ = pd.factorize(account_owner, sort=False)
    owner_base = _bases(owner.astype(np.int64, copy=False), stride)
    src_base = owner_base[src]
    dst_base = owner_base[dst]

    first = np.full(n_accounts, stride, dtype=np.int64)
    np.minimum.at(first, src, time)
    np.minimum.at(first, dst, time)
    seen = first < stride
    openings = owner_base[seen] + first[seen]
    openings.sort()
    features = {
        "from_kind": account_kind[src].astype(np.float32),
        "to_kind": account_kind[dst].astype(np.float32),
        "from_owner_accounts": _counts(openings, src_base, time).astype(np.float32),
        "to_owner_accounts": _counts(openings, dst_base, time).astype(np.float32),
        "same_owner": (src_base == dst_base).astype(np.float32),
    }

    transfers = src != dst
    for name, observed_base in (("owner_out_n", src_base), ("owner_in_n", dst_base)):
        keys = observed_base[transfers] + time[transfers]
        keys.sort()
        features[name] = _counts(keys, src_base, time).astype(np.float32)
    return pd.DataFrame(features, copy=False)

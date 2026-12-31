"""Choose a day's review queue using only transaction scores and account IDs."""

from collections.abc import Mapping
from functools import cached_property

import numpy as np

from finguard.evaluation.queue import review_rank

POLICIES = ("transaction", "cap", "cap_memory", "account_max", "account_top3", "component")


class DailyQueue:
    """Reuse the score ordering and account index across budgets and policies."""

    def __init__(self, tx_id, src, dst, score):
        tx_id, src, dst = np.asarray(tx_id), np.asarray(src), np.asarray(dst)
        if not tx_id.shape == src.shape == dst.shape:
            raise ValueError("tx_id, src, and dst must have the same shape")
        self._ranks = review_rank(np.zeros(tx_id.shape, dtype=int), tx_id, score) - 1
        order = np.empty_like(self._ranks)
        order[self._ranks] = np.arange(len(tx_id))
        self._src, self._dst = src[order], dst[order]
        self._score = np.asarray(score, dtype=float)[order]
        self._account_orders = {}
        self._component_groups = {}

    def select(
        self, policy: str, k: int, m: int | None = None, *,
        prior_counts: Mapping | None = None, component_pool: int = 10,
    ) -> np.ndarray:
        """Return a boolean mask in input order, using score order to fill unused slots.

        For cap_memory, prior_counts contains reviews per account from earlier
        days still in the window. Include reviews picked during the fill.
        """
        if policy not in POLICIES:
            raise ValueError(f"Unknown policy: {policy}")
        if not isinstance(k, (int, np.integer)) or k < 0:
            raise ValueError("k must be a non-negative integer")
        if policy != "transaction" and (not isinstance(m, (int, np.integer)) or m < 1):
            raise ValueError("m must be a positive integer")
        if policy == "component" and component_pool < 1:
            raise ValueError("component_pool must be at least 1")

        n = len(self._ranks)
        k = min(k, n)
        if policy == "transaction" or k in (0, n):
            return self._ranks < k

        selected = np.zeros(n, dtype=bool)
        if policy in ("cap", "cap_memory"):
            remaining = self._apply_cap(selected, k, m, prior_counts if policy == "cap_memory" else None)
        elif policy in ("account_max", "account_top3"):
            remaining = self._by_account(selected, k, m, policy)
        else:
            remaining = k
            for group in self._components(min(n, component_pool * k)):
                rows = group[:min(m, remaining)]
                selected[rows] = True
                remaining -= len(rows)
                if not remaining:
                    break
        if remaining:
            selected[np.flatnonzero(~selected)[:remaining]] = True
        return selected[self._ranks]

    @cached_property
    def _accounts(self):
        accounts, codes = np.unique(np.concatenate((self._src, self._dst)), return_inverse=True)
        return accounts, codes[:len(self._ranks)], codes[len(self._ranks):]

    def _apply_cap(self, selected, remaining, m, prior_counts):
        accounts, src, dst = self._accounts
        counts = np.zeros(len(accounts), dtype=int)
        if prior_counts:
            keys = np.asarray(list(prior_counts))
            codes = np.searchsorted(accounts, keys)
            present = np.flatnonzero(codes < accounts.size)
            present = present[accounts[codes[present]] == keys[present]]
            counts[codes[present]] = np.asarray(list(prior_counts.values()))[present]

        # Filter blocks in NumPy, even when a saturated account dominates the day.
        block_size = 4096
        for start in range(0, len(selected), block_size):
            end = min(start + block_size, len(selected))
            eligible = start + np.flatnonzero((counts[src[start:end]] < m) & (counts[dst[start:end]] < m))
            while eligible.size:
                row = eligible[0]
                u, v = src[row], dst[row]
                selected[row] = True
                remaining -= 1
                if not remaining:
                    return 0
                counts[u] += 1
                if v != u:
                    counts[v] += 1
                eligible = eligible[1:]
                if counts[u] == m or counts[v] == m:
                    eligible = eligible[(counts[src[eligible]] < m) & (counts[dst[eligible]] < m)]
        return remaining

    @cached_property
    def _account_rows(self):
        accounts, src, dst = self._accounts
        ranks = np.arange(len(src))
        distinct = src != dst
        codes = np.concatenate((src, dst[distinct]))
        ranks = np.concatenate((ranks, ranks[distinct]))
        grouped = ranks[np.lexsort((ranks, codes))]
        ends = np.cumsum(np.bincount(codes, minlength=len(accounts)))
        return grouped, np.r_[0, ends[:-1]], ends

    def _by_account(self, selected, remaining, m, policy):
        rows, starts, ends = self._account_rows
        if policy not in self._account_orders:
            account_score = self._score[rows[starts]].copy()
            if policy == "account_top3":
                for offset in (1, 2):
                    has_rank = ends - starts > offset
                    account_score[has_rank] += self._score[rows[starts[has_rank] + offset]]
                account_score /= 3
            # Account codes are in ID order. Stable sort preserves order at a tie.
            self._account_orders[policy] = np.argsort(-account_score, kind="stable")

        budget = remaining
        for account in self._account_orders[policy]:
            start = starts[account]
            limit = min(m, remaining)
            # At most budget - remaining earlier reviews can be skipped here.
            end = min(ends[account], start + limit + budget - remaining)
            candidates = rows[start:end]
            opened = candidates[~selected[candidates]][:limit]
            selected[opened] = True
            remaining -= len(opened)
            if not remaining:
                break
        return remaining

    def _components(self, size):
        if size not in self._component_groups:
            parent = list(range(size))

            def root(row):
                while parent[row] != row:
                    parent[row] = parent[parent[row]]
                    row = parent[row]
                return row

            first_row = {}
            for row, (src, dst) in enumerate(zip(self._src[:size], self._dst[:size])):
                for account in (src, dst):
                    earlier = first_row.setdefault(account, row)
                    parent[root(row)] = root(earlier)

            # The first member sets the component score and breaks ties by tx_id.
            groups = {}
            for row in range(size):
                groups.setdefault(root(row), []).append(row)
            self._component_groups[size] = list(groups.values())
        return self._component_groups[size]

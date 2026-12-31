"""Two layers of message passing over strictly earlier IBM transactions."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn
from torch.nn import functional as F


def build_neighbours(minute, src, dst, tx_id, neighbours: int, window: int = 4320) -> np.ndarray:
    """Return row indices, latest first, for src out/in and dst out/in. Padding is -1."""
    minute, src, dst, tx_id = (np.asarray(column) for column in (minute, src, dst, tx_id))
    if any(column.shape != (len(minute),) for column in (minute, src, dst, tx_id)):
        raise ValueError("Event inputs must be 1D arrays with the same length")
    if min(neighbours, window) < 1:
        raise ValueError("Neighbour count and window must be positive")
    if len(minute) > np.iinfo(np.int32).max:
        raise OverflowError("Event row indices exceed int32")
    table = np.full((len(minute), 4, neighbours), -1, dtype=np.int32)
    observed = np.flatnonzero(src != dst)
    if not len(observed):
        return table

    # As in history.py, pack (account, minute) to search all accounts together.
    accounts, ids = pd.factorize(np.concatenate((src, dst)))
    shifted = minute.astype(np.int64) - int(minute.min()) + window
    stride = int(minute.max()) - int(minute.min()) + window + 1
    if len(ids) * stride - 1 > np.iinfo(np.int64).max:
        raise OverflowError("Account and minute range exceeds int64 event keys")
    del ids
    endpoints = np.split(accounts, 2)
    offsets = np.arange(neighbours)
    block_size = 131_072

    for direction, account in enumerate(endpoints):
        keys = account[observed] * stride + shifted[observed]
        order = np.lexsort((tx_id[observed], keys))
        keys = keys[order]
        rows = observed[order].astype(np.int32)
        for endpoint, target in enumerate(endpoints):
            for start in range(0, len(minute), block_size):
                block = slice(start, start + block_size)
                query = target[block] * stride + shifted[block]
                left = np.searchsorted(keys, query - window)
                right = np.searchsorted(keys, query)
                positions = right[:, None] - 1 - offsets
                found = positions >= left[:, None]
                table[block, 2 * endpoint + direction] = np.where(found, rows[positions.clip(min=0)], -1)
    return table


class ScorePlan(NamedTuple):
    rows: Tensor
    needed: Tensor
    local: Tensor
    project_stop: int


class EventGraph:
    def __init__(self, features, minute, src, dst, neighbours, device):
        self.features = torch.as_tensor(features, dtype=torch.float32, device=device)
        self.neighbours = torch.as_tensor(neighbours, dtype=torch.int32, device=device)
        self.edge_codes = self._edge_codes(minute, src, dst)

    def _edge_codes(self, minute, src, dst) -> Tensor:
        device = self.features.device
        span = int(np.max(minute)) - int(np.min(minute)) if len(minute) else 0
        dtype = torch.int16 if span <= 16383 else torch.int64
        codes = torch.empty_like(self.neighbours, dtype=dtype)
        minute, src, dst = (torch.as_tensor(col, dtype=torch.int64, device=device) for col in (minute, src, dst))
        for start in range(0, len(minute), 32768):
            block = slice(start, start + 32768)
            links = self.neighbours[block].long()
            valid = links >= 0
            links.clamp_min_(0)
            gap = (minute[block, None, None] - minute[links]).masked_fill(~valid, 0)
            neighbour_partner = torch.stack(
                (dst[links[:, 0]], src[links[:, 1]], dst[links[:, 2]], src[links[:, 3]]), dim=1
            )
            partner = torch.stack((dst[block], dst[block], src[block], src[block]), dim=1)
            # The low bit stores the partner match and the other bits store the exact minute gap.
            codes[block] = 2 * gap + (neighbour_partner == partner.unsqueeze(-1))
        return codes

    def context(self, rows: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        links = self.neighbours.index_select(0, rows).long()
        valid = links >= 0
        links.clamp_min_(0)
        codes = self.edge_codes.index_select(0, rows)
        edges = torch.stack(((codes >> 1).float().log1p(), codes & 1), dim=-1)
        return links, valid, edges

    def plan(self, rows: Tensor) -> ScorePlan:
        """Index the rows whose first-layer state is needed for one scoring set."""
        size = len(self.features)
        used = torch.zeros(size, dtype=torch.bool, device=rows.device)
        used[rows] = True
        for batch in rows.split(32768):
            links = self.neighbours.index_select(0, batch).flatten()
            present = links >= 0
            used[links[present].long()] = True
        needed = used.nonzero().flatten()
        local = torch.zeros(size, dtype=torch.int32, device=rows.device)
        local[needed] = torch.arange(len(needed), dtype=torch.int32, device=rows.device)
        # Replay rows are chronological, so this usually stops at the last scoring row.
        # Also include first-layer neighbours when the caller supplies another row order.
        if not len(needed):
            return ScorePlan(rows, needed, local, 0)
        last_link = torch.stack([
            self.neighbours.index_select(0, batch).amax() for batch in needed.split(32768)
        ]).amax()
        project_stop = int(torch.maximum(needed[-1], last_link)) + 1
        return ScorePlan(rows, needed, local, project_stop)


class _MessageLayer(nn.Module):
    def __init__(self, width: int, hidden: int, dropout: float):
        super().__init__()
        self.project = nn.Linear(width, hidden, bias=False)
        self.edge = nn.Linear(2, hidden)
        self.update = nn.Sequential(nn.Linear(width + 8 * hidden, hidden), nn.ReLU(), nn.Dropout(dropout))

    def forward(self, center: Tensor, projected: Tensor, edges: Tensor, valid: Tensor) -> Tensor:
        # Project each distinct transaction once before repeating it for its incoming messages.
        messages = F.relu(projected + self.edge(edges)).masked_fill(~valid.unsqueeze(-1), 0)
        mean = messages.sum(dim=2) / valid.sum(dim=2, keepdim=True).clamp_min(1)
        maximum = messages.amax(dim=2)
        pooled = torch.cat((mean, maximum), dim=-1).flatten(1)
        return self.update(torch.cat((center.to(pooled.dtype), pooled), dim=-1))


def _gather(states: Tensor, indices: Tensor) -> Tensor:
    return states.index_select(0, indices.flatten()).reshape(*indices.shape, states.shape[-1])


class EventGNN(nn.Module):
    def __init__(self, in_features: int, hidden: int, dropout: float):
        super().__init__()
        self.first = _MessageLayer(in_features, hidden, dropout)
        self.second = _MessageLayer(hidden, hidden, dropout)
        self.head = nn.Linear(hidden, 1)

    def _logits(self, state: Tensor) -> Tensor:
        # In half precision many transactions at the top of a queue would tie.
        with torch.autocast(state.device.type, enabled=False):
            return self.head(state.float()).squeeze(-1)

    def _first(self, graph: EventGraph, rows: Tensor, projected: Tensor | None = None) -> Tensor:
        links, valid, edges = graph.context(rows)
        if projected is None:
            unique, inverse = torch.unique(links, return_inverse=True)
            projected = self.first.project(graph.features.index_select(0, unique))
            links = inverse
        return self.first(graph.features.index_select(0, rows), _gather(projected, links), edges, valid)

    def forward(self, graph: EventGraph, rows: Tensor) -> Tensor:
        links, valid, edges = graph.context(rows)
        needed, local = torch.unique(torch.cat((rows, links.flatten())), return_inverse=True)
        states = self._first(graph, needed)
        center = states.index_select(0, local[:len(rows)])
        link_rows = local[len(rows):].view_as(links)
        state = self.second(center, _gather(self.second.project(states), link_rows), edges, valid)
        return self._logits(state)

    @torch.inference_mode()
    def score(self, graph: EventGraph, plan: ScorePlan, batch_size: int) -> Tensor:
        """Score in eval mode by computing each required first-layer state once."""
        if not len(plan.rows):
            return graph.features.new_empty(0)
        # This projection is row-local. Only the causal links gather its output.
        projected = self.first.project(graph.features[:plan.project_stop])
        states = projected.new_empty((len(plan.needed), projected.shape[-1]))
        for start, rows in enumerate(plan.needed.split(batch_size)):
            offset = start * batch_size
            states[offset:offset + len(rows)] = self._first(graph, rows, projected)
        del projected
        projected = self.second.project(states)
        scores = graph.features.new_empty(len(plan.rows))
        for start, rows in enumerate(plan.rows.split(batch_size)):
            links, valid, edges = graph.context(rows)
            center = states.index_select(0, plan.local[rows].long())
            state = self.second(center, _gather(projected, plan.local[links].long()), edges, valid)
            offset = start * batch_size
            scores[offset:offset + len(rows)] = self._logits(state)
        return scores

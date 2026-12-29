from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data


def build_graph(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    columns: Sequence[str],
) -> Data:
    """Build a directed PyG Data graph preserving node row order and edge direction."""
    tx_ids = nodes["tx_id"].to_numpy(dtype=np.int64, copy=True)
    # Positional index maps each tx_id to its row number regardless of DataFrame index.
    tx_index = pd.Index(tx_ids)

    src_tx = edges["src"].to_numpy(dtype=np.int64, copy=False)
    dst_tx = edges["dst"].to_numpy(dtype=np.int64, copy=False)
    src_idx = tx_index.get_indexer(src_tx)
    dst_idx = tx_index.get_indexer(dst_tx)

    missing_mask = (src_idx < 0) | (dst_idx < 0)
    if missing_mask.any():
        missing_ids = sorted(
            set(src_tx[src_idx < 0].tolist()) | set(dst_tx[dst_idx < 0].tolist())
        )
        preview = missing_ids[:10]
        suffix = f" (and {len(missing_ids) - 10} more)" if len(missing_ids) > 10 else ""
        raise ValueError(f"Edges reference unknown tx_id(s): {preview}{suffix}")

    edge_index = torch.from_numpy(
        np.stack([src_idx, dst_idx], axis=0).astype(np.int64, copy=False)
    )
    x = torch.from_numpy(nodes[list(columns)].to_numpy(dtype=np.float32, copy=True))
    y = torch.from_numpy(nodes["label"].to_numpy(dtype=np.int64, copy=True))
    time_step = torch.from_numpy(nodes["time_step"].to_numpy(dtype=np.int64, copy=True))
    tx_id = torch.from_numpy(tx_ids)

    return Data(x=x, edge_index=edge_index, y=y, time_step=time_step, tx_id=tx_id)


def snapshot(graph: Data, step: int) -> Data:
    """Extract the induced subgraph for a single time step with nodes relabeled from 0."""
    mask = graph.time_step == step
    if not bool(mask.any()):
        raise ValueError(f"No nodes found for time step {step}")

    device = graph.time_step.device
    node_idx = torch.nonzero(mask, as_tuple=False).view(-1)
    edge_mask = mask[graph.edge_index[0]] & mask[graph.edge_index[1]]

    # Relabel kept global node indices to contiguous 0..k-1 preserving node order.
    relabel = torch.full(
        (graph.time_step.size(0),), -1, dtype=torch.int64, device=device
    )
    relabel[node_idx] = torch.arange(node_idx.numel(), dtype=torch.int64, device=device)
    sub_edge_index = relabel[graph.edge_index[:, edge_mask]]

    return Data(
        x=graph.x[mask],
        edge_index=sub_edge_index,
        y=graph.y[mask],
        time_step=graph.time_step[mask],
        tx_id=graph.tx_id[mask],
    )

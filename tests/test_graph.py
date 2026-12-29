from __future__ import annotations

import pandas as pd
import pytest
import torch

from finguard.data.graph_builder import build_graph, snapshot


def _sample_nodes() -> pd.DataFrame:
    # Unsorted tx_ids and non-default index to verify positional node mapping.
    return pd.DataFrame(
        {
            "tx_id": [500, 100, 300, 200, 400],
            "time_step": [1, 1, 2, 2, 2],
            "local_1": [1.0, 2.0, 3.0, 4.0, 5.0],
            "local_2": [10.0, 20.0, 30.0, 40.0, 50.0],
            "agg_1": [-1.0, -2.0, -3.0, -4.0, -5.0],
            "label": [1, 0, -1, 1, 0],
        },
        index=[10, 20, 30, 40, 50],
    )


def _sample_edges() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "src": [500, 300, 400],
            "dst": [100, 200, 300],
        }
    )


def test_build_graph_maps_unsorted_tx_ids_and_preserves_direction_and_dtypes() -> None:
    nodes = _sample_nodes()
    edges = _sample_edges()
    cols = ["agg_1", "local_2", "local_1"]

    graph = build_graph(nodes, edges, cols)

    assert graph.x.dtype == torch.float32
    assert graph.edge_index.dtype == torch.int64
    assert graph.y.dtype == torch.int64
    assert graph.time_step.dtype == torch.int64
    assert graph.tx_id.dtype == torch.int64

    # Node positions follow row order: 500->0, 100->1, 300->2, 200->3, 400->4.
    assert graph.tx_id.tolist() == [500, 100, 300, 200, 400]
    assert graph.y.tolist() == [1, 0, -1, 1, 0]
    assert graph.time_step.tolist() == [1, 1, 2, 2, 2]

    # Directed edges: 500->100 (0->1), 300->200 (2->3), 400->300 (4->2).
    assert graph.edge_index.tolist() == [[0, 2, 4], [1, 3, 2]]

    # Feature columns follow the exact requested order.
    expected_x = torch.tensor(
        [
            [-1.0, 10.0, 1.0],
            [-2.0, 20.0, 2.0],
            [-3.0, 30.0, 3.0],
            [-4.0, 40.0, 4.0],
            [-5.0, 50.0, 5.0],
        ],
        dtype=torch.float32,
    )
    assert torch.equal(graph.x, expected_x)


def test_build_graph_handles_empty_edges() -> None:
    nodes = _sample_nodes()
    empty_edges = pd.DataFrame({"src": pd.Series(dtype="int64"), "dst": pd.Series(dtype="int64")})

    graph = build_graph(nodes, empty_edges, ["local_1", "local_2"])

    assert graph.edge_index.shape == (2, 0)
    assert graph.edge_index.dtype == torch.int64


def test_build_graph_raises_on_unknown_tx_id() -> None:
    nodes = _sample_nodes()

    bad_src = pd.DataFrame({"src": [999], "dst": [100]})
    with pytest.raises(ValueError, match="999"):
        build_graph(nodes, bad_src, ["local_1"])

    bad_dst = pd.DataFrame({"src": [500], "dst": [888]})
    with pytest.raises(ValueError, match="888"):
        build_graph(nodes, bad_dst, ["local_1"])


def test_snapshot_relabels_nodes_and_preserves_edges_and_labels() -> None:
    nodes = _sample_nodes()
    edges = _sample_edges()
    graph = build_graph(nodes, edges, ["local_1", "agg_1"])

    sub = snapshot(graph, step=2)

    # Step 2 nodes are tx_ids [300, 200, 400], relabeled to [0, 1, 2].
    assert sub.num_nodes == 3
    assert sub.tx_id.tolist() == [300, 200, 400]
    assert sub.y.tolist() == [-1, 1, 0]
    assert sub.time_step.tolist() == [2, 2, 2]
    # Step 2 directed edges: 300->200 (0->1) and 400->300 (2->0).
    assert sub.edge_index.tolist() == [[0, 2], [1, 0]]
    assert torch.equal(
        sub.x,
        torch.tensor([[3.0, -3.0], [4.0, -4.0], [5.0, -5.0]], dtype=torch.float32),
    )


def test_snapshot_drops_edges_leaving_step() -> None:
    nodes = _sample_nodes()
    edges = pd.DataFrame({"src": [500, 300], "dst": [300, 200]})
    graph = build_graph(nodes, edges, ["local_1"])

    sub = snapshot(graph, step=1)
    assert sub.tx_id.tolist() == [500, 100]
    assert sub.edge_index.shape == (2, 0)


def test_snapshot_raises_when_step_has_no_nodes() -> None:
    graph = build_graph(_sample_nodes(), _sample_edges(), ["local_1"])

    with pytest.raises(ValueError, match="99"):
        snapshot(graph, step=99)

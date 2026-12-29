from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finguard.data.rewire import rewire


def _sample_graph() -> tuple[pd.DataFrame, pd.DataFrame]:
    # Two time steps with 12 nodes each and non-trivial directed edge structure.
    nodes = pd.DataFrame(
        {
            "tx_id": list(range(100, 112)) + list(range(200, 212)),
            "time_step": [1] * 12 + [2] * 12,
        }
    )
    step1_src = [100, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 101, 103, 105]
    step1_dst = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 100, 102, 105, 107, 109]
    step2_src = [200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 200, 204]
    step2_dst = [201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 200, 205, 208]
    edges = pd.DataFrame({"src": step1_src + step2_src, "dst": step1_dst + step2_dst})
    return nodes, edges


def test_rewire_none_returns_empty_typed_dataframe_without_mutating_inputs() -> None:
    nodes, edges = _sample_graph()
    nodes_orig = nodes.copy(deep=True)
    edges_orig = edges.copy(deep=True)

    out = rewire(nodes, edges, mode="none", seed=42)

    assert out.empty
    assert out.columns.tolist() == ["src", "dst"]
    assert out["src"].dtype == np.int64
    assert out["dst"].dtype == np.int64
    pd.testing.assert_frame_equal(nodes, nodes_orig)
    pd.testing.assert_frame_equal(edges, edges_orig)


@pytest.mark.parametrize("mode", ["random", "degree"])
def test_rewire_preserves_step_counts_simplicity_and_determinism(mode: str) -> None:
    nodes, edges = _sample_graph()
    nodes_orig = nodes.copy(deep=True)
    edges_orig = edges.copy(deep=True)
    tx_to_step = nodes.set_index("tx_id")["time_step"]

    out1 = rewire(nodes, edges, mode=mode, seed=42)
    out2 = rewire(nodes, edges, mode=mode, seed=42)
    out3 = rewire(nodes, edges, mode=mode, seed=123)

    pd.testing.assert_frame_equal(nodes, nodes_orig)
    pd.testing.assert_frame_equal(edges, edges_orig)
    pd.testing.assert_frame_equal(out1, out2)

    # Different seeds should produce different edge sets on this 30-edge graph.
    pairs1 = set(zip(out1["src"].tolist(), out1["dst"].tolist()))
    pairs3 = set(zip(out3["src"].tolist(), out3["dst"].tolist()))
    assert pairs1 != pairs3

    # No self-loops and no duplicate edges.
    assert (out1["src"] != out1["dst"]).all()
    assert len(pairs1) == len(out1)

    # No cross-step edges and exact per-step edge counts preserved.
    src_steps = out1["src"].map(tx_to_step)
    dst_steps = out1["dst"].map(tx_to_step)
    assert (src_steps == dst_steps).all()
    orig_counts = edges["src"].map(tx_to_step).value_counts().sort_index()
    new_counts = src_steps.value_counts().sort_index()
    pd.testing.assert_series_equal(orig_counts, new_counts)


def test_rewire_degree_preserves_exact_in_and_out_degrees() -> None:
    nodes, edges = _sample_graph()

    out = rewire(nodes, edges, mode="degree", seed=7)

    all_tx = sorted(nodes["tx_id"].tolist())
    orig_out = edges["src"].value_counts().reindex(all_tx, fill_value=0)
    new_out = out["src"].value_counts().reindex(all_tx, fill_value=0)
    orig_in = edges["dst"].value_counts().reindex(all_tx, fill_value=0)
    new_in = out["dst"].value_counts().reindex(all_tx, fill_value=0)

    pd.testing.assert_series_equal(orig_out, new_out)
    pd.testing.assert_series_equal(orig_in, new_in)


def test_rewire_raises_on_impossible_graphs_and_invalid_mode() -> None:
    nodes, edges = _sample_graph()
    with pytest.raises(ValueError, match="Unknown rewire mode"):
        rewire(nodes, edges, mode="shuffle", seed=1)

    # Random mode: 3 edges on 2 nodes exceeds n*(n-1) = 2.
    tiny_nodes = pd.DataFrame({"tx_id": [1, 2], "time_step": [1, 1]})
    too_many = pd.DataFrame({"src": [1, 2, 1], "dst": [2, 1, 2]})
    with pytest.raises(ValueError):
        rewire(tiny_nodes, too_many, mode="random", seed=1)

    # Degree mode: out-degree 2 on 2 nodes cannot avoid self-loop or duplicate.
    bad_deg_nodes = pd.DataFrame({"tx_id": [1, 2], "time_step": [1, 1]})
    bad_deg_edges = pd.DataFrame({"src": [1, 1], "dst": [2, 1]})
    with pytest.raises(ValueError):
        rewire(bad_deg_nodes, bad_deg_edges, mode="degree", seed=1)

    # Degree mode: 3 nodes where node 1 has out=2 and node 2 has in=2 forces a duplicate edge.
    dup_nodes = pd.DataFrame({"tx_id": [1, 2, 3], "time_step": [1, 1, 1]})
    dup_edges = pd.DataFrame({"src": [1, 1], "dst": [2, 2]})
    with pytest.raises(ValueError):
        rewire(dup_nodes, dup_edges, mode="degree", seed=1)

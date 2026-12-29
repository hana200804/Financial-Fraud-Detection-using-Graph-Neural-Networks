from __future__ import annotations

import numpy as np
import pandas as pd

VALID_MODES = {"none", "random", "degree"}


def _empty_edges() -> pd.DataFrame:
    return pd.DataFrame(
        {"src": pd.Series(dtype="int64"), "dst": pd.Series(dtype="int64")}
    )


def _sample_random_edges(
    n_nodes: int, n_edges: int, rng: np.random.Generator, step: int
) -> tuple[np.ndarray, np.ndarray]:
    max_edges = n_nodes * (n_nodes - 1)
    if n_edges > max_edges:
        raise ValueError(
            f"Cannot sample {n_edges} simple directed edges on {n_nodes} nodes in time step {step}"
        )

    # Dense small graphs: sample without replacement directly over all ordered non-self pairs.
    if max_edges <= 200_000 and n_edges > max_edges // 4:
        flat = rng.choice(max_edges, size=n_edges, replace=False)
        u = flat // (n_nodes - 1)
        v = flat % (n_nodes - 1)
        v = v + (v >= u)
        return u.astype(np.int64), v.astype(np.int64)

    # Sparse graphs: draw vectorized non-self pairs and resample only rare collisions.
    chosen = np.empty(0, dtype=np.int64)
    while chosen.size < n_edges:
        need = n_edges - chosen.size
        batch = need + max(16, need // 20)
        u = rng.integers(0, n_nodes, size=batch, dtype=np.int64)
        v = rng.integers(0, n_nodes - 1, size=batch, dtype=np.int64)
        v = v + (v >= u)
        keys = u * n_nodes + v
        merged = np.unique(np.concatenate([chosen, keys]))
        if merged.size > n_edges:
            if chosen.size == 0:
                chosen = keys[:n_edges]
                chosen = np.unique(chosen)
            else:
                new_keys = np.setdiff1d(np.unique(keys), chosen, assume_unique=True)
                rng.shuffle(new_keys)
                chosen = np.concatenate([chosen, new_keys[:need]])
        else:
            chosen = merged

    u = chosen // n_nodes
    v = chosen % n_nodes
    return u.astype(np.int64), v.astype(np.int64)


def _rewire_degree_preserving(
    src_in: np.ndarray,
    dst_in: np.ndarray,
    n_nodes: int,
    rng: np.random.Generator,
    step: int,
) -> tuple[np.ndarray, np.ndarray]:
    n_edges = src_in.size
    if n_edges == 0:
        return src_in.copy(), dst_in.copy()

    # Fast impossibility check: a simple directed graph cannot exceed degree n - 1 per node.
    if (
        np.bincount(src_in, minlength=n_nodes).max() >= n_nodes
        or np.bincount(dst_in, minlength=n_nodes).max() >= n_nodes
    ):
        raise ValueError(
            f"Degree sequence in time step {step} cannot form a simple directed graph"
        )

    max_restarts = 20
    max_swaps = max(500, 10 * n_edges)
    src = src_in.copy()

    for _ in range(max_restarts):
        dst = rng.permutation(dst_in)
        keys = src * n_nodes + dst
        if not (src == dst).any() and np.unique(keys).size == n_edges:
            return src, dst

        edge_counts: dict[int, int] = {}
        bad_indices: list[int] = []
        for idx, (u, v, key) in enumerate(zip(src.tolist(), dst.tolist(), keys.tolist())):
            prev = edge_counts.get(key, 0)
            edge_counts[key] = prev + 1
            if u == v or prev > 0:
                bad_indices.append(idx)

        swaps_tried = 0
        for i in bad_indices:
            while swaps_tried < max_swaps:
                a = int(src[i])
                b = int(dst[i])
                k_ab = a * n_nodes + b
                if a != b and edge_counts.get(k_ab, 0) == 1:
                    break

                swaps_tried += 1
                j = int(rng.integers(0, n_edges))
                if j == i:
                    continue
                c = int(src[j])
                d = int(dst[j])
                if a == d or c == b:
                    continue

                k_cd = c * n_nodes + d
                k_ad = a * n_nodes + d
                k_cb = c * n_nodes + b
                if k_ad == k_cb:
                    continue

                # Check whether either replacement edge already exists outside {i, j}.
                rem_ad = edge_counts.get(k_ad, 0) - int(k_ad == k_ab) - int(k_ad == k_cd)
                if rem_ad > 0:
                    continue
                rem_cb = edge_counts.get(k_cb, 0) - int(k_cb == k_ab) - int(k_cb == k_cd)
                if rem_cb > 0:
                    continue

                dst[i] = d
                dst[j] = b
                edge_counts[k_ab] -= 1
                if edge_counts[k_ab] == 0:
                    del edge_counts[k_ab]
                edge_counts[k_cd] -= 1
                if edge_counts[k_cd] == 0:
                    del edge_counts[k_cd]
                edge_counts[k_ad] = edge_counts.get(k_ad, 0) + 1
                edge_counts[k_cb] = edge_counts.get(k_cb, 0) + 1
                break

        final_keys = src * n_nodes + dst
        if not (src == dst).any() and np.unique(final_keys).size == n_edges:
            return src, dst

    raise ValueError(
        f"Failed to produce a simple degree-preserving rewiring in time step {step}"
    )


def rewire(nodes: pd.DataFrame, edges: pd.DataFrame, mode: str, seed: int) -> pd.DataFrame:
    """Rewire edges independently within each time step without mutating inputs."""
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown rewire mode: {mode}")
    if mode == "none" or len(edges) == 0:
        return _empty_edges()

    tx_to_step = pd.Series(
        nodes["time_step"].to_numpy(dtype=np.int64, copy=False),
        index=nodes["tx_id"].to_numpy(dtype=np.int64, copy=False),
    )
    in_nodes = edges["src"].isin(tx_to_step.index) & edges["dst"].isin(tx_to_step.index)
    kept = edges.loc[in_nodes]
    if len(kept) == 0:
        return _empty_edges()

    src_steps = kept["src"].map(tx_to_step).to_numpy(dtype=np.int64, copy=False)
    dst_steps = kept["dst"].map(tx_to_step).to_numpy(dtype=np.int64, copy=False)
    if (src_steps != dst_steps).any():
        raise ValueError("Input edges must not connect nodes from different time steps")

    kept_with_step = pd.DataFrame(
        {
            "src": kept["src"].to_numpy(dtype=np.int64, copy=False),
            "dst": kept["dst"].to_numpy(dtype=np.int64, copy=False),
            "time_step": src_steps,
        }
    )
    edges_by_step = {
        int(step): grp for step, grp in kept_with_step.groupby("time_step", sort=True)
    }

    rng = np.random.default_rng(seed)
    out_src: list[np.ndarray] = []
    out_dst: list[np.ndarray] = []

    for step, node_grp in nodes.groupby("time_step", sort=True):
        step_int = int(step)
        edge_grp = edges_by_step.get(step_int)
        if edge_grp is None or len(edge_grp) == 0:
            continue

        step_tx = node_grp["tx_id"].to_numpy(dtype=np.int64, copy=False)
        n_nodes = step_tx.size
        n_edges = len(edge_grp)

        if mode == "random":
            u_idx, v_idx = _sample_random_edges(n_nodes, n_edges, rng, step_int)
        else:
            tx_index = pd.Index(step_tx)
            u_orig = tx_index.get_indexer(edge_grp["src"].to_numpy(dtype=np.int64, copy=False))
            v_orig = tx_index.get_indexer(edge_grp["dst"].to_numpy(dtype=np.int64, copy=False))
            u_idx, v_idx = _rewire_degree_preserving(u_orig, v_orig, n_nodes, rng, step_int)

        out_src.append(step_tx[u_idx])
        out_dst.append(step_tx[v_idx])

    if not out_src:
        return _empty_edges()

    return pd.DataFrame(
        {
            "src": np.concatenate(out_src).astype(np.int64, copy=False),
            "dst": np.concatenate(out_dst).astype(np.int64, copy=False),
        }
    )

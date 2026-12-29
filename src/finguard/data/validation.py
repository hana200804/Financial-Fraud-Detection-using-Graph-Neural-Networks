import numpy as np
import pandas as pd

from finguard.data.loader import AGGREGATED, LOCAL


def validate(nodes: pd.DataFrame, edges: pd.DataFrame, expected: dict | None = None) -> None:
    errors = []
    if nodes["tx_id"].duplicated().any():
        errors.append("Duplicate tx_id in nodes")
    if not np.isfinite(nodes[LOCAL + AGGREGATED].to_numpy()).all():
        errors.append("Non-finite features in nodes")
    if not nodes["label"].isin([1, 0, -1]).all():
        errors.append("Invalid labels in nodes")

    steps = pd.Index(nodes["time_step"].unique()).sort_values()
    if steps.empty or not steps.equals(pd.RangeIndex(1, len(steps) + 1)):
        errors.append("Time steps must be consecutive starting at 1")

    metadata = nodes[["tx_id", "time_step"]].drop_duplicates("tx_id")
    step_by_id = metadata.set_index("tx_id")["time_step"]
    source_steps = edges["src"].map(step_by_id)
    destination_steps = edges["dst"].map(step_by_id)
    if not edges[["src", "dst"]].isin(step_by_id.index).all().all():
        errors.append("Edges reference an unknown tx_id")
    if edges.duplicated(["src", "dst"]).any():
        errors.append("Duplicate edges")
    if edges["src"].eq(edges["dst"]).any():
        errors.append("Self-loops in edges")
    if (
        source_steps.notna() & destination_steps.notna() & source_steps.ne(destination_steps)
    ).any():
        errors.append("Edges connect nodes in different time steps")

    if expected is not None:
        counts = {
            "nodes": len(nodes),
            "edges": len(edges),
            "time_steps": len(steps),
            "illicit": nodes["label"].eq(1).sum(),
            "licit": nodes["label"].eq(0).sum(),
            "unknown": nodes["label"].eq(-1).sum(),
        }
        for name, count in counts.items():
            if name in expected and count != expected[name]:
                errors.append(f"{name}: expected {expected[name]}, found {count}")

    if errors:
        raise ValueError("\n".join(errors))

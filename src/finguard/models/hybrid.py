import pandas as pd

from finguard.data.preprocessing import feature_columns
from finguard.models.baselines import train
from finguard.models.neural import embed, train_neural


def _forest_features(
    nodes: pd.DataFrame, edges: pd.DataFrame, columns: list[str], gnn: dict | None, device: str
) -> pd.DataFrame:
    raw = nodes[columns]
    if gnn is None:
        return raw
    return pd.concat([raw, embed(gnn, nodes, edges, device)], axis=1)


def train_hybrid(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    spec: dict,
    mode: str,
    config: dict,
    neural_params: dict,
    forest_params: dict,
    seed: int,
    device: str,
) -> dict:
    train_nodes = nodes.loc[nodes["split"].eq("train")]
    val = nodes.loc[nodes["split"].eq("val")]
    gnn_kind = spec.get("gnn")
    gnn_nodes = forest_nodes = train_nodes
    if mode == "holdout":
        forest_steps = config["forest_steps"]
        forest_nodes = train_nodes.loc[train_nodes["time_step"].between(*forest_steps)]
        if gnn_kind is not None:
            gnn_steps = config["gnn_steps"]
            if gnn_steps[1] >= forest_steps[0]:
                raise ValueError("Holdout GNN steps must precede Random Forest steps")
            gnn_nodes = train_nodes.loc[train_nodes["time_step"].between(*gnn_steps)]
    elif mode != "in_sample" or gnn_kind is None:
        raise ValueError(f"Invalid mode for this experiment: {mode}")

    columns = feature_columns(spec["features"])
    gnn = None
    if gnn_kind is not None:
        gnn = train_neural(
            pd.concat([gnn_nodes, val]), edges, gnn_kind, columns, neural_params, seed, device
        )

    forest_x = _forest_features(forest_nodes, edges, columns, gnn, device)
    val_x = _forest_features(val, edges, columns, gnn, device)
    forest_data = pd.concat(
        [
            forest_x.assign(label=forest_nodes["label"], split="train"),
            val_x.assign(label=val["label"], split="val"),
        ]
    )
    trained = train(forest_data, "random_forest", forest_x.columns.tolist(), forest_params, seed)
    return {**trained, "gnn": gnn}


def score_hybrid(artifact: dict, nodes: pd.DataFrame, edges: pd.DataFrame, device: str) -> pd.Series:
    gnn = artifact["gnn"]
    columns = artifact["columns"] if gnn is None else gnn["columns"]
    features = _forest_features(nodes, edges, columns, gnn, device)
    scores = artifact["model"].predict_proba(features[artifact["columns"]])[:, 1]
    return pd.Series(scores, index=nodes.index, name="score")

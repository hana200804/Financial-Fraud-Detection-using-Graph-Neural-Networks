import random

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATConv, GCNConv, SAGEConv
from torch_geometric.utils import to_undirected

from finguard.data.graph_builder import build_graph
from finguard.evaluation.threshold import best_f1_threshold


class NodeClassifier(nn.Module):
    def __init__(
        self, kind: str, in_features: int, hidden: int, layers: int, dropout: float, heads: int = 1
    ):
        super().__init__()
        transforms = {"mlp": nn.Linear, "gcn": GCNConv, "graphsage": SAGEConv, "gat": GATConv}
        if kind not in transforms:
            raise ValueError(f"Unknown model kind: {kind}")
        if layers < 1:
            raise ValueError("layers must be at least 1")

        self.kind = kind
        widths = [in_features] + [hidden] * (layers - 1)
        if kind == "gat":
            if heads < 1 or hidden % heads != 0:
                raise ValueError("GAT hidden size must be divisible by a positive number of heads")
            self.layers = nn.ModuleList(
                GATConv(width, hidden // heads, heads=heads, concat=True) for width in widths
            )
        else:
            options = {"aggr": "mean"} if kind == "graphsage" else {}
            transform = transforms[kind]
            self.layers = nn.ModuleList(transform(width, hidden, **options) for width in widths)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def embed(self, x: Tensor, edge_index: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x) if self.kind == "mlp" else layer(x, edge_index)
            x = self.dropout(torch.relu(x))
        return x

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        return self.head(self.embed(x, edge_index)).squeeze(-1)


def _graph(nodes: pd.DataFrame, edges: pd.DataFrame, columns: list[str], undirected: bool) -> Data:
    ids = nodes["tx_id"]
    inside = edges["src"].isin(ids) & edges["dst"].isin(ids)
    graph = build_graph(nodes, edges.loc[inside], columns)
    if undirected:
        # Match the two-way neighborhood used by the published aggregated features.
        graph.edge_index = to_undirected(graph.edge_index, num_nodes=graph.num_nodes)
    return graph


def _model(kind: str, columns: list[str], params: dict) -> NodeClassifier:
    return NodeClassifier(
        kind,
        len(columns),
        params["hidden"],
        params["layers"],
        params["dropout"],
        heads=params.get("heads", 1),
    )


def _focal_loss(logits: Tensor, labels: Tensor) -> Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    # exp(-BCE) is p_t. expm1 preserves the small difference from 1 for easy samples.
    return ((-torch.expm1(-bce)).square() * bce).mean()


def _loss_function(params: dict, features: Tensor):
    loss = params.get("loss", "weighted_bce")
    if loss == "weighted_bce":
        return nn.BCEWithLogitsLoss(pos_weight=features.new_tensor([params["pos_weight"]]))
    if loss == "bce":
        return nn.BCEWithLogitsLoss()
    if loss == "focal":
        return _focal_loss
    raise ValueError(f"Unknown loss: {loss}")


@torch.no_grad()
def _probabilities(model: NodeClassifier, graph: Data) -> Tensor:
    model.eval()
    return model(graph.x, graph.edge_index).sigmoid()


def train_neural(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    kind: str,
    columns: list[str],
    params: dict,
    seed: int,
    device: str,
) -> dict:
    max_epochs, eval_every, patience = params["max_epochs"], params["eval_every"], params["patience"]
    if min(max_epochs, eval_every, patience) < 1:
        raise ValueError("max_epochs, eval_every and patience must be positive")

    train = _graph(nodes.loc[nodes["split"].eq("train")], edges, columns, params["undirected"])
    val = _graph(nodes.loc[nodes["split"].eq("val")], edges, columns, params["undirected"])
    train_mask = (train.y == 0) | (train.y == 1)
    val_mask = (val.y == 0) | (val.y == 1)
    val_labels = val.y[val_mask].numpy()
    if not train_mask.any():
        raise ValueError("Train must contain labelled nodes")
    if np.unique(val_labels).size != 2:
        raise ValueError("Validation must contain both classes")

    # Fit on every train node. Unknown nodes can still contribute messages.
    scale, mean = torch.std_mean(train.x, dim=0, correction=0)
    scale = torch.where(scale == 0, 1.0, scale)
    for graph in (train, val):
        graph.x = (graph.x - mean) / scale
        graph.to(device)
    train_mask, val_mask = train_mask.to(device), val_mask.to(device)
    train_labels = train.y[train_mask].float()

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.device(device).type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = _model(kind, columns, params).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"]
    )
    loss_fn = _loss_function(params, train.x)
    best_ap, best_epoch, best_state = float("-inf"), 0, None
    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(train.x, train.edge_index)
        loss = loss_fn(logits[train_mask], train_labels)
        loss.backward()
        optimizer.step()
        if epoch % eval_every == 0 or epoch == max_epochs:
            scores = _probabilities(model, val)[val_mask].double().cpu().numpy()
            ap = average_precision_score(val_labels, scores)
            if ap > best_ap:
                best_ap, best_epoch = ap, epoch
                best_state = {
                    name: weights.to("cpu", copy=True) for name, weights in model.state_dict().items()
                }
        if best_epoch and epoch - best_epoch >= patience:
            break

    model.load_state_dict(best_state)
    scores = _probabilities(model, val)[val_mask].double().cpu().numpy()
    return {
        "seed": seed,
        "kind": kind,
        "columns": list(columns),
        "params": dict(params),
        "threshold": best_f1_threshold(val_labels, scores),
        "state_dict": best_state,
        "scaler_mean": mean,
        "scaler_scale": scale,
        "best_epoch": best_epoch,
        "epochs_run": epoch,
    }


def _inference(
    artifact: dict, nodes: pd.DataFrame, edges: pd.DataFrame, device: str
) -> tuple[NodeClassifier, Data]:
    columns, params = artifact["columns"], artifact["params"]
    graph = _graph(nodes, edges, columns, params["undirected"])
    mean, scale = artifact["scaler_mean"].cpu(), artifact["scaler_scale"].cpu()
    graph.x = (graph.x - mean) / scale
    model = _model(artifact["kind"], columns, params).to(device)
    model.load_state_dict(artifact["state_dict"])
    return model, graph.to(device)


def score(artifact: dict, nodes: pd.DataFrame, edges: pd.DataFrame, device: str) -> pd.Series:
    model, graph = _inference(artifact, nodes, edges, device)
    probabilities = _probabilities(model, graph).double().cpu().numpy()
    return pd.Series(probabilities, index=nodes.index, name="score")


@torch.no_grad()
def embed(artifact: dict, nodes: pd.DataFrame, edges: pd.DataFrame, device: str) -> pd.DataFrame:
    model, graph = _inference(artifact, nodes, edges, device)
    model.eval()
    embedding = model.embed(graph.x, graph.edge_index).cpu().numpy()
    names = [f"emb_{i}" for i in range(embedding.shape[1])]
    return pd.DataFrame(embedding, index=nodes.index, columns=names)

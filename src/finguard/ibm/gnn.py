import random

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import Tensor, nn
from torch_geometric.nn import GINEConv

from finguard.evaluation.threshold import best_f1_threshold


class _Asinh(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        # GINEConv infers the node width from the first module.
        self.in_features = hidden

    def forward(self, x: Tensor) -> Tensor:
        return x.asinh()


def _gine(in_features: int, hidden: int) -> GINEConv:
    update = nn.Sequential(
        _Asinh(hidden), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden)
    )
    return GINEConv(update, edge_dim=in_features)


class EdgeClassifier(nn.Module):
    def __init__(self, kind: str, in_features: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        if kind not in {"mlp", "gine", "gine_bi"}:
            raise ValueError(f"Unknown model kind: {kind}")
        self.hidden = hidden
        self.edge_projection = nn.Linear(in_features, hidden)
        self.head = nn.Sequential(
            nn.Linear(3 * hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1)
        )
        self.convs = nn.ModuleList(_gine(in_features, hidden) for _ in range(layers) if kind != "mlp")
        self.reverse_convs = nn.ModuleList(
            _gine(in_features, hidden) for _ in range(layers) if kind == "gine_bi"
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, edge_index: Tensor | None, edge_attr: Tensor, num_nodes: int, scored: slice
    ) -> Tensor:
        attributes = self.edge_projection(edge_attr[scored])
        if not self.convs:
            nodes_at_edges = attributes.new_zeros((len(attributes), 2 * self.hidden))
            return self.head(torch.cat((nodes_at_edges, attributes), dim=1)).squeeze(-1)

        src, dst = edge_index[:, scored]
        keep = edge_index[0] != edge_index[1]
        if not keep.all():
            edge_index, edge_attr = edge_index[:, keep], edge_attr[keep]
        hidden = attributes.new_zeros((num_nodes, self.hidden))
        if self.reverse_convs:
            reverse = edge_index.flip(0)
        for layer, conv in enumerate(self.convs):
            update = conv(hidden, edge_index, edge_attr)
            if self.reverse_convs:
                update = update + self.reverse_convs[layer](hidden, reverse, edge_attr)
            hidden = self.dropout(update.relu())
        return self.head(torch.cat((hidden[src], hidden[dst], attributes), dim=1)).squeeze(-1)


class _Windows:
    def __init__(self, tx, features, columns, days, window_days, device, message_passing):
        steps = tx["time_step"].to_numpy()
        if len(tx) != len(features) or not tx["time_step"].is_monotonic_increasing:
            raise ValueError("Transactions and features must have equal lengths and transactions must be sorted by day")
        if window_days < 1:
            raise ValueError("window_days must be positive")
        self.graphs = {}
        self.scored = {}
        if not days:
            return
        lower = steps.searchsorted(days[0] - window_days + 1)
        upper = steps.searchsorted(days[-1], side="right")
        matrix = np.array(features.iloc[lower:upper][columns], dtype=np.float32, order="C", copy=True)
        attributes = torch.from_numpy(matrix).to(device)
        endpoints = tx.iloc[lower:upper][["src", "dst"]].to_numpy().T if message_passing else None
        for day in days:
            start = steps.searchsorted(day - window_days + 1)
            day_start = steps.searchsorted(day)
            stop = steps.searchsorted(day, side="right")
            self.scored[day] = slice(day_start, stop)
            num_nodes = 0
            if endpoints is None:
                edges = None
            else:
                endpoints_in_window = endpoints[:, start - lower:stop - lower]
                nodes, indices = np.unique(endpoints_in_window.ravel(), return_inverse=True)
                num_nodes = len(nodes)
                edges = torch.from_numpy(indices.reshape(2, -1)).to(device)
            self.graphs[day] = (
                edges, attributes[start - lower:stop - lower], num_nodes,
                slice(day_start - start, stop - start),
            )


def _model(kind, columns, params, device):
    return EdgeClassifier(kind, len(columns), params["hidden"], params["layers"], params["dropout"]).to(device)


@torch.no_grad()
def _scores(model, windows, days) -> np.ndarray:
    model.eval()
    return np.concatenate(
        [model(*windows.graphs[day]).sigmoid().cpu().numpy() for day in days], dtype=np.float64
    )


def train_edges(tx, features, kind, columns, params, window_days, seed, device) -> dict:
    if not tx["split"].isin(["train", "val"]).all():
        raise ValueError("Training transactions must only contain train and val rows")
    training = tx["split"].eq("train")
    train_days = sorted(tx.loc[training, "time_step"].unique())
    val_days = sorted(tx.loc[~training, "time_step"].unique())
    val_labels = tx.loc[~training, "label"].to_numpy()
    if not train_days or np.unique(val_labels).size != 2:
        raise ValueError("Training needs train transactions and validation with both classes")
    if train_days[-1] >= val_days[0]:
        raise ValueError("Training days must precede validation days")

    max_epochs, eval_every, patience = params["max_epochs"], params["eval_every"], params["patience"]
    if min(max_epochs, eval_every, patience) < 1:
        raise ValueError("max_epochs, eval_every and patience must be positive")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.device(device).type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = _model(kind, columns, params, device)
    windows = _Windows(tx, features, columns, train_days + val_days, window_days, device, kind != "mlp")
    targets = torch.as_tensor(tx.loc[training, "label"].to_numpy(dtype=np.float32), device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(params["pos_weight"], device=device))
    best_ap, best_epoch = float("-inf"), 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        random.shuffle(train_days)
        for day in train_days:
            optimizer.zero_grad(set_to_none=True)
            logits = model(*windows.graphs[day])
            loss = loss_fn(logits, targets[windows.scored[day]])
            loss.backward()
            optimizer.step()
        del logits, loss
        if epoch % eval_every == 0 or epoch == max_epochs:
            scores = _scores(model, windows, val_days)
            ap = average_precision_score(val_labels, scores)
            if ap > best_ap:
                best_ap, best_epoch, best_scores = ap, epoch, scores
                best_state = {
                    name: weights.to("cpu", copy=True) for name, weights in model.state_dict().items()
                }
        if best_epoch and epoch - best_epoch >= patience:
            break

    return {
        "seed": seed,
        "kind": kind,
        "columns": list(columns),
        "params": dict(params),
        "window_days": window_days,
        "threshold": best_f1_threshold(val_labels, best_scores),
        "state_dict": best_state,
        "best_epoch": best_epoch,
        "epochs_run": epoch,
    }


def score_edges(artifact, tx, features, days: list[int], device) -> pd.Series:
    days = sorted(set(days).intersection(tx["time_step"].unique()))
    if not days:
        return pd.Series(index=tx.index[:0], dtype=np.float64)
    kind, columns, params = artifact["kind"], artifact["columns"], artifact["params"]
    model = _model(kind, columns, params, device)
    model.load_state_dict(artifact["state_dict"])
    windows = _Windows(tx, features, columns, days, artifact["window_days"], device, kind != "mlp")
    return pd.Series(_scores(model, windows, days), index=tx.index[tx["time_step"].isin(days)])

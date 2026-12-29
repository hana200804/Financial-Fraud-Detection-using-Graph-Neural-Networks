import json
from collections import defaultdict, deque
from functools import partial
from pathlib import Path

import pandas as pd

from finguard.models.baselines import load_model

LABELS = {-1: "unknown", 0: "licit", 1: "illicit"}
MODEL_FILES = {"baseline": "model.joblib", "hybrid": "model.joblib", "neural": "model.pt"}
TRANSACTION_FIELDS = ["tx_id", "time_step", "label", "in_degree", "out_degree"]
ALERT_FIELDS = ["tx_id", "score", "label"]


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run python scripts/build_serving.py --unlock-test after test unlock."
        )
    return path


def read_json(path: Path) -> dict:
    return json.loads(require_file(path).read_text(encoding="utf-8"))


class Scorer:
    def __init__(self, suite: str, path: Path):
        if suite == "neural":
            import torch
            from finguard.models.neural import score

            self.artifact = torch.load(path, map_location="cpu", weights_only=True)
            self.graph_score = partial(score, self.artifact, device="cpu")
            self.uses_graph = self.artifact["kind"] != "mlp"
            self.columns = self.artifact["columns"]
        else:
            self.artifact = load_model(path)
            gnn = self.artifact.get("gnn")
            self.uses_graph = gnn is not None
            self.columns = gnn["columns"] if self.uses_graph else self.artifact["columns"]
            self.graph_score = None
            if self.uses_graph:
                from finguard.models.hybrid import score_hybrid

                self.graph_score = partial(score_hybrid, self.artifact, device="cpu")

    def score(self, nodes: pd.DataFrame, edges: pd.DataFrame) -> pd.Series:
        if self.graph_score is not None:
            return self.graph_score(nodes, edges).astype("float64")

        model = self.artifact["model"]
        probabilities = model.predict_proba(nodes[self.columns])
        positive = list(model.classes_).index(1) if hasattr(model, "classes_") else 1
        return pd.Series(probabilities[:, positive], index=nodes.index, dtype="float64")


class Store:
    def __init__(self, directory: Path):
        nodes_path = require_file(directory / "transactions.parquet")
        edges_path = require_file(directory / "edges.parquet")
        self.metadata = read_json(directory / "metadata.json")
        self.evaluation = read_json(directory / "evaluation.json")
        self.drift = read_json(directory / "drift.json")
        suite = self.metadata["suite"]
        self.model = self.metadata["run"]
        self.threshold = self.metadata["threshold"]
        self.scorer = Scorer(suite, require_file(directory / MODEL_FILES[suite]))

        self.nodes = (
            pd.read_parquet(nodes_path)
            .set_index("tx_id", drop=False, verify_integrity=True)
            .rename_axis(None)
        )
        edges = pd.read_parquet(edges_path)[["src", "dst"]]
        src_steps = edges["src"].map(self.nodes["time_step"])
        dst_steps = edges["dst"].map(self.nodes["time_step"])
        if src_steps.isna().any() or not src_steps.eq(dst_steps).all():
            raise ValueError("Serving edges must connect existing transactions in the same time step")
        self.empty_edges = edges.iloc[:0]
        self.step_edges = {step: group for step, group in edges.groupby(src_steps)}

        records = self.nodes[[*TRANSACTION_FIELDS, "score", "alert"]].assign(
            label=self.nodes["label"].map(LABELS)
        )
        self.transactions = records.to_dict(orient="index")
        self.by_step = {step: group for step, group in self.nodes.groupby("time_step")}
        self.snapshots, self.alerts = {}, {}
        for step, group in records.groupby("time_step"):
            alerts = group.loc[group["alert"], ALERT_FIELDS].sort_values(
                ["score", "tx_id"], ascending=[False, True]
            )
            self.alerts[step] = alerts.to_dict("records")
            counts = group["label"].value_counts()
            self.snapshots[step] = {
                "time_step": step,
                "transactions": len(group),
                "edges": len(self.step_edges.get(step, self.empty_edges)),
                "alerts": len(alerts),
                "labels": {name: int(counts.get(name, 0)) for name in LABELS.values()},
            }

        neighbors = defaultdict(set)
        self.outgoing = defaultdict(list)
        for src, dst in edges.itertuples(index=False, name=None):
            neighbors[src].add(dst)
            neighbors[dst].add(src)
            self.outgoing[src].append(dst)
        self.neighbors = {tx_id: sorted(ids) for tx_id, ids in neighbors.items()}

    def graph(self, center: int, hops: int, limit: int) -> dict:
        distances = {center: 0}
        queue = deque([center])
        truncated = False
        while queue and not truncated:
            tx_id = queue.popleft()
            distance = distances[tx_id]
            if distance == hops:
                continue
            for neighbor in self.neighbors.get(tx_id, ()):
                if neighbor in distances:
                    continue
                if len(distances) == limit:
                    truncated = True
                    break
                distances[neighbor] = distance + 1
                queue.append(neighbor)

        return {
            "center": center,
            "nodes": [
                {**self.transactions[tx_id], "distance": distance}
                for tx_id, distance in distances.items()
            ],
            "edges": [
                {"src": src, "dst": dst}
                for src in distances
                for dst in self.outgoing.get(src, ())
                if dst in distances
            ],
            "truncated": truncated,
        }

    def predict(self, tx_ids: list[int]) -> list[dict]:
        if self.scorer.uses_graph:
            by_step = defaultdict(list)
            for tx_id in tx_ids:
                by_step[self.transactions[tx_id]["time_step"]].append(tx_id)
            scores = {}
            for step, ids in by_step.items():
                edges = self.step_edges.get(step, self.empty_edges)
                scores.update(self.scorer.score(self.by_step[step], edges).loc[ids].to_dict())
        else:
            scores = self.scorer.score(self.nodes.loc[tx_ids], self.empty_edges).to_dict()
        return [
            {"tx_id": tx_id, "score": scores[tx_id], "alert": scores[tx_id] >= self.threshold}
            for tx_id in tx_ids
        ]

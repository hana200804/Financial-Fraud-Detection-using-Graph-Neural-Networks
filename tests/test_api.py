import json

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from finguard.api.app import create_app


@pytest.fixture
def serving_dir(tmp_path):
    directory = tmp_path / "data/serving"
    directory.mkdir(parents=True)
    nodes = pd.DataFrame(
        {
            "tx_id": [10, 20, 30, 40, 50],
            "time_step": [35, 35, 35, 35, 36],
            "label": [1, 0, -1, 0, -1],
            "in_degree": [1, 1, 1, 1, 0],
            "out_degree": [1, 1, 2, 0, 0],
            "local_1": [2.0, 2.0, 3.0, -3.0, -4.0],
        }
    )
    edges = pd.DataFrame({"src": [20, 10, 30, 30], "dst": [10, 30, 20, 40]})
    model = LogisticRegression()
    model.coef_, model.intercept_, model.classes_ = np.array([[1.0]]), np.zeros(1), np.arange(2)
    columns = ["local_1"]
    model.n_features_in_ = 1
    model.feature_names_in_ = np.array(columns, dtype=object)
    scores = model.predict_proba(nodes[columns])[:, 1]
    nodes.assign(score=scores, alert=scores >= 0.5).to_parquet(
        directory / "transactions.parquet", index=False
    )
    edges.to_parquet(directory / "edges.parquet", index=False)
    joblib.dump({"model": model, "columns": columns}, directory / "model.joblib")
    metadata = {
        "run": "E05", "seed": 42, "suite": "baseline", "threshold": 0.5,
        "created_at": "2026-01-01T00:00:00+00:00", "git_commit": "fake",
    }
    documents = {
        "metadata": metadata,
        "evaluation": {
            "runs": [{
                "run": "E05",
                "val": {"average_precision": {"mean": 0.8, "std": None}},
                "test": {
                    "average_precision": {"mean": 0.6, "std": 0.1},
                    "f1": {"mean": 0.5, "std": 0.1},
                },
            }],
            "comparisons": [],
        },
        "drift": {
            "drift_step": 43,
            "steps": [{
                "time_step": 36, "transactions": 1, "illicit": 0, "average_precision": None,
                "f1": None, "psi_local": 0.2, "psi_aggregated": None,
            }],
        },
    }
    for name, document in documents.items():
        (directory / f"{name}.json").write_text(json.dumps(document), encoding="utf-8")
    return directory


@pytest.fixture
def client(serving_dir):
    with TestClient(create_app(serving_dir)) as test_client:
        yield test_client


def test_files_are_checked_at_startup(tmp_path):
    app = create_app(tmp_path)
    with pytest.raises(FileNotFoundError, match=r"transactions\.parquet.*build_serving\.py"):
        with TestClient(app):
            pytest.fail("Startup should fail")


@pytest.mark.parametrize("name", ["model.joblib", "metadata.json", "edges.parquet"])
def test_missing_artifact_has_recovery_command(serving_dir, name):
    (serving_dir / name).unlink()
    with pytest.raises(FileNotFoundError, match=rf"{name}.*--unlock-test"):
        with TestClient(create_app(serving_dir)):
            pytest.fail("Startup should fail")


def test_health_models_evaluation_and_drift(client, serving_dir):
    assert client.get("/health").json() == {"status": "ok", "model": "E05"}
    metadata = json.loads((serving_dir / "metadata.json").read_text(encoding="utf-8"))
    assert client.get("/models").json() == {
        "selected": metadata,
        "runs": [{
            "run": "E05", "val_average_precision": 0.8, "test_average_precision": 0.6,
            "test_f1": 0.5, "selected": True,
        }],
    }
    for name in ("evaluation", "drift"):
        response = client.get(f"/{name}")
        assert response.status_code == 200
        assert "NaN" not in response.text
        assert response.json() == json.loads((serving_dir / f"{name}.json").read_text(encoding="utf-8"))
    assert all(
        "schema" in operation["responses"]["200"]["content"]["application/json"]
        for path in client.get("/openapi.json").json()["paths"].values()
        for operation in path.values()
    )


def test_transaction_and_risk(client):
    assert client.get("/transactions/10").json() == {
        "tx_id": 10, "time_step": 35, "label": "illicit", "in_degree": 1, "out_degree": 1,
    }
    assert client.get("/transactions/30").json()["label"] == "unknown"
    risk = client.get("/transactions/10/risk").json()
    assert risk == {
        "tx_id": 10, "score": pytest.approx(1 / (1 + np.exp(-2))), "threshold": 0.5,
        "alert": True, "model": "E05",
    }


def test_graph_is_breadth_first_and_induced(client):
    url = "/transactions/10/graph"
    limited = client.get(url, params={"hops": 2, "limit": 3}).json()
    assert limited["center"] == 10
    assert limited["truncated"] is True
    assert [(n["tx_id"], n["distance"]) for n in limited["nodes"]] == [(10, 0), (20, 1), (30, 1)]
    assert limited["nodes"][0] == {
        "tx_id": 10, "distance": 0, "label": "illicit", "alert": True,
        "score": client.get("/transactions/10/risk").json()["score"],
    }
    assert {(e["src"], e["dst"]) for e in limited["edges"]} == {(20, 10), (10, 30), (30, 20)}
    assert client.get(url, params={"limit": 3}).json()["truncated"] is False
    full = client.get(url, params={"hops": 3, "limit": 500}).json()
    assert full["truncated"] is False
    assert full["nodes"][-1]["distance"] == 2
    assert len(full["edges"]) == 4
    assert client.get(url, params={"limit": 1}).json()["edges"] == []


def test_snapshot_alert_order_and_pagination(client):
    assert client.get("/snapshots/35").json() == {
        "time_step": 35, "transactions": 4, "edges": 4, "alerts": 3,
        "labels": {"illicit": 1, "licit": 2, "unknown": 1},
    }
    url = "/snapshots/35/alerts"
    response = client.get(url).json()
    assert response["time_step"] == 35
    assert response["total"] == 3
    assert [item["tx_id"] for item in response["items"]] == [30, 10, 20]
    assert response["items"][2] == {
        "tx_id": 20, "score": client.get("/transactions/20/risk").json()["score"], "label": "licit",
    }
    assert client.get(url, params={"limit": 1, "offset": 1}).json()["items"] == response["items"][1:2]
    assert client.get(url, params={"limit": 500, "offset": 3}).json()["items"] == []
    assert client.get("/snapshots/36/alerts").json() == {"time_step": 36, "total": 0, "items": []}


@pytest.mark.parametrize("path", [
    "/transactions/999", "/transactions/999/risk", "/transactions/999/graph",
    "/snapshots/34", "/snapshots/50/alerts",
])
def test_unknown_resource_returns_404(client, path):
    response = client.get(path)
    assert response.status_code == 404
    assert "detail" in response.json()


@pytest.mark.parametrize("path", [
    "/transactions/a", "/snapshots/a", "/transactions/10/graph?hops=0",
    "/transactions/10/graph?hops=4", "/transactions/10/graph?limit=0",
    "/transactions/10/graph?limit=501", "/snapshots/35/alerts?limit=0",
    "/snapshots/35/alerts?limit=501", "/snapshots/35/alerts?offset=-1",
])
def test_invalid_path_or_query_returns_422(client, path):
    assert client.get(path).status_code == 422


@pytest.mark.parametrize("ids", [[], [20, 20], list(range(101)), ["10"], [True]])
def test_invalid_batch_returns_422(client, ids):
    assert client.post("/predict", json={"tx_ids": ids}).status_code == 422


@pytest.mark.parametrize("value", ["NaN", "Infinity", '"\\ud800"'])
def test_values_that_json_cannot_repeat_return_422(client, value):
    response = client.post(
        "/predict", content=f'{{"tx_ids": [{value}]}}', headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "tx_ids", 0]


def test_missing_transactions_are_listed(client):
    response = client.post("/predict", json={"tx_ids": [20, 999, 998]})
    assert response.status_code == 404
    assert "999" in str(response.json()["detail"])
    assert "998" in str(response.json()["detail"])


def assert_predictions(client):
    ids = [40, 50, 10]
    response = client.post("/predict", json={"tx_ids": ids})
    assert response.status_code == 200
    batch = response.json()
    assert batch["model"] == "E05"
    assert batch["latency_ms"] >= 0
    assert [prediction["tx_id"] for prediction in batch["predictions"]] == ids
    for prediction in batch["predictions"]:
        risk = client.get(f"/transactions/{prediction['tx_id']}/risk").json()
        assert prediction["score"] == pytest.approx(risk["score"], rel=0, abs=1e-6)
        assert prediction["alert"] is risk["alert"]
    return batch["predictions"]


def test_predict_tabular(client):
    assert_predictions(client)


def test_predict_accepts_one_hundred_distinct_ids(serving_dir):
    path = serving_dir / "transactions.parquet"
    nodes = pd.read_parquet(path)
    ids = list(range(199, 99, -1))
    repeated = pd.concat([nodes.iloc[[0]]] * len(ids), ignore_index=True).assign(
        tx_id=ids, in_degree=0, out_degree=0
    )
    pd.concat([nodes, repeated], ignore_index=True).to_parquet(path, index=False)
    with TestClient(create_app(serving_dir)) as client:
        response = client.post("/predict", json={"tx_ids": ids})
        assert response.status_code == 200
        assert [item["tx_id"] for item in response.json()["predictions"]] == ids


def test_predict_rescores_with_loaded_model(serving_dir):
    path = serving_dir / "transactions.parquet"
    nodes = pd.read_parquet(path)
    nodes.assign(score=0.0, alert=False).to_parquet(path, index=False)
    with TestClient(create_app(serving_dir)) as client:
        response = client.post("/predict", json={"tx_ids": [10]})
        assert response.status_code == 200
        prediction = response.json()["predictions"][0]
        assert prediction["score"] == pytest.approx(1 / (1 + np.exp(-2)))
        assert prediction["alert"] is True


def test_predict_gnn_uses_full_step(serving_dir):
    import torch

    from finguard.models.neural import NodeClassifier, score

    model = NodeClassifier("graphsage", in_features=1, hidden=1, layers=1, dropout=0)
    with torch.no_grad():
        model.layers[0].lin_l.weight.fill_(1.0)
        model.layers[0].lin_l.bias.zero_()
        model.layers[0].lin_r.weight.zero_()
        model.head.weight.fill_(1.0)
        model.head.bias.zero_()
    artifact = {
        "kind": "graphsage", "params": {"hidden": 1, "layers": 1, "dropout": 0, "undirected": False},
        "columns": ["local_1"], "state_dict": dict(model.state_dict()),
        "scaler_mean": torch.zeros(1), "scaler_scale": torch.ones(1),
    }
    torch.save(artifact, serving_dir / "model.pt")
    (serving_dir / "model.joblib").unlink()
    path = serving_dir / "metadata.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**metadata, "suite": "neural", "threshold": 0.7}), encoding="utf-8")
    path = serving_dir / "transactions.parquet"
    nodes = pd.read_parquet(path)
    edges = pd.read_parquet(serving_dir / "edges.parquet")
    scores = score(artifact, nodes, edges, "cpu")
    nodes.assign(score=scores, alert=scores >= 0.7).to_parquet(path, index=False)

    with TestClient(create_app(serving_dir)) as client:
        predictions = assert_predictions(client)
        assert predictions[-1]["score"] > 0.8

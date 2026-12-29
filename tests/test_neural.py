import numpy as np
import pandas as pd
import pytest
import torch

from finguard.models import neural
from finguard.models.neural import NodeClassifier, embed, score, train_neural

KINDS = ("mlp", "gcn", "graphsage", "gat")
COLUMNS = ["local_2", "local_1", "local_3"]
PARAMS = {
    "hidden": 6,
    "heads": 2,
    "layers": 2,
    "dropout": 0.2,
    "lr": 0.03,
    "weight_decay": 0.0,
    "pos_weight": 2.0,
    "max_epochs": 6,
    "eval_every": 2,
    "patience": 6,
    "undirected": True,
}


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def graph_tables():
    nodes = pd.DataFrame(
        {
            "tx_id": [10, 11, 12, 13, 14, 15, 16, 20, 21, 22, 23, 30, 31],
            "time_step": [1] * 7 + [30, 30, 31, 31, 35, 35],
            "split": ["train"] * 7 + ["val"] * 4 + ["test"] * 2,
            "local_1": [3, -2, 2, -1, 1, 4, -4, 2, -2, 3, 1, 99, -99],
            "local_2": [1, 3, 2, 4, 1, 0, 2, 1, 3, 2, 4, -80, 100],
            "local_3": [2] * 13,
            "label": [1, 0, 1, 0, -1, -1, -1, 1, 0, 1, -1, 0, 1],
        },
        index=[7, 21, 1, 10, 6, 26, 14, 9, 8, 13, 19, 2, 3],
    )
    edges = pd.DataFrame({"src": [10, 12, 14, 20, 22, 30], "dst": [11, 10, 10, 21, 23, 31]})
    return nodes, edges


def assert_same_weights(first, second):
    assert first["state_dict"].keys() == second["state_dict"].keys()
    for name, weights in first["state_dict"].items():
        torch.testing.assert_close(weights, second["state_dict"][name], rtol=0, atol=0)


@pytest.mark.parametrize("kind", KINDS)
def test_classifier_embedding_and_edge_effect(kind):
    model = NodeClassifier(kind, in_features=2, hidden=4, layers=2, dropout=0.2, heads=2)
    model.eval()
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    first = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
    second = torch.tensor([[2, 2], [0, 1]], dtype=torch.long)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(0.2)
        hidden = model.embed(x, first)
        old = model(x, first)
        new = model(x, second)

    assert hidden.shape == (3, 4)
    assert old.shape == (3,)
    assert not any(isinstance(module, torch.nn.BatchNorm1d) for module in model.modules())
    assert torch.allclose(old, new) == (kind == "mlp")


def test_classifier_rejects_unknown_kind():
    with pytest.raises(ValueError, match="Unknown model"):
        NodeClassifier("other", in_features=2, hidden=4, layers=2, dropout=0.2)


@pytest.mark.parametrize("heads", [0, 3])
def test_gat_rejects_invalid_head_counts(heads):
    with pytest.raises(ValueError, match="heads"):
        NodeClassifier("gat", in_features=2, hidden=4, layers=2, dropout=0.2, heads=heads)


@pytest.mark.parametrize("kind", KINDS)
def test_train_and_score_with_an_empty_edge_list(kind, graph_tables):
    nodes, edges = graph_tables
    val = nodes.loc[nodes["split"].eq("val")]
    edges = edges.iloc[:0]
    result = train_neural(nodes, edges, kind, COLUMNS, PARAMS, seed=42, device="cpu")
    probabilities = score(result, val, edges, device="cpu")

    assert probabilities.index.equals(val.index)
    assert probabilities.dtype == np.float64
    assert probabilities.between(0, 1).all()


@pytest.mark.parametrize("kind", KINDS)
def test_same_seed_and_weights_only_reload(kind, graph_tables, tmp_path):
    nodes, edges = graph_tables
    val = nodes.loc[nodes["split"].eq("val")]
    first = train_neural(nodes, edges, kind, COLUMNS, PARAMS, seed=42, device="cpu")
    repeated = train_neural(nodes, edges, kind, COLUMNS, PARAMS, seed=42, device="cpu")
    path = tmp_path / "model.pt"
    torch.save({"experiment": "example", "seed": 42, **first}, path)
    loaded = torch.load(path, map_location="cpu", weights_only=True)

    original_scores = score(first, val, edges, device="cpu")
    assert original_scores.index.equals(val.index)
    assert first["threshold"] == repeated["threshold"] == loaded["threshold"]
    assert original_scores.min() <= first["threshold"] <= original_scores.max()
    assert_same_weights(first, repeated)
    for result in (repeated, loaded):
        pd.testing.assert_series_equal(original_scores, score(result, val, edges, device="cpu"))


@pytest.mark.parametrize("kind", KINDS)
def test_test_data_and_boundary_edges_do_not_change_training(kind, graph_tables):
    nodes, edges = graph_tables
    changed = nodes.copy()
    is_test = changed["split"].eq("test")
    changed.loc[is_test, COLUMNS] = 1000
    changed.loc[is_test, "label"] = 1 - changed.loc[is_test, "label"]
    changed_edges = pd.concat(
        [edges, pd.DataFrame({"src": [30, 31, 20], "dst": [10, 21, 10]})]
    )

    original = train_neural(nodes, edges, kind, COLUMNS, PARAMS, seed=42, device="cpu")
    modified = train_neural(changed, changed_edges, kind, COLUMNS, PARAMS, seed=42, device="cpu")
    assert_same_weights(original, modified)
    for key in ("scaler_mean", "scaler_scale"):
        torch.testing.assert_close(original[key], modified[key], rtol=0, atol=0)
    for key in ("seed", "kind", "columns", "params", "threshold", "best_epoch", "epochs_run"):
        assert original[key] == modified[key]


def test_scaler_uses_every_train_node_and_population_std(graph_tables):
    nodes, edges = graph_tables
    train = nodes.loc[nodes["split"].eq("train"), COLUMNS]
    expected_scale = train.std(ddof=0).replace(0, 1)
    result = train_neural(nodes, edges, "mlp", COLUMNS, PARAMS, seed=42, device="cpu")

    np.testing.assert_allclose(result["scaler_mean"].numpy(), train.mean(), atol=1e-6)
    np.testing.assert_allclose(result["scaler_scale"].numpy(), expected_scale, atol=1e-6)


@pytest.mark.parametrize("kind", KINDS)
def test_unlabelling_a_train_node_changes_weights(kind, graph_tables):
    nodes, edges = graph_tables
    unlabelled = nodes.copy()
    unlabelled.loc[unlabelled["tx_id"].eq(10), "label"] = -1
    original = train_neural(nodes, edges, kind, COLUMNS, PARAMS, seed=42, device="cpu")
    modified = train_neural(unlabelled, edges, kind, COLUMNS, PARAMS, seed=42, device="cpu")

    torch.testing.assert_close(original["scaler_mean"], modified["scaler_mean"], rtol=0, atol=0)
    assert any(
        not torch.equal(weights, modified["state_dict"][name])
        for name, weights in original["state_dict"].items()
    )


@pytest.mark.parametrize("kind", KINDS)
def test_isolated_unknown_nodes_do_not_enter_first_loss(kind, graph_tables, monkeypatch):
    nodes, edges = graph_tables
    changed = nodes.copy()
    isolated = changed["tx_id"].isin([15, 16])
    # Swap isolated features to preserve the scaler while changing each unknown node.
    changed.loc[isolated, COLUMNS] = changed.loc[isolated, COLUMNS].to_numpy()[::-1]
    losses = []
    original_forward = torch.nn.BCEWithLogitsLoss.forward

    def record(self, logits, labels):
        assert labels.numel() == 4
        assert set(labels.tolist()) == {0, 1}
        loss = original_forward(self, logits, labels)
        losses.append(loss.item())
        return loss

    monkeypatch.setattr(torch.nn.BCEWithLogitsLoss, "forward", record)
    params = {**PARAMS, "max_epochs": 1, "eval_every": 1}
    train_neural(nodes, edges, kind, COLUMNS, params, seed=42, device="cpu")
    train_neural(changed, edges, kind, COLUMNS, params, seed=42, device="cpu")
    assert len(losses) == 2
    assert losses[0] == pytest.approx(losses[1], abs=1e-6)


@pytest.mark.parametrize("kind", KINDS)
def test_scoring_is_invariant_to_extra_nodes_in_other_steps(kind, graph_tables):
    nodes, edges = graph_tables
    val = nodes.loc[nodes["split"].eq("val")]
    one_step = val.loc[val["time_step"].eq(30)]
    train_and_val = nodes.loc[nodes["split"].ne("test")]
    result = train_neural(nodes, edges, kind, COLUMNS, PARAMS, seed=42, device="cpu")

    scores = score(result, val, edges, device="cpu")
    pd.testing.assert_series_equal(
        scores,
        score(result, train_and_val, edges, device="cpu").loc[val.index],
        check_exact=False,
        atol=1e-6,
        rtol=0,
    )
    pd.testing.assert_series_equal(
        scores.loc[one_step.index],
        score(result, one_step, edges, device="cpu"),
        check_exact=False,
        atol=1e-6,
        rtol=0,
    )


def test_early_stopping_restores_the_best_epoch(graph_tables, monkeypatch):
    nodes, edges = graph_tables
    artificial_ap = iter([0.9, 0.8, 0.9, 0.7, 0.8, 0.9])
    monkeypatch.setattr(neural, "average_precision_score", lambda *_: next(artificial_ap))
    params = {**PARAMS, "max_epochs": 10, "patience": 3}
    stopped = train_neural(nodes, edges, "mlp", COLUMNS, params, seed=42, device="cpu")
    best = train_neural(
        nodes, edges, "mlp", COLUMNS, {**params, "max_epochs": 2}, seed=42, device="cpu"
    )
    last = train_neural(
        nodes, edges, "mlp", COLUMNS, {**params, "max_epochs": 5}, seed=42, device="cpu"
    )

    assert stopped["best_epoch"] == 2
    assert stopped["epochs_run"] == last["best_epoch"] == 5
    assert_same_weights(stopped, best)
    assert stopped["threshold"] == best["threshold"]
    assert any(
        not torch.equal(weights, last["state_dict"][name])
        for name, weights in stopped["state_dict"].items()
    )


def test_focal_loss_matches_hand_computed_probabilities():
    logits = torch.tensor([0, np.log(3), -np.log(3)], dtype=torch.float64)
    target = torch.tensor([0, 1, 1], dtype=torch.float64)
    p_t = np.array([0.5, 0.75, 0.25])
    expected = np.mean(-(1 - p_t) ** 2 * np.log(p_t))
    assert neural._focal_loss(logits, target).item() == pytest.approx(expected)


def test_focal_loss_and_gradients_are_finite_for_large_logits():
    logits = torch.tensor([-1000.0, 1000.0, -1000.0, 1000.0], requires_grad=True)
    targets = torch.tensor([0.0, 1.0, 1.0, 0.0])
    loss = neural._focal_loss(logits, targets)
    loss.backward()
    assert loss.item() == pytest.approx(500)
    assert torch.isfinite(logits.grad).all()


def test_loss_choices_learn_different_weights_and_default_is_weighted(graph_tables):
    nodes, edges = graph_tables
    losses = ["weighted_bce", "bce", "focal"]
    artifacts = [
        train_neural(nodes, edges, "mlp", COLUMNS, {**PARAMS, "loss": loss}, seed=42, device="cpu")
        for loss in losses
    ]
    implicit = train_neural(nodes, edges, "mlp", COLUMNS, PARAMS, seed=42, device="cpu")

    assert_same_weights(artifacts[0], implicit)
    for first, second in [(0, 1), (0, 2), (1, 2)]:
        assert any(
            not torch.equal(tensor, artifacts[second]["state_dict"][name])
            for name, tensor in artifacts[first]["state_dict"].items()
        )
    with pytest.raises(ValueError, match="Unknown loss"):
        train_neural(
            nodes, edges, "mlp", COLUMNS, {**PARAMS, "loss": "other"}, seed=42, device="cpu"
        )


def test_saved_embeddings_keep_shape_index_and_reproduce_scores(graph_tables):
    nodes, edges = graph_tables
    val = nodes.loc[nodes["split"].eq("val")]
    artifact = train_neural(nodes, edges, "gat", COLUMNS, PARAMS, seed=42, device="cpu")
    embedding = embed(artifact, val, edges, device="cpu")
    model = NodeClassifier("gat", len(COLUMNS), PARAMS["hidden"], 2, 0.2, heads=PARAMS["heads"])
    model.load_state_dict(artifact["state_dict"])

    assert embedding.index.equals(val.index)
    assert embedding.columns.tolist() == [f"emb_{i}" for i in range(PARAMS["hidden"])]
    with torch.no_grad():
        logits = model.head(torch.from_numpy(embedding.to_numpy(copy=True))).squeeze(-1)
        expected = logits.sigmoid().double().numpy()
    np.testing.assert_allclose(
        expected, score(artifact, val, edges, device="cpu").to_numpy(), rtol=0, atol=1e-7
    )

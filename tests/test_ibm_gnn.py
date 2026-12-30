import numpy as np
import pandas as pd
import pytest
import torch
from torch.nn import functional as F

from finguard.ibm import gnn
from finguard.ibm.gnn import EdgeClassifier, score_edges, train_edges

COLUMNS = ["amount_z"]
PARAMS = {
    "hidden": 3,
    "layers": 1,
    "dropout": 0.15,
    "lr": 0.05,
    "pos_weight": 2.0,
    "max_epochs": 4,
    "eval_every": 2,
    "patience": 6,
}


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def tables(rows):
    tx = pd.DataFrame(rows, columns=["time_step", "src", "dst", "label", "amount_z"])
    tx.index = pd.Index(10 + np.arange(len(tx)) * 2)
    tx["tx_id"] = tx.index
    tx["timestamp"] = pd.Timestamp("2022-09-01") + pd.to_timedelta(tx["time_step"] - 1, unit="D")
    tx["split"] = "train"
    tx["pattern"] = np.where(tx["label"].eq(1), "NONE", "")
    return tx.drop(columns=COLUMNS), tx[COLUMNS].astype("float32")


def configured_model(kind):
    model = EdgeClassifier(kind, in_features=1, hidden=2, layers=1, dropout=0.0)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(0.25)
    return model.eval()


def artifact(model, kind):
    return {
        "kind": kind,
        "columns": COLUMNS,
        "params": {"hidden": 2, "layers": 1, "dropout": 0.0},
        "window_days": 3,
        "state_dict": model.state_dict(),
    }


@pytest.mark.parametrize("kind", ["mlp", "gine", "gine_bi"])
def test_days_outside_window_and_labels_cannot_change_scores(kind):
    tx, features = tables([(1, 8, 4, 0, 1), (2, 2, 4, 1, 2), (4, 4, 6, 0, 3), (5, 8, 6, 1, 4)])
    saved = artifact(configured_model(kind), kind)
    expected = score_edges(saved, tx, features, [4], "cpu")
    pd.testing.assert_index_equal(expected.index, tx.index[2:3])
    assert expected.dtype == np.float64
    assert expected.between(0, 1).all()

    changed = tx.assign(label=1 - tx["label"])
    changed.loc[[10, 16], "src"] = 1234
    changed_features = features.copy()
    changed_features.loc[[10, 16], "amount_z"] = 999
    pd.testing.assert_series_equal(expected, score_edges(saved, changed, changed_features, [4], "cpu"))
    pd.testing.assert_series_equal(
        expected, score_edges(saved, tx.iloc[:-1], features.iloc[:-1], [4], "cpu")
    )


@pytest.mark.parametrize("kind", ["mlp", "gine", "gine_bi"])
def test_incoming_history_changes_only_message_passing_models(kind):
    tx, features = tables([(2, 1, 4, 0, 5), (3, 2, 4, 1, 6), (4, 4, 6, 1, 3)])
    saved = artifact(configured_model(kind), kind)
    before = score_edges(saved, tx.iloc[1:], features.iloc[1:], [4], "cpu").item()
    after = score_edges(saved, tx, features, [4], "cpu").item()
    if kind == "mlp":
        assert after == before
    else:
        assert after > before


@pytest.mark.parametrize("kind", ["gine", "gine_bi"])
def test_outgoing_history_changes_source_state_only_with_reverse_messages(kind):
    model = configured_model(kind)
    with torch.no_grad():
        model.head[0].weight[:, 2:] = 0
    tx, features = tables([(3, 4, 2, 0, 5), (4, 4, 6, 1, 3)])
    saved = artifact(model, kind)
    before = score_edges(saved, tx.iloc[1:], features.iloc[1:], [4], "cpu").item()
    after = score_edges(saved, tx, features, [4], "cpu").item()
    if kind == "gine":
        assert after == before
    else:
        assert after > before


@pytest.mark.parametrize("kind", ["gine", "gine_bi"])
def test_self_transfers_get_scores_without_passing_messages(kind):
    tx, features = tables([(4, 4, 4, 0, 50), (4, 4, 6, 1, 2)])
    saved = artifact(configured_model(kind), kind)
    scores = score_edges(saved, tx, features, [4], "cpu")
    before = score_edges(saved, tx.iloc[1:], features.iloc[1:], [4], "cpu")
    assert scores.index.equals(tx.index)
    assert scores.between(0, 1).all()
    pd.testing.assert_series_equal(before, scores.iloc[1:], check_exact=False, atol=1e-7, rtol=0)


def test_one_gine_layer_matches_pure_torch():
    model = configured_model("gine")
    edges = torch.tensor([[0, 1, 1, 2], [2, 2, 1, 0]])
    attributes = torch.tensor([[2.0], [3.0], [20.0], [-5.0]])
    with torch.no_grad():
        logits = model(edges, attributes, 3, slice(1, None))
        conv = model.convs[0]
        node_sum = torch.zeros(3, 2)
        for (src, dst), attr in zip(edges.T.tolist(), attributes):
            if src != dst:
                node_sum[dst] += F.linear(attr, conv.lin.weight, conv.lin.bias).relu()
        first, second = conv.nn[1], conv.nn[3]
        hidden = F.linear(torch.asinh(node_sum), first.weight, first.bias).relu()
        hidden = F.linear(hidden, second.weight, second.bias).relu()
        projected = model.edge_projection(attributes[1:])
        head_input = torch.cat([hidden[edges[0, 1:]], hidden[edges[1, 1:]], projected], dim=1)
        expected = model.head(head_input).squeeze(-1)
    torch.testing.assert_close(logits, expected)


def test_unknown_classifier():
    with pytest.raises(ValueError, match="Unknown model"):
        EdgeClassifier("unknown", 1, 2, 1, 0.0)


@pytest.fixture
def training_tables():
    tx, features = tables(
        [(1, 0, 1, 0, -1), (1, 1, 2, 1, 2), (2, 2, 1, 0, -2), (2, 0, 2, 1, 3),
         (3, 2, 0, 0, -3), (3, 1, 0, 1, 4), (4, 2, 1, 0, -4), (4, 0, 1, 1, 5)]
    )
    tx.loc[tx["time_step"].ge(3), "split"] = "val"
    return tx, features


def test_weights_only_round_trip_and_repeatable_cpu(training_tables, tmp_path):
    tx, features = training_tables
    first = train_edges(tx, features, "gine_bi", COLUMNS, PARAMS, seed=42, device="cpu", window_days=3)
    second = train_edges(tx, features, "gine_bi", COLUMNS, PARAMS, seed=42, device="cpu", window_days=3)
    path = tmp_path / "model.pt"
    torch.save(first, path)
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    assert first["threshold"] == second["threshold"] == loaded["threshold"]
    expected = score_edges(first, tx, features, [3, 4], "cpu")
    for other in (second, loaded):
        for name, weights in first["state_dict"].items():
            torch.testing.assert_close(weights, other["state_dict"][name], rtol=0, atol=0)
        pd.testing.assert_series_equal(expected, score_edges(other, tx, features, [3, 4], "cpu"))


def test_early_stopping_preserves_best_weights(training_tables, monkeypatch):
    tx, features = training_tables
    ap = iter([0.9, 0.7, 0.8, 0.9, 0.3, 0.5, 0.8])
    monkeypatch.setattr(gnn, "average_precision_score", lambda *_: next(ap))
    params = {**PARAMS, "max_epochs": 10, "patience": 4}
    stopped = train_edges(tx, features, "gine", COLUMNS, params, 10, 42, "cpu")
    best = train_edges(tx, features, "gine", COLUMNS, {**params, "max_epochs": 2}, 10, 42, "cpu")
    last = train_edges(tx, features, "gine", COLUMNS, {**params, "max_epochs": 6}, 10, 42, "cpu")

    assert (stopped["best_epoch"], stopped["epochs_run"]) == (2, 6)
    assert last["best_epoch"] == 6
    assert stopped["threshold"] == best["threshold"]
    for name, weights in stopped["state_dict"].items():
        torch.testing.assert_close(weights, best["state_dict"][name], rtol=0, atol=0)
    assert any(
        not torch.equal(weights, last["state_dict"][name])
        for name, weights in stopped["state_dict"].items()
    )


def test_training_rejects_test_rows(training_tables):
    tx, features = training_tables
    tx.loc[tx.index[-1], "split"] = "test"
    with pytest.raises(ValueError, match="train and val"):
        train_edges(tx, features, "mlp", COLUMNS, PARAMS, 3, 42, "cpu")

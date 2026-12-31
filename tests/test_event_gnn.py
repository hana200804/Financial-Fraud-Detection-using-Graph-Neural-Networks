import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from finguard.evaluation.queue import review_rank
from finguard.ibm.columns import TX_FEATURES
from finguard.replay.event_gnn import EventGNN, EventGraph, build_neighbours
from scripts import research_gnn


@pytest.fixture(autouse=True, scope="module")
def one_torch_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _random_events():
    rng = np.random.default_rng(42)
    minute = rng.integers(0, 8000, size=140)
    src, dst = rng.integers(0, 7, size=(2, len(minute)))
    tx_id = rng.permutation(len(minute)) + 1000
    # The first four share a minute, including a self transfer and reversed ID order.
    minute[:8] = [10, 10, 10, 10, 4330, 4331, 4330, 5000]
    src[:8], dst[:8] = [0, 0, 0, 0, 0, 0, 0, 8], [1, 1, 1, 0, 1, 1, 2, 9]
    tx_id[:3] = [3, 1, 2]
    tx_id[4:7] = [4, 5, 6]
    return minute, src, dst, tx_id


def _graph(minute, src, dst, tx_id, features, neighbours=3):
    return EventGraph(features, minute, src, dst, build_neighbours(minute, src, dst, tx_id, neighbours), "cpu")


def test_neighbours_match_reference_with_exact_window_boundaries():
    minute, src, dst, tx_id = _random_events()
    table = build_neighbours(minute, src, dst, tx_id, 2)
    expected = np.full((len(minute), 4, 2), -1, dtype=np.int32)
    for i in range(len(minute)):
        for role, (accounts, account) in enumerate(
            ((src, src[i]), (dst, src[i]), (src, dst[i]), (dst, dst[i]))
        ):
            candidates = [
                j for j in range(len(minute))
                if accounts[j] == account and src[j] != dst[j] and 0 < minute[i] - minute[j] <= 4320
            ]
            latest = sorted(candidates, key=lambda j: (minute[j], tx_id[j]), reverse=True)[:2]
            expected[i, role, :len(latest)] = latest
    np.testing.assert_array_equal(table, expected)
    assert table.dtype == np.int32
    boundary = build_neighbours(minute[:8], src[:8], dst[:8], tx_id[:8], 2)
    assert boundary[4, 0].tolist() == [0, 2]
    assert boundary[5, 0].tolist() == [6, 4]
    assert (boundary[7] == -1).all()
    assert (build_neighbours([1], [0], [0], [0], 2) == -1).all()

    graph = EventGraph(np.zeros((len(minute), 1), np.float32), minute, src, dst, table, "cpu")
    _, valid, edges = graph.context(torch.arange(len(minute)))
    np.testing.assert_array_equal(valid.numpy(), expected >= 0)
    for i, role, k in np.argwhere(expected >= 0):
        j = expected[i, role, k]
        partner = dst[i] if role < 2 else src[i]
        neighbour_partner = dst[j] if role % 2 == 0 else src[j]
        assert edges[i, role, k].tolist() == pytest.approx(
            [np.log1p(minute[i] - minute[j]), float(partner == neighbour_partner)]
        )


def test_two_layer_scores_are_invariant_to_future_transactions():
    minute, src, dst, tx_id = _random_events()
    features = np.random.default_rng(11).normal(size=(len(minute), 5)).astype(np.float32)
    torch.manual_seed(42)
    model = EventGNN(5, hidden=8, dropout=0).eval()
    keep = minute < 5000

    def score(m, s, d, ids, x):
        graph = _graph(m, s, d, ids, x)
        rows = torch.from_numpy(np.flatnonzero(m < 5000))
        return model.score(graph, graph.plan(rows), batch_size=17)

    before = score(minute, src, dst, tx_id, features)
    after = (
        score(minute[keep], src[keep], dst[keep], tx_id[keep], features[keep]),
        score(np.where(keep, minute, 5000), np.where(keep, src, 1), np.where(keep, dst, 0),
              tx_id, np.where(keep[:, None], features, 10)),
        score(np.r_[minute, 5000, 5001], np.r_[src, 1, 0], np.r_[dst, 0, 1],
              np.r_[tx_id, 4001, 4002], np.vstack((features, np.ones((2, 5))))),
    )
    for result in after:
        torch.testing.assert_close(before, result)


def test_expanded_batches_agree_with_layerwise_scoring():
    minute, src, dst, tx_id = _random_events()
    features = np.random.default_rng(27).normal(size=(len(minute), 5)).astype(np.float32)
    graph = _graph(minute, src, dst, tx_id, features)
    torch.manual_seed(13)
    model = EventGNN(5, hidden=16, dropout=0.1).eval()
    rows = torch.tensor([2, 17, 8, 0, 30, 82, 15, 1, 6, 5, 71, 4, 107])
    with torch.no_grad():
        expanded = torch.cat([model(graph, batch) for batch in rows.split(4)])
    torch.testing.assert_close(expanded, model.score(graph, graph.plan(rows), batch_size=3))


def test_model_learns_from_prior_incoming_transactions():
    groups = np.arange(40)
    minute = np.tile([0, 1], len(groups))
    src = np.column_stack((np.where(groups % 2 == 0, 0, 1), groups + 2)).ravel()
    dst = np.column_stack((groups + 2, np.full(len(groups), 42))).ravel()
    features = np.zeros((len(minute), 1), dtype=np.float32)
    features[::2, 0] = (groups % 2 == 0)
    graph = _graph(minute, src, dst, np.arange(len(minute)), features)
    torch.manual_seed(3)
    model = EventGNN(1, hidden=8, dropout=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    target = torch.from_numpy((groups % 2 == 0).astype(np.float32))
    rows = torch.arange(1, len(minute), 2)
    for _ in range(30):
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(graph, rows[:30]), target[:30])
        loss.backward()
        optimizer.step()

    model.eval()
    scores = model.score(graph, graph.plan(rows[30:]), batch_size=4)
    assert torch.equal(scores > 0, target[30:].bool())


@pytest.fixture
def workspace(tmp_path):
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    config = {
        "folds": {"score_days": [6, 7]},
        "replay": {"processed_dir": "replay", "windows": {"1h": 60, "24h": 1440, "72h": 4320}},
        "gnn": {
            "neighbours": 2,
            "pilot": {"score_day": 6, "seed": 42, "hidden": [4, 8], "lr": [0.001, 0.003], "negatives": [1, 2]},
            "layers": 2, "dropout": 0.1, "batch_size": 16, "max_epochs": 2, "patience": 1,
        },
    }
    (config_dir / "research.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (config_dir / "evaluation.yaml").write_text("seeds: [42, 123]\n", encoding="utf-8")
    data = tmp_path / "replay"
    data.mkdir()
    days = np.repeat(np.arange(1, 8), 8)
    rng = np.random.default_rng(39)
    tx = pd.DataFrame({
        "tx_id": rng.permutation(len(days)), "time_step": days,
        "minute": (days - 1) * 1440 + np.tile(np.arange(8), 7),
        "src": rng.integers(0, 9, len(days)), "dst": rng.integers(0, 9, len(days)),
        "label": np.tile([0, 1, 0, 0, 0, 0, 0, 0], 7),
    })
    tx.to_parquet(data / "transactions.parquet", index=False)
    keys = tx[["tx_id", "time_step"]]
    features = pd.DataFrame(rng.normal(size=(len(days), len(TX_FEATURES))), columns=TX_FEATURES)
    pd.concat([keys, features.astype(np.float32)], axis=1).to_parquet(data / "tx.parquet", index=False)
    destination = tmp_path / "data/predictions/research"
    destination.mkdir(parents=True)
    minute = keys.loc[keys["time_step"] >= 6].assign(seed_42=0., seed_123=0.)
    minute.to_parquet(destination / "minute.parquet", index=False)
    return config, data, destination, tx


def test_pilot_filters_labels_and_later_labels_do_not_change_the_winner(tmp_path, workspace, monkeypatch):
    config, data, _, tx = workspace
    graph = research_gnn.load_graph(data, tx, config["gnn"], 4320, torch.device("cpu"))
    path = tmp_path / "reports/research_r4_pilot.csv"
    read = pd.read_parquet
    calls = []

    def read_filtered(path, *, columns, filters):
        assert "label" in columns
        assert filters == [("time_step", ">=", 1), ("time_step", "<=", 5)]
        result = read(path, columns=columns, filters=filters)
        calls.append(result)
        return result

    monkeypatch.setattr(pd, "read_parquet", read_filtered)
    first = research_gnn.run_pilot(config["gnn"], tx, data, path, lambda: graph)
    original = pd.read_csv(path)
    path.unlink()
    tx.assign(label=tx["label"].where(tx["time_step"] <= 5, 1 - tx["label"])).to_parquet(
        data / "transactions.parquet", index=False
    )
    second = research_gnn.run_pilot(config["gnn"], tx, data, path, lambda: graph)
    changed = pd.read_csv(path)

    assert len(calls) == 2
    pd.testing.assert_frame_equal(calls[0], calls[1])
    assert len(changed) == 8
    pd.testing.assert_frame_equal(
        original[["hidden", "lr", "negatives", "val_ap"]], changed[["hidden", "lr", "negatives", "val_ap"]]
    )
    winner = original.loc[original["val_ap"].idxmax()]
    assert first == second == {name: winner[name] for name in ("hidden", "lr", "negatives")}


def test_cpu_cli_runs_resumes_partial_and_skips_completed_runs(tmp_path, workspace, capsys, monkeypatch):
    _, _, destination, tx = workspace
    run = research_gnn.fit

    def interrupt(graph, fold, options, seed, name, target=None):
        if name == "gnn day=6 seed=123":
            raise InterruptedError("synthetic interruption")
        return run(graph, fold, options, seed, name, target)

    monkeypatch.setattr(research_gnn, "fit", interrupt)
    with pytest.raises(InterruptedError, match="synthetic interruption"):
        research_gnn.main(["--device", "cpu"], root=tmp_path)
    monkeypatch.setattr(research_gnn, "fit", run)
    capsys.readouterr()
    research_gnn.main(["--device", "cpu"], root=tmp_path)
    resumed = capsys.readouterr().out
    assert "Skip completed pilot (8 trials)" in resumed
    assert "Skip completed gnn day=6 seed=42" in resumed
    assert "gnn day=6 seed=123 epoch=" in resumed

    scores = pd.read_parquet(destination / "gnn.parquet")
    blend = pd.read_parquet(destination / "blend.parquet")
    minute = pd.read_parquet(destination / "minute.parquet")
    keys = ["tx_id", "time_step"]
    pd.testing.assert_frame_equal(scores[keys], tx.loc[tx["time_step"] >= 6, keys].reset_index(drop=True))
    pd.testing.assert_frame_equal(blend[keys], scores[keys])
    assert scores.columns.tolist() == [*keys, "seed_42", "seed_123"]
    for seed in ["seed_42", "seed_123"]:
        assert np.isfinite(scores[seed]).all()
        expected = -(review_rank(scores["time_step"], scores["tx_id"], scores[seed])
                     + review_rank(minute["time_step"], minute["tx_id"], minute[seed])) / 2
        np.testing.assert_array_equal(blend[seed], expected)

    def unexpected(*args, **kwargs):
        pytest.fail("A completed run should not load the graph or train again")

    monkeypatch.setattr(research_gnn, "load_graph", unexpected)
    monkeypatch.setattr(research_gnn, "fit", unexpected)
    research_gnn.main(["--device", "cpu"], root=tmp_path)
    assert "Skip completed gnn (4 runs)" in capsys.readouterr().out
    pd.testing.assert_frame_equal(scores, pd.read_parquet(destination / "gnn.parquet"))
    pd.testing.assert_frame_equal(blend, pd.read_parquet(destination / "blend.parquet"))


def test_half_precision_does_not_tie_close_scores():
    model = EventGNN(1, hidden=1, dropout=0)
    with torch.no_grad():
        model.head.weight.fill_(1)
        model.head.bias.fill_(8)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits = model._logits(torch.tensor([[0.0], [1e-3], [2e-3]]))
    assert logits.dtype == torch.float32 and len(logits.unique()) == 3

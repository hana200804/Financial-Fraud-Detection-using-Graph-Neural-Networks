import shutil

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from test_event_gnn import one_torch_thread, workspace  # noqa: F401

from finguard.ibm.columns import TX_FEATURES
from finguard.replay.event_gnn import EventGNN, EventGraph, build_neighbours
from scripts import none_gnn, research_gnn

BLOCKS = ("tx", "minute", "lifetime", "owner")
DEVICE = torch.device("cpu")


@pytest.fixture
def none_workspace(tmp_path, workspace):
    config, data, destination, tx = workspace
    config["replay"]["amount_fit"] = [1, 4]
    (tmp_path / "configs/research.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    pilot = {"score_day": 6, "seed": 42, "hidden": [4, 8], "lr": [0.001], "negatives": [1, 2]}
    runs = {
        "none_gnn": {"blocks": ["tx"], "memory": 4320},
        "none_gnn_both": {"blocks": list(BLOCKS), "memory": 14400},
    }
    (tmp_path / "configs/none_gnn.yaml").write_text(yaml.safe_dump({"runs": runs, "pilot": pilot}), encoding="utf-8")
    tx["attempt"] = np.tile(["", "NONE", "case-a", "", "", "", "", ""], 7)
    tx.loc[tx["attempt"] == "case-a", "label"] = 1
    # A known earlier case is a neighbour of row 3. Rows 40 and 41 share a minute.
    tx.loc[[0, 2, 3, 40, 41, 42], ["src", "dst"]] = [99, 100]
    tx.loc[41, "minute"] = tx.loc[40, "minute"]
    tx.to_parquet(data / "transactions.parquet", index=False)
    for index, block in enumerate(BLOCKS[1:], start=1):
        values = (tx["time_step"] * tx["tx_id"] * (-1) ** index).astype(np.float32)
        # The last column does not move on days 1 to 4, then jumps.
        steady = np.where(tx["time_step"] <= 4, index, index + 1).astype(np.float32)
        tx[research_gnn.KEYS].assign(value=values, steady=steady).to_parquet(
            data / f"{block}.parquet", index=False,
        )
    return config["gnn"], data, destination, tx


def test_r4_cpu_scores_match_original_feature_loading(tmp_path, workspace, monkeypatch):
    _, _, destination, _ = workspace
    research_gnn.main(["--device", "cpu"], root=tmp_path)
    path = destination / "gnn.parquet"
    scores = pd.read_parquet(path)
    path.unlink()
    shutil.rmtree(destination / ".r4_runs")
    (tmp_path / "reports/research_r4_pilot.csv").unlink()

    def original_graph(directory, rows, options, window, device, **_):
        features = pd.read_parquet(directory / "tx.parquet", columns=TX_FEATURES)
        values = np.array(features.to_numpy(), dtype=np.float32, order="C", copy=True)
        minute, src, dst = (rows[name].to_numpy(copy=True) for name in ("minute", "src", "dst"))
        neighbours = build_neighbours(minute, src, dst, rows["tx_id"], options["neighbours"], window)
        return EventGraph(values, minute, src, dst, neighbours, device)

    monkeypatch.setattr(research_gnn, "load_graph", original_graph)
    research_gnn.main(["--device", "cpu"], root=tmp_path)
    pd.testing.assert_frame_equal(scores, pd.read_parquet(path), check_exact=True)


def test_features_use_only_amount_fit_days(none_workspace, monkeypatch):
    options, data, _, tx = none_workspace
    monkeypatch.setattr(research_gnn, "FEATURE_BATCH_ROWS", 13)
    graph = research_gnn.load_graph(data, tx, options, 14400, DEVICE, blocks=BLOCKS, amount_fit=[1, 4])
    tx_values = pd.read_parquet(data / "tx.parquet").drop(columns=research_gnn.KEYS).to_numpy()
    np.testing.assert_array_equal(graph.features.numpy()[:, :tx_values.shape[1]], tx_values)
    keep = tx["time_step"].between(1, 4)
    for index, block in enumerate(BLOCKS[1:]):
        values = pd.read_parquet(data / f"{block}.parquet")["value"].to_numpy()
        transformed = np.arcsinh(values)
        sample = transformed[keep].astype(np.float64)
        expected = (transformed - sample.mean()) / sample.std()
        column = tx_values.shape[1] + 2 * index
        np.testing.assert_allclose(graph.features[:, column], expected, atol=1e-6)
        jump = np.arcsinh(index + 2) - np.arcsinh(index + 1)
        np.testing.assert_allclose(graph.features[:, column + 1], np.where(keep, 0, jump), atol=1e-6)


@pytest.mark.parametrize(
    "block,key", [("tx", "tx_id"), ("minute", "time_step"), ("lifetime", "tx_id"), ("owner", "tx_id")],
)
def test_graph_checks_block_alignment(none_workspace, block, key):
    options, data, _, tx = none_workspace
    path = data / f"{block}.parquet"
    values = pd.read_parquet(path)
    values.loc[13, key] += 1
    values.to_parquet(path, index=False)
    with pytest.raises(ValueError, match=rf"{block}\.parquet.*different rows"):
        research_gnn.load_graph(data, tx, options, 14400, DEVICE, blocks=BLOCKS)


def test_graph_reports_nonfinite_column(none_workspace):
    options, data, _, tx = none_workspace
    path = data / "owner.parquet"
    values = pd.read_parquet(path)
    values.loc[55, "value"] = np.inf
    values.to_parquet(path, index=False)
    with pytest.raises(ValueError, match=r"owner\.parquet column value"):
        research_gnn.load_graph(data, tx, options, 14400, DEVICE, blocks=BLOCKS)


def _change_features(data, rows):
    for block in BLOCKS:
        path = data / f"{block}.parquet"
        values = pd.read_parquet(path)
        columns = values.columns.difference(research_gnn.KEYS)
        values.loc[rows, columns] += 100
        values.to_parquet(path, index=False)


@pytest.mark.parametrize("change", ["case_labels", "future_rows"])
def test_none_training_ignores_case_labels_and_future_rows(none_workspace, change):
    options, data, _, tx = none_workspace
    options = options | {"hidden": 8, "negatives": 2, "lr": 0.001}
    days = tx["time_step"].to_numpy()
    cases = (tx["attempt"] == "case-a").to_numpy()

    def fit():
        graph = research_gnn.load_graph(data, tx, options, 14400, DEVICE, blocks=BLOCKS)
        labels = research_gnn.read_labels(data, tx, 5, only_none=True)
        fold = research_gnn.make_fold(graph, days, labels, 6, only_none=True)
        assert 2 in graph.neighbours[3, 0]
        assert max(days[fold.positive].max(), days[fold.negative].max()) == 4
        assert set(days[fold.validation.rows.numpy()]) == {5}
        assert not cases[fold.positive].any()
        assert not cases[fold.negative].any()
        assert not cases[fold.validation.rows.numpy()].any()
        probe = graph.plan(torch.from_numpy(np.flatnonzero(days == (6 if change == "case_labels" else 5))))
        metrics, scores = research_gnn.fit(graph, fold, options, 42, "test", probe)
        return metrics["best_epoch"], metrics["val_ap"], scores

    before = fit()
    rows = cases if change == "case_labels" else days >= 6
    tx.loc[rows, "label"] = 1 - tx.loc[rows, "label"]
    tx.to_parquet(data / "transactions.parquet", index=False)
    if change == "future_rows":
        _change_features(data, rows)
    after = fit()

    assert before[:2] == after[:2]
    np.testing.assert_array_equal(before[2], after[2])


def test_fit_scores_with_the_best_epoch_in_eval_mode(none_workspace, monkeypatch):
    options, data, _, tx = none_workspace
    options = options | {"hidden": 8, "negatives": 2, "lr": 0.01, "dropout": 0.5, "max_epochs": 3, "patience": 2}
    graph = research_gnn.load_graph(data, tx, options, 14400, DEVICE, blocks=BLOCKS)
    labels = research_gnn.read_labels(data, tx, 5, only_none=True)
    fold = research_gnn.make_fold(graph, tx["time_step"].to_numpy(), labels, 6, only_none=True)
    val_ap = iter([0.9, 0.1, 0.1])
    monkeypatch.setattr(research_gnn, "average_precision_score", lambda *_: next(val_ap))
    forward, score, trained, scored = EventGNN.forward, EventGNN.score, [], []

    def record_forward(model, graph, rows):
        trained.append(len(rows))
        return forward(model, graph, rows)

    def record_score(model, *args):
        scored.append((model.training, model.head.weight.detach().clone()))
        return score(model, *args)

    monkeypatch.setattr(EventGNN, "forward", record_forward)
    monkeypatch.setattr(EventGNN, "score", record_score)
    research_gnn.fit(graph, fold, options, 42, "test", fold.validation)

    assert sum(trained) == 3 * len(fold.positive) * (1 + options["negatives"])
    assert [training for training, _ in scored] == [False] * 4
    weights = [weight for _, weight in scored]
    assert torch.equal(weights[3], weights[0])
    assert not torch.equal(weights[3], weights[2])


def test_resume_refuses_scores_made_with_other_settings(tmp_path, none_workspace):
    args = ["--run", "none_gnn", "--device", "cpu"]
    none_gnn.main(args, root=tmp_path)
    config = tmp_path / "configs/none_gnn.yaml"
    locked = config.read_text(encoding="utf-8")
    config.write_text(locked.replace("memory: 4320", "memory: 1440"), encoding="utf-8")
    with pytest.raises(ValueError, match="other settings"):
        none_gnn.main(args, root=tmp_path)

    # A pilot that is run again on a GPU can choose another configuration.
    config.write_text(locked, encoding="utf-8")
    path = tmp_path / "reports/none_gnn_pilot.csv"
    pilot = pd.read_csv(path)
    pilot.loc[pilot["val_ap"].idxmin(), "val_ap"] = 2
    pilot.to_csv(path, index=False)
    with pytest.raises(ValueError, match="other settings"):
        none_gnn.main(args, root=tmp_path)


def test_none_both_scores_ignore_peers_in_same_minute_and_later(none_workspace):
    options, data, _, tx = none_workspace
    graph = research_gnn.load_graph(data, tx, options, 14400, DEVICE, blocks=BLOCKS)
    # Edges include a prior day outside 72 hours but exclude a peer in the same minute.
    assert 2 in graph.neighbours[40, 0]
    assert 41 not in graph.neighbours[40]
    torch.manual_seed(42)
    model = EventGNN(graph.features.shape[1], hidden=8, dropout=0).eval()
    rows = torch.tensor([40])
    before = research_gnn.score(model, graph, graph.plan(rows), 16)
    _change_features(data, tx.index >= 41)
    tx.loc[tx.index >= 41, ["src", "dst"]] = [100, 99]
    changed = research_gnn.load_graph(data, tx, options, 14400, DEVICE, blocks=BLOCKS)
    after = research_gnn.score(model, changed, changed.plan(rows), 16)
    np.testing.assert_array_equal(before, after)


@pytest.mark.parametrize("run", ["none_gnn", "none_gnn_both"])
def test_none_cpu_cli_resumes_and_matches_uninterrupted(tmp_path, none_workspace, monkeypatch, capsys, run):
    _, _, destination, tx = none_workspace
    args = ["--run", run, "--device", "cpu"]
    root = tmp_path / "uninterrupted"
    shutil.copytree(tmp_path / "configs", root / "configs")
    shutil.copytree(tmp_path / "replay", root / "replay")
    read_labels, last_days = research_gnn.read_labels, []

    def record_labels(data, tx, last_day, **options):
        last_days.append(last_day)
        return read_labels(data, tx, last_day, **options)

    monkeypatch.setattr(research_gnn, "read_labels", record_labels)
    none_gnn.main(args, root=root)
    assert last_days == [5, 5, 6]  # The pilot, then day 6 and day 7
    fit = research_gnn.fit
    interruption = "pilot 2/"

    def interrupt(graph, fold, options, seed, name, target=None):
        if name.startswith(interruption):
            raise InterruptedError(interruption)
        return fit(graph, fold, options, seed, name, target)

    monkeypatch.setattr(research_gnn, "fit", interrupt)
    with pytest.raises(InterruptedError, match=interruption):
        none_gnn.main(args, root=tmp_path)
    interruption = f"{run} day=6 seed=123"
    with pytest.raises(InterruptedError, match=interruption):
        none_gnn.main(args, root=tmp_path)
    monkeypatch.setattr(research_gnn, "fit", fit)
    capsys.readouterr()
    none_gnn.main(args, root=tmp_path)
    output = capsys.readouterr().out
    assert "Skip completed pilot (4 trials)" in output
    assert f"Skip completed {run} day=6 seed=42" in output
    assert (destination / f".{run}_runs/day_6_seed_42.parquet").is_file()

    path = destination / f"{run}.parquet"
    scores = pd.read_parquet(path)
    expected = pd.read_parquet(root / "data/predictions/research" / path.name)
    pd.testing.assert_frame_equal(scores, expected, check_exact=True)
    keys = research_gnn.KEYS
    pd.testing.assert_frame_equal(scores[keys], tx.loc[tx["time_step"] >= 6, keys].reset_index(drop=True))
    assert scores.columns.tolist() == [*keys, "seed_42", "seed_123"]
    assert np.isfinite(scores[["seed_42", "seed_123"]].to_numpy()).all()

    pilot_path = f"reports/{run}_pilot.csv"
    parameters = ["hidden", "lr", "negatives", "seed", "validation_day", "best_epoch", "val_ap"]
    resumed = pd.read_csv(tmp_path / pilot_path)[parameters]
    expected_pilot = pd.read_csv(root / pilot_path)[parameters]
    pd.testing.assert_frame_equal(resumed, expected_pilot, check_exact=True)
    assert len(resumed) == 4

    def unexpected(*args, **kwargs):
        pytest.fail("A completed run should not load the graph or fit again")

    monkeypatch.setattr(research_gnn, "load_graph", unexpected)
    monkeypatch.setattr(research_gnn, "fit", unexpected)
    none_gnn.main(args, root=tmp_path)
    assert f"Skip completed {run} (4 runs)" in capsys.readouterr().out


@pytest.mark.parametrize("run,blocks,memory", [("none_gnn", ["tx"], 4320), ("none_gnn_both", list(BLOCKS), 14400)])
def test_cli_runs_what_the_protocol_locked(monkeypatch, run, blocks, memory):
    seen = {}

    def record(root, config, seeds, device, window, **options):
        seen.update(options, memory=window, pilot=config["gnn"]["pilot"], seeds=seeds)

    monkeypatch.setattr(research_gnn, "run_experiment", record)
    none_gnn.main(["--run", run, "--device", "cpu"])
    assert seen == {
        "run": run, "blocks": blocks, "memory": memory, "only_none": True, "seeds": [42, 123, 456, 789, 2025],
        "pilot": {"score_day": 6, "seed": 42, "hidden": [32, 64], "lr": [0.001], "negatives": [100, 500]},
    }

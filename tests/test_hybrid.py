import joblib
import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from finguard.data.preprocessing import feature_columns
from finguard.evaluation.report import METRIC_NAMES
from finguard.models import hybrid
from finguard.models.hybrid import score_hybrid, train_hybrid
from scripts import train_hybrid as cli

SPEC = {"gnn": "gcn", "features": "local"}
CONFIG = {"gnn_steps": [1, 20], "forest_steps": [21, 29], "modes": ["in_sample", "holdout"]}
NEURAL = {
    "hidden": 4,
    "layers": 1,
    "dropout": 0.0,
    "lr": 0.02,
    "weight_decay": 0.0,
    "pos_weight": 2.0,
    "max_epochs": 3,
    "eval_every": 1,
    "patience": 3,
    "undirected": True,
}
FOREST = {"n_estimators": 5, "max_depth": 2, "n_jobs": 1}


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def tables():
    steps = np.repeat([1, 20, 21, 29, 30, 34, 35, 49], 3)
    features = feature_columns("local")
    rng = np.random.default_rng(42)
    nodes = pd.DataFrame(rng.normal(size=(len(steps), len(features))), columns=features)
    nodes["tx_id"] = np.arange(100, 100 + len(steps))
    nodes["time_step"] = steps
    nodes["label"] = np.tile([0, 1, -1], 8)
    nodes["split"] = np.where(steps <= 29, "train", np.where(steps <= 34, "val", "test"))
    edges = pd.DataFrame(
        {
            "src": nodes["tx_id"].iloc[::3].to_numpy(),
            "dst": nodes["tx_id"].iloc[1::3].to_numpy(),
        }
    )
    nodes.index = pd.Index(np.arange(len(nodes)) * 2 + 1)
    return nodes, edges


def assert_same_gnn(first, second):
    for name in first["state_dict"]:
        torch.testing.assert_close(
            first["state_dict"][name], second["state_dict"][name], rtol=0, atol=0
        )
    for key in ("scaler_mean", "scaler_scale"):
        torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)
    assert first["threshold"] == second["threshold"]


@pytest.mark.parametrize(
    ("mode", "gnn_steps", "forest_steps"),
    [("holdout", {1, 20}, {21, 29}), ("in_sample", {1, 20, 21, 29}, {1, 20, 21, 29})],
)
def test_modes_use_expected_rows_and_one_shared_gnn(
    tables, monkeypatch, mode, gnn_steps, forest_steps
):
    nodes, edges = tables
    real_gnn, real_embed, real_forest = hybrid.train_neural, hybrid.embed, hybrid.train
    training_artifacts = []
    embeddings = []
    forest_ids = []

    def observe_gnn(subset, *args):
        assert set(subset.loc[subset["split"].eq("train"), "time_step"]) == gnn_steps
        assert set(subset.loc[subset["split"].eq("val"), "time_step"]) == {30, 34}
        assert set(subset["split"]) == {"train", "val"}
        artifact = real_gnn(subset, *args)
        training_artifacts.append(artifact)
        return artifact

    def observe_embed(artifact, subset, *args):
        embeddings.append((artifact, set(subset["time_step"])))
        return real_embed(artifact, subset, *args)

    def observe_forest(subset, *args):
        forest_ids.extend(subset.index[subset["split"].eq("train")])
        return real_forest(subset, *args)

    monkeypatch.setattr(hybrid, "train_neural", observe_gnn)
    monkeypatch.setattr(hybrid, "embed", observe_embed)
    monkeypatch.setattr(hybrid, "train", observe_forest)
    artifact = train_hybrid(nodes, edges, SPEC, mode, CONFIG, NEURAL, FOREST, 42, "cpu")

    assert len(training_artifacts) == 1
    assert artifact["gnn"] is training_artifacts[0]
    assert [steps for _, steps in embeddings] == [forest_steps, {30, 34}]
    assert all(gnn is artifact["gnn"] for gnn, _ in embeddings)
    assert forest_ids == nodes.index[nodes["time_step"].isin(forest_steps)].tolist()
    assert artifact["columns"] == [*feature_columns("local"), "emb_0", "emb_1", "emb_2", "emb_3"]


def test_changing_forest_labels_does_not_change_holdout_gnn(tables):
    nodes, edges = tables
    modified = nodes.copy()
    forest_labels = modified["time_step"].between(21, 29) & modified["label"].isin([0, 1])
    modified.loc[forest_labels, "label"] = 1 - modified.loc[forest_labels, "label"]
    first = train_hybrid(nodes, edges, SPEC, "holdout", CONFIG, NEURAL, FOREST, 42, "cpu")
    second = train_hybrid(modified, edges, SPEC, "holdout", CONFIG, NEURAL, FOREST, 42, "cpu")
    assert_same_gnn(first["gnn"], second["gnn"])


def test_holdout_rejects_overlap_between_gnn_and_forest(tables):
    nodes, edges = tables
    overlapping = {**CONFIG, "gnn_steps": [1, 21]}
    with pytest.raises(ValueError, match="must precede"):
        train_hybrid(nodes, edges, SPEC, "holdout", overlapping, NEURAL, FOREST, 42, "cpu")


@pytest.mark.parametrize("mode", CONFIG["modes"])
def test_test_data_changes_do_not_affect_hybrid(tables, mode):
    nodes, edges = tables
    changed = nodes.copy()
    changed.loc[changed["split"].eq("test"), feature_columns("local")] = 1000.0
    changed.loc[changed["split"].eq("test"), "label"] = 1
    changed_edges = pd.concat([edges, pd.DataFrame({"src": [118, 121], "dst": [100, 112]})])
    val = nodes.loc[nodes["split"].eq("val")]
    first = train_hybrid(nodes, edges, SPEC, mode, CONFIG, NEURAL, FOREST, 42, "cpu")
    second = train_hybrid(changed, changed_edges, SPEC, mode, CONFIG, NEURAL, FOREST, 42, "cpu")

    assert_same_gnn(first["gnn"], second["gnn"])
    assert first["threshold"] == second["threshold"]
    pd.testing.assert_series_equal(
        score_hybrid(first, val, edges, "cpu"), score_hybrid(second, val, changed_edges, "cpu")
    )


def test_holdout_control_matches_forest_without_embeddings(tables, monkeypatch):
    nodes, edges = tables
    monkeypatch.setattr(hybrid, "train_neural", lambda *args: pytest.fail("Unexpected GNN fit"))
    keep = nodes["time_step"].between(21, 29) | nodes["split"].eq("val")
    val = nodes.loc[nodes["split"].eq("val")]
    columns = feature_columns("local")
    reference = hybrid.train(nodes.loc[keep], "random_forest", columns, FOREST, 42)
    artifact = train_hybrid(
        nodes,
        edges,
        {"features": "local"},
        "holdout",
        {"forest_steps": CONFIG["forest_steps"]},
        NEURAL,
        FOREST,
        42,
        "cpu",
    )

    assert artifact["gnn"] is None
    assert artifact["columns"] == columns
    assert artifact["threshold"] == reference["threshold"]
    np.testing.assert_array_equal(
        score_hybrid(artifact, val, edges, "cpu"),
        reference["model"].predict_proba(val[columns])[:, 1],
    )


def test_cli_saves_hybrid_artifacts_and_validation_reports(tables, tmp_path, monkeypatch):
    nodes, edges = tables
    configs = tmp_path / "configs"
    configs.mkdir()
    inputs = {
        "hybrid": {
            **CONFIG,
            "experiments": {"E15": SPEC},
            "controls": {"E03H": {"features": "local"}},
        },
        "neural": {"params": NEURAL},
        "baseline": {"params": {"random_forest": FOREST}},
        "evaluation": {"split": {}, "seeds": [42], "max_fpr": 0.01, "top_k": 2},
        "data": {"processed_dir": "data/processed"},
    }
    for name, config in inputs.items():
        (configs / f"{name}.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    logged = []
    original_train = cli.train_hybrid

    def train_without_test(nodes, *args):
        assert set(nodes["split"]) == {"train", "val"}
        return original_train(nodes, *args)

    monkeypatch.setattr(cli, "train_hybrid", train_without_test)
    monkeypatch.setattr(cli, "load_processed", lambda *_: (nodes, edges))
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    experiments = []
    monkeypatch.setattr(cli, "start_experiment", lambda _, name: experiments.append(name))
    monkeypatch.setattr(
        cli, "log_run", lambda _, params, metrics, tags: logged.append((metrics, tags))
    )
    cli.main([], root=tmp_path)

    assert experiments == ["finguard-hybrid"]
    paths = sorted((tmp_path / "models/hybrid").glob("*.hybrid.joblib"))
    assert [path.name for path in paths] == [
        "E03H_holdout_seed42.hybrid.joblib",
        "E15_holdout_seed42.hybrid.joblib",
        "E15_in_sample_seed42.hybrid.joblib",
    ]
    assert not list((tmp_path / "models").glob("*.joblib"))
    val = nodes.loc[nodes["split"].eq("val")]
    assert score_hybrid(joblib.load(paths[-1]), val, edges, "cpu").index.equals(val.index)
    reports = tmp_path / "reports"
    runs = pd.read_csv(reports / "hybrid_val_runs.csv")
    by_step = pd.read_csv(reports / "hybrid_val_by_step.csv")
    assert len(pd.read_csv(reports / "hybrid_val_summary.csv")) == 3
    assert set(by_step["time_step"]) == {30, 34}
    assert len(by_step) == 6
    assert len(logged) == len(runs) == 3
    assert list(runs.columns) == ["experiment", "mode", "seed", *METRIC_NAMES]
    for metrics, tags in logged:
        assert tags["split"] == "val"
        row = runs.loc[runs["experiment"].eq(tags["experiment"]) & runs["mode"].eq(tags["mode"])]
        assert row.iloc[0][METRIC_NAMES].to_dict() == pytest.approx(metrics)

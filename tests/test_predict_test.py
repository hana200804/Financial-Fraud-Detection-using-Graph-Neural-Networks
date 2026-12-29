import joblib
import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from finguard.evaluation.metrics import compute_metrics
from finguard.models import hybrid, neural
from scripts import predict_test

COLUMNS = ["run", "seed", "tx_id", "time_step", "label", "score", "threshold"]
SEEDS = [42, 123]


class SyntheticClassifier:
    classes_ = np.array([0, 1])

    def __init__(self, column):
        self.column = column

    def predict_proba(self, features):
        value = features[self.column].to_numpy(dtype=np.float64)
        score = np.clip(0.5 + value / 20, 0, 1)
        return np.column_stack((1 - score, score))


@pytest.fixture
def workspace(tmp_path):
    configs = tmp_path / "configs"
    configs.mkdir()
    values = {
        "data": {"processed_dir": "data/processed"},
        "evaluation": {
            "split": {"train": [1, 29], "val": [30, 34], "test": [35, 49]},
            "seeds": SEEDS,
            "max_fpr": 0.01,
            "top_k": 2,
        },
        "final": {
            "selected": {"experiment": "E15", "mode": "holdout"},
            "comparisons": [],
            "drift_step": 43,
            "bootstrap": {"samples": 10, "seed": 42},
        },
    }
    for name, config in values.items():
        (configs / f"{name}.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")

    processed = tmp_path / "data/processed"
    processed.mkdir(parents=True)
    nodes = pd.DataFrame(
        {
            "tx_id": range(1, 13),
            "time_step": [1, 29, 30, 30, 30, 31, 34, 35, 35, 35, 36, 36],
            "label": [0, 1, 1, 0, -1, 1, 0, 0, 1, -1, 0, 1],
            "local_1": [-2.0, 2.0, 2.0, -1.0, 3.0, 3.0, -1.0, -2.0, 2.0, 4.0, 1.0, 3.0],
        }
    )
    edges = pd.DataFrame({"src": [3, 5, 10, 8, 11, 4, 2], "dst": [4, 3, 9, 9, 12, 9, 8]})
    nodes.to_parquet(processed / "nodes.parquet", index=False)
    edges.to_parquet(processed / "edges.parquet", index=False)

    models = tmp_path / "models"
    (models / "hybrid").mkdir(parents=True)
    model = neural.NodeClassifier("gcn", in_features=1, hidden=2, layers=1, dropout=0)
    with torch.no_grad():
        for param in model.parameters():
            param.fill_(0.2)
    gnn = {
        "kind": "gcn",
        "params": {"hidden": 2, "layers": 1, "dropout": 0, "undirected": True},
        "columns": ["local_1"],
        "state_dict": dict(model.state_dict()),
        "scaler_mean": torch.zeros(1),
        "scaler_scale": torch.ones(1),
        "best_epoch": 1,
        "epochs_run": 2,
    }
    for seed in SEEDS:
        joblib.dump(
            {
                "experiment": "E01T",
                "seed": seed,
                "columns": ["time_step", "local_1"],
                "model": SyntheticClassifier("local_1"),
                "threshold": 0.9,
            },
            models / f"E01T_seed{seed}.joblib",
        )
        torch.save(
            {**gnn, "experiment": "E09", "seed": seed, "threshold": 0.3},
            models / f"E09_seed{seed}.pt",
        )
        joblib.dump(
            {
                "experiment": "E15",
                "mode": "holdout",
                "seed": seed,
                "gnn": gnn,
                "columns": ["local_1", "emb_0", "emb_1"],
                "model": SyntheticClassifier("emb_0"),
                "threshold": 0.8,
            },
            models / "hybrid" / f"E15_holdout_seed{seed}.hybrid.joblib",
        )
    return nodes, edges


def test_requires_unlock_before_touching_files(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(predict_test.Path, "read_text", lambda *_a, **_kw: pytest.fail("read"))
    monkeypatch.setattr(predict_test.Path, "glob", lambda *_a, **_kw: pytest.fail("glob"))
    monkeypatch.setattr(pd, "read_parquet", lambda *_a, **_kw: pytest.fail("read_parquet"))
    with pytest.raises(SystemExit) as exit_info:
        predict_test.main([], root=tmp_path)
    assert exit_info.value.code != 0
    assert "--unlock-test" in capsys.readouterr().err
    assert not (tmp_path / "reports").exists()
    assert not (tmp_path / "data").exists()


def test_null_selection_stops_before_reading_models_or_data(tmp_path, monkeypatch, capsys):
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    (config_dir / "final.yaml").write_text("selected: null\n", encoding="utf-8")
    monkeypatch.setattr(predict_test.Path, "glob", lambda *_a, **_kw: pytest.fail("glob"))
    monkeypatch.setattr(pd, "read_parquet", lambda *_a, **_kw: pytest.fail("read_parquet"))
    with pytest.raises(SystemExit) as exit_info:
        predict_test.main(["--unlock-test"], root=tmp_path)
    assert exit_info.value.code != 0
    assert "selected" in capsys.readouterr().err
    assert not (tmp_path / "reports").exists()
    assert not (tmp_path / "data").exists()


def test_missing_seed_stops_before_reading_data(tmp_path, workspace, monkeypatch):
    (tmp_path / "models/hybrid/E15_holdout_seed123.hybrid.joblib").unlink()
    monkeypatch.setattr(pd, "read_parquet", lambda *_a, **_kw: pytest.fail("read_parquet"))
    with pytest.raises(ValueError, match="E15/holdout.*123"):
        predict_test.main(["--unlock-test"], root=tmp_path)
    assert not (tmp_path / "reports").exists()
    assert not (tmp_path / "data/predictions").exists()


def test_saved_scores_match_all_model_suites_and_keep_only_labelled_test_nodes(
    tmp_path, workspace, monkeypatch
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    nodes, edges = workspace
    test = nodes.loc[nodes["time_step"].between(35, 49)]
    labelled = test.loc[test["label"].isin([0, 1])]
    models = tmp_path / "models"
    predict_test.main(["--unlock-test"], root=tmp_path)

    scores = pd.read_parquet(tmp_path / "data/predictions/test_scores.parquet")
    assert scores.columns.tolist() == COLUMNS
    assert pd.api.types.is_string_dtype(scores["run"])
    assert scores[COLUMNS[1:5]].dtypes.eq(np.dtype("int64")).all()
    assert scores[COLUMNS[5:]].dtypes.eq(np.dtype("float64")).all()
    assert len(scores) == 3 * len(SEEDS) * len(labelled)
    assert set(scores["tx_id"]) == set(labelled["tx_id"])
    assert set(scores["time_step"]) == {35, 36}
    assert set(scores["label"]) == {0, 1}
    reports = tmp_path / "reports"
    runs = pd.read_csv(reports / "final_test_runs.csv")
    assert set(runs["run"]) == {"E01T", "E09", "E15/holdout"}
    assert len(pd.read_csv(reports / "final_test_summary.csv")) == 3
    assert set(pd.read_csv(reports / "final_test_by_step.csv")["time_step"]) == {35, 36}

    for seed in SEEDS:
        baseline = joblib.load(models / f"E01T_seed{seed}.joblib")
        gnn = torch.load(models / f"E09_seed{seed}.pt", map_location="cpu", weights_only=True)
        combined = joblib.load(models / "hybrid" / f"E15_holdout_seed{seed}.hybrid.joblib")
        baseline_scores = baseline["model"].predict_proba(labelled[baseline["columns"]])[:, 1]
        hybrid_scores = hybrid.score_hybrid(combined, test, edges, "cpu").loc[labelled.index]
        expected = [
            ("E01T", baseline, baseline_scores),
            ("E09", gnn, neural.score(gnn, test, edges, "cpu").loc[labelled.index]),
            ("E15/holdout", combined, hybrid_scores),
        ]
        for run, artifact, direct in expected:
            batch = scores.loc[scores["run"].eq(run) & scores["seed"].eq(seed)]
            assert batch["tx_id"].tolist() == labelled["tx_id"].tolist()
            assert batch["threshold"].eq(artifact["threshold"]).all()
            np.testing.assert_allclose(batch["score"], direct, rtol=0, atol=1e-7)
            metrics = compute_metrics(batch["label"], batch["score"], artifact["threshold"], 0.01, 2)
            reported = runs.loc[runs["run"].eq(run) & runs["seed"].eq(seed)].iloc[0]
            assert reported[list(metrics)].to_dict() == pytest.approx(metrics)


def test_changing_train_and_val_features_leaves_test_scores_unchanged(
    tmp_path, workspace, monkeypatch
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    nodes, _ = workspace
    pred = tmp_path / "data/predictions/test_scores.parquet"
    predict_test.main(["--unlock-test"], root=tmp_path)
    original = pd.read_parquet(pred)

    nodes.loc[nodes["time_step"].lt(35), "local_1"] = 1e5
    nodes.to_parquet(tmp_path / "data/processed/nodes.parquet", index=False)
    predict_test.main(["--unlock-test"], root=tmp_path)
    pd.testing.assert_frame_equal(original, pd.read_parquet(pred))

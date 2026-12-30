import json

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml

from finguard.evaluation.report import METRIC_NAMES
from scripts import build_serving


class SyntheticClassifier:
    classes_ = [0, 1]

    def predict_proba(self, features):
        scores = features["local_1"].to_numpy()
        return np.column_stack((1 - scores, scores))


@pytest.fixture
def workspace(tmp_path):
    configs = tmp_path / "configs"
    configs.mkdir()
    values = {
        "data": {"processed_dir": "data/processed"},
        "final": {"selected": {"experiment": "E05", "mode": None}, "drift_step": 43},
        "evaluation": {"split": {"test": [35, 49]}},
    }
    for name, config in values.items():
        (configs / f"{name}.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    processed = tmp_path / "data/processed"
    processed.mkdir(parents=True)
    pd.DataFrame({
        "tx_id": [1, 2, 3, 4, 5], "time_step": [34, 35, 35, 35, 36],
        "label": [0, 1, 0, -1, -1], "local_1": [0.4, 0.8, 0.2, 0.6, 0.1],
    }).to_parquet(processed / "nodes.parquet", index=False)
    pd.DataFrame({"src": [1, 2, 3], "dst": [1, 3, 4]}).to_parquet(
        processed / "edges.parquet", index=False
    )
    models = tmp_path / "models"
    models.mkdir()
    joblib.dump({
        "experiment": "E05", "seed": 42, "model": SyntheticClassifier(),
        "columns": ["local_1"], "threshold": 0.6,
    }, models / "E05_seed42.joblib")
    predictions = tmp_path / "data/predictions"
    predictions.mkdir()
    pd.DataFrame({
        "run": ["E05", "E05"], "seed": [42, 42], "tx_id": [3, 2], "time_step": [35, 35],
        "label": [0, 1], "score": [0.2, 0.8], "threshold": [0.6, 0.6],
    }).to_parquet(predictions / "test_scores.parquet", index=False)
    reports = tmp_path / "reports"
    reports.mkdir()
    metrics = {f"{metric}_mean": 1.0 for metric in METRIC_NAMES}
    metrics.update({f"{metric}_std": float("nan") for metric in METRIC_NAMES})
    pd.DataFrame([{"experiment": "E05", **metrics}]).to_csv(
        reports / "baseline_val_summary.csv", index=False
    )
    pd.DataFrame([{"run": "E05", **metrics}]).to_csv(reports / "final_test_summary.csv", index=False)
    pd.DataFrame({
        "feature": ["local_1", "local_2", "agg_1"], "time_step": [35] * 3, "psi": [0.1, 0.5, 0.4],
    }).to_csv(reports / "final_drift.csv", index=False)
    (reports / "final_comparisons.csv").write_text(
        "name,a,b,period,metric,difference,low,high\n", encoding="utf-8"
    )
    return tmp_path / "data/serving"


def test_build_requires_flag_before_reading_files(tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        build_serving.main([], root=tmp_path)
    assert error.value.code == 2
    assert "--unlock-test" in capsys.readouterr().err


def test_build_requires_selection_before_reading_inputs(tmp_path, capsys):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/final.yaml").write_text("selected: null\n", encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        build_serving.main(["--unlock-test"], root=tmp_path)
    assert error.value.code == 2
    assert "selected" in capsys.readouterr().err


def test_build_publishes_complete_serving_bundle(tmp_path, workspace, monkeypatch):
    monkeypatch.setattr(build_serving, "git_commit", lambda _: "fake")
    workspace.mkdir()
    (workspace / "old").write_text("previous", encoding="utf-8")
    build_serving.main(["--unlock-test"], root=tmp_path)
    assert {path.name for path in workspace.iterdir()} == {
        "transactions.parquet", "edges.parquet", "model.joblib", "metadata.json",
        "evaluation.json", "drift.json",
    }
    transactions = pd.read_parquet(workspace / "transactions.parquet")
    assert transactions["tx_id"].tolist() == [2, 3, 4, 5]
    assert transactions["score"].tolist() == [0.8, 0.2, 0.6, 0.1]
    assert transactions["alert"].tolist() == [True, False, True, False]
    assert transactions["in_degree"].tolist() == [0, 1, 1, 0]
    assert transactions["out_degree"].tolist() == [1, 1, 0, 0]
    assert pd.read_parquet(workspace / "edges.parquet").to_dict("records") == [
        {"src": 2, "dst": 3}, {"src": 3, "dst": 4},
    ]
    metadata = json.loads((workspace / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["run"] == "E05"
    assert metadata["threshold"] == 0.6
    assert metadata["git_commit"] == "fake"
    evaluation = (workspace / "evaluation.json").read_text(encoding="utf-8")
    drift = (workspace / "drift.json").read_text(encoding="utf-8")
    assert "NaN" not in evaluation + drift
    assert json.loads(evaluation)["runs"][0]["val"]["average_precision"] == {"mean": 1.0, "std": None}
    steps = json.loads(drift)["steps"]
    assert steps[0]["transactions"] == 3
    assert steps[0]["psi_local"] == pytest.approx(0.3)
    assert steps[0]["psi_aggregated"] == pytest.approx(0.4)
    assert steps[1]["average_precision"] is None
    assert steps[1]["f1"] is None


@pytest.mark.parametrize("change", ["score", "missing_row", "alert"])
def test_mismatched_reference_preserves_previous_bundle(tmp_path, workspace, change):
    workspace.mkdir()
    previous = workspace / "old"
    previous.write_text("previous", encoding="utf-8")
    path = tmp_path / "data/predictions/test_scores.parquet"
    scores = pd.read_parquet(path)
    if change == "missing_row":
        scores = scores.iloc[:1]
    elif change == "alert":
        scores.loc[1, ["score", "threshold"]] = [0.6 - 1e-7, 0.6]
        nodes_path = tmp_path / "data/processed/nodes.parquet"
        nodes = pd.read_parquet(nodes_path)
        nodes.loc[nodes["tx_id"].eq(2), "local_1"] = 0.6
        nodes.to_parquet(nodes_path, index=False)
    else:
        scores.loc[1, "score"] += 0.01
    scores.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="test_scores"):
        build_serving.main(["--unlock-test"], root=tmp_path)
    assert list(workspace.iterdir()) == [previous]
    assert previous.read_text(encoding="utf-8") == "previous"


def test_publish_restores_previous_bundle_if_rename_fails(tmp_path, monkeypatch):
    destination = tmp_path / "serving"
    destination.mkdir()
    previous = destination / "old"
    previous.write_text("previous", encoding="utf-8")
    staged = tmp_path / "staged"
    staged.mkdir()
    rename = build_serving.Path.rename

    def fail_publish(self, target):
        if self == staged:
            raise OSError("publish failed")
        return rename(self, target)

    monkeypatch.setattr(build_serving.Path, "rename", fail_publish)
    with pytest.raises(OSError, match="publish failed"):
        build_serving.publish(staged, destination)
    assert previous.read_text(encoding="utf-8") == "previous"
    assert not (tmp_path / ".serving-previous").exists()


def test_publish_recovers_previous_bundle_when_destination_missing(tmp_path):
    destination = tmp_path / "serving"
    backup = tmp_path / ".serving-previous"
    previous = backup / "serving"
    previous.mkdir(parents=True)
    (previous / "old").write_text("previous", encoding="utf-8")
    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "new").write_text("current", encoding="utf-8")

    build_serving.publish(staged, destination)

    assert (destination / "new").read_text(encoding="utf-8") == "current"
    assert not (destination / "old").exists()
    assert not backup.exists()


def test_publish_keeps_recovered_bundle_if_new_publish_fails(tmp_path, monkeypatch):
    destination = tmp_path / "serving"
    backup = tmp_path / ".serving-previous"
    previous = backup / "serving"
    previous.mkdir(parents=True)
    (previous / "old").write_text("previous", encoding="utf-8")
    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "new").write_text("current", encoding="utf-8")
    rename = build_serving.Path.rename

    def fail_publish(self, target):
        if self == staged:
            raise OSError("publish failed")
        return rename(self, target)

    monkeypatch.setattr(build_serving.Path, "rename", fail_publish)
    with pytest.raises(OSError, match="publish failed"):
        build_serving.publish(staged, destination)

    assert (destination / "old").read_text(encoding="utf-8") == "previous"
    assert not (destination / "new").exists()
    assert not backup.exists()


def test_publish_cleans_stale_backup_when_destination_exists(tmp_path):
    destination = tmp_path / "serving"
    destination.mkdir()
    (destination / "existing").write_text("existing", encoding="utf-8")
    backup = tmp_path / ".serving-previous"
    previous = backup / "serving"
    previous.mkdir(parents=True)
    (previous / "stale").write_text("stale", encoding="utf-8")
    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "new").write_text("current", encoding="utf-8")

    build_serving.publish(staged, destination)

    assert (destination / "new").read_text(encoding="utf-8") == "current"
    assert not (destination / "existing").exists()
    assert not (destination / "stale").exists()
    assert not backup.exists()


def test_publish_reuses_empty_backup_directory(tmp_path):
    destination = tmp_path / "serving"
    destination.mkdir()
    (destination / "old").write_text("previous", encoding="utf-8")
    backup = tmp_path / ".serving-previous"
    backup.mkdir()
    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "new").write_text("current", encoding="utf-8")

    build_serving.publish(staged, destination)

    assert (destination / "new").read_text(encoding="utf-8") == "current"
    assert not (destination / "old").exists()
    assert not backup.exists()

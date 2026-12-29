from __future__ import annotations

from pathlib import Path

import mlflow
import pytest
from mlflow.tracking import MlflowClient

from finguard.tracking.mlflow_tracker import log_run, start_experiment


@pytest.fixture(scope="module")
def tracker_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    # Share one SQLite DB across tests in this file because MLflow schema init is slow.
    root = tmp_path_factory.mktemp("mlflow tracker with spaces")
    start_experiment(root, "test-exp")
    return root


def test_log_run_persists_params_metrics_and_tags(tracker_root: Path) -> None:
    assert (tracker_root / "mlflow.db").exists()

    run_id = log_run(
        run_name="E01_seed42",
        params={"model": "logistic_regression", "seed": 42, "with_time_step": False},
        metrics={"average_precision": 0.7125, "f1": 0.65},
        tags={"experiment": "E01", "split": "val"},
    )

    client = MlflowClient()
    run = client.get_run(run_id)
    assert run.info.status == "FINISHED"
    assert run.data.params["model"] == "logistic_regression"
    assert run.data.params["seed"] == "42"
    assert run.data.params["with_time_step"] == "False"
    assert run.data.metrics["average_precision"] == pytest.approx(0.7125)
    assert run.data.metrics["f1"] == pytest.approx(0.65)
    assert run.data.tags["experiment"] == "E01"
    assert run.data.tags["split"] == "val"


def test_start_experiment_is_idempotent_and_cwd_independent(
    tracker_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other_cwd = tmp_path / "other working dir"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    start_experiment(tracker_root, "test-exp")
    run_id = log_run(
        run_name="E02_seed42",
        params={"seed": 42},
        metrics={"average_precision": 0.8},
        tags={"experiment": "E02"},
    )

    assert not (other_cwd / "mlflow.db").exists()
    assert not (other_cwd / "mlruns").exists()
    client = MlflowClient()
    assert client.get_run(run_id).info.status == "FINISHED"


def test_log_run_marks_failed_on_mid_run_error(
    tracker_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    start_experiment(tracker_root, "test-exp")

    def boom(_metrics: dict[str, float]) -> None:
        raise RuntimeError("simulated metric logging failure")

    monkeypatch.setattr(mlflow, "log_metrics", boom)

    with pytest.raises(RuntimeError, match="simulated metric logging failure"):
        log_run(
            run_name="broken_run",
            params={"seed": 99},
            metrics={"average_precision": 0.5},
            tags={"experiment": "E99"},
        )

    assert mlflow.active_run() is None
    client = MlflowClient()
    exp = client.get_experiment_by_name("test-exp")
    assert exp is not None
    runs = client.search_runs(
        experiment_ids=[exp.experiment_id],
        filter_string="tags.mlflow.runName = 'broken_run'",
    )
    assert len(runs) == 1
    assert runs[0].info.status == "FAILED"

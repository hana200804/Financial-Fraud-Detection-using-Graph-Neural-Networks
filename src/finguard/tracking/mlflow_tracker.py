from __future__ import annotations

from pathlib import Path
from typing import Any

import mlflow
from mlflow.tracking import MlflowClient


def start_experiment(root: Path, name: str) -> None:
    """Configure MLflow SQLite storage under root and activate the named experiment."""
    base = Path(root).resolve()
    base.mkdir(parents=True, exist_ok=True)
    db_path = base / "mlflow.db"
    # Use POSIX slashes so SQLAlchemy parses Windows paths with spaces reliably.
    tracking_uri = f"sqlite:///{db_path.as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)

    client = MlflowClient(tracking_uri=tracking_uri)
    if client.get_experiment_by_name(name) is None:
        # Pin artifact root inside root so callers from any CWD never create stray mlruns.
        client.create_experiment(name, artifact_location=(base / "mlruns").as_uri())
    mlflow.set_experiment(name)


def log_run(
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    tags: dict[str, str],
) -> str:
    """Log one MLflow run and return its run_id; mark FAILED if logging raises."""
    with mlflow.start_run(run_name=run_name) as run:
        if params:
            mlflow.log_params(params)
        if metrics:
            mlflow.log_metrics({key: float(value) for key, value in metrics.items()})
        if tags:
            mlflow.set_tags(tags)
        return run.info.run_id

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from mlflow.tracking import MlflowClient

from finguard.evaluation.report import METRIC_NAMES

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_ablation.py"
SPEC = importlib.util.spec_from_file_location("run_ablation_script", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
run_ablation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run_ablation)


def _write_ablation_workspace(root: Path, base: str | None = "E09") -> None:
    (root / "configs").mkdir(parents=True)
    (root / "data/processed").mkdir(parents=True)

    (root / "configs/data.yaml").write_text(
        yaml.safe_dump({"raw_dir": "data/raw", "processed_dir": "data/processed"}),
        encoding="utf-8",
    )
    (root / "configs/evaluation.yaml").write_text(
        yaml.safe_dump(
            {
                "split": {"train": [1, 2], "val": [3, 4], "test": [5, 6]},
                "seeds": [42, 123],
                "max_fpr": 0.5,
                "top_k": 2,
            }
        ),
        encoding="utf-8",
    )
    (root / "configs/neural.yaml").write_text(
        yaml.safe_dump(
            {
                "params": {
                    "hidden": 4,
                    "layers": 2,
                    "dropout": 0.0,
                    "lr": 0.01,
                    "weight_decay": 0.0,
                    "pos_weight": 2.0,
                    "max_epochs": 4,
                    "eval_every": 2,
                    "patience": 4,
                    "undirected": True,
                },
                "experiments": {
                    "E09": {"model": "gcn", "features": "local"},
                },
            }
        ),
        encoding="utf-8",
    )
    # Place overrides before base to verify shared params are never mutated across variants.
    (root / "configs/ablation.yaml").write_text(
        yaml.safe_dump(
            {
                "base": base,
                "variants": {
                    "layers_1": {"params": {"layers": 1}},
                    "directed": {"params": {"undirected": False}},
                    "base": {},
                    "no_edges": {"edges": "none"},
                    "random_edges": {"edges": "random"},
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    rng = np.random.default_rng(0)
    n_nodes = 18
    data: dict[str, object] = {
        "tx_id": np.arange(1, n_nodes + 1, dtype=np.int64),
        # 6 train nodes (steps 1-2), 8 val nodes (steps 3-4), 4 test nodes (steps 5-6).
        "time_step": np.array(
            [1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 6, 6], dtype=np.int64
        ),
    }
    for i in range(1, 94):
        data[f"local_{i}"] = rng.standard_normal(n_nodes).astype(np.float32)
    data["label"] = np.array(
        [1, 0, -1, 1, 0, 0, 1, 0, 0, -1, 1, 0, 0, -1, 1, 0, 1, 0], dtype=np.int64
    )
    nodes = pd.DataFrame(data)
    edges = pd.DataFrame(
        {
            "src": [1, 2, 4, 5, 7, 8, 9, 11, 12, 13, 15, 17],
            "dst": [2, 3, 5, 6, 8, 9, 10, 12, 13, 14, 16, 18],
        }
    )
    nodes.to_parquet(root / "data/processed/nodes.parquet", index=False)
    edges.to_parquet(root / "data/processed/edges.parquet", index=False)


def test_run_ablation_raises_when_base_is_null(tmp_path: Path) -> None:
    _write_ablation_workspace(tmp_path, base=None)

    with pytest.raises(ValueError, match="Set base after week 3"):
        run_ablation.main([], root=tmp_path)


def test_run_ablation_overrides_params_without_mutation_and_writes_reports(
    tmp_path: Path,
) -> None:
    _write_ablation_workspace(tmp_path, base="E09")

    run_ablation.main([], root=tmp_path)

    runs_path = tmp_path / "reports/ablation_val_runs.csv"
    summary_path = tmp_path / "reports/ablation_val_summary.csv"
    by_step_path = tmp_path / "reports/ablation_val_by_step.csv"
    assert runs_path.exists()
    assert summary_path.exists()
    assert by_step_path.exists()
    assert not (tmp_path / "models").exists()

    runs = pd.read_csv(runs_path)
    summary = pd.read_csv(summary_path)
    by_step = pd.read_csv(by_step_path)

    assert runs.columns.tolist() == ["variant", "seed", *METRIC_NAMES, "best_epoch", "epochs_run"]
    assert len(runs) == 10
    assert set(summary["variant"]) == {
        "layers_1",
        "directed",
        "base",
        "no_edges",
        "random_edges",
    }
    # Held-out test steps (5, 6) must never appear in validation outputs.
    assert set(by_step["time_step"].unique().tolist()) == {3, 4}

    # Verify per-variant params logged to MLflow reflect overrides without leaking across variants.
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').resolve().as_posix()}"
    client = MlflowClient(tracking_uri=tracking_uri)
    exp = client.get_experiment_by_name("finguard-ablation")
    assert exp is not None
    ml_runs = client.search_runs(experiment_ids=[exp.experiment_id])
    params_by_variant = {r.data.tags["variant"]: r.data.params for r in ml_runs}

    assert params_by_variant["layers_1"]["layers"] == "1"
    assert params_by_variant["layers_1"]["undirected"] == "True"
    assert params_by_variant["directed"]["layers"] == "2"
    assert params_by_variant["directed"]["undirected"] == "False"
    assert params_by_variant["base"]["layers"] == "2"
    assert params_by_variant["base"]["undirected"] == "True"
    assert params_by_variant["base"]["edges"] == "original"
    assert params_by_variant["no_edges"]["edges"] == "none"
    assert params_by_variant["random_edges"]["edges"] == "random"


def test_run_ablation_variants_filter_and_unknown_variant_error(tmp_path: Path) -> None:
    _write_ablation_workspace(tmp_path, base="E09")

    run_ablation.main(["--variants", "base", "no_edges"], root=tmp_path)
    runs = pd.read_csv(tmp_path / "reports/ablation_val_runs.csv")
    assert set(runs["variant"]) == {"base", "no_edges"}
    assert len(runs) == 4

    with pytest.raises(SystemExit) as exc:
        run_ablation.main(["--variants", "does_not_exist"], root=tmp_path)
    assert exc.value.code != 0

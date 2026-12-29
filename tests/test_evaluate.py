from __future__ import annotations

import importlib.util
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml

from finguard.evaluation.metrics import compute_metrics
from finguard.evaluation.temporal import metrics_by_step

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "evaluate.py"
SPEC = importlib.util.spec_from_file_location("evaluate_script", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
evaluate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluate)


class ColumnScoreModel:
    """Deterministic binary model returning a chosen feature column as positive probability."""

    classes_ = np.array([0, 1])

    def __init__(self, score_column: str) -> None:
        self.score_column = score_column

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        pos = features[self.score_column].to_numpy(dtype=np.float32)
        return np.column_stack([1.0 - pos, pos])


def _write_synthetic_workspace(root: Path) -> None:
    (root / "configs").mkdir(parents=True)
    (root / "data/processed").mkdir(parents=True)
    (root / "models").mkdir(parents=True)

    (root / "configs/data.yaml").write_text(
        yaml.safe_dump({"raw_dir": "data/raw", "processed_dir": "data/processed"}),
        encoding="utf-8",
    )
    (root / "configs/evaluation.yaml").write_text(
        yaml.safe_dump(
            {
                "split": {"train": [1, 2], "val": [3, 4], "test": [5, 6]},
                "seeds": [1, 2],
                "max_fpr": 0.5,
                "top_k": 2,
            }
        ),
        encoding="utf-8",
    )

    # Val split (steps 3-4) has 4 labelled rows + 1 unknown row:
    #   step 3: y=[1, 0], local_1=[0.9, 0.2], local_2=[0.4, 0.8]
    #   step 4: y=[1, 0], local_1=[0.6, 0.1], local_2=[0.7, 0.3]
    # Test split (steps 5-6) has 2 labelled rows:
    #   step 5: y=[1], local_1=[0.8], local_2=[0.2]
    #   step 6: y=[0], local_1=[0.1], local_2=[0.9]
    nodes = pd.DataFrame(
        {
            "tx_id": [1, 2, 3, 4, 5, 6, 7, 8, 9],
            "time_step": [1, 2, 3, 3, 3, 4, 4, 5, 6],
            "local_1": np.array([0.8, 0.2, 0.9, 0.2, 0.5, 0.6, 0.1, 0.8, 0.1], dtype=np.float32),
            "local_2": np.array([0.3, 0.7, 0.4, 0.8, 0.5, 0.7, 0.3, 0.2, 0.9], dtype=np.float32),
            "label": [1, 0, 1, 0, -1, 1, 0, 1, 0],
        }
    )
    # Include intra-val edges (including an unknown node) so neural message passing is exercised.
    edges = pd.DataFrame({"src": [1, 3, 4, 6, 8], "dst": [2, 4, 5, 7, 9]})
    nodes.to_parquet(root / "data/processed/nodes.parquet", index=False)
    edges.to_parquet(root / "data/processed/edges.parquet", index=False)

    # E01 seed 1: scores=[0.9, 0.2, 0.6, 0.1], threshold=0.5 -> preds=[1, 0, 1, 0] -> AP=1.0, F1=1.0
    joblib.dump(
        {
            "experiment": "E01",
            "seed": 1,
            "model": ColumnScoreModel("local_1"),
            "columns": ["local_1", "local_2"],
            "threshold": 0.5,
        },
        root / "models/E01_seed1.joblib",
    )
    # E01 seed 2: scores=[0.4, 0.8, 0.7, 0.3], threshold=0.75 (saved, must NOT be retuned)
    #   preds=[0, 1, 0, 0] -> TP=0, FP=1, FN=2 -> F1=0.0, P=0.0, R=0.0
    #   ranked y by score [0.8, 0.7, 0.4, 0.3] -> [0, 1, 1, 0] -> AP = (1/2 + 2/3)/2 = 7/12
    joblib.dump(
        {
            "experiment": "E01",
            "seed": 2,
            "model": ColumnScoreModel("local_2"),
            "columns": ["local_2", "local_1"],
            "threshold": 0.75,
        },
        root / "models/E01_seed2.joblib",
    )


def _save_neural_artifact(
    path: Path,
    *,
    experiment: str,
    seed: int,
    kind: str,
    columns: list[str],
    threshold: float,
    best_epoch: int,
    epochs_run: int,
) -> dict:
    import torch
    from finguard.models.neural import NodeClassifier

    torch.manual_seed(seed)
    params = {"hidden": 4, "layers": 2, "dropout": 0.0, "undirected": True}
    model = NodeClassifier(
        kind=kind,
        in_features=len(columns),
        hidden=params["hidden"],
        layers=params["layers"],
        dropout=params["dropout"],
    )
    artifact = {
        "experiment": experiment,
        "seed": seed,
        "kind": kind,
        "columns": columns,
        "threshold": threshold,
        "params": params,
        "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "scaler_mean": torch.zeros(len(columns), dtype=torch.float32),
        "scaler_scale": torch.ones(len(columns), dtype=torch.float32),
        "best_epoch": best_epoch,
        "epochs_run": epochs_run,
    }
    torch.save(artifact, path)
    return artifact


def test_test_split_locked_before_reading_anything(tmp_path: Path) -> None:
    # Empty directory with no configs, data, or models proves the lock triggers first.
    with pytest.raises(SystemExit) as exc:
        evaluate.main(["--split", "test"], root=tmp_path)
    assert exc.value.code != 0
    assert not (tmp_path / "reports").exists()


def test_neural_test_split_locked_before_reading_anything(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        evaluate.main(["--suite", "neural", "--split", "test"], root=tmp_path)
    assert exc.value.code != 0
    assert not (tmp_path / "reports").exists()


def test_missing_models_raises_clear_error(tmp_path: Path) -> None:
    _write_synthetic_workspace(tmp_path)
    for path in (tmp_path / "models").glob("*.joblib"):
        path.unlink()

    with pytest.raises(FileNotFoundError, match="No model files"):
        evaluate.main(["--split", "val"], root=tmp_path)


def test_evaluate_val_writes_three_csvs_with_exact_mean_and_std(tmp_path: Path) -> None:
    _write_synthetic_workspace(tmp_path)

    evaluate.main(["--split", "val"], root=tmp_path)

    runs = pd.read_csv(tmp_path / "reports/baseline_val_runs.csv")
    summary = pd.read_csv(tmp_path / "reports/baseline_val_summary.csv")
    by_step = pd.read_csv(tmp_path / "reports/baseline_val_by_step.csv")

    assert runs["experiment"].tolist() == ["E01", "E01"]
    assert runs["seed"].tolist() == [1, 2]
    assert "best_epoch" not in runs.columns
    assert "epochs_run" not in runs.columns
    assert runs.loc[0, "average_precision"] == pytest.approx(1.0)
    assert runs.loc[0, "f1"] == pytest.approx(1.0)
    assert runs.loc[1, "average_precision"] == pytest.approx(7 / 12)
    # Saved threshold 0.75 must be respected (retuning would give F1 > 0).
    assert runs.loc[1, "f1"] == pytest.approx(0.0)

    expected_ap_mean = np.mean([1.0, 7 / 12])
    expected_ap_std = np.std([1.0, 7 / 12], ddof=1)
    expected_f1_mean = np.mean([1.0, 0.0])
    expected_f1_std = np.std([1.0, 0.0], ddof=1)
    assert summary.loc[0, "average_precision_mean"] == pytest.approx(expected_ap_mean)
    assert summary.loc[0, "average_precision_std"] == pytest.approx(expected_ap_std)
    assert summary.loc[0, "f1_mean"] == pytest.approx(expected_f1_mean)
    assert summary.loc[0, "f1_std"] == pytest.approx(expected_f1_std)

    assert len(by_step) == 4
    assert by_step["time_step"].tolist() == [3, 4, 3, 4]
    assert by_step["n"].tolist() == [2, 2, 2, 2]
    assert by_step["illicit"].tolist() == [1, 1, 1, 1]


def test_evaluate_test_split_runs_when_unlocked_on_synthetic_data(tmp_path: Path) -> None:
    _write_synthetic_workspace(tmp_path)

    evaluate.main(["--split", "test", "--unlock-test"], root=tmp_path)

    runs = pd.read_csv(tmp_path / "reports/baseline_test_runs.csv")
    by_step = pd.read_csv(tmp_path / "reports/baseline_test_by_step.csv")
    assert len(runs) == 2
    assert set(by_step["time_step"].tolist()) == {5, 6}
    # Step 6 has 0 illicit samples -> metrics must be NaN.
    step6 = by_step[by_step["time_step"] == 6]
    assert step6["average_precision"].isna().all()


def test_evaluate_neural_writes_three_csvs_and_matches_direct_score(tmp_path: Path) -> None:
    import torch
    from finguard.models.neural import score as neural_score

    _write_synthetic_workspace(tmp_path)
    art1 = _save_neural_artifact(
        tmp_path / "models/E09_seed1.pt",
        experiment="E09",
        seed=1,
        kind="gcn",
        columns=["local_1", "local_2"],
        threshold=0.5,
        best_epoch=15,
        epochs_run=40,
    )
    art2 = _save_neural_artifact(
        tmp_path / "models/E09_seed2.pt",
        experiment="E09",
        seed=2,
        kind="gcn",
        columns=["local_1", "local_2"],
        threshold=0.5,
        best_epoch=20,
        epochs_run=55,
    )

    evaluate.main(["--suite", "neural", "--split", "val"], root=tmp_path)

    runs = pd.read_csv(tmp_path / "reports/neural_val_runs.csv")
    summary = pd.read_csv(tmp_path / "reports/neural_val_summary.csv")
    by_step = pd.read_csv(tmp_path / "reports/neural_val_by_step.csv")

    assert runs["experiment"].tolist() == ["E09", "E09"]
    assert runs["seed"].tolist() == [1, 2]
    assert runs["best_epoch"].tolist() == [15, 20]
    assert runs["epochs_run"].tolist() == [40, 55]

    nodes = pd.read_parquet(tmp_path / "data/processed/nodes.parquet")
    edges = pd.read_parquet(tmp_path / "data/processed/edges.parquet")
    val_nodes = nodes.loc[nodes["time_step"].isin([3, 4])]
    val_tx = set(val_nodes["tx_id"].tolist())
    val_edges = edges.loc[edges["src"].isin(val_tx) & edges["dst"].isin(val_tx)]
    val_labelled = val_nodes.loc[val_nodes["label"].isin([0, 1])]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    expected_aps = []
    for row_idx, artifact in enumerate((art1, art2)):
        direct_scores = neural_score(artifact, val_nodes, val_edges, device).loc[val_labelled.index]
        direct_metrics = compute_metrics(
            val_labelled["label"],
            direct_scores,
            threshold=artifact["threshold"],
            max_fpr=0.5,
            top_k=2,
        )
        expected_aps.append(direct_metrics["average_precision"])
        for metric_name, expected_val in direct_metrics.items():
            assert runs.loc[row_idx, metric_name] == pytest.approx(expected_val, abs=1e-6)

        direct_step = metrics_by_step(
            val_labelled["time_step"],
            val_labelled["label"],
            direct_scores,
            threshold=artifact["threshold"],
        )
        sub_step = by_step[by_step["seed"] == artifact["seed"]].reset_index(drop=True)
        assert sub_step["time_step"].tolist() == direct_step["time_step"].tolist()
        assert sub_step["average_precision"].tolist() == pytest.approx(
            direct_step["average_precision"].tolist(), abs=1e-6
        )

    assert summary.loc[0, "experiment"] == "E09"
    assert summary.loc[0, "average_precision_mean"] == pytest.approx(np.mean(expected_aps), abs=1e-6)
    assert summary.loc[0, "average_precision_std"] == pytest.approx(
        np.std(expected_aps, ddof=1), abs=1e-6
    )

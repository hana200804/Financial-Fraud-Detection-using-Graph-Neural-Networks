from __future__ import annotations

import importlib.util
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml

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
    edges = pd.DataFrame({"src": [1, 3], "dst": [2, 4]})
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


def test_test_split_locked_before_reading_anything(tmp_path: Path) -> None:
    # Empty directory with no configs, data, or models proves the lock triggers first.
    with pytest.raises(SystemExit) as exc:
        evaluate.main(["--split", "test"], root=tmp_path)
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

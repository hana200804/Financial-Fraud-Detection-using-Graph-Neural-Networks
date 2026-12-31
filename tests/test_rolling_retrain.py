from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import average_precision_score

from finguard.evaluation.temporal import metrics_by_step
from finguard.evaluation.threshold import best_f1_threshold
from finguard.models import baselines
from scripts import rolling_retrain

SEEDS = [42, 123]
TEST_STEPS = [35, 36, 37, 38]
DRIFT_STEP = 37
RUNS = ["E05", "E05/retrain", "E05/refit"]


class RecordingModel:
    """Fake model avoiding xgboost.dll while recording fit/val step boundaries."""

    def __init__(self, kind: str, params: dict, seed: int, records: list[dict]):
        self.kind = kind
        self.params = dict(params)
        self.seed = seed
        self.records = records
        self.best_iteration = 0
        self.max_train_step = 0
        self.is_refit = False

    def fit(self, X, y, eval_set=None, verbose=False):
        train_steps = sorted({int(v) for v in X["local_1"].to_numpy()})
        self.max_train_step = max(train_steps)
        if eval_set is not None:
            val_x, _ = eval_set[0]
            val_steps = sorted({int(v) for v in val_x["local_1"].to_numpy()})
            # Vary best_iteration deterministically by seed and window end.
            self.best_iteration = 3 + (self.seed % 5) + (self.max_train_step % 4)
            self.is_refit = False
        else:
            val_steps = None
            self.is_refit = True
        self.records.append(
            {
                "mode": "retrain" if eval_set is not None else "refit",
                "seed": self.seed,
                "params": dict(self.params),
                "train_steps": train_steps,
                "val_steps": val_steps,
                "best_iteration": self.best_iteration if eval_set is not None else None,
            }
        )
        return self

    def predict_proba(self, X):
        base = X["local_2"].to_numpy(dtype=np.float64)
        # Small deterministic shift by training horizon separates E05, retrain, and refit.
        shift = 0.002 * (self.max_train_step - 29) + (0.001 if self.is_refit else 0.0)
        score = np.clip(base + shift, 0.0, 1.0).astype(np.float32)
        return np.column_stack((1.0 - score, score))


def _build_nodes() -> pd.DataFrame:
    rows = []
    tx_id = 1
    # Steps 1..34: 2 labelled rows + 1 unknown row per step.
    for step in range(1, 35):
        for label, score in ((1, 0.80), (0, 0.20), (-1, 0.95)):
            rows.append((tx_id, step, label, float(step), score))
            tx_id += 1
    # Test steps 35..38: 8 labelled rows (4 illicit, 4 licit) + 1 unknown row per step.
    # Known local_2 patterns allow exact hand verification of rolling_runs.csv.
    step_patterns = {
        35: [(1, 0.90), (1, 0.70), (1, 0.60), (1, 0.40), (0, 0.65), (0, 0.30), (0, 0.20), (0, 0.10)],
        36: [(1, 0.85), (1, 0.75), (1, 0.35), (1, 0.25), (0, 0.80), (0, 0.45), (0, 0.15), (0, 0.05)],
        37: [(1, 0.92), (1, 0.55), (1, 0.30), (1, 0.20), (0, 0.60), (0, 0.40), (0, 0.25), (0, 0.10)],
        38: [(1, 0.88), (1, 0.45), (1, 0.35), (1, 0.15), (0, 0.70), (0, 0.30), (0, 0.20), (0, 0.05)],
    }
    for step, items in step_patterns.items():
        for label, score in items:
            rows.append((tx_id, step, label, float(step), score))
            tx_id += 1
        rows.append((tx_id, step, -1, float(step), 0.99))
        tx_id += 1

    data = {
        "tx_id": np.array([r[0] for r in rows], dtype=np.int64),
        "time_step": np.array([r[1] for r in rows], dtype=np.int64),
        "label": np.array([r[2] for r in rows], dtype=np.int64),
        "local_1": np.array([r[3] for r in rows], dtype=np.float32),
        "local_2": np.array([r[4] for r in rows], dtype=np.float32),
    }
    for i in range(3, 94):
        data[f"local_{i}"] = np.zeros(len(rows), dtype=np.float32)
    return pd.DataFrame(data)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    configs = tmp_path / "configs"
    configs.mkdir()
    config_files = {
        "data": {"processed_dir": "data/processed"},
        "evaluation": {
            "split": {"train": [1, 29], "val": [30, 34], "test": [35, 38]},
            "seeds": SEEDS,
            "max_fpr": 0.01,
            "top_k": 5,
        },
        "baseline": {
            "params": {
                "xgboost": {
                    "n_estimators": 100,
                    "learning_rate": 0.05,
                    "max_depth": 4,
                    "eval_metric": "aucpr",
                    "early_stopping_rounds": 10,
                }
            },
            "experiments": {
                "E05": {"model": "xgboost", "features": "local", "with_time_step": False}
            },
        },
        "final": {
            "selected": {"experiment": "E05", "mode": None},
            "drift_step": DRIFT_STEP,
            "bootstrap": {"samples": 30, "seed": 42},
        },
    }
    for name, content in config_files.items():
        (configs / f"{name}.yaml").write_text(yaml.safe_dump(content), encoding="utf-8")

    nodes = _build_nodes()
    processed = tmp_path / "data/processed"
    processed.mkdir(parents=True)
    nodes.to_parquet(processed / "nodes.parquet", index=False)

    # Compute the exact published E05 reference metrics matching RecordingModel at step 35.
    labelled_nodes = nodes.loc[nodes["label"].isin([0, 1])]
    val_nodes = labelled_nodes.loc[labelled_nodes["time_step"].between(30, 34)]
    test_nodes = labelled_nodes.loc[labelled_nodes["time_step"].between(35, 38)]
    val_scores = np.asarray(val_nodes["local_2"].to_numpy(dtype=np.float32), dtype=np.float64)
    test_scores = np.asarray(test_nodes["local_2"].to_numpy(dtype=np.float32), dtype=np.float64)
    threshold = best_f1_threshold(val_nodes["label"], val_scores)

    ref_frames = [
        metrics_by_step(test_nodes["time_step"], test_nodes["label"], test_scores, threshold).assign(
            run="E05", seed=seed
        )
        for seed in SEEDS
    ]
    reports = tmp_path / "reports"
    reports.mkdir()
    pd.concat(ref_frames, ignore_index=True).to_csv(reports / "final_test_by_step.csv", index=False)

    records: list[dict] = []

    def fake_build_model(kind: str, params: dict, seed: int):
        return RecordingModel(kind, params, seed, records)

    monkeypatch.setattr(baselines, "build_model", fake_build_model)
    monkeypatch.setattr(rolling_retrain, "build_model", fake_build_model)
    return nodes, records


def test_requires_unlock_before_touching_files(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(rolling_retrain.Path, "read_text", lambda *_a, **_kw: pytest.fail("read"))
    monkeypatch.setattr(pd, "read_parquet", lambda *_a, **_kw: pytest.fail("read_parquet"))
    monkeypatch.setattr(pd, "read_csv", lambda *_a, **_kw: pytest.fail("read_csv"))
    with pytest.raises(SystemExit) as exit_info:
        rolling_retrain.main([], root=tmp_path)
    assert exit_info.value.code != 0
    assert "--unlock-test" in capsys.readouterr().err
    assert not (tmp_path / "reports").exists()


def test_no_temporal_leakage_and_refit_uses_best_iteration_plus_one(tmp_path, workspace):
    _, records = workspace
    rolling_retrain.main(["--unlock-test"], root=tmp_path)

    # For each seed and each test step: 1 retrain call followed immediately by 1 refit call.
    assert len(records) == len(SEEDS) * len(TEST_STEPS) * 2
    idx = 0
    for seed in SEEDS:
        for step in TEST_STEPS:
            retrain_rec = records[idx]
            refit_rec = records[idx + 1]
            idx += 2

            assert retrain_rec["mode"] == "retrain"
            assert retrain_rec["seed"] == seed
            assert retrain_rec["train_steps"] == list(range(1, step - 5))
            assert retrain_rec["val_steps"] == list(range(step - 5, step))
            assert max(retrain_rec["train_steps"] + retrain_rec["val_steps"]) == step - 1

            assert refit_rec["mode"] == "refit"
            assert refit_rec["seed"] == seed
            assert refit_rec["train_steps"] == list(range(1, step))
            assert refit_rec["val_steps"] is None
            assert max(refit_rec["train_steps"]) == step - 1
            assert "early_stopping_rounds" not in refit_rec["params"]
            assert refit_rec["params"]["n_estimators"] == retrain_rec["best_iteration"] + 1


def test_outputs_schema_row_counts_and_hand_calculated_metrics(tmp_path, workspace):
    rolling_retrain.main(["--unlock-test"], root=tmp_path)

    reports = tmp_path / "reports"
    by_step = pd.read_csv(reports / "rolling_by_step.csv")
    runs = pd.read_csv(reports / "rolling_runs.csv")
    comps = pd.read_csv(reports / "rolling_comparisons.csv")

    assert by_step.columns.tolist() == [
        "time_step", "n", "illicit", "precision", "recall", "f1", "average_precision", "run", "seed",
    ]
    assert len(by_step) == len(RUNS) * len(SEEDS) * len(TEST_STEPS)
    assert set(by_step["run"]) == set(RUNS)

    assert runs.columns.tolist() == [
        "run", "seed", "period", "illicit", "alerts", "detected",
        "precision", "recall", "f1", "step_ap",
    ]
    assert len(runs) == len(RUNS) * len(SEEDS) * 3
    assert set(runs["period"]) == {"all", "before_37", "from_37"}

    assert comps.columns.tolist() == [
        "name", "a", "b", "period", "metric", "difference", "low", "high",
    ]
    assert len(comps) == 3 * 3 * 2
    assert set(zip(comps["a"], comps["b"])) == {
        ("E05/retrain", "E05"),
        ("E05/refit", "E05"),
        ("E05/refit", "E05/retrain"),
    }

    # Hand calculation for fixed E05, seed=42, period="before_37" (steps 35 and 36).
    # Val scores (steps 30..34) are 0.80 (illicit) and 0.20 (licit) -> threshold = 0.50.
    # Step 35 scores (float32->float64): illicit [0.90, 0.70, 0.60, 0.40], licit [0.65, 0.30, 0.20, 0.10]
    #   -> flagged >= 0.50: 3 illicit (0.90, 0.70, 0.60) + 1 licit (0.65) = 4 alerts, 3 detected.
    # Step 36 scores (float32->float64): illicit [0.85, 0.75, 0.35, 0.25], licit [0.80, 0.45, 0.15, 0.05]
    #   -> flagged >= 0.50: 2 illicit (0.85, 0.75) + 1 licit (0.80) = 3 alerts, 2 detected.
    # Pooled before_37: illicit = 8, alerts = 7, detected = 5
    #   -> precision = 5/7, recall = 5/8, f1 = 10/15 = 2/3.
    y35 = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    s35 = np.array([0.90, 0.70, 0.60, 0.40, 0.65, 0.30, 0.20, 0.10], dtype=np.float32).astype(np.float64)
    y36 = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    s36 = np.array([0.85, 0.75, 0.35, 0.25, 0.80, 0.45, 0.15, 0.05], dtype=np.float32).astype(np.float64)
    expected_step_ap = 0.5 * (average_precision_score(y35, s35) + average_precision_score(y36, s36))

    row = runs.loc[
        runs["run"].eq("E05") & runs["seed"].eq(42) & runs["period"].eq("before_37")
    ].iloc[0]
    assert int(row["illicit"]) == 8
    assert int(row["alerts"]) == 7
    assert int(row["detected"]) == 5
    assert row["precision"] == pytest.approx(5 / 7)
    assert row["recall"] == pytest.approx(5 / 8)
    assert row["f1"] == pytest.approx(2 / 3)
    assert row["step_ap"] == pytest.approx(expected_step_ap)


@pytest.mark.parametrize("corruption", ["drift", "missing", "nan"])
def test_e05_mismatch_with_published_report_fails_without_writing_files(
    tmp_path, workspace, corruption
):
    ref_path = tmp_path / "reports/final_test_by_step.csv"
    ref = pd.read_csv(ref_path)
    if corruption == "drift":
        ref.loc[0, "f1"] = float(ref.loc[0, "f1"]) + 2e-4
    elif corruption == "missing":
        ref = ref.iloc[1:]
    else:
        ref.loc[0, "average_precision"] = float("nan")
    ref.to_csv(ref_path, index=False)

    with pytest.raises(ValueError, match="E05"):
        rolling_retrain.main(["--unlock-test"], root=tmp_path)

    for filename in ("rolling_by_step.csv", "rolling_runs.csv", "rolling_comparisons.csv"):
        assert not (tmp_path / "reports" / filename).exists()

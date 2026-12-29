import json

import joblib
import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from xgboost import XGBClassifier

from finguard.models.neural import NodeClassifier
from scripts import benchmark_inference


class ThreadCheckingClassifier:
    classes_ = np.array([0, 1])

    def __init__(self, n_jobs=-1):
        self.n_jobs = n_jobs

    def get_params(self, deep=True):
        return {"n_jobs": self.n_jobs}

    def set_params(self, **params):
        self.n_jobs = params["n_jobs"]
        return self

    def predict_proba(self, features):
        assert self.n_jobs == 2
        assert len(features) == 3
        return np.tile([0.75, 0.25], (len(features), 1))


def test_thread_limit_reaches_a_fitted_booster():
    model = XGBClassifier(n_estimators=2, n_jobs=1).fit(np.eye(4), [0, 1, 0, 1])
    benchmark_inference._set_threads(model, 2)
    config = json.loads(model.get_booster().save_config())
    assert config["learner"]["generic_param"]["nthread"] == "2"


def test_benchmark_uses_largest_validation_snapshot_and_cost_formulas(tmp_path, monkeypatch):
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "data.yaml").write_text("processed_dir: data/processed\n", encoding="utf-8")
    (configs / "evaluation.yaml").write_text(
        yaml.safe_dump({"split": {"train": [1, 29], "val": [30, 34], "test": [35, 49]}}),
        encoding="utf-8",
    )
    nodes = pd.DataFrame(
        {
            "tx_id": range(1, 11),
            "time_step": [29, 30, 30, 30, 33, 33, 35, 35, 35, 35],
            "local_1": np.arange(10, dtype=np.float32),
            "label": [0, 0, 1, -1, 1, 0, 0, 1, -1, 1],
        }
    )
    edges = pd.DataFrame({"src": [1, 2, 4, 5, 7], "dst": [2, 3, 2, 6, 8]})
    processed = tmp_path / "data/processed"
    processed.mkdir(parents=True)
    nodes.to_parquet(processed / "nodes.parquet", index=False)
    edges.to_parquet(processed / "edges.parquet", index=False)

    models = tmp_path / "models"
    (models / "hybrid").mkdir(parents=True)
    paths = {
        "E01": models / "E01_seed42.joblib",
        "E09": models / "E09_seed42.pt",
        "E03H/holdout": models / "hybrid/E03H_holdout_seed42.hybrid.joblib",
    }
    baseline = {"model": ThreadCheckingClassifier(), "columns": ["local_1"]}
    joblib.dump({**baseline, "experiment": "E01", "seed": 42}, paths["E01"])
    joblib.dump({**baseline, "experiment": "E01", "seed": 123}, models / "E01_seed123.joblib")
    model = NodeClassifier("gcn", in_features=1, hidden=2, layers=1, dropout=0)
    torch.save(
        {
            "experiment": "E09",
            "seed": 42,
            "kind": "gcn",
            "columns": ["local_1"],
            "params": {"hidden": 2, "layers": 1, "dropout": 0, "undirected": True},
            "state_dict": dict(model.state_dict()),
            "scaler_mean": torch.zeros(1),
            "scaler_scale": torch.ones(1),
        },
        paths["E09"],
    )
    joblib.dump(
        {**baseline, "experiment": "E03H", "mode": "holdout", "seed": 42, "gnn": None},
        paths["E03H/holdout"],
    )

    calls = []
    previous_threads = torch.get_num_threads()
    load_scorer = benchmark_inference._load_scorer
    read_parquet = pd.read_parquet

    def read_validation(path, **kwargs):
        if path.name == "nodes.parquet":
            assert kwargs["filters"] == [("time_step", ">=", 30), ("time_step", "<=", 34)]
        return read_parquet(path, **kwargs)

    def observe(suite, path, threads):
        assert threads == torch.get_num_threads() == 2
        score = load_scorer(suite, path, threads)

        def predict(snapshot, subgraph):
            assert snapshot["time_step"].tolist() == [30, 30, 30]
            assert set(snapshot["label"]) == {-1, 0, 1}
            assert list(subgraph.itertuples(index=False, name=None)) == [(2, 3), (4, 2)]
            calls.append(path)
            return score(snapshot, subgraph)

        return predict

    moments = iter([0.00, 0.01, 1.00, 1.03] * len(paths))
    monkeypatch.setattr(benchmark_inference, "_load_scorer", observe)
    monkeypatch.setattr(benchmark_inference, "perf_counter", lambda: next(moments))
    monkeypatch.setattr(pd, "read_parquet", read_validation)
    benchmark_inference.main(["--threads", "2"], root=tmp_path, warmups=1, repeats=2)

    result = pd.read_csv(tmp_path / "reports/inference_cost.csv").set_index("run")
    assert set(result.index) == set(paths)
    assert set(result.columns) == {
        "snapshot_ms", "snapshot_p95_ms", "transactions_per_second", "model_mb", "threads", "cpu",
    }
    assert (result.select_dtypes("number") > 0).all().all()
    assert result["cpu"].str.strip().ne("").all()
    assert result["threads"].eq(2).all()
    for run, path in paths.items():
        assert calls.count(path) == 3
        assert result.loc[run, "snapshot_ms"] == pytest.approx(20)
        assert result.loc[run, "snapshot_p95_ms"] == pytest.approx(29)
        assert result.loc[run, "transactions_per_second"] == pytest.approx(150)
        assert result.loc[run, "model_mb"] == pytest.approx(path.stat().st_size / 1_000_000)
    assert torch.get_num_threads() == previous_threads

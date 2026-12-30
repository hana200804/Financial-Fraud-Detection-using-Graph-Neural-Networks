import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from mlflow.tracking import MlflowClient
from sklearn.metrics import average_precision_score

from finguard.ibm.columns import GRAPH_FEATURES, TX_FEATURES, feature_columns
from finguard.ibm.gnn import score_edges
from scripts import ibm_predict, ibm_train


@pytest.fixture
def setup_run(tmp_path):
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    config = {
        "processed_dir": "data/processed/ibm",
        "split": {"train": [1, 2], "val": [3, 4], "test": [5, 5]},
        "window_days": 3,
        "max_fpr": 0.001,
        "top_k": 5,
        "params": {
            "xgboost": {
                "n_estimators": 4,
                "n_jobs": 1,
                "max_depth": 2,
                "learning_rate": 0.3,
                "early_stopping_rounds": 2,
                "eval_metric": "aucpr",
            },
            "neural": {
                "hidden": 4,
                "layers": 1,
                "dropout": 0.0,
                "lr": 0.02,
                "pos_weight": 2.0,
                "max_epochs": 3,
                "eval_every": 2,
                "patience": 3,
            },
        },
        "experiments": {
            "I01": {"model": "xgboost", "features": "tx"},
            "I05N": {"model": "gine_bi", "features": "tx", "payment_format": False},
        },
    }
    for filename, contents in [
        ("ibm.yaml", config),
        ("evaluation.yaml", {"seeds": [42, 43]}),
        ("ibm_final.yaml", {"selected": None}),
    ]:
        (config_dir / filename).write_text(yaml.safe_dump(contents), encoding="utf-8")
    return tmp_path, config


@pytest.fixture
def prepared(setup_run):
    root, config = setup_run
    processed = root / config["processed_dir"]
    processed.mkdir(parents=True)
    rng = np.random.default_rng(12)
    size = 60
    steps = np.repeat(np.arange(1, 6), 12)
    labels = np.tile([0, 1, 0, 0], size // 4)
    tx = pd.DataFrame(
        {
            "tx_id": rng.permutation(size),
            "timestamp": pd.Timestamp("2022-09-01") + pd.to_timedelta(steps - 1, unit="D")
            + pd.to_timedelta(np.arange(size), unit="m"),
            "time_step": steps,
            "split": np.repeat(["train", "val", "test"], [24, 24, 12]),
            "src": rng.integers(0, 9, size),
            "dst": rng.integers(0, 9, size),
            "label": labels,
            "pattern": np.where(labels == 1, "NONE", ""),
        }
    )
    values = rng.random((size, len(TX_FEATURES + GRAPH_FEATURES)), dtype=np.float32)
    features = pd.concat(
        [tx[["tx_id", "time_step"]], pd.DataFrame(values, columns=TX_FEATURES + GRAPH_FEATURES)],
        axis=1,
    )
    features["amount_z"] += labels.astype(np.float32)
    tx.to_parquet(processed / "transactions.parquet", index=False)
    features.to_parquet(processed / "features.parquet", index=False)
    return root, processed, tx, features


@pytest.mark.parametrize(
    ("flags", "selected", "message"),
    [([], "I01", "--unlock-test"), (["--unlock-test"], None, "non-null selected")],
)
def test_test_gate_runs_before_reading_data(setup_run, flags, selected, message, monkeypatch, capsys):
    root, _ = setup_run
    path = root / "configs" / "ibm_final.yaml"
    path.write_text(yaml.safe_dump({"selected": selected}), encoding="utf-8")
    monkeypatch.setattr(pd, "read_parquet", lambda *_a, **_kw: pytest.fail("Data read while locked"))
    with pytest.raises(SystemExit) as failure:
        ibm_predict.main(["--split", "test", *flags], root=root)
    assert failure.value.code == 2
    assert message in capsys.readouterr().err


def test_lists_all_missing_seeds_before_reading_data(setup_run, monkeypatch):
    root, _ = setup_run
    artifacts = root / "models" / "ibm"
    artifacts.mkdir(parents=True)
    (artifacts / "I01_seed42.joblib").touch()
    monkeypatch.setattr(pd, "read_parquet", lambda *_a, **_kw: pytest.fail("Data read before preflight"))
    with pytest.raises(FileNotFoundError) as failure:
        ibm_predict.main(["--split", "val"], root=root)
    for filename in ["I01_seed43.joblib", "I05N_seed42.pt", "I05N_seed43.pt"]:
        assert filename in str(failure.value)


def test_filtered_inputs_check_row_alignment(prepared):
    _, processed, tx, features = prepared
    actual_tx, actual_features = ibm_train.read_inputs(processed, ["amount_z"], 2, 4)
    expected_ids = tx.loc[tx["time_step"].between(2, 4), "tx_id"].to_list()
    assert actual_tx["tx_id"].to_list() == expected_ids
    assert actual_features.columns.to_list() == ["amount_z"]
    assert actual_features["amount_z"].to_list() == features.loc[
        tx["time_step"].between(2, 4), "amount_z"
    ].to_list()
    reordered = features.iloc[[*range(13), 14, 13, *range(15, len(features))]]
    reordered.to_parquet(processed / "features.parquet", index=False)
    with pytest.raises(ValueError, match="tx_id"):
        ibm_train.read_inputs(processed, ["amount_z"], 2, 4)


def test_train_and_predict_match_validation_ap(prepared, monkeypatch):
    root, _, tx, features = prepared
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        ibm_train.main(["--experiments", "I01", "I05N", "--seeds", "42", "43", "--max-epochs", "1"], root)
        ibm_predict.main(["--split", "val"], root)
        (root / "configs" / "ibm_final.yaml").write_text("selected: I05N\n", encoding="utf-8")
        ibm_predict.main(["--split", "test", "--unlock-test", "--experiments", "I05N"], root)
    finally:
        torch.set_num_threads(previous)

    client = MlflowClient(tracking_uri=f"sqlite:///{(root / 'mlflow.db').as_posix()}")
    experiment = client.get_experiment_by_name("finguard-ibm")
    runs = {run.info.run_name: run.data for run in client.search_runs([experiment.experiment_id])}
    expected = tx.loc[tx["split"].eq("val"), ["tx_id", "time_step", "label"]].reset_index(drop=True)
    results = root / "data" / "predictions" / "ibm" / "val"
    assert set(runs) == {f"{run}_seed{seed}" for run in ("I01", "I05N") for seed in (42, 43)}
    for run in ("I01", "I05N"):
        predictions = pd.read_parquet(results / f"{run}.parquet")
        assert predictions.columns.to_list() == [
            "run", "seed", "tx_id", "time_step", "label", "score", "threshold",
        ]
        assert predictions["run"].eq(run).all()
        assert len(predictions) == 2 * len(expected)
        assert not predictions.duplicated(["seed", "tx_id"]).any()
        assert predictions["score"].dtype == np.float64
        for seed in (42, 43):
            scores = predictions.loc[predictions["seed"].eq(seed)].reset_index(drop=True)
            pd.testing.assert_frame_equal(scores[expected.columns], expected)
            logged = runs[f"{run}_seed{seed}"]
            assert average_precision_score(scores["label"], scores["score"]) == pytest.approx(
                logged.metrics["average_precision"], abs=1e-12
            )
            assert scores["threshold"].eq(float(logged.params["threshold"])).all()

    saved = torch.load(root / "models" / "ibm" / "I05N_seed42.pt", weights_only=True)
    assert saved["columns"] == feature_columns("tx", payment_format=False)
    assert saved["epochs_run"] == 1
    test_scores = pd.read_parquet(root / "data" / "predictions" / "ibm" / "test" / "I05N.parquet")
    first_seed = test_scores.loc[test_scores["seed"].eq(42)]
    assert test_scores["time_step"].eq(5).all()
    assert first_seed["tx_id"].to_list() == tx.loc[tx["split"].eq("test"), "tx_id"].to_list()
    expected_scores = score_edges(saved, tx, features, [5], "cpu")
    np.testing.assert_allclose(first_seed["score"], expected_scores, rtol=0, atol=1e-7)

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from finguard.data.preprocessing import labelled
from finguard.models.baselines import build_model, load_model, save_model, train

COLUMNS = ["local_2", "local_1"]
PARAMS = {
    "logistic_regression": {"max_iter": 200},
    "random_forest": {"n_estimators": 8, "max_depth": 3, "n_jobs": 2},
    "xgboost": {
        "n_estimators": 30,
        "max_depth": 2,
        "learning_rate": 0.2,
        "subsample": 0.75,
        "eval_metric": "aucpr",
        "early_stopping_rounds": 4,
        "n_jobs": 1,
    },
}


@pytest.fixture
def nodes():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(144, 2))
    labels = (x[:, 0] + 0.3 * x[:, 1] > 0).astype(int)
    labels[::13] = -1
    return pd.DataFrame(
        {
            "local_1": x[:, 0],
            "local_2": x[:, 1],
            "label": labels,
            "split": ["train"] * 96 + ["val"] * 36 + ["test"] * 12,
            "time_step": [20] * 96 + [30] * 36 + [35] * 12,
        }
    )


def test_build_model_rejects_unknown_kind():
    with pytest.raises(ValueError, match="Unknown model"):
        build_model("other", {}, seed=42)


@pytest.mark.parametrize("kind", PARAMS)
def test_train_reproduces_validation_predictions_and_threshold(kind, nodes, tmp_path):
    result = train(nodes, kind, COLUMNS, PARAMS[kind], seed=42)
    repeated = train(nodes, kind, COLUMNS, PARAMS[kind], seed=42)
    path = tmp_path / "model.joblib"
    save_model(result, path)
    loaded = load_model(path)
    x_val, _ = labelled(nodes, "val", COLUMNS)

    assert set(result) == {"model", "columns", "threshold"}
    assert result["columns"] == loaded["columns"] == COLUMNS
    scores = result["model"].predict_proba(x_val)[:, 1]
    assert result["threshold"] == repeated["threshold"] == loaded["threshold"]
    assert scores.min() <= result["threshold"] <= scores.max()
    if kind == "random_forest":
        assert loaded["model"].n_jobs == 1
    if kind == "xgboost":
        assert isinstance(joblib.load(path)["model"], bytearray)
        assert loaded["model"].classes_.tolist() == [0, 1]
    for candidate in [repeated, loaded]:
        np.testing.assert_array_equal(scores, candidate["model"].predict_proba(x_val)[:, 1])


@pytest.mark.parametrize("kind", PARAMS)
def test_train_ignores_test_rows(kind, nodes):
    variant = nodes.copy()
    is_test = variant["split"].eq("test")
    variant.loc[is_test, COLUMNS] = 1000.0
    variant.loc[is_test, "label"] = 1 - variant.loc[is_test, "label"].clip(lower=0)
    base = train(nodes, kind, COLUMNS, PARAMS[kind], seed=42)
    changed = train(variant, kind, COLUMNS, PARAMS[kind], seed=42)
    x_val, _ = labelled(nodes, "val", COLUMNS)

    assert changed["threshold"] == base["threshold"]
    np.testing.assert_array_equal(
        changed["model"].predict_proba(x_val), base["model"].predict_proba(x_val)
    )


@pytest.mark.parametrize("kind", PARAMS)
def test_train_ignores_unknown_rows(kind, nodes):
    labelled_nodes = nodes.loc[nodes["label"].isin([0, 1])]
    base = train(nodes, kind, COLUMNS, PARAMS[kind], seed=42)
    without_unknown = train(labelled_nodes, kind, COLUMNS, PARAMS[kind], seed=42)
    x_val, _ = labelled(nodes, "val", COLUMNS)

    assert without_unknown["threshold"] == base["threshold"]
    np.testing.assert_array_equal(
        without_unknown["model"].predict_proba(x_val), base["model"].predict_proba(x_val)
    )


def test_logistic_scaler_fits_only_labelled_train_rows(nodes):
    result = train(nodes, "logistic_regression", COLUMNS, PARAMS["logistic_regression"], seed=42)
    x_train, _ = labelled(nodes, "train", COLUMNS)

    scaler = result["model"].named_steps["standardscaler"]
    assert isinstance(scaler, StandardScaler)
    assert scaler.n_samples_seen_ == len(x_train)
    np.testing.assert_allclose(scaler.mean_, x_train.mean().to_numpy())


def test_xgboost_early_stops_on_validation(nodes):
    # Equal validation scores keep validation AUPRC flat after the first round.
    nodes.loc[nodes["split"].eq("val"), COLUMNS] = 0.0
    params = PARAMS["xgboost"]
    result = train(nodes, "xgboost", COLUMNS, params, seed=42)
    model = result["model"]
    history = model.evals_result()["validation_0"]["aucpr"]

    assert model.best_iteration == 0
    assert len(history) == 1 + params["early_stopping_rounds"] < params["n_estimators"]

import json
import shutil
from concurrent.futures import ThreadPoolExecutor

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from finguard.api.live import DAY_ORIGIN, LiveStore, live_router
from finguard.ibm.columns import TX_FEATURES
from finguard.ibm.features import fit_amounts, transaction_features
from finguard.replay.history import HISTORY_FEATURES, history_features

WINDOWS = {"1h": 60, "24h": 1440, "72h": 4320}
COLUMNS = TX_FEATURES + HISTORY_FEATURES
WEIGHTS = np.random.default_rng(1).normal(scale=0.05, size=len(COLUMNS))


class LinearModel:
    """Every feature moves the score, so one wrong feature shows up."""

    def predict_proba(self, features):
        assert features.columns.tolist() == COLUMNS
        logit = np.tanh(features.to_numpy(dtype=np.float64) / 100) @ WEIGHTS
        score = 1 / (1 + np.exp(-logit))
        return np.column_stack([1 - score, score])


@pytest.fixture
def stream():
    """Six days of traffic between few accounts: repeats, self transfers, and shared minutes."""
    rng = np.random.default_rng(7)
    n = 250
    minute = np.sort(rng.choice(np.arange(0, 6 * 1440, 7), n))
    src, dst = rng.integers(0, 9, n), rng.integers(0, 9, n)
    return pd.DataFrame({
        "tx_id": np.arange(n),
        "timestamp": pd.Timestamp(DAY_ORIGIN) + pd.to_timedelta(minute, unit="min"),
        "from_bank": src % 3,
        "from_account": [f"A{i}" for i in src],
        "to_bank": dst % 3,
        "to_account": [f"A{i}" for i in dst],
        "amount_paid": rng.lognormal(5, 2, n).round(2),
        "payment_currency": rng.choice(["US Dollar", "Euro"], n),
        "receiving_currency": rng.choice(["US Dollar", "Yen"], n),
        "payment_format": rng.choice(["ACH", "Wire"], n),
        "minute": minute,
        "src": src,
        "dst": dst,
        "split": np.where(minute < 4 * 1440, "train", "score"),
    })


@pytest.fixture
def directory(tmp_path, stream):
    joblib.dump({"model": LinearModel(), "columns": COLUMNS, "threshold": 0.5}, tmp_path / "model.joblib")
    metadata = {"model": "minute", "windows": WINDOWS, "amounts": fit_amounts(stream)}
    (tmp_path / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return tmp_path


def _client(directory):
    app = FastAPI()
    app.include_router(live_router(LiveStore(directory)))
    return TestClient(app)


def _bodies(stream):
    raw = stream.drop(columns=["minute", "src", "dst", "split"])
    return [json.loads(row) for row in raw.to_json(orient="records", lines=True, date_format="iso").splitlines()]


def test_one_by_one_matches_the_training_code_across_a_restart(directory, stream):
    own = transaction_features(stream)
    minute = stream["minute"].to_numpy()
    history = history_features(
        minute, stream["src"].to_numpy(), stream["dst"].to_numpy(), own["amount_z"].to_numpy(), minute, WINDOWS
    )
    expected = LinearModel().predict_proba(pd.concat([own, history], axis=1))[:, 1]

    scores, half = [], len(stream) // 2
    for part in (_bodies(stream)[:half], _bodies(stream)[half:]):
        client = _client(directory)  # The second client is a new process as far as the store can tell.
        for body in part:
            response = client.post("/v2/transactions", json=body)
            assert response.status_code == 201, response.text
            scores.append(response.json()["score"])
    np.testing.assert_allclose(scores, expected, atol=1e-6, rtol=0)

    day = 5
    ranked = stream.assign(score=scores).loc[lambda rows: rows["minute"] // 1440 + 1 == day]
    ranked = ranked.sort_values(["score", "tx_id"], ascending=[False, True])
    queue = _client(directory).get("/v2/queue", params={"day": day, "k": 10}).json()
    assert queue["received"] == len(ranked)
    assert [item["tx_id"] for item in queue["items"]] == ranked["tx_id"].head(10).tolist()
    assert [item["rank"] for item in queue["items"]] == list(range(1, 11))


def test_sending_again_returns_the_first_score_and_changes_nothing(directory, stream):
    client = _client(directory)
    bodies = _bodies(stream)[:40]
    first = [client.post("/v2/transactions", json=body).json() for body in bodies]
    # The score was given before later transactions arrived, so it must not be computed again.
    again = client.post("/v2/transactions", json=bodies[5])
    assert (again.status_code, again.json()) == (200, first[5])
    changed = client.post("/v2/transactions", json={**bodies[5], "amount_paid": 1.0})
    assert changed.status_code == 409 and "already received" in changed.json()["detail"]
    days = {item["day"] for item in first}
    assert sum(client.get("/v2/queue", params={"day": day}).json()["received"] for day in days) == 40


def test_parallel_copies_of_one_transaction_are_stored_once(directory, stream):
    client = _client(directory)
    body = _bodies(stream)[0]
    with ThreadPoolExecutor(8) as pool:
        codes = list(pool.map(lambda _: client.post("/v2/transactions", json=body).status_code, range(8)))
    assert sorted(codes) == [200] * 7 + [201]


def test_history_gives_context_but_never_enters_the_queue(directory, stream):
    own = transaction_features(stream)
    past = stream.assign(
        amount_z=own["amount_z"].astype("float64"),
        src=stream["from_bank"].astype(str) + ":" + stream["from_account"],
        dst=stream["to_bank"].astype(str) + ":" + stream["to_account"],
    )
    fresh = shutil.copytree(directory, directory / "fresh")
    replayed = _client(directory)
    expected = [replayed.post("/v2/transactions", json=body).json()["score"] for body in _bodies(stream)][-1]

    store = LiveStore(fresh)
    store.add_history(past.iloc[:-1])
    app = FastAPI()
    app.include_router(live_router(store))
    client = TestClient(app)
    result = client.post("/v2/transactions", json=_bodies(stream)[-1]).json()
    assert result["score"] == pytest.approx(expected, abs=1e-9)
    assert client.get("/v2/queue", params={"day": result["day"]}).json()["received"] == 1


@pytest.mark.parametrize("change", [
    {"amount_paid": -1}, {"payment_currency": "Dong"}, {"payment_format": "Gold"},
    {"from_account": ""}, {"timestamp": "2022-09-01T09:00:00Z"}, {"tx_id": "1"},
])
def test_bad_transactions_are_rejected(directory, stream, change):
    response = _client(directory).post("/v2/transactions", json={**_bodies(stream)[0], **change})
    assert response.status_code == 422

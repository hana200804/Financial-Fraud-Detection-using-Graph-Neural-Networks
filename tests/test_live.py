import json
import shutil
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from finguard.api.live import DAY_ORIGIN, LiveStore, live_router
from finguard.ibm.columns import TX_FEATURES
from finguard.ibm.features import fit_amounts, transaction_features
from finguard.models import baselines
from finguard.replay.history import HISTORY_FEATURES, history_features
from scripts.build_live import set_aside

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
    {"tx_id": 2**63},
    {"tx_id": -1},
    {"timestamp": "2022-08-31T23:59:00"},
    {"amount_paid": -1}, {"payment_currency": "Dong"}, {"payment_format": "Gold"},
    {"from_account": ""}, {"timestamp": "2022-09-01T09:00:00Z"}, {"tx_id": "1"},
])
def test_bad_transactions_are_rejected(directory, stream, change):
    response = _client(directory).post("/v2/transactions", json={**_bodies(stream)[0], **change})
    assert response.status_code == 422


class FakeBooster:
    """Mimics XGBoost Booster.predict(..., pred_contribs=True) without loading xgboost.dll."""

    def __init__(self, weights):
        self.weights = np.asarray(weights, dtype=np.float64)
        self.seen_frames = []

    def predict(self, matrix, pred_contribs=False, iteration_range=(0, 0)):
        assert pred_contribs is True
        frame = matrix.data if hasattr(matrix, "data") else matrix
        self.seen_frames.append(frame.copy())
        values = frame.to_numpy(dtype=np.float64)
        contribs = values * self.weights
        # Final column is a large constant bias that must be dropped.
        bias = np.full((len(values), 1), 999.0, dtype=np.float64)
        return np.hstack([contribs, bias])


class FakeXGBModel(LinearModel):
    def __init__(self, contrib_weights):
        self._booster = FakeBooster(contrib_weights)

    def get_booster(self):
        return self._booster


def _make_tx(tx_id, minute, from_bank=0, from_account="A1", to_bank=1, to_account="B1", amount_paid=250.0):
    ts = (DAY_ORIGIN + timedelta(minutes=minute)).isoformat()
    return {
        "tx_id": tx_id,
        "timestamp": ts,
        "from_bank": from_bank,
        "from_account": from_account,
        "to_bank": to_bank,
        "to_account": to_account,
        "amount_paid": amount_paid,
        "payment_currency": "US Dollar",
        "receiving_currency": "US Dollar",
        "payment_format": "Wire",
    }


def test_decisions_persist_across_reopen_and_queue_uses_latest(directory, stream):
    client = _client(directory)
    bodies = _bodies(stream)[:15]
    for body in bodies:
        assert client.post("/v2/transactions", json=body).status_code == 201

    target = bodies[3]
    tx_id = target["tx_id"]
    day = int((datetime.fromisoformat(target["timestamp"]) - DAY_ORIGIN).total_seconds() // 60) // 1440 + 1

    before = client.get("/v2/queue", params={"day": day, "k": 50}).json()
    target_row = next(item for item in before["items"] if item["tx_id"] == tx_id)
    assert target_row["decision"] is None

    first = client.post(
        f"/v2/transactions/{tx_id}/decisions",
        json={"decision": "needs_more", "note": "Cần đối chiếu sao kê"},
    )
    assert first.status_code == 201
    first_data = first.json()
    assert first_data["decision"] == "needs_more"
    assert first_data["note"] == "Cần đối chiếu sao kê"
    assert first_data["created_at"].endswith("Z")

    second = client.post(
        f"/v2/transactions/{tx_id}/decisions",
        json={"decision": "suspicious", "note": ""},
    )
    assert second.status_code == 201
    second_data = second.json()
    assert second_data["id"] > first_data["id"]

    # Reopen the SQLite store from disk to verify persistence across restarts.
    reopened = _client(directory)
    queue = reopened.get("/v2/queue", params={"day": day, "k": 50}).json()
    row_after = next(item for item in queue["items"] if item["tx_id"] == tx_id)
    assert row_after["decision"] == "suspicious"

    detail = reopened.get(f"/v2/transactions/{tx_id}").json()
    assert detail["tx_id"] == tx_id
    assert detail["day"] == day
    assert detail["rank"] == row_after["rank"]
    assert detail["score"] == pytest.approx(row_after["score"])
    assert detail["reasons"] == []  # LinearModel has no get_booster
    assert len(detail["decisions"]) == 2
    assert [d["decision"] for d in detail["decisions"]] == ["suspicious", "needs_more"]
    assert [d["note"] for d in detail["decisions"]] == ["", "Cần đối chiếu sao kê"]
    assert "label" not in detail
    assert "is_laundering" not in detail


def test_related_excludes_same_minute_and_future_and_caps_at_30(directory):
    store = LiveStore(directory)
    target_minute = 5 * 1440 + 600  # Day 6, 10:00

    # Add two history-only transactions (no score) on account 0:H0: one at -72h (included), one at -72h-1m (excluded).
    history_df = pd.DataFrame([
        {"tx_id": 10, "minute": target_minute - 4320, "src": "0:H0", "dst": "2:H1", "amount_z": 0.5},
        {"tx_id": 11, "minute": target_minute - 4321, "src": "0:H0", "dst": "2:H2", "amount_z": 0.5},
    ])
    store.add_history(history_df)
    app = FastAPI()
    app.include_router(live_router(store))
    client = TestClient(app)

    # Insert 35 prior scored transactions involving A1 or B1 inside (target_minute - 4320, target_minute).
    for idx in range(35):
        m = target_minute - 100 + idx
        if idx % 2 == 0:
            tx = _make_tx(100 + idx, m, from_bank=0, from_account="A1", to_bank=2, to_account=f"P{idx}")
        else:
            tx = _make_tx(100 + idx, m, from_bank=2, from_account=f"Q{idx}", to_bank=1, to_account="B1")
        assert client.post("/v2/transactions", json=tx).status_code == 201

    # Unrelated accounts inside 72h must not appear.
    assert client.post(
        "/v2/transactions",
        json=_make_tx(500, target_minute - 5, from_bank=2, from_account="X1", to_bank=2, to_account="Y1"),
    ).status_code == 201

    # Target transaction itself.
    assert client.post(
        "/v2/transactions",
        json=_make_tx(600, target_minute, from_bank=0, from_account="A1", to_bank=1, to_account="B1"),
    ).status_code == 201

    # Same-minute and future transactions sharing accounts must NEVER appear in related.
    assert client.post(
        "/v2/transactions",
        json=_make_tx(601, target_minute, from_bank=0, from_account="A1", to_bank=2, to_account="SAME"),
    ).status_code == 201
    assert client.post(
        "/v2/transactions",
        json=_make_tx(602, target_minute + 1, from_bank=1, from_account="B1", to_bank=2, to_account="FUT"),
    ).status_code == 201

    detail = client.get("/v2/transactions/600").json()
    related = detail["related"]
    assert len(related) == 30
    related_ids = [item["tx_id"] for item in related]
    assert 600 not in related_ids
    assert 601 not in related_ids
    assert 602 not in related_ids
    assert 500 not in related_ids
    assert 11 not in related_ids
    # Most recent 30 of tx_ids 100..134 are 134 down to 105.
    assert related_ids == list(range(134, 104, -1))
    assert all(item["score"] is not None for item in related)

    # Check exact 72h window boundary (-4320 included, -4321 excluded) and score=None for history-only row.
    assert client.post(
        "/v2/transactions",
        json=_make_tx(700, target_minute, from_bank=0, from_account="H0", to_bank=2, to_account="Z1"),
    ).status_code == 201
    hist_detail = client.get("/v2/transactions/700").json()
    assert len(hist_detail["related"]) == 1
    assert hist_detail["related"][0]["tx_id"] == 10
    assert hist_detail["related"][0]["score"] is None
    assert hist_detail["related"][0]["src"] == "0:H0"
    assert hist_detail["related"][0]["dst"] == "2:H1"


def test_reasons_use_stored_features_even_after_late_earlier_transaction(tmp_path, stream, monkeypatch):
    weights = np.zeros(len(COLUMNS), dtype=np.float64)
    col_idx = {name: i for i, name in enumerate(COLUMNS)}
    # Make specific features contribute positively and negatively.
    weights[col_idx["src_out_tx_24h"]] = 2.0
    weights[col_idx["src_out_tx_72h"]] = 1.5
    weights[col_idx["same_currency"]] = 1.2
    weights[col_idx["hour"]] = 0.8
    weights[col_idx["format_6"]] = 0.7  # Wire
    weights[col_idx["paid_currency_12"]] = 0.5  # US Dollar
    weights[col_idx["received_currency_12"]] = -3.0  # Negative: must not be in top reasons

    fake_model = FakeXGBModel(weights)
    joblib.dump({"model": fake_model, "columns": COLUMNS, "threshold": 0.5}, tmp_path / "model.joblib")
    metadata = {"model": "minute", "windows": WINDOWS, "amounts": fit_amounts(stream)}
    (tmp_path / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    # Stub xgboost inside sys.modules so DMatrix is exercised without loading xgboost.dll on Windows.
    class FakeDMatrix:
        def __init__(self, data):
            self.data = data

    monkeypatch.setitem(sys.modules, "xgboost", SimpleNamespace(DMatrix=FakeDMatrix))

    client = _client(tmp_path)
    t_minute = 5 * 1440 + 720  # Day 6, 12:00
    # One prior transaction at t - 60 min so src_out_tx_24h == 1 at scoring time.
    assert client.post(
        "/v2/transactions",
        json=_make_tx(1001, t_minute - 60, from_bank=0, from_account="A1", to_bank=2, to_account="P1"),
    ).status_code == 201
    assert client.post(
        "/v2/transactions",
        json=_make_tx(1002, t_minute, from_bank=0, from_account="A1", to_bank=1, to_account="B1"),
    ).status_code == 201

    # Late-arriving transactions with EARLIER timestamps would change history if recomputed!
    for late_id in range(2000, 2005):
        assert client.post(
            "/v2/transactions",
            json=_make_tx(late_id, t_minute - 30, from_bank=0, from_account="A1", to_bank=2, to_account=f"L{late_id}"),
        ).status_code == 201

    detail = client.get("/v2/transactions/1002").json()
    reasons = detail["reasons"]
    assert 1 <= len(reasons) <= 5
    # Sorted descending by contribution and strictly positive (no negative contribution or bias).
    contribs = [r["contribution"] for r in reasons]
    assert contribs == sorted(contribs, reverse=True)
    assert all(c > 0 for c in contribs)
    assert all(r["feature"] != "received_currency_12" for r in reasons)

    # Stored feature value at scoring time must still be 1.0 (NOT 6.0 from late arrivals).
    by_feature = {r["feature"]: r for r in reasons}
    assert by_feature["src_out_tx_24h"]["value"] == pytest.approx(1.0)
    assert by_feature["src_out_tx_24h"]["contribution"] == pytest.approx(2.0)


def test_reasons_add_up_to_the_score_of_an_early_stopped_model(tmp_path):
    rng = np.random.default_rng(0)
    nodes = pd.DataFrame(rng.normal(size=(400, 3)), columns=["a", "b", "c"])
    nodes["label"] = (nodes["a"] + rng.normal(size=400) > 0).astype(int)
    nodes["split"] = np.where(np.arange(400) < 300, "train", "val")
    params = {"n_estimators": 200, "learning_rate": 0.5, "max_depth": 4, "eval_metric": "aucpr",
              "early_stopping_rounds": 10}
    artifact = baselines.train(nodes, "xgboost", ["a", "b", "c"], params, seed=0)
    model = artifact["model"]
    assert model.best_iteration + 1 < model.get_booster().num_boosted_rounds()
    baselines.save_model(artifact, tmp_path / "model.joblib")
    (tmp_path / "metadata.json").write_text(json.dumps({"windows": WINDOWS}), encoding="utf-8")
    store = LiveStore(tmp_path)

    # Rows where every feature pushes the score up, so no contribution is left out of the reasons.
    checked = 0
    for _, row in nodes[["a", "b", "c"]].astype("float32").iterrows():
        frame = row.to_frame().T
        reasons = store._reasons(frame)
        if len(reasons) == 3:
            import xgboost

            best = model.get_booster()[: model.best_iteration + 1]
            bias = best.predict(xgboost.DMatrix(frame), pred_contribs=True)[0, -1]
            logit = bias + sum(reason["contribution"] for reason in reasons)
            assert 1 / (1 + np.exp(-logit)) == pytest.approx(model.predict_proba(frame)[0, 1], abs=1e-5)
            checked += 1
    assert checked


def test_rebuilding_keeps_the_old_decisions(directory, stream):
    store = LiveStore(directory)
    app = FastAPI()
    app.include_router(live_router(store))
    client = TestClient(app)
    body = _bodies(stream)[0]
    client.post("/v2/transactions", json=body)
    client.post(f"/v2/transactions/{body['tx_id']}/decisions", json={"decision": "suspicious", "note": "x"})
    store.db.close()  # Windows does not rename an open file

    set_aside(directory / "events.sqlite")
    assert LiveStore(directory).db.execute("SELECT COUNT(*) FROM decisions").fetchone() == (0,)
    backup, = directory.glob("events-*.sqlite")
    with sqlite3.connect(backup) as old:
        assert old.execute("SELECT tx_id, decision, note FROM decisions").fetchall() == [
            (body["tx_id"], "suspicious", "x")]
    old.close()
    set_aside(directory / "missing.sqlite")


def test_history_only_and_missing_transactions_return_404_and_bad_decisions_422(directory):
    store = LiveStore(directory)
    store.add_history(pd.DataFrame([
        {"tx_id": 9001, "minute": 100, "src": "0:A1", "dst": "1:B1", "amount_z": 0.0},
    ]))
    app = FastAPI()
    app.include_router(live_router(store))
    client = TestClient(app)

    # Unknown tx_id -> 404 on GET and POST decision.
    assert client.get("/v2/transactions/999999").status_code == 404
    assert client.post(
        "/v2/transactions/999999/decisions",
        json={"decision": "cleared", "note": ""},
    ).status_code == 404

    # History-only (unscored) tx_id -> 404 on GET and POST decision.
    assert client.get("/v2/transactions/9001").status_code == 404
    assert client.post(
        "/v2/transactions/9001/decisions",
        json={"decision": "cleared", "note": ""},
    ).status_code == 404

    # Add a valid scored transaction, then test 422 validation errors on decision payload.
    assert client.post("/v2/transactions", json=_make_tx(9002, 200)).status_code == 201
    for bad_payload in [
        {"decision": "fraud", "note": ""},
        {"note": "missing decision"},
        {"decision": "suspicious", "note": "x" * 501},
    ]:
        res = client.post("/v2/transactions/9002/decisions", json=bad_payload)
        assert res.status_code == 422


def test_numbers_beyond_sqlite_are_rejected_in_urls(directory):
    client = _client(directory)
    assert client.get(f"/v2/transactions/{2**63}").status_code == 422
    assert client.post(f"/v2/transactions/{2**63}/decisions", json={"decision": "cleared"}).status_code == 422
    assert client.get("/v2/queue", params={"day": 10**18}).status_code == 422
    largest_day = (2**63 - 1) // 1440
    assert client.get("/v2/queue", params={"day": largest_day}).json()["items"] == []
    assert client.get("/openapi.json").status_code == 200

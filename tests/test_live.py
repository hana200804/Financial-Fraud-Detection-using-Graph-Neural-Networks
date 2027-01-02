import json
import shutil
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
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
    assert client.get("/v2/queue", params={"day": 1, "per_account": 0}).status_code == 422
    assert client.get("/v2/queue", params={"day": 1, "per_account": -1}).status_code == 422
    assert client.get("/v2/queue", params={"day": 1, "per_account": 2**63}).status_code == 422
    largest_day = (2**63 - 1) // 1440
    assert client.get("/v2/queue", params={"day": largest_day}).json()["items"] == []
    spec = client.get("/openapi.json")
    assert spec.status_code == 200
    queue_op = spec.json()["paths"]["/v2/queue"]["get"]
    assert "rank" in queue_op["description"].lower()
    assert any(p["name"] == "per_account" for p in queue_op["parameters"])


def test_old_events_sqlite_upgrades_in_place_without_losing_rows(directory):
    old_db = directory / "events.sqlite"
    with sqlite3.connect(old_db) as conn:
        conn.executescript(
            """
            CREATE TABLE events (
                tx_id INTEGER PRIMARY KEY, minute INTEGER NOT NULL, src TEXT NOT NULL, dst TEXT NOT NULL,
                amount_z REAL NOT NULL, score REAL, body TEXT, features BLOB
            );
            CREATE INDEX events_src ON events (src, minute);
            CREATE INDEX events_dst ON events (dst, minute);
            CREATE INDEX events_queue ON events (minute) WHERE score IS NOT NULL;
            CREATE TABLE decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tx_id INTEGER NOT NULL,
                decision TEXT NOT NULL,
                note TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX decisions_tx ON decisions (tx_id, id);
            """
        )
        t_min = 5 * 1440 + 600
        tx1 = _make_tx(101, t_min - 60, from_bank=0, from_account="A1", to_bank=1, to_account="B1")
        tx2 = _make_tx(102, t_min, from_bank=0, from_account="A1", to_bank=1, to_account="B1")
        zeros = np.zeros(len(COLUMNS), dtype=np.float32).tobytes()
        conn.execute(
            "INSERT INTO events (tx_id, minute, src, dst, amount_z) VALUES (?, ?, ?, ?, ?)",
            (90, t_min - 120, "0:A1", "2:H1", 0.1),
        )
        conn.execute(
            "INSERT INTO events (tx_id, minute, src, dst, amount_z, score, body, features)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (101, t_min - 60, "0:A1", "1:B1", 0.2, 0.4, json.dumps(tx1), zeros),
        )
        conn.execute(
            "INSERT INTO events (tx_id, minute, src, dst, amount_z, score, body, features)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (102, t_min, "0:A1", "1:B1", 0.3, 0.8, json.dumps(tx2), zeros),
        )
        conn.execute(
            "INSERT INTO decisions (tx_id, decision, note, created_at) VALUES (?, ?, ?, ?)",
            (102, "needs_more", "legacy note", "2026-01-01T00:00:00Z"),
        )
    conn.close()

    # Open twice to verify migration is idempotent and preserves every row.
    store = LiveStore(directory)
    store.db.close()
    client = _client(directory)

    with sqlite3.connect(old_db) as conn:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(events)").fetchall()}
        assert {"seq", "received_at", "model"}.issubset(cols)
        assert conn.execute("SELECT COUNT(*) FROM events").fetchone() == (3,)
        assert conn.execute("SELECT COUNT(*) FROM decisions").fetchone() == (1,)
    conn.close()

    detail = client.get("/v2/transactions/102").json()
    assert detail["received_at"] is None
    assert detail["model"] is None
    assert detail["decisions"][0]["note"] == "legacy note"
    by_rel = {item["tx_id"]: item for item in detail["related"]}
    assert by_rel[90]["seen_by_model"] is True
    assert by_rel[101]["seen_by_model"] is None

    # A transaction received after the upgrade with an earlier minute is marked late for legacy tx 102,
    # while a new transaction after the upgrade sees all legacy rows.
    t_min = 5 * 1440 + 600
    assert client.post(
        "/v2/transactions",
        json=_make_tx(50, t_min - 30, from_bank=0, from_account="A1", to_bank=2, to_account="LATE"),
    ).status_code == 201
    assert client.post(
        "/v2/transactions",
        json=_make_tx(200, t_min + 60, from_bank=0, from_account="A1", to_bank=2, to_account="NEW"),
    ).status_code == 201

    detail_102_after = client.get("/v2/transactions/102").json()
    by_rel_102 = {item["tx_id"]: item for item in detail_102_after["related"]}
    assert by_rel_102[50]["seen_by_model"] is False

    detail_200 = client.get("/v2/transactions/200").json()
    assert detail_200["received_at"].endswith("Z")
    assert detail_200["model"] == "minute"
    by_rel_200 = {item["tx_id"]: item for item in detail_200["related"]}
    assert by_rel_200[90]["seen_by_model"] is True
    assert by_rel_200[101]["seen_by_model"] is True
    assert by_rel_200[102]["seen_by_model"] is True
    assert by_rel_200[50]["seen_by_model"] is True


def test_late_arrivals_use_write_order_across_clock_skew_and_restart(directory, monkeypatch):
    import finguard.api.live as live_mod

    # Simulate a wall clock that ticks BACKWARD to prove seen_by_model uses DB write order, not clock.
    times = iter([
        datetime(2026, 6, 1, 12, 0, 10, tzinfo=timezone.utc),
        datetime(2026, 6, 1, 12, 0, 10, tzinfo=timezone.utc),  # exact same instant
        datetime(2026, 6, 1, 12, 0, 5, tzinfo=timezone.utc),   # clock jumps backward!
        datetime(2026, 6, 1, 12, 0, 1, tzinfo=timezone.utc),   # backward again after restart!
    ])

    class FakeDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return next(times)

    monkeypatch.setattr(live_mod, "datetime", FakeDateTime)

    store = LiveStore(directory)
    t_min = 5 * 1440 + 600
    # History row has high tx_id=9000 but must still count as present before every scored transaction.
    store.add_history(pd.DataFrame([
        {"tx_id": 9000, "minute": t_min - 180, "src": "0:A1", "dst": "2:HIST", "amount_z": 0.1},
    ]))
    app = FastAPI()
    app.include_router(live_router(store))
    client = TestClient(app)

    # Prior scored tx has HIGHER tx_id (5000) than target (3000) -> rowid/tx_id order != write order.
    assert client.post(
        "/v2/transactions",
        json=_make_tx(5000, t_min - 90, from_bank=0, from_account="A1", to_bank=2, to_account="EARLIER"),
    ).status_code == 201
    target_body = _make_tx(3000, t_min, from_bank=0, from_account="A1", to_bank=1, to_account="B1")
    target_res = client.post("/v2/transactions", json=target_body)
    assert target_res.status_code == 201
    score_before = target_res.json()["score"]

    # Late tx arrives AFTER target, with earlier minute AND LOWER tx_id (100) AND earlier wall clock!
    assert client.post(
        "/v2/transactions",
        json=_make_tx(100, t_min - 30, from_bank=0, from_account="A1", to_bank=2, to_account="LATE1"),
    ).status_code == 201

    detail = client.get("/v2/transactions/3000").json()
    assert detail["score"] == pytest.approx(score_before)
    assert detail["received_at"] == "2026-06-01T12:00:10Z"
    assert detail["model"] == "minute"
    seen_map = {item["tx_id"]: item["seen_by_model"] for item in detail["related"]}
    assert seen_map == {9000: True, 5000: True, 100: False}

    # Restart with a DIFFERENT running model in metadata.json, then receive another late tx (tx_id=50).
    store.db.close()
    meta_path = directory / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_path.write_text(json.dumps({**meta, "model": "minute_v2"}), encoding="utf-8")

    restarted = _client(directory)
    assert restarted.post(
        "/v2/transactions",
        json=_make_tx(50, t_min - 15, from_bank=0, from_account="A1", to_bank=2, to_account="LATE2"),
    ).status_code == 201

    detail_after = restarted.get("/v2/transactions/3000").json()
    assert detail_after["model"] == "minute"  # model at scoring time, NOT running "minute_v2"
    assert detail_after["received_at"] == "2026-06-01T12:00:10Z"
    seen_after = {item["tx_id"]: item["seen_by_model"] for item in detail_after["related"]}
    assert seen_after == {9000: True, 5000: True, 100: False, 50: False}

    # The post-restart transaction records the new model name, and sees everything before it.
    detail_50 = restarted.get("/v2/transactions/50").json()
    assert detail_50["model"] == "minute_v2"
    assert detail_50["received_at"] == "2026-06-01T12:00:01Z"

    # Resending target after model switch returns 200 with original model and keeps received_at unchanged.
    resent = restarted.post("/v2/transactions", json=target_body)
    assert resent.status_code == 200
    assert resent.json()["model"] == "minute"
    assert restarted.get("/v2/transactions/3000").json()["received_at"] == "2026-06-01T12:00:10Z"


def test_resending_same_transaction_keeps_received_at_unchanged(directory, monkeypatch):
    import finguard.api.live as live_mod

    current = [datetime(2026, 7, 1, 8, 0, 0, tzinfo=timezone.utc)]

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return current[0]

    monkeypatch.setattr(live_mod, "datetime", Clock)
    client = _client(directory)
    tx = _make_tx(4001, 5 * 1440 + 100)
    first = client.post("/v2/transactions", json=tx)
    assert first.status_code == 201
    first_detail = client.get("/v2/transactions/4001").json()
    assert first_detail["received_at"] == "2026-07-01T08:00:00Z"

    current[0] = datetime(2026, 7, 1, 9, 30, 0, tzinfo=timezone.utc)
    again = client.post("/v2/transactions", json=tx)
    assert again.status_code == 200
    assert again.json() == first.json()
    assert client.get("/v2/transactions/4001").json()["received_at"] == "2026-07-01T08:00:00Z"


def _loop_cap_queue(rows, k, per_account):
    """Reference loop implementation of daily per-account cap with score-order fill."""
    ordered = sorted(rows, key=lambda r: (-r["score"], r["tx_id"]))
    counts: dict[str, int] = {}
    selected: list[int] = []
    selected_set: set[int] = set()
    for idx, row in enumerate(ordered):
        if len(selected) >= k:
            break
        u, v = row["src"], row["dst"]
        if counts.get(u, 0) < per_account and counts.get(v, 0) < per_account:
            selected.append(idx)
            selected_set.add(idx)
            counts[u] = counts.get(u, 0) + 1
            if v != u:
                counts[v] = counts.get(v, 0) + 1
    if len(selected) < min(k, len(ordered)):
        for idx in range(len(ordered)):
            if idx not in selected_set:
                selected.append(idx)
                if len(selected) >= min(k, len(ordered)):
                    break
    selected.sort()
    return [(ordered[idx]["tx_id"], idx + 1) for idx in selected]


def test_queue_per_account_matches_loop_keeps_day_rank_and_reads_only_selected_bodies(directory):
    store = LiveStore(directory)
    app = FastAPI()
    app.include_router(live_router(store))
    client = TestClient(app)

    day = 6
    base_min = (day - 1) * 1440 + 60
    # Construct diverse accounts: busy sender A1, shared receiver B1, self-transfer C1->C1, ties, fresh pairs.
    specs = [
        (1, 0, "A1", 1, "B1", 900.0),
        (2, 0, "A1", 1, "B2", 800.0),
        (3, 0, "A1", 1, "B3", 700.0),
        (4, 2, "D1", 1, "B1", 600.0),   # shares receiver B1 with tx 1
        (5, 3, "C1", 3, "C1", 500.0),   # self-transfer (counts once for 3:C1)
        (6, 3, "C1", 4, "E1", 400.0),   # shares 3:C1 with self-transfer
        (7, 5, "F1", 6, "G1", 300.0),
        (8, 7, "H1", 8, "I1", 200.0),
        (9, 0, "A1", 9, "J1", 100.0),
        (10, 10, "K1", 11, "L1", 50.0),
    ]
    rows = []
    for offset, (tx_id, fb, fa, tb, ta, amt) in enumerate(specs):
        body = _make_tx(
            tx_id, base_min + offset,
            from_bank=fb, from_account=fa, to_bank=tb, to_account=ta, amount_paid=amt,
        )
        res = client.post("/v2/transactions", json=body)
        assert res.status_code == 201
        rows.append({
            "tx_id": tx_id,
            "src": f"{fb}:{fa}",
            "dst": f"{tb}:{ta}",
            "score": res.json()["score"],
        })

    # Force an exact score tie between tx 7 and tx 8 to verify tie-breaking.
    with store.db:
        tied = store.db.execute("SELECT score FROM events WHERE tx_id = 7").fetchone()[0]
        store.db.execute("UPDATE events SET score = ? WHERE tx_id = 8", (tied,))
    for row in rows:
        if row["tx_id"] == 8:
            row["score"] = tied

    # Record a decision on one of the transactions to verify decisions are returned cleanly.
    assert client.post(
        "/v2/transactions/7/decisions", json={"decision": "suspicious", "note": "check"}
    ).status_code == 201

    # Without per_account: exact score order and 1..k ranks, unchanged from before.
    plain = client.get("/v2/queue", params={"day": day, "k": 5}).json()
    expected_plain = sorted(rows, key=lambda r: (-r["score"], r["tx_id"]))[:5]
    assert plain["received"] == len(rows)
    assert [item["tx_id"] for item in plain["items"]] == [r["tx_id"] for r in expected_plain]
    assert [item["rank"] for item in plain["items"]] == [1, 2, 3, 4, 5]

    # With per_account: matches reference loop for caps 1, 2, 3 and both partial & fill budgets.
    for per_account in (1, 2, 3):
        for k in (3, 5, 8, 10):
            res = client.get("/v2/queue", params={"day": day, "k": k, "per_account": per_account})
            assert res.status_code == 200
            data = res.json()
            assert data["received"] == len(rows)
            expected = _loop_cap_queue(rows, k, per_account)
            assert [(item["tx_id"], item["rank"]) for item in data["items"]] == expected
            # Every rank in queue must match GET /v2/transactions/{tx_id}["rank"].
            for item in data["items"]:
                assert item["rank"] == client.get(f"/v2/transactions/{item['tx_id']}").json()["rank"]
                if item["tx_id"] == 7:
                    assert item["decision"] == "suspicious"

    # Verify body is NOT queried for all rows — only for the selected tx_ids.
    traced_sql: list[str] = []
    store.db.set_trace_callback(traced_sql.append)
    try:
        capped = store.queue(day, k=3, per_account=1)
    finally:
        store.db.set_trace_callback(None)
    assert len(capped["items"]) == 3
    candidate_queries = [q for q in traced_sql if "FROM events WHERE score IS NOT NULL" in q]
    body_queries = [q for q in traced_sql if "body" in q]
    assert candidate_queries and all("body" not in q for q in candidate_queries)
    assert len(body_queries) == 1
    assert "WHERE e.tx_id IN (" in body_queries[0]
    assert body_queries[0].count(",") == 4  # 3 columns (tx_id, body, decision) + 2 commas in IN (?,?,?)

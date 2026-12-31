"""Score IBM transactions the moment they arrive and keep them in SQLite as history for the next ones."""

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Path as PathParam, Query, Response
from pydantic import BaseModel, Field, NaiveDatetime, StrictInt

from finguard.ibm.columns import CURRENCIES, PAYMENT_FORMATS
from finguard.ibm.features import transaction_features
from finguard.models.baselines import load_model
from finguard.replay.history import history_features

DAY_ORIGIN = datetime(2022, 9, 1)
MINUTES_PER_DAY = 1440
RELATED_WINDOW_MINUTES = 72 * 60
RELATED_LIMIT = 30
MAX_REASONS = 5
MAX_INTEGER = 2**63 - 1  # The largest integer SQLite can hold
Currency = Literal[tuple(CURRENCIES)]
PaymentFormat = Literal[tuple(PAYMENT_FORMATS)]
DecisionValue = Literal["suspicious", "cleared", "needs_more"]
TxId = Annotated[int, PathParam(ge=0, le=MAX_INTEGER)]
SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    tx_id INTEGER PRIMARY KEY, minute INTEGER NOT NULL, src TEXT NOT NULL, dst TEXT NOT NULL,
    amount_z REAL NOT NULL, score REAL, body TEXT, features BLOB
);
CREATE INDEX IF NOT EXISTS events_src ON events (src, minute);
CREATE INDEX IF NOT EXISTS events_dst ON events (dst, minute);
CREATE INDEX IF NOT EXISTS events_queue ON events (minute) WHERE score IS NOT NULL;
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tx_id INTEGER NOT NULL,
    decision TEXT NOT NULL,
    note TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS decisions_tx ON decisions (tx_id, id);
"""


class NewTransaction(BaseModel):
    tx_id: Annotated[StrictInt, Field(ge=0, le=MAX_INTEGER)]
    timestamp: Annotated[NaiveDatetime, Field(ge=DAY_ORIGIN)]  # Day 1, so every transaction has a queue
    from_bank: StrictInt
    from_account: Annotated[str, Field(min_length=1, max_length=64)]
    to_bank: StrictInt
    to_account: Annotated[str, Field(min_length=1, max_length=64)]
    amount_paid: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    payment_currency: Currency
    receiving_currency: Currency
    payment_format: PaymentFormat


class ScoredTransaction(BaseModel):
    tx_id: int
    day: int
    score: float
    model: str


class QueueItem(NewTransaction):
    rank: int
    score: float
    decision: DecisionValue | None = None


class Queue(BaseModel):
    day: int
    k: int
    received: int
    items: list[QueueItem]


class Reason(BaseModel):
    feature: str
    value: float
    contribution: float


class RelatedTransaction(BaseModel):
    tx_id: int
    timestamp: NaiveDatetime
    src: str
    dst: str
    score: float | None = None


class DecisionCreate(BaseModel):
    decision: DecisionValue
    note: Annotated[str, Field(max_length=500)] = ""


class DecisionRecord(BaseModel):
    id: int
    tx_id: int
    decision: DecisionValue
    note: str
    created_at: str


class TransactionDetail(NewTransaction):
    day: int
    score: float
    rank: int
    reasons: list[Reason]
    related: list[RelatedTransaction]
    decisions: list[DecisionRecord]


class LiveStore:
    """All state lives in SQLite, so a restart continues where the last commit stopped."""

    def __init__(self, directory: Path):
        self.metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        self.artifact = load_model(directory / "model.joblib")
        self.windows = self.metadata["windows"]
        self.lock = Lock()
        self.db = sqlite3.connect(directory / "events.sqlite", check_same_thread=False)
        self.db.executescript(SCHEMA)
        existing_cols = {row[1] for row in self.db.execute("PRAGMA table_info(events)").fetchall()}
        if "features" not in existing_cols:
            with self.db:
                self.db.execute("ALTER TABLE events ADD COLUMN features BLOB")

    def add_history(self, events: pd.DataFrame) -> None:
        """Load past transactions that give context but are not part of any queue."""
        rows = events[["tx_id", "minute", "src", "dst", "amount_z"]].itertuples(index=False, name=None)
        with self.lock, self.db:
            self.db.executemany(
                "INSERT INTO events (tx_id, minute, src, dst, amount_z) VALUES (?, ?, ?, ?, ?)", rows
            )

    def _features(self, tx: NewTransaction, minute: int, src: str, dst: str) -> pd.DataFrame:
        row = pd.DataFrame([{**tx.model_dump(), "src": src, "dst": dst}])
        own = transaction_features(row, self.metadata["amounts"])
        span = (minute - max(self.windows.values()), minute)
        past = self.db.execute(
            "SELECT minute, src, dst, amount_z FROM events WHERE src IN (?1, ?2) AND minute >= ?3 AND minute < ?4"
            " UNION ALL "
            "SELECT minute, src, dst, amount_z FROM events WHERE dst IN (?1, ?2) AND src NOT IN (?1, ?2)"
            " AND minute >= ?3 AND minute < ?4",
            (src, dst, *span),
        ).fetchall()
        minutes, sources, targets, amounts = zip(*past, (minute, src, dst, float(own["amount_z"].iloc[0])))
        codes = pd.factorize(np.array(sources + targets, dtype=object))[0]
        minutes = np.array(minutes, dtype=np.int64)
        # The training code computes the features, so both paths share one definition.
        history = history_features(
            minutes, codes[: len(minutes)], codes[len(minutes) :], np.array(amounts, dtype=np.float32),
            minutes, self.windows,
        )
        return pd.concat([own, history.iloc[[-1]].reset_index(drop=True)], axis=1)

    def _reasons(self, frame: pd.DataFrame) -> list[dict]:
        model = self.artifact["model"]
        get_booster = getattr(model, "get_booster", None)
        if not callable(get_booster):
            return []
        import xgboost

        # The last column is the constant bias term, not a feature.
        contribs = get_booster().predict(xgboost.DMatrix(frame), pred_contribs=True)[0, :-1]
        columns = self.artifact["columns"]
        values = frame.iloc[0].to_numpy(dtype=np.float64)
        positive = [
            {"feature": name, "value": float(val), "contribution": float(contrib)}
            for name, val, contrib in zip(columns, values, contribs, strict=True)
            if contrib > 0
        ]
        positive.sort(key=lambda item: (-item["contribution"], item["feature"]))
        return positive[:MAX_REASONS]

    def receive(self, tx: NewTransaction) -> tuple[bool, dict]:
        """Score and store one transaction. Returns whether it is new, and its result."""
        tx = tx.model_copy(update={"timestamp": tx.timestamp.replace(second=0, microsecond=0)})
        body = tx.model_dump_json()
        minute = int((tx.timestamp - DAY_ORIGIN).total_seconds() // 60)
        src, dst = f"{tx.from_bank}:{tx.from_account}", f"{tx.to_bank}:{tx.to_account}"
        result = {"tx_id": tx.tx_id, "day": minute // MINUTES_PER_DAY + 1, "model": self.metadata["model"]}
        with self.lock, self.db:
            known = self.db.execute("SELECT body, score FROM events WHERE tx_id = ?", (tx.tx_id,)).fetchone()
            if known:
                if known[0] != body:
                    raise ValueError(f"tx_id {tx.tx_id} was already received with other details")
                return False, {**result, "score": known[1]}
            features = self._features(tx, minute, src, dst)
            ordered = features[self.artifact["columns"]]
            score = float(self.artifact["model"].predict_proba(ordered)[0, 1])
            feature_blob = np.ascontiguousarray(ordered.iloc[0].to_numpy(dtype=np.float32)).tobytes()
            self.db.execute(
                "INSERT INTO events (tx_id, minute, src, dst, amount_z, score, body, features)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (tx.tx_id, minute, src, dst, float(features["amount_z"].iloc[0]), score, body, feature_blob),
            )
        return True, {**result, "score": score}

    def transaction(self, tx_id: int) -> dict:
        """Return a scored transaction with its day rank, reasons, related prior flow, and decisions."""
        with self.lock:
            row = self.db.execute(
                "SELECT minute, src, dst, score, body, features FROM events WHERE tx_id = ? AND score IS NOT NULL",
                (tx_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown scored tx_id: {tx_id}")
            minute, src, dst, score, body, feature_blob = row
            day = minute // MINUTES_PER_DAY + 1
            day_start = (day - 1) * MINUTES_PER_DAY
            rank = self.db.execute(
                "SELECT COUNT(*) + 1 FROM events"
                " WHERE score IS NOT NULL AND minute >= ? AND minute < ?"
                " AND (score > ? OR (score = ? AND tx_id < ?))",
                (day_start, day_start + MINUTES_PER_DAY, score, score, tx_id),
            ).fetchone()[0]
            related_rows = self.db.execute(
                "SELECT tx_id, minute, src, dst, score FROM events"
                " WHERE src IN (?1, ?2) AND minute >= ?3 AND minute < ?4"
                " UNION ALL "
                "SELECT tx_id, minute, src, dst, score FROM events"
                " WHERE dst IN (?1, ?2) AND src NOT IN (?1, ?2) AND minute >= ?3 AND minute < ?4"
                " ORDER BY minute DESC, tx_id DESC LIMIT ?5",
                (src, dst, minute - RELATED_WINDOW_MINUTES, minute, RELATED_LIMIT),
            ).fetchall()
            decision_rows = self.db.execute(
                "SELECT id, tx_id, decision, note, created_at FROM decisions WHERE tx_id = ? ORDER BY id DESC",
                (tx_id,),
            ).fetchall()
            tx_payload = json.loads(body)
            columns = list(self.artifact["columns"])
            if feature_blob is not None:
                values = np.frombuffer(feature_blob, dtype=np.float32)
                frame = pd.DataFrame([values], columns=columns)
            else:
                frame = self._features(NewTransaction.model_validate(tx_payload), minute, src, dst)[columns]

        reasons = self._reasons(frame)
        related = [
            {
                "tx_id": r_tx_id,
                "timestamp": DAY_ORIGIN + timedelta(minutes=r_min),
                "src": r_src,
                "dst": r_dst,
                "score": r_score,
            }
            for r_tx_id, r_min, r_src, r_dst, r_score in related_rows
        ]
        decisions = [
            {"id": d_id, "tx_id": d_tx_id, "decision": d_val, "note": d_note, "created_at": d_created}
            for d_id, d_tx_id, d_val, d_note, d_created in decision_rows
        ]
        return {
            **tx_payload,
            "day": day,
            "score": score,
            "rank": int(rank),
            "reasons": reasons,
            "related": related,
            "decisions": decisions,
        }

    def add_decision(self, tx_id: int, decision: DecisionValue, note: str = "") -> dict:
        """Append a new investigator decision without modifying or removing prior records."""
        created_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        with self.lock, self.db:
            exists = self.db.execute(
                "SELECT 1 FROM events WHERE tx_id = ? AND score IS NOT NULL",
                (tx_id,),
            ).fetchone()
            if exists is None:
                raise KeyError(f"Unknown scored tx_id: {tx_id}")
            cursor = self.db.execute(
                "INSERT INTO decisions (tx_id, decision, note, created_at) VALUES (?, ?, ?, ?)",
                (tx_id, decision, note, created_at),
            )
            decision_id = int(cursor.lastrowid)
        return {
            "id": decision_id,
            "tx_id": tx_id,
            "decision": decision,
            "note": note,
            "created_at": created_at,
        }

    def queue(self, day: int, k: int) -> dict:
        start = (day - 1) * MINUTES_PER_DAY
        scored = "FROM events WHERE score IS NOT NULL AND minute >= ? AND minute < ?"
        span = (start, start + MINUTES_PER_DAY)
        with self.lock:
            received = self.db.execute(f"SELECT COUNT(*) {scored}", span).fetchone()[0]
            rows = self.db.execute(
                "SELECT e.body, e.score, ("
                "  SELECT d.decision FROM decisions d WHERE d.tx_id = e.tx_id ORDER BY d.id DESC LIMIT 1"
                ") AS decision "
                "FROM events e WHERE e.score IS NOT NULL AND e.minute >= ? AND e.minute < ? "
                "ORDER BY e.score DESC, e.tx_id LIMIT ?",
                (*span, k),
            ).fetchall()
        items = [
            {**json.loads(body), "score": score, "rank": rank, "decision": decision}
            for rank, (body, score, decision) in enumerate(rows, start=1)
        ]
        return {"day": day, "k": k, "received": received, "items": items}


def live_router(store: LiveStore) -> APIRouter:
    router = APIRouter(prefix="/v2", tags=["live"])

    @router.post(
        "/transactions", response_model=ScoredTransaction, status_code=201,
        responses={200: {"description": "Same transaction received again"},
                   409: {"description": "tx_id already used by another transaction"}},
    )
    def receive(body: NewTransaction, response: Response):
        try:
            created, result = store.receive(body)
        except ValueError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        if not created:
            response.status_code = 200
        return result

    @router.get(
        "/transactions/{tx_id}",
        response_model=TransactionDetail,
        responses={404: {"description": "Transaction not found or not scored"}},
    )
    def transaction(tx_id: TxId):
        try:
            return store.transaction(tx_id)
        except KeyError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error

    @router.post(
        "/transactions/{tx_id}/decisions",
        response_model=DecisionRecord,
        status_code=201,
        responses={404: {"description": "Transaction not found or not scored"}},
    )
    def decide(tx_id: TxId, body: DecisionCreate):
        try:
            return store.add_decision(tx_id, body.decision, body.note)
        except KeyError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error

    @router.get("/queue", response_model=Queue)
    def queue(
        day: Annotated[int, Query(ge=1, le=MAX_INTEGER // MINUTES_PER_DAY)],
        k: Annotated[int, Query(ge=1, le=500)] = 100,
    ):
        return store.queue(day, k)

    return router

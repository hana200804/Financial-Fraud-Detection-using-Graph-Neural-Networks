"""Score IBM transactions the moment they arrive and keep them in SQLite as history for the next ones."""

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query, Response
from pydantic import BaseModel, Field, NaiveDatetime, StrictInt

from finguard.ibm.columns import CURRENCIES, PAYMENT_FORMATS
from finguard.ibm.features import transaction_features
from finguard.models.baselines import load_model
from finguard.replay.history import history_features

DAY_ORIGIN = datetime(2022, 9, 1)
MINUTES_PER_DAY = 1440
Currency = Literal[tuple(CURRENCIES)]
PaymentFormat = Literal[tuple(PAYMENT_FORMATS)]
SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    tx_id INTEGER PRIMARY KEY, minute INTEGER NOT NULL, src TEXT NOT NULL, dst TEXT NOT NULL,
    amount_z REAL NOT NULL, score REAL, body TEXT
);
CREATE INDEX IF NOT EXISTS events_src ON events (src, minute);
CREATE INDEX IF NOT EXISTS events_dst ON events (dst, minute);
CREATE INDEX IF NOT EXISTS events_queue ON events (minute) WHERE score IS NOT NULL;
"""


class NewTransaction(BaseModel):
    tx_id: StrictInt
    timestamp: NaiveDatetime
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


class Queue(BaseModel):
    day: int
    k: int
    received: int
    items: list[QueueItem]


class LiveStore:
    """All state is the events table, so a restart continues where the last commit stopped."""

    def __init__(self, directory: Path):
        self.metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        self.artifact = load_model(directory / "model.joblib")
        self.windows = self.metadata["windows"]
        self.lock = Lock()
        self.db = sqlite3.connect(directory / "events.sqlite", check_same_thread=False)
        self.db.executescript(SCHEMA)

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
            score = float(self.artifact["model"].predict_proba(features[self.artifact["columns"]])[0, 1])
            self.db.execute(
                "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?)",
                (tx.tx_id, minute, src, dst, float(features["amount_z"].iloc[0]), score, body),
            )
        return True, {**result, "score": score}

    def queue(self, day: int, k: int) -> dict:
        start = (day - 1) * MINUTES_PER_DAY
        scored = "FROM events WHERE score IS NOT NULL AND minute >= ? AND minute < ?"
        span = (start, start + MINUTES_PER_DAY)
        with self.lock:
            received = self.db.execute(f"SELECT COUNT(*) {scored}", span).fetchone()[0]
            rows = self.db.execute(
                f"SELECT body, score {scored} ORDER BY score DESC, tx_id LIMIT ?", (*span, k)
            ).fetchall()
        items = [
            {**json.loads(body), "score": score, "rank": rank}
            for rank, (body, score) in enumerate(rows, start=1)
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

    @router.get("/queue", response_model=Queue)
    def queue(day: Annotated[int, Query(ge=1)], k: Annotated[int, Query(ge=1, le=500)] = 100):
        return store.queue(day, k)

    return router

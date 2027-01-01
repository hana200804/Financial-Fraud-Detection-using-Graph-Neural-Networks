import os
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StrictInt, field_validator

from finguard.api.store import Store

Label = Literal["illicit", "licit", "unknown"]
Limit = Annotated[int, Query(ge=1, le=500)]


class Health(BaseModel):
    status: Literal["ok"]
    model: str


class Metadata(BaseModel):
    run: str
    seed: int
    suite: Literal["baseline", "neural", "hybrid"]
    threshold: float
    created_at: str
    git_commit: str


class RunSummary(BaseModel):
    run: str
    val_average_precision: float | None
    test_average_precision: float | None
    test_f1: float | None
    selected: bool


class Models(BaseModel):
    selected: Metadata
    runs: list[RunSummary]


class Transaction(BaseModel):
    tx_id: int
    time_step: int
    label: Label
    in_degree: int
    out_degree: int


class Prediction(BaseModel):
    tx_id: int
    score: float
    alert: bool


class Risk(Prediction):
    threshold: float
    model: str


class GraphNode(Prediction):
    label: Label
    distance: int


class Edge(BaseModel):
    src: int
    dst: int


class Graph(BaseModel):
    center: int
    nodes: list[GraphNode]
    edges: list[Edge]
    truncated: bool


class LabelCounts(BaseModel):
    illicit: int
    licit: int
    unknown: int


class Snapshot(BaseModel):
    time_step: int
    transactions: int
    edges: int
    alerts: int
    labels: LabelCounts


class Alert(BaseModel):
    tx_id: int
    score: float
    label: Label


class SnapshotAlerts(BaseModel):
    time_step: int
    total: int
    items: list[Alert]


class Metric(BaseModel):
    mean: float | None
    std: float | None


class EvaluationRun(BaseModel):
    run: str
    val: dict[str, Metric]
    test: dict[str, Metric]


class Comparison(BaseModel):
    name: str
    a: str
    b: str
    period: str
    metric: str
    difference: float | None
    low: float | None
    high: float | None


class Evaluation(BaseModel):
    runs: list[EvaluationRun]
    comparisons: list[Comparison]


class DriftStep(BaseModel):
    time_step: int
    transactions: int
    illicit: int
    average_precision: float | None
    f1: float | None
    psi_local: float | None
    psi_aggregated: float | None


class Drift(BaseModel):
    drift_step: int
    steps: list[DriftStep]


class PredictRequest(BaseModel):
    tx_ids: list[StrictInt] = Field(min_length=1, max_length=100, json_schema_extra={"uniqueItems": True})

    @field_validator("tx_ids")
    @classmethod
    def unique_ids(cls, tx_ids: list[int]) -> list[int]:
        if len(set(tx_ids)) != len(tx_ids):
            raise ValueError("tx_ids must be unique")
        return tx_ids


class PredictResponse(BaseModel):
    model: str
    predictions: list[Prediction]
    latency_ms: float


class MissingTransactions(BaseModel):
    missing_tx_ids: list[int]


class NotFound(BaseModel):
    detail: str | MissingTransactions


NOT_FOUND = {404: {"model": NotFound, "description": "Requested transaction or time step not found"}}


def get_store(request: Request) -> Store:
    return request.app.state.store


ServingStore = Annotated[Store, Depends(get_store)]


def transaction_or_404(store: Store, tx_id: int) -> dict:
    if tx_id not in store.transactions:
        raise HTTPException(status_code=404, detail=f"Unknown tx_id: {tx_id}")
    return store.transactions[tx_id]


def snapshot_or_404(store: Store, step: int) -> dict:
    if step not in store.snapshots:
        raise HTTPException(status_code=404, detail=f"Unknown time step: {step}")
    return store.snapshots[step]


def create_app(serving_dir: Path, live_dir: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.store = Store(serving_dir)
        yield

    application = FastAPI(title="FinGuard", lifespan=lifespan)

    @application.exception_handler(RequestValidationError)
    def invalid_request(request: Request, error: RequestValidationError):
        # The default answer repeats the input, and NaN or broken Unicode cannot be written as JSON.
        detail = [{key: item[key] for key in ("type", "loc", "msg")} for item in error.errors()]
        return JSONResponse({"detail": detail}, status_code=422)

    @application.get("/health", response_model=Health)
    def health(store: ServingStore):
        return {"status": "ok", "model": store.model}

    @application.get("/models", response_model=Models)
    def models(store: ServingStore):
        return {
            "selected": store.metadata,
            "runs": [
                {
                    "run": run["run"],
                    "val_average_precision": run["val"]["average_precision"]["mean"],
                    "test_average_precision": run["test"]["average_precision"]["mean"],
                    "test_f1": run["test"]["f1"]["mean"],
                    "selected": run["run"] == store.model,
                }
                for run in store.evaluation["runs"]
            ],
        }

    @application.get("/transactions/{tx_id}", response_model=Transaction, responses=NOT_FOUND)
    def transaction(tx_id: int, store: ServingStore):
        return transaction_or_404(store, tx_id)

    @application.get("/transactions/{tx_id}/risk", response_model=Risk, responses=NOT_FOUND)
    def risk(tx_id: int, store: ServingStore):
        return {**transaction_or_404(store, tx_id), "threshold": store.threshold, "model": store.model}

    @application.get("/transactions/{tx_id}/graph", response_model=Graph, responses=NOT_FOUND)
    def graph(
        tx_id: int, store: ServingStore, hops: Annotated[int, Query(ge=1, le=3)] = 1, limit: Limit = 100
    ):
        transaction_or_404(store, tx_id)
        return store.graph(tx_id, hops, limit)

    @application.get("/snapshots/{step}", response_model=Snapshot, responses=NOT_FOUND)
    def snapshot(step: int, store: ServingStore):
        return snapshot_or_404(store, step)

    @application.get("/snapshots/{step}/alerts", response_model=SnapshotAlerts, responses=NOT_FOUND)
    def alerts(
        step: int, store: ServingStore, limit: Limit = 50, offset: Annotated[int, Query(ge=0)] = 0
    ):
        snapshot_or_404(store, step)
        items = store.alerts[step]
        return {"time_step": step, "total": len(items), "items": items[offset : offset + limit]}

    @application.get("/evaluation", response_model=Evaluation)
    def evaluation(store: ServingStore):
        return store.evaluation

    @application.get("/drift", response_model=Drift)
    def drift(store: ServingStore):
        return store.drift

    @application.post("/predict", response_model=PredictResponse, responses=NOT_FOUND)
    def predict(body: PredictRequest, store: ServingStore):
        missing = [tx_id for tx_id in body.tx_ids if tx_id not in store.transactions]
        if missing:
            raise HTTPException(status_code=404, detail={"missing_tx_ids": missing})
        start = perf_counter()
        predictions = store.predict(body.tx_ids)
        return {
            "model": store.model,
            "predictions": predictions,
            "latency_ms": (perf_counter() - start) * 1000,
        }

    if live_dir is not None:
        from finguard.api.live import LiveStore, live_router

        application.include_router(live_router(LiveStore(live_dir)))
    return application


_live_dir = os.environ.get("FINGUARD_LIVE_DIR")
app = create_app(
    Path(os.environ.get("FINGUARD_SERVING_DIR", "data/serving")), Path(_live_dir) if _live_dir else None
)

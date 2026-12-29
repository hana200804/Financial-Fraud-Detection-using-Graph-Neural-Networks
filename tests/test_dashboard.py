from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import httpx
import plotly.graph_objects as go
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
DASHBOARD_DIR = ROOT / "dashboard"
APP_PATH = DASHBOARD_DIR / "app.py"

if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

import charts  # noqa: E402
import client  # noqa: E402


class FakeFinGuardClient:
    """In-memory API client matching the week 6 API contract."""

    base_url = "http://fake-api:8000"

    def __init__(self) -> None:
        self._snapshots: dict[int, dict[str, Any]] = {
            35: {
                "time_step": 35,
                "transactions": 1200,
                "edges": 1450,
                "alerts": 3,
                "labels": {"illicit": 80, "licit": 900, "unknown": 220},
            },
            36: {
                "time_step": 36,
                "transactions": 950,
                "edges": 1100,
                "alerts": 2,
                "labels": {"illicit": 40, "licit": 760, "unknown": 150},
            },
        }
        self._alerts: dict[int, list[dict[str, Any]]] = {
            35: [
                {"tx_id": 1001, "score": 0.96, "label": "illicit"},
                {"tx_id": 1002, "score": 0.81, "label": "licit"},
                {"tx_id": 1003, "score": 0.67, "label": "unknown"},
            ],
            36: [
                {"tx_id": 2001, "score": 0.91, "label": "illicit"},
                {"tx_id": 2002, "score": 0.72, "label": "illicit"},
            ],
        }

    def health(self) -> dict[str, Any]:
        return {"status": "ok", "model": "E05"}

    def models(self) -> dict[str, Any]:
        return {
            "selected": {
                "run": "E05",
                "seed": 42,
                "suite": "baseline",
                "threshold": 0.55,
                "created_at": "2026-01-01T00:00:00Z",
                "git_commit": "abc1234",
            },
            "runs": [
                {
                    "run": "E05",
                    "val_average_precision": 0.86,
                    "test_average_precision": 0.79,
                    "test_f1": 0.73,
                    "selected": True,
                },
                {
                    "run": "E07",
                    "val_average_precision": 0.81,
                    "test_average_precision": 0.74,
                    "test_f1": 0.68,
                    "selected": False,
                },
            ],
        }

    def snapshot(self, step: int) -> dict[str, Any]:
        return self._snapshots.get(step, self._snapshots[35])

    def snapshot_alerts(
        self, step: int, limit: int = 50, offset: int = 0
    ) -> dict[str, Any]:
        items = self._alerts.get(step, [])
        return {
            "time_step": step,
            "total": len(items),
            "items": items[offset : offset + limit],
        }

    def transaction(self, tx_id: int) -> dict[str, Any]:
        return {
            "tx_id": tx_id,
            "time_step": 35 if tx_id < 2000 else 36,
            "label": "illicit",
            "in_degree": 2,
            "out_degree": 3,
        }

    def transaction_risk(self, tx_id: int) -> dict[str, Any]:
        return {
            "tx_id": tx_id,
            "score": 0.96 if tx_id == 1001 else 0.85,
            "threshold": 0.55,
            "alert": True,
            "model": "E05",
        }

    def transaction_graph(
        self, tx_id: int, hops: int = 1, limit: int = 100
    ) -> dict[str, Any]:
        return {
            "center": tx_id,
            "nodes": [
                {
                    "tx_id": tx_id,
                    "score": 0.96,
                    "alert": True,
                    "label": "illicit",
                    "distance": 0,
                },
                {
                    "tx_id": tx_id + 10,
                    "score": 0.82,
                    "alert": True,
                    "label": "unknown",
                    "distance": 1,
                },
                {
                    "tx_id": tx_id + 20,
                    "score": 0.12,
                    "alert": False,
                    "label": "licit",
                    "distance": 1,
                },
            ],
            "edges": [
                {"src": tx_id, "dst": tx_id + 10},
                {"src": tx_id + 20, "dst": tx_id},
            ],
            "truncated": False,
        }

    def evaluation(self) -> dict[str, Any]:
        return {
            "runs": [
                {
                    "run": "E05",
                    "val": {"average_precision": {"mean": 0.86, "std": 0.01}},
                    "test": {"average_precision": {"mean": 0.79, "std": 0.02}},
                },
                {
                    "run": "E07",
                    "val": {"average_precision": {"mean": 0.81, "std": 0.02}},
                    "test": {"average_precision": {"mean": 0.74, "std": 0.03}},
                },
            ],
            "comparisons": [
                {
                    "name": "graph_vs_local",
                    "a": "E05",
                    "b": "E07",
                    "period": "all",
                    "metric": "average_precision",
                    "difference": 0.05,
                    "low": 0.02,
                    "high": 0.08,
                },
                {
                    "name": "graph_vs_local",
                    "a": "E05",
                    "b": "E07",
                    "period": "from_43",
                    "metric": "f1",
                    "difference": -0.02,
                    "low": -0.06,
                    "high": 0.02,
                },
            ],
        }

    def drift(self) -> dict[str, Any]:
        return {
            "drift_step": 43,
            "steps": [
                {
                    "time_step": 35,
                    "transactions": 1200,
                    "illicit": 80,
                    "average_precision": 0.88,
                    "f1": 0.82,
                    "psi_local": 0.08,
                    "psi_aggregated": 0.11,
                },
                {
                    "time_step": 43,
                    "transactions": 900,
                    "illicit": 15,
                    "average_precision": 0.41,
                    "f1": 0.35,
                    "psi_local": 0.62,
                    "psi_aggregated": 0.75,
                },
                {
                    "time_step": 44,
                    "transactions": 850,
                    "illicit": 0,
                    "average_precision": None,
                    "f1": None,
                    "psi_local": 0.55,
                    "psi_aggregated": 0.68,
                },
            ],
        }


class DownFinGuardClient:
    """Fake client simulating an unreachable API server."""

    base_url = "http://localhost:8000"

    def health(self) -> dict[str, Any]:
        raise client.ApiUnavailableError("Connection refused")


# --- client.py tests ---


def test_client_reads_env_url_and_calls_contract_endpoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, str(request.url)))
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "model": "E05"})
        if request.url.path == "/transactions/1001/graph":
            return httpx.Response(
                200,
                json={"center": 1001, "nodes": [], "edges": [], "truncated": False},
            )
        if request.url.path == "/predict":
            return httpx.Response(
                200,
                json={"model": "E05", "predictions": [], "latency_ms": 1.2},
            )
        return httpx.Response(404, json={"detail": "Not found"})

    monkeypatch.setenv("FINGUARD_API_URL", "http://example-api:9000/")
    with client.FinGuardClient(transport=httpx.MockTransport(handler)) as api:
        assert api.base_url == "http://example-api:9000"
        assert api.health()["model"] == "E05"
        assert api.transaction_graph(1001, hops=2, limit=50)["center"] == 1001
        assert api.predict([1001])["model"] == "E05"
        with pytest.raises(client.ApiHttpError) as exc_info:
            api.transaction(9999)
        assert exc_info.value.status_code == 404
        assert exc_info.value.detail == "Not found"

    assert any("hops=2" in url and "limit=50" in url for _, url in seen)


def test_client_raises_unavailable_on_network_error() -> None:
    def failing_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with client.FinGuardClient(transport=httpx.MockTransport(failing_handler)) as api:
        with pytest.raises(client.ApiUnavailableError):
            api.health()


# --- charts.py tests ---


def test_graph_figure_counts_nodes_edges_and_marks_center() -> None:
    graph_data = {
        "center": 10,
        "nodes": [
            {"tx_id": 10, "score": 0.95, "alert": True, "label": "illicit", "distance": 0},
            {"tx_id": 20, "score": 0.82, "alert": True, "label": "unknown", "distance": 1},
            {"tx_id": 30, "score": 0.10, "alert": False, "label": "licit", "distance": 1},
            {"tx_id": 40, "score": 0.25, "alert": False, "label": "unknown", "distance": 2},
        ],
        "edges": [
            {"src": 10, "dst": 20},
            {"src": 30, "dst": 10},
            {"src": 20, "dst": 40},
            {"src": 40, "dst": 30},
        ],
        "truncated": False,
    }

    fig = charts.build_transaction_graph_figure(graph_data)
    assert isinstance(fig, go.Figure)

    edge_trace = next(t for t in fig.data if t.name == "Dòng tiền")
    node_traces = [t for t in fig.data if t.name != "Dòng tiền"]

    # Exact node and edge counts (each edge segment ends with None, plus 1 arrow annotation).
    assert sum(len(t.x) for t in node_traces) == 4
    assert sum(1 for v in edge_trace.x if v is None) == 4
    assert len(fig.layout.annotations) == 4

    # Center, alert, and normal nodes have distinct shapes and colors.
    by_name = {t.name: t for t in node_traces}
    assert set(by_name) == {"Giao dịch đang xem", "Cảnh báo", "Giao dịch thường"}
    assert list(by_name["Giao dịch đang xem"].customdata) == [10]
    shapes = {t.marker.symbol for t in by_name.values()}
    colors = {t.marker.color for t in by_name.values()}
    assert len(shapes) == 3
    assert len(colors) == 3
    assert by_name["Cảnh báo"].marker.color == charts.COLOR_RED
    assert "tx_id: 10" in by_name["Giao dịch đang xem"].hovertext[0]
    assert "0.9500" in by_name["Giao dịch đang xem"].hovertext[0]


def test_charts_handle_empty_inputs_without_error() -> None:
    figs = [
        charts.build_transaction_graph_figure(
            {"center": 1, "nodes": [], "edges": [], "truncated": False}
        ),
        charts.build_evaluation_ap_figure({"runs": [], "comparisons": []}),
        charts.build_comparisons_figure([]),
        charts.build_drift_metrics_figure({"drift_step": 43, "steps": []}),
        charts.build_drift_illicit_figure({"drift_step": 43, "steps": []}),
        charts.build_drift_psi_figure({"drift_step": 43, "steps": []}),
    ]
    for fig in figs:
        assert isinstance(fig, go.Figure)


def test_charts_preserve_null_values_as_gaps_not_zero() -> None:
    drift_data = {
        "drift_step": 43,
        "steps": [
            {
                "time_step": 42,
                "transactions": 100,
                "illicit": 10,
                "average_precision": 0.8,
                "f1": 0.7,
                "psi_local": 0.1,
                "psi_aggregated": 0.2,
            },
            {
                "time_step": 43,
                "transactions": 100,
                "illicit": None,
                "average_precision": None,
                "f1": None,
                "psi_local": None,
                "psi_aggregated": None,
            },
            {
                "time_step": 44,
                "transactions": 100,
                "illicit": 5,
                "average_precision": 0.5,
                "f1": 0.4,
                "psi_local": 0.6,
                "psi_aggregated": 0.7,
            },
        ],
    }

    metrics_fig = charts.build_drift_metrics_figure(drift_data)
    for trace in metrics_fig.data:
        assert trace.y[1] is None
        assert trace.connectgaps is False

    illicit_fig = charts.build_drift_illicit_figure(drift_data)
    assert illicit_fig.data[0].y[1] is None

    psi_fig = charts.build_drift_psi_figure(drift_data)
    for trace in psi_fig.data:
        assert trace.y[1] is None
        assert trace.connectgaps is False

    # All three drift figures align on the exact same x-axis and use a single y-axis.
    assert list(metrics_fig.layout.xaxis.range) == list(illicit_fig.layout.xaxis.range)
    assert list(metrics_fig.layout.xaxis.range) == list(psi_fig.layout.xaxis.range)
    for fig in (metrics_fig, illicit_fig, psi_fig):
        assert "yaxis2" not in fig.to_plotly_json()["layout"]
        assert any(s.x0 == 43 for s in fig.layout.shapes)

    eval_fig = charts.build_evaluation_ap_figure(
        {
            "runs": [
                {
                    "run": "E05",
                    "val": {"average_precision": {"mean": 0.8, "std": None}},
                    "test": {"average_precision": {"mean": None, "std": None}},
                }
            ]
        },
        selected_run="E05",
    )
    assert eval_fig.data[1].y[0] is None
    assert "★ E05" in eval_fig.data[0].x[0]

    comp_fig = charts.build_comparisons_figure(
        [
            {
                "name": "a_vs_b",
                "a": "E05",
                "b": "E07",
                "period": "all",
                "metric": "average_precision",
                "difference": None,
                "low": None,
                "high": None,
            }
        ],
        metric="average_precision",
    )
    assert comp_fig.data[0].x[0] is None
    assert any(s.x0 == 0 for s in comp_fig.layout.shapes)


# --- app.py tests (Streamlit AppTest) ---


def test_app_all_three_pages_run_without_error() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.session_state["api_client"] = FakeFinGuardClient()
    at.run()
    assert not at.exception
    assert len(at.metric) >= 5

    at.slider(key="graph_hops").set_value(2).run()
    assert not at.exception

    at.sidebar.radio(key="page").set_value("Đánh giá").run()
    assert not at.exception
    at.radio(key="comparison_metric").set_value("f1").run()
    assert not at.exception

    at.sidebar.radio(key="page").set_value("Drift").run()
    assert not at.exception


def test_app_shows_startup_guide_when_api_is_down() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.session_state["api_client"] = DownFinGuardClient()
    at.run()

    assert not at.exception
    assert len(at.error) >= 1
    rendered = "\n".join(
        [e.value for e in at.error]
        + [m.value for m in at.markdown]
        + [c.value for c in at.code]
    )
    assert "uvicorn" in rendered
    assert "FINGUARD_API_URL" in rendered


def test_app_changing_time_step_updates_metrics() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.session_state["api_client"] = FakeFinGuardClient()
    at.run()
    assert not at.exception

    metrics_35 = {m.label: m.value for m in at.metric}
    assert metrics_35["Số giao dịch"] == "1,200"
    assert metrics_35["Số cảnh báo"] == "3"
    assert metrics_35["Cảnh báo đúng (illicit)"] == "1"
    assert metrics_35["Cảnh báo sai (licit)"] == "1"
    assert metrics_35["Chưa có nhãn (unknown)"] == "1"

    at.slider(key="time_step").set_value(36).run()
    assert not at.exception

    metrics_36 = {m.label: m.value for m in at.metric}
    assert metrics_36["Số giao dịch"] == "950"
    assert metrics_36["Số cảnh báo"] == "2"
    assert metrics_36["Cảnh báo đúng (illicit)"] == "2"
    assert metrics_36["Cảnh báo sai (licit)"] == "0"
    assert metrics_36["Chưa có nhãn (unknown)"] == "0"
